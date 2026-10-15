// metal/src/engine/window_batch.inc (included by window.cpp, inside namespace strata::metal_engine, after the hooks) -
// batch slots in the Metal decode window (EN2): the Window members of docs/METAL_BATCH_SPEC.md 3.4/3.5 and the hooks
// of window_batch.h, the API contract.
//
// Sequence 0 is the window's own running state (gst_ ... pleHist_, hp_; owner ss_), untouched by anything here unless
// a call names it.  Slot b is sequence b + 1, a heap Seq of the same buffers made once by init_slots (never freed: the
// command buffers do not retain what they bind).
//
// Step W1: the sequences, their memory rule, copies, resets and checkpoints, the pending guard and the prompt-piece
// hooks.  The batch window itself (window_run_batch, window_commit_batch, window_copy_logits_batch) is step W2.

namespace {

constexpr const char* kBatchPending = "metal window: a batch window is not committed";
constexpr const char* kWindowNotUp = "metal window: not up";
constexpr const char* kBatchWindowW2 = "metal window: the batch window is not built yet (step W2)";
// Step W2 builds the batch window (window_run_batch, window_commit_batch; stubs that fail until then) and sets this.
// Until it is set, init_slots makes no slots (returns 0, so the driver turns --batch off) unless the W1 self-test asks
// for them: slots without a batch window would let the server accept batch requests whose first window fails.
constexpr bool kBatchWindowBuilt = false;

// The state Window::init allocates per sequence at maxc cells (window_cells of the max_cells asked): 36 GDN layers
// (gst_, ghist_[0..1]); 12 QSA layers (kq_, vq_, ksc_, vsc_, tail_, dead_, pooled_); pleHist_.  The one formula behind
// window_seq_bytes, the slot rule and the self-test's check against the buffers a slot holds.
constexpr uint64_t seq_bytes_at(int64_t maxc) {
    const uint64_t c = (uint64_t) maxc, mb = c / 4 + 2;
    return 36ull * (4ull * 128 * 48 * 128 + 2ull * 4 * 10240 * 3) +
           12ull * (2 * c * 512 + 2 * c * 16 + 4ull * 4 * 128 + 4ull * 128 + 4 * mb * 128) + 4ull * 9 * 10240;
}
static_assert(seq_bytes_at(window_cells(65536)) == 1055459328ull, "window_batch.h: 1,055,459,328 B per slot at 65,536 cells");
static_assert(kBatchMaxRows == MAXT, "window_batch.h: kBatchMaxRows is the window's MAXT");

// the per-sequence buffer sizes (Window::init)
constexpr size_t kGst = 4 * 128 * 48 * 128, kHist = 4 * 10240 * 3, kTail = 4 * 4 * 128, kDead = 4 * 128,
                 kPleHist = 4 * 9 * 10240, kCellKV = 2 * 256, kCellSc = 2 * 2 * 4, kPooledRow = 4 * 128;

bool env_is(const char* name, const char* value) {
    const char* e = std::getenv(name);
    return e != nullptr && std::string(e) == value;
}

// Host copies between sequences (shared storage; the GPU is idle between window calls): the pieces gathered, then run
// as one memcpy each, or - from 16 MiB in all - split into 4 MiB pieces over up to 8 threads.
struct CopyJobs {
    struct Job { uint8_t* d; const uint8_t* s; size_t n; };
    std::vector<Job> jobs;
    size_t total = 0;
    void add(const mtl::Buffer& dst, const mtl::Buffer& src, size_t n) {
        if (n == 0 || dst.ptr == src.ptr) return;
        jobs.push_back({(uint8_t*) dst.ptr, (const uint8_t*) src.ptr, n});
        total += n;
    }
    void run() {
        if (total < (16u << 20)) {
            for (const Job& j : jobs) std::memcpy(j.d, j.s, j.n);
            return;
        }
        constexpr size_t kPiece = 4u << 20;
        std::vector<Job> pieces;
        for (const Job& j : jobs)
            for (size_t o = 0; o < j.n; o += kPiece) pieces.push_back({j.d + o, j.s + o, std::min(kPiece, j.n - o)});
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        const unsigned k = (unsigned) std::min<size_t>({(size_t) 8, (size_t) hw, pieces.size()});
        std::atomic<size_t> next{0};
        auto work = [&]() {
            for (size_t i; (i = next.fetch_add(1)) < pieces.size();) std::memcpy(pieces[i].d, pieces[i].s, pieces[i].n);
        };
        std::vector<std::thread> ts;
        for (unsigned t = 1; t < k; ++t) ts.emplace_back(work);
        work();
        for (auto& t : ts) t.join();
    }
};

}  // namespace

Window::SeqView Window::view(int q) {
    if (q == 0)
        return SeqView{&gst_, {&ghist_[0], &ghist_[1]}, &kq_, &vq_, &ksc_, &vsc_, &tail_, &dead_, &pooled_, &pleHist_, &hp_, ss_};
    Seq& s = *seqs_[(size_t) q - 1];
    return SeqView{&s.gst, {&s.ghist[0], &s.ghist[1]}, &s.kq, &s.vq, &s.ksc, &s.vsc, &s.tail, &s.dead, &s.pooled,
                   &s.pleHist, &s.hp, s.owner};
}

int Window::init_slots(const std::vector<strata::core::SessionState*>& slots, std::string& err) {
    if (!ready()) { err = "metal window: init_slots before init"; return -1; }
    if (slots_asked_ || !seqs_.empty()) { err = "metal window: the batch slots are set already"; return -1; }
    for (size_t i = 0; i < slots.size(); ++i) {
        if (slots[i] == nullptr || slots[i] == ss_) { err = "metal window: a batch slot's session is missing or the main one"; return -1; }
        for (size_t j = 0; j < i; ++j)
            if (slots[j] == slots[i]) { err = "metal window: a batch slot's session is given twice"; return -1; }
    }
    slots_asked_ = true;
    const bool selftest_on = std::getenv("STRATA_METAL_BATCH_SELFTEST") && !env_is("STRATA_METAL_BATCH_SELFTEST", "0");
    if (!kBatchWindowBuilt && !selftest_on) {   // 0. no batch window yet (kBatchWindowBuilt): nothing is made
        std::fprintf(stderr, "strata metal: batch slots: the batch window is not built (step W2): none allocated "
                             "(STRATA_METAL_BATCH_SELFTEST=1 runs the W1 self-test)\n");
        return 0;
    }
    const double gb = 1e9;
    const int want = (int) std::min<size_t>(slots.size(), (size_t) MAXT);
    const uint64_t per = seq_bytes_at(max_cells_);
    // 1. the prompt buffers first (wrapped): made once at the full chunk, so the measurement counts them and no later
    // prompt grows them (pc_setup re-allocates without freeing when it grows).  Streamed, they live in the arena.
    if (!stream_ && !env_is("STRATA_METAL_PROMPT", "window")) {
        const double a0 = (double) cx_->allocated();
        const int C = prompt_chunk_cap();
        if (!pc_setup(C)) { err = "metal window: the prompt buffers do not fit"; return -1; }
        std::fprintf(stderr, "strata metal: batch slots: the prompt buffers made at %d rows before the measurement (%.2f GB more, "
                             "%.2f GB allocated)\n", pb_.C, ((double) cx_->allocated() - a0) / gb, (double) cx_->allocated() / gb);
    }
    // 2. read memory, 3. the rule (arena_budget.h)
    const ArenaMem am = mem_reading();
    const double wrapped = stream_ ? 0.0 : (double) W_.bytes + (double) Wm_.bytes;
    const SlotFit f = slots_fit(am, stream_, wrapped, (double) per, want);
    const bool forced = env_is("STRATA_METAL_SLOTS_FORCE", "1");
    const int rule = f.n;
    const int fit = forced ? want : rule;
    const int made = fit < 2 ? 0 : fit;
    // 5. every term, at the number asked: resident (wrapped) and anonymous sums, each against its cap
    const double slots_b = want * (double) per;
    std::string terms;
    char buf[512];
    if (!stream_) {
        const double rs = f.res_base + slots_b + f.ple + f.margin;
        std::snprintf(buf, sizeof buf, "resident %.1f + %d x %.3f + n-gram %.1f + margin %.1f = %.1f %s cap %.1f GB; ",
                      f.res_base / gb, want, per / gb, f.ple / gb, f.margin / gb, rs / gb, rs <= f.res_cap ? "<=" : ">", f.res_cap / gb);
        terms += buf;
    }
    {
        const double as = f.foot_base + slots_b + f.ple + f.arena_min + f.margin;
        char arena[48] = "";
        if (stream_) std::snprintf(arena, sizeof arena, " + arena %.1f", f.arena_min / gb);
        std::snprintf(buf, sizeof buf, "anonymous %.1f + %d x %.3f + n-gram %.1f%s + margin %.1f = %.1f %s cap %.1f GB",
                      f.foot_base / gb, want, per / gb, f.ple / gb, arena, f.margin / gb, as / gb, as <= f.foot_cap ? "<=" : ">",
                      f.foot_cap / gb);
        terms += buf;
    }
    std::string note;
    if (forced) note = " (forced: STRATA_METAL_SLOTS_FORCE=1)";
    else if (fit == 1) note = " (the rule allows 1; fewer than 2: none)";
    else if (fit < want) note = " (the rule allows " + std::to_string(fit) + ")";
    std::fprintf(stderr, "strata metal: batch slots: %d of %d fit (%.3f GB each at %lld cells)%s; %s [%s; allocated %.2f GB, process "
                         "%.2f GB, wrapped %.2f GB, RAM %.1f GB, GPU working set %.1f GB, available %.1f GB]\n",
                 made, want, per / gb, (long long) max_cells_, note.c_str(), terms.c_str(), stream_ ? "streamed" : "wrapped",
                 am.allocated / gb, am.proc_footprint / gb, wrapped / gb, am.phys / gb, am.working_set / gb, am.available / gb);
    // 4. fewer than 2: nothing allocated, no owner kept (the Metal buffers measured again against the reading)
    if (fit < 2) {
        const double a1 = (double) cx_->allocated();
        char moved[64] = "unchanged";
        if (a1 != am.allocated) std::snprintf(moved, sizeof moved, "%+.0f B since the reading", a1 - am.allocated);
        std::fprintf(stderr, "strata metal: batch slots: none allocated (%.3f GB allocated, %s)\n", a1 / gb, moved);
        return 0;
    }
    const double t0 = now_ms();
    const double a0 = (double) cx_->allocated();
    const size_t MAXC = (size_t) max_cells_, MB = MAXC / 4 + 2;
    auto free_seq = [&](Seq& x) {
        for (auto* v : {&x.gst, &x.ghist[0], &x.ghist[1], &x.kq, &x.vq, &x.ksc, &x.vsc, &x.tail, &x.dead, &x.pooled})
            for (auto& b : *v) if (b.handle) cx_->free(b);
        if (x.pleHist.handle) cx_->free(x.pleHist);
    };
    for (int q = 1; q <= fit; ++q) {
        auto s = std::make_unique<Seq>();
        bool ok = true;
        auto A = [&](size_t bytes) {
            mtl::Buffer b = cx_->alloc(bytes);   // zeroed; mtl::Context::alloc exits the process when Metal has no memory
            ok = ok && b.handle != nullptr;
            return b;
        };
        for (int l = 0; l < 48; ++l) {
            if (l % 4 != 3) {
                s->gst.push_back(A(kGst));
                s->ghist[0].push_back(A(kHist));
                s->ghist[1].push_back(A(kHist));
            } else {
                s->kq.push_back(A(MAXC * kCellKV));
                s->vq.push_back(A(MAXC * kCellKV));
                s->ksc.push_back(A(MAXC * kCellSc));
                s->vsc.push_back(A(MAXC * kCellSc));
                s->tail.push_back(A(kTail));
                s->dead.push_back(A(kDead));
                s->pooled.push_back(A(MB * kPooledRow));
            }
        }
        s->pleHist = A(kPleHist);
        if (!ok) { free_seq(*s); break; }   // an allocator that returns null: stop at the sequences made
        s->owner = slots[(size_t) q - 1];
        seqs_.push_back(std::move(s));
    }
    if (seqs_.size() < 2) {
        for (auto& x : seqs_) free_seq(*x);
        seqs_.clear();
        std::fprintf(stderr, "strata metal: batch slots: the allocation fell short of 2: none\n");
        return 0;
    }
    for (auto& x : seqs_) {
        x->owner->ple_prev[0] = x->owner->ple_prev[1] = -1;
        x->owner->ple_token = -1;
    }
    for (RowBind& r : rb_) {
        r.gst.resize(36); r.gin.resize(36); r.gout.resize(36);
        r.kq.resize(12); r.vq.resize(12); r.ksc.resize(12); r.vsc.resize(12); r.tail.resize(12); r.dead.resize(12); r.pooled.resize(12);
    }
    std::fprintf(stderr, "strata metal: batch slots: %d sequences made (%.2f GB, %.2f GB allocated now) in %.0f ms\n", (int) seqs_.size(),
                 ((double) cx_->allocated() - a0) / gb, (double) cx_->allocated() / gb, now_ms() - t0);
    if (selftest_on) {
        const int rc = selftest();
        std::fflush(nullptr);
        std::_Exit(rc);
    }
    return (int) seqs_.size();
}

int Window::seq_of(const strata::core::SessionState* ss) const {
    if (ss == nullptr) return -1;
    if (ss == ss_) return 0;
    for (size_t q = 0; q < seqs_.size(); ++q)
        if (seqs_[q]->owner == ss) return (int) q + 1;
    return -1;
}

// sequence 0's pending lazy fold, applied now (= checkpoint_save's block)
void Window::flush_fold() {
    if (pend_fold_ > 0) {
        std::vector<mtl::Dispatch> ds;
        nb_ = false;
        fold(ds, pend_fold_, 1 - hp_);
        cx_->run_graph(ds);
        pend_fold_ = 0;
    }
}

bool Window::seq_copy(int from, int to, int64_t upto, bool state, std::string& err) {
    if (bpending_) { err = kBatchPending; return false; }
    const int n = n_slots();
    if (from < 0 || from > n || to < 0 || to > n || from == to) {
        err = "metal window: seq_copy from " + std::to_string(from) + " to " + std::to_string(to) + ": no such pair (" +
              std::to_string(n) + " slots)";
        return false;
    }
    if (upto < 0 || upto >= max_cells_) { err = "metal window: seq_copy: " + std::to_string(upto) + " cells is out of range"; return false; }
    if (from == 0 || (to == 0 && !state)) flush_fold();   // the state the copy reads (or keeps) is the folded one
    else if (to == 0) pend_fold_ = 0;                     // replaced: the pending fold is dropped
    const SeqView a = view(from), b = view(to);
    const size_t cells = (size_t) upto, MB = (size_t) max_cells_ / 4 + 2;
    const size_t prow = std::min(MB, cells / 4 + 1);
    CopyJobs cj;
    for (size_t j = 0; j < a.kq->size(); ++j) {
        cj.add((*b.kq)[j], (*a.kq)[j], cells * kCellKV);
        cj.add((*b.vq)[j], (*a.vq)[j], cells * kCellKV);
        cj.add((*b.ksc)[j], (*a.ksc)[j], cells * kCellSc);
        cj.add((*b.vsc)[j], (*a.vsc)[j], cells * kCellSc);
        cj.add((*b.pooled)[j], (*a.pooled)[j], prow * kPooledRow);
    }
    if (state) {
        for (size_t i = 0; i < a.gst->size(); ++i) {
            cj.add((*b.gst)[i], (*a.gst)[i], kGst);
            cj.add((*b.ghist[*b.hp])[i], (*a.ghist[*a.hp])[i], kHist);   // the current history; to.hp unchanged
        }
        cj.add(*b.pleHist, *a.pleHist, kPleHist);
        for (size_t j = 0; j < a.tail->size(); ++j) {
            cj.add((*b.tail)[j], (*a.tail)[j], kTail);
            cj.add((*b.dead)[j], (*a.dead)[j], kDead);
        }
    }
    cj.run();
    if (state) {
        b.owner->ple_prev[0] = a.owner->ple_prev[0];
        b.owner->ple_prev[1] = a.owner->ple_prev[1];
        b.owner->ple_token = -1;
    }
    if (to == 0) last_T_ = 0;   // a solo commit before the next window fails
    return true;
}

bool Window::seq_reset(int q, std::string& err) {
    if (bpending_) { err = kBatchPending; return false; }
    if (q < 0 || q > n_slots()) { err = "metal window: seq_reset: no sequence " + std::to_string(q); return false; }
    if (q == 0) {
        reset();
    } else {
        Seq& s = *seqs_[(size_t) q - 1];
        auto zero = [](const mtl::Buffer& b, size_t n) { std::memset(b.ptr, 0, n); };
        for (size_t i = 0; i < s.gst.size(); ++i) {
            zero(s.gst[i], kGst);
            zero(s.ghist[0][i], kHist);
            zero(s.ghist[1][i], kHist);
        }
        zero(s.pleHist, kPleHist);
        for (size_t j = 0; j < s.tail.size(); ++j) {
            zero(s.tail[j], kTail);
            zero(s.dead[j], kDead);
        }
        s.hp = 0;
    }
    strata::core::SessionState* o = view(q).owner;
    o->ple_prev[0] = o->ple_prev[1] = -1;
    o->ple_token = -1;
    return true;
}

bool Window::seq_checkpoint_save(int q, strata::core::ConversationCheckpoint& c, std::string& err) {
    if (bpending_) { err = kBatchPending; return false; }
    if (q < 0 || q > n_slots()) { err = "metal window: seq_checkpoint_save: no sequence " + std::to_string(q); return false; }
    if (q == 0) return checkpoint_save(c, err);
    const SeqView v = view(q);
    const int h = *v.hp;
    c.gdn.resize(v.gst->size() * (kGst + kHist));
    for (size_t i = 0; i < v.gst->size(); ++i) {
        std::memcpy(c.gdn.data() + i * (kGst + kHist), (*v.gst)[i].ptr, kGst);
        std::memcpy(c.gdn.data() + i * (kGst + kHist) + kGst, (*v.ghist[h])[i].ptr, kHist);
    }
    c.ple.assign((const uint8_t*) v.pleHist->ptr, (const uint8_t*) v.pleHist->ptr + kPleHist);
    c.tails.resize(v.tail->size() * kTail);
    c.dead.resize(v.dead->size() * kDead);
    for (size_t j = 0; j < v.tail->size(); ++j) {
        std::memcpy(c.tails.data() + j * kTail, (*v.tail)[j].ptr, kTail);
        std::memcpy(c.dead.data() + j * kDead, (*v.dead)[j].ptr, kDead);
    }
    c.block_pos.clear();
    return true;
}

bool Window::seq_checkpoint_restore(int q, const strata::core::ConversationCheckpoint& c, std::string& err) {
    if (bpending_) { err = kBatchPending; return false; }
    if (q < 0 || q > n_slots()) { err = "metal window: seq_checkpoint_restore: no sequence " + std::to_string(q); return false; }
    if (q == 0) return checkpoint_restore(c, err);
    const SeqView v = view(q);
    if (c.gdn.size() != v.gst->size() * (kGst + kHist) || c.ple.size() != kPleHist || c.tails.size() != v.tail->size() * kTail ||
        c.dead.size() != v.dead->size() * kDead) {
        err = "metal window: the checkpoint is not this engine's (sizes differ)";
        return false;
    }
    const int h = *v.hp;
    for (size_t i = 0; i < v.gst->size(); ++i) {
        std::memcpy((*v.gst)[i].ptr, c.gdn.data() + i * (kGst + kHist), kGst);
        std::memcpy((*v.ghist[h])[i].ptr, c.gdn.data() + i * (kGst + kHist) + kGst, kHist);
    }
    std::memcpy(v.pleHist->ptr, c.ple.data(), kPleHist);
    for (size_t j = 0; j < v.tail->size(); ++j) {
        std::memcpy((*v.tail)[j].ptr, c.tails.data() + j * kTail, kTail);
        std::memcpy((*v.dead)[j].ptr, c.dead.data() + j * kDead, kDead);
    }
    return true;
}

// the driver's prompt pieces (window_prompt_chunk / window_prompt_min_rows): the prompt path prompt_run_rows takes,
// read from the same env with the same defaults
int64_t Window::prompt_piece_rows() const {
    if (env_is("STRATA_METAL_PROMPT", "window")) return 0;
    if (!stream_) return prompt_chunk_cap();
    if (env_is("STRATA_METAL_PROMPT_GEMM", "0")) return 0;
    return pg_ ? pg_->MT : prompt_gemm_chunk(true);
}

int64_t Window::prompt_piece_min() const {
    if (prompt_piece_rows() == 0) return 0;
    if (!stream_) {
        const char* e = std::getenv("STRATA_METAL_PROMPT_MIN");
        return e ? (int64_t) std::atoll(e) : (int64_t) 32;
    }
    const char* em = std::getenv("STRATA_METAL_PROMPT_GEMM_MIN");
    return em ? (int64_t) std::atoll(em) : (int64_t) 64;
}

// ---- the batch self-test (STRATA_METAL_BATCH_SELFTEST=1, docs/METAL_BATCH_SPEC.md 5.2): run by init_slots on the
// real weights, then the process exits (0 PASS, 3 FAIL).  W1's part: the sequence copies, resets and checkpoints,
// byte for byte and through solo decodes that must reproduce a reference, the pending guard and the prompt pieces.
int Window::selftest() {
    const double gb = 1e9;
    int checks = 0, fails = 0;
    auto ok = [&](bool c, const std::string& what) {
        ++checks;
        fails += !c;
        std::fprintf(stderr, "strata metal: self-test: %s %s\n", c ? "ok  " : "FAIL", what.c_str());
        return c;
    };
    std::string err;
    const int n = n_slots();
    // A no-head window's commit leaves its fold pending only with the lazy fold on and STRATA_METAL_PARTIAL off: with
    // STRATA_METAL_LAZY_FOLD=0 commit folds at once, and a partial window commits every row in its step (commit: nf 0).
    // Then the checks that a fold is pending are skipped (logged); every other check holds in each mode.  (W2: the same
    // for the batch part's pending-fold checks.)
    const bool lazy = !env_is("STRATA_METAL_LAZY_FOLD", "0");
    const bool pends = lazy && !partial_;
    const std::string fold_mode = std::string(lazy ? "lazy fold" : "fold at commit (STRATA_METAL_LAZY_FOLD=0)") +
                                  (partial_ ? ", partial windows (STRATA_METAL_PARTIAL=1)" : "");
    int skipped = 0;
    auto pending = [&](bool cond, const std::string& what) {
        if (pends) return ok(cond && pend_fold_ > 0, what + " (" + std::to_string(pend_fold_) + " rows)");
        ++skipped;
        std::fprintf(stderr, "strata metal: self-test: skip \"%s\": %s leaves no fold pending\n", what.c_str(), fold_mode.c_str());
        return ok(cond && pend_fold_ == 0, what.substr(0, what.find(':') + 1) + " the step ran, no fold pending (" + fold_mode + ")");
    };
    std::fprintf(stderr, "strata metal: self-test (W1): %d slots, %lld cells, %s, %s, hp_ %d\n", n, (long long) max_cells_,
                 stream_ ? "streamed" : "wrapped", fold_mode.c_str(), hp_);
    if (n < 2) { ok(false, "at least 2 slots"); return 3; }
    const int64_t L = 2040;   // the prompt: a decode from it crosses the 2051-cell selection threshold
    const int ND = 16;
    auto lcg_prompt = [&](uint32_t seed) {
        std::vector<int32_t> p((size_t) L);
        uint32_t s = seed * 2654435761u + 12345u;
        const uint32_t range = (uint32_t) std::min<int64_t>(n_vocab_ - 1000, 140000);
        for (auto& t : p) { s = s * 1664525u + 1013904223u; t = (int32_t) ((s >> 8) % range) + 100; }
        return p;
    };
    const std::vector<int32_t> P = lcg_prompt(1), P2 = lcg_prompt(2);
    const int32_t x0 = P[(size_t) L - 1] ^ 0x55;   // the first decoded input
    // the prompt through solo windows of up to 8 rows (no head), each committed: the last commit leaves a lazy fold
    auto read = [&](const std::vector<int32_t>& p) -> bool {
        int32_t out[MAXT];
        for (int64_t c = 0; c < L; c += MAXT) {
            const int k = (int) std::min<int64_t>(MAXT, L - c);
            if (!run(k, p.data() + c, c, false, out, err) || !commit(k, err)) return false;
        }
        return true;
    };
    auto fnv = [](const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
        const uint8_t* b = (const uint8_t*) p;
        for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
        return h;
    };
    // ND solo one-token windows with the head from cell pos0: the greedy tokens and each step's lm_ row hash
    struct Dec { std::vector<int32_t> tok; std::vector<uint64_t> h; };
    auto decode = [&](int64_t pos0, Dec& d) -> bool {
        d = Dec{};
        int32_t x = x0, out[MAXT];
        for (int i = 0; i < ND; ++i) {
            if (!run(1, &x, pos0 + i, true, out, err)) return false;
            d.h.push_back(fnv(lm_.ptr, (size_t) n_vocab_ * 4));
            if (!commit(1, err)) return false;
            d.tok.push_back(out[0]);
            x = out[0];
        }
        return true;
    };
    auto same_dec = [&](const Dec& a, const Dec& b) {
        if (a.tok.size() != b.tok.size()) return std::string("length");
        for (size_t i = 0; i < a.tok.size(); ++i)
            if (a.tok[i] != b.tok[i] || a.h[i] != b.h[i])
                return "step " + std::to_string(i) + ": token " + std::to_string(b.tok[i]) + " vs " + std::to_string(a.tok[i]) +
                       (a.h[i] != b.h[i] ? " (logits differ)" : "");
        return std::string();
    };
    // sequences a and b byte for byte: the running state (current conv history; ple_prev) and K/V cells [0, upto)
    auto diff = [&](int qa, int qb, int64_t upto, bool state) -> std::string {
        const SeqView a = view(qa), b = view(qb);
        const size_t cells = (size_t) upto, prow = std::min((size_t) max_cells_ / 4 + 2, cells / 4 + 1);
        for (size_t j = 0; j < a.kq->size(); ++j) {
            if (std::memcmp((*a.kq)[j].ptr, (*b.kq)[j].ptr, cells * kCellKV)) return "kq " + std::to_string(j);
            if (std::memcmp((*a.vq)[j].ptr, (*b.vq)[j].ptr, cells * kCellKV)) return "vq " + std::to_string(j);
            if (std::memcmp((*a.ksc)[j].ptr, (*b.ksc)[j].ptr, cells * kCellSc)) return "ksc " + std::to_string(j);
            if (std::memcmp((*a.vsc)[j].ptr, (*b.vsc)[j].ptr, cells * kCellSc)) return "vsc " + std::to_string(j);
            if (std::memcmp((*a.pooled)[j].ptr, (*b.pooled)[j].ptr, prow * kPooledRow)) return "pooled " + std::to_string(j);
        }
        if (!state) return "";
        for (size_t i = 0; i < a.gst->size(); ++i) {
            if (std::memcmp((*a.gst)[i].ptr, (*b.gst)[i].ptr, kGst)) return "gst " + std::to_string(i);
            if (std::memcmp((*a.ghist[*a.hp])[i].ptr, (*b.ghist[*b.hp])[i].ptr, kHist)) return "ghist " + std::to_string(i);
        }
        if (std::memcmp(a.pleHist->ptr, b.pleHist->ptr, kPleHist)) return "pleHist";
        for (size_t j = 0; j < a.tail->size(); ++j) {
            if (std::memcmp((*a.tail)[j].ptr, (*b.tail)[j].ptr, kTail)) return "tail " + std::to_string(j);
            if (std::memcmp((*a.dead)[j].ptr, (*b.dead)[j].ptr, kDead)) return "dead " + std::to_string(j);
        }
        if (a.owner->ple_prev[0] != b.owner->ple_prev[0] || a.owner->ple_prev[1] != b.owner->ple_prev[1]) return "ple_prev";
        return "";
    };
    auto is_zero = [](const mtl::Buffer& b, size_t n) {
        const uint8_t* p = (const uint8_t*) b.ptr;
        for (size_t i = 0; i < n; ++i) if (p[i]) return false;
        return true;
    };
    auto zero_state = [&](int q) {
        const SeqView v = view(q);
        for (size_t i = 0; i < v.gst->size(); ++i)
            if (!is_zero((*v.gst)[i], kGst) || !is_zero((*v.ghist[0])[i], kHist) || !is_zero((*v.ghist[1])[i], kHist)) return false;
        if (!is_zero(*v.pleHist, kPleHist)) return false;
        for (size_t j = 0; j < v.tail->size(); ++j)
            if (!is_zero((*v.tail)[j], kTail) || !is_zero((*v.dead)[j], kDead)) return false;
        return v.owner->ple_prev[0] == -1 && v.owner->ple_prev[1] == -1 && v.owner->ple_token == -1;
    };
    auto state_hash = [&](int q) {
        const SeqView v = view(q);
        uint64_t h = 1469598103934665603ull;
        for (size_t i = 0; i < v.gst->size(); ++i) {
            h = fnv((*v.gst)[i].ptr, kGst, h);
            h = fnv((*v.ghist[0])[i].ptr, kHist, h);
            h = fnv((*v.ghist[1])[i].ptr, kHist, h);
        }
        h = fnv(v.pleHist->ptr, kPleHist, h);
        for (size_t j = 0; j < v.tail->size(); ++j) { h = fnv((*v.tail)[j].ptr, kTail, h); h = fnv((*v.dead)[j].ptr, kDead, h); }
        return h;
    };
    auto step_ok = [&](bool c, const char* what) {
        if (!c) ok(false, std::string(what) + ": " + err);
        return c;
    };
    // window_seq_bytes (the driver's figure, from the max_cells asked) and the slot rule's figure (at the cells init
    // made) against the buffers slot 1 really holds
    {
        const Seq& s = *seqs_[0];
        uint64_t sum = s.pleHist.bytes;
        for (int h = 0; h < 2; ++h) for (const auto& b : s.ghist[h]) sum += b.bytes;
        for (const auto* v : {&s.gst, &s.kq, &s.vq, &s.ksc, &s.vsc, &s.tail, &s.dead, &s.pooled})
            for (const auto& b : *v) sum += b.bytes;
        ok(sum == window_seq_bytes(cells_in_) && sum == seq_bytes_at(max_cells_) && window_cells(cells_in_) == max_cells_ &&
               s.gst.size() == 36 && s.kq.size() == 12,
           "a slot holds window_seq_bytes(" + std::to_string(cells_in_) + ") = seq_bytes_at(" + std::to_string(max_cells_) + ") = " +
               std::to_string(sum) + " B (36 GDN, 12 QSA layers)");
    }
    const double t_all = now_ms();
    // A. the prompt into sequence 0 (reset first), a lazy fold left pending
    if (!step_ok(seq_reset(0, err), "seq_reset(0)") || !step_ok(read(P), "prompt read")) return 3;
    pending(true, "A: the prompt read leaves a lazy fold pending");
    // B. sequence 0 -> slot 1: the fold is applied first, then the bytes equal
    double t0 = now_ms();
    if (!step_ok(seq_copy(0, 1, L, true, err), "seq_copy(0, 1)")) return 3;
    const double copy_ms = now_ms() - t0;
    ok(pend_fold_ == 0, pends ? "B: seq_copy from 0 applied the pending fold" : "B: no fold pending after seq_copy from 0");
    std::string d = diff(0, 1, L, true);
    ok(d.empty(), "B: seq_copy(0 -> 1, " + std::to_string(L) + " cells) byte-equal" + (d.empty() ? "" : ": " + d + " differs"));
    ok(seqs_[0]->hp == 0 && seqs_[0]->owner->ple_token == -1, "B: the slot keeps its parity (0), ple_token -1");
    // C. slot 1 -> slot 2 (the pristine twin)
    if (!step_ok(seq_copy(1, 2, L, true, err), "seq_copy(1, 2)")) return 3;
    d = diff(1, 2, L, true);
    ok(d.empty(), "C: seq_copy(1 -> 2) byte-equal" + (d.empty() ? "" : ": " + d + " differs"));
    // D. the checkpoint layout is the same for a slot as for sequence 0
    strata::core::ConversationCheckpoint c0, c1;
    if (!step_ok(seq_checkpoint_save(0, c0, err), "seq_checkpoint_save(0)") || !step_ok(seq_checkpoint_save(1, c1, err), "seq_checkpoint_save(1)"))
        return 3;
    ok(c0.gdn == c1.gdn && c0.ple == c1.ple && c0.tails == c1.tails && c0.dead == c1.dead && c1.block_pos.empty() &&
           c1.gdn.size() == 36 * (kGst + kHist) && c1.tails.size() == 12 * kTail,
       "D: a slot's checkpoint equals sequence 0's byte for byte (same layout)");
    // E. the reference: ND solo steps from the prompt in sequence 0 (crossing the 2051 threshold at cell 2051)
    Dec ref, got;
    if (!step_ok(decode(L, ref), "reference decode")) return 3;
    {
        std::string toks;
        for (int i = 0; i < ND; ++i) toks += (i ? " " : "") + std::to_string(ref.tok[(size_t) i]);
        std::fprintf(stderr, "strata metal: self-test: reference from cell %lld: %s\n", (long long) L, toks.c_str());
    }
    // F. slot 2 -> sequence 0, then the decode again
    const int hpF = hp_;
    if (!step_ok(seq_copy(2, 0, L, true, err), "seq_copy(2, 0)")) return 3;
    d = diff(2, 0, L, true);
    ok(d.empty(), "F: seq_copy(2 -> 0) byte-equal (hp_ " + std::to_string(hpF) + ", slot hp 0)" + (d.empty() ? "" : ": " + d + " differs"));
    ok(last_T_ == 0, "F: a copy into sequence 0 forgets its last window (solo commit fails)");
    if (!step_ok(decode(L, got), "decode F")) return 3;
    d = same_dec(ref, got);
    ok(d.empty(), "F: decode after the copy into sequence 0 equals the reference" + (d.empty() ? "" : ": " + d));
    // G. a slot's checkpoint round trip through a reset, then the checkpoint + K/V into a scrambled sequence 0
    strata::core::ConversationCheckpoint cs;
    if (!step_ok(seq_checkpoint_save(1, cs, err), "seq_checkpoint_save(1)") || !step_ok(seq_reset(1, err), "seq_reset(1)")) return 3;
    ok(zero_state(1) && seqs_[0]->hp == 0, "G: seq_reset(1) zeroes the state, hp 0, ple_prev -1, ple_token -1");
    d = diff(1, 2, L, false);
    ok(d.empty(), "G: seq_reset leaves the K/V cells" + (d.empty() ? "" : ": " + d + " differs"));
    if (!step_ok(seq_checkpoint_restore(1, cs, err), "seq_checkpoint_restore(1)")) return 3;
    seqs_[0]->owner->ple_prev[0] = P[(size_t) L - 2];   // as conversation_checkpoint_restore does from c.ids
    seqs_[0]->owner->ple_prev[1] = P[(size_t) L - 1];
    d = diff(1, 2, L, true);
    ok(d.empty(), "G: seq_checkpoint_save/reset/restore round trip byte-equal" + (d.empty() ? "" : ": " + d + " differs"));
    if (!step_ok(seq_reset(0, err), "seq_reset(0)") || !step_ok(read(P2), "second prompt read")) return 3;
    const int hpG = hp_;
    if (!step_ok(seq_checkpoint_restore(0, cs, err), "seq_checkpoint_restore(0)") || !step_ok(seq_copy(1, 0, L, false, err), "seq_copy_kv(1, 0)"))
        return 3;
    ss_->ple_prev[0] = P[(size_t) L - 2];
    ss_->ple_prev[1] = P[(size_t) L - 1];
    d = diff(1, 0, L, true);
    ok(d.empty(), "G: checkpoint_restore(0) + seq_copy_kv(1 -> 0) over another prompt byte-equal (hp_ " + std::to_string(hpG) + ")" +
                      (d.empty() ? "" : ": " + d + " differs"));
    if (!step_ok(decode(L, got), "decode G")) return 3;
    d = same_dec(ref, got);
    ok(d.empty(), "G: decode after the slot's checkpoint + K/V equals the reference" + (d.empty() ? "" : ": " + d));
    // H. a copy into sequence 0 drops its pending fold (and the other parity of hp_ than F)
    {
        int32_t out[MAXT], two[2] = {P2[0], P2[1]};
        if (hp_ != hpF && !step_ok(run(1, two, L + ND, false, out, err) && commit(1, err), "parity step")) return 3;
        if (!step_ok(run(2, two, L + ND + 1, false, out, err) && commit(2, err), "T=2 window")) return 3;
    }
    pending(true, "H: a T=2 window's commit leaves a fold pending");
    const int hpH = hp_;
    if (!step_ok(seq_copy(2, 0, L, true, err), "seq_copy(2, 0) over a pending fold")) return 3;
    ok(pend_fold_ == 0 && last_T_ == 0 && !commit(1, err),
       pends ? "H: the pending fold is dropped and a solo commit fails" : "H: nothing pending and a solo commit fails");
    d = diff(2, 0, L, true);
    ok(d.empty() && hpH != hpF, "H: seq_copy(2 -> 0) byte-equal at the other parity (hp_ " + std::to_string(hpH) + ")" +
                                    (d.empty() ? "" : ": " + d + " differs"));
    if (!step_ok(decode(L, got), "decode H")) return 3;
    d = same_dec(ref, got);
    ok(d.empty(), "H: decode equals the reference" + (d.empty() ? "" : ": " + d));
    // I. seq_copy_kv from sequence 0 applies its pending fold first: the same state as checkpoint_save's own flush
    {
        int32_t out[MAXT], two[2] = {x0, ref.tok[0]};
        strata::core::ConversationCheckpoint ca, cb;
        bool g = seq_copy(2, 0, L, true, err) && run(2, two, L, false, out, err) && commit(2, err);
        pending(g, "I: a fold pending in sequence 0 (T=2 window from the prompt)");
        g = g && seq_copy(0, 1, L + 2, false, err);
        ok(g && pend_fold_ == 0, pends ? "I: seq_copy_kv(0 -> 1) applied it" : "I: seq_copy_kv(0 -> 1) ran (nothing pending)");
        d = g ? diff(0, 1, L + 2, false) : "failed: " + err;
        ok(d.empty(), "I: seq_copy_kv(0 -> 1, " + std::to_string(L + 2) + " cells) byte-equal" + (d.empty() ? "" : ": " + d));
        g = g && checkpoint_save(ca, err) && seq_copy(2, 0, L, true, err) && run(2, two, L, false, out, err) && commit(2, err) &&
            checkpoint_save(cb, err);
        ok(g && ca.gdn == cb.gdn && ca.ple == cb.ple && ca.tails == cb.tails && ca.dead == cb.dead,
           "I: the state after that fold equals checkpoint_save's own (byte-equal)");
    }
    // J. a reset slot copied into sequence 0 is a fresh sequence: the prompt read again gives the reference
    if (!step_ok(seq_reset(2, err), "seq_reset(2)")) return 3;
    ok(zero_state(2), "J: seq_reset(2) zeroes the state");
    if (!step_ok(seq_copy(2, 0, 0, true, err), "seq_copy(2, 0, 0 cells)")) return 3;
    {
        const SeqView v = view(0);
        bool z = ss_->ple_prev[0] == -1 && ss_->ple_prev[1] == -1;
        for (size_t i = 0; i < v.gst->size() && z; ++i) z = is_zero((*v.gst)[i], kGst) && is_zero((*v.ghist[hp_])[i], kHist);
        ok(z, "J: sequence 0 holds the reset slot's state (zero, ple_prev -1)");
    }
    if (!step_ok(read(P), "prompt read J") || !step_ok(decode(L, got), "decode J")) return 3;
    d = same_dec(ref, got);
    ok(d.empty(), "J: reset slot -> 0, the prompt read again: decode equals the reference" + (d.empty() ? "" : ": " + d));
    // K. a full-context copy (the threaded path), byte-equal; its time
    if (!step_ok(seq_copy(0, 1, L, true, err), "seq_copy(0, 1)")) return 3;
    t0 = now_ms();
    if (!step_ok(seq_copy(1, 2, max_cells_ - 1, true, err), "seq_copy(1, 2, full)")) return 3;
    const double full_ms = now_ms() - t0;
    d = diff(1, 2, max_cells_ - 1, true);
    ok(d.empty(), "K: seq_copy(1 -> 2, " + std::to_string(max_cells_ - 1) + " cells) byte-equal" + (d.empty() ? "" : ": " + d + " differs"));
    // L. errors change nothing; who owns what
    {
        const uint64_t h0 = state_hash(0), h1 = state_hash(1);
        std::string e;
        bool r = !seq_copy(1, 1, 10, true, e) && !seq_copy(0, n + 1, 10, true, e) && !seq_copy(-1, 1, 10, true, e) &&
                 !seq_copy(0, 1, max_cells_, true, e) && !seq_copy(0, 1, -1, false, e) && !seq_reset(n + 1, e) && !seq_reset(-1, e);
        strata::core::ConversationCheckpoint bad = cs;
        bad.tails.pop_back();
        r = r && !seq_checkpoint_restore(1, bad, e) && !seq_checkpoint_restore(0, bad, e) && !seq_checkpoint_save(n + 1, bad, e);
        std::vector<strata::core::SessionState*> again(2, seqs_[0]->owner);
        r = r && init_slots(again, e) == -1;
        ok(r && state_hash(0) == h0 && state_hash(1) == h1, "L: bad sequences, cell counts, checkpoint sizes and a second init_slots "
                                                            "fail and change nothing (last: " + e + ")");
        bool own = seq_of(ss_) == 0 && seq_of(nullptr) == -1 && window_seq_of(ss_) == 0 && window_slots() == n;
        for (int q = 1; q <= n; ++q) own = own && seq_of(seqs_[(size_t) q - 1]->owner) == q && window_seq_of(seqs_[(size_t) q - 1]->owner) == q;
        ok(own, "L: seq_of / window_seq_of: main 0, slot owners 1.." + std::to_string(n) + ", others -1");
    }
    // M. the pending guard: every state writer refuses while a batch window is uncommitted
    {
        const uint64_t h0 = state_hash(0), h1 = state_hash(1);
        bpending_ = true;
        std::string e;
        int32_t out[MAXT], tk[1] = {x0}, dr[8];
        int64_t tk64[1] = {x0};
        float pr[8];
        int nd = 0;
        strata::core::ConversationCheckpoint cc;
        auto refused = [&](bool r) { const bool g = !r && e == kBatchPending; e.clear(); return g; };
        bool g = refused(run(1, tk, L, true, out, e));
        g = refused(prompt(tk64, 1, L, nullptr, e)) && g;
        g = refused(prompt_chunk(tk, 1, L, e)) && g;
        g = refused(mtp_prefill(tk, 1, L, e)) && g;
        g = refused(mtp_draft(1, tk, L, 0, 1, dr, pr, 0.f, &nd, e)) && g;
        g = refused(checkpoint_save(cc, e)) && g;
        g = refused(checkpoint_restore(cs, e)) && g;
        g = refused(seq_copy(1, 0, L, true, e)) && g;
        g = refused(seq_copy(0, 1, L, false, e)) && g;
        g = refused(seq_reset(1, e)) && g;
        g = refused(seq_checkpoint_save(1, cc, e)) && g;
        g = refused(seq_checkpoint_restore(1, cs, e)) && g;
        reset();   // logs and does nothing
        const bool pend = window_batch_pending(this);
        bpending_ = false;
        ok(g && pend && state_hash(0) == h0 && state_hash(1) == h1,
           "M: while pending, run, prompt, prompt_chunk, mtp_prefill, mtp_draft, checkpoint_save/restore and the seq_* calls "
           "refuse, reset logs, nothing changes");
    }
    // N. the prompt pieces
    {
        const int64_t pc = window_prompt_chunk(), pm = window_prompt_min_rows();
        const bool dflt = !std::getenv("STRATA_METAL_PROMPT_CHUNK") && !std::getenv("STRATA_METAL_PROMPT") && !std::getenv("STRATA_METAL_PROMPT_MIN");
        ok(pc == prompt_piece_rows() && pm == prompt_piece_min() && (stream_ || !dflt || (pc == 2048 && pm == 32)),
           "N: window_prompt_chunk " + std::to_string(pc) + ", window_prompt_min_rows " + std::to_string(pm) +
               (stream_ ? " (streamed)" : " (wrapped: 2048 and 32 by default)"));
    }
    std::fprintf(stderr, "strata metal: self-test: a copy of %lld cells %.1f ms, of %lld cells (%.2f GB) %.1f ms; all %.1f s\n",
                 (long long) L, copy_ms, (long long) (max_cells_ - 1), seq_bytes_at(max_cells_) / gb, full_ms, (now_ms() - t_all) / 1000.0);
    const std::string skips = skipped ? ": " + std::to_string(skipped) + " pending-fold checks skipped" : "";
    std::fprintf(stderr, "strata metal: batch self-test (W1): %s (%d checks, %d failed; %s%s)\n", fails ? "FAIL" : "PASS", checks,
                 fails, fold_mode.c_str(), skips.c_str());
    return fails ? 3 : 0;
}

// ================================================================================================ the hooks
namespace {
bool window_up() { return g_the_window != nullptr && g_the_window->ready(); }
}  // namespace

uint64_t window_seq_bytes(int64_t max_cells) { return seq_bytes_at(window_cells(max_cells)); }

int window_init_slots(void* w, const std::vector<strata::core::SessionState*>& slots, std::string& err) {
    if (w == nullptr) { err = kWindowNotUp; return -1; }
    return ((Window*) w)->init_slots(slots, err);
}

int window_slots() { return window_up() ? g_the_window->n_slots() : 0; }

int window_seq_of(const strata::core::SessionState* ss) { return window_up() ? g_the_window->seq_of(ss) : -1; }

bool window_seq_copy(int from_seq, int to_seq, int64_t upto, std::string& err) {
    if (!window_up()) { err = kWindowNotUp; return false; }
    return g_the_window->seq_copy(from_seq, to_seq, upto, true, err);
}

bool window_seq_copy_kv(int from_seq, int to_seq, int64_t upto, std::string& err) {
    if (!window_up()) { err = kWindowNotUp; return false; }
    return g_the_window->seq_copy(from_seq, to_seq, upto, false, err);
}

bool window_seq_reset(int seq, std::string& err) {
    if (!window_up()) { err = kWindowNotUp; return false; }
    return g_the_window->seq_reset(seq, err);
}

bool window_seq_checkpoint_save(int seq, strata::core::ConversationCheckpoint& c, std::string& err) {
    if (!window_up()) { err = kWindowNotUp; return false; }
    return g_the_window->seq_checkpoint_save(seq, c, err);
}

bool window_seq_checkpoint_restore(int seq, const strata::core::ConversationCheckpoint& c, std::string& err) {
    if (!window_up()) { err = kWindowNotUp; return false; }
    return g_the_window->seq_checkpoint_restore(seq, c, err);
}

// step W2 (the batch window: Window::run_batch / commit_batch / copy_logits_batch)
bool window_run_batch(void* /*w*/, const int* /*seqs*/, int /*S*/, const int32_t* /*tokens*/, const int64_t* /*pos*/,
                      int32_t* /*out*/, std::string& err) {
    err = kBatchWindowW2;
    return false;
}

bool window_commit_batch(void* /*w*/, const int* /*keep*/, std::string& err) {
    err = kBatchWindowW2;
    return false;
}

bool window_copy_logits_batch(void* /*w*/, int /*row*/, float* /*host*/) { return false; }

bool window_batch_pending(void* w) { return w != nullptr && ((Window*) w)->batch_pending(); }

int64_t window_prompt_chunk() { return window_up() ? g_the_window->prompt_piece_rows() : 0; }

int64_t window_prompt_min_rows() { return window_up() ? g_the_window->prompt_piece_min() : 0; }
