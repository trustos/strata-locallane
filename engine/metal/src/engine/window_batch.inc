// metal/src/engine/window_batch.inc (included by window.cpp, inside namespace strata::metal_engine, after the hooks) -
// batch slots in the Metal decode window (EN2): the Window members of docs/METAL_BATCH_SPEC.md 3.4/3.5 and the hooks
// of window_batch.h, the API contract.
//
// Sequence 0 is the window's own running state (gst_ ... pleHist_, hp_; owner ss_), untouched by anything here unless
// a call names it.  Slot b is sequence b + 1, a heap Seq of the same buffers made once by init_slots (never freed: the
// command buffers do not retain what they bind).
//
// Step W1: the sequences, their memory rule, copies, resets and checkpoints, the pending guard and the prompt-piece
// hooks.  Step W2: the batch window itself (run_batch, commit_batch, copy_logits_batch: window_run_batch ...), its
// dispatch list per S (bcache_), and the batch part of the self-test.

namespace {

constexpr const char* kBatchPending = "metal window: a batch window is not committed";
constexpr const char* kWindowNotUp = "metal window: not up";

// The state Window::init allocates per sequence at maxc cells (window_cells of the max_cells asked): 36 GDN layers
// (gst_, ghist_[0..1]); 12 QSA layers (kq_, vq_, ksc_, vsc_, tail_, dead_, pooled_); pleHist_.  The one formula behind
// window_seq_bytes, the slot rule and the self-test's check against the buffers a slot holds.  kv: a cell's K/V bytes
// (kv_cell: int8 by default, STRATA_METAL_KV4 4-bit).
constexpr uint64_t seq_bytes_kv(int64_t maxc, KvCell kv) {
    const uint64_t c = (uint64_t) maxc, mb = c / 4 + 2;
    return 36ull * (4ull * 128 * 48 * 128 + 2ull * 4 * 10240 * 3) +
           12ull * (c * (kv.k + kv.v) + kv_sc_bytes(c, kv.ks) + kv_sc_bytes(c, kv.vs) + 4ull * 4 * 128 + 4ull * 128 + 4 * mb * 128) +
           4ull * 9 * 10240;
}
static_assert(seq_bytes_kv(window_cells(65536), KvCell{512, 512, 16, 16}) == 1055459328ull, "window_batch.h: 1,055,459,328 B per slot at 65,536 cells");
uint64_t seq_bytes_at(int64_t maxc) { return seq_bytes_kv(maxc, kv_cell()); }
static_assert(kBatchMaxRows == MAXT, "window_batch.h: kBatchMaxRows is the window's MAXT");

// the per-sequence buffer sizes (Window::init)
constexpr size_t kGst = 4 * 128 * 48 * 128, kHist = 4 * 10240 * 3, kTail = 4 * 4 * 128, kDead = 4 * 128,
                 kPleHist = 4 * 9 * 10240, kPooledRow = 4 * 128;   // K/V: kv_cell (window.cpp)

// A2 (STRATA_METAL_CC_YIELD=1): the conversation cache's budget init_slots gave it, in MiB (window_cc_budget_mib); -1
// when init_slots did not decide it (the switch off, no cache, or init_slots not run): the budget asked stands.
int64_t g_cc_budget_mib = -1;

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
    const double gb = 1e9;
    const int want = (int) std::min<size_t>(slots.size(), (size_t) MAXT);
    if (const char* g = std::getenv("STRATA_METAL_SLOTS_GROW"); g && std::atoll(g) > 0) {
        grow_ = std::min(max_cells_, (std::atoll(g) + 1023) / 1024 * 1024);   // whole pages of K/V, pooled rows whole
        const char* pl = std::getenv("STRATA_METAL_SLOTS_GROW_PLAN");
        grow_plan_ = std::clamp<int64_t>(pl ? std::atoll(pl) : 65536, grow_, max_cells_);
        std::fprintf(stderr, "strata metal: batch slots: grow (STRATA_METAL_SLOTS_GROW=%lld): a slot's K/V starts at %lld cells "
                             "(%.3f GB) and grows in %lld-cell steps up to %lld (%.3f GB); the slot rules count %lld cells (%.3f GB)\n",
                     (long long) grow_, (long long) grow_, seq_bytes_at(grow_) / gb, (long long) grow_, (long long) max_cells_,
                     seq_bytes_at(max_cells_) / gb, (long long) grow_plan_, seq_bytes_at(grow_plan_) / gb);
    }
    const uint64_t per = plan_bytes();
    const double wrapped = stream_ ? 0.0 : (double) W_.bytes + (double) Wm_.bytes;
    // 2. (the memory reading, a step of its own: W2 reads before the prompt buffers too; `note`: its lines logged)
    auto read_mem = [&](bool note) {
        ArenaMem m = mem_reading();
        // 20.6 (elastic only, STRATA_METAL_SLOTS_OWN_FILE and STRATA_METAL_SLOTS_OWN_START not 0): the start's reading takes
        // the wrapped pack out of the file cache (arena_avail_own_out), as the driver's readings do from the first window on
        if (env_is("STRATA_METAL_SLOTS_ELASTIC", "1") && !env_is("STRATA_METAL_SLOTS_OWN_FILE", "0") &&
            !env_is("STRATA_METAL_SLOTS_OWN_START", "0") && wrapped > 0 && m.available > 0) {
            vm_statistics64_data_t vs;
            mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
            if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vs, &cnt) == KERN_SUCCESS) {
                const double pg = (double) vm_page_size, was = m.available, wired = (double) vs.wire_count * pg;
                if (!env_is("STRATA_METAL_SLOTS_OWN_WIRED", "0") && arena_pack_wired(wired, wrapped)) {
                    // the base for the driver's readings (OwnFileCache, 20.1): the pack wired, as at a busy reading
                    own_cache_.file_base = (double) vs.external_page_count * pg;
                    own_cache_.queue_base = (double) (vs.inactive_count + vs.speculative_count) * pg;
                    if (note)
                        std::fprintf(stderr, "strata metal: batch slots: the start's reading leaves the file cache as it is: the GPU still "
                                             "holds the wrapped pack (%.2f GB) wired (%.1f GB wired) (20.7): available %.1f GB; the base "
                                             "for the readings after it: file-backed %.2f GB, inactive + speculative %.2f GB\n",
                                     wrapped / gb, wired / gb, m.available / gb, own_cache_.file_base / gb, own_cache_.queue_base / gb);
                } else {
                    m.available = arena_avail_own_out(vs.free_count * pg, vs.purgeable_count * pg, vs.inactive_count * pg,
                                                       vs.speculative_count * pg, vs.external_page_count * pg, wrapped);
                    if (note)
                        std::fprintf(stderr, "strata metal: batch slots: the start's reading takes the wrapped pack (%.2f GB) out of the file "
                                             "cache (20.6): available %.1f -> %.1f GB (%.1f GB wired)\n", wrapped / gb, was / gb,
                                     m.available / gb, wired / gb);
                }
            }
        }
        return m;
    };
    const bool forced = env_is("STRATA_METAL_SLOTS_FORCE", "1");
    // A2 (opt-in): the conversation cache gives way to the slots - the rule runs with the cache at its floor
    // (STRATA_METAL_CC_FLOOR_MIB, default 2048), and the cache gets what is left beside the slots made (slots_fit_cc)
    double cc_floor = 2048.0 * 1048576.0;
    if (const char* e = std::getenv("STRATA_METAL_CC_FLOOR_MIB")) cc_floor = std::max(0.0, (double) std::atoll(e)) * 1048576.0;
    // 1. the prompt buffers first (wrapped): made once at the full chunk, so the measurement counts them and no later
    // prompt grows them (pc_setup re-allocates without freeing when it grows).  Streamed, they live in the arena.
    if (!stream_ && !env_is("STRATA_METAL_PROMPT", "window")) {
        int C = prompt_chunk_cap();
        const int C0 = std::min(C, 2048);
        const bool fit2 = env_is("STRATA_METAL_PROMPT_CHUNK_FIT", "2");
        if (C > C0 && (env_is("STRATA_METAL_PROMPT_CHUNK_FIT", "1") || fit2)) {
            // W2: the wide pieces (STRATA_METAL_PROMPT_CHUNK) only when every slot asked still fits beside their buffers
            // and the conversation cache keeps what it gets at 2,048 rows; else 2,048 rows, as without the variable.  The
            // rule runs on a reading made before any prompt buffer, each choice's bytes (pc_bytes) added to it as making
            // them would add them; the choice is then made and read again below, as always.  =2 (PA1's allowance): the
            // wide pieces when the cache keeps what it got at 2,048 rows without PA1 (STRATA_METAL_PROMPT_ALIAS), so
            // PA1's memory goes to the wide pieces first and the cache never gets less than before PA1
            const ArenaMem pre = read_mem(false);
            auto at = [&](int c, double& add, double& cache, bool alias = true) {
                add = pb_.C >= c ? 0.0 : (double) pc_bytes(c, alias);
                ArenaMem m = pre;
                m.allocated += add;
                if (m.proc_footprint > 0) m.proc_footprint += add;
                if (m.available > 0) m.available = std::max(1.0, m.available - add);   // (> 0: the RAM term stays on)
                const bool cy = env_is("STRATA_METAL_CC_YIELD", "1") && m.host_reserve > 0;
                const SlotCacheFit r = cy ? slots_fit_cc(m, stream_, wrapped, (double) per, want, cc_floor, forced) : SlotCacheFit{};
                cache = cy ? r.cache : m.host_reserve;
                return cy ? r.f.n : slots_fit(m, stream_, wrapped, (double) per, want).n;
            };
            double add0, addw, cache0, cachew, add0n = 0, cache0n = 0;
            const int n0 = at(C0, add0, cache0), nw = at(C, addw, cachew);
            if (fit2) at(C0, add0n, cache0n, false);
            const bool wide = nw >= want && cachew >= (fit2 ? std::min(cache0, cache0n) : cache0);
            char pa1[96] = "";
            if (fit2) std::snprintf(pa1, sizeof pa1, "; without PA1 %.2f GB, cache %.1f GB", add0n / gb, cache0n / gb);
            std::fprintf(stderr, "strata metal: batch slots: W2 (STRATA_METAL_PROMPT_CHUNK_FIT=%d): prompt pieces of %d rows (%.2f GB "
                                 "of buffers): %d of %d slots, conversation cache %.1f GB; of %d rows (%.2f GB): %d of %d, %.1f GB%s "
                                 "(available %.1f GB before the buffers) -> %d rows\n",
                         fit2 ? 2 : 1, C, addw / gb, nw, want, cachew / gb, C0, add0 / gb, n0, want, cache0 / gb, pa1,
                         pre.available / gb, wide ? C : C0);
            if (!wide) C = C0;
            g_prompt_chunk = C;
        }
        const double a0 = (double) cx_->allocated();
        if (!pc_setup(C)) {
            // (pc_setup has no failing return today - mtl::Context::alloc exits the process when Metal has no memory -
            // but a refusal here is a memory outcome, not a programming error: no slots, --batch off, the server
            // starts; -1 stays for the programming errors above)
            std::fprintf(stderr, "strata metal: batch slots: none (the prompt buffers at %d rows were not made); --batch is off\n", C);
            return 0;
        }
        std::fprintf(stderr, "strata metal: batch slots: the prompt buffers made at %d rows before the measurement (%.2f GB more, "
                             "%.2f GB allocated)\n", pb_.C, ((double) cx_->allocated() - a0) / gb, (double) cx_->allocated() / gb);
    } else if (env_is("STRATA_METAL_PROMPT_CHUNK_FIT", "1") || env_is("STRATA_METAL_PROMPT_CHUNK_FIT", "2")) {
        g_prompt_chunk = std::min(prompt_chunk_cap(), 2048);   // W2 weighs the wrapped prompt chain only: else 2,048 rows
    }
    // 2. read memory, 3. the rule (arena_budget.h)
    ArenaMem am = read_mem(true);
    const bool cc_yield = env_is("STRATA_METAL_CC_YIELD", "1") && am.host_reserve > 0;
    const SlotCacheFit cy = cc_yield ? slots_fit_cc(am, stream_, wrapped, (double) per, want, cc_floor, forced) : SlotCacheFit{};
    const SlotFit f = cc_yield ? cy.f : slots_fit(am, stream_, wrapped, (double) per, want);
    const int rule = f.n;
    const int fit = forced ? want : rule;
    // B2 (METAL_ELASTIC_B_SPEC.md 3, 4, 8): with STRATA_METAL_SLOTS_ELASTIC=1 the table keeps every slot asked; the rule's
    // slots are made now (any number, 0 or 1 too) and the driver adds the others at admission when there is room
    const bool elastic = env_is("STRATA_METAL_SLOTS_ELASTIC", "1") && want >= 2;
    const int made = fit < 2 && !elastic ? 0 : fit;
    // 5. every term, at the number asked: resident (wrapped) and anonymous sums, each against its cap
    const double slots_b = want * (double) per;
    std::string terms;
    char buf[512];
    char cc[64] = "";   // the conversation cache's budget (--conversation-cache-mib), when it is on
    if (f.reserve > 0) std::snprintf(cc, sizeof cc, " + conversation cache %.1f", f.reserve / gb);
    if (!stream_) {
        const double rs = f.res_base + slots_b + f.ple + f.margin + f.reserve;
        std::snprintf(buf, sizeof buf, "resident %.1f + %d x %.3f + n-gram %.1f + margin %.1f%s = %.1f %s cap %.1f GB; ",
                      f.res_base / gb, want, per / gb, f.ple / gb, f.margin / gb, cc, rs / gb, rs <= f.res_cap ? "<=" : ">", f.res_cap / gb);
        terms += buf;
    }
    {
        const double as = f.foot_base + slots_b + f.ple + f.arena_min + f.margin + f.reserve;
        char arena[48] = "";
        if (stream_) std::snprintf(arena, sizeof arena, " + arena %.1f", f.arena_min / gb);
        std::snprintf(buf, sizeof buf, "anonymous %.1f + %d x %.3f + n-gram %.1f%s + margin %.1f%s = %.1f %s cap %.1f GB",
                      f.foot_base / gb, want, per / gb, f.ple / gb, arena, f.margin / gb, cc, as / gb, as <= f.foot_cap ? "<=" : ">",
                      f.foot_cap / gb);
        terms += buf;
    }
    if (f.avail > 0) {   // what macOS can give now, less what it keeps (a co-resident program is counted here)
        const double ns = slots_b + f.ple + f.arena_min + f.margin + f.reserve;
        std::snprintf(buf, sizeof buf, "; RAM %d x %.3f + n-gram %.1f%s + margin %.1f%s = %.1f %s available %.1f - keep %.1f = %.1f GB",
                      want, per / gb, f.ple / gb, f.arena_min > 0 ? " + arena 2.0" : "", f.margin / gb, cc, ns / gb,
                      ns <= f.avail - f.keep ? "<=" : ">", f.avail / gb, f.keep / gb, (f.avail - f.keep) / gb);
        terms += buf;
    } else {
        terms += "; RAM: no reading (not applied)";
    }
    std::string note;
    if (forced) note = " (forced: STRATA_METAL_SLOTS_FORCE=1)";
    else if (fit == 1) note = elastic ? " (the rule allows 1)" : " (the rule allows 1; fewer than 2: none)";
    else if (fit < want) note = " (the rule allows " + std::to_string(fit) + ")";
    std::fprintf(stderr, "strata metal: batch slots: %d of %d fit (%.3f GB each at %lld cells)%s; %s [%s; allocated %.2f GB, process "
                         "%.2f GB, wrapped %.2f GB, RAM %.1f GB, GPU working set %.1f GB, available %.1f GB]\n",
                 made, want, per / gb, (long long) max_cells_, note.c_str(), terms.c_str(), stream_ ? "streamed" : "wrapped",
                 am.allocated / gb, am.proc_footprint / gb, wrapped / gb, am.phys / gb, am.working_set / gb, am.available / gb);
    // the int8 path (STRATA_METAL_MX8): its copies come after the slots (arena_budget.h mx8_fit), from what the terms
    // leave beside the slots made and the cache's floor (A2) or its whole budget (no A2); none when fewer slots are made
    // than the rows it starts from
    std::vector<const gguf::Tensor*> mx8_pick;
    double mx8_got = 0, cc_after = cc_yield ? cy.cache : 0;
    if (mx8_asked_ && !stream_) {
        const char* why = nullptr;
        if (made < mx8_min_) why = "fewer slots made than the rows it starts from";
        else {
            std::vector<double> sz;
            for (const gguf::Tensor* x : mx8_cand_) sz.push_back((double) mx8::mx8_bytes(x->type, (int) x->shape[1], (int) x->shape[0]));
            const double room = cc_yield ? cy.room : strata::metal_engine::slot_room(f, stream_, made);
            const double fl = cc_yield ? cy.floor : f.reserve, bud = cc_yield ? cy.budget : f.reserve;
            const Mx8Fit mf = mx8_fit(room, fl, bud, sz);
            for (int i : mf.picked) mx8_pick.push_back(mx8_cand_[(size_t) i]);
            mx8_got = mf.bytes;
            if (cc_yield) cc_after = mf.cache;
            double all = 0;
            for (double b : sz) all += b;
            std::fprintf(stderr, "strata metal: batch slots: the int8 copies after the slots (STRATA_METAL_MX8): %zu of %zu tensors, "
                                 "%.2f of %.2f GB, from %.2f GB left beside %d slots and the cache's %s %.2f GB\n",
                         mx8_pick.size(), mx8_cand_.size(), mf.bytes / gb, all / gb, (room - fl) / gb, made,
                         cc_yield ? "floor" : "budget", fl / gb);
        }
        if (why) std::fprintf(stderr, "strata metal: batch slots: no int8 copies (STRATA_METAL_MX8): %s (%d < %d)\n", why, made, mx8_min_);
    }
    if (cc_yield) {   // A2: the cache's budget, in whole MiB; the arena (streamed, planned next) and the driver take it from here
        const int64_t asked_mib = (int64_t) (cy.budget / 1048576.0 + 0.5), given_mib = std::min(asked_mib, (int64_t) (cc_after / 1048576.0));
        g_cc_budget_mib = given_mib;
        g_host_reserve = (double) given_mib * 1048576.0;
        const char* term = cy.bind == 0 ? "the RAM term (available - keep)" : cy.bind == 1 ? "the anonymous cap" : "the resident cap";
        char room[160];
        std::snprintf(room, sizeof room, "%s leaves %.2f GB beside %d slot%s", term, cy.room / gb, cy.made, cy.made == 1 ? "" : "s");
        std::string why;
        if (forced) why = std::string("the slots are forced (STRATA_METAL_SLOTS_FORCE=1); ") + room;
        else if (cy.made == want) why = std::string("all ") + std::to_string(want) + " slots fit beside the floor; " + room;
        else if (cy.made >= 2) why = "slot " + std::to_string(cy.made + 1) + " does not fit beside the floor; " + room;
        else why = std::string("fewer than 2 slots fit beside the floor (the rule allows ") + std::to_string(cy.f.n) + "): none; " + room;
        if (mx8_got > 0) {
            char m8[96];
            std::snprintf(m8, sizeof m8, ", %.2f GB of it to the int8 copies", mx8_got / gb);
            why += m8;
        }
        why += cy.room - mx8_got >= cy.budget ? ", the whole cache fits" : cy.room - mx8_got < cy.floor ? ", under the floor: the cache keeps its floor"
                                                                  : mx8_got > 0 ? ", the rest to the cache" : ", all of it to the cache";
        std::fprintf(stderr, "strata metal: batch slots: the conversation cache gives way (STRATA_METAL_CC_YIELD=1): %d slots made, conversation "
                             "cache %lld of %lld MiB (floor %lld MiB); why: %s\n", made, (long long) given_mib,
                     (long long) asked_mib, (long long) (cy.floor / 1048576.0 + 0.5), why.c_str());
    }
    // 4. fewer than 2: nothing allocated, no owner kept (the Metal buffers measured again against the reading); elastic: the
    // table all the same, with the 0 or 1 slot the rule allows present
    if (fit < 2 && !elastic) {
        const double a1 = (double) cx_->allocated();
        char moved[64] = "unchanged";
        if (a1 != am.allocated) std::snprintf(moved, sizeof moved, "%+.0f B since the reading", a1 - am.allocated);
        std::fprintf(stderr, "strata metal: batch slots: none allocated (%.3f GB allocated, %s)\n", a1 / gb, moved);
        return 0;
    }
    const double t0 = now_ms();
    const double a0 = (double) cx_->allocated();
    for (int q = 1; q <= fit; ++q) {
        auto s = std::make_unique<Seq>();
        const bool ok = fill_seq(*s, false, 0);
        if (!ok) { free_seq(*s); break; }   // an allocator that returns null: stop at the sequences made
        s->owner = slots[(size_t) q - 1];
        seqs_.push_back(std::move(s));
    }
    if (seqs_.size() < 2 && !elastic) {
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
    if (!mx8_pick.empty()) mx8_build(mx8_pick);
    if (elastic) {
        // B2: the table is sized to the slots asked (absent: null); the driver adds and retires slots while it serves
        const int made_n = (int) seqs_.size();
        elastic_ = true;
        owners_.assign(slots.begin(), slots.begin() + want);
        seqs_.resize((size_t) want);   // the slots not made: absent (null)
        std::fprintf(stderr, "strata metal: batch slots: elastic (STRATA_METAL_SLOTS_ELASTIC=1): a table of %d, %d present, live %.2f GB; "
                             "slots are added at admission and retired at the driver's ticks\n", want, made_n, (double) cx_->live() / gb);
    }
    if (selftest_on) {
        const int rc = selftest();
        std::fflush(nullptr);
        std::_Exit(rc);
    }
    return slots_present();
}

// One slot's buffers, in init_slots' order (36 GDN layers: gst, ghist 0/1; 12 QSA layers: kq, vq, ksc, vsc, tail, dead,
// pooled; then pleHist).  At start (run_time false) each comes from mtl::Context::alloc, zeroed (it exits the process
// when Metal has no memory).  At run time (elastic slot_add) each comes from try_alloc without the clear; the first one
// refused - or the refuse_k-th, the sim file's test refusal - stops the fill (the rest stay empty).  false: a buffer
// is missing (the caller frees the ones made).
bool Window::fill_seq(Seq& s, bool run_time, int refuse_k) {
    if (s.cap <= 0) s.cap = grow_ > 0 ? std::min(grow_, max_cells_) : max_cells_;
    const size_t MAXC = (size_t) s.cap, MB = MAXC / 4 + 2;
    const KvCell kv = kv_cell();
    bool ok = true;
    int k = 0;
    auto A = [&](size_t bytes) {
        if (!run_time) {
            mtl::Buffer b = cx_->alloc(bytes);   // zeroed; mtl::Context::alloc exits the process when Metal has no memory
            ok = ok && b.handle != nullptr;
            return b;
        }
        ++k;
        if (!ok || k == refuse_k) { ok = false; return mtl::Buffer{}; }
        mtl::Buffer b = cx_->try_alloc(bytes, false);
        ok = b.handle != nullptr;
        return b;
    };
    for (int l = 0; l < 48; ++l) {
        if (l % 4 != 3) {
            s.gst.push_back(A(kGst));
            s.ghist[0].push_back(A(kHist));
            s.ghist[1].push_back(A(kHist));
        } else {
            s.kq.push_back(A(MAXC * kv.k));
            s.vq.push_back(A(MAXC * kv.v));
            s.ksc.push_back(A(kv_sc_bytes(MAXC, kv.ks)));
            s.vsc.push_back(A(kv_sc_bytes(MAXC, kv.vs)));
            s.tail.push_back(A(kTail));
            s.dead.push_back(A(kDead));
            s.pooled.push_back(A(MB * kPooledRow));
        }
    }
    s.pleHist = A(kPleHist);
    return ok;
}

void Window::free_seq(Seq& x, bool purge) {
    for (auto* v : {&x.gst, &x.ghist[0], &x.ghist[1], &x.kq, &x.vq, &x.ksc, &x.vsc, &x.tail, &x.dead, &x.pooled})
        for (auto& b : *v) if (b.handle) { if (purge) cx_->purge(b); cx_->free(b); }
    if (x.pleHist.handle) { if (purge) cx_->purge(x.pleHist); cx_->free(x.pleHist); }
}

void Window::zero_seq_state(Seq& s) {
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

// B6 (folded into B2): the K/V, scale and pooled pages of a slot added at run time, touched on 4 helper threads (one
// byte per 16 KB page; the contents are not read before they are written, 3.3).  B1's X3: without it the first window
// that binds the slot made the whole buffer resident, 12.5 ms over the next window.
void Window::warm_start(int q) {
    if (q < 1 || q > MAXT || !present(q) || env_is("STRATA_METAL_SLOTS_WARM", "0")) return;
    warm_join(q);
    Seq& s = *seqs_[(size_t) q - 1];
    std::vector<std::pair<char*, size_t>> bufs;
    for (auto* v : {&s.kq, &s.vq, &s.ksc, &s.vsc, &s.pooled})
        for (auto& b : *v) bufs.push_back({(char*) b.ptr, b.bytes});
    auto w = std::make_unique<Warm>();
    constexpr int kThreads = 4;
    w->left = kThreads;
    w->t0 = now_ms();
    Warm* wp = w.get();
    for (int t = 0; t < kThreads; ++t)
        w->th.emplace_back([bufs, t, wp] {
            for (size_t i = (size_t) t; i < bufs.size(); i += kThreads) {
                volatile char* p = bufs[i].first;
                for (size_t o = 0; o < bufs[i].second; o += 16384) p[o] = 0;
            }
            wp->left.fetch_sub(1);
        });
    warm_[(size_t) q - 1] = std::move(w);
}

void Window::warm_join(int q) {
    if (q == 0) {
        for (int k = 1; k <= MAXT; ++k) warm_join(k);
        return;
    }
    if (q < 1 || q > MAXT || !warm_[(size_t) q - 1]) return;
    Warm& w = *warm_[(size_t) q - 1];
    const bool done = w.left.load() == 0;
    const double t = now_ms();
    for (auto& th : w.th) th.join();
    std::fprintf(stderr, "strata metal: batch slots: slot %d's pages touched (%.0f ms after its add; %s)\n", q - 1, now_ms() - w.t0,
                 done ? "done before its first use" : ("its first use waited " + std::to_string((int) (now_ms() - t)) + " ms").c_str());
    warm_[(size_t) q - 1].reset();
}

double Window::warm_us() const {
    double us = 0;
    for (int k = 0; k < MAXT; ++k)
        if (warm_[(size_t) k] && warm_[(size_t) k]->left.load() > 0)
            us += std::max(0.0, (double) seq_bytes_at(seqs_[(size_t) k]->cap) - kSlotStateBytes);
    return us;
}

uint64_t Window::plan_bytes() const { return seq_bytes_at(grow_ > 0 ? grow_plan_ : max_cells_); }

// R-AUTO A3.1 (/health's holdable): F, the bytes of a full conversation's slot - STRATA_METAL_SLOTS_FULL cells, else the
// slot rules' plan (65,536 cells with growing slots, the window's max without) - and what the present slots hold now, each
// counted up to F (a seed grows to F under its conversation; a slot past F holds one conversation)
uint64_t Window::full_bytes() const {
    static const int64_t cells = [] { const char* f = std::getenv("STRATA_METAL_SLOTS_FULL"); return f ? std::atoll(f) : 0; }();
    return cells > 0 ? seq_bytes_at(std::clamp<int64_t>(cells, 4096, max_cells_)) : plan_bytes();
}

uint64_t Window::slots_bytes(uint64_t full) const {
    uint64_t sum = 0;
    for (int k = 0; k < MAXT; ++k)
        if (present(k + 1)) sum += std::min(seq_bytes_at(seqs_[(size_t) k]->cap), full);
    return sum;
}

// STRATA_METAL_SLOTS_GROW: slot q's K/V, scale and pooled buffers made to hold at least `cells` cells (whole G-cell steps,
// at most max_cells_).  keep: the cells it holds are copied into the new buffers (a slot growing under its conversation);
// otherwise its K/V is about to be overwritten (seq_copy into it from 0) - nothing is copied, and a slot two steps or more
// bigger than it needs is made smaller.  Every new buffer is made before an old one is freed, so a refusal (false, err
// set) leaves the slot as it was.  Off, or sequence 0: true (the callers check max_cells_ themselves).
bool Window::seq_fit(int q, int64_t cells, bool keep, std::string& err) {
    if (grow_ <= 0 || q < 1 || !present(q)) return true;
    Seq& s = *seqs_[(size_t) q - 1];
    const int64_t want = std::min(max_cells_, std::max<int64_t>(grow_, (cells + grow_ - 1) / grow_ * grow_));
    if (want == s.cap || (want < s.cap && (keep || s.cap - want < 2 * grow_))) return true;
    warm_join(q);
    const double t0 = now_ms(), gb = 1e9;
    const uint64_t live0 = cx_->live();
    const size_t C = (size_t) want, MB = C / 4 + 2;
    const KvCell kv = kv_cell();
    std::vector<mtl::Buffer> nb;
    nb.reserve(s.kq.size() * 5);
    for (size_t j = 0; j < s.kq.size(); ++j)
        for (size_t bytes : {C * kv.k, C * kv.v, kv_sc_bytes(C, kv.ks), kv_sc_bytes(C, kv.vs), MB * kPooledRow}) {
            nb.push_back(cx_->try_alloc(bytes, false));
            if (nb.back().handle == nullptr) {
                for (auto& b : nb) if (b.handle) cx_->free(b);
                refused_ms_ = now_ms();
                err = "metal window: slot " + std::to_string(q - 1) + "'s K/V for " + std::to_string(want) + " cells: Metal has no memory";
                std::fprintf(stderr, "strata metal: batch slots: slot %d (sequence %d): Metal refused K/V for %lld cells (%lld held)\n",
                             q - 1, q, (long long) want, (long long) s.cap);
                return false;
            }
        }
    const size_t kc = keep ? (size_t) std::min(s.cap, want) : 0, kr = std::min((size_t) s.cap / 4 + 2, MB);
    CopyJobs cj;
    if (kc > 0)
        for (size_t j = 0; j < s.kq.size(); ++j) {
            cj.add(nb[j * 5 + 0], s.kq[j], kc * kv.k);
            cj.add(nb[j * 5 + 1], s.vq[j], kc * kv.v);
            cj.add(nb[j * 5 + 2], s.ksc[j], kc * kv.ks);
            cj.add(nb[j * 5 + 3], s.vsc[j], kc * kv.vs);
            cj.add(nb[j * 5 + 4], s.pooled[j], kr * kPooledRow);
        }
    cj.run();
    for (size_t j = 0; j < s.kq.size(); ++j) {
        mtl::Buffer* old[5] = {&s.kq[j], &s.vq[j], &s.ksc[j], &s.vsc[j], &s.pooled[j]};
        for (int i = 0; i < 5; ++i) {
            cx_->purge(*old[i]);
            cx_->free(*old[i]);
            *old[i] = nb[j * 5 + (size_t) i];
        }
    }
    std::fprintf(stderr, "strata metal: batch slots: slot %d (sequence %d) K/V %lld -> %lld cells (%+.3f GB, %s) in %.1f ms; live %.2f GB\n",
                 q - 1, q, (long long) s.cap, (long long) want, ((double) cx_->live() - (double) live0) / gb,
                 keep ? ("its " + std::to_string(kc) + " cells copied").c_str() : "nothing copied: it is overwritten next",
                 now_ms() - t0, (double) cx_->live() / gb);
    s.cap = want;
    return true;
}

// ---- elastic slots (STRATA_METAL_SLOTS_ELASTIC=1; docs/METAL_ELASTIC_B_SPEC.md 3.3, 4.5, 5.1)
namespace {
constexpr const char* kNotElastic = "metal window: the slots are not elastic (STRATA_METAL_SLOTS_ELASTIC=1)";
double env_num(const char* name, double dflt) {
    const char* e = std::getenv(name);
    return e && *e ? std::atof(e) : dflt;
}
// B5 (6.4): macOS's memory-pressure events, registered by window_pressure_watch (the driver, elastic slots only); never
// freed (its queue may run until the process ends).  Written once on the main thread, before any read.
PressureSource* g_pressure = nullptr;
// macOS's memory pressure (kern.memorystatus_vm_pressure_level): 1 normal, 2 warn, 4 critical; 1 when unreadable
int pressure_level() {
    int lvl = 0;
    size_t len = sizeof lvl;
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &lvl, &len, nullptr, 0) != 0 || lvl < 1) return 1;
    return lvl;
}
}  // namespace

int Window::slots_present() const {
    int k = 0;
    for (const auto& x : seqs_) k += x != nullptr;
    return k;
}

bool Window::owner_absent(const strata::core::SessionState* ss) const {
    if (!elastic_ || ss == nullptr) return false;
    for (size_t q = 0; q < owners_.size() && q < seqs_.size(); ++q)
        if (owners_[q] == ss && !seqs_[q]) return true;
    return false;
}

// STRATA_METAL_SLOTS_SIM (test only): lines "keep_gb <x>", "level <1|2|4>", "refuse_alloc <k>"; read again only when the
// file's inode, size or mtime changed (a missing file: everything unset).  refuse_alloc is taken by the next slot_add.
void Window::sim_read() {
    const char* f = std::getenv("STRATA_METAL_SLOTS_SIM");
    if (f == nullptr || *f == 0) return;
    struct stat st;
    if (stat(f, &st) != 0) {
        if (sim_.size >= 0) std::fprintf(stderr, "strata metal: batch slots: the sim file %s is gone: keep, level and refusals unset\n", f);
        sim_ = ElasticSim{};
        return;
    }
    const int64_t mt = (int64_t) st.st_mtimespec.tv_sec * 1000000000ll + st.st_mtimespec.tv_nsec;
    if ((uint64_t) st.st_ino == sim_.ino && (int64_t) st.st_size == sim_.size && mt == sim_.mtime_ns) return;
    ElasticSim x;
    x.ino = (uint64_t) st.st_ino;
    x.size = (int64_t) st.st_size;
    x.mtime_ns = mt;
    if (std::FILE* fp = std::fopen(f, "r")) {
        char line[256], key[64];
        double v = 0;
        while (std::fgets(line, sizeof line, fp))
            if (std::sscanf(line, "%63s %lf", key, &v) == 2) {
                const std::string k = key;
                if (k == "keep_gb") x.keep_gb = v;
                else if (k == "level") x.level = (int) v;
                else if (k == "refuse_alloc") x.refuse_alloc = (int) v;
            }
        std::fclose(fp);
    }
    sim_ = x;
    std::fprintf(stderr, "strata metal: batch slots: the sim file %s: keep_gb %.2f, level %d, refuse_alloc %d\n", f, sim_.keep_gb,
                 sim_.level, sim_.refuse_alloc);
}

int Window::slot_add(int q, std::string& err) {
    if (!elastic_) { err = kNotElastic; return -1; }
    if (bpending_) { err = kBatchPending; return -1; }
    if (q < 1 || q > n_slots()) { err = "metal window: slot_add: no slot sequence " + std::to_string(q) + " (1.." + std::to_string(n_slots()) + ")"; return -1; }
    if (present(q)) { err = "metal window: slot_add: sequence " + std::to_string(q) + " is present"; return -1; }
    if (owners_[(size_t) q - 1] == nullptr) { err = "metal window: slot_add: sequence " + std::to_string(q) + " has no session"; return -1; }
    sim_read();
    const int refuse = sim_.refuse_alloc;
    sim_.refuse_alloc = 0;   // once
    const double gb = 1e9, t0 = now_ms();
    const uint64_t live0 = cx_->live(), per = plan_bytes();
    auto s = std::make_unique<Seq>();
    if (!fill_seq(*s, true, refuse)) {
        free_seq(*s);
        refused_ms_ = now_ms();
        const bool moved = cx_->live() != live0;
        if (!refusing_)
            std::fprintf(stderr, "strata metal: batch slots: slot %d (sequence %d): Metal refused its memory (%.3f GB)%s; present %d of %d, "
                                 "live %.2f GB%s; no add for %.0f s\n", q - 1, q, per / gb, refuse > 0 ? " (the sim file's refuse_alloc)" : "",
                         slots_present(), n_slots(), (double) cx_->live() / gb, moved ? " (CHANGED)" : " (unchanged)",
                         env_num("STRATA_METAL_SLOTS_REFUSAL_BACKOFF_S", 10));
        refusing_ = true;
        err = "metal window: slot_add: Metal has no memory for sequence " + std::to_string(q);
        return 0;
    }
    refusing_ = false;
    zero_seq_state(*s);
    s->owner = owners_[(size_t) q - 1];
    s->owner->ple_prev[0] = s->owner->ple_prev[1] = -1;
    s->owner->ple_token = -1;
    seqs_[(size_t) q - 1] = std::move(s);
    warm_start(q);
    std::fprintf(stderr, "strata metal: batch slots: slot %d (sequence %d) added (%.3f GB, K/V not cleared%s) in %.1f ms; present %d of %d, "
                         "live %.2f GB\n", q - 1, q, (double) (cx_->live() - live0) / gb, warm_[(size_t) q - 1] ? ", its pages touched on 4 helpers" : "",
                 now_ms() - t0, slots_present(), n_slots(), (double) cx_->live() / gb);
    return 1;
}

int Window::slot_retire(int q, std::string& err, bool purge) {
    if (!elastic_) { err = kNotElastic; return -1; }
    if (bpending_) { err = kBatchPending; return -1; }
    if (q < 1 || q > n_slots()) { err = "metal window: slot_retire: no slot sequence " + std::to_string(q) + " (1.." + std::to_string(n_slots()) + ")"; return -1; }
    if (!present(q)) { err = "metal window: slot_retire: sequence " + std::to_string(q) + " is absent"; return -1; }
    const double gb = 1e9;
    warm_join(q);
    const uint64_t live0 = cx_->live();
    free_seq(*seqs_[(size_t) q - 1], purge);   // the command buffers are synchronous: no window holds these buffers now
    seqs_[(size_t) q - 1].reset();
    std::fprintf(stderr, "strata metal: batch slots: slot %d (sequence %d) retired (%.3f GB%s); present %d of %d, live %.2f GB\n", q - 1, q,
                 (double) (live0 - cx_->live()) / gb, purge ? ", pages purged first" : "", slots_present(), n_slots(), (double) cx_->live() / gb);
    return 1;
}

// The run-time reading (5.1): mem_reading, the sim file's keep, the live Metal bytes, macOS's level (or the sim file's,
// whichever is higher), the refusal back-off, then elastic_plan.  The caller has set the cache's fields, idle and us.
bool Window::slot_room(ElasticIn& in, ElasticPlan& plan, std::string& err) {
    if (!elastic_) { err = kNotElastic; return false; }
    sim_read();
    in.m = mem_reading();
    if (sim_.keep_gb >= 0) in.m.keep_gb = sim_.keep_gb;
    in.live = (double) cx_->live();
    in.streamed = stream_;
    in.wrapped = stream_ ? 0.0 : (double) W_.bytes + (double) Wm_.bytes;
    if (in.own_out) {   // 20.1: the wrapped pack's own pages out of the file cache (OwnFileCache), from the same counters
        vm_statistics64_data_t vs;
        mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
        static const mach_port_t host = mach_host_self();   // once: each call takes a send right
        if (host_statistics64(host, HOST_VM_INFO64, (host_info64_t) &vs, &cnt) == KERN_SUCCESS) {
            const double pg = (double) vm_page_size;
            static const bool start_whole = !env_is("STRATA_METAL_SLOTS_OWN_START", "0");
            static const bool start_wired = !env_is("STRATA_METAL_SLOTS_OWN_WIRED", "0");
            own_cache_.start_whole = start_whole;
            own_cache_.start_wired = start_wired;
            const bool first = own_cache_.file_base < 0;
            in.file = (double) vs.external_page_count * pg;
            in.m.available = own_cache_.avail(vs.free_count * pg, vs.purgeable_count * pg, vs.inactive_count * pg,
                                              vs.speculative_count * pg, in.file, in.wrapped, in.gpu_busy,
                                              (double) vs.wire_count * pg);
            in.own = own_cache_.own_file;
            if (first && own_cache_.file_base >= 0)
                std::fprintf(stderr, "strata metal: elastic: the reading's base (a window just ran, the pack wired): file-backed "
                                     "%.2f GB, inactive + speculative %.2f GB; idle readings take the rise above it, at most the "
                                     "pack's %.2f GB, out of the file cache (20.1)\n", own_cache_.file_base / kGB,
                             own_cache_.queue_base / kGB, in.wrapped / kGB);
        }
    }
    in.per = (double) plan_bytes();
    in.full = (double) full_bytes();
    in.slots_bytes = (double) slots_bytes((uint64_t) in.full);
    in.present = slots_present();
    in.range = n_slots();
    in.us += warm_us();   // a slot whose pages are being touched: promised, not all of it in the reading yet
    in.level = std::max(in.level, std::max(pressure_level(), sim_.level));   // in.level: the caller's (B5's swap-out rule)
    if (g_pressure) in.level = std::max(in.level, g_pressure->level.load(std::memory_order_relaxed));   // B5: the last event's
    in.backoff = refused_ms_ >= 0 && now_ms() - refused_ms_ < 1000.0 * env_num("STRATA_METAL_SLOTS_REFUSAL_BACKOFF_S", 10);
    in.add_hyst = env_num("STRATA_METAL_SLOTS_ADD_HYST_GB", 1.0) * kGB;
    in.retire_hyst = env_num("STRATA_METAL_SLOTS_RETIRE_HYST_GB", 1.0) * kGB;
    plan = elastic_plan(in);
    return true;
}

int Window::seq_of(const strata::core::SessionState* ss) const {
    if (ss == nullptr) return -1;
    if (ss == ss_) return 0;
    for (size_t q = 0; q < seqs_.size(); ++q)
        if (seqs_[q] && seqs_[q]->owner == ss) return (int) q + 1;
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
    if (!seq_ok(from) || !seq_ok(to) || from == to) {
        err = "metal window: seq_copy from " + std::to_string(from) + " to " + std::to_string(to) + ": no such pair (" +
              std::to_string(n) + " slots)";
        return false;
    }
    if (upto < 0 || upto >= max_cells_) { err = "metal window: seq_copy: " + std::to_string(upto) + " cells is out of range"; return false; }
    if (upto > seq_cap(from)) { err = "metal window: seq_copy: " + std::to_string(upto) + " cells from a slot that holds " + std::to_string(seq_cap(from)); return false; }
    // STRATA_METAL_SLOTS_GROW: room for the cells and a quarter step of decoding (state=false keeps the K/V past them)
    if (!seq_fit(to, upto + grow_ / 4, !state, err)) return false;
    warm_join(from);
    warm_join(to);
    if (from == 0 || (to == 0 && !state)) flush_fold();   // the state the copy reads (or keeps) is the folded one
    else if (to == 0) pend_fold_ = 0;                     // replaced: the pending fold is dropped
    const SeqView a = view(from), b = view(to);
    const size_t cells = (size_t) upto, MB = (size_t) max_cells_ / 4 + 2;
    const size_t prow = std::min(MB, cells / 4 + 1);
    const KvCell kv = kv_cell();
    CopyJobs cj;
    for (size_t j = 0; j < a.kq->size(); ++j) {
        cj.add((*b.kq)[j], (*a.kq)[j], cells * kv.k);
        cj.add((*b.vq)[j], (*a.vq)[j], cells * kv.v);
        cj.add((*b.ksc)[j], (*a.ksc)[j], cells * kv.ks);
        cj.add((*b.vsc)[j], (*a.vsc)[j], cells * kv.vs);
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
    if (!seq_ok(q)) { err = "metal window: seq_reset: no sequence " + std::to_string(q); return false; }
    warm_join(q);
    if (q == 0) {
        reset();
    } else {
        zero_seq_state(*seqs_[(size_t) q - 1]);
    }
    strata::core::SessionState* o = view(q).owner;
    o->ple_prev[0] = o->ple_prev[1] = -1;
    o->ple_token = -1;
    return true;
}

bool Window::seq_checkpoint_save(int q, strata::core::ConversationCheckpoint& c, std::string& err) {
    if (bpending_) { err = kBatchPending; return false; }
    if (!seq_ok(q)) { err = "metal window: seq_checkpoint_save: no sequence " + std::to_string(q); return false; }
    if (q == 0) return checkpoint_save(c, err);
    warm_join(q);
    const SeqView v = view(q);
    const int h = *v.hp;
    const size_t gp = gdn_ckpt_bytes(kGst);   // gdn_pack.h
    c.gdn.resize(v.gst->size() * (gp + kHist));
    for (size_t i = 0; i < v.gst->size(); ++i) {
        gdn_pack(c.gdn.data() + i * (gp + kHist), (*v.gst)[i].ptr, kGst);
        std::memcpy(c.gdn.data() + i * (gp + kHist) + gp, (*v.ghist[h])[i].ptr, kHist);
    }
    c.ple.assign((const uint8_t*) v.pleHist->ptr, (const uint8_t*) v.pleHist->ptr + kPleHist);
    c.tails.resize(v.tail->size() * kCkptTail);   // the portable layout (window_batch.h): tail slots 0..2
    c.dead.resize(v.dead->size() * kDead);
    for (size_t j = 0; j < v.tail->size(); ++j) {
        std::memcpy(c.tails.data() + j * kCkptTail, (*v.tail)[j].ptr, kCkptTail);
        std::memcpy(c.dead.data() + j * kDead, (*v.dead)[j].ptr, kDead);
    }
    ckpt_block_pos(c, v.tail->size());
    return true;
}

bool Window::seq_checkpoint_restore(int q, const strata::core::ConversationCheckpoint& c, std::string& err) {
    if (bpending_) { err = kBatchPending; return false; }
    if (!seq_ok(q)) { err = "metal window: seq_checkpoint_restore: no sequence " + std::to_string(q); return false; }
    if (q == 0) return checkpoint_restore(c, err);
    warm_join(q);
    const SeqView v = view(q);
    const size_t gp = gdn_ckpt_bytes(kGst);
    if (c.gdn.size() != v.gst->size() * (gp + kHist) || c.ple.size() != kPleHist || c.tails.size() != v.tail->size() * kCkptTail ||
        c.dead.size() != v.dead->size() * kDead || c.block_pos.size() != v.tail->size() * kCkptBlockPos) {
        err = "metal window: the checkpoint is not this engine's (sizes differ)";
        return false;
    }
    const int h = *v.hp;
    for (size_t i = 0; i < v.gst->size(); ++i) {
        gdn_unpack((*v.gst)[i].ptr, c.gdn.data() + i * (gp + kHist), kGst);
        std::memcpy((*v.ghist[h])[i].ptr, c.gdn.data() + i * (gp + kHist) + gp, kHist);
    }
    std::memcpy(v.pleHist->ptr, c.ple.data(), kPleHist);
    for (size_t j = 0; j < v.tail->size(); ++j) {
        std::memcpy((*v.tail)[j].ptr, c.tails.data() + j * kCkptTail, kCkptTail);   // slots 0..2 (slot 3 is written first)
        std::memcpy((*v.dead)[j].ptr, c.dead.data() + j * kDead, kDead);
    }
    return true;
}

// CC (#2502 B4/B3): the K/V a QSA state stands for (window_kv_of).  The draft layer's state is the one
// window_mtp_kv_bind registered (compared by address only).
namespace {
const strata::core::QsaState* g_mtp_kv = nullptr;
}  // namespace

int Window::kv_of(const strata::core::QsaState* st, WindowKv& out, std::string& err) {
    if (st == nullptr) return 0;
    if (st == g_mtp_kv) {
        if (bpending_) { err = kBatchPending; return -1; }
        if (!mtp_on_ || mkq_.empty()) { err = "metal window: the draft layer is not loaded"; return -1; }
        out = WindowKv{mkq_[0].ptr, mvq_[0].ptr, mksc_[0].ptr, mvsc_[0].ptr, nullptr, max_cells_, 0,
                       {mkq_[0].bytes, mvq_[0].bytes, mksc_[0].bytes, mvsc_[0].bytes, 0}};
        return 1;
    }
    for (int q = 0; q <= n_slots(); ++q) {
        if (!seq_ok(q)) continue;   // an absent slot (elastic): nothing behind it
        const SeqView v = view(q);
        const strata::core::SessionState* o = v.owner;
        if (o == nullptr || o->qsa_states == nullptr || o->qsa_alloc <= 0) continue;
        const strata::core::QsaState* first = o->qsa_states + o->qsa_ord0;
        if (st < first || st >= first + o->qsa_alloc) continue;
        const size_t k = (size_t) (st - o->qsa_states);   // the global QSA ordinal: the window's QSA layer k
        if (k >= v.kq->size()) { err = "metal window: QSA state " + std::to_string(k) + " is past the window's layers"; return -1; }
        if (bpending_) { err = kBatchPending; return -1; }
        warm_join(q);
        out = WindowKv{(*v.kq)[k].ptr, (*v.vq)[k].ptr, (*v.ksc)[k].ptr, (*v.vsc)[k].ptr, (*v.pooled)[k].ptr, seq_cap(q),
                       seq_cap(q) / 4 + 2,
                       {(*v.kq)[k].bytes, (*v.vq)[k].bytes, (*v.ksc)[k].bytes, (*v.vsc)[k].bytes, (*v.pooled)[k].bytes}};
        return 1;
    }
    return 0;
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

// ================================================================================================ the batch window
// docs/METAL_BATCH_SPEC.md 1.2: a window of S rows, row s one token of sequence seqs[s] at its own cell.  Each row's
// arithmetic is the solo one-token window's: the row-independent work (the embedding, the PLE projections and norms,
// every gemv, the hyper-connection reads, the MoE, the head, the argmax) runs once over the S rows (the weights read
// once); the work on per-sequence state (gdn_step, the QSA chain, ple_conv_add) runs as one-token dispatches per row,
// reading the row's scratch through offsets (row s uses the bytes solo row s would) and its sequence's state through
// rb_[s].  Each such stage's row 0 sits behind the barrier, rows 1.. beside it, so the barriers are those of the solo
// one-token window at the same selection: the window selects (score and top-k for every row: 5 QSA stages a layer) when
// any row's context passes the 2051-cell budget or STRATA_METAL_FUSE=0, else it skips them as the solo window does (3).
// The per-row dispatches are the only extra: (S - 1) per stage, and S - 1 ple_conv_add.

namespace {
// the per-row scratch strides in bytes (one token of the solo window's buffers)
constexpr size_t kRowQkv = 10240 * 4, kRowAB = 48 * 4, kRowZ = 6144 * 4, kRowQfull = 12288 * 4, kRow512 = 512 * 4,
                 kRowIkr = 128 * 4, kRowQcur = 24 * 256 * 4, kRowQidx = 4 * 128 * 4, kRowQids = 2051 * 4,
                 kRowPart = (size_t) 33 * 24 * 258 * 4, kRowHcd = (size_t) HC * N * 4;
}  // namespace

// one layer of the batch window (layer()'s dispatch plan with per-row state dispatches); the QsaArgs positions are
// patched by run_batch on every run (kinds as the solo window's rec_: 0 prep/top-k/attn, 1 merge, 2 score).  sel: the
// rows select their cells (score + top-k); else they read qids_' identity rows, as the solo window within the budget
// rows by sequence (S4): sequence g's L.n[g] rows from row L.base[g] run its per-sequence dispatches as the solo T = n
// window's at that row base; with one row each, g is the row
void Window::batch_layer(std::vector<mtl::Dispatch>& ds, int l, const BLay& L, bool sel) {
    const int S = L.S;
    const std::string b = "blk." + std::to_string(l) + ".";
    gr_read(ds, b + "hc_attn", l > 0 && !(l == 1 && ple_on_), XA_, false, S);
    if (l % 4 != 3) {
        const int gi = l - l / 4;
        const size_t g = (size_t) gi;
        const size_t o_qkv = g * MAXT * 10240 * 4, o_ab = g * MAXT * 48 * 4, o_z = g * MAXT * 6144 * 4;
        gemv(ds, T(b + "attn_qkv.weight"), XA_, qkvL_, 10240, S, o_qkv);
        nb_ = true;
        gemv(ds, T(b + "attn_gate.weight"), XA_, zL_, 6144, S, o_z);
        nb_ = true;
        gemv(ds, T(b + "ssm_alpha.weight"), XA_, alL_, 48, S, o_ab);
        nb_ = true;
        gemv(ds, T(b + "ssm_beta.weight"), XA_, beL_, 48, S, o_ab);
        // one token, committed in the step (the solo one-token window's cm = 1); the history ping-pong turns per
        // sequence after the window (run_batch).  More rows (S4): the solo T = n verify (cm 0), folded by commit_batch
        for (int q = 0; q < L.G; ++q) {
            const int s = L.base[q], nt = L.n[q];
            const size_t r = (size_t) s;
            const GdnArgs a{16, 48, 10240, nt == 1 ? 1u : 0u, eps_, fuse_ ? (uint32_t) (MAXT * 6144) : 0u};
            const std::string nm = "gdn_step#" + std::to_string(nt);
            mtl::Dispatch d;
            if (s == 0) {
                d.p = P(lgdn_, "gdn_step", x16rc(mtl::Constants().i(2, nt)), x16rk(nm));   // the solo window's pipeline
            } else {
                // GDN_ROW0 = s (function constant 25): its output rows start at row s.  Unchecked in the kernel: row
                // base + tokens must stay within the MAXT rows of a plane
                if (s < 1 || s + nt > MAXT) { std::fprintf(stderr, "strata metal: gdn_step row base %d\n", s); std::abort(); }
                d.p = P(lgdn_, "gdn_step", x16rc(mtl::Constants().i(2, nt).i(25, s)), x16rk(nm + "#r" + std::to_string(s)));
            }
            d.args = {mtl::Arg::B(rb_[q].gst[g]), mtl::Arg::B(rb_[q].gin[g]), mtl::Arg::B(qkvL_, o_qkv + r * kRowQkv),
                      mtl::Arg::B(alL_, o_ab + r * kRowAB), mtl::Arg::B(beL_, o_ab + r * kRowAB), mtl::Arg::B(zL_, o_z + r * kRowZ),
                      mtl::Arg::B(W_, T(b + "ssm_conv1d.weight").offset),
                      mtl::Arg::B(W_, T(b + "ssm_dt.bias").offset), mtl::Arg::B(W_, T(b + "ssm_a").offset),
                      mtl::Arg::B(W_, T(b + "ssm_norm.weight").offset), mtl::Arg::B(fuse_ ? XY_.b : yg_), mtl::Arg::V(a),
                      mtl::Arg::B(rb_[q].gout[g])};
            d.grid[0] = 48;
            d.tg[0] = 512;
            nb_ = q > 0;
            push(ds, d);
        }
        if (!fuse_) xprep(ds, yg_, XY_, 6144);
        gemv(ds, T(b + "ssm_out.weight"), XY_, bo_, N, S);
    } else {
        const size_t qi = (size_t) (l / 4);
        gemv(ds, T(b + "attn_q.weight"), XA_, qfull_, 12288, S);
        nb_ = true;
        gemv(ds, T(b + "attn_k.weight"), XA_, kcur_, 512, S);
        nb_ = true;
        gemv(ds, T(b + "attn_v.weight"), XA_, vcur_, 512, S);
        nb_ = true;
        gemv(ds, T(b + "indexer.q_proj.weight"), XA_, iqr_, 512, S);
        nb_ = true;
        // the raw indexer keys in this QSA layer's slice of ikr_, as layer() (one layout for every window: the solo
        // verify path's tail repair in commit() reads the slices; a batch window leaves last_T_ = 0, so no commit()
        // follows it, but it no longer depends on that)
        const size_t ikr_off = qi * MAXT * kRowIkr;
        gemv(ds, T(b + "indexer.k_proj.weight"), XA_, ikr_, 128, S, ikr_off);
        const QsaArgs a{0, 0, (uint32_t) max_cells_, 1, eps_};   // pos0 patched per row
        QsaArgs am = a;
        am.n_tok = MAXT;   // the merge's plane stride
        const size_t rowS = ((size_t) max_cells_ / 4 + 2) * 4;   // scores_: the kernels' t * (max_cells / 4 + 2)
        auto rec = [&](int kind, int q) {
            brec_->c.qsa.push_back({(int) ds.size() - 1, kind});
            brec_->qrow.push_back(q);
        };
        // the stages row-major inside, stage-major outside: each stage's row 0 behind a barrier, rows 1.. beside it
        for (int q = 0; q < L.G; ++q) {   // K/V cell pos[s], the tail, pooled and dead rows of the row's sequence
            const int s = L.base[q], nt = L.n[q];
            const size_t r = (size_t) s;
            mtl::Dispatch d;
            d.p = P(lqsa_, "qsa_prep", {}, "qsa_prep");   // plain RoPE: the batch rows are text-only
            d.args = {mtl::Arg::B(qfull_, r * kRowQfull), mtl::Arg::B(kcur_, r * kRow512), mtl::Arg::B(vcur_, r * kRow512),
                      mtl::Arg::B(iqr_, r * kRow512), mtl::Arg::B(ikr_, ikr_off + r * kRowIkr),
                      mtl::Arg::B(W_, T(b + "attn_q_norm.weight").offset), mtl::Arg::B(W_, T(b + "attn_k_norm.weight").offset),
                      mtl::Arg::B(W_, T(b + "indexer.q_norm.weight").offset), mtl::Arg::B(W_, T(b + "indexer.k_norm.weight").offset),
                      mtl::Arg::B(cs_), mtl::Arg::B(qcur_, r * kRowQcur), mtl::Arg::B(qidx_, r * kRowQidx),
                      mtl::Arg::B(rb_[q].kq[qi]), mtl::Arg::B(rb_[q].vq[qi]), mtl::Arg::B(rb_[q].ksc[qi]), mtl::Arg::B(rb_[q].vsc[qi]),
                      mtl::Arg::B(rb_[q].tail[qi]), mtl::Arg::B(rb_[q].dead[qi]), mtl::Arg::B(rb_[q].pooled[qi]), mtl::Arg::V(a),
                      mtl::Arg::B(mrope_)};
            d.grid[0] = 33;
            d.grid[1] = (uint32_t) nt;
            d.tg[0] = 256;
            nb_ = q > 0;
            push(ds, d);
            rec(0, q);
        }
        // the score and the top-k when the window selects (a row within 2051 cells gets the identity from qsa_topk2,
        // the ids the solo window reads from qids_ there: the same ids, bitwise)
        for (int q = 0; q < L.G && sel; ++q) {
            const int s = L.base[q], nt = L.n[q];
            const size_t r = (size_t) s;
            mtl::Dispatch d;
            d.p = P(lqsa_, "qsa_score", {}, "qsa_score");
            d.args = {mtl::Arg::B(qidx_, r * kRowQidx), mtl::Arg::B(rb_[q].pooled[qi]), mtl::Arg::B(rb_[q].dead[qi]),
                      mtl::Arg::B(scores_, r * rowS), mtl::Arg::V(a)};
            d.grid[0] = 1;   // patched: ((pos + n) / 4 + 1 + 7) / 8
            d.grid[1] = (uint32_t) nt;
            d.tg[0] = 256;
            nb_ = q > 0;
            push(ds, d);
            rec(2, q);
        }
        for (int q = 0; q < L.G && sel; ++q) {
            const int s = L.base[q], nt = L.n[q];
            const size_t r = (size_t) s;
            mtl::Dispatch d;
            d.p = P(lqsa_, "qsa_topk2", {}, "qsa_topk");
            d.args = {mtl::Arg::B(scores_, r * rowS), mtl::Arg::B(qids_, r * kRowQids), mtl::Arg::V(a)};
            d.grid[0] = (uint32_t) nt;
            d.tg[0] = 1024;
            nb_ = q > 0;
            push(ds, d);
            rec(0, q);
        }
        for (int q = 0; q < L.G; ++q) {
            const int s = L.base[q], nt = L.n[q];
            const size_t r = (size_t) s;
            mtl::Dispatch d;
            d.p = P(lqsa_, "qsa_attn", {}, "qsa_attn");
            d.args = {mtl::Arg::B(qcur_, r * kRowQcur), mtl::Arg::B(rb_[q].kq[qi]), mtl::Arg::B(rb_[q].vq[qi]),
                      mtl::Arg::B(rb_[q].ksc[qi]), mtl::Arg::B(rb_[q].vsc[qi]), mtl::Arg::B(qids_, r * kRowQids),
                      mtl::Arg::B(part_, r * kRowPart), mtl::Arg::V(a)};
            d.grid[0] = 33;
            d.grid[1] = 2;
            d.grid[2] = (uint32_t) nt;
            d.tg[0] = 256;
            nb_ = q > 0;
            push(ds, d);
            rec(0, q);
        }
        for (int q = 0; q < L.G; ++q) {
            const int s = L.base[q], nt = L.n[q];
            const size_t r = (size_t) s;
            mtl::Dispatch d;
            if (s == 0) {
                d.p = P(lqsa_, "qsa_merge", x16rc(), x16rk("qsa_merge"));   // the solo window's pipeline
            } else {
                // QSA_ROW0 = s (function constant 26), dispatched at grid.y = 1 with the plane stride MAXT: row base +
                // tokens must stay within the plane (unchecked in the kernel)
                if (s < 1 || s + nt > MAXT) { std::fprintf(stderr, "strata metal: qsa_merge row base %d\n", s); std::abort(); }
                d.p = P(lqsa_, "qsa_merge", x16rc(mtl::Constants().i(26, s)), x16rk("qsa_merge#r" + std::to_string(s)));
            }
            d.args = {mtl::Arg::B(part_, r * kRowPart), mtl::Arg::B(qfull_, r * kRowQfull), mtl::Arg::B(XQ_.b), mtl::Arg::V(am)};
            d.grid[0] = 24;
            d.grid[1] = (uint32_t) nt;
            d.tg[0] = 256;
            nb_ = q > 0;
            push(ds, d);
            rec(1, q);
        }
        gemv(ds, T(b + "attn_output.weight"), XQ_, bo_, N, S);
    }
    moe_half(ds, l, S);   // row-independent; with SSD streaming it records the layer's cut (cuts_)
}

// the batch window's dispatch list for S rows (once per S and selection; the rows' buffers come through rb_)
void Window::build_batch(BCached& bc, const BLay& L, bool sel) {
    const int S = L.S;
    std::vector<mtl::Dispatch>& ds = bc.c.ds;
    nb_ = false;
    cur_inj_ = 0;
    rec_ = nullptr;
    cuts_ = stream_ ? &bc.c.cuts : nullptr;
    brec_ = &bc;
    f16_enc_ = metal_f16_rows() && !stream_;   // STRATA_METAL_F16_ROWS: the rows' gemvs read the half planes
    batch_layer(ds, 0, L, sel);
    if (ple_on_) {
        // C4: the PLE rows' projections after layer 0, not before it (layer 0 reads none of emb_ / XE_ / pkey_ /
        // pval_, and the PLE block below is their first reader), so the host can gather the rows while the GPU runs
        // layer 0 (run_graph_split_gated, STRATA_METAL_PLE_GATE).  The same dispatches, the same results.
        bc.c.ple_gate = ds.size();
        xprep(ds, emb_, XE_, N);
        gemv(ds, T("blk.1.ple_key.weight"), XE_, pkey_, 10240, S);
        nb_ = true;
        gemv(ds, T("blk.1.ple_value.weight"), XE_, pval_, N, S);
        // run()'s PLE block over the S rows (keep the two in step), but ple_conv_add per row with its sequence's history
        const gguf::Tensor& tn = T("blk.1.hc_attn_norm.weight");
        GrArgs a{N, HC, LR, (uint32_t) S, 1u, eps_};
        mtl::Dispatch d1;
        d1.p = P(lib_, "gr_norm", {}, "gr_norm");
        d1.args = {mtl::Arg::B(R_), mtl::Arg::B(bo_), mtl::Arg::B(inj_[cur_inj_]), mtl::Arg::B(W_, tn.offset), mtl::Arg::B(xn_),
                   mtl::Arg::V(a)};
        d1.grid[0] = HC;
        d1.grid[1] = S;
        d1.tg[0] = 256;
        push(ds, d1);
        struct PleArgs { uint32_t n_embd, hc; float eps; } pa{N, HC, strata::kernels::NG_RMS_EPS};
        auto off = [&](const char* nm) { return T(nm).offset; };
        mtl::Dispatch g1, g2, g3;
        g1.p = P(lple_, "ple_gnorm", {}, "ple_gnorm");
        g1.args = {mtl::Arg::B(pkey_), mtl::Arg::B(W_, off("blk.1.ple_norm_key.weight")), mtl::Arg::B(keyn_), mtl::Arg::V(pa)};
        g1.grid[0] = HC; g1.grid[1] = S; g1.tg[0] = 256;
        push(ds, g1);
        g2.p = g1.p;
        g2.args = {mtl::Arg::B(R_), mtl::Arg::B(W_, off("blk.1.ple_norm_query.weight")), mtl::Arg::B(qn_), mtl::Arg::V(pa)};
        g2.grid[0] = HC; g2.grid[1] = S; g2.tg[0] = 256;
        nb_ = true;   // beside the key norm
        push(ds, g2);
        g3.p = P(lple_, "ple_gate_norm", {}, "ple_gate_norm");
        g3.args = {mtl::Arg::B(keyn_), mtl::Arg::B(qn_), mtl::Arg::B(pval_), mtl::Arg::B(W_, off("blk.1.ple_norm_conv.weight")),
                   mtl::Arg::B(gated_), mtl::Arg::B(normW_), mtl::Arg::V(pa)};
        g3.grid[0] = HC; g3.grid[1] = S; g3.tg[0] = 256;
        push(ds, g3);
        for (int q = 0; q < L.G; ++q) {   // the conv over sequence q's own history (its rows: the solo T = n dispatch's)
            const size_t r = (size_t) L.base[q];
            mtl::Dispatch g4;
            g4.p = P(lple_, "ple_conv_add", {}, "ple_conv_add");
            g4.args = {mtl::Arg::B(rb_[q].pleHist), mtl::Arg::B(normW_, r * kRowHcd), kw_arg(), mtl::Arg::B(gated_, r * kRowHcd),
                       mtl::Arg::B(R_, r * kRowHcd), mtl::Arg::V(pa)};
            g4.grid[0] = HC * N / 256; g4.grid[1] = (uint32_t) L.n[q]; g4.tg[0] = 256;
            nb_ = q > 0;
            push(ds, g4);
        }
    }
    for (int l = 1; l < 48; ++l) batch_layer(ds, l, L, sel);
    // ---- the final mixer, the head and the greedy pick over the S rows
    gr_read(ds, "output_hc", true, XA_, true, S);
    gemv(ds, T("output.weight"), XA_, lm_, (size_t) n_vocab_, S);
    {
        ArgArgs a{(uint32_t) n_vocab_, 120};
        mtl::Dispatch d1, d2;
        d1.p = P(lsmp_, "argmax_part", {}, "argmax_part");
        d1.args = {mtl::Arg::B(lm_), mtl::Arg::B(apv_), mtl::Arg::B(api_), mtl::Arg::V(a)};
        d1.grid[0] = 120;
        d1.grid[1] = S;
        d1.tg[0] = 256;
        push(ds, d1);
        d2.p = P(lsmp_, "argmax_final", {}, "argmax_final");
        d2.args = {mtl::Arg::B(apv_), mtl::Arg::B(api_), mtl::Arg::B(tokout_), mtl::Arg::V(a)};
        d2.grid[0] = S;
        d2.tg[0] = 256;
        push(ds, d2);
    }
    brec_ = nullptr;
    f16_enc_ = false;
    cuts_ = nullptr;
}

bool Window::run_batch(const int* seqs, int S, const int32_t* tokens, const int64_t* pos, int32_t* out, std::string& err) {
    if (S < 1 || S > MAXT) { err = "metal window: a batch window of " + std::to_string(S) + " rows (1.." + std::to_string(MAXT) + ")"; return false; }
    int one[MAXT];
    for (int& x : one) x = 1;
    return run_batch_groups(seqs, one, S, tokens, pos, out, err);
}

bool Window::run_batch_groups(const int* seqs, const int* ntok, int G, const int32_t* tokens, const int64_t* pos, int32_t* out,
                              std::string& err) {
    if (seqs_.empty()) { err = "metal window: no batch slots (window_init_slots)"; return false; }
    if (bpending_) { err = "metal window: the last batch window is not committed"; return false; }
    if (G < 1 || G > MAXT) { err = "metal window: a batch window of " + std::to_string(G) + " rows (1.." + std::to_string(MAXT) + ")"; return false; }
    if (seqs == nullptr || ntok == nullptr || tokens == nullptr || pos == nullptr || out == nullptr) { err = "metal window: run_batch without its rows"; return false; }
    BLay L;
    L.G = G;
    for (int q = 0; q < G; ++q) {
        const int nt = ntok[q];
        if (nt < 1 || L.S + nt > MAXT) { err = "metal window: a batch window past " + std::to_string(MAXT) + " rows"; return false; }
        if (nt > 1 && partial_) { err = "metal window: a sequence's draft rows with STRATA_METAL_PARTIAL=1"; return false; }
        L.n[q] = nt;
        L.base[q] = L.S;
        L.S += nt;
    }
    const int S = L.S;
    // the rows, read once before anything is written: out may be the caller's tokens (or seqs) array
    int sq[MAXT];
    int32_t tk[MAXT];
    int64_t ps[MAXT];
    for (int q = 0; q < G; ++q) {
        sq[q] = seqs[q];
        ps[q] = pos[q];
    }
    for (int s = 0; s < S; ++s) tk[s] = tokens[s];
    const gguf::Tensor& te = T("token_embd.weight");
    const int64_t n_embd_rows = (int64_t) te.shape[1];
    for (int s = 0; s < G; ++s) {
        const int q = sq[s];
        if (!seq_ok(q)) { err = "metal window: batch row " + std::to_string(s) + ": no sequence " + std::to_string(q); return false; }
        for (int j = 0; j < s; ++j)
            if (sq[j] == q) { err = "metal window: sequence " + std::to_string(q) + " is in the batch twice"; return false; }
        if (ps[s] < 0 || ps[s] + L.n[s] + 1 >= max_cells_) {   // as run(): pos0 + T + 1 < max_cells_
            err = "metal window: batch row " + std::to_string(s) + " at cell " + std::to_string(ps[s]) + " runs past the context";
            return false;
        }
        for (int t = 0; t < L.n[s]; ++t)
            if (tk[L.base[s] + t] < 0 || tk[L.base[s] + t] >= n_embd_rows) { err = "metal window: batch row " + std::to_string(s) + ": token out of range"; return false; }
        if (q == 0 && mrope_on()) { err = "metal window: sequence 0 reads pictures (M-RoPE): not batched"; return false; }
        if (ps[s] + 2 >= seq_cap(q) && !seq_fit(q, ps[s] + 3, true, err)) return false;   // STRATA_METAL_SLOTS_GROW
    }
    for (int s = 0; s < G; ++s) warm_join(sq[s]);   // B6: a slot just added, its pages touched before the GPU binds them
    if (rb_[0].gst.size() != 36 || rb_[MAXT - 1].pooled.size() != 12) {   // sized once by init_slots, never resized
        err = "metal window: the batch row bindings are not set";
        return false;
    }
    if (stream_ && !st_->ready() && !stream_arena(err)) return false;   // (as run(): the arena, planned once)
    const double t0 = now_ms();
    // ---- the PLE rows: each row's n-grams from its own sequence's token window, the main session's table.  The last
    // step that can refuse, so it comes first: a refused window has changed no state (window_batch.h) - emb_ is
    // scratch every window writes before it reads it, and nothing below it fails
    // C4 (STRATA_METAL_PLE_GATE=1): the gather itself runs after the head buffer is committed, while the GPU runs
    // layer 0 (build_batch puts the rows' first reader after it).  It is then past the point where the window can
    // refuse, so a failed gather there ends the process, as a failed command buffer does (mtl_rt.mm)
    static const bool ple_gate = [] {
        const char* e = std::getenv("STRATA_METAL_PLE_GATE");
        return e != nullptr && e[0] == '1';
    }();
    const bool gated = ple_on_ && ple_gate && !stream_;
    uint32_t rows[MAXT * strata::kernels::PLE_N_HEADS];
    if (ple_on_) {
        for (int q = 0; q < G; ++q) {   // a sequence's rows as run()'s: the token window advances over them
            const SeqView v = view(sq[q]);
            int32_t prev[2] = {v.owner->ple_prev[0], v.owner->ple_prev[1]};
            for (int t = 0, s = L.base[q]; t < L.n[q]; ++t, ++s) {
                strata::kernels::ngram_rows(&tk[s], prev, 1, ss_->ple.consts, rows + s * strata::kernels::PLE_N_HEADS);
                prev[0] = prev[1];
                prev[1] = tk[s];
            }
        }
        if (!gated && !ss_->ple.table->gather_batch(rows, (size_t) S, emb_.as<float>(), err)) return false;
    }
    const double tf = now_ms();
    flush_fold();   // sequence 0's lazy fold reads the scratch rows this window overwrites
    const double fold_ms = now_ms() - tf;   // (not the window's time: bms_ below)
    // ---- the embeddings (the token rows dequantized into R_, broadcast to the streams); text only.  From here R_ holds
    // this window's rows, not the last solo window's: mtp_draft / mtp_prefill refuse to read them (bwin_ below)
    const size_t rbytes = ref::row_bytes(te.type, N);
    for (int s = 0; s < S; ++s) {
        float* r = R_.as<float>() + (size_t) s * HC * N;
        ref::dequant(te.type, (const uint8_t*) W_.ptr + te.offset + (size_t) tk[s] * rbytes, r, N);
        for (int c = 1; c < HC; ++c) std::memcpy(r + (size_t) c * N, r, (size_t) N * 4);
    }
    // ---- the rows' buffers (struct copies into the vectors the cached dispatches point at)
    for (int s = 0; s < G; ++s) {
        RowBind& r = rb_[s];
        const SeqView v = view(sq[s]);
        const int h = *v.hp;
        for (size_t i = 0; i < r.gst.size(); ++i) {
            r.gst[i] = (*v.gst)[i];
            r.gin[i] = (*v.ghist[h])[i];
            r.gout[i] = (*v.ghist[1 - h])[i];
        }
        for (size_t j = 0; j < r.kq.size(); ++j) {
            r.kq[j] = (*v.kq)[j];
            r.vq[j] = (*v.vq)[j];
            r.ksc[j] = (*v.ksc)[j];
            r.vsc[j] = (*v.vsc)[j];
            r.tail[j] = (*v.tail)[j];
            r.dead[j] = (*v.dead)[j];
            r.pooled[j] = (*v.pooled)[j];
        }
        r.pleHist = *v.pleHist;
    }
    // ---- the QSA selection, as run()'s: with FUSE on and every row within the 2051-cell budget the window skips the
    // score and the top-k and its rows read the identity cell lists of qids_ (restored here after a window that
    // selected); else every row selects (a row within the budget gets the identity from the top-k: the same ids)
    bool sel = !fuse_;
    for (int s = 0; s < G; ++s) sel = sel || ps[s] + L.n[s] > 2051;
    if (sel) qdirty_ = true;
    else if (qdirty_) {
        for (int t = 0; t < MAXT; ++t)
            for (int c = 0; c < 2051; ++c) qids_.as<int>()[t * 2051 + c] = c;
        qdirty_ = false;
    }
    // the cache key: S * 2 + sel with one row per sequence; else the layout too (its first rows as a mask)
    int lay = 0;
    for (int q = 0; q < G; ++q) lay |= 1 << L.base[q];
    BCached& bc = bcache_[G == S ? S * 2 + (sel ? 1 : 0) : 1024 + (lay * 16 + S) * 2 + (sel ? 1 : 0)];
    if (bc.c.ds.empty()) build_batch(bc, L, sel);
    // S4: a sequence of more rows keeps its indexer tails as they were (commit_batch's repair of a rejected draft)
    for (int q = 0; q < G; ++q) {
        if (L.n[q] == 1 || !tail_repair_) continue;
        const SeqView v = view(sq[q]);
        btsnap_[q].resize(v.tail->size() * 4 * 128);
        for (size_t j = 0; j < v.tail->size(); ++j) std::memcpy(btsnap_[q].data() + j * 4 * 128, (*v.tail)[j].ptr, 4 * 128 * 4);
    }
    // the positions, every run (the first build too): the QsaArgs (the dispatch's last inline argument; qsa_prep has
    // the M-RoPE table bound after it) and the score grid
    for (size_t k = 0; k < bc.c.qsa.size(); ++k) {
        const auto [i, kind] = bc.c.qsa[k];
        const int row = bc.qrow[k];
        mtl::Dispatch& d = bc.c.ds[(size_t) i];
        const QsaArgs a{(uint32_t) ps[row], 0, (uint32_t) max_cells_, (uint32_t) (kind == 1 ? MAXT : L.n[row]), eps_};
        mtl::Arg* qa = nullptr;
        for (auto& g : d.args)
            if (!g.bytes.empty()) qa = &g;
        std::memcpy(qa->bytes.data(), &a, sizeof a);
        if (kind == 2) d.grid[0] = (uint32_t) (((ps[row] + L.n[row]) / 4 + 1 + 7) / 8);
    }
    seg_T_ = S;
    // A3 (test tooling, STRATA_METAL_HOST_TS): where the window's host time went, and what the GPU did between the
    // host's stamps.  The encode of the dispatch list starts here; run_graph_split commits the head buffer on the way.
    static const bool host_ts = std::getenv("STRATA_METAL_HOST_TS") != nullptr;
    const double t_enc = host_ts ? now_ms() : 0.0;
    // plain: in two command buffers, the GPU starting on the first ~1/STRATA_METAL_BATCH_SPLIT of the dispatches while
    // the host encodes the rest (E1: the ~1 ms encode of 1179-1617 dispatches otherwise comes before the GPU's
    // 14-43 ms; 0 or 1 = one buffer, as run_ds); segmented at the layers' cuts with SSD streaming
    static const int split = [] {
        const char* e = std::getenv("STRATA_METAL_BATCH_SPLIT");
        return e ? std::atoi(e) : 8;
    }();
    struct Gather {
        Window* w;
        const uint32_t* rows;
        int S;
        double ms;
    } ga{this, rows, S, 0.0};
    auto gather = [](void* u) {
        Gather& g = *(Gather*) u;
        const double a = now_ms();
        std::string e;
        if (!g.w->ss_->ple.table->gather_batch(g.rows, (size_t) g.S, g.w->emb_.as<float>(), e)) {
            std::fprintf(stderr, "strata metal: the batch window's PLE gather failed behind layer 0: %s\n", e.c_str());
            std::exit(5);
        }
        g.ms = now_ms() - a;
    };
    last_gpu_ms_ = 1000.0 * (stream_ ? run_ds(bc.c)
                             : gated ? cx_->run_graph_split_gated(bc.c.ds, split, bc.c.ple_gate, gather, &ga)
                                     : cx_->run_graph_split(bc.c.ds, split));
    last_n_disp_ = (int) bc.c.ds.size();
    if (host_ts) {
        const mtl::Context::RunTs& ts = cx_->last_ts;
        static double prev_cb_end = 0.0;   // the GPU idle between windows: this window's start minus the last one's end
        const double t_done = now_ms();
        const double ple = 1000.0 * (gated ? ga.ms : tf - t0), prep = 1000.0 * (t_enc - tf) - fold_ms, enc = t_done - t_enc;
        const double wall = t_done - t0 - fold_ms;   // bms_ is set below from the same stamps: read it here, not there
        const double c2s = 1000.0 * (ts.cb0_start - ts.commit0);
        const double cb0 = 1000.0 * (ts.cb0_end - ts.cb0_start);
        const double c02 = ts.n_cb > 1 ? 1000.0 * (ts.commit1 - ts.commit0) : 0.0;
        const double cb1 = ts.n_cb > 1 ? 1000.0 * (ts.cb1_end - ts.cb1_start) : 0.0;
        const double w2e = 1000.0 * (ts.wake - (ts.n_cb > 1 ? ts.cb1_end : ts.cb0_end));
        const double idle = prev_cb_end > 0.0 ? 1000.0 * (ts.cb0_start - prev_cb_end) : 0.0;
        prev_cb_end = ts.n_cb > 1 ? ts.cb1_end : ts.cb0_end;
        std::fprintf(stderr,
                     "strata metal: host window S=%d wall %.2f ms, gpu %.2f ms: ple %.3f fold %.3f prep %.3f "
                     "encode %.3f commit2start %.3f cb0 %.3f commit2 %.3f cb1 %.3f wake2end %.3f idle %.3f (%d cb, "
                     "%d dispatches)\n",
                     S, wall, last_gpu_ms_, ple, fold_ms, prep, enc, c2s, cb0, c02, cb1, w2e, idle, ts.n_cb,
                     last_n_disp_);
    }
    {   // STRATA_METAL_KPROF_BATCH=S (test tooling; it reruns the window's dispatches: the answers after it are WRONG)
        static const int kt = std::getenv("STRATA_METAL_KPROF_BATCH") ? std::atoi(std::getenv("STRATA_METAL_KPROF_BATCH")) : 0;
        static int seen = 0;
        if (kt == S && ++seen == 20 && !stream_) bkprof(bc.c.ds, S);
    }
    for (int q = 0; q < G; ++q) {
        const SeqView v = view(sq[q]);
        if (L.n[q] == 1) *v.hp = 1 - *v.hp;   // a row committed its token in the step: its sequence's conv history turned
        bseq_[q] = sq[q];
        bn_[q] = L.n[q];
        bbase_[q] = L.base[q];
        bpos_[q] = ps[q];
    }
    for (int s = 0; s < S; ++s) {
        btok_[s] = tk[s];
        out[s] = tokout_.as<int32_t>()[s];
    }
    brows_ = S;
    bgroups_ = G;
    bpending_ = true;
    nfcheck_rows(lm_.as<float>(), S, n_vocab_);   // STRATA_METAL_NFCHECK (test tooling)
    // a solo commit now fails ("commit count out of range"), and with it commit()'s indexer tail repair, which reads the
    // last solo verify window's tsnap_ and ikr_ slices: a batch window must leave last_T_ = 0
    last_T_ = 0;
    bwin_ = solo_windows();   // R_ and lm_ hold this window's rows until the next solo window (copy_logits_batch, mtp_*)
    bms_ = now_ms() - t0 - fold_ms;
    static const bool trace = std::getenv("STRATA_METAL_TRACE") != nullptr;
    if (trace) {
        std::string rows;
        for (int q = 0; q < G; ++q)
            for (int t = 0, s = L.base[q]; t < L.n[q]; ++t, ++s)
                rows += (s ? ", " : "") + std::to_string(sq[q]) + "@" + std::to_string(ps[q] + t) + " " + std::to_string(tk[s]) + "->" +
                        std::to_string(tokout_.as<int32_t>()[s]);
        std::fprintf(stderr, "strata metal: batch window S=%d [%s] %.2f ms (GPU %.2f ms, %d dispatches%s)\n", S, rows.c_str(), bms_,
                     last_gpu_ms_, last_n_disp_, sel ? ", selecting" : "");
        if (trace_rows())
            for (int q = 0; q < G; ++q)
                for (int t = 0, s = L.base[q]; t < L.n[q]; ++t, ++s)
                    std::fprintf(stderr, "strata metal: row seq %d pos %d token %d -> %d (%s) window S=%d\n", (int) sq[q], (int) (ps[q] + t), (int) tk[s],
                                 tokout_.as<int32_t>()[s], row_logits(lm_.as<float>() + (size_t) s * n_vocab_, n_vocab_).c_str(), S);
    }
    return true;
}

// the batch window's GPU time per kernel class (kprof's classes: the pipeline, a gemv by its weight's role), each class
// run alone; dispatches of a class that sat beside each other in the window (the per-row dispatches of one stage) stay
// beside each other, the rest is serialized.  Also the window's distinct experts in its last layer (the plan's groups)
void Window::bkprof(const std::vector<mtl::Dispatch>& ds, int S) {
    const int groups = plan_.as<int>()[0];
    std::map<const mtl::Pipeline*, std::string> pname;
    for (const auto& [k, v] : pcache_) pname[&v] = k.substr(0, k.find('#'));
    std::map<uint64_t, std::string> tname;
    for (const auto& [k, v] : f_.tensors) {
        std::string n = k;
        if (n.rfind("blk.", 0) == 0) n = n.substr(n.find('.', 4) + 1);
        tname[v.offset] = n;
    }
    std::map<size_t, std::string> q8name;
    for (const auto& [k, v] : q8off_) {
        std::string n = k;
        if (n.rfind("blk.", 0) == 0) n = n.substr(n.find('.', 4) + 1);
        q8name[v] = n;
    }
    std::map<std::string, std::vector<mtl::Dispatch>> by;
    std::map<std::string, size_t> last;
    for (size_t i = 0; i < ds.size(); ++i) {
        const mtl::Dispatch& d = ds[i];
        std::string c = pname.count(d.p) ? pname[d.p] : "?";
        if (!d.args.empty() && d.args[0].buf == &W_ && tname.count(d.args[0].off) && c.rfind("moe_", 0) != 0)
            c += " " + tname[d.args[0].off];
        else if (!d.args.empty() && d.args[0].buf == &Q8_) c += " " + (q8name.count(d.args[0].off) ? q8name[d.args[0].off] : std::string("Q8"));
        mtl::Dispatch x = d;
        x.barrier = !(last.count(c) && last[c] + 1 == i && !d.barrier);
        last[c] = i;
        by[c].push_back(x);
    }
    auto med = [&](const std::vector<mtl::Dispatch>& v) {
        std::vector<double> t;
        for (int i = 0; i < 7; ++i) t.push_back(1000.0 * cx_->run_graph(v));
        std::sort(t.begin(), t.end());
        return t[3];
    };
    const double all = med(ds);
    std::vector<std::pair<double, std::string>> rows;
    double sum = 0;
    for (const auto& [c, v] : by) {
        const double m = med(v);
        sum += m;
        rows.push_back({m, c + " x" + std::to_string(v.size())});
    }
    std::sort(rows.rbegin(), rows.rend());
    std::fprintf(stderr, "strata metal kprof: batch window S=%d, %zu dispatches, GPU %.3f ms, %d experts in the last layer; "
                 "classes alone sum %.3f ms:\n", S, ds.size(), all, groups, sum);
    for (const auto& [m, c] : rows) std::fprintf(stderr, "strata metal kprof: %8.3f ms %5.1f%%  %s\n", m, 100.0 * m / sum, c.c_str());
}

bool Window::commit_batch(const int* keep, std::string& err) {
    if (!bpending_) { err = "metal window: commit_batch without a batch window"; return false; }
    if (keep == nullptr) { err = "metal window: commit_batch without its keep counts"; return false; }
    // keep[q] by sequence of the window (by row when each has 1): a row commits its one token; a sequence of n rows
    // (S4) keeps 1..n
    for (int q = 0; q < bgroups_; ++q)
        if (keep[q] < 1 || keep[q] > bn_[q]) {
            err = bn_[q] == 1 ? "metal window: a batch row commits its one token (phase 1)" : "metal window: a batch keep count out of range";
            return false;
        }
    using namespace strata::kernels;
    // S4: the kept prefix of each sequence of more rows folded into its state (commit()'s fold from the sequence's rows of
    // the window's inputs, now: the next window overwrites them), its conv history turned
    std::vector<mtl::Dispatch> fd;
    nb_ = false;
    for (int q = 0; q < bgroups_; ++q) {
        if (bn_[q] == 1) continue;
        const SeqView v = view(bseq_[q]);
        const int k = keep[q], h = *v.hp;
        const size_t r = (size_t) bbase_[q];
        for (int l = 0; l < 48; ++l) {
            if (l % 4 == 3) continue;
            const size_t gi = (size_t) (l - l / 4);
            const std::string b = "blk." + std::to_string(l) + ".";
            const size_t o_qkv = gi * MAXT * kRowQkv + r * kRowQkv, o_ab = gi * MAXT * kRowAB + r * kRowAB,
                         o_z = gi * MAXT * kRowZ + r * kRowZ;
            GdnArgs a{16, 48, 10240, 1u, eps_, 0};
            mtl::Dispatch d;
            d.p = P(lgdn_, "gdn_step", mtl::Constants().i(2, k), "gdn_step#" + std::to_string(k));
            d.args = {mtl::Arg::B((*v.gst)[gi]), mtl::Arg::B((*v.ghist[h])[gi]), mtl::Arg::B(qkvL_, o_qkv),
                      mtl::Arg::B(alL_, o_ab), mtl::Arg::B(beL_, o_ab), mtl::Arg::B(zL_, o_z),
                      mtl::Arg::B(W_, T(b + "ssm_conv1d.weight").offset), mtl::Arg::B(W_, T(b + "ssm_dt.bias").offset),
                      mtl::Arg::B(W_, T(b + "ssm_a").offset), mtl::Arg::B(W_, T(b + "ssm_norm.weight").offset),
                      mtl::Arg::B(ydump_), mtl::Arg::V(a), mtl::Arg::B((*v.ghist[1 - h])[gi])};
            d.grid[0] = 48;
            d.tg[0] = 512;
            push(fd, d);
            nb_ = true;   // the folds are independent of each other
        }
        *v.hp = 1 - h;
        // commit()'s indexer tail repair for a rejected draft: the kept cells of the block being filled get their raw
        // keys back (this window's, from the sequence's rows of ikr_; one before it, the tail as it was)
        if (k < bn_[q] && tail_repair_ && btsnap_[q].size() == v.tail->size() * 4 * 128) {
            const int64_t p0 = bpos_[q], e = p0 + k, b0 = e & ~(int64_t) 3;
            for (size_t j = 0; j < v.tail->size(); ++j) {
                float* tl = (*v.tail)[j].as<float>();
                for (int64_t c = b0; c < e; ++c) {
                    const float* src = c >= p0 ? ikr_.as<float>() + ((size_t) j * MAXT + r + (size_t) (c - p0)) * 128
                                               : btsnap_[q].data() + (j * 4 + (size_t) (c & 3)) * 128;
                    std::memcpy(tl + (size_t) (c & 3) * 128, src, 128 * 4);
                }
            }
        }
    }
    nb_ = false;
    if (!fd.empty()) cx_->run_graph(fd);
    for (int q = 0; q < bgroups_; ++q) {
        const SeqView v = view(bseq_[q]);
        for (int t = bbase_[q]; t < bbase_[q] + keep[q]; ++t) {
            if (ple_on_) {   // commit()'s PLE history shift, row t into its sequence's history
                const float* norm = normW_.as<float>() + (size_t) t * NG_HC_DIM;
                float* hist = v.pleHist->as<float>();
                for (int c = 0; c < NG_HC_DIM; ++c) {
                    float* col = hist + (size_t) c * NG_HIST;
                    for (int r = 0; r + 1 < NG_HIST; ++r) col[r] = col[r + 1];
                    col[NG_HIST - 1] = norm[c];
                }
            }
            // the token window advances here: on Metal the driver's commit_slot_prefixes does not (no PLE stage)
            v.owner->ple_prev[0] = v.owner->ple_prev[1];
            v.owner->ple_prev[1] = btok_[t];
        }
    }
    bpending_ = false;
    return true;
}

// row `row` of the last batch window's logits, until the next window: a solo window (win_n_ counts them in finish)
// rewrites lm_; prompts, folds, copies and checkpoints leave it.  The one lookup behind copy_logits_batch and the
// sampling hook (window_sample.inc), so the two never disagree on the row.
const float* Window::batch_logits_row(int row) const {
    if (row < 0 || row >= brows_ || bwin_ != solo_windows()) return nullptr;
    return lm_.as<float>() + (size_t) row * n_vocab_;
}
bool Window::copy_logits_batch(int row, float* host) const {
    const float* r = host != nullptr ? batch_logits_row(row) : nullptr;
    if (r == nullptr) return false;
    std::memcpy(host, r, (size_t) n_vocab_ * 4);
    return true;
}

// ---- the batch self-test (STRATA_METAL_BATCH_SELFTEST=1, docs/METAL_BATCH_SPEC.md 5.2): run by init_slots on the
// real weights, then the process exits (0 PASS, 3 FAIL).  W1's part (A-N): the sequence copies, resets and checkpoints,
// byte for byte and through solo decodes that must reproduce a reference, the pending guard and the prompt pieces.
// W2's part (1-9): the batch window against solo one-token windows, bitwise, and its window times.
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
    // the slots present at the front (every slot without the switch; elastic, B1: the ones init_slots made)
    int n = n_slots();
    if (elastic_) { n = 0; while (n < n_slots() && present(n + 1)) ++n; }
    // A no-head window's commit leaves its fold pending only with the lazy fold on and STRATA_METAL_PARTIAL off: with
    // STRATA_METAL_LAZY_FOLD=0 commit folds at once, and a partial window commits every row in its step (commit: nf 0).
    // Then the checks that a fold is pending are skipped (logged); every other check holds in each mode (the batch part's
    // T=2 window has the head, so with STRATA_METAL_PARTIAL=1 its commit still leaves rows 1.. pending).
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
    std::fprintf(stderr, "strata metal: self-test (W1 + W2%s): %d slots, %lld cells, %s, %s, hp_ %d\n", elastic_ ? " + X" : "", n,
                 (long long) max_cells_, stream_ ? "streamed" : "wrapped", fold_mode.c_str(), hp_);
    if (elastic_)
        std::fprintf(stderr, "strata metal: self-test: elastic slots: a table of %d, %d present\n", n_slots(), slots_present());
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
    // sequences a and b byte for byte: the running state (current conv history; ple_prev) and K/V cells [0, upto).
    // ckpt: a checkpoint restore made one of them, which carries tail slots 0..2 only (slot 3 is written before it is
    // read): the tails' slot 3 is not compared
    auto diff = [&](int qa, int qb, int64_t upto, bool state, bool ckpt = false) -> std::string {
        const SeqView a = view(qa), b = view(qb);
        const size_t cells = (size_t) upto, prow = std::min((size_t) max_cells_ / 4 + 2, cells / 4 + 1);
        const KvCell kv = kv_cell();
        for (size_t j = 0; j < a.kq->size(); ++j) {
            if (std::memcmp((*a.kq)[j].ptr, (*b.kq)[j].ptr, cells * kv.k)) return "kq " + std::to_string(j);
            if (std::memcmp((*a.vq)[j].ptr, (*b.vq)[j].ptr, cells * kv.v)) return "vq " + std::to_string(j);
            if (std::memcmp((*a.ksc)[j].ptr, (*b.ksc)[j].ptr, cells * kv.ks)) return "ksc " + std::to_string(j);
            if (std::memcmp((*a.vsc)[j].ptr, (*b.vsc)[j].ptr, cells * kv.vs)) return "vsc " + std::to_string(j);
            if (std::memcmp((*a.pooled)[j].ptr, (*b.pooled)[j].ptr, prow * kPooledRow)) return "pooled " + std::to_string(j);
        }
        if (!state) return "";
        for (size_t i = 0; i < a.gst->size(); ++i) {
            if (std::memcmp((*a.gst)[i].ptr, (*b.gst)[i].ptr, kGst)) return "gst " + std::to_string(i);
            if (std::memcmp((*a.ghist[*a.hp])[i].ptr, (*b.ghist[*b.hp])[i].ptr, kHist)) return "ghist " + std::to_string(i);
        }
        if (std::memcmp(a.pleHist->ptr, b.pleHist->ptr, kPleHist)) return "pleHist";
        for (size_t j = 0; j < a.tail->size(); ++j) {
            if (std::memcmp((*a.tail)[j].ptr, (*b.tail)[j].ptr, ckpt ? kCkptTail : kTail)) return "tail " + std::to_string(j);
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
        ok(sum == seq_bytes_at(s.cap) && (grow_ > 0 || sum == window_seq_bytes(cells_in_)) && window_cells(cells_in_) == max_cells_ &&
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
    ok(c0.gdn == c1.gdn && c0.ple == c1.ple && c0.tails == c1.tails && c0.dead == c1.dead && c0.block_pos == c1.block_pos &&
           c1.gdn.size() == 36 * (gdn_ckpt_bytes(kGst) + kHist) && c1.tails.size() == 12 * kCkptTail && c1.dead.size() == 12 * kDead &&
           c1.block_pos.size() == 12 * kCkptBlockPos,
       "D: a slot's checkpoint equals sequence 0's byte for byte (same layout: the portable sizes, 1536 B of tail and 4 B of "
       "block position per QSA layer)");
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
    d = diff(1, 2, L, true, true);
    ok(d.empty(), "G: seq_checkpoint_save/reset/restore round trip byte-equal (tail slots 0..2)" + (d.empty() ? "" : ": " + d + " differs"));
    if (!step_ok(seq_reset(0, err), "seq_reset(0)") || !step_ok(read(P2), "second prompt read")) return 3;
    const int hpG = hp_;
    if (!step_ok(seq_checkpoint_restore(0, cs, err), "seq_checkpoint_restore(0)") || !step_ok(seq_copy(1, 0, L, false, err), "seq_copy_kv(1, 0)"))
        return 3;
    ss_->ple_prev[0] = P[(size_t) L - 2];
    ss_->ple_prev[1] = P[(size_t) L - 1];
    d = diff(1, 0, L, true, true);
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
        bool own = seq_of(ss_) == 0 && seq_of(nullptr) == -1 && window_seq_of(ss_) == 0 && window_slots() == n_slots() &&
                   window_slots_present() == n;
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
        const bool hook = g_the_window == this && !window_reset();   // session_zero's hook reports it (and aborts)
        const bool pend = window_batch_pending(this);
        bpending_ = false;
        ok(g && hook && pend && state_hash(0) == h0 && state_hash(1) == h1,
           "M: while pending, run, prompt, prompt_chunk, mtp_prefill, mtp_draft, checkpoint_save/restore and the seq_* calls "
           "refuse, reset logs, window_reset (session_zero's hook) reports the refusal, nothing changes");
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
    // ================================================================================================ W2: the batch
    // window against solo one-token windows, bitwise (docs/METAL_BATCH_SPEC.md 5.2 steps 1-9): every row's greedy token
    // and its logits row (FNV-1a over the n_vocab floats) must equal the solo T=1 reference's at the same step.
    const double t_w2 = now_ms();
    const int Pn = n / 2;    // prompts: slot i + 1 holds prompt i, slot Pn + i + 1 its twin
    const int NREF = elastic_ ? 200 : 160;   // reference steps per prompt (5.2's 56, then the S = n and S = 3, 5, 6, 7 steps, 8d's,
                                            // 8e's; elastic: section X's steps after them)
    const size_t vb = (size_t) n_vocab_ * 4;
    std::vector<std::vector<int32_t>> pr((size_t) Pn);
    std::vector<int64_t> plen((size_t) Pn);
    std::vector<int32_t> px0((size_t) Pn);
    for (int i = 0; i < Pn; ++i) {
        static const int64_t lens[4] = {9, 64, 2040, 777};   // 2040: the decode crosses the 2051-cell selection threshold
        plen[(size_t) i] = lens[i % 4];
        auto& p = pr[(size_t) i];
        p.resize((size_t) plen[(size_t) i]);
        uint32_t sd = (uint32_t) (101 + i) * 2654435761u + 12345u;
        const uint32_t range = (uint32_t) std::min<int64_t>(n_vocab_ - 1000, 140000);
        for (auto& t : p) { sd = sd * 1664525u + 1013904223u; t = (int32_t) ((sd >> 8) % range) + 100; }
        px0[(size_t) i] = p.back() ^ 0x55;
    }
    auto readp = [&](const std::vector<int32_t>& p) -> bool {   // solo windows of up to 8 rows, no head, each committed
        int32_t o[MAXT];
        const int64_t len = (int64_t) p.size();
        for (int64_t c = 0; c < len; c += MAXT) {
            const int k = (int) std::min<int64_t>(MAXT, len - c);
            if (!run(k, p.data() + c, c, false, o, err) || !commit(k, err)) return false;
        }
        return true;
    };
    auto list = [](const std::vector<int>& qs) {
        std::string r;
        for (size_t i = 0; i < qs.size(); ++i) r += (i ? "," : "") + std::to_string(qs[i]);
        return r;
    };
    std::fprintf(stderr, "strata metal: self-test (W2): %d prompts of", Pn);
    for (int i = 0; i < Pn; ++i) std::fprintf(stderr, " %lld", (long long) plen[(size_t) i]);
    std::fprintf(stderr, " tokens in slots 1..%d, their twins in %d..%d\n", Pn, Pn + 1, 2 * Pn);
    // 1. prepare: each prompt read into sequence 0 (reset first), copied to its slot, the slot copied to a twin
    for (int i = 0; i < Pn; ++i) {
        if (!step_ok(seq_reset(0, err) && readp(pr[(size_t) i]) && seq_copy(0, i + 1, plen[(size_t) i], true, err) &&
                         seq_copy(i + 1, Pn + i + 1, plen[(size_t) i], true, err),
                     "1: prompt read and copies"))
            return 3;
        d = diff(i + 1, Pn + i + 1, plen[(size_t) i], true);
        if (!d.empty()) ok(false, "1: the twin of slot " + std::to_string(i + 1) + " byte-equal: " + d + " differs");
    }
    ok(true, "1: " + std::to_string(Pn) + " prompts read, copied to their slots and twins (byte-equal)");
    // 2. the reference: NREF solo one-token windows with the head from each prompt, in sequence 0 (copied from its slot)
    std::vector<Dec> rf((size_t) Pn);
    for (int i = 0; i < Pn; ++i) {
        if (!step_ok(seq_copy(i + 1, 0, plen[(size_t) i], true, err), "2: seq_copy(slot -> 0)")) return 3;
        int32_t x = px0[(size_t) i], o[MAXT];
        for (int k = 0; k < NREF; ++k) {
            if (!step_ok(run(1, &x, plen[(size_t) i] + k, true, o, err), "2: reference window")) return 3;
            rf[(size_t) i].h.push_back(fnv(lm_.ptr, vb));
            if (!step_ok(commit(1, err), "2: reference commit")) return 3;
            rf[(size_t) i].tok.push_back(o[0]);
            x = o[0];
        }
        std::string toks;
        for (int k = 0; k < 12; ++k) toks += (k ? " " : "") + std::to_string(rf[(size_t) i].tok[(size_t) k]);
        std::fprintf(stderr, "strata metal: self-test: reference %d from cell %lld: %s ...\n", i, (long long) plen[(size_t) i], toks.c_str());
    }
    // per sequence: its prompt and the step its next row runs (its input: the reference token before that step)
    std::vector<int> tp((size_t) n + 1, -1), ts((size_t) n + 1, 0);
    for (int i = 0; i < Pn; ++i) tp[(size_t) i + 1] = tp[(size_t) (Pn + i + 1)] = i;
    std::vector<float> lrow((size_t) n_vocab_);
    uint64_t bh[MAXT] = {};   // the last batch window's row hashes
    // one batch window over the rows qs, every row checked against its reference step; committed (keep 1) with commit_it
    auto bstep = [&](const std::vector<int>& qs, bool commit_it) -> std::string {
        const int S = (int) qs.size();
        int32_t tk[MAXT], o[MAXT];
        int64_t ps[MAXT];
        int keep[MAXT];
        for (int s = 0; s < S; ++s) {
            const int q = qs[(size_t) s], i = tp[(size_t) q], k = ts[(size_t) q];
            if (i < 0 || k >= NREF) return "sequence " + std::to_string(q) + " has no reference step";
            tk[s] = k == 0 ? px0[(size_t) i] : rf[(size_t) i].tok[(size_t) k - 1];
            ps[s] = plen[(size_t) i] + k;
            keep[s] = 1;
        }
        if (!run_batch(qs.data(), S, tk, ps, o, err)) return "run_batch: " + err;
        std::string bad;
        for (int s = 0; s < S; ++s) {
            const int q = qs[(size_t) s], i = tp[(size_t) q], k = ts[(size_t) q];
            const bool got = copy_logits_batch(s, lrow.data());
            bh[s] = fnv(lrow.data(), vb);
            if (!got || bh[s] != fnv(lm_.as<float>() + (size_t) s * n_vocab_, vb)) {
                bad += "row " + std::to_string(s) + ": copy_logits_batch failed; ";
            } else if (o[s] != rf[(size_t) i].tok[(size_t) k] || bh[s] != rf[(size_t) i].h[(size_t) k]) {
                bad += "row " + std::to_string(s) + " (sequence " + std::to_string(q) + ", prompt " + std::to_string(i) + ", step " +
                       std::to_string(k) + "): token " + std::to_string(o[s]) + " vs " + std::to_string(rf[(size_t) i].tok[(size_t) k]) +
                       (bh[s] != rf[(size_t) i].h[(size_t) k] ? ", logits differ; " : ", logits equal; ");
            }
        }
        if (copy_logits_batch(S, lrow.data())) bad += "copy_logits_batch reads a row past the window; ";
        if (commit_it) {
            if (!commit_batch(keep, err)) return bad + "commit_batch: " + err;
            for (int s = 0; s < S; ++s) ++ts[(size_t) qs[(size_t) s]];
        }
        return bad;
    };
    auto bsteps = [&](const std::vector<int>& qs, int windows) -> std::string {
        for (int j = 0; j < windows; ++j) {
            const std::string b = bstep(qs, true);
            if (!b.empty()) return "window " + std::to_string(j) + ": " + b;
        }
        return "";
    };
    // 3. S = Pn: the slots in order, 48 windows
    {
        std::vector<int> rows;
        for (int i = 0; i < Pn; ++i) rows.push_back(i + 1);
        d = bsteps(rows, 48);
        ok(d.empty(), "3: S=" + std::to_string(Pn) + " [" + list(rows) + "], 48 windows: every row's token and logits equal solo T=1" +
                          (d.empty() ? "" : ": " + d));
    }
    // 4. the interleave: sequence 0 (a twin's copy) runs a T=2 window with the head and commits it, which leaves its
    // fold pending; a batch window over the other twins runs between (flushing that fold before it overwrites the
    // scratch rows the fold reads); then sequence 0's next solo window
    {
        if (!step_ok(seq_copy(Pn + 1, 0, plen[0], true, err), "4: seq_copy(twin -> 0)")) return 3;
        tp[0] = 0;
        ts[0] = 0;
        const int mt = max_t_;
        max_t_ = MAXT;   // the engine's head windows may be capped below 2 (--mtp-max-t)
        int32_t two[2] = {px0[0], rf[0].tok[0]}, o[MAXT];
        bool g = run(2, two, plen[0], true, o, err);
        max_t_ = mt;
        const bool t2 = g && o[0] == rf[0].tok[0] && o[1] == rf[0].tok[1] && fnv(lm_.ptr, vb) == rf[0].h[0] &&
                        fnv(lm_.as<float>() + n_vocab_, vb) == rf[0].h[1];
        ok(t2, "4: a T=2 window's two rows (tokens, logits) equal T=1's" + (g ? "" : ": " + err));
        g = g && commit(2, err);
        ts[0] = 2;
        if (lazy) {
            ok(g && pend_fold_ > 0, "4: commit(2) leaves sequence 0's fold pending (" + std::to_string(pend_fold_) + " rows)");
        } else {
            ++skipped;
            std::fprintf(stderr, "strata metal: self-test: skip \"4: commit(2) leaves a fold pending\": %s\n", fold_mode.c_str());
            ok(g && pend_fold_ == 0, "4: commit(2) ran, no fold pending (" + fold_mode + ")");
        }
        if (!g) return 3;
        std::vector<int> others;
        for (int i = 1; i < Pn; ++i) others.push_back(Pn + i + 1);
        // one prompt (2 or 3 slots): prompt 0's pristine twin, untouched since its copy into sequence 0 above (no
        // later step tracks it at a fixed step)
        if (others.empty()) others.push_back(Pn + 1);
        d = bstep(others, true);
        ok(d.empty() && pend_fold_ == 0, "4: a batch window [" + list(others) + "] between: the fold flushed first, its rows equal the reference" +
                                             (d.empty() ? "" : ": " + d));
        int32_t x = rf[0].tok[1];
        g = run(1, &x, plen[0] + 2, true, o, err);
        ok(g && o[0] == rf[0].tok[2] && fnv(lm_.ptr, vb) == rf[0].h[2],
           "4: sequence 0's next solo window (after the T=2 commit and the batch window) equals the reference" + (g ? "" : ": " + err));
        if (!step_ok(g && commit(1, err), "4: commit(1)")) return 3;
        ts[0] = 3;
    }
    // 5. the twins in reverse order with sequence 0 as the last row
    {
        std::vector<int> rows;
        for (int i = Pn - 1; i >= 1; --i) rows.push_back(Pn + i + 1);
        rows.push_back(0);
        d = bsteps(rows, 8);
        ok(d.empty(), "5: S=" + std::to_string(rows.size()) + " [" + list(rows) + "] (reversed twins, sequence 0 a row), 8 windows: equal the reference" +
                          (d.empty() ? "" : ": " + d));
    }
    // 6. S = 1 on slot 1: 8 more reference steps (48-55 with 4 prompts)
    {
        const int k6 = ts[1];
        d = bsteps({1}, 8);
        ok(d.empty() && ts[1] == k6 + 8, "6: S=1 [1], 8 windows: reference steps " + std::to_string(k6) + "-" + std::to_string(k6 + 7) +
                                             (d.empty() ? "" : ": " + d));
    }
    // 7. checkpoints around a batch window (a slot and sequence 0 as its rows): save, a window, restore, the same window
    {
        const int q = Pn >= 2 ? 2 : 1;
        strata::core::ConversationCheckpoint cq, cz;
        SeqView vq = view(q);
        const int32_t pq[2] = {vq.owner->ple_prev[0], vq.owner->ple_prev[1]}, pz[2] = {ss_->ple_prev[0], ss_->ple_prev[1]};
        const int kq = ts[(size_t) q], kz = ts[0];
        bool g = seq_checkpoint_save(q, cq, err) && seq_checkpoint_save(0, cz, err);
        const std::vector<int> rows = {q, 0};
        const std::string d1 = g ? bstep(rows, true) : "checkpoint_save: " + err;
        const uint64_t h1q = bh[0], h1z = bh[1];
        g = g && seq_checkpoint_restore(q, cq, err) && seq_checkpoint_restore(0, cz, err);
        vq.owner->ple_prev[0] = pq[0];   // the token window is the caller's (conversation_checkpoint_restore: from c.ids)
        vq.owner->ple_prev[1] = pq[1];
        ss_->ple_prev[0] = pz[0];
        ss_->ple_prev[1] = pz[1];
        ts[(size_t) q] = kq;
        ts[0] = kz;
        const std::string d2 = g ? bstep(rows, true) : "checkpoint_restore: " + err;
        ok(g && d1.empty() && d2.empty() && bh[0] == h1q && bh[1] == h1z,
           "7: seq_checkpoint_save(" + std::to_string(q) + ", 0), a window [" + list(rows) + "], restore, the window again: the same tokens "
           "and logits, both the reference's" + (d1.empty() ? "" : ": " + d1) + (d2.empty() ? "" : ": " + d2));
    }
    // 8. the pending guard on a real batch window; bad windows refused first
    {
        const int q = Pn >= 3 ? 3 : 1;
        {
            std::string e;
            const uint64_t hq0 = state_hash(q), hz0 = state_hash(0);
            int sq[MAXT + 1] = {q, q}, keep1[MAXT] = {1, 1};
            int32_t tk[MAXT + 1] = {px0[0], px0[0]}, o[MAXT + 1];
            int64_t ps[MAXT + 1] = {plen[(size_t) tp[(size_t) q]] + ts[(size_t) q], plen[(size_t) tp[(size_t) q]] + ts[(size_t) q]};
            bool r = !run_batch(sq, 0, tk, ps, o, e) && !run_batch(sq, MAXT + 1, tk, ps, o, e) && !run_batch(sq, 2, tk, ps, o, e);
            int none[1] = {n + 1}, neg_q[1] = {-1};
            r = r && !run_batch(none, 1, tk, ps, o, e) && !run_batch(neg_q, 1, tk, ps, o, e);
            int64_t far[1] = {max_cells_ - 2}, neg[1] = {-1};
            r = r && !run_batch(sq, 1, tk, far, o, e) && !run_batch(sq, 1, tk, neg, o, e);
            int32_t badtok[1] = {-5};
            r = r && !run_batch(sq, 1, badtok, ps, o, e) && !commit_batch(keep1, e) && !copy_logits_batch(0, nullptr);
            ok(r && !bpending_ && state_hash(q) == hq0 && state_hash(0) == hz0,
               "8: bad batch windows (0 or 9 rows, a sequence twice, no such sequence, past the context, a negative cell, a bad "
               "token) and commit_batch without a window fail and change nothing (last: " + e + ")");
        }
        d = bstep({q}, false);   // run, not committed
        ok(d.empty() && bpending_, "8: the window before the guard checks [" + std::to_string(q) + "] equals the reference" + (d.empty() ? "" : ": " + d));
        const uint64_t hz = state_hash(0), hq = state_hash(q);
        std::string e;
        auto refused = [&](bool r) { const bool g = !r && e == kBatchPending; e.clear(); return g; };
        int32_t o[MAXT], tk[1] = {px0[0]}, dr[8];
        int64_t tk64[1] = {px0[0]};
        float prb[8];
        int nd = 0;
        strata::core::ConversationCheckpoint cc;
        const int64_t at = plen[0] + ts[0];
        bool g = refused(run(1, tk, at, true, o, e));
        g = refused(prompt(tk64, 1, at, nullptr, e)) && g;
        g = refused(prompt_chunk(tk, 1, at, e)) && g;
        g = refused(checkpoint_save(cc, e)) && g;
        g = refused(checkpoint_restore(cs, e)) && g;
        g = refused(seq_copy(q, 0, 10, true, e)) && g;
        g = refused(seq_copy(0, q, 10, false, e)) && g;
        g = refused(seq_reset(q, e)) && g;
        g = refused(seq_checkpoint_save(q, cc, e)) && g;
        g = refused(seq_checkpoint_restore(q, cs, e)) && g;
        g = refused(mtp_prefill(tk, 1, 0, e)) && g;
        g = refused(mtp_draft(1, tk, 0, 0, 1, dr, prb, 0.f, &nd, e)) && g;
        {
            int sq[1] = {q};
            int64_t ps[1] = {plen[(size_t) tp[(size_t) q]] + ts[(size_t) q]};
            g = !run_batch(sq, 1, tk, ps, o, e) && e.find("not committed") != std::string::npos && g;
            e.clear();
        }
        g = !commit(1, e) && g;   // last_T_ 0
        e.clear();
        reset();   // logs, changes nothing
        const bool pend = window_batch_pending(this);
        const bool cl = copy_logits_batch(0, lrow.data()) && fnv(lrow.data(), vb) == bh[0] && !copy_logits_batch(1, lrow.data());
        int k0[1] = {0}, k1[1] = {1};
        g = !commit_batch(k0, e) && bpending_ && g;   // a row keeps its one token
        e.clear();
        const bool same = state_hash(0) == hz && state_hash(q) == hq;
        const bool cm = commit_batch(k1, err) && !bpending_ && !window_batch_pending(this);
        if (cm) ++ts[(size_t) q];
        ok(g && pend && cl && same && cm,
           "8: while a batch window is pending, run, prompt, prompt_chunk, checkpoint_save/restore, seq_copy/_kv, seq_reset, "
           "seq_checkpoint_save/restore, mtp_prefill, mtp_draft, run_batch, commit and commit_batch(keep 0) refuse; reset logs; "
           "the state is unchanged and its logits readable; commit_batch clears it");
        {   // committed, R_ still holds the batch window's rows: the draft layer refuses to read them (no solo window since)
            auto refused_r = [&](bool r) { const bool g2 = !r && e == kBatchRowsInR; e.clear(); return g2; };
            bool rr = batch_rows_in_R();
            const bool ndrafter = !mtp_on_;
            if (!ndrafter) {
                rr = refused_r(mtp_draft(1, tk, at, 0, 1, dr, prb, 0.f, &nd, e)) && rr;
                if (mpsrc_ == nullptr && mtp_src_ == nullptr) rr = refused_r(mtp_prefill(tk, 1, at, e)) && rr;
            }
            e.clear();
            ok(rr && state_hash(0) == hz && !bpending_, std::string("8: committed, R_ holds the batch rows: mtp_draft and mtp_prefill "
               "(no prompt rows named) refuse to read them, nothing changes") + (ndrafter ? " (no drafter loaded: the flag only)" : ""));
        }
        d = bstep({q}, true);
        ok(d.empty(), "8: the sequence goes on after the guard: its next window equals the reference" + (d.empty() ? "" : ": " + d));
    }
    // 8b. S = n rows: sequence 0 as row 0, every slot but the pristine twin, at mixed cells (9 .. 2104)
    {
        std::vector<int> rows = {0};
        for (int i = 1; i <= Pn; ++i) rows.push_back(i);
        for (int i = 1; i < Pn; ++i) rows.push_back(Pn + i + 1);
        if ((int) rows.size() > MAXT) rows.resize(MAXT);
        d = bsteps(rows, 4);
        ok(d.empty(), "8b: S=" + std::to_string(rows.size()) + " [" + list(rows) + "], 4 windows: equal the reference" + (d.empty() ? "" : ": " + d));
    }
    // 8c. the other window sizes (S = 3, 5, 6, 7; 8b ran 8, the steps above 1, 2 and 4): every row-independent kernel
    // is specialized by its row count (gemv#S, the hyper-connection reads, the router, the MoE plan), so each S is
    // compared with solo T=1 on its own.  Rows: a rotation of every sequence with a reference (odd S reversed), so the
    // sequences sit at other rows and mixed cells; 3 windows each (a build, then cache hits with patched positions).
    {
        std::vector<int> all;
        for (int q = 0; q <= n; ++q)
            if (tp[(size_t) q] >= 0) all.push_back(q);
        const int m = (int) all.size();
        for (int S : {3, 5, 6, 7}) {
            if (S > m) {
                std::fprintf(stderr, "strata metal: self-test: 8c: S=%d not run: %d sequences hold a reference\n", S, m);
                continue;
            }
            std::vector<int> rows;
            for (int j = 0; j < S; ++j) rows.push_back(all[(size_t) ((S + j) % m)]);
            if (S % 2) std::reverse(rows.begin(), rows.end());
            d = bsteps(rows, 3);
            ok(d.empty(), "8c: S=" + std::to_string(S) + " [" + list(rows) + "], 3 windows: equal the reference" + (d.empty() ? "" : ": " + d));
        }
    }
    // 8d. S4, draft rows per slot (run_batch_groups): sequences of 2 rows (the step's input token and a draft) beside
    // sequences of 1.  A T = 2 window's rows equal T = 1's (step 4), so each kept row equals its solo reference step: a
    // right draft is kept (keep 2), a wrong one rejected (keep 1: the fold of 1 and the indexer tail repair), and the
    // windows after either equal the reference again (a one-row window over the same sequences closes each layout)
    if (partial_) {
        std::fprintf(stderr, "strata metal: self-test: skip 8d (draft rows): STRATA_METAL_PARTIAL=1 refuses them\n");
        ++skipped;
    } else {
        std::vector<int> all;
        for (int q = 0; q <= n; ++q)
            if (tp[(size_t) q] >= 0) all.push_back(q);
        auto pstep = [&](const std::vector<std::pair<int, int>>& qs, bool right) -> std::string {
            const int G = (int) qs.size();
            int sq[MAXT], nt[MAXT], keep[MAXT];
            int32_t tk[MAXT], o[MAXT];
            int64_t ps[MAXT];
            int S = 0;
            for (int g = 0; g < G; ++g) {
                const int q = qs[(size_t) g].first, i = tp[(size_t) q], k = ts[(size_t) q];
                sq[g] = q;
                nt[g] = qs[(size_t) g].second;
                if (i < 0 || k + nt[g] > NREF) return "sequence " + std::to_string(q) + " has no reference step";
                tk[S] = k == 0 ? px0[(size_t) i] : rf[(size_t) i].tok[(size_t) k - 1];
                const int32_t good = rf[(size_t) i].tok[(size_t) k];
                if (nt[g] == 2) tk[S + 1] = right ? good : (good + 1) % n_vocab_;
                ps[g] = plen[(size_t) i] + k;
                keep[g] = nt[g] == 2 && right ? 2 : 1;
                S += nt[g];
            }
            if (!run_batch_groups(sq, nt, G, tk, ps, o, err)) return "run_batch_groups: " + err;
            std::string bad;
            for (int g = 0, s = 0; g < G; s += nt[g], ++g) {
                const int q = sq[g], i = tp[(size_t) q], k = ts[(size_t) q];
                for (int t = 0; t < keep[g]; ++t) {   // the kept rows (a rejected draft's row has no reference)
                    const uint64_t h = fnv(lm_.as<float>() + (size_t) (s + t) * n_vocab_, vb);
                    if (o[s + t] != rf[(size_t) i].tok[(size_t) (k + t)] || h != rf[(size_t) i].h[(size_t) (k + t)])
                        bad += "row " + std::to_string(s + t) + " (sequence " + std::to_string(q) + ", step " + std::to_string(k + t) +
                               "): token " + std::to_string(o[s + t]) + " vs " + std::to_string(rf[(size_t) i].tok[(size_t) (k + t)]) +
                               (h != rf[(size_t) i].h[(size_t) (k + t)] ? ", logits differ; " : ", logits equal; ");
                }
            }
            if (!commit_batch(keep, err)) return bad + "commit_batch: " + err;
            for (int g = 0; g < G; ++g) ts[(size_t) sq[g]] += keep[g];
            return bad;
        };
        const int m = (int) all.size();
        // the layouts (row counts in order; P = a pair): P, P1P, 1PPP (7 rows), PPPP (8 rows)
        const std::vector<std::vector<int>> lays = {{2}, {2, 1, 2}, {1, 2, 2, 2}, {2, 2, 2, 2}};
        for (size_t li = 0; li < lays.size(); ++li) {
            const auto& lay = lays[li];
            if ((int) lay.size() > m) continue;
            std::vector<std::pair<int, int>> qs;
            std::vector<int> ones;
            std::string ls;
            for (size_t j = 0; j < lay.size(); ++j) {
                const int q = all[(j + li * 2) % (size_t) m];
                qs.push_back({q, lay[j]});
                ones.push_back(q);
                ls += (j ? "," : "") + std::to_string(q) + (lay[j] == 2 ? "P" : "");
            }
            d = "";
            for (int w = 0; w < 4 && d.empty(); ++w) {
                d = pstep(qs, w % 2 == 0);
                if (!d.empty()) d = "window " + std::to_string(w) + (w % 2 == 0 ? " (right drafts): " : " (wrong drafts): ") + d;
            }
            if (d.empty()) d = bsteps(ones, 1);
            ok(d.empty(), "8d: draft rows [" + ls + "], 4 windows (right, wrong, right, wrong drafts) and a one-row window: every kept "
                              "row equals the reference" + (d.empty() ? "" : ": " + d));
        }
        // 8e. copy drafts in slots (STRATA_BATCH_SFX): sequences of 3 and 4 rows (the step's token and 2-3 drafts) beside
        // sequences of 1 and 2, the drafts right up to a point (r of them; the rest wrong): the kept prefix is 1 + r rows,
        // each equal to its solo reference step, folded per sequence; the windows after equal the reference again
        auto gstep = [&](const std::vector<std::array<int, 3>>& qs) -> std::string {   // (sequence, rows, right drafts)
            const int G = (int) qs.size();
            int sq[MAXT], nt[MAXT], keep[MAXT];
            int32_t tk[MAXT], o[MAXT];
            int64_t ps[MAXT];
            int S = 0;
            for (int g = 0; g < G; ++g) {
                const int q = qs[(size_t) g][0], i = tp[(size_t) q], k = ts[(size_t) q];
                sq[g] = q;
                nt[g] = qs[(size_t) g][1];
                if (i < 0 || k + nt[g] > NREF) return "sequence " + std::to_string(q) + " has no reference step";
                tk[S] = k == 0 ? px0[(size_t) i] : rf[(size_t) i].tok[(size_t) k - 1];
                const int r = std::min(qs[(size_t) g][2], nt[g] - 1);
                for (int t = 1; t < nt[g]; ++t) {
                    const int32_t good = rf[(size_t) i].tok[(size_t) (k + t - 1)];
                    tk[S + t] = t <= r ? good : (good + 1 + t) % n_vocab_;
                }
                ps[g] = plen[(size_t) i] + k;
                keep[g] = 1 + r;
                S += nt[g];
            }
            if (!run_batch_groups(sq, nt, G, tk, ps, o, err)) return "run_batch_groups: " + err;
            std::string bad;
            for (int g = 0, s = 0; g < G; s += nt[g], ++g) {
                const int q = sq[g], i = tp[(size_t) q], k = ts[(size_t) q];
                for (int t = 0; t < keep[g]; ++t) {
                    const uint64_t h = fnv(lm_.as<float>() + (size_t) (s + t) * n_vocab_, vb);
                    if (o[s + t] != rf[(size_t) i].tok[(size_t) (k + t)] || h != rf[(size_t) i].h[(size_t) (k + t)])
                        bad += "row " + std::to_string(s + t) + " (sequence " + std::to_string(q) + ", step " + std::to_string(k + t) +
                               "): token " + std::to_string(o[s + t]) + " vs " + std::to_string(rf[(size_t) i].tok[(size_t) (k + t)]) +
                               (h != rf[(size_t) i].h[(size_t) (k + t)] ? ", logits differ; " : ", logits equal; ");
                }
            }
            if (!commit_batch(keep, err)) return bad + "commit_batch: " + err;
            for (int g = 0; g < G; ++g) ts[(size_t) sq[g]] += keep[g];
            return bad;
        };
        // the layouts (rows per sequence in order) and, per window, the right drafts of each: all, part, none
        const std::vector<std::vector<int>> glays = {{4}, {3, 1}, {1, 4, 3}, {4, 4}, {2, 3, 3}};
        for (size_t li = 0; li < glays.size(); ++li) {
            const auto& lay = glays[li];
            if ((int) lay.size() > m) continue;
            std::vector<int> ones;
            std::string ls;
            for (size_t j = 0; j < lay.size(); ++j) {
                ones.push_back(all[(j + li * 3) % (size_t) m]);
                ls += (j ? "," : "") + std::to_string(ones.back()) + "x" + std::to_string(lay[j]);
            }
            d = "";
            for (int w = 0; w < 4 && d.empty(); ++w) {
                std::vector<std::array<int, 3>> qs;
                for (size_t j = 0; j < lay.size(); ++j)   // window 0 all right, 1 one right, 2 none, 3 all but the last
                    qs.push_back({ones[j], lay[j], w == 0 ? lay[j] - 1 : w == 1 ? 1 : w == 2 ? 0 : std::max(0, lay[j] - 2)});
                d = gstep(qs);
                if (!d.empty()) d = "window " + std::to_string(w) + ": " + d;
            }
            if (d.empty()) d = bsteps(ones, 1);
            ok(d.empty(), "8e: copy-draft rows [" + ls + "], 4 windows (all, one, none, all but the last draft right) and a one-row "
                              "window: every kept row equals the reference" + (d.empty() ? "" : ": " + d));
        }
    }
    // ================================================================================================ X: elastic
    // slots (STRATA_METAL_SLOTS_ELASTIC=1; docs/METAL_ELASTIC_B_SPEC.md 13.2): retire, no running row cut, add back
    // (no K/V clear), admission into the new slot, NaN-filled K/V, the ledger on the device, Metal refusing, errors.
    // Run before 9's timings (which overwrite every sequence's state); every slot is present again at the end.
    if (elastic_) {
        const double t_x = now_ms();
        const uint64_t per = seq_bytes_at(max_cells_);
        if (n < 4 || Pn < 2 || n != 2 * Pn) {
            ok(false, "X: at least 4 slots present (" + std::to_string(n) + ")");
            return 3;
        }
        // the sim file (test only): written by rename so that each version is a new inode
        const bool sim_set = std::getenv("STRATA_METAL_SLOTS_SIM") != nullptr;
        const std::string sim_path = sim_set ? std::getenv("STRATA_METAL_SLOTS_SIM")
                                             : (std::filesystem::temp_directory_path() / ("strata-elastic-sim-" + std::to_string(getpid()))).string();
        if (!sim_set) setenv("STRATA_METAL_SLOTS_SIM", sim_path.c_str(), 1);
        auto sim_write = [&](const std::string& body) {
            const std::string tmp = sim_path + ".tmp";
            if (std::FILE* f = std::fopen(tmp.c_str(), "w")) {
                std::fputs(body.c_str(), f);
                std::fclose(f);
                std::rename(tmp.c_str(), sim_path.c_str());
            }
        };
        auto foot = [&](double& avail) { const ArenaMem m = mem_reading(); avail = m.available; return m.proc_footprint; };
        auto sleep_s = [](double sec) { std::this_thread::sleep_for(std::chrono::milliseconds((int) (sec * 1000))); };
        auto prompts = [&]() { std::vector<int> r; for (int i = 1; i <= Pn; ++i) r.push_back(i); return r; };
        // X1. retire slot n (an idle twin)
        {
            const int q = n;
            strata::core::SessionState* o = view(q).owner;
            WindowKv kv{};
            std::string e;
            const strata::core::QsaState* st = o->qsa_states && o->qsa_alloc > 0 ? o->qsa_states + o->qsa_ord0 : nullptr;
            const bool kv_before = st == nullptr || kv_of(st, kv, e) == 1;
            const uint64_t h0 = state_hash(0), h1 = state_hash(1), live0 = cx_->live();
            double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            const double f0 = foot(a0);
            const int r = slot_retire(q, e);
            const double f1 = foot(a1);
            sleep_s(1.0);
            const double f2 = foot(a2);
            sleep_s(2.0);
            const double f3 = foot(a3);
            bool g = r == 1 && live0 - cx_->live() == per && !present(q) && seq_of(o) == -1 && owner_absent(o) && !owner_absent(ss_) &&
                     !owner_absent(view(1).owner);
            int sq[1] = {q};
            int32_t tk[1] = {px0[0]}, oo[MAXT];
            int64_t ps[1] = {10};
            strata::core::ConversationCheckpoint cc;
            g = g && !run_batch(sq, 1, tk, ps, oo, e) && !bpending_ && !seq_copy(0, q, 10, true, e) && !seq_copy(q, 0, 10, true, e) &&
                !seq_copy(1, q, 10, false, e) && !seq_reset(q, e) && !seq_checkpoint_save(q, cc, e) && !seq_checkpoint_restore(q, cs, e);
            const bool kv_after = st == nullptr || kv_of(st, kv, e) == 0;
            ok(g && kv_before && kv_after && state_hash(0) == h0 && state_hash(1) == h1,
               "X1: slot_retire(" + std::to_string(q) + "): live() down by exactly " + std::to_string(per) + " B, absent, seq_of -1, "
               "owner_absent (window_seq_of would abort), run_batch / seq_copy / seq_copy_kv / seq_reset / seq_checkpoint_save/restore "
               "refuse, kv_of finds nothing" + (st ? "" : " (no QSA states: kv_of not checked)") + ", nothing else changes (last: " + e + ")");
            std::fprintf(stderr, "strata metal: self-test: X1: footprint %.2f -> %.2f GB at once -> %.2f GB 1 s later -> %.2f GB 3 s later; "
                                 "available %.2f -> %.2f -> %.2f -> %.2f GB (%s)\n", f0 / gb, f1 / gb, f2 / gb, f3 / gb, a0 / gb, a1 / gb,
                         a2 / gb, a3 / gb,
                         a1 - a0 > 0.5 * per ? "the memory leaves at once" : a2 - a0 > 0.5 * per ? "available lags, back within 1 s"
                                                                     : a3 - a0 > 0.5 * per ? "available lags, back within 3 s" : "available lags past 3 s");
        }
        // X2. no running row cut: the prompts' slots and the twins but the last two run; slot n - 1 (idle) retires between
        {
            std::vector<int> rows = prompts();
            for (int q = Pn + 1; q <= n - 2; ++q) rows.push_back(q);
            std::string e;
            d = bsteps(rows, 3);
            double a0 = 0, a1 = 0, a2 = 0;
            const double f0 = foot(a0);
            const int r = d.empty() ? slot_retire(n - 1, e, true) : -1;   // against X1's plain free: the pages purged first
            const double f1 = foot(a1);
            const std::string d2 = d.empty() ? bsteps(rows, 1) : "";
            sleep_s(1.0);
            const double f2 = foot(a2);
            const std::string d3 = d2.empty() ? bsteps(rows, 2) : "";
            std::fprintf(stderr, "strata metal: self-test: X2: a retire with the pages purged first: footprint %.2f -> %.2f GB at once -> %.2f GB "
                                 "1 s later; available %.2f -> %.2f -> %.2f GB\n", f0 / gb, f1 / gb, f2 / gb, a0 / gb, a1 / gb, a2 / gb);
            ok(d.empty() && r == 1 && d2.empty() && d3.empty() && !present(n - 1),
               "X2: S=" + std::to_string(rows.size()) + " [" + list(rows) + "], 3 windows, slot_retire(" + std::to_string(n - 1) +
                   ") between (pages purged), 3 more: every row's token and logits equal the reference" + (d.empty() ? "" : ": " + d) +
                   (d2.empty() ? "" : ": " + d2) + (d3.empty() ? "" : ": " + d3) +
                   (r == 1 ? "" : " (retire: " + e + ")"));
        }
        // X3. add slot n back: try_alloc, the state zeroed, the K/V not cleared
        const int src = Pn >= 3 ? 3 : 1;   // the 2040-token prompt: its decode crosses the 2051-cell selection threshold
        double add_ms = 0, foot_add = 0, avail_add = 0;
        {
            std::string e;
            const uint64_t live0 = cx_->live(), h0 = state_hash(0), h1 = state_hash(1);
            const double t = now_ms();
            const int r = slot_add(n, e);
            add_ms = now_ms() - t;
            foot_add = foot(avail_add);
            ok(r == 1 && present(n) && cx_->live() - live0 == per && zero_state(n) && seq_of(owners_[(size_t) n - 1]) == n &&
                   !owner_absent(owners_[(size_t) n - 1]) && state_hash(0) == h0 && state_hash(1) == h1,
               "X3: slot_add(" + std::to_string(n) + ") = " + std::to_string(r) + ": live() up by " + std::to_string(per) +
                   " B, the state as a freshly zeroed sequence's, the owner back, nothing else changes" + (r == 1 ? "" : ": " + e));
            tp[(size_t) n] = -1;
        }
        // X4. admission into the re-added slot: seq_copy(prompt slot -> n), then n decodes beside the prompts' slots
        {
            const std::vector<int> base = prompts();
            std::vector<int> rows = base;
            rows.push_back(n);
            d = bstep(base, true);   // the window before (no slot n)
            const double ms_before = bms_;
            const int64_t upto = plen[(size_t) tp[(size_t) src]] + ts[(size_t) src];
            const bool cp = seq_copy(src, n, upto, true, err);
            tp[(size_t) n] = tp[(size_t) src];
            ts[(size_t) n] = ts[(size_t) src];
            const std::string d1 = cp ? bstep(rows, true) : "seq_copy: " + err;
            const double ms_first = bms_;
            double av = 0;
            const double foot_first = foot(av);
            const std::string d2 = d1.empty() ? bsteps(rows, 3) : "";
            const double ms_next = bms_;
            ok(d.empty() && cp && d1.empty() && d2.empty(),
               "X4: seq_copy(" + std::to_string(src) + " -> " + std::to_string(n) + ", " + std::to_string(upto) + " cells), then S=" +
                   std::to_string(rows.size()) + " [" + list(rows) + "], 4 windows: slot " + std::to_string(n) + " equals prompt " +
                   std::to_string(tp[(size_t) src]) + "'s reference, every other row too" + (d.empty() ? "" : ": " + d) + (d1.empty() ? "" : ": " + d1) +
                   (d2.empty() ? "" : ": " + d2));
            std::fprintf(stderr, "strata metal: self-test: X3: the add %.1f ms (the start's alloc clears: about 82 ms a slot), footprint "
                                 "%.2f GB after it, %.2f GB after the first window that binds it; that window %.2f ms (S=%d) vs the one before "
                                 "%.2f ms (S=%d) and the next %.2f ms (S=%d): %s\n", add_ms, foot_add / gb, foot_first / gb, ms_first,
                         (int) rows.size(), ms_before, (int) base.size(), ms_next, (int) rows.size(),
                         ms_first - ms_next > 10.0 ? "the first window STALLS (> 10 ms over the next: B6 touches the pages)" : "no stall (within 10 ms of the next)");
        }
        // X5. as X4 into slot n - 1 (retired in X2), its K/V, scales and pooled rows filled with 0xFF (NaN as fp16 and as f32)
        {
            std::string e;
            const int q = n - 1;
            const int r = slot_add(q, e);
            if (r == 1) {
                warm_join(q);   // the helpers write the pages the 0xFF fill writes
                Seq& sq = *seqs_[(size_t) q - 1];
                const size_t MAXC = (size_t) sq.cap, MB = MAXC / 4 + 2;
                const KvCell kv = kv_cell();
                for (size_t j = 0; j < sq.kq.size(); ++j) {
                    std::memset(sq.kq[j].ptr, 0xFF, MAXC * kv.k);
                    std::memset(sq.vq[j].ptr, 0xFF, MAXC * kv.v);
                    std::memset(sq.ksc[j].ptr, 0xFF, kv_sc_bytes(MAXC, kv.ks));
                    std::memset(sq.vsc[j].ptr, 0xFF, kv_sc_bytes(MAXC, kv.vs));
                    std::memset(sq.pooled[j].ptr, 0xFF, MB * kPooledRow);
                }
            }
            const int64_t upto = plen[(size_t) tp[(size_t) src]] + ts[(size_t) src];
            const bool cp = r == 1 && seq_copy(src, q, upto, true, err);
            tp[(size_t) q] = cp ? tp[(size_t) src] : -1;
            ts[(size_t) q] = ts[(size_t) src];
            std::vector<int> rows = prompts();
            rows.push_back(n);
            rows.push_back(q);
            d = cp ? bsteps(rows, 4) : "add / seq_copy: " + e + err;
            ok(cp && d.empty(), "X5: slot_add(" + std::to_string(q) + "), its K/V, scales and pooled rows 0xFF, seq_copy(" + std::to_string(src) +
                                    " -> " + std::to_string(q) + ", " + std::to_string(upto) + " cells), S=" + std::to_string(rows.size()) + " [" +
                                    list(rows) + "], 4 windows: equal the reference (no clear needed)" + (d.empty() ? "" : ": " + d));
        }
        // X7. Metal refusing: the first buffer, then the 100th (the 99 made are given back); nothing changes either time
        {
            std::string e;
            const int q = n;
            const int r0 = slot_retire(q, e);
            const uint64_t live0 = cx_->live(), h0 = state_hash(0), h1 = state_hash(1);
            sim_write("refuse_alloc 1\n");
            const int r1 = slot_add(q, e);
            const bool same1 = !present(q) && cx_->live() == live0;
            sim_write("refuse_alloc 100\n");
            const int r2 = slot_add(q, e);
            const bool same2 = !present(q) && cx_->live() == live0;
            ElasticIn in;
            ElasticPlan pl;
            const bool room = slot_room(in, pl, e);
            sim_write("keep_gb -1\n");
            const int r3 = slot_add(q, e);   // the back-off is the ledger's (addable 0); slot_add itself makes the slot
            tp[(size_t) q] = -1;
            refused_ms_ = -1;   // the back-off ends here for the rest of the test (X6 reads addable)
            ok(r0 == 1 && r1 == 0 && same1 && r2 == 0 && same2 && room && in.backoff && pl.addable == 0 && r3 == 1 && zero_state(q) &&
                   state_hash(0) == h0 && state_hash(1) == h1,
               "X7: refuse_alloc 1 and 100: slot_add 0, the slot absent, live() unchanged; the ledger's back-off (addable 0); then "
               "slot_add 1; nothing else changes");
        }
        // X8. programming errors: -1 and nothing changes
        {
            std::string e;
            const uint64_t live0 = cx_->live(), h0 = state_hash(0), h1 = state_hash(1);
            const int pres = slots_present();
            bool g = slot_add(1, e) == -1 && slot_add(0, e) == -1 && slot_add(n_slots() + 1, e) == -1 && slot_add(-1, e) == -1 &&
                     slot_retire(0, e) == -1 && slot_retire(n_slots() + 1, e) == -1;
            const int r = slot_retire(n, e);
            g = g && r == 1 && slot_retire(n, e) == -1;   // absent now
            bpending_ = true;
            g = g && slot_add(n, e) == -1 && e == kBatchPending && slot_retire(1, e) == -1 && e == kBatchPending;
            bpending_ = false;
            g = g && slot_add(n, e) == 1;
            tp[(size_t) n] = -1;
            ok(g && slots_present() == pres && cx_->live() == live0 && state_hash(0) == h0 && state_hash(1) == h1,
               "X8: slot_add of a present slot, of 0, -1 and past the range, slot_retire of 0, past the range and of an absent slot, both "
               "while a batch window is pending: -1, nothing changes");
        }
        // X6. the ledger on the device: a pretended keep that asks for 2 retires; the gate; the retires one per reading;
        // the keep put back: the room for them again; added back
        {
            std::string e;
            std::vector<int> idle_q;
            for (int q = n; q > Pn; --q) idle_q.push_back(q);   // the twins, the highest first
            auto plan_eq = [](const ElasticPlan& a, const ElasticPlan& b) {
                return a.free == b.free && a.slack == b.slack && a.room == b.room && a.addable == b.addable && a.budget_to == b.budget_to &&
                       a.deficit == b.deficit && a.warn == b.warn && a.retire == b.retire && a.retire_need == b.retire_need && a.bind == b.bind &&
                       a.nothing_left == b.nothing_left && a.grow_to == b.grow_to;
            };
            // Us: slot n was made again in X8 and only its state written (its K/V untouched); the other slots were cleared
            // at start (alloc), filled (X5) or copied into
            auto read_room = [&](int idle, ElasticIn& in, ElasticPlan& pl) {
                in = ElasticIn{};
                in.idle = idle;
                in.us = present(n) ? elastic_untouched((double) per, 0) : 0.0;
                return slot_room(in, pl, e);
            };
            auto line = [&](const char* what, const ElasticIn& in, const ElasticPlan& pl) {
                std::fprintf(stderr, "strata metal: self-test: X6: %s: available %.2f, keep %.2f, live %.2f GB, %d present, idle %d, level %d: free "
                                     "%.2f (%s) slack %.2f room %.2f GB, addable %d, deficit %d, retire %d of %d\n", what, in.m.available / gb,
                             arena_keep(in.m) / gb, in.live / gb, in.present, in.idle, in.level, pl.free / gb,
                             pl.bind == 0 ? "RAM" : pl.bind == 1 ? "anonymous" : "resident", pl.slack / gb, pl.room / gb, pl.addable, pl.deficit,
                             pl.retire, pl.retire_need);
            };
            ElasticIn in0, in1, in2;
            ElasticPlan p0, p1, p2;
            bool g = read_room((int) idle_q.size(), in0, p0);
            line("the real reading", in0, p0);
            g = g && plan_eq(p0, elastic_plan(in0)) && in0.live == (double) cx_->live() && in0.present == n && in0.range == n_slots() &&
                in0.per == (double) per && (std::getenv("STRATA_METAL_KEEP_FREE_GB") ? in0.m.keep_gb >= 0 : in0.m.keep_gb < 0);
            // the keep that puts the RAM term 1 GB + 1.5 slots under 0 for a reading taken just before (2 retires asked):
            // pinned again before the gate's second reading, because macOS's available moves by GBs within a second
            // (the first run of this test: 44.6 to 72.5 GB around this step)
            double keep_x = 0;
            char body[64] = "";
            auto pin = [&]() {
                // the reading slot_room takes (20.6: the pack out of the file cache before a busy reading), not mem_reading's
                ElasticIn ri;
                ElasticPlan rp;
                read_room((int) idle_q.size(), ri, rp);
                const ArenaMem& m = ri.m;
                const double us = present(n) ? elastic_untouched((double) per, 0) : 0.0;
                keep_x = m.available - arena_ple_reserve(m) - 1.0 * kGB - us + 1.0 * kGB + 1.5 * (double) per;
                std::snprintf(body, sizeof body, "keep_gb %.6f\n", keep_x / gb);
                sim_write(body);
            };
            ElasticGate gate;
            pin();
            g = g && read_room((int) idle_q.size(), in1, p1);
            line("the pretended keep", in1, p1);
            const double t1 = now_ms() / 1000.0;
            const bool first = gate.feed(p1, t1);
            sleep_s(1.05);
            pin();
            g = g && read_room((int) idle_q.size(), in2, p2);
            line("the pretended keep, 1 s later", in2, p2);
            const bool open = gate.feed(p2, now_ms() / 1000.0);
            const int need = p2.retire_need;
            // the RAM term binds unless the pretended keep (about available + 1 GB) also lowers a cap below it (a reading of more
            // than about 85 GB available): then more retires are asked, at most the idle ones
            ok(g && plan_eq(p1, elastic_plan(in1)) && plan_eq(p2, elastic_plan(in2)) && std::fabs(in2.m.keep_gb * gb - keep_x) < 1e4 &&
                   p1.deficit && p1.retire == 1 &&
                   (p1.bind == 0 ? p1.retire_need == 2 : p1.retire_need >= 2) && !first && open && need >= 1 && p1.addable == 0,
               "X6: slot_room = elastic_plan on its reading; the sim keep " + std::to_string(keep_x / gb) + " GB: a deficit, " +
                   std::to_string(p1.retire_need) + " retires asked (2 with the RAM term binding), the gate closed on the first reading and "
                   "open 1 s later" + (g ? "" : ": " + e));
            // the retires the plan asked for, one per reading (the keep as pinned last); what each reading after a retire sees
            // is logged: whether the memory shows in available at once (X1)
            int retired = 0;
            ElasticPlan pk = p2;
            ElasticIn ik = in2;
            bool rg = true;
            while (retired < need && retired < (int) idle_q.size()) {
                const uint64_t lv = cx_->live();
                const int q = idle_q[(size_t) retired];
                rg = rg && slot_retire(q, e) == 1 && lv - cx_->live() == per;
                ++retired;
                rg = rg && read_room((int) idle_q.size() - retired, ik, pk);
                line(("after retire " + std::to_string(retired)).c_str(), ik, pk);
            }
            ok(rg && retired == need && retired >= 1 && slots_present() == n - retired,
               "X6: " + std::to_string(retired) + " idle slot(s) retired, one per reading, live() down by a slot each");
            // the keep put back: the room for them again (when the real reading had room before), then added back
            sim_write("keep_gb -1\n");
            ElasticIn ib;
            ElasticPlan pb;
            bool bg = read_room((int) idle_q.size() - retired, ib, pb);
            for (int w = 0; bg && pb.addable < retired && w < 30; ++w) {   // up to 3 s for the memory to show in the reading
                sleep_s(0.1);
                bg = read_room((int) idle_q.size() - retired, ib, pb);
            }
            line("the keep put back", ib, pb);
            if (p0.room >= ib.add_hyst + 0.25 * kGB) {
                ok(bg && pb.addable >= retired && plan_eq(pb, elastic_plan(ib)), "X6: the keep put back: addable " + std::to_string(pb.addable) +
                                                                                     " >= the " + std::to_string(retired) + " retired");
            } else {
                std::fprintf(stderr, "strata metal: self-test: X6: skip \"addable >= retired\": the real reading had %.2f GB of room before "
                                     "(under a slot's hysteresis + 0.25)\n", p0.room / gb);
            }
            bool ag = true;
            for (int k = 0; k < retired; ++k) {
                const int q = idle_q[(size_t) k];
                ag = ag && slot_add(q, e) == 1;
                tp[(size_t) q] = -1;
            }
            ok(ag && slots_present() == n, "X6: added back: " + std::to_string(slots_present()) + " present" + (ag ? "" : ": " + e));
        }
        std::remove(sim_path.c_str());
        if (!sim_set) unsetenv("STRATA_METAL_SLOTS_SIM");
        sim_read();   // the file gone: everything unset
        std::fprintf(stderr, "strata metal: self-test: X (elastic slots) %.1f s\n", (now_ms() - t_x) / 1000.0);
    }
    const double check_s = (now_ms() - t_w2) / 1000.0;
    // 9. timings at short contexts (under 2K cells): one sequence's state (prompt 3 of 777 tokens when there are 4)
    // copied into every sequence; windows of S = 1, 2, 4, 8 rows and solo T = 1, the median of 20 after 4 warm-ups
    {
        const int src = Pn >= 4 ? 4 : 1;
        const int64_t c0 = plen[(size_t) tp[(size_t) src]] + ts[(size_t) src];
        for (int q = 0; q <= n; ++q)
            if (q != src && !step_ok(seq_copy(src, q, c0, true, err), "9: seq_copy for the timings")) return 3;
        const int32_t x0s = rf[(size_t) tp[(size_t) src]].tok[(size_t) ts[(size_t) src] - 1];
        const int W = 24, WARM = 4;
        auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[v.size() / 2]; };
        std::vector<int64_t> cp((size_t) n + 1, c0);
        std::vector<int32_t> ct((size_t) n + 1, x0s);
        std::string line;
        double tS[MAXT + 1] = {}, gS[MAXT + 1] = {};
        int64_t cmax = c0;
        for (int S : {1, 2, 4, 8}) {
            if (S > n) break;
            std::vector<double> ms, gp;
            int rows[MAXT], keep[MAXT];
            for (int s = 0; s < S; ++s) { rows[s] = s + 1; keep[s] = 1; }
            for (int w = 0; w < W; ++w) {
                int32_t tk[MAXT], o[MAXT];
                int64_t ps[MAXT];
                for (int s = 0; s < S; ++s) { tk[s] = ct[(size_t) rows[s]]; ps[s] = cp[(size_t) rows[s]]; }
                if (!step_ok(run_batch(rows, S, tk, ps, o, err) && commit_batch(keep, err), "9: timed batch window")) return 3;
                if (w >= WARM) { ms.push_back(bms_); gp.push_back(last_gpu_ms_); }
                for (int s = 0; s < S; ++s) { ct[(size_t) rows[s]] = o[s]; cmax = std::max(cmax, ++cp[(size_t) rows[s]]); }
            }
            tS[S] = med(ms);
            gS[S] = med(gp);
            char b[160];
            std::snprintf(b, sizeof b, "%sS=%d %.2f / %.2f ms (%d dispatches)", line.empty() ? "" : ", ", S, tS[S], gS[S], last_n_disp_);
            line += b;
        }
        std::vector<double> ms, gp;
        int32_t x = x0s, o[MAXT];
        int64_t c = c0;
        for (int w = 0; w < W; ++w) {
            const double a = now_ms();
            if (!step_ok(run(1, &x, c, true, o, err), "9: timed solo window")) return 3;
            const double b = now_ms() - a;
            if (w >= WARM) { ms.push_back(b); gp.push_back(last_gpu_ms_); }
            if (!step_ok(commit(1, err), "9: solo commit")) return 3;
            x = o[0];
            ++c;
        }
        const int solo_disp = last_n_disp_;
        ok(!copy_logits_batch(0, lrow.data()) && !batch_rows_in_R(),
           "9: a solo window ends the batch rows' logits (copy_logits_batch false) and gives R_ back to the draft layer");
        const double t1 = med(ms), g1 = med(gp);
        std::fprintf(stderr, "strata metal: self-test: 9: window times at cells %lld..%lld (median of %d; host included / GPU): solo T=1 "
                             "%.2f / %.2f ms (%d dispatches); batch %s\n",
                     (long long) c0, (long long) std::max(cmax, c), W - WARM, t1, g1, solo_disp, line.c_str());
        static const double target[MAXT + 1] = {0, 0, 15.9, 0, 24.8, 0, 0, 0, 44.7};
        std::string verdict;
        for (int S : {2, 4, 8}) {
            if (S > n) break;
            char b[128];
            std::snprintf(b, sizeof b, "%sS=%d %.2f %s %.1f", verdict.empty() ? "" : ", ", S, tS[S], tS[S] <= target[S] ? "<=" : "> (OVER)",
                          target[S]);
            verdict += b;
        }
        // measured, not gated: other GPU or CPU load moves these by 10-35% (a quiet pause is the measurement)
        std::fprintf(stderr, "strata metal: self-test: 9: batch window targets (host included, under 2K cells; measured, not gated): %s; "
                             "per row S=8 %.2f ms vs solo T=1 %.2f ms\n", verdict.c_str(), n >= 8 ? tS[8] / 8 : 0.0, t1);
    }
    std::fprintf(stderr, "strata metal: self-test: the W2 checks %.1f s, all %.1f s\n", check_s, (now_ms() - t_w2) / 1000.0);
    const std::string skips = skipped ? ": " + std::to_string(skipped) + " pending-fold checks skipped" : "";
    std::fprintf(stderr, "strata metal: batch self-test (W1 + W2%s): %s (%d checks, %d failed; %s%s)\n", elastic_ ? " + X" : "",
                 fails ? "FAIL" : "PASS", checks, fails, fold_mode.c_str(), skips.c_str());
    return fails ? 3 : 0;
}

// ================================================================================================ the hooks
namespace {
bool window_up() { return g_the_window != nullptr && g_the_window->ready(); }
}  // namespace

uint64_t window_seq_bytes(int64_t max_cells) { return seq_bytes_at(window_cells(max_cells)); }

int64_t window_cc_budget_mib() { return g_cc_budget_mib; }

int window_init_slots(void* w, const std::vector<strata::core::SessionState*>& slots, std::string& err) {
    if (w == nullptr) { err = kWindowNotUp; return -1; }
    return ((Window*) w)->init_slots(slots, err);
}

int window_slots() { return window_up() ? g_the_window->n_slots() : 0; }

int window_seq_of(const strata::core::SessionState* ss) {
    if (!window_up()) return -1;
    if (g_the_window->owner_absent(ss)) {   // R12: never sequence 0's behaviour for an absent slot's session
        std::fprintf(stderr, "strata metal: window_seq_of: the session of a slot that is not present (elastic slots): a driver error\n");
        std::abort();
    }
    return g_the_window->seq_of(ss);
}

bool window_slots_elastic() { return window_up() && g_the_window->slots_elastic(); }

bool window_slot_present(int seq) { return window_up() && g_the_window->present(seq); }

int window_slots_present() { return window_up() ? g_the_window->slots_present() : 0; }

int window_slot_add(int seq, std::string& err) {
    if (!window_up()) { err = kWindowNotUp; return -1; }
    return g_the_window->slot_add(seq, err);
}

int window_slot_retire(int seq, std::string& err) {
    if (!window_up()) { err = kWindowNotUp; return -1; }
    return g_the_window->slot_retire(seq, err, true);   // B1's X2: a plain free keeps the pages; purged first, always
}

bool window_slot_room(ElasticIn& in, ElasticPlan& plan, std::string& err) {
    if (!window_up()) { err = kWindowNotUp; return false; }
    return g_the_window->slot_room(in, plan, err);
}

bool window_pressure_watch(std::function<void()> wake, std::string& err) {
    if (g_pressure) return true;
    if (!window_slots_elastic()) { err = kNotElastic; return false; }
    auto* s = new PressureSource();
    s->wake = std::move(wake);
    if (const char* f = std::getenv("STRATA_METAL_SLOTS_SIM"); f && *f) s->sim = f;
    if (!pressure_watch(*s, err)) {
        delete s;
        return false;
    }
    g_pressure = s;
    return true;
}

int window_pressure_event_level() { return g_pressure ? g_pressure->level.load(std::memory_order_relaxed) : 0; }

uint64_t window_pressure_events() { return g_pressure ? g_pressure->events.load(std::memory_order_acquire) : 0; }

double window_pressure_event_age_ms() {
    return g_pressure && g_pressure->events.load(std::memory_order_acquire) > 0
               ? (double) (pressure_now_ns() - g_pressure->at_ns.load(std::memory_order_relaxed)) / 1e6
               : -1.0;
}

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

int window_kv_of(const strata::core::QsaState* st, WindowKv& out, std::string& err) {
    return window_up() ? g_the_window->kv_of(st, out, err) : 0;
}

void window_mtp_kv_bind(const strata::core::QsaState* st) { g_mtp_kv = st; }

bool window_run_batch(void* w, const int* seqs, int S, const int32_t* tokens, const int64_t* pos, int32_t* out, std::string& err) {
    if (w == nullptr) { err = kWindowNotUp; return false; }
    return ((Window*) w)->run_batch(seqs, S, tokens, pos, out, err);
}

bool window_run_batch_groups(void* w, const int* seqs, const int* ntok, int G, const int32_t* tokens, const int64_t* pos,
                             int32_t* out, std::string& err) {
    if (w == nullptr) { err = kWindowNotUp; return false; }
    return ((Window*) w)->run_batch_groups(seqs, ntok, G, tokens, pos, out, err);
}

bool window_commit_batch(void* w, const int* keep, std::string& err) {
    if (w == nullptr) { err = kWindowNotUp; return false; }
    return ((Window*) w)->commit_batch(keep, err);
}

bool window_copy_logits_batch(void* w, int row, float* host) { return w != nullptr && ((Window*) w)->copy_logits_batch(row, host); }

bool window_batch_pending(void* w) { return w != nullptr && ((Window*) w)->batch_pending(); }

int64_t window_prompt_chunk() { return window_up() ? g_the_window->prompt_piece_rows() : 0; }

int64_t window_prompt_min_rows() { return window_up() ? g_the_window->prompt_piece_min() : 0; }

void window_prompt_ahead(const int64_t* tokens, int64_t n, int64_t pos0) {
    if (window_up()) g_the_window->prompt_ahead(tokens, n, pos0);
}

void window_ple_path(const std::string& path) { g_ple_first_path = path; }

bool window_prompt_first(const int64_t* tokens, int64_t n, int64_t pos0) {
    return window_up() && g_the_window->prompt_first(tokens, n, pos0);
}

bool window_prompt_first_ready() { return !window_up() || g_the_window->prompt_first_ready(); }

void window_mtp_keep(int64_t prompt_len, const int64_t* cuts, int n) {
    if (window_up()) g_the_window->mtp_keep(prompt_len, cuts, n);
}

void window_mtp_next_check(int64_t prompt_len, int64_t next_check) {
    if (window_up()) g_the_window->mtp_next_check(prompt_len, next_check);
}
