// metal/src/engine/window_sample.inc (included by window.cpp, inside namespace strata::metal_engine, after
// window_batch.inc) - the sampling hooks of window_sample.h (docs/METAL_SAMPLING_SPEC.md 6.2).
//
// A sampled row is drawn again on the host from the logits row the window left in shared memory, read after the
// window's command buffers completed: a solo window's row `row` of lm_ (the last window ran its head, row < last_T_),
// or a batch window's row through batch_logits_row, the lookup window_copy_logits_batch also uses.  host_sampler.h's
// chain does the draw (penalties -> top_k -> top_p -> min_p -> temperature -> Philox(seed, position)); lm_ is never
// written.  Nothing here changes a dispatch list, a cache key or a buffer of the window.

namespace {

// sampler.cu's env_flag: set, non-empty and not "0"
bool sample_env_flag(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && *e != '\0' && std::strcmp(e, "0") != 0;
}

// The one-time stderr notes (spec D6, D8, D9); D3's is sampling_off_note().
void sample_note_once(std::atomic<bool>& done, const char* text) {
    if (!done.exchange(true)) std::fprintf(stderr, "strata metal: %s\n", text);
}
std::atomic<bool> g_note_d6{false}, g_note_d8{false}, g_note_d9{false}, g_note_dump{false};

// STRATA_METAL_SAMPLE_TIMING=1: each row's host time (hs::sample: the penalties, the top_k list, the tail), in a 1 us
// histogram up to 2 ms; every 256 rows one stderr line with the process's totals, solo and batch rows apart
//   strata metal: sampled N rows, mean X us, p99 Y us, max Z us (solo N1, p99 Y1 us; batch N2, p99 Y2 us)
// p99 is the upper edge of the bin that holds it (a row of 12.3 us counts in [12, 13): 13); past 2 ms, the max.
struct SampleTiming {
    static constexpr int kBins = 2000;   // 1 us each; the last counts every row of 2 ms or more
    struct Part {
        uint64_t n = 0;
        uint32_t hist[kBins + 1] = {};
        double max_us = 0;
        void add(double us) {
            ++n;
            const int b = us >= kBins ? kBins : (int) us;
            ++hist[b < 0 ? 0 : b];
            if (us > max_us) max_us = us;
        }
        double p99() const {
            if (n == 0) return 0;
            const uint64_t need = (uint64_t) std::ceil(0.99 * (double) n);
            uint64_t c = 0;
            for (int b = 0; b <= kBins; ++b) {
                c += hist[b];
                if (c >= need) return b < kBins ? (double) (b + 1) : max_us;
            }
            return max_us;
        }
    };
    Part all, solo, batch;
    double sum_us = 0;
    void add(bool is_batch, double us) {
        all.add(us);
        (is_batch ? batch : solo).add(us);
        sum_us += us;
        if (all.n % 256 == 0)
            std::fprintf(stderr, "strata metal: sampled %llu rows, mean %.1f us, p99 %.0f us, max %.1f us "
                                 "(solo %llu, p99 %.0f us; batch %llu, p99 %.0f us)\n",
                         (unsigned long long) all.n, sum_us / (double) all.n, all.p99(), all.max_us,
                         (unsigned long long) solo.n, solo.p99(), (unsigned long long) batch.n, batch.p99());
    }
};

// strata::kernels::SamplerParams -> hs::Params: sp.counter is passed per row instead, sp.logit_bias is refused at the
// server (D7: INFO logit_bias=0), sp.greedy is the caller's test, and the Gumbel pick is not ported (D8)
hs::Params to_hs(const strata::kernels::SamplerParams& sp) {
    static const bool gumbel_env = sample_env_flag("STRATA_SPEC_GUMBEL");
    if (gumbel_env || sp.gumbel)
        sample_note_once(g_note_d8, "STRATA_SPEC_GUMBEL (the Gumbel-max pick) is not ported to Metal sampling: rows "
                                    "are drawn with the Philox pick");
    hs::Params p;
    p.top_k = sp.top_k;
    p.top_p = sp.top_p;
    p.min_p = sp.min_p;
    p.temperature = sp.temperature;
    p.min_keep = sp.min_keep;
    p.penalty_last_n = sp.penalty_last_n;
    p.penalty_repeat = sp.penalty_repeat;
    p.penalty_freq = sp.penalty_freq;
    p.penalty_present = sp.penalty_present;
    p.seed = sp.seed;
    return p;
}

}  // namespace

bool sampling_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_METAL_SAMPLING");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();
    return on;
}

void sampling_off_note() {
    static std::atomic<bool> done{false};
    if (!done.exchange(true))
        std::fprintf(stderr, "strata metal: a request asked for temperature > 0, but STRATA_METAL_SAMPLING is not 1: "
                             "decoded greedily\n");
}

void window_sample_prepare(void* w) {
    if (w == nullptr) return;
    Window* x = (Window*) w;
    x->smp_.prepare((int) x->vocab());
}

bool Window::sample_row(int row, bool batch, const hs::Params& p, uint64_t counter, const int32_t* hist, int hist_len,
                        int32_t* tok, std::string& err) {
    const float* lg = nullptr;
    if (batch) {
        lg = batch_logits_row(row);   // window_copy_logits_batch's lookup
    } else if (row >= 0 && row < last_T_ && last_head_) {   // copy_logits' check, and the window ran its head
        lg = lm_.as<float>() + (size_t) row * (size_t) n_vocab_;
    }
    if (lg == nullptr) {
        err = "metal sampling: the window has no logits row " + std::to_string(row);
        return false;
    }
    static const bool timing = sample_env_flag("STRATA_METAL_SAMPLE_TIMING");
    static SampleTiming tm;
    bool nonfinite = false;
    const auto t0 = std::chrono::steady_clock::now();
    const int32_t id = hs::sample(lg, (int) n_vocab_, p, counter, hist, hist_len, smp_, &nonfinite);
    if (timing)
        tm.add(batch, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    if (id < 0) {   // hs::kInvalid: a backstop behind the row checks above
        err = "metal sampling: no token drawn for row " + std::to_string(row);
        return false;
    }
    if (nonfinite)
        sample_note_once(g_note_d9, "a sampled row's tempered logits were not finite (a +inf logit, penalty_repeat <= 0 "
                                    "on a seen token, or a temperature that overflows): its top entry was taken "
                                    "(METAL_SAMPLING_SPEC.md D9)");
    // STRATA_METAL_SAMPLE_DUMP=<dir> (test tooling, spec 8.4's bisection): the row's input logits (before penalties)
    // to <dir>/<seed>-<counter>.f32 and its draw to stderr; a position drawn again (a rejected MTP row) is rewritten
    static const char* dump = std::getenv("STRATA_METAL_SAMPLE_DUMP");
    if (dump != nullptr && *dump != '\0') {
        const std::string path = std::string(dump) + "/" + std::to_string((unsigned long long) p.seed) + "-" +
                                 std::to_string((unsigned long long) counter) + ".f32";
        std::FILE* f = std::fopen(path.c_str(), "wb");
        const bool wrote = f != nullptr && std::fwrite(lg, sizeof(float), (size_t) n_vocab_, f) == (size_t) n_vocab_;
        if (f != nullptr) std::fclose(f);
        if (!wrote) sample_note_once(g_note_dump, ("STRATA_METAL_SAMPLE_DUMP: cannot write " + path).c_str());
        std::fprintf(stderr, "strata metal: sample dump seed %llu counter %llu id %d (%s row %d)\n",
                     (unsigned long long) p.seed, (unsigned long long) counter, (int) id, batch ? "batch" : "solo", row);
    }
    *tok = id;
    return true;
}

bool window_sample_row(void* w, int row, const strata::kernels::SamplerParams& sp, uint64_t counter,
                       const int32_t* hist_dev, int hist_len, int32_t* tok, std::string& err) {
    if (w == nullptr || tok == nullptr) {
        err = "metal sampling: no window";
        return false;
    }
    const hs::Params p = to_hs(sp);
    // D6: the penalties count over the history the serve loop staged (penalty_rows: row t at t * hist_len), read through
    // the shim's host view; without one a penalised request is sampled without its penalties (a note, once)
    const int32_t* hist = nullptr;
    if (p.penalty_last_n > 0 && !hs::penalties_neutral(p)) {
        const int32_t* h = hist_dev != nullptr && hist_len > 0
                               ? (const int32_t*) strata::gpu::host_view((const void*) hist_dev) : nullptr;
        if (h == nullptr)
            sample_note_once(g_note_d6, "a request's repetition penalties have no readable history on Metal: its rows "
                                        "are sampled without them (METAL_SAMPLING_SPEC.md D6)");
        else if (row >= 0)   // (a negative row fails in sample_row)
            hist = h + (size_t) row * (size_t) hist_len;
    }
    return ((Window*) w)->sample_row(row, false, p, counter, hist, hist != nullptr ? hist_len : 0, tok, err);
}

bool window_sample_row_batch(void* w, int row, const strata::kernels::SamplerParams& sp, uint64_t counter, int32_t* tok,
                             std::string& err) {
    if (w == nullptr || tok == nullptr) {
        err = "metal sampling: no window";
        return false;
    }
    hs::Params p = to_hs(sp);
    p.penalty_last_n = 0;   // as CUDA's Verifier::sample_rows: batch rows take no penalties (spec D5)
    return ((Window*) w)->sample_row(row, true, p, counter, nullptr, 0, tok, err);
}
