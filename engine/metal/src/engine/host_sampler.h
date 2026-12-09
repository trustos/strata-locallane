// metal/src/engine/host_sampler.h - the PC (CUDA) build's sampler chain on the host CPU, for the Metal engine
// (docs/METAL_SAMPLING_SPEC.md 3 and 6.1).
//
//     penalties -> top_k -> top_p -> min_p -> temperature -> one Philox draw at the absolute position
//
// The Metal window leaves each row's logits in shared memory, so a sampled row is drawn again here from that row
// instead of in a new kernel (spec 5: 12-31 us per row at a 248,320-token vocabulary).  Everything below transcribes
// src/kernels/cuda/sampler.cu statement for statement:
//   - `apply_penalty` is `apply_penalties` (:92-98) and the window is the tail of min(penalty_last_n, history) entries,
//     ids outside [0, n_vocab) never counting (:704-709);
//   - `sampled_k` is the kernel's (:449-452) and `select` produces the kernel's top_k list in its selection order
//     (:436-447): (v, i) before (v', i') iff v > v', or v == v' and i < i'; NaN and -inf never enter; an empty slot
//     is (-inf, id 0);
//   - `tail` is `sampled_tail_warp` (:482-548) with kProb = false and no Gumbel pick, in FP64 as there;
//   - `philox_c0` / `philox_uniform` are the kernel's non-standard Philox 4x32-10 (:42-64).
// One deliberate deviation (D9): a row whose tempered logits are not finite returns its top entry, where CUDA's pick
// comes from NaN arithmetic.  The header does no I/O; `*nonfinite` tells the caller that D9 fired.  Invalid input (a
// null row, n_vocab <= 0, an empty list) returns kInvalid (-1), never a token id: the caller fails the row on it.
//
// Equal to src/kernels/sampler_parity.cpp's `sampled_reference` on finite rows (bitwise, same host), which
// metal/tests/host_sampler_test.cpp checks along with the statistics, the edge cases and a mutation harness.
//
// Header-only, C++17, std headers only (plus <arm_neon.h> under __ARM_NEON, with a scalar fallback); no Metal and no
// strata/ includes, so the CPU test links nothing else.  Not thread-safe per Scratch: one Scratch per thread.
#pragma once

// IEEE arithmetic: select's NaN/-inf exclusion, the NaN-propagating block filter and D9 test NaN and inf, and the
// tail's FP64 must be exact.  -ffast-math and -ffinite-math-only set the macros below.  -fno-honor-nans and
// -fno-honor-infinities alone set no macro; clang 18+ reports them through -Wnan-infinity-disabled, which the probe
// after it turns into an error.
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "host_sampler.h needs IEEE arithmetic (NaN and inf tests, the exact FP64 tail): build it without -ffast-math or -ffinite-math-only"
#endif
#if defined(__clang__) && defined(__has_warning)
#if __has_warning("-Wnan-infinity-disabled")
#pragma clang diagnostic push
#pragma clang diagnostic error "-Wnan-infinity-disabled"
// An error here means -fno-honor-nans or -fno-honor-infinities: host_sampler.h needs IEEE arithmetic.
static_assert(__builtin_isnan(__builtin_nanf("")) != 0, "host_sampler.h: IEEE probe (NaN)");
static_assert(__builtin_isinf(__builtin_inff()) != 0, "host_sampler.h: IEEE probe (inf)");
#pragma clang diagnostic pop
#endif
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace strata::metal_engine::hs {

constexpr int kSelMax = 64;   // the widest top_k list, sampler.cu's kSelMax
constexpr int32_t kInvalid = -1;   // `sample` / `tail` on invalid input; never a token id

// strata::kernels::SamplerParams without the counter (passed per row), the greedy flag (the caller's test), the bias
// (refused on Metal, D7) and the Gumbel switch (not ported, D8).  Defaults are SamplerParams'.
struct Params {
    int top_k = 20;
    float top_p = 0.95f, min_p = 0.0f, temperature = 1.0f;
    int min_keep = 1;
    int penalty_last_n = 0;
    float penalty_repeat = 1.0f, penalty_freq = 0.0f, penalty_present = 0.0f;
    uint64_t seed = 0;
};

// ---- Philox: sampler.cu philox4x32_round / philox_uniform.  c0/c1 = counter lo/hi, c2/c3 = seed lo/hi; the round
// index is the key and the Weyl constants are the multipliers (not standard Philox; transcribed, not "fixed").
inline uint32_t philox_c0(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (uint32_t i = 0; i < 10; ++i) {
        const uint32_t hi0 = (uint32_t) (((uint64_t) 0x9E3779B9u * c0) >> 32);   // __umulhi
        const uint32_t hi1 = (uint32_t) (((uint64_t) 0xBB67AE85u * c2) >> 32);
        const uint32_t lo0 = 0x9E3779B9u * c0;
        const uint32_t lo1 = 0xBB67AE85u * c2;
        const uint32_t n0 = hi1 ^ c1 ^ i;
        const uint32_t n1 = lo1;
        const uint32_t n2 = hi0 ^ c3 ^ 0u;
        const uint32_t n3 = lo0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    }
    return c0;
}

// 24 bits of mantissa: uniform in [0, 1), never 1.0.  (c0 >> 8) * 2^-24, exact in float.
inline float philox_uniform(uint64_t seed, uint64_t counter) {
    return (float) (philox_c0(seed, counter) >> 8) * (1.0f / 16777216.0f);
}

// top_k 1..64 as given; 0 ("off"), a negative value or anything wider keep 64; never more than the vocabulary.
inline int sampled_k(int top_k, int n_vocab) {
    const int k = (top_k > 0 && top_k < kSelMax) ? top_k : kSelMax;
    return k > n_vocab ? n_vocab : k;
}

// sampler.cu apply_penalties: the repeat penalty multiplies a non-positive logit and divides a positive one; the
// presence penalty is a boolean of the count.  The same expression, so the same rounding (and contraction) as the
// reference compiled beside it.
inline float apply_penalty(float logit, int count, const Params& p) {
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= p.penalty_repeat;
    else               logit /= p.penalty_repeat;
    logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
    return logit;
}

// Neutral penalties change no logit (x * 1, x / 1, x - 0), so skipping the stage gives the same row.
inline bool penalties_neutral(const Params& p) {
    return p.penalty_repeat == 1.0f && p.penalty_freq == 0.0f && p.penalty_present == 0.0f;
}

// A top_k list in the selection order: v[0..n) descending, equal values by ascending id; slots without an eligible
// logit are (-inf, 0).  `n` is the list's k.
struct List {
    int n = 0;
    float v[kSelMax];
    int32_t id[kSelMax];
};

namespace detail {

// Insert (x, i) into the sorted prefix [0, cnt) of `out` (cnt <= k).  Called in ascending id, so an equal value goes
// after the equals already there, which keeps their ids ascending.  When full, the caller has checked x > v[k-1], and
// the last entry falls off.
inline void insert(List& out, int& cnt, int k, float x, int32_t i) {
    int pos = cnt < k ? cnt : k - 1;   // the slot the shift starts from
    while (pos > 0 && out.v[pos - 1] < x) {
        out.v[pos] = out.v[pos - 1];
        out.id[pos] = out.id[pos - 1];
        --pos;
    }
    out.v[pos] = x;
    out.id[pos] = i;
    if (cnt < k) ++cnt;
}

// One element of the ascending scan: NaN and -inf never enter; when the list is full only x > thr does.
inline void consider(List& out, int& cnt, int k, float& thr, float x, int32_t i) {
    if (std::isnan(x) || x == -std::numeric_limits<float>::infinity()) return;
    if (cnt == k && !(x > thr)) return;
    insert(out, cnt, k, x, i);
    if (cnt == k) thr = out.v[k - 1];
}

// The max of 16 floats, NaN if any is NaN (the block filter's input).  kNeon: vmaxq_f32 / vmaxvq_f32 (FMAX, FMAXV),
// which propagate NaN; the scalar version does the same by hand.
template <bool kNeon>
inline float block_max16(const float* b) {
#if defined(__ARM_NEON)
    if constexpr (kNeon) {
        const float32x4_t m01 = vmaxq_f32(vld1q_f32(b), vld1q_f32(b + 4));
        const float32x4_t m23 = vmaxq_f32(vld1q_f32(b + 8), vld1q_f32(b + 12));
        return vmaxvq_f32(vmaxq_f32(m01, m23));
    }
#endif
    float m = b[0];
    for (int j = 0; j < 16; ++j) {
        if (std::isnan(b[j])) return b[j];
        if (b[j] > m) m = b[j];
    }
    return m;
}

// METAL_SAMPLING_SPEC.md 3.3: a linear scan in ascending id with a 16-float block filter.  `thr` is the k-th value
// once the list is full, else -inf.  A block is skipped ONLY when bmax <= thr: a NaN bmax fails that test, so a block
// holding a NaN is scanned element by element (written as `if (bmax > thr) scan`, it would skip the block's finite
// values with it - before the list fills as well as after).  The last n_vocab % 16 logits are scanned one by one.
template <bool kNeon>
inline void select_impl(const float* logits, int n_vocab, int k, List& out) {
    if (k > kSelMax) k = kSelMax;
    if (k > n_vocab) k = n_vocab;
    if (k < 0) k = 0;
    out.n = k;
    int cnt = 0;
    float thr = -std::numeric_limits<float>::infinity();
    if (k > 0) {
        const int nb = n_vocab / 16;
        for (int b = 0; b < nb; ++b) {
            const float* blk = logits + (size_t) b * 16;
            const float bmax = block_max16<kNeon>(blk);
            if (bmax <= thr) continue;
            for (int j = 0; j < 16; ++j) consider(out, cnt, k, thr, blk[j], b * 16 + j);
        }
        for (int i = nb * 16; i < n_vocab; ++i) consider(out, cnt, k, thr, logits[i], i);
    }
    for (int i = cnt; i < k; ++i) {
        out.v[i] = -std::numeric_limits<float>::infinity();
        out.id[i] = 0;
    }
}

}  // namespace detail

// The top-k list of `logits` (3.3).  k is clamped to [0, min(kSelMax, n_vocab)].
inline void select(const float* logits, int n_vocab, int k, List& out) {
#if defined(__ARM_NEON)
    detail::select_impl<true>(logits, n_vocab, k, out);
#else
    detail::select_impl<false>(logits, n_vocab, k, out);
#endif
}

// Test-only mutation points (spec 8.1 T10).  Production code instantiates kNone only; each mutation is an
// `if constexpr` branch, so the kNone code is exactly the chain of 3.2.
//   kTempFirst     M1: top_p's softmax over the tempered logits
//   kMinPTempered  M2: min_p's threshold and test on the tempered logits
//   kMinPFirst     M3: min_p on the whole list, then top_p over its survivors
//   kExclusiveCut  M4: top_p cuts at cum > top_p instead of >=
//   kNoTopK        M5: the list is always the widest (top_k ignored)
//   kNoMinKeep     M6: no min_keep clamp after top_p
//   kCounterShift  M7: the draw at counter + 1
//   kPenaltyTwice  M8: the penalties applied twice
enum Mut : int { kNone = 0, kTempFirst, kMinPTempered, kMinPFirst, kExclusiveCut, kNoTopK, kNoMinKeep,
                 kCounterShift, kPenaltyTwice };

// sampled_tail_warp (:482-548), kProb = false, no Gumbel, plus D9.  Every double is the kernel's: the same exp of the
// same argument, the sums in index order, ex[i] / sum correctly rounded, cum in index order, (double) u < cum.
// *nonfinite (if given) is set to whether D9 fired.  An empty list (l.n <= 0) returns kInvalid.
template <int M = kNone>
int32_t tail(const List& l, const Params& p, uint64_t counter, bool* nonfinite = nullptr) {
    if (nonfinite) *nonfinite = false;
    const int k = l.n < kSelMax ? l.n : kSelMax;
    if (k <= 0) return kInvalid;
    const float* v = l.v;
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    double ex[kSelMax];
    int n_keep = k;

    // M1 changes what top_p sees; M2 what min_p sees.  kNone: the raw (penalised) logits, as the kernel.
    auto top_p_val = [&](int i) -> float {
        if constexpr (M == kTempFirst) return v[i] * inv_t;
        else return v[i];
    };
    auto top_p_stage = [&](int n) {
        float mx = top_p_val(0);
        for (int i = 1; i < n; ++i) mx = std::fmax(mx, top_p_val(i));
        for (int i = 0; i < n; ++i) ex[i] = std::exp((double) top_p_val(i) - (double) mx);
        double sum = 0.0;
        for (int i = 0; i < n; ++i) sum += ex[i];
        for (int i = 0; i < n; ++i) ex[i] = ex[i] / sum;
        int cut = n;
        double cum = 0.0;
        for (int i = 0; i < n; ++i) {
            cum += ex[i];
            bool stop;
            if constexpr (M == kExclusiveCut) stop = cum > (double) p.top_p;
            else stop = cum >= (double) p.top_p;
            if (stop) { cut = i + 1; break; }
        }
        if constexpr (M != kNoMinKeep) {
            if (cut < p.min_keep) cut = p.min_keep < n ? p.min_keep : n;
        }
        return cut;
    };
    auto min_p_stage = [&](int n) {
        if constexpr (M == kMinPTempered) {
            const float thresh = v[0] * inv_t + std::log(p.min_p);
            for (int i = 0; i < n; ++i)
                if (v[i] * inv_t < thresh) return i;
        } else {
            const float thresh = v[0] + std::log(p.min_p);   // logf: untempered, as the kernel
            for (int i = 0; i < n; ++i)
                if (v[i] < thresh) return i;
        }
        return n;
    };

    if constexpr (M == kMinPFirst) {
        if (p.min_p > 0.0f) n_keep = min_p_stage(n_keep);
        if (p.top_p < 1.0f && n_keep > 0) n_keep = top_p_stage(n_keep);
    } else {
        if (p.top_p < 1.0f) n_keep = top_p_stage(k);   // over the whole top_k list
        if (p.min_p > 0.0f) n_keep = min_p_stage(n_keep);
    }
    // Nothing kept: only min_p > 1 does this (log(min_p) > 0 puts the threshold above v[0]; the engine clamps min_p
    // to [0, 1], hs does not).  The kernel's pick is then sel_ids[0] with no arithmetic involved, so it is returned
    // here and D9 does not fire.
    if (n_keep == 0) return l.id[0];

    // temperature, then one Philox draw
    float smx = v[0] * inv_t;
    for (int i = 1; i < n_keep; ++i) smx = std::fmax(smx, v[i] * inv_t);
    for (int i = 0; i < n_keep; ++i) ex[i] = std::exp((double) (v[i] * inv_t) - (double) smx);
    double sum = 0.0;
    for (int i = 0; i < n_keep; ++i) sum += ex[i];
    // D9: a non-finite tempered row (a +inf logit, penalty_repeat 0 on a seen positive logit, an overflowing v * inv_t,
    // an all-NaN row) returns the top entry instead of CUDA's NaN-driven fallback.  Never fires when the n_keep >= 1
    // tempered values are finite: smx is one of them, so its term is exp(0) = 1 and 1 <= sum <= n_keep.
    if (!std::isfinite(smx) || !std::isfinite(sum) || !(sum > 0.0)) {
        if (nonfinite) *nonfinite = true;
        return l.id[0];
    }
    for (int i = 0; i < n_keep; ++i) ex[i] = ex[i] / sum;
    int32_t pick = l.id[n_keep > 0 ? n_keep - 1 : 0];
    uint64_t c = counter;
    if constexpr (M == kCounterShift) c = counter + 1;
    const float u = philox_uniform(p.seed, c);
    double cum = 0.0;
    for (int i = 0; i < n_keep; ++i) {
        cum += ex[i];
        if ((double) u < cum) { pick = l.id[i]; break; }
    }
    return pick;
}

// The per-call working memory of `sample`: `row` holds a penalised copy of the logits (the caller's row is never
// written), `cnt` the history counts (all zero between calls: only the touched ids are reset), `touched` the ids
// counted this call.  prepare() sizes them to the vocabulary and writes every page once, so the first sampled row
// pays no page faults; `sample` prepares lazily if the caller did not.
struct Scratch {
    std::vector<float> row;
    std::vector<uint16_t> cnt;
    std::vector<int32_t> touched;
    void prepare(int n_vocab) {
        const size_t n = n_vocab > 0 ? (size_t) n_vocab : 0;
        row.assign(n, 0.0f);
        cnt.assign(n, 0);
        touched.clear();
        touched.reserve(4096);
    }
};

// One row (3.2): penalties over the tail of `hist` (hist_len entries, most recent last; nullptr or 0 = none), the
// top_k list, then `tail` at `counter`.  The penalty stage runs only for non-neutral penalties with
// penalty_last_n > 0; ids outside [0, n_vocab) are ignored.  Counts saturate at 65535 (the engine's window is at most
// 4096).  Returns kInvalid (-1) for a null row or n_vocab <= 0, so a missed row check fails the row instead of
// emitting token 0; every other return is an id in [0, n_vocab).
template <int M = kNone>
int32_t sample(const float* logits, int n_vocab, const Params& p, uint64_t counter, const int32_t* hist, int hist_len,
               Scratch& s, bool* nonfinite = nullptr) {
    if (nonfinite) *nonfinite = false;
    if (logits == nullptr || n_vocab <= 0) return kInvalid;
    int k = sampled_k(p.top_k, n_vocab);
    if constexpr (M == kNoTopK) k = sampled_k(0, n_vocab);
    const float* l = logits;
    if (hist != nullptr && hist_len > 0 && p.penalty_last_n > 0 && !penalties_neutral(p)) {
        if (s.cnt.size() < (size_t) n_vocab || s.row.size() < (size_t) n_vocab) s.prepare(n_vocab);
        const int n = p.penalty_last_n < hist_len ? p.penalty_last_n : hist_len;
        const int32_t* w = hist + (hist_len - n);   // the window is the TAIL
        for (int j = 0; j < n; ++j) {
            const int32_t id = w[j];
            if (id < 0 || id >= n_vocab) continue;
            uint16_t& c = s.cnt[(size_t) id];
            if (c == 0) s.touched.push_back(id);
            if (c < 65535) ++c;
        }
        if (!s.touched.empty()) {
            std::memcpy(s.row.data(), logits, (size_t) n_vocab * sizeof(float));
            for (const int32_t id : s.touched) {
                const int c = s.cnt[(size_t) id];
                float x = apply_penalty(s.row[(size_t) id], c, p);
                if constexpr (M == kPenaltyTwice) x = apply_penalty(x, c, p);
                s.row[(size_t) id] = x;
                s.cnt[(size_t) id] = 0;
            }
            s.touched.clear();
            l = s.row.data();
        }
    }
    List list;
    select(l, n_vocab, k, list);
    return tail<M>(list, p, counter, nonfinite);
}

}  // namespace strata::metal_engine::hs
