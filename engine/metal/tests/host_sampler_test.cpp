// metal/tests/host_sampler_test.cpp - the host sampler (metal/src/engine/host_sampler.h) against the PC build's own
// host reference, brute force and statistics.  CPU only: no weights, no GPU (docs/METAL_SAMPLING_SPEC.md 8.1).
//
//   host_sampler_test [--full] [--threads N] [--deadline S] [--only T1,T3,...]
//
//   T1  Philox: the five goldens of spec 3.4, 1e6 (seed, counter) pairs against the verbatim transcription, a serial
//       test of adjacent draws (64 x 64 bins)
//   T2  select against a brute-force sort, with NaN, -inf, +inf, +-0 ties, short and empty rows, planted NaN blocks
//   T3  sample against the verbatim sampled_reference: zero mismatches (default: the grid at V <= 4096, 200 points
//       per logits kind at V = 248,320, 300 penalty points; --full: the whole grid at every V, penalties included)
//   T4  goodness of fit against a target computed from the definition (C1-C5), after the binding, margin and power
//       assertions
//   T5  exact truncation   T6  seed reproducibility   T7  penalty and non-finite edge cases (D9)
//   T8  a toy speculative loop: exact-match windows give plain decode's text
//   T9  time per row at V = 248,320, cold cache   T10 the mutation harness (M1-M9)
//
// Every chi-square tail is the regularized upper incomplete gamma Q(df/2, x/2), a series plus a continued fraction
// with lgamma; critical values come from that tail by bisection.  The default run must finish in --deadline seconds
// (60; --full: 1800) or it fails.
#include "engine/host_sampler.h"
#include "../../include/strata/kernels/sampler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace {

// ---- verbatim: src/kernels/sampler_parity.cpp lines 137-244 at 17461ae (unchanged at 0673903): PhiloxRound,
// host_philox_uniform, host_gumbel_exp and sampled_reference, one block, not edited.  sampled_reference counts
// penalties over its whole `hist` vector (no penalty_last_n window), so the callers below pass it only the last
// min(penalty_last_n, H) entries of a history row; its argmax is right for finite logits only (T3 is finite only).
struct PhiloxRound {
    uint32_t& c0; uint32_t& c1; uint32_t& c2; uint32_t& c3;
    void step(uint32_t k0, uint32_t k1) const {
        const uint32_t hi0 = (uint32_t) (((uint64_t) 0x9E3779B9u * c0) >> 32);
        const uint32_t hi1 = (uint32_t) (((uint64_t) 0xBB67AE85u * c2) >> 32);
        const uint32_t lo0 = 0x9E3779B9u * c0;
        const uint32_t lo1 = 0xBB67AE85u * c2;
        const uint32_t n0 = hi1 ^ c1 ^ k0;
        const uint32_t n1 = lo1;
        const uint32_t n2 = hi0 ^ c3 ^ k1;
        const uint32_t n3 = lo0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    }
};

float host_philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    PhiloxRound r{c0, c1, c2, c3};
    for (int i = 0; i < 10; ++i) r.step((uint32_t) i, 0u);
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

// The Gumbel-max noise, host side - a transcription of the kernel's `gumbel_exp` (STRATA_SPEC_GUMBEL): Exp(1) from
// a splitmix64 hash of (seed, counter, token id).  The pick is argmax_i p_i / E_i, an exact sample of p.
double host_gumbel_exp(uint64_t seed, uint64_t counter, uint32_t token) {
    uint64_t z = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ ((uint64_t) token * 0xD1B54A32D192ED03ull);
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    const double u = ((double) (z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return -std::log(u);
}

// The full SAMPLED chain, host side - the kernel's `sampler_kernel` in serial form, in llama.cpp's order:
// penalties on the raw logits during the top_k selection (ties to the lowest index), top_p's cut in double over
// the top_k list, the min_p prefix cut on its survivors, the temperature, and one Philox draw at
// (seed, counter + row).  One penalties stage (issue #53: this reference used to repeat the kernel's second one).
int sampled_reference(const std::vector<float>& l, const std::vector<int>& hist,
                      const strata::kernels::SamplerParams& p, int row) {
    auto penal = [&](float logit, int count) {
        if (count <= 0) return logit;
        if (logit <= 0.0f) logit *= p.penalty_repeat; else logit /= p.penalty_repeat;
        logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
        return logit;
    };
    auto count = [&](int v) { int c = 0; for (int h : hist) if (h == v) ++c; return c; };
    const int nv = (int) l.size();
    const int KMAX = 64;                       // 1..64 as given; 0 (off) and wider keep the widest list, 64
    const int k = std::min(nv, (p.top_k > 0 && p.top_k < KMAX) ? p.top_k : KMAX);
    std::vector<int> sel_ids;
    std::vector<float> sel_logit;
    std::vector<char> taken((size_t) nv, 0);
    for (int i = 0; i < k; ++i) {
        int best = -1; float bv = 0;
        for (int v = 0; v < nv; ++v) {
            if (taken[(size_t) v]) continue;
            const float s = penal(l[(size_t) v], count(v));
            if (best < 0 || s > bv) { best = v; bv = s; }
        }
        taken[(size_t) best] = 1;
        sel_ids.push_back(best); sel_logit.push_back(bv);
    }
    // llama.cpp's order (issue #53): top_p over the whole top_k list, then min_p on its survivors
    const int n_sel = (int) sel_ids.size();
    int n_keep = n_sel;
    if (p.top_p < 1.0f) {
        double sum = 0.0;
        for (int i = 0; i < n_sel; ++i) sum += std::exp((double) sel_logit[(size_t) i] - (double) sel_logit[0]);
        double cum = 0.0;
        int cut = n_sel;
        for (int i = 0; i < n_sel; ++i) {
            cum += std::exp((double) sel_logit[(size_t) i] - (double) sel_logit[0]) / sum;
            if (cum >= (double) p.top_p) { cut = i + 1; break; }
        }
        if (cut < p.min_keep) cut = p.min_keep < n_sel ? p.min_keep : n_sel;
        n_keep = cut;
    }
    if (p.min_p > 0.0f) {
        const float thresh = sel_logit[0] + std::log(p.min_p);
        for (int i = 0; i < n_keep; ++i)
            if (sel_logit[(size_t) i] < thresh) { n_keep = i; break; }
    }
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    auto scaled = [&](int i) { return sel_logit[(size_t) i] * inv_t; };   // one penalties stage, before (#53)
    float smx = scaled(0);
    for (int i = 1; i < n_keep; ++i) smx = std::fmax(smx, scaled(i));
    double sum = 0.0;
    for (int i = 0; i < n_keep; ++i) sum += std::exp((double) scaled(i) - (double) smx);
    int pick = sel_ids[(size_t) (n_keep - 1)];
    if (p.gumbel) {
        double best = -1.0;
        for (int i = 0; i < n_keep; ++i) {
            const double r = std::exp((double) scaled(i) - (double) smx) / sum /
                             host_gumbel_exp(p.seed, p.counter + (uint64_t) row, (uint32_t) sel_ids[(size_t) i]);
            if (r > best) { best = r; pick = sel_ids[(size_t) i]; }
        }
        return pick;
    }
    const float u = host_philox_uniform(p.seed, p.counter + (uint64_t) row);
    double cum = 0.0;
    for (int i = 0; i < n_keep; ++i) {
        cum += std::exp((double) scaled(i) - (double) smx) / sum;
        if ((double) u < cum) { pick = sel_ids[(size_t) i]; break; }
    }
    return pick;
}
// ---- end of the verbatim block

}  // namespace

namespace {

namespace hs = strata::metal_engine::hs;
using strata::kernels::SamplerParams;
using Clock = std::chrono::steady_clock;

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr int kBigV = 248320;   // the real vocabulary (window.cpp NVOCAB_MAX)

// ================================================================================================ options, helpers

struct Options {
    bool full = false;
    int threads = 1;
    double deadline = 60.0;
    std::string only;
} g_opt;
Clock::time_point g_t0;

double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
double elapsed() { return seconds_since(g_t0); }
bool past_deadline() { return elapsed() > g_opt.deadline; }

bool want(const char* name) {
    if (g_opt.only.empty()) return true;
    std::string s = "," + g_opt.only + ",";
    return s.find("," + std::string(name) + ",") != std::string::npos;
}

uint64_t mix64(uint64_t z) {   // splitmix64's finalizer
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// xoshiro256** seeded by splitmix64; Box-Muller normals.  Our own, so the fixtures are the same on every libc++.
struct Rng {
    uint64_t s[4];
    bool have = false;
    double cached = 0.0;
    explicit Rng(uint64_t seed) {
        uint64_t z = seed;
        for (auto& x : s) { z += 0x9E3779B97F4A7C15ull; x = mix64(z); }
    }
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    uint64_t u64() {
        const uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
        return r;
    }
    double uni() { return (double) (u64() >> 11) * 0x1.0p-53; }
    uint32_t below(uint32_t n) { return (uint32_t) (((u64() >> 32) * (uint64_t) n) >> 32); }
    double normal() {
        if (have) { have = false; return cached; }
        double u1;
        do u1 = uni(); while (u1 <= 0.0);
        const double u2 = uni(), r = std::sqrt(-2.0 * std::log(u1)), a = 6.283185307179586 * u2;
        cached = r * std::sin(a);
        have = true;
        return r * std::cos(a);
    }
};

template <class F>
void parallel_for(long n, int threads, F&& f) {   // f(i, thread index)
    std::atomic<long> next{0};
    auto work = [&](int tid) {
        for (;;) {
            const long i = next.fetch_add(1);
            if (i >= n) break;
            f(i, tid);
        }
    };
    if (threads <= 1 || n < 2) { work(0); return; }
    std::vector<std::thread> th;
    for (int t = 0; t < threads; ++t) th.emplace_back(work, t);
    for (auto& t : th) t.join();
}

uint32_t fbits(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }

hs::Params to_hs(const SamplerParams& sp) {
    hs::Params p;
    p.top_k = sp.top_k; p.top_p = sp.top_p; p.min_p = sp.min_p; p.temperature = sp.temperature;
    p.min_keep = sp.min_keep; p.penalty_last_n = sp.penalty_last_n; p.penalty_repeat = sp.penalty_repeat;
    p.penalty_freq = sp.penalty_freq; p.penalty_present = sp.penalty_present; p.seed = sp.seed;
    return p;
}

// N(0, sigma) logits, `head_add` added to `nhead` distinct random ids (the "peaked head").
std::vector<float> gauss_row(int V, double sigma, int nhead, double head_add, Rng& r) {
    std::vector<float> l((size_t) V);
    for (auto& x : l) x = (float) (sigma * r.normal());
    std::vector<char> used((size_t) V, 0);
    nhead = std::min(nhead, V);
    for (int h = 0; h < nhead;) {
        const uint32_t i = r.below((uint32_t) V);
        if (used[i]) continue;
        used[i] = 1;
        l[i] = (float) ((double) l[i] + head_add);
        ++h;
    }
    return l;
}

void quantize(std::vector<float>& l, float q) {
    for (auto& x : l) x = std::round(x / q) * q;
}

// The first `n` ids in the selection order (largest value, ties to the lower id); finite rows.
std::vector<int> top_ids(const std::vector<float>& l, int n) {
    std::vector<int> idx(l.size());
    std::iota(idx.begin(), idx.end(), 0);
    n = std::min<int>(n, (int) l.size());
    std::partial_sort(idx.begin(), idx.begin() + n, idx.end(),
                      [&](int a, int b) { return l[(size_t) a] > l[(size_t) b] || (l[(size_t) a] == l[(size_t) b] && a < b); });
    idx.resize((size_t) n);
    return idx;
}

// ================================================================================================ statistics

// Q(a, x), the regularized upper incomplete gamma: the series for P below a + 1, Lentz's continued fraction above
// (Numerical Recipes 6.2), both with lgamma.
double gamma_q(double a, double x) {
    if (!(a > 0.0) || !(x >= 0.0)) return std::numeric_limits<double>::quiet_NaN();
    if (x == 0.0) return 1.0;
    const double lpre = -x + a * std::log(x) - std::lgamma(a);
    if (x < a + 1.0) {
        double ap = a, del = 1.0 / a, sum = del;
        for (int n = 0; n < 1000000; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-16) break;
        }
        return std::max(0.0, 1.0 - sum * std::exp(lpre));
    }
    const double tiny = 1e-300;
    double b = x + 1.0 - a, c = 1.0 / tiny, d = 1.0 / b, h = d;
    for (int i = 1; i < 1000000; ++i) {
        const double an = -i * (i - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < tiny) d = tiny;
        c = b + an / c;
        if (std::fabs(c) < tiny) c = tiny;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < 1e-16) break;
    }
    return std::exp(lpre) * h;
}

double chi2_sf(double x, double df) { return gamma_q(df / 2.0, x / 2.0); }

// The x with chi2_sf(x, df) = alpha, by bisection on the tail above.
double chi2_crit(double alpha, double df) {
    double lo = 0.0, hi = df + 10.0 * std::sqrt(2.0 * df) + 50.0;
    while (chi2_sf(hi, df) > alpha) hi *= 2.0;
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (lo + hi);
        (chi2_sf(mid, df) > alpha ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

bool stats_selfcheck() {
    struct K { double x, df, q; } ks[] = {
        {3.841458820694124, 1, 0.05}, {5.991464547107979, 2, 0.05}, {18.307038053275146, 10, 0.05},
        {15.136705226623606, 1, 1e-4}, {2.0, 2, 0.36787944117144233}, {4095.0, 4095, 0.49706},
    };
    bool ok = true;
    for (const auto& k : ks) {
        const double q = chi2_sf(k.x, k.df), rel = std::fabs(q - k.q) / k.q;
        const double tol = k.df == 4095 ? 1e-3 : 1e-9;   // the last row's reference value has 5 digits
        if (!(rel < tol)) { std::printf("  stats self-check: Q(%g/2, %g/2) = %.12g, expected %.12g\n", k.df, k.x, q, k.q); ok = false; }
    }
    const double c = chi2_crit(1e-4, 1);
    if (!(std::fabs(c - 15.136705226623606) < 1e-6)) { std::printf("  stats self-check: crit(1e-4, 1) = %.9f\n", c); ok = false; }
    std::printf("stats: incomplete-gamma self-check %s (crit(1e-4, df 1) = %.6f)\n", ok ? "ok" : "FAILED", c);
    return ok;
}

// ================================================================================================ T1 Philox

bool t1_philox() {
    std::printf("T1 Philox\n");
    bool ok = true;
    struct G { uint64_t seed, counter; uint32_t c0, bits; double u; } gs[] = {
        {1, 0, 0x57fa1140u, 5765649u, 0.343659461},
        {1, 1, 0xd694f069u, 14062832u, 0.838210106},
        {42, 1000, 0xce63ed34u, 13525997u, 0.806212246},
        {0x0123456789abcdefull, (1ull << 32) + 7, 0xead0e570u, 15388901u, 0.917249978},
        {~0ull, 4096, 0x31a76c99u, 3254124u, 0.193960905},
    };
    for (const auto& g : gs) {
        const uint32_t c0 = hs::philox_c0(g.seed, g.counter);
        const float u = hs::philox_uniform(g.seed, g.counter);
        const bool good = c0 == g.c0 && (c0 >> 8) == g.bits && u == (float) g.bits * (1.0f / 16777216.0f) &&
                          std::fabs((double) u - g.u) < 5e-10 && fbits(host_philox_uniform(g.seed, g.counter)) == fbits(u);
        std::printf("  golden seed=%#018llx counter=%#llx: c0=%#010x bits24=%u u=%.9f %s\n", (unsigned long long) g.seed,
                    (unsigned long long) g.counter, c0, c0 >> 8, (double) u, good ? "ok" : "MISMATCH");
        ok = ok && good;
    }
    // 1e6 pairs against the verbatim transcription, a quarter of them across a 2^32 carry of the counter
    Rng r(0x7431);
    long bad = 0;
    const long npairs = 1000000;
    for (long i = 0; i < npairs; ++i) {
        uint64_t seed = r.u64(), counter;
        switch (i & 3) {
            case 0: counter = r.u64(); break;
            case 1: counter = ((uint64_t) r.below(1u << 20) << 32) + 0xFFFFFFFFull - r.below(4) + (i & 4 ? 1 : 0); break;
            case 2: counter = r.below(1u << 22); break;
            default: seed = (r.u64() & 0xFFFFFFFF00000000ull) | (0xFFFFFFFFull - r.below(4)); counter = r.u64() >> r.below(64); break;
        }
        if (fbits(hs::philox_uniform(seed, counter)) != fbits(host_philox_uniform(seed, counter))) ++bad;
    }
    std::printf("  %ld (seed, counter) pairs vs host_philox_uniform: %ld mismatches\n", npairs, bad);
    ok = ok && bad == 0;
    // Serial test on adjacent draws (u_c, u_c+1), c in 0..2^20-1, 64 x 64 bins.  Overlapping pairs: Good's statistic
    // psi2_2 - psi2_1 (circular), chi-square with 64^2 - 64 = 4032 df; plus the non-overlapping pairs (2j, 2j+1),
    // a plain chi-square with 4095 df.
    const uint64_t seeds[2] = {1, 0x9E3779B97F4A7C15ull};
    const int n = 1 << 20;
    std::vector<uint8_t> b((size_t) n);
    for (uint64_t seed : seeds) {
        for (int c = 0; c < n; ++c) b[(size_t) c] = (uint8_t) (hs::philox_c0(seed, (uint64_t) c) >> 26);   // floor(64 u)
        std::vector<long> o2(4096, 0), o1(64, 0), on(4096, 0);
        for (int c = 0; c < n; ++c) {
            ++o2[(size_t) b[(size_t) c] * 64 + b[(size_t) ((c + 1) % n)]];
            ++o1[b[(size_t) c]];
        }
        for (int j = 0; j < n / 2; ++j) ++on[(size_t) b[(size_t) (2 * j)] * 64 + b[(size_t) (2 * j + 1)]];
        const double e2 = n / 4096.0, e1 = n / 64.0, en = (n / 2) / 4096.0;
        double psi2 = 0, psi1 = 0, xn = 0;
        for (long o : o2) psi2 += (o - e2) * (o - e2) / e2;
        for (long o : o1) psi1 += (o - e1) * (o - e1) / e1;
        for (long o : on) xn += (o - en) * (o - en) / en;
        const double p_ov = chi2_sf(psi2 - psi1, 4032), p_no = chi2_sf(xn, 4095);
        std::printf("  serial pairs seed=%#llx: overlapping psi2_2-psi2_1=%.1f (df 4032) p=%.4f; non-overlapping "
                    "chi2=%.1f (df 4095) p=%.4f\n", (unsigned long long) seed, psi2 - psi1, p_ov, xn, p_no);
        ok = ok && p_ov >= 1e-4 && p_no >= 1e-4;
    }
    std::printf("T1 %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ================================================================================================ T2 select

void brute_select(const float* l, int V, int k, hs::List& out) {
    k = std::max(0, std::min(k, std::min(hs::kSelMax, V)));
    std::vector<std::pair<float, int>> e;
    for (int i = 0; i < V; ++i)
        if (!std::isnan(l[i]) && l[i] != -kInf) e.push_back({l[i], i});
    std::sort(e.begin(), e.end(), [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    out.n = k;
    for (int j = 0; j < k; ++j) {
        if (j < (int) e.size()) { out.v[j] = e[(size_t) j].first; out.id[j] = e[(size_t) j].second; }
        else { out.v[j] = -kInf; out.id[j] = 0; }
    }
}

bool same_list(const hs::List& a, const hs::List& b) {
    if (a.n != b.n) return false;
    for (int j = 0; j < a.n; ++j)
        if (a.id[j] != b.id[j] || fbits(a.v[j]) != fbits(b.v[j])) return false;
    return true;
}

// The inverted block test the spec warns about (`if (bmax > thr) scan`): the planted rows must catch it.
void inverted_filter_select(const float* logits, int n_vocab, int k, hs::List& out) {
    k = std::max(0, std::min(k, std::min(hs::kSelMax, n_vocab)));
    out.n = k;
    int cnt = 0;
    float thr = -kInf;
    const int nb = n_vocab / 16;
    for (int b = 0; b < nb; ++b) {
        const float* blk = logits + (size_t) b * 16;
        if (!(hs::detail::block_max16<true>(blk) > thr)) continue;
        for (int j = 0; j < 16; ++j) hs::detail::consider(out, cnt, k, thr, blk[j], b * 16 + j);
    }
    for (int i = nb * 16; i < n_vocab; ++i) hs::detail::consider(out, cnt, k, thr, logits[i], i);
    for (int i = cnt; i < k; ++i) { out.v[i] = -kInf; out.id[i] = 0; }
}

bool t2_select() {
    std::printf("T2 select\n");
    const int Vs[4] = {16, 64, 1000, 4113};
    const int ks[8] = {1, 2, 3, 7, 16, 20, 33, 64};
    const float q[5] = {-1.0f, 0.0f, 0.25f, 1.0f, 2.0f};
    long bad_neon = 0, bad_scalar = 0, short_rows = 0, empty_rows = 0;
    const int nrows = 10000;
    for (int row = 0; row < nrows; ++row) {
        Rng r(mix64(0x7200 + (uint64_t) row));
        const int V = Vs[row % 4], k = ks[(row / 4) % 8], mode = (row / 32) % 7;
        std::vector<float> l((size_t) V);
        for (int i = 0; i < V; ++i) {
            const double u = r.uni();
            float x = q[r.below(5)];
            if (x == 0.0f && r.below(2)) x = -0.0f;
            switch (mode) {
                case 0: x = u < 0.02 ? kNaN : u < 0.07 ? -kInf : u < 0.073 ? kInf : x; break;   // mixed
                case 1: x = u < 0.97 ? -kInf : u < 0.975 ? kNaN : x; break;                     // few eligible
                case 2: x = -kInf; break;                                                        // empty
                case 3: x = u < 0.5 ? kNaN : u < 0.8 ? -kInf : x; break;                          // NaN-heavy
                case 4: break;                                                                   // ties only
                case 5: x = kNaN; break;                                                         // all NaN
                default: {                                                                       // whole blocks
                    const int blk = (int) (mix64((uint64_t) row * 977 + (uint64_t) (i / 16)) % 4);
                    x = blk == 0 ? kNaN : blk == 1 ? -kInf : (blk == 2 && u < 0.1) ? kNaN : x;
                }
            }
            l[(size_t) i] = x;
        }
        hs::List want, a, b;
        brute_select(l.data(), V, k, want);
        hs::select(l.data(), V, k, a);
        hs::detail::select_impl<false>(l.data(), V, k, b);
        int elig = 0;
        for (float x : l) elig += !std::isnan(x) && x != -kInf;
        short_rows += elig < want.n;
        empty_rows += elig == 0;
        if (!same_list(want, a)) { if (++bad_neon <= 3) std::printf("  row %d (V=%d k=%d mode %d): select differs\n", row, V, k, mode); }
        if (!same_list(want, b)) { if (++bad_scalar <= 3) std::printf("  row %d (V=%d k=%d mode %d): scalar select differs\n", row, V, k, mode); }
    }
    std::printf("  %d rows (V in {16,64,1000,4113}, values {-1,+-0,0.25,1,2,NaN,+-inf}): %ld rows with fewer than k "
                "eligible, %ld empty; mismatches: select %ld, scalar fallback %ld\n", nrows, short_rows, empty_rows,
                bad_neon, bad_scalar);
    bool ok = bad_neon == 0 && bad_scalar == 0;

    // planted: a NaN in the same 16-float block as the row maximum, list empty (first block, k > 16) and list full
    // (a late block); a NaN plus a top-k value in the scalar tail (V = 1000: 1000 % 16 = 8)
    struct Plant { const char* what; int V, k, nan_at, max_at; float maxv; bool inverted_must_fail; };
    const Plant plants[3] = {
        {"NaN + max in block 0, list empty (V=64, k=20)", 64, 20, 3, 9, 5.0f, true},
        {"NaN + max in block 50, list full (V=1000, k=4)", 1000, 4, 803, 810, 9.0f, true},
        {"NaN + top-k value in the scalar tail (V=1000, k=4)", 1000, 4, 993, 997, 7.0f, false},
    };
    int inverted_caught = 0;
    for (const auto& pl : plants) {
        Rng r(mix64(0x7201 + (uint64_t) pl.V + (uint64_t) pl.nan_at));
        std::vector<float> l((size_t) pl.V);
        for (int i = 0; i < pl.V; ++i) l[(size_t) i] = q[r.below(3)];   // {-1, 0, 0.25}
        if (pl.k <= 16) for (int i = 0; i < 16; ++i) l[(size_t) i] = 1.0f + 0.01f * (float) i;   // fills the list early
        l[(size_t) pl.nan_at] = kNaN;
        l[(size_t) pl.max_at] = pl.maxv;
        hs::List want, a, b, inv;
        brute_select(l.data(), pl.V, pl.k, want);
        hs::select(l.data(), pl.V, pl.k, a);
        hs::detail::select_impl<false>(l.data(), pl.V, pl.k, b);
        inverted_filter_select(l.data(), pl.V, pl.k, inv);
        const bool good = same_list(want, a) && same_list(want, b) && a.id[0] == pl.max_at && a.v[0] == pl.maxv;
        const bool inv_fails = !same_list(want, inv);
        if (pl.inverted_must_fail) inverted_caught += inv_fails;
        std::printf("  planted %s: %s (the inverted filter %s)\n", pl.what, good ? "ok" : "MISSED",
                    inv_fails ? "loses the max" : "agrees");
        ok = ok && good;
    }
    ok = ok && inverted_caught == 2;
    std::printf("T2 %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ================================================================================================ T3 parity

const int kGTopK[6] = {1, 2, 20, 64, 0, 100};
const float kGTopP[3] = {1.0f, 0.95f, 0.5f};
const float kGMinP[3] = {0.0f, 0.05f, 0.3f};
const float kGTemp[4] = {0.3f, 0.6f, 1.0f, 2.5f};
const int kGMinKeep[2] = {1, 3};
const uint64_t kGCounter[6] = {0, 999, 0xFFFFFFFEull, 0xFFFFFFFFull, 0x100000000ull, 0x100000001ull};
const uint64_t kGSeed[2] = {1, ~0ull};
constexpr long kGrid = 6 * 3 * 3 * 4 * 2 * 6 * 2;   // 5,184 grid points (10,368 cases per V with both logits kinds)

SamplerParams grid_params(long g) {
    SamplerParams sp;
    sp.top_k = kGTopK[g % 6]; g /= 6;
    sp.top_p = kGTopP[g % 3]; g /= 3;
    sp.min_p = kGMinP[g % 3]; g /= 3;
    sp.temperature = kGTemp[g % 4]; g /= 4;
    sp.min_keep = kGMinKeep[g % 2]; g /= 2;
    sp.counter = kGCounter[g % 6]; g /= 6;
    sp.seed = kGSeed[g % 2];
    sp.greedy = false;
    return sp;
}

std::string describe(const SamplerParams& sp, int V, const char* kind, int last_n, int H) {
    char b[256];
    std::snprintf(b, sizeof b, "V=%d %s top_k=%d top_p=%g min_p=%g T=%g min_keep=%d counter=%#llx seed=%#llx last_n=%d H=%d",
                  V, kind, sp.top_k, (double) sp.top_p, (double) sp.min_p, (double) sp.temperature, sp.min_keep,
                  (unsigned long long) sp.counter, (unsigned long long) sp.seed, last_n, H);
    return b;
}

// A pool of logits rows per vocabulary: kind 0 = N(0, 2.5) with a peaked head, kind 1 = the same quantized to 0.25.
struct Pool {
    int V = 0;
    std::vector<std::vector<float>> rows[2];
    std::vector<std::vector<int>> tops[2];
};

Pool make_pool(int V, int n, uint64_t tag) {
    Pool p;
    p.V = V;
    for (int i = 0; i < n; ++i) {
        Rng r(mix64(tag * 1000003 + (uint64_t) V * 31 + (uint64_t) i));
        std::vector<float> g = gauss_row(V, 2.5, std::min(30, std::max(1, V / 8)), 4.0, r);
        std::vector<float> qz = g;
        quantize(qz, 0.25f);
        p.tops[0].push_back(top_ids(g, 16));
        p.tops[1].push_back(top_ids(qz, 16));
        p.rows[0].push_back(std::move(g));
        p.rows[1].push_back(std::move(qz));
    }
    return p;
}

// A history row of H entries for penalty_last_n = last_n: H is last_n, a longer row or a shorter one; -1 padding in
// front; then ids that repeat - the row's head ids, earlier entries again, random ids, a few out of range.
std::vector<int32_t> make_hist(Rng& r, int V, int last_n, const std::vector<int>& top) {
    const int choice = (int) r.below(3);
    const int H = choice == 0 ? last_n : choice == 1 ? last_n + 37 : std::max(1, last_n / 2);
    std::vector<int32_t> h((size_t) H, -1);
    const int pad = (int) r.below((uint32_t) (H / 3 + 1));
    for (int i = pad; i < H; ++i) {
        const double u = r.uni();
        int32_t id;
        if (u < 0.4) id = top[r.below((uint32_t) top.size())];
        else if (u < 0.6 && i > pad) id = h[(size_t) (pad + (int) r.below((uint32_t) (i - pad)))];
        else if (u < 0.63) id = r.below(2) ? V + (int32_t) r.below(100) : -2 - (int32_t) r.below(100);
        else id = (int32_t) r.below((uint32_t) V);
        h[(size_t) i] = id;
    }
    return h;
}

struct Case {
    const std::vector<float>* row = nullptr;
    const std::vector<int>* top = nullptr;
    int kind = 0;
    SamplerParams sp;
    int last_n = 0;          // 0: no penalties
    uint64_t hseed = 0;
};

// hs::sample<M> against sampled_reference on one case.  The reference gets the last min(penalty_last_n, H) entries.
template <int M>
bool check_case(const Case& c, hs::Scratch& s, std::string* why, bool* pen_changed = nullptr) {
    SamplerParams sp = c.sp;
    std::vector<int32_t> hist;
    if (c.last_n > 0) {
        Rng r(c.hseed);
        hist = make_hist(r, (int) c.row->size(), c.last_n, *c.top);
        sp.penalty_last_n = c.last_n;
        sp.penalty_repeat = 1.3f; sp.penalty_freq = 0.4f; sp.penalty_present = 0.7f;
    }
    const int V = (int) c.row->size(), H = (int) hist.size();
    const int got = hs::sample<M>(c.row->data(), V, to_hs(sp), sp.counter, hist.empty() ? nullptr : hist.data(), H, s);
    std::vector<int> hv;
    if (c.last_n > 0) {
        const int n = std::min(c.last_n, H);
        hv.assign(hist.end() - n, hist.end());
    }
    const int want = sampled_reference(*c.row, hv, sp, 0);
    if (pen_changed && c.last_n > 0) *pen_changed = got != hs::sample<M>(c.row->data(), V, to_hs(sp), sp.counter, nullptr, 0, s);
    if (got == want) return true;
    if (why) *why = describe(sp, V, c.kind ? "quantized" : "gauss", c.last_n, H) + ": host " + std::to_string(got) +
                    ", reference " + std::to_string(want);
    return false;
}

struct T3Section {
    std::string name;
    long n;
    std::function<Case(long)> gen;
};

// Runs the sections in order on g_opt.threads threads; stop_early ends at the first mismatch (the mutation harness).
// Returns the mismatch count; -1 if the deadline passed.
template <int M>
long run_sections(const std::vector<T3Section>& secs, bool stop_early, bool verbose, std::string* first_fail) {
    long total_bad = 0;
    for (const auto& sec : secs) {
        const auto t = Clock::now();
        std::atomic<long> bad{0}, pen_cases{0}, pen_changed{0}, quantized{0};
        std::atomic<bool> stop{false}, late{false};
        std::mutex mu;
        std::vector<std::string> fails;
        std::vector<hs::Scratch> scr((size_t) std::max(1, g_opt.threads));
        parallel_for(sec.n, g_opt.threads, [&](long i, int tid) {
            if (stop.load(std::memory_order_relaxed)) return;
            if ((i & 63) == 0 && past_deadline()) { late = true; stop = true; return; }
            const Case c = sec.gen(i);
            std::string why;
            bool changed = false;
            const bool good = check_case<M>(c, scr[(size_t) tid], &why, verbose ? &changed : nullptr);
            if (c.last_n > 0) { ++pen_cases; pen_changed += changed; }
            quantized += c.kind;
            if (!good) {
                ++bad;
                std::lock_guard<std::mutex> g(mu);
                if (fails.size() < 5) fails.push_back(why);
                if (stop_early) stop = true;
            }
        });
        if (verbose) {
            std::printf("  %-58s %7ld cases (gauss %ld, quantized %ld), %ld mismatches (%.1f s)", sec.name.c_str(), sec.n,
                        sec.n - quantized.load(), quantized.load(), bad.load(), seconds_since(t));
            if (pen_cases) std::printf("; the penalties changed the pick in %ld of %ld penalised cases", pen_changed.load(), pen_cases.load());
            std::printf("\n");
            for (const auto& f : fails) std::printf("    %s\n", f.c_str());
        }
        if (first_fail && !fails.empty() && first_fail->empty()) *first_fail = sec.name + ": " + fails[0];
        if (late) {
            std::printf("  %s: past the %.0f s deadline\n", sec.name.c_str(), g_opt.deadline);
            return -1;
        }
        total_bad += bad;
        if (stop_early && total_bad > 0) return total_bad;
    }
    return total_bad;
}

struct T3Pools {
    std::vector<Pool> small;   // V = 64, 1000, 4096
    Pool big;                  // V = 248,320
};

const T3Pools& t3_pools() {
    static T3Pools P = [] {
        T3Pools p;
        for (int V : {64, 1000, 4096}) p.small.push_back(make_pool(V, 128, 0x73));
        p.big = make_pool(kBigV, 12, 0x74);
        return p;
    }();
    return P;
}

const Pool& pool_for(int V) {
    const T3Pools& P = t3_pools();
    for (const auto& p : P.small) if (p.V == V) return p;
    return P.big;
}

// The grid over one pool: index i -> (grid point, kind, penalty mode); pen_modes lists the last_n values (0 = none).
T3Section grid_section(const Pool& pool, std::vector<int> pen_modes, const char* label) {
    const long n = kGrid * 2 * (long) pen_modes.size();
    char name[128];
    std::snprintf(name, sizeof name, "%s V=%d, %zu penalty mode(s)", label, pool.V, pen_modes.size());
    return {name, n, [&pool, pen_modes](long i) {
        Case c;
        const long g = i % kGrid, kind = (i / kGrid) % 2, pm = i / (kGrid * 2);
        const size_t r = (size_t) (mix64((uint64_t) i * 0x51) % pool.rows[0].size());
        c.row = &pool.rows[kind][r];
        c.top = &pool.tops[kind][r];
        c.kind = (int) kind;
        c.sp = grid_params(g);
        c.last_n = pen_modes[(size_t) pm];
        c.hseed = mix64(0x3A00 + (uint64_t) i * 7 + (uint64_t) pool.V);
        return c;
    }};
}

// `n` fixed-seed grid points over `Vs` (each case draws its V, row and grid point from its own Rng); last_ns: the
// penalty modes drawn from (0 = none).  even_kinds: case i takes logits kind i % 2, so each kind gets exactly n / 2
// cases; otherwise the kind is drawn too.
T3Section sampled_section(const char* name, long n, std::vector<int> Vs, std::vector<int> last_ns, uint64_t tag,
                          bool even_kinds = false) {
    return {name, n, [Vs, last_ns, tag, even_kinds](long i) {
        Rng r(mix64(tag * 0x10001 + (uint64_t) i));
        const int V = Vs[r.below((uint32_t) Vs.size())];
        const Pool& pool = pool_for(V);
        const int kind = even_kinds ? (int) (i % 2) : (int) r.below(2);
        const size_t row = r.below((uint32_t) pool.rows[0].size());
        Case c;
        c.row = &pool.rows[kind][row];
        c.top = &pool.tops[kind][row];
        c.kind = kind;
        c.sp = grid_params((long) (r.u64() % (uint64_t) kGrid));
        c.last_n = last_ns[r.below((uint32_t) last_ns.size())];
        c.hseed = r.u64();
        return c;
    }};
}

std::vector<T3Section> t3_plan(bool full) {
    const T3Pools& P = t3_pools();
    std::vector<T3Section> s;
    if (!full) {
        for (const auto& p : P.small) s.push_back(grid_section(p, {0}, "grid, no penalties,"));
        s.push_back(sampled_section("200 points per logits kind at V=248320", 400, {kBigV}, {0}, 0xB16, true));
        s.push_back(sampled_section("300 penalty points at V<=4096 (last_n 64/256)", 300, {64, 1000, 4096}, {64, 256}, 0x9E7));
    } else {
        for (const auto& p : P.small) s.push_back(grid_section(p, {0, 64, 256}, "whole grid,"));
        s.push_back(grid_section(P.big, {0, 64, 256}, "whole grid,"));
    }
    return s;
}

// The mutation harness's T3: penalty points first (M8 lives there), then the grid at V = 64 and 1000.
std::vector<T3Section> t3_mutant_plan() {
    const T3Pools& P = t3_pools();
    std::vector<T3Section> s;
    s.push_back(sampled_section("300 penalty points at V<=4096 (last_n 64/256)", 300, {64, 1000, 4096}, {64, 256}, 0x9E7));
    s.push_back(grid_section(P.small[0], {0}, "grid, no penalties,"));
    s.push_back(grid_section(P.small[1], {0}, "grid, no penalties,"));
    return s;
}

bool t3_parity() {
    std::printf("T3 parity with sampled_reference (%s, %d threads)\n", g_opt.full ? "--full" : "default", g_opt.threads);
    const long bad = run_sections<hs::kNone>(t3_plan(g_opt.full), false, true, nullptr);
    std::printf("T3 %s (%ld mismatches)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0;
}

// ================================================================================================ T4 goodness of fit

constexpr int kT4V = 1000;
constexpr long kT4N = 200000;
constexpr uint64_t kT4Seed = 20261015;

// The target from the definition, in double: std::sort by (-v, id), truncate to k, top_p's softmax and cut (with
// min_keep), min_p's prefix, the tempered softmax.  order: 0 the chain, 1 M1 (temperature before top_p), 2 M2 (min_p
// on tempered logits), 3 M3 (min_p before top_p).  Independent of host_sampler.h.
struct Margins {
    double cum_gap = INFINITY;      // min |cum - top_p| over the cumulative sums the cut evaluated
    double minp_gap = INFINITY;     // min |v - threshold| over the entries min_p evaluated
    bool minp_float_agrees = true;  // the float threshold (the sampler's arithmetic) keeps the same prefix
};
struct Dist {
    std::vector<int> ids;
    std::vector<double> p;
    int n_keep = 0;
    int k = 0, after_top_p = 0, after_min_p = 0;   // the list's length entering and leaving each stage
};
struct Cfg {
    const char* name;
    float temp, top_p, min_p;
    int top_k;
    int min_keep;
};

Dist target(const std::vector<float>& l, const Cfg& c, int order, Margins* mg = nullptr) {
    std::vector<int> idx;
    for (int i = 0; i < (int) l.size(); ++i)
        if (std::isfinite(l[(size_t) i])) idx.push_back(i);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return l[(size_t) a] > l[(size_t) b] || (l[(size_t) a] == l[(size_t) b] && a < b);
    });
    int k = (c.top_k > 0 && c.top_k < 64) ? c.top_k : 64;
    k = std::min<int>(k, (int) idx.size());
    std::vector<double> v((size_t) k);
    for (int j = 0; j < k; ++j) v[(size_t) j] = l[(size_t) idx[(size_t) j]];
    const double T = c.temp, top_p = (double) c.top_p, min_p = (double) c.min_p;
    auto topp_cut = [&](int n, double scale) {
        std::vector<double> w((size_t) n);
        double s = 0;
        for (int j = 0; j < n; ++j) { w[(size_t) j] = std::exp((v[(size_t) j] - v[0]) * scale); s += w[(size_t) j]; }
        double cum = 0;
        int cut = n;
        for (int j = 0; j < n; ++j) {
            cum += w[(size_t) j] / s;
            if (mg) mg->cum_gap = std::min(mg->cum_gap, std::fabs(cum - top_p));
            if (cum >= top_p) { cut = j + 1; break; }
        }
        if (cut < c.min_keep) cut = std::min(c.min_keep, n);
        return cut;
    };
    auto minp_cut = [&](int n, double scale) {
        const double th = v[0] * scale + std::log(min_p);
        const float thf = (float) v[0] + std::log(c.min_p);
        for (int j = 0; j < n; ++j) {
            if (mg && scale == 1.0) {
                mg->minp_gap = std::min(mg->minp_gap, std::fabs(v[(size_t) j] - th));
                if (((float) v[(size_t) j] < thf) != (v[(size_t) j] < th)) mg->minp_float_agrees = false;
            }
            if (v[(size_t) j] * scale < th) return j;
        }
        return n;
    };
    int n = k, after_p = k, after_m = k;
    if (order == 3) {
        if (min_p > 0) n = minp_cut(n, 1.0);
        after_m = n;
        if (top_p < 1 && n > 0) n = topp_cut(n, 1.0);
        after_p = n;
    } else {
        if (top_p < 1) n = topp_cut(n, order == 1 ? 1.0 / T : 1.0);
        after_p = n;
        if (min_p > 0) n = minp_cut(n, order == 2 ? 1.0 / T : 1.0);
        after_m = n;
    }
    Dist d;
    d.n_keep = n;
    d.k = k; d.after_top_p = after_p; d.after_min_p = after_m;
    double s = 0;
    for (int j = 0; j < n; ++j) { d.ids.push_back(idx[(size_t) j]); d.p.push_back(std::exp((v[(size_t) j] - v[0]) / T)); s += d.p.back(); }
    for (auto& x : d.p) x /= s;
    return d;
}

// Bins over the kept set: ids with expected count >= 5 get their own bin, the rest are pooled; a pool under 5 is
// merged into the smallest bin.  bin_of[id] = -1 for ids outside the kept set (expected 0).
struct Bins {
    std::vector<int> bin_of;
    std::vector<double> pexp;
};

Bins make_bins(const Dist& d, int V, long N) {
    Bins b;
    b.bin_of.assign((size_t) V, -1);
    std::vector<int> small;
    for (size_t j = 0; j < d.ids.size(); ++j) {
        if (d.p[j] * (double) N >= 5.0) { b.bin_of[(size_t) d.ids[j]] = (int) b.pexp.size(); b.pexp.push_back(d.p[j]); }
        else small.push_back((int) j);
    }
    if (!small.empty()) {
        double ps = 0;
        for (int j : small) ps += d.p[(size_t) j];
        int target_bin;
        if (ps * (double) N >= 5.0 || b.pexp.empty()) { target_bin = (int) b.pexp.size(); b.pexp.push_back(0.0); }
        else target_bin = (int) (std::min_element(b.pexp.begin(), b.pexp.end()) - b.pexp.begin());
        for (int j : small) { b.bin_of[(size_t) d.ids[(size_t) j]] = target_bin; b.pexp[(size_t) target_bin] += d.p[(size_t) j]; }
    }
    return b;
}

struct Fixture {
    Cfg cfg;
    std::vector<float> l;
    uint64_t fseed = 0;
    std::vector<std::string> binds;
    Dist dist;
    Bins bins;
    double crit = 0;
    double lambda[4] = {0, 0, 0, 0};   // per order mutant (1..3)
    long outside = -1;                 // draws outside the kept set in T4's run (-1: T4 did not run)
};

// A stage binds when it changes what survives: top_k when widening the list to 64 changes the kept set (the list is
// always cut, so that is the test that means something); top_p and min_p when they cut the list at their position in
// the chain (C5: top_p 64 -> 5, then min_p 5 -> 4, although min_p alone would also keep 4).
bool binds(const std::vector<float>& l, Cfg c, const Dist& d, const std::string& stage) {
    if (stage == "top_k") { c.top_k = 0; return target(l, c, 0).n_keep != d.n_keep; }
    if (stage == "top_p") return d.after_top_p < d.k;
    if (stage == "min_p") return d.after_min_p < d.after_top_p;
    return false;
}

// lambda = N * sum_b (p'_b - p_b)^2 / p_b over the fixture's bins; infinite if p' has mass outside the kept set.
double mutant_lambda(const Fixture& f, const Dist& m) {
    std::vector<double> pm(f.bins.pexp.size(), 0.0);
    double outside = 0;
    for (size_t j = 0; j < m.ids.size(); ++j) {
        const int b = f.bins.bin_of[(size_t) m.ids[j]];
        if (b < 0) outside += m.p[j]; else pm[(size_t) b] += m.p[j];
    }
    if (outside > 1e-12) return INFINITY;
    double lam = 0;
    for (size_t b = 0; b < pm.size(); ++b) lam += (pm[b] - f.bins.pexp[b]) * (pm[b] - f.bins.pexp[b]) / f.bins.pexp[b];
    return lam * (double) kT4N;
}

std::vector<float> c5_logits() {
    std::vector<float> l((size_t) kT4V, (float) (std::log(0.12 / 59.0) - 3.0));
    std::vector<int> perm((size_t) kT4V);
    std::iota(perm.begin(), perm.end(), 0);
    Rng r(0xC5);
    for (int i = kT4V - 1; i > 0; --i) std::swap(perm[(size_t) i], perm[r.below((uint32_t) i + 1)]);
    const double head[5] = {0.40, 0.20, 0.12, 0.09, 0.07};
    for (int j = 0; j < 5; ++j) l[(size_t) perm[(size_t) j]] = (float) std::log(head[j]);
    for (int j = 5; j < 64; ++j) l[(size_t) perm[(size_t) j]] = (float) std::log(0.12 / 59.0);
    return l;
}

// The five configurations of spec 8.1 T4.  C1-C4 draw their logits from a seeded generator; the first seed (from a
// fixed start) whose fixture passes the binding and margin assertions is used, and printed.
std::vector<Fixture>& t4_fixtures(bool* ok_out) {
    static bool built = false, ok = true;
    static std::vector<Fixture> fx;
    if (built) { if (ok_out) *ok_out = ok; return fx; }
    built = true;
    struct Def { Cfg cfg; int gen; std::vector<std::string> binds; } defs[5] = {
        {{"C1", 0.6f, 0.95f, 0.0f, 20, 1}, 0, {"top_k", "top_p"}},
        {{"C2", 1.0f, 1.0f, 0.0f, 64, 1}, 1, {}},
        {{"C3", 0.3f, 0.5f, 0.05f, 20, 1}, 0, {"top_k", "top_p"}},
        {{"C4", 2.5f, 0.95f, 0.0f, 64, 1}, 2, {"top_p"}},
        {{"C5", 0.6f, 0.85f, 0.2f, 64, 1}, 3, {"top_p", "min_p"}},
    };
    for (int ci = 0; ci < 5; ++ci) {
        const Def& d = defs[ci];
        Fixture f;
        f.cfg = d.cfg;
        f.binds = d.binds;
        bool found = false;
        for (uint64_t s = 1; s <= 2000 && !found; ++s) {
            Rng r(mix64(0x7400 + 1000 * (uint64_t) ci + s));
            if (d.gen == 0) f.l = gauss_row(kT4V, 2.5, 30, 4.0, r);
            else if (d.gen == 1) f.l = gauss_row(kT4V, 2.5, 0, 0.0, r);
            else if (d.gen == 2) f.l = gauss_row(kT4V, 1.0, 0, 0.0, r);
            else f.l = c5_logits();
            Margins mg;
            f.dist = target(f.l, f.cfg, 0, &mg);
            bool good = mg.cum_gap > 1e-9 && mg.minp_gap > 1e-6 && mg.minp_float_agrees;
            for (const auto& st : f.binds) good = good && binds(f.l, f.cfg, f.dist, st);
            if (good) { found = true; f.fseed = d.gen == 3 ? 0 : s; }
            if (d.gen == 3) break;   // C5 is constructed, not searched
        }
        if (!found) {
            std::printf("  %s: no fixture passes the binding and margin assertions\n", d.cfg.name);
            ok = false;
        }
        f.bins = make_bins(f.dist, kT4V, kT4N);
        const double df = (double) f.bins.pexp.size() - 1.0;
        f.crit = df >= 1 ? chi2_crit(1e-4, df) : INFINITY;
        for (int m = 1; m <= 3; ++m) f.lambda[m] = mutant_lambda(f, target(f.l, f.cfg, m));
        if (d.gen == 3) {   // C5's design: the chain keeps 4, M1 and M3 keep 3, M2 keeps 2
            const int k0 = f.dist.n_keep, k1 = target(f.l, f.cfg, 1).n_keep, k2 = target(f.l, f.cfg, 2).n_keep,
                      k3 = target(f.l, f.cfg, 3).n_keep;
            const bool good = k0 == 4 && k1 == 3 && k3 == 3 && k2 == 2;
            std::printf("  C5 kept sets: chain %d, M1 %d, M2 %d, M3 %d (designed 4, 3, 2, 3) %s\n", k0, k1, k2, k3,
                        good ? "ok" : "WRONG");
            ok = ok && good;
        }
        fx.push_back(std::move(f));
    }
    // power: for each order mutant, lambda >= 10 x the critical value on at least one configuration
    for (int m = 1; m <= 3; ++m) {
        double best = 0;
        for (const auto& f : fx) best = std::max(best, f.lambda[m] / f.crit);
        std::printf("  power M%d: max lambda/critical = %s\n", m, std::isinf(best) ? "inf (support change)" : std::to_string(best).c_str());
        ok = ok && best >= 10.0;
    }
    if (ok_out) *ok_out = ok;
    return fx;
}

// The configuration where order mutant m (1..3) is most visible.
int most_sensitive(const std::vector<Fixture>& fx, int m) {
    int best = 0;
    for (int i = 1; i < (int) fx.size(); ++i)
        if (fx[(size_t) i].lambda[m] / fx[(size_t) i].crit > fx[(size_t) best].lambda[m] / fx[(size_t) best].crit) best = i;
    return best;
}

// N draws of hs::sample<M> at counters 0..N-1 on one fixture: the chi-square p-value against the fixture's target,
// and the number of draws outside the kept set.
template <int M>
double gof(const Fixture& f, long N, long* outside, double* chi2_out = nullptr, int* df_out = nullptr) {
    hs::Scratch s;
    hs::Params p;
    p.top_k = f.cfg.top_k; p.top_p = f.cfg.top_p; p.min_p = f.cfg.min_p; p.temperature = f.cfg.temp;
    p.min_keep = f.cfg.min_keep; p.seed = kT4Seed;
    std::vector<long> obs(f.bins.pexp.size(), 0);
    long out = 0;
    for (long i = 0; i < N; ++i) {
        const int id = hs::sample<M>(f.l.data(), kT4V, p, (uint64_t) i, nullptr, 0, s);
        const int b = (id >= 0 && id < kT4V) ? f.bins.bin_of[(size_t) id] : -1;
        if (b < 0) ++out; else ++obs[(size_t) b];
    }
    if (outside) *outside = out;
    double x = 0;
    for (size_t b = 0; b < obs.size(); ++b) {
        const double e = f.bins.pexp[b] * (double) N;
        x += (obs[b] - e) * (obs[b] - e) / e;
    }
    const int df = (int) obs.size() - 1;
    if (chi2_out) *chi2_out = x;
    if (df_out) *df_out = df;
    if (out > 0) return 0.0;
    return df >= 1 ? chi2_sf(x, df) : 1.0;
}

bool t4_gof() {
    std::printf("T4 goodness of fit (V=%d, N=%ld per config, seed %llu)\n", kT4V, kT4N, (unsigned long long) kT4Seed);
    bool ok = true;
    std::vector<Fixture>& fx = t4_fixtures(&ok);
    for (auto& f : fx) {
        double x = 0;
        int df = 0;
        const double p = gof<hs::kNone>(f, kT4N, &f.outside, &x, &df);
        std::string b;
        for (const auto& s : f.binds) b += (b.empty() ? "" : "+") + s;
        std::printf("  %s T=%g top_p=%g min_p=%g k=%d (fixture seed %llu, binds %s, kept %d): chi2=%.2f df=%d p=%.4f, "
                    "outside %ld; lambda/crit M1 %.3g M2 %.3g M3 %.3g\n", f.cfg.name, (double) f.cfg.temp,
                    (double) f.cfg.top_p, (double) f.cfg.min_p, f.cfg.top_k, (unsigned long long) f.fseed,
                    b.empty() ? "(the draw only)" : b.c_str(), f.dist.n_keep, x, df, p, f.outside,
                    f.lambda[1] / f.crit, f.lambda[2] / f.crit, f.lambda[3] / f.crit);
        ok = ok && p >= 1e-4 && f.outside == 0;
    }
    std::printf("T4 %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ================================================================================================ T5 truncation

template <int M>
bool t5_truncation(bool verbose, std::string* why) {
    bool ok = true;
    auto fail = [&](const std::string& s) { if (why && why->empty()) *why = s; ok = false; };
    hs::Scratch s;
    // across the T4 draws: nothing outside the kept set (the mutation harness draws 20,000 per config itself)
    {
        std::vector<Fixture>& fx = t4_fixtures(nullptr);
        long total = 0;
        for (auto& f : fx) {
            long out = f.outside;
            if (M != hs::kNone || out < 0) gof<M>(f, M == hs::kNone ? kT4N : 20000, &out);
            total += out;
            if (out > 0) fail(std::string(f.cfg.name) + ": " + std::to_string(out) + " draws outside the kept set");
        }
        if (verbose) std::printf("  draws outside the kept set across C1-C5: %ld\n", total);
    }
    // k = 1: every draw is the argmax; top_p 1e-6 with min_keep 1: every draw is the top-1
    for (int variant = 0; variant < 2; ++variant) {
        long bad = 0;
        for (int row = 0; row < 100; ++row) {
            Rng r(mix64(0x7500 + (uint64_t) row + 1000 * (uint64_t) variant));
            std::vector<float> l = gauss_row(1000, 2.5, 0, 0, r);
            if (row % 2) quantize(l, 0.25f);   // ties at the top: the lower id
            const int top = top_ids(l, 1)[0];
            hs::Params p;
            p.temperature = 1.0f;
            if (variant == 0) { p.top_k = 1; p.top_p = 1.0f; }
            else { p.top_k = 64; p.top_p = 1e-6f; p.min_keep = 1; }
            p.seed = 77;
            for (uint64_t c = 0; c < 100; ++c) bad += hs::sample<M>(l.data(), 1000, p, c, nullptr, 0, s) != top;
        }
        if (verbose) std::printf("  %s: %ld of 10000 draws not the top-1\n", variant ? "top_p 1e-6, min_keep 1" : "k = 1", bad);
        if (bad) fail(variant ? "top_p 1e-6 drew below the top-1" : "k = 1 drew below the argmax");
    }
    // top_p 1e-6 with min_keep 3: only the top 3, each of them drawn
    {
        Rng r(0x7503);
        std::vector<float> l = gauss_row(1000, 1.0, 0, 0, r);
        for (auto& x : l) x = std::min(x, 1.5f);
        const int ids[3] = {417, 12, 903};
        const float vals[3] = {3.0f, 2.6f, 2.2f};
        for (int j = 0; j < 3; ++j) l[(size_t) ids[j]] = vals[j];
        hs::Params p;
        p.top_k = 64; p.top_p = 1e-6f; p.min_keep = 3; p.temperature = 1.0f; p.seed = 78;
        long cnt[3] = {0, 0, 0}, other = 0;
        for (uint64_t c = 0; c < 10000; ++c) {
            const int id = hs::sample<M>(l.data(), 1000, p, c, nullptr, 0, s);
            int j = 0;
            while (j < 3 && ids[j] != id) ++j;
            if (j < 3) ++cnt[j]; else ++other;
        }
        if (verbose) std::printf("  top_p 1e-6, min_keep 3: top-3 drawn %ld/%ld/%ld, others %ld\n", cnt[0], cnt[1], cnt[2], other);
        if (other || !cnt[0] || !cnt[1] || !cnt[2]) fail("top_p 1e-6 min_keep 3 drew outside the top 3 or missed one");
    }
    // the exact boundary: four logits at 0.0 (ids 7, 9, 20, 41), the rest at -30, k = 4, top_p 0.5: p = 0.25 each and
    // cum reaches exactly 0.5 at the second, so only 7 and 9 are drawn, about half each
    {
        std::vector<float> l(64, -30.0f);
        for (int id : {7, 9, 20, 41}) l[(size_t) id] = 0.0f;
        hs::Params p;
        p.top_k = 4; p.top_p = 0.5f; p.temperature = 1.0f; p.seed = 79;
        long n7 = 0, n9 = 0, other = 0;
        const long N = 10000;
        for (uint64_t c = 0; c < (uint64_t) N; ++c) {
            const int id = hs::sample<M>(l.data(), 64, p, c, nullptr, 0, s);
            if (id == 7) ++n7; else if (id == 9) ++n9; else ++other;
        }
        const double e = N / 2.0, x = ((n7 - e) * (n7 - e) + (n9 - e) * (n9 - e)) / e;
        const double pv = other ? 0.0 : chi2_sf(x, 1);
        if (verbose) std::printf("  exact boundary (top_p 0.5 at cum = 0.5): id 7 %ld, id 9 %ld, others %ld, p=%.4f\n", n7, n9, other, pv);
        if (other || !n7 || !n9 || pv < 1e-4) fail("the exact top_p boundary kept more than ids 7 and 9");
    }
    if (verbose) std::printf("T5 %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ================================================================================================ T6 seeds

template <int M>
bool t6_seeds(bool verbose, std::string* why) {
    bool ok = true;
    auto fail = [&](const std::string& s) { if (why && why->empty()) *why = s; ok = false; };
    // the same (seed, counter) gives the same id across calls, Scratch instances and a shuffled row order
    {
        const int R = 64, V = 4096;
        std::vector<std::vector<float>> rows;
        std::vector<std::vector<int32_t>> hists;
        for (int i = 0; i < R; ++i) {
            Rng r(mix64(0x7600 + (uint64_t) i));
            rows.push_back(gauss_row(V, 2.5, 30, 4.0, r));
            hists.push_back(make_hist(r, V, 64, top_ids(rows.back(), 16)));
        }
        hs::Params p;
        p.top_k = 20; p.top_p = 0.95f; p.temperature = 0.6f; p.seed = 0xABCDEF;
        p.penalty_last_n = 64; p.penalty_repeat = 1.3f; p.penalty_freq = 0.4f; p.penalty_present = 0.7f;
        auto draw = [&](int i, hs::Scratch& s) {
            return hs::sample<M>(rows[(size_t) i].data(), V, p, 1000 + 17 * (uint64_t) i, hists[(size_t) i].data(),
                                 (int) hists[(size_t) i].size(), s);
        };
        hs::Scratch s1, s2;
        std::vector<int> a((size_t) R), b((size_t) R), c((size_t) R), order((size_t) R);
        for (int i = 0; i < R; ++i) a[(size_t) i] = draw(i, s1);
        std::iota(order.begin(), order.end(), 0);
        Rng r(0x7601);
        for (int i = R - 1; i > 0; --i) std::swap(order[(size_t) i], order[r.below((uint32_t) i + 1)]);
        for (int i : order) b[(size_t) i] = draw(i, s2);
        for (int i = 0; i < R; ++i) c[(size_t) i] = draw(i, s1);
        const bool same = a == b && a == c;
        if (verbose) std::printf("  64 rows: in order, shuffled with a new Scratch, again: %s\n", same ? "identical" : "DIFFERENT");
        if (!same) fail("a draw changed across calls, Scratch instances or row order");
    }
    // seeds one bit apart (0, 31, 32, 63) on a flat 64-token distribution: <= 30 agreements in 1000 (expected 15.6)
    {
        std::vector<float> l(64, 0.0f);
        hs::Params p;
        p.top_k = 0; p.top_p = 1.0f; p.temperature = 1.0f;
        hs::Scratch s;
        const uint64_t base = 0x0123456789ABCDEFull;
        std::string line;
        for (int bit : {0, 31, 32, 63}) {
            int agree = 0;
            for (uint64_t c = 0; c < 1000; ++c) {
                p.seed = base;
                const int x = hs::sample<M>(l.data(), 64, p, c, nullptr, 0, s);
                p.seed = base ^ (1ull << bit);
                agree += x == hs::sample<M>(l.data(), 64, p, c, nullptr, 0, s);
            }
            line += " bit " + std::to_string(bit) + ": " + std::to_string(agree);
            if (agree > 30) fail("seeds differing in bit " + std::to_string(bit) + " agree on " + std::to_string(agree) + "/1000");
        }
        if (verbose) std::printf("  agreements of 1000 against a seed one bit apart (expected 15.6, max 30):%s\n", line.c_str());
    }
    if (verbose) std::printf("T6 %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ================================================================================================ T7 edge cases

bool t7_edges() {
    std::printf("T7 penalty and non-finite edge cases\n");
    bool ok = true;
    auto check = [&](bool good, const char* what) {
        std::printf("  %-78s %s\n", what, good ? "ok" : "FAILED");
        ok = ok && good;
    };
    hs::Scratch s;
    const int V = 1000;
    Rng r(0x7700);
    const std::vector<float> base = gauss_row(V, 1.0, 0, 0, r);
    auto ref = [&](const std::vector<float>& l, const std::vector<int>& hv, const hs::Params& p, uint64_t counter) {
        SamplerParams sp;
        sp.top_k = p.top_k; sp.top_p = p.top_p; sp.min_p = p.min_p; sp.temperature = p.temperature;
        sp.min_keep = p.min_keep; sp.penalty_last_n = p.penalty_last_n; sp.penalty_repeat = p.penalty_repeat;
        sp.penalty_freq = p.penalty_freq; sp.penalty_present = p.penalty_present; sp.seed = p.seed; sp.counter = counter;
        return sampled_reference(l, hv, sp, 0);
    };
    // ids 0 and V-1 are counted
    {
        std::vector<float> l = base;
        l[0] = 8.0f; l[V - 1] = 7.5f;
        const std::vector<int32_t> h = {0, V - 1, 0, 5};
        hs::Params p;
        p.top_k = 1; p.temperature = 1.0f; p.penalty_last_n = 64; p.penalty_present = 10.0f;
        std::vector<float> pen = l;
        pen[0] = 8.0f - 10.0f; pen[V - 1] = 7.5f - 10.0f; pen[5] = base[5] - 10.0f;
        const int got = hs::sample(l.data(), V, p, 3, h.data(), (int) h.size(), s);
        bool good = got == top_ids(pen, 1)[0] && got != 0 && got != V - 1;
        p.top_k = 20; p.top_p = 0.95f; p.temperature = 0.8f; p.penalty_present = 1.5f; p.penalty_freq = 0.5f;
        l[0] = 2.9f; l[V - 1] = 2.8f;   // inside the top 20 after the penalty
        for (uint64_t c = 0; c < 300; ++c)
            good = good && hs::sample(l.data(), V, p, c, h.data(), (int) h.size(), s) == ref(l, {0, V - 1, 0, 5}, p, c);
        check(good, "ids 0 and V-1 in the history are penalised (k=1 exact, 300 draws vs reference)");
    }
    // ids >= V and negative ids are ignored
    {
        const std::vector<int32_t> h = {V, V + 1, 100000, -1, -5, INT_MIN, INT_MAX, -1};
        hs::Params p;
        p.top_k = 20; p.top_p = 0.95f; p.temperature = 1.0f; p.penalty_last_n = 64;
        p.penalty_repeat = 1.3f; p.penalty_freq = 0.4f; p.penalty_present = 0.7f;
        bool good = true;
        for (uint64_t c = 0; c < 300; ++c)
            good = good && hs::sample(base.data(), V, p, c, h.data(), (int) h.size(), s) == hs::sample(base.data(), V, p, c, nullptr, 0, s);
        for (uint16_t x : s.cnt) good = good && x == 0;
        good = good && s.touched.empty();
        check(good, "ids >= V and negative ids never count (300 draws equal to no history)");
    }
    // penalty_last_n > hist_len: the whole row; penalty_last_n < hist_len: only the tail
    {
        std::vector<float> l = base;
        const std::vector<int> top = top_ids(l, 8);
        std::vector<int32_t> h = {top[0], top[1], top[0], 3, top[2], top[0], 17, top[1], 4, top[3]};
        hs::Params p;
        p.top_k = 20; p.top_p = 0.9f; p.temperature = 0.7f;
        p.penalty_repeat = 1.3f; p.penalty_freq = 0.4f; p.penalty_present = 0.7f;
        bool good = true;
        p.penalty_last_n = 64;   // > 10 entries
        for (uint64_t c = 0; c < 300; ++c)
            good = good && hs::sample(l.data(), V, p, c, h.data(), (int) h.size(), s) == ref(l, std::vector<int>(h.begin(), h.end()), p, c);
        check(good, "penalty_last_n 64 over a 10-entry history counts all of it (vs reference)");
        good = true;
        p.penalty_last_n = 4;    // the last 4 only: top[0] (early) must not count
        p.top_k = 1; p.penalty_present = 50.0f; p.penalty_freq = 0; p.penalty_repeat = 1;
        h = {top[0], top[0], top[0], top[0], top[0], top[0], 3, 17, 4, top[3]};
        good = hs::sample(l.data(), V, p, 0, h.data(), (int) h.size(), s) == top[0];
        p.top_k = 20; p.penalty_present = 0.7f; p.penalty_freq = 0.4f; p.penalty_repeat = 1.3f;
        for (uint64_t c = 0; c < 300; ++c)
            good = good && hs::sample(l.data(), V, p, c, h.data(), (int) h.size(), s) == ref(l, {3, 17, 4, top[3]}, p, c);
        check(good, "penalty_last_n 4 over a 10-entry history counts only the last 4");
    }
    // neutral settings are bitwise equal to no history (also with -0.0)
    {
        const std::vector<int> top = top_ids(base, 8);
        std::vector<int32_t> h(64, -1);
        for (int i = 0; i < 64; ++i) h[(size_t) i] = top[(size_t) (i % 8)];
        hs::Params p;
        p.top_k = 20; p.top_p = 0.95f; p.temperature = 0.6f; p.penalty_last_n = 64;
        bool good = true;
        for (float freq : {0.0f, -0.0f})
            for (uint64_t c = 0; c < 1000; ++c) {
                p.penalty_freq = freq; p.penalty_present = -freq;
                good = good && hs::sample(base.data(), V, p, c, h.data(), 64, s) == hs::sample(base.data(), V, p, c, nullptr, 0, s);
            }
        check(good, "neutral penalties with a history equal no history (2000 draws)");
    }
    // a negative penalty_repeat is finite and equals the reference
    {
        const std::vector<int> top = top_ids(base, 8);
        const std::vector<int32_t> h = {top[0], top[1], top[1], top[4], -1, top[6]};
        hs::Params p;
        p.top_k = 20; p.top_p = 0.95f; p.temperature = 1.0f; p.penalty_last_n = 64; p.penalty_repeat = -1.3f;
        bool good = true, nf = false;
        for (uint64_t c = 0; c < 300; ++c) {
            bool f = false;
            good = good && hs::sample(base.data(), V, p, c, h.data(), (int) h.size(), s, &f) ==
                               ref(base, std::vector<int>(h.begin(), h.end()), p, c);
            nf = nf || f;
        }
        check(good && !nf, "penalty_repeat -1.3 stays finite and equals the reference (300 draws)");
    }
    // D9: a +inf logit, penalty_repeat 0 on a seen positive logit, T = 1e-38 and 1e-45: list.id[0], nonfinite set
    {
        Rng r2(0x7701);
        const std::vector<float> g = gauss_row(V, 2.5, 0, 0, r2);
        const int argmax = top_ids(g, 1)[0];
        hs::Params p;
        p.top_k = 20; p.top_p = 0.95f; p.temperature = 0.6f;
        bool good = true;
        std::vector<float> l = g;
        l[456] = kInf; l[123] = kInf;
        for (uint64_t c = 0; c < 100; ++c) {
            bool f = false;
            good = good && hs::sample(l.data(), V, p, c, nullptr, 0, s, &f) == 123 && f;
        }
        check(good, "a +inf logit returns the first +inf id (123 of 123, 456) with nonfinite set");
        good = true;
        l = g;
        l[77] = 5.0f;
        int neg = 0;   // a seen non-positive logit stays finite under repeat 0 (x * 0)
        while (neg == 77 || l[(size_t) neg] > 0.0f) ++neg;
        const std::vector<int32_t> h = {77, neg};
        p.penalty_last_n = 64; p.penalty_repeat = 0.0f;
        for (uint64_t c = 0; c < 100; ++c) {
            bool f = false;
            good = good && hs::sample(l.data(), V, p, c, h.data(), 2, s, &f) == 77 && f;
        }
        check(good, "penalty_repeat 0 on a seen positive logit (5/0 = +inf) returns it, nonfinite set");
        p.penalty_last_n = 0; p.penalty_repeat = 1.0f;
        for (float T : {1e-38f, 1e-45f}) {
            good = true;
            p.temperature = T;
            for (uint64_t c = 0; c < 100; ++c) {
                bool f = false;
                good = good && hs::sample(g.data(), V, p, c, nullptr, 0, s, &f) == argmax && f;
            }
            check(good, T > 1e-40f ? "T = 1e-38 (v * inv_t overflows) returns the argmax, nonfinite set"
                                   : "T = 1e-45 (inv_t = inf) returns the argmax, nonfinite set");
        }
        good = true;
        p.temperature = 1e-4f;
        for (uint64_t c = 0; c < 100; ++c) {
            bool f = false;
            good = good && hs::sample(g.data(), V, p, c, nullptr, 0, s, &f) == argmax && !f;
        }
        check(good, "T = 1e-4 (a realistic small temperature) does not trip D9");
        p.temperature = 0.6f;
        std::vector<float> nan_row((size_t) V, kNaN), ninf_row((size_t) V, -kInf);
        bool f1 = false, f2 = false;
        const int a = hs::sample(nan_row.data(), V, p, 5, nullptr, 0, s, &f1);
        const int b = hs::sample(ninf_row.data(), V, p, 5, nullptr, 0, s, &f2);
        check(a == 0 && f1, "an all-NaN row returns 0 (CUDA's sentinel), nonfinite set");
        check(b == 0 && f2, "an all-(-inf) row returns 0, nonfinite set");
    }
    // min_p > 1 keeps nothing (n_keep 0): the kernel's pick is sel_ids[0], with no NaN arithmetic, so D9 stays quiet.
    // (sampled_reference reads sel_ids[-1] there, so the list's head is the expected id.)
    {
        Rng r3(0x7702);
        const std::vector<float> g = gauss_row(V, 2.5, 0, 0, r3);
        const int argmax = top_ids(g, 1)[0];
        bool good = true;
        for (float mp : {1.5f, 2.0f, kInf})
            for (float tp : {1.0f, 0.95f})
                for (uint64_t c = 0; c < 100; ++c) {
                    hs::Params p;
                    p.top_k = 20; p.top_p = tp; p.min_p = mp; p.temperature = 0.6f;
                    bool f = true;
                    good = good && hs::sample(g.data(), V, p, c, nullptr, 0, s, &f) == argmax && !f;
                }
        check(good, "min_p 1.5, 2 and inf (nothing kept) return list.id[0], nonfinite not set");
    }
    // invalid input returns hs::kInvalid (-1), never token 0
    {
        hs::Params p;
        bool f = true, good = true;
        good = good && hs::sample(nullptr, V, p, 0, nullptr, 0, s, &f) == hs::kInvalid && !f;
        good = good && hs::sample(base.data(), 0, p, 0, nullptr, 0, s) == hs::kInvalid;
        good = good && hs::sample(base.data(), -5, p, 0, nullptr, 0, s) == hs::kInvalid;
        hs::List empty;
        good = good && hs::tail(empty, p, 0) == hs::kInvalid;
        check(good, "a null row, n_vocab 0 or -5 and an empty list return -1 (kInvalid)");
    }
    std::printf("T7 %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ================================================================================================ T8 toy spec loop

constexpr int kToyV = 32;
constexpr float kToyBump = 3.8f;

// A deterministic logits function of the last two tokens: uniform noise in [-2, 2) plus a peak.
void toy_logits(int a, int b, float* out) {
    const uint64_t h = mix64((uint64_t) a * 0x100000001B3ull + (uint64_t) b * 0x9E3779B1ull + 0x5EED);
    for (int j = 0; j < kToyV; ++j) {
        const uint64_t hj = mix64(h ^ ((uint64_t) (j + 1) * 0xD1B54A32D192ED03ull));
        out[j] = ((float) (hj >> 40) * (1.0f / 16777216.0f) - 0.5f) * 4.0f;
    }
    out[h % kToyV] += kToyBump;
}

int toy_pick(int a, int b, bool wrong) {   // greedy drafter: the argmax; the always-wrong one: the argmin
    float l[kToyV];
    toy_logits(a, b, l);
    int best = 0;
    for (int j = 1; j < kToyV; ++j)
        if (wrong ? l[j] < l[best] : l[j] > l[best]) best = j;
    return best;
}

hs::Params toy_params(uint64_t seed) {
    hs::Params p;
    p.top_k = 20; p.top_p = 0.95f; p.min_p = 0.02f; p.temperature = 0.8f; p.seed = seed;
    return p;
}

// Plain decode: the token after position q is drawn at counter base + q.
template <int M>
std::vector<int> toy_plain(const hs::Params& p, int s0, int s1, int ntok, uint64_t base, hs::Scratch& sc, long* right) {
    std::vector<int> seq = {s0, s1};
    for (int q = 1; (int) seq.size() < ntok + 2; ++q) {
        float l[kToyV];
        toy_logits(seq[(size_t) q - 1], seq[(size_t) q], l);
        const int t = hs::sample<M>(l, kToyV, p, base + (uint64_t) q, nullptr, 0, sc);
        if (right) *right += t == toy_pick(seq[(size_t) q - 1], seq[(size_t) q], false);
        seq.push_back(t);
    }
    return seq;
}

// T = 3 windows: row 0 is fed the last emitted token at pos0, rows 1-2 the drafts; row t draws at base + pos0 + t (M9:
// every row at base + pos0); the acceptance rule is generate.cpp's, then outv[0..a] are emitted and outv[a] is fed back.
template <int M>
std::vector<int> toy_spec(const hs::Params& p, int s0, int s1, int ntok, uint64_t base, bool wrong_drafter, bool m9,
                          hs::Scratch& sc, long* windows, long* accepted) {
    constexpr int T = 3;
    std::vector<int> seq = {s0, s1};
    size_t pos0 = 1;
    while ((int) seq.size() < ntok + 2) {
        int window[T], outv[T];
        window[0] = seq[pos0];
        const int prev = seq[pos0 - 1];
        window[1] = toy_pick(prev, window[0], wrong_drafter);
        window[2] = toy_pick(window[0], window[1], wrong_drafter);
        for (int t = 0; t < T; ++t) {
            float l[kToyV];
            toy_logits(t == 0 ? prev : window[t - 1], window[t], l);
            outv[t] = hs::sample<M>(l, kToyV, p, base + (uint64_t) pos0 + (m9 ? 0 : (uint64_t) t), nullptr, 0, sc);
        }
        int a = 0;
        while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;   // generate.cpp:12683
        for (int i = 0; i <= a; ++i) seq.push_back(outv[i]);
        pos0 += (size_t) a + 1;
        if (windows) ++*windows;
        if (accepted) *accepted += a;
    }
    seq.resize((size_t) ntok + 2);
    return seq;
}

// Identity of plain decode and the spec loop for 1e4 seeds x 64 tokens, with the greedy (~60% right) drafter and
// the always-wrong one.  Returns false at the first difference.
template <int M>
bool t8_toy(bool m9, bool verbose, std::string* why) {
    hs::Scratch sc;
    const int nseeds = 10000, ntok = 64;
    long right = 0, plain_tokens = 0;
    for (int wrong = 0; wrong < 2; ++wrong) {
        long windows = 0, accepted = 0, same = 0;
        for (int si = 0; si < nseeds; ++si) {
            const uint64_t seed = mix64(0x7800 + (uint64_t) si);
            const hs::Params p = toy_params(seed);
            const int s0 = (int) (seed % kToyV), s1 = (int) ((seed >> 8) % kToyV);
            const uint64_t base = 4096 + (seed >> 20) % 1000;
            const std::vector<int> a = toy_plain<M>(p, s0, s1, ntok, base, sc, wrong ? nullptr : &right);
            if (!wrong) plain_tokens += ntok;
            const std::vector<int> b = toy_spec<M>(p, s0, s1, ntok, base, wrong == 1, m9, sc, &windows, &accepted);
            if (a == b) { ++same; continue; }
            if (why) *why = std::string(wrong ? "always-wrong" : "greedy") + " drafter, seed index " + std::to_string(si) + ": texts differ";
            if (verbose) std::printf("  %s\n", why ? why->c_str() : "texts differ");
            return false;
        }
        if (verbose)
            std::printf("  %s drafter: %ld/%d seeds x %d tokens identical; %.3f drafts accepted per window (%ld windows)%s\n",
                        wrong ? "always-wrong" : "greedy", same, nseeds, ntok, (double) accepted / (double) windows, windows,
                        wrong ? "" : (", drafter right " + std::to_string(100.0 * (double) right / (double) plain_tokens).substr(0, 4) + "% of plain tokens").c_str());
        if (!wrong) {
            const double acc = (double) right / (double) plain_tokens;
            if (verbose && (acc < 0.45 || acc > 0.75)) { std::printf("  the greedy drafter is right %.3f of the time, not about 0.6\n", acc); return false; }
        }
    }
    return true;
}

// ================================================================================================ T9 timing

bool t9_timing() {
    std::printf("T9 time per row (V=%d, 256 MB evicted before each call, 100 calls per case)\n", kBigV);
    Rng r(0x7900);
    const std::vector<float> l = gauss_row(kBigV, 2.5, 30, 4.0, r);
    const std::vector<int> top = top_ids(l, 16);
    std::vector<uint8_t> evict((size_t) 256 << 20);
    hs::Scratch s;
    s.prepare(kBigV);
    bool ok = true;
    volatile int sink = 0;
    for (int k : {20, 64})
        for (int H : {0, 64, 4096}) {
            std::vector<int32_t> h;
            if (H) {
                Rng rh(0x7901 + (uint64_t) H);
                h = make_hist(rh, kBigV, H, top);
                h.resize((size_t) H, 7);   // exactly H entries
            }
            hs::Params p;
            p.top_k = k; p.top_p = 0.95f; p.temperature = 0.6f; p.seed = 99;
            if (H) { p.penalty_last_n = H; p.penalty_repeat = 1.3f; p.penalty_freq = 0.4f; p.penalty_present = 0.7f; }
            std::vector<double> us;
            for (int it = 0; it < 100; ++it) {
                std::memset(evict.data(), it & 0xFF, evict.size());
                sink = sink + evict[(size_t) it * 4093];
                const auto t = Clock::now();
                sink = sink + hs::sample(l.data(), kBigV, p, (uint64_t) it, H ? h.data() : nullptr, H, s);
                us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t).count());
            }
            std::sort(us.begin(), us.end());
            const double med = 0.5 * (us[49] + us[50]), p99 = us[98], mx = us[99];
            const bool good = med < 300.0 && p99 < 300.0;
            std::printf("  k=%-2d %-22s median %7.1f us  p99 %7.1f us  max %7.1f us  %s\n", k,
                        H ? (std::to_string(H) + "-entry history").c_str() : "no penalties", med, p99, mx, good ? "ok" : "OVER 0.3 ms");
            ok = ok && good;
        }
    (void) sink;
    std::printf("T9 %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ================================================================================================ T10 mutations

template <int M>
std::string catch_mutant(std::vector<Fixture>& fx, int sensitive_cfg) {
    std::string why;
    // T3 (stops at the first mismatch)
    if (run_sections<M>(t3_mutant_plan(), true, false, &why) > 0) return "T3 (" + why + ")";
    // T4 on its most sensitive configuration (the order mutants), else on each
    for (int i = 0; i < (int) fx.size(); ++i) {
        const int ci = sensitive_cfg >= 0 ? sensitive_cfg : i;
        long out = 0;
        const double p = gof<M>(fx[(size_t) ci], kT4N, &out);
        if (p < 1e-4) {
            char b[160];
            std::snprintf(b, sizeof b, "T4 (%s: p=%.3g, %ld draws outside the kept set)", fx[(size_t) ci].cfg.name, p, out);
            return b;
        }
        if (sensitive_cfg >= 0) break;
    }
    why.clear();
    if (!t5_truncation<M>(false, &why)) return "T5 (" + why + ")";
    why.clear();
    if (!t6_seeds<M>(false, &why)) return "T6 (" + why + ")";
    why.clear();
    if (!t8_toy<M>(false, false, &why)) return "T8 (" + why + ")";
    return "";
}

template <int M>
double t4_p(std::vector<Fixture>& fx, int ci) {
    long out = 0;
    return gof<M>(fx[(size_t) ci], kT4N, &out);
}

bool t10_mutations() {
    std::printf("T10 mutation harness\n");
    bool fx_ok = true;
    std::vector<Fixture>& fx = t4_fixtures(&fx_ok);
    bool ok = fx_ok;
    const int s1 = most_sensitive(fx, 1), s2 = most_sensitive(fx, 2), s3 = most_sensitive(fx, 3);
    struct R { const char* name; std::string caught; };
    std::vector<R> rs;
    rs.push_back({"M1 kTempFirst", catch_mutant<hs::kTempFirst>(fx, s1)});
    rs.push_back({"M2 kMinPTempered", catch_mutant<hs::kMinPTempered>(fx, s2)});
    rs.push_back({"M3 kMinPFirst", catch_mutant<hs::kMinPFirst>(fx, s3)});
    rs.push_back({"M4 kExclusiveCut", catch_mutant<hs::kExclusiveCut>(fx, -1)});
    rs.push_back({"M5 kNoTopK", catch_mutant<hs::kNoTopK>(fx, -1)});
    rs.push_back({"M6 kNoMinKeep", catch_mutant<hs::kNoMinKeep>(fx, -1)});
    rs.push_back({"M7 kCounterShift", catch_mutant<hs::kCounterShift>(fx, -1)});
    rs.push_back({"M8 kPenaltyTwice", catch_mutant<hs::kPenaltyTwice>(fx, -1)});
    {
        std::string why;
        rs.push_back({"M9 every row at pos0 (T8's loop)", t8_toy<hs::kNone>(true, false, &why) ? "" : "T8 (" + why + ")"});
    }
    for (const auto& r : rs) {
        std::printf("  %-34s %s\n", r.name, r.caught.empty() ? "SURVIVED every check" : ("caught by " + r.caught).c_str());
        ok = ok && !r.caught.empty();
    }
    // the T4 power the fixtures promise, realised: each order mutant fails T4 on its most sensitive configuration
    const double p1 = t4_p<hs::kTempFirst>(fx, s1), p2 = t4_p<hs::kMinPTempered>(fx, s2), p3 = t4_p<hs::kMinPFirst>(fx, s3);
    std::printf("  T4 alone on the most sensitive config: M1 %s p=%.3g, M2 %s p=%.3g, M3 %s p=%.3g\n",
                fx[(size_t) s1].cfg.name, p1, fx[(size_t) s2].cfg.name, p2, fx[(size_t) s3].cfg.name, p3);
    ok = ok && p1 < 1e-4 && p2 < 1e-4 && p3 < 1e-4;
    // T5's cases each aimed at a mutant, realised: k = 1 (M5), min_keep 3 (M6), the exact boundary (M4)
    std::string w4, w5, w6;
    const bool c4 = !t5_truncation<hs::kExclusiveCut>(false, &w4), c5 = !t5_truncation<hs::kNoTopK>(false, &w5),
               c6 = !t5_truncation<hs::kNoMinKeep>(false, &w6);
    std::printf("  T5 alone: M4 %s; M5 %s; M6 %s\n", c4 ? w4.c_str() : "SURVIVED", c5 ? w5.c_str() : "SURVIVED",
                c6 ? w6.c_str() : "SURVIVED");
    ok = ok && c4 && c5 && c6;
    std::printf("T10 %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    g_t0 = Clock::now();
    std::setvbuf(stdout, nullptr, _IOLBF, 0);   // progress lines reach a log file as they happen
    bool deadline_set = false;
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    g_opt.threads = (int) std::min(8u, std::max(1u, hw / 2));
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--full") g_opt.full = true;
        else if (a == "--threads" && i + 1 < argc) g_opt.threads = std::max(1, std::atoi(argv[++i]));
        else if (a == "--deadline" && i + 1 < argc) { g_opt.deadline = std::atof(argv[++i]); deadline_set = true; }
        else if (a == "--only" && i + 1 < argc) g_opt.only = argv[++i];
        else {
            std::fprintf(stderr, "usage: %s [--full] [--threads N] [--deadline S] [--only T1,T2,...]\n", argv[0]);
            return 2;
        }
    }
    if (g_opt.full && !deadline_set) g_opt.deadline = 1800.0;
    std::printf("host_sampler_test: %s run, %d threads, deadline %.0f s\n", g_opt.full ? "--full" : "default",
                g_opt.threads, g_opt.deadline);
    bool ok = stats_selfcheck();
    std::vector<std::pair<std::string, bool>> res;
    auto run = [&](const char* name, const std::function<bool()>& f) {
        if (!want(name)) return;
        const auto t = Clock::now();
        const bool r = f();
        std::printf("  (%s: %.1f s, %.1f s total)\n", name, seconds_since(t), elapsed());
        res.push_back({name, r});
        ok = ok && r;
    };
    run("T1", t1_philox);
    run("T2", t2_select);
    run("T3", t3_parity);
    run("T4", t4_gof);
    run("T5", [] { std::printf("T5 exact truncation\n"); return t5_truncation<hs::kNone>(true, nullptr); });
    run("T6", [] { std::printf("T6 seed reproducibility\n"); return t6_seeds<hs::kNone>(true, nullptr); });
    run("T7", t7_edges);
    run("T8", [] {
        std::printf("T8 toy speculative loop (V=32, T=3 windows, 1e4 seeds x 64 tokens)\n");
        const bool r = t8_toy<hs::kNone>(false, true, nullptr);
        std::printf("T8 %s\n", r ? "PASS" : "FAIL");
        return r;
    });
    run("T9", t9_timing);
    run("T10", t10_mutations);
    const double total = elapsed();
    const bool late = total > g_opt.deadline;
    std::printf("summary:");
    for (const auto& r : res) std::printf(" %s %s", r.first.c_str(), r.second ? "PASS" : "FAIL");
    std::printf("\nhost_sampler_test: %s in %.1f s (deadline %.0f s%s)\n", ok && !late ? "PASS" : "FAIL", total,
                g_opt.deadline, late ? ", EXCEEDED" : "");
    return ok && !late ? 0 : 1;
}
