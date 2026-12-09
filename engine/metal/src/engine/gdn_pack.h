// gdn_pack.h — the GDN recurrence in a conversation checkpoint as fp16 (STRATA_METAL_CKPT_GDN_F16=1; off = fp32,
// byte-identical to before).  A checkpoint holds one recurrence per GDN layer (4 x 128 x 48 x 128 B as fp32) and
// a parked conversation holds one checkpoint per resume point plus the live one, so the recurrences are about
// half of a parked conversation's bytes.  The engine computes on fp32 state, so a restore from an fp16
// checkpoint is rounded (2^-11 relative per value): answers after a restore can differ from the fp32 ones.  The
// conv history, PLE history, tails and dead keys stay as they are.
// STRATA_METAL_CKPT_GDN_F16_STATS=1 counts, per save, the values fp16 cannot hold (|x| > 65504 -> inf) and the
// nonzero ones below its normal range (|x| < 6.1e-5) on stderr.
#pragma once
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace strata::metal_engine {

inline bool gdn_ckpt_f16() {
    static const bool on = [] { const char* e = std::getenv("STRATA_METAL_CKPT_GDN_F16"); return e && e[0] == '1'; }();
    return on;
}
/// The bytes a checkpoint keeps for a recurrence of `fp32_bytes`.
inline size_t gdn_ckpt_bytes(size_t fp32_bytes) { return gdn_ckpt_f16() ? fp32_bytes / 2 : fp32_bytes; }

inline void gdn_pack(uint8_t* dst, const void* src, size_t fp32_bytes) {
    if (!gdn_ckpt_f16()) { std::memcpy(dst, src, fp32_bytes); return; }
    const float* s = (const float*) src;
    const size_t n = fp32_bytes / 4;
    static const bool stats = std::getenv("STRATA_METAL_CKPT_GDN_F16_STATS") != nullptr;
    if (stats) {
        static std::atomic<uint64_t> saves{0}, over{0}, tiny{0}, total{0};
        uint64_t o = 0, t = 0;
        float mx = 0;
        for (size_t i = 0; i < n; ++i) {
            const float a = std::fabs(s[i]);
            o += a > 65504.0f; t += a != 0.0f && a < 6.1e-5f; if (a > mx) mx = a;
        }
        over += o; tiny += t; total += n;
        if ((++saves & 1023) == 1 || o)
            std::fprintf(stderr, "strata metal: gdn f16 checkpoint stats: %llu layer saves, %llu values, %llu above fp16, "
                         "%llu below its normal range; this layer max |x| %.4g\n", (unsigned long long) saves.load(),
                         (unsigned long long) total.load(), (unsigned long long) over.load(), (unsigned long long) tiny.load(), (double) mx);
    }
    size_t i = 0;
#if defined(__ARM_NEON)
    for (; i + 8 <= n; i += 8) {
        const float16x8_t h = vcombine_f16(vcvt_f16_f32(vld1q_f32(s + i)), vcvt_f16_f32(vld1q_f32(s + i + 4)));
        std::memcpy(dst + i * 2, &h, 16);
    }
#endif
    for (; i < n; ++i) { const __fp16 h = (__fp16) s[i]; std::memcpy(dst + i * 2, &h, 2); }
}

inline void gdn_unpack(void* dst, const uint8_t* src, size_t fp32_bytes) {
    if (!gdn_ckpt_f16()) { std::memcpy(dst, src, fp32_bytes); return; }
    float* d = (float*) dst;
    const size_t n = fp32_bytes / 4;
    size_t i = 0;
#if defined(__ARM_NEON)
    for (; i + 8 <= n; i += 8) {
        float16x8_t h;
        std::memcpy(&h, src + i * 2, 16);
        vst1q_f32(d + i, vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(d + i + 4, vcvt_f32_f16(vget_high_f16(h)));
    }
#endif
    for (; i < n; ++i) { __fp16 h; std::memcpy(&h, src + i * 2, 2); d[i] = (float) h; }
}

}  // namespace strata::metal_engine
