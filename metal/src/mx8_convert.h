// metal/src/mx8_convert.h - the int8 (MX8) form of a dense tensor: header-only, so the engine and the parity tests
// share one port (docs/METAL_WRITE_SPEC.md, "The int8 path (STRATA_METAL_MX8)").
//
// Every weight becomes code * scale (minus an offset), with the products in float equal to ref::dequant's, bit for
// bit.  A row of n_in weights is n_in / QK blocks; the code array is [n_out][n_in] int8, the scale arrays are
// row-major in the format's own widths:
//
//   format   code (int8)              scale                                   offset
//   Q3_K     -(sc-32)(q-4)           -d per 256 (half)                       -
//   Q2_0     c - 1                   d per 64 (half)                         -
//   IQ4_XS   kvalue                  d per 256 (half) x (ls-32) per 32 (int8)  -
//   Q4_K     q                       d per 256 (half) x sc per 32 (uint8)     dmin per 256 (half) x m per 32 (uint8)
//   Q5_K     q (with the high bit)   ditto                                     ditto
//   Q6_K     q - 32                  d per 256 (half) x sc per 16 (int8)      -
//
// The d x sub-scale products are 17 bits: exact in float, not in half, so the kernel forms them in float from the
// two parts.  Q3_K's code is negated because (sc-32) in [-32,31] times (q-4) in [-4,3] reaches +128, which int8
// cannot hold; its scale is -d.  Q6_K is the other way round: its code q-32 fits int8 on its own, but the sub-scale
// is per 16 weights (every other format's is per 32), so the kernel's chunk for it is 16 and its d x sc product is
// still 17 bits.
//
// The engine calls mx8_supported / mx8_sizes at load, then mx8_convert_row over row ranges on up to 16 threads,
// into one 256-byte-aligned buffer.
#pragma once

#include <cstddef>
#include <cstdint>

#include "ref_quant.h"

namespace mx8 {

// the formats this path can take
inline bool mx8_supported(int t) {
    return t == ref::Q3_K || t == ref::Q2_0 || t == ref::IQ4_XS || t == ref::Q4_K || t == ref::Q5_K || t == ref::Q6_K;
}

// the block the kernel runs one matmul2d over (its TK)
inline int mx8_chunk(int t) {
    switch (t) {
        case ref::Q3_K: return 256;
        case ref::Q2_0: return 64;
        case ref::Q6_K: return 16;   // its sub-scale is per 16
        default: return 32;          // IQ4_XS, Q4_K, Q5_K
    }
}

// the block the format's own d lives in (Q2_0: 64, the K-quants and IQ4_XS: 256)
inline int mx8_d_block(int t) { return t == ref::Q2_0 ? 64 : 256; }

// the block the format's per-block sub-scale lives in (Q6_K: 16, the others: 32)
inline int mx8_sub_block(int t) { return t == ref::Q6_K ? 16 : 32; }

struct Sizes {
    size_t codes;   // n_out * n_in int8
    size_t s256;    // n_out * (n_in / dblock) half
    size_t dmin;    // n_out * (n_in / 256) half   (Q4_K, Q5_K)
    size_t sub;     // n_out * (n_in / sub_block) bytes: IQ4_XS's (ls-32) and Q6_K's sc int8, Q4_K/Q5_K's sc uint8
    size_t off;     // n_out * (n_in / 32) bytes: Q4_K/Q5_K's m uint8
    int chunk;      // the kernel's TK
    int dblock;     // the format's own d block
};

inline Sizes mx8_sizes(int t, int n_out, int n_in) {
    Sizes z{};
    z.chunk = mx8_chunk(t);
    z.dblock = mx8_d_block(t);
    z.codes = (size_t)n_out * (size_t)n_in;
    z.s256 = (size_t)n_out * ((size_t)n_in / (size_t)z.dblock) * 2;
    if (t == ref::IQ4_XS || t == ref::Q4_K || t == ref::Q5_K || t == ref::Q6_K) {
        z.sub = (size_t)n_out * ((size_t)n_in / (size_t)mx8_sub_block(t));
        if (t == ref::Q4_K || t == ref::Q5_K) {
            z.dmin = (size_t)n_out * ((size_t)n_in / 256) * 2;
            z.off = z.sub;
        }
    }
    return z;
}

// The arrays inside one buffer, each start 256-byte aligned.  The engine and the tests build the same layout.
struct Arrays {
    int8_t* codes;
    uint16_t* s256;   // half bit patterns: the format's own d (negated for Q3_K)
    uint16_t* dmin;   // Q4_K / Q5_K dmin
    int8_t* sub;      // IQ4_XS (ls-32), Q4_K/Q5_K sc
    uint8_t* m;       // Q4_K/Q5_K m
};

inline size_t mx8_align(size_t x) { return (x + 255) & ~(size_t)255; }

inline Arrays mx8_layout(uint8_t* buf, int t, int n_out, int n_in) {
    Sizes z = mx8_sizes(t, n_out, n_in);
    Arrays a;
    a.codes = (int8_t*)buf;
    a.dmin = nullptr;
    size_t o = mx8_align(z.codes);
    a.s256 = (uint16_t*)(buf + o);
    o = mx8_align(o + z.s256);
    a.dmin = z.dmin ? (uint16_t*)(buf + o) : nullptr;
    o = mx8_align(o + z.dmin);
    a.sub = z.sub ? (int8_t*)(buf + o) : nullptr;
    o = mx8_align(o + z.sub);
    a.m = z.off ? (uint8_t*)(buf + o) : nullptr;
    return a;
}

inline size_t mx8_bytes(int t, int n_out, int n_in) {
    Sizes z = mx8_sizes(t, n_out, n_in);
    size_t o = mx8_align(z.codes) + z.s256;
    o = mx8_align(o + z.dmin);
    o = mx8_align(o + z.sub);
    o = mx8_align(o + z.off);
    return o;
}

static inline uint16_t rd16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }

// ggml's kvalues_iq4nl (third_party/ggml/ggml-common.h), for IQ4_XS
static const int8_t kq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// ggml's get_scale_min_k4 (metal/src/ref_quant.cpp), for Q4_K / Q5_K's per-32 sc and m
static inline void scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

// One Q3_K block (110 bytes) -> 256 int8 codes and one half scale, in the same order and with the same arithmetic as
// ref::deq_block(Q3_K): hmask 0..31, qs 32..95, the six 6-bit scale words 96..107, d at 108..109.
static inline void q3k_block(const uint8_t* b, int8_t* c, uint16_t* scale) {
    const uint8_t* hm = b;
    const uint8_t* q = b + 32;
    const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
    uint32_t aux[4] = {0, 0, 0, 0};
    // ref::deq_block reads 12 bytes at b+96 into aux[4]: aux[0] = b[96..99], aux[1] = b[100..103],
    // aux[2] = b[104..107], aux[3] stays 0
    aux[0] = (uint32_t)b[96] | ((uint32_t)b[97] << 8) | ((uint32_t)b[98] << 16) | ((uint32_t)b[99] << 24);
    aux[1] = (uint32_t)b[100] | ((uint32_t)b[101] << 8) | ((uint32_t)b[102] << 16) | ((uint32_t)b[103] << 24);
    aux[2] = (uint32_t)b[104] | ((uint32_t)b[105] << 8) | ((uint32_t)b[106] << 16) | ((uint32_t)b[107] << 24);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const int8_t* scales = (const int8_t*)aux;
    int is = 0;
    uint8_t m = 1;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            // ref writes 32 weights per j: 16 from q[l], then 16 from q[l + 16]
            const int l1 = scales[is++] - 32;
            for (int l = 0; l < 16; ++l)
                c[n + 32 * j + l] = (int8_t)(-l1 * ((int8_t)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4)));
            const int l2 = scales[is++] - 32;
            for (int l = 0; l < 16; ++l)
                c[n + 32 * j + 16 + l] =
                    (int8_t)(-l2 * ((int8_t)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4)));
            shift += 2;
            m <<= 1;
        }
        q += 32;
    }
    scale[0] = ref::f32_to_f16(-ref::f16_to_f32(rd16(b + 108)));
}

// One Q6_K block (210 bytes) -> 256 int8 codes (q - 32) and 16 int8 sub-scales, in the same order as
// ref::deq_block(Q6_K): ql 0..127, qh 128..191, the sixteen int8 scales at 192..207, d at 208..209.  Weight j of the
// block takes sc[j / 16] (ref's is = l / 16 with y[l], y[l+32], y[l+64], y[l+96] and sc += 8 per 128).
static inline void q6k_block(const uint8_t* b, int8_t* c, int8_t* sub, uint16_t* scale) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = (const int8_t*)(b + 192);
    for (int j = 0; j < 16; ++j) sub[j] = sc[j];
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            c[n + l] = (int8_t)(((ql[l] & 15) | (((qh[l] >> 0) & 3) << 4)) - 32);
            c[n + l + 32] = (int8_t)(((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32);
            c[n + l + 64] = (int8_t)(((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
            c[n + l + 96] = (int8_t)(((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
        }
        ql += 64;
        qh += 32;
    }
    scale[0] = rd16(b + 208);
}

// rows [r0, r1) of one tensor: the raw GGUF rows -> codes and scales.  row_bytes = ref::row_bytes(t, n_in).
inline void mx8_convert_row(int t, const uint8_t* src, size_t row_bytes, Arrays a, int r0, int r1, int n_in) {
    if (t == ref::Q3_K) {
        const int nb = n_in / 256;
        for (int r = r0; r < r1; ++r)
            for (int b = 0; b < nb; ++b)
                q3k_block(src + (size_t)r * row_bytes + (size_t)b * 110,
                          a.codes + (size_t)r * n_in + (size_t)b * 256, a.s256 + (size_t)r * nb + b);
        return;
    }
    if (t == ref::Q2_0) {
        const int nb = n_in / 64;
        for (int r = r0; r < r1; ++r) {
            const uint8_t* row = src + (size_t)r * row_bytes;
            int8_t* c = a.codes + (size_t)r * n_in;
            for (int b = 0; b < nb; ++b) {
                a.s256[(size_t)r * nb + b] = rd16(row + b * 18);
                const uint8_t* qs = row + b * 18 + 2;
                for (int j = 0; j < 64; ++j)
                    c[b * 64 + j] = (int8_t)(((qs[j / 4] >> ((j % 4) * 2)) & 3) - 1);
            }
        }
        return;
    }
    if (t == ref::IQ4_XS) {
        const int nb = n_in / 256, n32 = n_in / 32;
        for (int r = r0; r < r1; ++r) {
            const uint8_t* row = src + (size_t)r * row_bytes;
            int8_t* c = a.codes + (size_t)r * n_in;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + b * 136;
                a.s256[(size_t)r * nb + b] = rd16(blk);
                const uint16_t sh = rd16(blk + 2);
                const uint8_t* sl = blk + 4;
                const uint8_t* qs = blk + 8;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
                    a.sub[(size_t)r * n32 + b * 8 + ib] = (int8_t)(ls - 32);
                    for (int j = 0; j < 16; ++j) {
                        c[b * 256 + ib * 32 + j] = kq4nl[qs[j] & 15];
                        c[b * 256 + ib * 32 + 16 + j] = kq4nl[qs[j] >> 4];
                    }
                    qs += 16;
                }
            }
        }
        return;
    }
    if (t == ref::Q6_K) {
        const int nb = n_in / 256, n16 = n_in / 16;
        for (int r = r0; r < r1; ++r) {
            const uint8_t* row = src + (size_t)r * row_bytes;
            for (int b = 0; b < nb; ++b)
                q6k_block(row + (size_t)b * 210,
                          a.codes + (size_t)r * n_in + (size_t)b * 256,
                          a.sub + (size_t)r * n16 + (size_t)b * 16,
                          a.s256 + (size_t)r * nb + b);
        }
        return;
    }
    // Q4_K / Q5_K: 144- / 176-byte blocks of 256 weights, a scale and an offset per 32
    const int nb = n_in / 256, n32 = n_in / 32;
    const bool q5 = (t == ref::Q5_K);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = src + (size_t)r * row_bytes;
        int8_t* c = a.codes + (size_t)r * n_in;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * (q5 ? 176 : 144);
            a.s256[(size_t)r * nb + b] = rd16(blk);
            a.dmin[(size_t)r * nb + b] = rd16(blk + 2);
            const uint8_t* sc = blk + 4;
            // Q4_K keeps its 256 nibbles in bytes 16..47; Q5_K splits them into low nibbles at 48..111 and the
            // high bit in bytes 16..31
            const uint8_t* qh = blk + 16;
            const uint8_t* ql = q5 ? (blk + 48) : (blk + 16);
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                scale_min_k4(is, sc, s1, m1);
                scale_min_k4(is + 1, sc, s2, m2);
                a.sub[(size_t)r * n32 + b * 8 + j / 32] = (int8_t)s1;
                a.sub[(size_t)r * n32 + b * 8 + j / 32 + 1] = (int8_t)s2;
                a.m[(size_t)r * n32 + b * 8 + j / 32] = m1;
                a.m[(size_t)r * n32 + b * 8 + j / 32 + 1] = m2;
                for (int l = 0; l < 32; ++l) {
                    if (q5) {
                        c[b * 256 + j + l] = (int8_t)((ql[l] & 15) + ((qh[l] & u1) ? 16 : 0));
                        c[b * 256 + j + 32 + l] = (int8_t)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0));
                    } else {
                        c[b * 256 + j + l] = (int8_t)(ql[l] & 15);
                        c[b * 256 + j + 32 + l] = (int8_t)(ql[l] >> 4);
                    }
                }
                ql += 32;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    }
}

}  // namespace mx8
