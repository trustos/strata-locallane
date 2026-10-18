// metal/tests/mx8_bench.cpp - can matmul2d (the M5's matrix units) run a decode-time dense product at memory speed
// with int8 weights read straight from device memory?  Kernels: metal/kernels/mx8_bench.metal.  Shapes: 8 tokens x
// 2560 in, 10240 or 6144 weight rows (and 2560 rows x 6144 in, the GDN output projection); today's per-lane Q3_K
// kernel is 95 us (10240 rows) and 61 us (6144 rows) at 8 tokens.  Q3_K converts to int8 codes times one scale per
// 256 weights exactly, so this path loses nothing; the 4-bit formats need a scale per 32 weights (and Q4_K an
// offset per 32), which is what mx_qk / mx_qo measure.
//
//   mx8_bench            the Q3_K -> int8 conversion check (against ref::dequant too), and one correctness check
//                        per kernel (M = TM, N = 2*TN, K = 768) against a CPU double reference; mx_sk and mx_skq
//                        are also checked at K = 6144, where their split must cover all of K (at K = 768 with
//                        TK = 256 an mx_skq simdgroup gets no chunk at all, which is checked too)
//   mx8_bench bench      the timing: (N, K) = (10240, 2560), (6144, 2560), (2560, 6144), 8 real tokens (TM = 16
//                        pads A with zeros), weight copies rotated so the timing is not served from cache, median
//                        of 5 runs of 100 dispatches
//   MX8_ONLY=a,b,c       only kernels whose name contains any of these substrings
#include "mtl_rt.h"
#include "ref_quant.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct Mx8Args { int M, N, K; };

double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

// Dec<T_Q3_K> (metal/kernels/units.metal lines 258-282) ported to the CPU, bit for bit.  A block is 110 bytes:
// hmask 0..31, qs 32..95, scales 96..107, d at 108..109.  Unit u (0..7) is 32 weights: n = (u>>2)&1, j = u&3.
// Fills l[32] (the 6-bit scale index of each weight) and q[32] (the 3-bit code, 0..7) in the order the GPU
// decoder produces them.
void q3k_unit(const uint8_t* b, int u, int* l, int* q) {
    const int n = (u >> 2) & 1, j = u & 3;
    // the GPU reads qs and hmask as packed 2-byte vectors (a block is 110 bytes, so odd blocks are only 2-aligned)
    uint16_t qq[16], hm[16];
    for (int v = 0; v < 4; ++v) {
        qq[4 * v + 0] = uint16_t(b[32 + 32 * n + 8 * v + 0]) | (uint16_t(b[32 + 32 * n + 8 * v + 1]) << 8);
        qq[4 * v + 1] = uint16_t(b[32 + 32 * n + 8 * v + 2]) | (uint16_t(b[32 + 32 * n + 8 * v + 3]) << 8);
        qq[4 * v + 2] = uint16_t(b[32 + 32 * n + 8 * v + 4]) | (uint16_t(b[32 + 32 * n + 8 * v + 5]) << 8);
        qq[4 * v + 3] = uint16_t(b[32 + 32 * n + 8 * v + 6]) | (uint16_t(b[32 + 32 * n + 8 * v + 7]) << 8);
        hm[4 * v + 0] = uint16_t(b[8 * v + 0]) | (uint16_t(b[8 * v + 1]) << 8);
        hm[4 * v + 1] = uint16_t(b[8 * v + 2]) | (uint16_t(b[8 * v + 3]) << 8);
        hm[4 * v + 2] = uint16_t(b[8 * v + 4]) | (uint16_t(b[8 * v + 5]) << 8);
        hm[4 * v + 3] = uint16_t(b[8 * v + 6]) | (uint16_t(b[8 * v + 7]) << 8);
    }
    const uint8_t* s = b + 96;
    const int i1 = 8 * n + 2 * j, i2 = i1 + 1;
    const int l1 = (i1 < 8 ? s[i1] & 0xF : s[i1 - 8] >> 4) | (((s[8 + (i1 & 3)] >> (2 * (i1 >> 2))) & 3) << 4);
    const int l2 = (i2 < 8 ? s[i2] & 0xF : s[i2 - 8] >> 4) | (((s[8 + (i2 & 3)] >> (2 * (i2 >> 2))) & 3) << 4);
    for (int i = 0; i < 16; ++i) l[i] = l1;
    for (int i = 16; i < 32; ++i) l[i] = l2;
    const int hs = 4 * n + j;
    for (int w = 0; w < 8; ++w) {
        const uint16_t a = ((qq[w] >> (2 * j)) & 0x0303u) | (((hm[w] >> hs) & 0x0101u) << 2);
        q[2 * w] = a & 0xFF;
        q[2 * w + 1] = (a >> 8) & 0xFF;
        const uint16_t c = ((qq[w + 8] >> (2 * j)) & 0x0303u) | (((hm[w + 8] >> hs) & 0x0101u) << 2);
        q[16 + 2 * w] = c & 0xFF;
        q[16 + 2 * w + 1] = (c >> 8) & 0xFF;
    }
}

// One Q3_K block -> 256 int8 codes and one half scale.  weight = d*(l-32)*(q-4) = (-d) * (-(l-32)*(q-4)) = s*c,
// with c = -(l-32)*(q-4) in [-128, 124] ((l-32) in [-32,31], (q-4) in [-4,3]): the plain product reaches +128,
// which int8 cannot hold, so it is negated.
void q3k_to_int8(const uint8_t* b, int8_t* c, uint16_t* scale) {
    for (int u = 0; u < 8; ++u) {
        int l[32], q[32];
        q3k_unit(b, u, l, q);
        for (int i = 0; i < 32; ++i) c[u * 32 + i] = int8_t(-(l[i] - 32) * (q[i] - 4));
    }
    const float d = ref::f16_to_f32(uint16_t(b[108] | (b[109] << 8)));
    scale[0] = ref::f32_to_f16(-d);
}

// rows x cols of random Q3_K blocks -> int8 codes and half scales
void random_q3k(int rows, int cols, std::vector<int8_t>& codes, std::vector<uint16_t>& scales, uint64_t seed) {
    ref::Rng r(seed);
    const int blocks = cols / 256;
    std::vector<uint8_t> blk(110);
    for (int row = 0; row < rows; ++row)
        for (int bl = 0; bl < blocks; ++bl) {
            for (int i = 0; i < 108; ++i) blk[i] = uint8_t(r.next() & 0xFF);
            const float mag = 1e-3f + r.uni() * (1e-1f - 1e-3f);
            const float d = r.uni() < 0.5f ? -mag : mag;
            const uint16_t dh = ref::f32_to_f16(d);
            blk[108] = uint8_t(dh & 0xFF);
            blk[109] = uint8_t(dh >> 8);
            q3k_to_int8(blk.data(), codes.data() + size_t(row) * cols + size_t(bl) * 256,
                       scales.data() + size_t(row) * blocks + bl);
        }
}

// kind 0 = mx_full, 1 = mx_q (TK 256), 2 = mx_h16, 3 = mx_sk (K split over KS simdgroups),
// 4 = mx_qk (TK 32/64/128), 5 = mx_qo (TK 32, scale + offset + the activations' block sums),
// 6 = mx_skq (mx_sk's KS simdgroups with mx_qk/mx_qo's per-TK chunk: sg is KS, off = 1 adds the Q4_K offset term)
struct Kern { std::string name; int ta, tm, tn, sg, kind, tk, off; };

const std::vector<Kern> KS = {
    {"mx_full_half_8_32_1", 2, 8, 32, 1, 0, 0},      {"mx_full_half_8_64_1", 2, 8, 64, 1, 0, 0},
    {"mx_full_half_8_64_2", 2, 8, 64, 2, 0, 0},      {"mx_full_half_8_128_2", 2, 8, 128, 2, 0, 0},
    {"mx_full_half_8_128_4", 2, 8, 128, 4, 0, 0},    {"mx_full_half_16_32_1", 2, 16, 32, 1, 0, 0},
    {"mx_full_half_16_64_1", 2, 16, 64, 1, 0, 0},    {"mx_full_half_16_64_2", 2, 16, 64, 2, 0, 0},
    {"mx_full_half_16_128_2", 2, 16, 128, 2, 0, 0},  {"mx_full_half_16_128_4", 2, 16, 128, 4, 0, 0},
    {"mx_full_half_8_16_1", 2, 8, 16, 1, 0, 0},      {"mx_full_half_16_16_1", 2, 16, 16, 1, 0, 0},
    {"mx_full_float_8_32_1", 4, 8, 32, 1, 0, 0},     {"mx_full_float_8_64_1", 4, 8, 64, 1, 0, 0},
    {"mx_full_float_8_64_2", 4, 8, 64, 2, 0, 0},     {"mx_full_float_8_128_2", 4, 8, 128, 2, 0, 0},
    {"mx_full_float_8_128_4", 4, 8, 128, 4, 0, 0},   {"mx_full_float_16_32_1", 4, 16, 32, 1, 0, 0},
    {"mx_full_float_16_64_1", 4, 16, 64, 1, 0, 0},   {"mx_full_float_16_64_2", 4, 16, 64, 2, 0, 0},
    {"mx_full_float_16_128_2", 4, 16, 128, 2, 0, 0}, {"mx_full_float_16_128_4", 4, 16, 128, 4, 0, 0},
    {"mx_q_half_8_32_1", 2, 8, 32, 1, 1, 256},       {"mx_q_half_8_64_1", 2, 8, 64, 1, 1, 256},
    {"mx_q_half_8_64_2", 2, 8, 64, 2, 1, 256},       {"mx_q_half_8_128_2", 2, 8, 128, 2, 1, 256},
    {"mx_q_half_8_128_4", 2, 8, 128, 4, 1, 256},     {"mx_q_half_16_32_1", 2, 16, 32, 1, 1, 256},
    {"mx_q_half_16_64_1", 2, 16, 64, 1, 1, 256},     {"mx_q_half_16_64_2", 2, 16, 64, 2, 1, 256},
    {"mx_q_half_16_128_2", 2, 16, 128, 2, 1, 256},   {"mx_q_half_16_128_4", 2, 16, 128, 4, 1, 256},
    {"mx_q_float_8_32_1", 4, 8, 32, 1, 1, 256},      {"mx_q_float_8_64_1", 4, 8, 64, 1, 1, 256},
    {"mx_q_float_8_64_2", 4, 8, 64, 2, 1, 256},      {"mx_q_float_8_128_2", 4, 8, 128, 2, 1, 256},
    {"mx_q_float_8_128_4", 4, 8, 128, 4, 1, 256},    {"mx_q_float_16_32_1", 4, 16, 32, 1, 1, 256},
    {"mx_q_float_16_64_1", 4, 16, 64, 1, 1, 256},    {"mx_q_float_16_64_2", 4, 16, 64, 2, 1, 256},
    {"mx_q_float_16_128_2", 4, 16, 128, 2, 1, 256},  {"mx_q_float_16_128_4", 4, 16, 128, 4, 1, 256},
    {"mx_h16_8_32_1", 2, 8, 32, 1, 2, 0},            {"mx_h16_8_64_1", 2, 8, 64, 1, 2, 0},
    {"mx_h16_8_64_2", 2, 8, 64, 2, 2, 0},            {"mx_h16_8_128_2", 2, 8, 128, 2, 2, 0},
    {"mx_h16_8_128_4", 2, 8, 128, 4, 2, 0},          {"mx_h16_16_32_1", 2, 16, 32, 1, 2, 0},
    {"mx_h16_16_64_1", 2, 16, 64, 1, 2, 0},          {"mx_h16_16_64_2", 2, 16, 64, 2, 2, 0},
    {"mx_h16_16_128_2", 2, 16, 128, 2, 2, 0},        {"mx_h16_16_128_4", 2, 16, 128, 4, 2, 0},
    {"mx_sk_8_16_2", 2, 8, 16, 2, 3, 0},            {"mx_sk_8_16_4", 2, 8, 16, 4, 3, 0},
    {"mx_sk_8_32_2", 2, 8, 32, 2, 3, 0},            {"mx_sk_8_32_4", 2, 8, 32, 4, 3, 0},
    {"mx_sk_16_16_2", 2, 16, 16, 2, 3, 0},          {"mx_sk_16_16_4", 2, 16, 16, 4, 3, 0},
    {"mx_sk_16_32_2", 2, 16, 32, 2, 3, 0},          {"mx_sk_16_32_4", 2, 16, 32, 4, 3, 0},
    {"mx_qk_8_32_1_k32", 2, 8, 32, 1, 4, 32},       {"mx_qk_8_32_1_k64", 2, 8, 32, 1, 4, 64},
    {"mx_qk_8_32_1_k128", 2, 8, 32, 1, 4, 128},     {"mx_qk_16_32_1_k32", 2, 16, 32, 1, 4, 32},
    {"mx_qk_16_32_1_k64", 2, 16, 32, 1, 4, 64},     {"mx_qk_16_32_1_k128", 2, 16, 32, 1, 4, 128},
    {"mx_qk_16_64_2_k32", 2, 16, 64, 2, 4, 32},     {"mx_qk_16_64_2_k64", 2, 16, 64, 2, 4, 64},
    {"mx_qk_16_64_2_k128", 2, 16, 64, 2, 4, 128},   {"mx_qo_8_32_1", 2, 8, 32, 1, 5, 32, 1},
    {"mx_qo_16_32_1", 2, 16, 32, 1, 5, 32, 1},      {"mx_qo_16_64_2", 2, 16, 64, 2, 5, 32, 1},
    {"mx_skq_16_16_4_k256", 2, 16, 16, 4, 6, 256, 0}, {"mx_skq_16_16_4_k32", 2, 16, 16, 4, 6, 32, 0},
    {"mx_skq_16_16_4_k32o", 2, 16, 16, 4, 6, 32, 1},  {"mx_skq_16_32_4_k256", 2, 16, 32, 4, 6, 256, 0},
    {"mx_skq_16_32_4_k32", 2, 16, 32, 4, 6, 32, 0},   {"mx_skq_16_32_4_k32o", 2, 16, 32, 4, 6, 32, 1},
    {"mx_skq_16_16_2_k256", 2, 16, 16, 2, 6, 256, 0}, {"mx_skq_16_16_2_k32", 2, 16, 16, 2, 6, 32, 0},
    {"mx_skq_16_16_2_k32o", 2, 16, 16, 2, 6, 32, 1},  {"mx_skq_8_16_4_k256", 2, 8, 16, 4, 6, 256, 0},
    {"mx_skq_8_16_4_k32", 2, 8, 16, 4, 6, 32, 0},     {"mx_skq_8_16_4_k32o", 2, 8, 16, 4, 6, 32, 1},
    {"mx_skq_16_32_4_k64", 2, 16, 32, 4, 6, 64, 0},   {"mx_skqf_16_32_4_k256", 4, 16, 32, 4, 6, 256, 0},
    {"mx_skqf_16_32_4_k32", 4, 16, 32, 4, 6, 32, 0},  {"mx_skqf_16_32_4_k32o", 4, 16, 32, 4, 6, 32, 1},
};

// the conversion check: over random blocks, is float(s) * float(c) exactly float(d) * (l-32) * (q-4)?
void conversion_check() {
    ref::Rng r(7);
    long long n = 0, bad = 0, xbad = 0;
    std::vector<uint8_t> blk(110);
    std::vector<int8_t> codes(256);
    std::vector<uint16_t> sc(1);
    std::vector<float> mine(256), ggml(256);
    for (int t = 0; t < 4000; ++t) {
        for (int i = 0; i < 108; ++i) blk[i] = uint8_t(r.next() & 0xFF);
        const float mag = 1e-3f + r.uni() * (1e-1f - 1e-3f);
        const uint16_t dh = ref::f32_to_f16(r.uni() < 0.5f ? -mag : mag);
        blk[108] = uint8_t(dh & 0xFF);
        blk[109] = uint8_t(dh >> 8);
        // d is the half stored in the block, so every product below is exact in float
        const float d = ref::f16_to_f32(dh);
        q3k_to_int8(blk.data(), codes.data(), sc.data());
        const float s = ref::f16_to_f32(sc[0]);
        for (int u = 0; u < 8; ++u) {
            int l[32], q[32];
            q3k_unit(blk.data(), u, l, q);
            for (int i = 0; i < 32; ++i) {
                mine[u * 32 + i] = d * float(l[i] - 32) * float(q[i] - 4);
            }
        }
        for (int i = 0; i < 256; ++i) { ++n; if (s * float(codes[i]) != mine[i]) ++bad; }
        // cross-check the port against the repository's CPU Q3_K dequantizer (metal/src/ref_quant.cpp)
        ref::dequant(ref::Q3_K, blk.data(), ggml.data(), 256);
        for (int i = 0; i < 256; ++i) if (ggml[i] != mine[i]) ++xbad;
    }
    std::printf("q3k->int8 exact: %lld weights, %lld mismatches\n", n, bad);
    std::printf("q3k port vs ref::dequant(Q3_K) (metal/src/ref_quant.cpp): %lld weights, %lld mismatches\n", n, xbad);
}

// one kernel, one shape: run it and compare against the CPU double reference that follows the kernel's formula
void check_one(mtl::Context& cx, int lib, const Kern& k, int K) {
    const int M = k.tm, N = 2 * k.tn;
    // A and B each get their own buffer per operand type: a float view and a half view of one buffer overlap,
    // so the reference must read the exact bytes the kernel reads, from the buffer the kernel reads.
    mtl::Buffer Af = cx.alloc(size_t(16) * K * 4), Ah = cx.alloc(size_t(16) * K * 2),
               B8 = cx.alloc(size_t(N) * K), Bh = cx.alloc(size_t(N) * K * 2),
               S = cx.alloc(size_t(N) * (K / 32) * 2), O = cx.alloc(size_t(N) * (K / 32) * 2),
               X = cx.alloc(size_t(16) * (K / 32) * 4), C = cx.alloc(size_t(16) * N * 4);
    ref::Rng r(11 + uint64_t(K));
    std::vector<float> Afv(size_t(16) * K);
    std::vector<uint16_t> Ahv(size_t(16) * K);   // the half bit patterns, as the kernel reads them
    std::vector<int8_t> B8v(size_t(N) * K);
    std::vector<uint16_t> Bhv(size_t(N) * K), Sv(size_t(N) * (K / 32)), Ov(size_t(N) * (K / 32));
    for (size_t i = 0; i < Afv.size(); ++i) {
        const float v = r.sym();
        Afv[i] = v;
        Ahv[i] = ref::f32_to_f16(v);
    }
    for (size_t i = 0; i < B8v.size(); ++i) {
        const int8_t c = int8_t((r.next() % 200) - 100);
        B8v[i] = c;
        Bhv[i] = ref::f32_to_f16(float(c));
    }
    for (size_t i = 0; i < Sv.size(); ++i) {
        const float mag = 1e-3f + r.uni() * (1e-1f - 1e-3f);
        Sv[i] = ref::f32_to_f16(r.uni() < 0.5f ? -mag : mag);
    }
    for (size_t i = 0; i < Ov.size(); ++i) {
        const float mag = 1e-3f + r.uni() * (1e-1f - 1e-3f);
        Ov[i] = ref::f32_to_f16(r.uni() < 0.5f ? -mag : mag);
    }
    // X[m * (K/32) + b] = the sum of A's half values over block b (the host side of mx_qo)
    std::vector<float> Xv(size_t(16) * (K / 32), 0.0f);
    for (int m = 0; m < 16; ++m)
        for (int b = 0; b < K / 32; ++b) {
            double s = 0;
            for (int q = 0; q < 32; ++q) s += ref::f16_to_f32(Ahv[size_t(m) * K + b * 32 + q]);
            Xv[size_t(m) * (K / 32) + b] = float(s);
        }
    std::memcpy(Af.ptr, Afv.data(), Afv.size() * 4);
    std::memcpy(Ah.ptr, Ahv.data(), Ahv.size() * 2);
    std::memcpy(B8.ptr, B8v.data(), B8v.size());
    std::memcpy(Bh.ptr, Bhv.data(), Bhv.size() * 2);
    std::memcpy(S.ptr, Sv.data(), Sv.size() * 2);
    std::memcpy(O.ptr, Ov.data(), Ov.size() * 2);
    std::memcpy(X.ptr, Xv.data(), Xv.size() * 4);

    mtl::Pipeline p = cx.pipeline(lib, k.name);
    Mx8Args a{M, N, K};
    mtl::Dispatch d;
    d.p = &p;
    const mtl::Buffer& A = (k.ta == 4) ? Af : Ah;
    const mtl::Buffer& B = (k.kind == 2) ? Bh : B8;
    if (k.kind == 1 || k.kind == 4)
        d.args = {mtl::Arg::B(A), mtl::Arg::B(B), mtl::Arg::B(S), mtl::Arg::B(C), mtl::Arg::V(a)};
    else if (k.kind == 5 || k.kind == 6)
        d.args = {mtl::Arg::B(A), mtl::Arg::B(B), mtl::Arg::B(S), mtl::Arg::B(O), mtl::Arg::B(X),
                  mtl::Arg::B(C), mtl::Arg::V(a)};
    else
        d.args = {mtl::Arg::B(A), mtl::Arg::B(B), mtl::Arg::B(C), mtl::Arg::V(a)};
    d.grid[0] = N / k.tn;
    d.grid[1] = M / k.tm;
    d.tg[0] = 32 * k.sg;
    cx.run({d});
    double se = 0, sr = 0;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double refv = 0;
            if (k.kind == 2) {
                for (int q = 0; q < K; ++q)
                    refv += double(ref::f16_to_f32(Bhv[size_t(n) * K + q])) *
                            double(ref::f16_to_f32(Ahv[size_t(m) * K + q]));
            } else if (k.kind == 3) {
                for (int q = 0; q < K; ++q)
                    refv += double(ref::f16_to_f32(Ahv[size_t(m) * K + q])) * double(B8v[size_t(n) * K + q]);
            } else if (k.kind == 5 || k.kind == 6) {
                const int TK = k.tk;
                for (int b = 0; b < K / TK; ++b) {
                    double acc = 0;
                    for (int q = 0; q < TK; ++q)
                        acc += (k.ta == 4 ? double(Afv[size_t(m) * K + b * TK + q])
                                          : double(ref::f16_to_f32(Ahv[size_t(m) * K + b * TK + q]))) *
                               double(B8v[size_t(n) * K + b * TK + q]);
                    refv += double(ref::f16_to_f32(Sv[size_t(n) * (K / TK) + b])) * acc;
                    if (k.off)
                        refv -= double(ref::f16_to_f32(Ov[size_t(n) * (K / TK) + b])) *
                                double(Xv[size_t(m) * (K / TK) + b]);
                }
            } else if (k.kind == 0) {
                for (int q = 0; q < K; ++q)
                    refv += (k.ta == 4 ? double(Afv[size_t(m) * K + q])
                                       : double(ref::f16_to_f32(Ahv[size_t(m) * K + q]))) *
                            double(B8v[size_t(n) * K + q]);
            } else {
                const int TK = k.tk;
                for (int kc = 0; kc < K / TK; ++kc) {
                    double acc = 0;
                    for (int q = 0; q < TK; ++q)
                        acc += (k.ta == 4 ? double(Afv[size_t(m) * K + kc * TK + q])
                                          : double(ref::f16_to_f32(Ahv[size_t(m) * K + kc * TK + q]))) *
                               double(B8v[size_t(n) * K + kc * TK + q]);
                    refv += double(ref::f16_to_f32(Sv[size_t(n) * (K / TK) + kc])) * acc;
                }
            }
            const double e = C.as<float>()[m * N + n] - refv;
            se += e * e;
            sr += refv * refv;
        }
    const double rel = std::sqrt(se / sr);
    std::printf("%-24s %dx%d check rel L2 %.2e%s\n", k.name.c_str(), N, K, rel, rel > 1e-3 ? "  <-- BUG" : "");
    for (mtl::Buffer* x : {&Af, &Ah, &B8, &Bh, &S, &O, &X, &C}) cx.free(*x);
}

void correctness(mtl::Context& cx, int lib, const Kern& k) {
    check_one(cx, lib, k, 768);
    if (k.kind == 3 || k.kind == 6) check_one(cx, lib, k, 6144);   // mx_sk / mx_skq: the split must cover all of K
}

bool matches(const std::string& only, const std::string& name) {
    if (only.empty()) return true;
    size_t i = 0;
    while (i <= only.size()) {
        size_t c = only.find(',', i);
        std::string sub = only.substr(i, c == std::string::npos ? std::string::npos : c - i);
        if (!sub.empty() && name.find(sub) != std::string::npos) return true;
        if (c == std::string::npos) break;
        i = c + 1;
    }
    return false;
}

void timing(mtl::Context& cx, int lib, const std::string& only) {
    for (const std::pair<int, int> shape : {std::pair<int, int>{10240, 2560},
                                           std::pair<int, int>{6144, 2560},
                                           std::pair<int, int>{2560, 6144}}) {
        const int N = shape.first, K = shape.second;
        std::vector<int8_t> codes(size_t(N) * K);
        std::vector<uint16_t> s256(size_t(N) * (K / 256));
        random_q3k(N, K, codes, s256, 17 + uint64_t(N));
        // scales per 32 / 64 / 128 and the offsets per 32 for the 4-bit shapes: random halves
        std::vector<uint16_t> s32(size_t(N) * (K / 32), 0), s64(size_t(N) * (K / 64), 0),
            s128(size_t(N) * (K / 128), 0), o32(size_t(N) * (K / 32), 0);
        ref::Rng rs(101 + uint64_t(N) * 7 + uint64_t(K));
        for (auto* v : {&s32, &s64, &s128, &o32})
            for (uint16_t& x : *v) {
                const float mag = 1e-3f + rs.uni() * (1e-1f - 1e-3f);
                x = ref::f32_to_f16(rs.uni() < 0.5f ? -mag : mag);
            }
        std::vector<uint16_t> hweights(size_t(N) * K);
        for (size_t i = 0; i < hweights.size(); ++i) hweights[i] = ref::f32_to_f16(float(codes[i]));
        const size_t cbytes = size_t(N) * K, hbytes = cbytes * 2;
        const size_t s256b = size_t(N) * (K / 256) * 2, s32b = size_t(N) * (K / 32) * 2,
                   s64b = size_t(N) * (K / 64) * 2, s128b = size_t(N) * (K / 128) * 2;
        // the weight copies, made once per shape and shared by the kernels: enough that one pass touches >= 256 MB,
        // so the timing is not served from cache (int8 codes with their scales; half weights for mx_h16)
        const int c8 = int((256ull << 20) / (cbytes + s32b + s32b)) + 1, c16 = int((256ull << 20) / hbytes) + 1;
        std::vector<mtl::Buffer> B8s, S256s, S32s, S64s, S128s, O32s, B16s;
        for (int i = 0; i < c8; ++i) {
            B8s.push_back(cx.alloc(cbytes));
            std::memcpy(B8s.back().ptr, codes.data(), cbytes);
            S256s.push_back(cx.alloc(s256b));
            std::memcpy(S256s.back().ptr, s256.data(), s256b);
            S32s.push_back(cx.alloc(s32b));
            std::memcpy(S32s.back().ptr, s32.data(), s32b);
            S64s.push_back(cx.alloc(s64b));
            std::memcpy(S64s.back().ptr, s64.data(), s64b);
            S128s.push_back(cx.alloc(s128b));
            std::memcpy(S128s.back().ptr, s128.data(), s128b);
            O32s.push_back(cx.alloc(s32b));
            std::memcpy(O32s.back().ptr, o32.data(), s32b);
        }
        for (int i = 0; i < c16; ++i) {
            B16s.push_back(cx.alloc(hbytes));
            std::memcpy(B16s.back().ptr, hweights.data(), hbytes);
        }
        // 8 real tokens, then zero rows up to 16 (a TM = 16 kernel reads 16 rows; its time is still the 8-token time)
        mtl::Buffer Af = cx.alloc(size_t(16) * K * 4), Ah = cx.alloc(size_t(16) * K * 2),
                   C = cx.alloc(size_t(16) * N * 4), X = cx.alloc(size_t(16) * (K / 32) * 4);
        ref::Rng rr(23);
        for (int i = 0; i < 8 * K; ++i) {
            const float v = rr.sym();
            Af.as<float>()[i] = v;
            Ah.as<uint16_t>()[i] = ref::f32_to_f16(v);
        }
        for (int m = 0; m < 16; ++m)
            for (int b = 0; b < K / 32; ++b) {
                float s = 0;
                for (int q = 0; q < 32; ++q) s += ref::f16_to_f32(Ah.as<uint16_t>()[size_t(m) * K + b * 32 + q]);
                X.as<float>()[size_t(m) * (K / 32) + b] = s;
            }
        for (const Kern& k : KS) {
            if (!matches(only, k.name)) continue;
            mtl::Pipeline p = cx.pipeline(lib, k.name);
            const int M = k.tm;
            const mtl::Buffer& A = (k.ta == 4) ? Af : Ah;
            Mx8Args a{M, N, K};
            std::vector<mtl::Dispatch> ds;
            for (int i = 0; i < 100; ++i) {
                mtl::Dispatch d;
                d.p = &p;
                if (k.kind == 1)
                    d.args = {mtl::Arg::B(A), mtl::Arg::B(B8s[i % c8]), mtl::Arg::B(S256s[i % c8]), mtl::Arg::B(C),
                              mtl::Arg::V(a)};
                else if (k.kind == 4)
                    d.args = {mtl::Arg::B(A), mtl::Arg::B(B8s[i % c8]),
                              mtl::Arg::B((k.tk == 32 ? S32s : k.tk == 64 ? S64s : S128s)[i % c8]), mtl::Arg::B(C),
                              mtl::Arg::V(a)};
                else if (k.kind == 5)
                    d.args = {mtl::Arg::B(A), mtl::Arg::B(B8s[i % c8]), mtl::Arg::B(S32s[i % c8]),
                              mtl::Arg::B(O32s[i % c8]), mtl::Arg::B(X), mtl::Arg::B(C), mtl::Arg::V(a)};
                else if (k.kind == 6)
                    d.args = {mtl::Arg::B(A), mtl::Arg::B(B8s[i % c8]),
                              mtl::Arg::B((k.tk == 32 ? S32s : k.tk == 64 ? S64s : S256s)[i % c8]),
                              mtl::Arg::B(O32s[i % c8]), mtl::Arg::B(X), mtl::Arg::B(C), mtl::Arg::V(a)};
                else
                    d.args = {mtl::Arg::B(A), mtl::Arg::B(k.kind == 2 ? B16s[i % c16] : B8s[i % c8]), mtl::Arg::B(C),
                              mtl::Arg::V(a)};
                d.grid[0] = N / k.tn;
                d.grid[1] = M / k.tm;
                d.tg[0] = 32 * k.sg;
                ds.push_back(d);
            }
            cx.warm(ds, 0.1);
            std::vector<double> t;
            for (int i = 0; i < 5; ++i) t.push_back(cx.run(ds) / ds.size());
            const double m = median(t);
            const double bytes = double(k.kind == 2 ? hbytes
                                                    : k.kind == 5 ? cbytes + s32b + s32b
                                                    : k.kind == 4 ? cbytes + (k.tk == 32 ? s32b : k.tk == 64 ? s64b : s128b)
                                                    : k.kind == 6 ? cbytes + (k.tk == 32 ? s32b : k.tk == 64 ? s64b : s256b) + (k.off ? s32b : 0)
                                                    : k.kind == 1 ? cbytes + s256b : cbytes);
            std::printf("bench %-24s %dx%d 8 tok: %.2f us, %.2f GB/s\n", k.name.c_str(), N, K, m * 1e6, bytes / m / 1e9);
            std::fflush(stdout);
        }
        for (auto* v : {&B8s, &S256s, &S32s, &S64s, &S128s, &O32s, &B16s})
            for (mtl::Buffer& b : *v) cx.free(b);
        for (mtl::Buffer* x : {&Af, &Ah, &C, &X}) cx.free(*x);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "bench";
    const std::string only = getenv("MX8_ONLY") ? getenv("MX8_ONLY") : "";
    mtl::Context cx;
    std::printf("device %s, metal4 %d\n", cx.device_name().c_str(), cx.supports_metal4());
    const int lib = cx.compile({"mx8_bench.metal"}, "#define NO_GGML_COMMON 1\n");
    conversion_check();
    for (const Kern& k : KS) {
        if (!matches(only, k.name)) continue;
        correctness(cx, lib, k);
    }
    if (bench) timing(cx, lib, only);
    return 0;
}
