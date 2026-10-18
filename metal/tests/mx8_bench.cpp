// metal/tests/mx8_bench.cpp - can matmul2d (the M5's matrix units) run a decode-time dense product at memory speed
// with int8 weights read straight from device memory?  Kernels: metal/kernels/mx8_bench.metal.  Shapes: 8 tokens x
// 2560 in, 10240 or 6144 weight rows; today's per-lane Q3_K kernel is 95 us (10240 rows) and 61 us (6144 rows) at
// 8 tokens.  Q3_K converts to int8 codes times one scale per 256 weights exactly, so this path loses nothing.
//
//   mx8_bench            the Q3_K -> int8 conversion check (against ref::dequant too), and one correctness check
//                        per kernel (M = TM, N = 2*TN, K = 768) against a CPU double reference
//   mx8_bench bench      the timing: K = 2560, N = 10240 and 6144, 8 real tokens (TM = 16 pads A with zeros),
//                        weight copies rotated so the timing is not served from cache, median of 5 runs of 100
//                        dispatches
//   MX8_ONLY=<substring> only kernels whose name contains it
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

struct Kern { std::string name; int ta, tm, tn, sg, kind; };  // kind 0 = mx_full, 1 = mx_q, 2 = mx_h16

const std::vector<Kern> KS = {
    {"mx_full_half_8_32_1", 2, 8, 32, 1, 0},     {"mx_full_half_8_64_1", 2, 8, 64, 1, 0},
    {"mx_full_half_8_64_2", 2, 8, 64, 2, 0},     {"mx_full_half_8_128_2", 2, 8, 128, 2, 0},
    {"mx_full_half_8_128_4", 2, 8, 128, 4, 0},   {"mx_full_half_16_32_1", 2, 16, 32, 1, 0},
    {"mx_full_half_16_64_1", 2, 16, 64, 1, 0},   {"mx_full_half_16_64_2", 2, 16, 64, 2, 0},
    {"mx_full_half_16_128_2", 2, 16, 128, 2, 0}, {"mx_full_half_16_128_4", 2, 16, 128, 4, 0},
    {"mx_full_float_8_32_1", 4, 8, 32, 1, 0},    {"mx_full_float_8_64_1", 4, 8, 64, 1, 0},
    {"mx_full_float_8_64_2", 4, 8, 64, 2, 0},    {"mx_full_float_8_128_2", 4, 8, 128, 2, 0},
    {"mx_full_float_8_128_4", 4, 8, 128, 4, 0},  {"mx_full_float_16_32_1", 4, 16, 32, 1, 0},
    {"mx_full_float_16_64_1", 4, 16, 64, 1, 0},  {"mx_full_float_16_64_2", 4, 16, 64, 2, 0},
    {"mx_full_float_16_128_2", 4, 16, 128, 2, 0}, {"mx_full_float_16_128_4", 4, 16, 128, 4, 0},
    {"mx_q_half_8_32_1", 2, 8, 32, 1, 1},        {"mx_q_half_8_64_1", 2, 8, 64, 1, 1},
    {"mx_q_half_8_64_2", 2, 8, 64, 2, 1},        {"mx_q_half_8_128_2", 2, 8, 128, 2, 1},
    {"mx_q_half_8_128_4", 2, 8, 128, 4, 1},      {"mx_q_half_16_32_1", 2, 16, 32, 1, 1},
    {"mx_q_half_16_64_1", 2, 16, 64, 1, 1},      {"mx_q_half_16_64_2", 2, 16, 64, 2, 1},
    {"mx_q_half_16_128_2", 2, 16, 128, 2, 1},    {"mx_q_half_16_128_4", 2, 16, 128, 4, 1},
    {"mx_q_float_8_32_1", 4, 8, 32, 1, 1},       {"mx_q_float_8_64_1", 4, 8, 64, 1, 1},
    {"mx_q_float_8_64_2", 4, 8, 64, 2, 1},       {"mx_q_float_8_128_2", 4, 8, 128, 2, 1},
    {"mx_q_float_8_128_4", 4, 8, 128, 4, 1},     {"mx_q_float_16_32_1", 4, 16, 32, 1, 1},
    {"mx_q_float_16_64_1", 4, 16, 64, 1, 1},     {"mx_q_float_16_64_2", 4, 16, 64, 2, 1},
    {"mx_q_float_16_128_2", 4, 16, 128, 2, 1},   {"mx_q_float_16_128_4", 4, 16, 128, 4, 1},
    {"mx_h16_8_32_1", 2, 8, 32, 1, 2},           {"mx_h16_8_64_1", 2, 8, 64, 1, 2},
    {"mx_h16_8_64_2", 2, 8, 64, 2, 2},           {"mx_h16_8_128_2", 2, 8, 128, 2, 2},
    {"mx_h16_8_128_4", 2, 8, 128, 4, 2},         {"mx_h16_16_32_1", 2, 16, 32, 1, 2},
    {"mx_h16_16_64_1", 2, 16, 64, 1, 2},         {"mx_h16_16_64_2", 2, 16, 64, 2, 2},
    {"mx_h16_16_128_2", 2, 16, 128, 2, 2},       {"mx_h16_16_128_4", 2, 16, 128, 4, 2},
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


void correctness(mtl::Context& cx, int lib, const Kern& k) {
    const int M = k.tm, N = 2 * k.tn, K = 768;
    // A and B each get their own buffer per operand type: a float view and a half view of one buffer overlap,
    // so the reference must read the exact bytes the kernel reads, from the buffer the kernel reads.
    mtl::Buffer Af = cx.alloc(size_t(16) * K * 4), Ah = cx.alloc(size_t(16) * K * 2),
               B8 = cx.alloc(size_t(2 * 128) * K), Bh = cx.alloc(size_t(2 * 128) * K * 2),
               S = cx.alloc(size_t(2 * 128) * 3 * 2), C = cx.alloc(size_t(16) * 256 * 4);
    ref::Rng r(11);
    for (int i = 0; i < 16 * K; ++i) {
        const float v = r.sym();
        Af.as<float>()[i] = v;
        Ah.as<uint16_t>()[i] = ref::f32_to_f16(v);
    }
    for (int i = 0; i < 2 * 128 * K; ++i) {
        const int8_t c = int8_t((r.next() % 200) - 100);
        B8.as<int8_t>()[i] = c;
        Bh.as<uint16_t>()[i] = ref::f32_to_f16(float(c));
    }
    for (int i = 0; i < 2 * 128 * 3; ++i) {
        const float mag = 1e-3f + r.uni() * (1e-1f - 1e-3f);
        S.as<uint16_t>()[i] = ref::f32_to_f16(r.uni() < 0.5f ? -mag : mag);
    }
    mtl::Pipeline p = cx.pipeline(lib, k.name);
    Mx8Args a{M, N, K};
    mtl::Dispatch d;
    d.p = &p;
    const mtl::Buffer& A = (k.ta == 4) ? Af : Ah;
    const mtl::Buffer& B = (k.kind == 2) ? Bh : B8;
    if (k.kind == 1) d.args = {mtl::Arg::B(A), mtl::Arg::B(B), mtl::Arg::B(S), mtl::Arg::B(C), mtl::Arg::V(a)};
    else d.args = {mtl::Arg::B(A), mtl::Arg::B(B), mtl::Arg::B(C), mtl::Arg::V(a)};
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
                    refv += double(ref::f16_to_f32(Ah.as<uint16_t>()[m * K + q])) *
                            double(ref::f16_to_f32(Bh.as<uint16_t>()[n * K + q]));
            } else if (k.kind == 1) {
                for (int kc = 0; kc < K / 256; ++kc) {
                    double acc = 0;
                    for (int q = 0; q < 256; ++q)
                        acc += (k.ta == 4 ? double(Af.as<float>()[m * K + kc * 256 + q])
                                          : double(ref::f16_to_f32(Ah.as<uint16_t>()[m * K + kc * 256 + q]))) *
                               double(B8.as<int8_t>()[n * K + kc * 256 + q]);
                    refv += double(ref::f16_to_f32(S.as<uint16_t>()[n * (K / 256) + kc])) * acc;
                }
            } else {
                for (int q = 0; q < K; ++q)
                    refv += (k.ta == 4 ? double(Af.as<float>()[m * K + q])
                                       : double(ref::f16_to_f32(Ah.as<uint16_t>()[m * K + q]))) *
                            double(B8.as<int8_t>()[n * K + q]);
            }
            const double e = C.as<float>()[m * N + n] - refv;
            se += e * e;
            sr += refv * refv;
        }
    std::printf("%-24s check rel L2 %.2e\n", k.name.c_str(), std::sqrt(se / sr));
    for (mtl::Buffer* x : {&Af, &Ah, &B8, &Bh, &S, &C}) cx.free(*x);
}

void timing(mtl::Context& cx, int lib, const std::string& only) {
    const int K = 2560;
    for (const int N : {10240, 6144}) {
        std::vector<int8_t> codes(size_t(N) * K);
        std::vector<uint16_t> scales(size_t(N) * (K / 256));
        random_q3k(N, K, codes, scales, 17 + uint64_t(N));
        std::vector<uint16_t> hweights(size_t(N) * K);
        for (size_t i = 0; i < hweights.size(); ++i) hweights[i] = ref::f32_to_f16(float(codes[i]));
        const size_t cbytes = size_t(N) * K, hbytes = cbytes * 2, sbytes = size_t(N) * (K / 256) * 2;
        // the weight copies, made once per shape and shared by the kernels: enough that one pass touches >= 256 MB,
        // so the timing is not served from cache (int8 codes with their scales; half weights for mx_h16)
        const int c8 = int((256ull << 20) / (cbytes + sbytes)) + 1, c16 = int((256ull << 20) / hbytes) + 1;
        std::vector<mtl::Buffer> B8s, Ss, B16s;
        for (int i = 0; i < c8; ++i) {
            B8s.push_back(cx.alloc(cbytes));
            std::memcpy(B8s.back().ptr, codes.data(), cbytes);
            Ss.push_back(cx.alloc(sbytes));
            std::memcpy(Ss.back().ptr, scales.data(), sbytes);
        }
        for (int i = 0; i < c16; ++i) {
            B16s.push_back(cx.alloc(hbytes));
            std::memcpy(B16s.back().ptr, hweights.data(), hbytes);
        }
        // 8 real tokens, then zero rows up to 16 (a TM = 16 kernel reads 16 rows; its time is still the 8-token time)
        mtl::Buffer Af = cx.alloc(size_t(16) * K * 4), Ah = cx.alloc(size_t(16) * K * 2), C = cx.alloc(size_t(16) * N * 4);
        ref::Rng rr(23);
        for (int i = 0; i < 8 * K; ++i) {
            const float v = rr.sym();
            Af.as<float>()[i] = v;
            Ah.as<uint16_t>()[i] = ref::f32_to_f16(v);
        }
        for (const Kern& k : KS) {
            if (!only.empty() && k.name.find(only) == std::string::npos) continue;
            mtl::Pipeline p = cx.pipeline(lib, k.name);
            const int M = k.tm;
            const mtl::Buffer& A = (k.ta == 4) ? Af : Ah;
            Mx8Args a{M, N, K};
            std::vector<mtl::Dispatch> ds;
            for (int i = 0; i < 100; ++i) {
                mtl::Dispatch d;
                d.p = &p;
                if (k.kind == 1)
                    d.args = {mtl::Arg::B(A), mtl::Arg::B(B8s[i % c8]), mtl::Arg::B(Ss[i % c8]), mtl::Arg::B(C),
                              mtl::Arg::V(a)};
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
            const double bytes = double(k.kind == 2 ? hbytes : k.kind == 1 ? cbytes + sbytes : cbytes);
            std::printf("bench %-24s %dx2560 8 tok: %.2f us, %.2f GB/s\n", k.name.c_str(), N, m * 1e6, bytes / m / 1e9);
            std::fflush(stdout);
        }
        for (auto* v : {&B8s, &Ss, &B16s})
            for (mtl::Buffer& b : *v) cx.free(b);
        for (mtl::Buffer* x : {&Af, &Ah, &C}) cx.free(*x);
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
        if (!only.empty() && k.name.find(only) == std::string::npos) continue;
        correctness(cx, lib, k);
    }
    if (bench) timing(cx, lib, only);
    return 0;
}
