// metal/kernels/mx8.metal - the int8 dense GEMV of the STRATA_METAL_MX8 path (docs/METAL_WRITE_SPEC.md, "The int8
// path").  Two kernels:
//
//   mx8_prep(x, A, n, ntok)   8 x n threads: the window's float x (plane 0 of the prepared activation, MAXT = 8 rows of n) ->
//                             a 16 x n half tile: row r is hi = half(x[r]), row 8+r is lo = half(x[r] - hi); rows
//                             at or past ntok are zero.  A 16-row tile is the shape every format runs at (Bench 12),
//                             and the low halves ride on rows 8-15 for free.
//
//   mx8_gemv<F>               F in {Q3_K(11), Q2_0(42), IQ4_XS(23), Q4_K(12), Q5_K(13), Q6_K(14)}: bench 12's
//                             mx_skq_16_32_4 with each format's scales.  TM = 16, TN = 32, KS = 4 simdgroups a
//                             threadgroup, TK = 256 (Q3_K), 64 (Q2_0), 16 (Q6_K) or 32 (IQ4_XS, Q4_K, Q5_K).
//                             Per chunk the scale is formed in float:
//                               Q3_K, Q2_0:   float(S0[n][b])
//                               IQ4_XS:       float(S0[n][b]) * float(L[n][kc])
//                               Q6_K:         float(S0[n][b]) * float(L[n][kc]), its L being the int8 scale of the
//                                             16 weights (TK = 16, so one L entry a chunk)
//                               Q4_K, Q5_K:   float(S0[n][b]) * float(SC[n][kc]), minus float(DM[n][b]) *
//                                             float(M[n][kc]) * X(m, kc), where X(m, kc) = S16[m][2kc] + S16[m][2kc+1]
//                                             is the token's raw sum over the chunk, on the hi rows only (m < 8).
//                             After the barrier the threadgroup adds, for each (m < ntok, n), the KS partials of row
//                             m and then those of row m+8 in a fixed order, and writes y[m * y_stride + n].
//
// The operand tensors are built over the WHOLE operands and a chunk is a .slice of them, so a chunk's rows keep the
// operands' row stride (n_in); a tensor made from a chunk pointer with dextents(TK, TM) is packed with row stride
// TK, which is wrong (Bench 10-12).  run() takes its operands by lvalue reference, so every slice is bound to a
// named local; each chunk runs into a fresh cooperative destination (the descriptor's K is the static TK) and its
// scaled result is added into the simdgroup's total.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

struct Mx8Args {
    uint32_t n_in;      // K: the weights' row length
    uint32_t n_out;     // N: the weight rows (a multiple of TN = 32)
    uint32_t ntok;      // the window's rows (1..8)
    uint32_t y_stride;  // floats between the window's y rows
};

// ---- the activation split: x [8][n] -> A [16][n] half
kernel void mx8_prep(device const float* x [[buffer(0)]], device half* A [[buffer(1)]],
                     constant uint& n [[buffer(2)]], constant uint& ntok [[buffer(3)]],
                     uint gid [[thread_position_in_grid]]) {
    // one thread per (row < 8, column): it writes both halves, so no two threads touch one value
    if (gid >= 8 * n) return;
    const uint r = gid / n, c = gid - r * n;
    if (r >= ntok) { A[r * n + c] = half(0.0f); A[(8 + r) * n + c] = half(0.0f); return; }
    const float v = x[r * n + c];
    const half hi = half(v);
    A[r * n + c] = hi;
    A[(8 + r) * n + c] = half(v - float(hi));
}

// ---- the GEMV.  The arrays are mx8_convert.h's, row-major:
//   S0: half,  [n_out][n_in / DBLOCK]   (Q3_K: -d per 256; Q2_0: d per 64; the others: d per 256)
//   L:  int8,  [n_out][n_in / 32]       (IQ4_XS: ls - 32)  /  [n_out][n_in / 16] (Q6_K: the int8 scale)
//   SC: uint8, [n_out][n_in / 32]       (Q4_K, Q5_K: sc)
//   DM: half,  [n_out][n_in / 256]      (Q4_K, Q5_K: dmin)
//   MM: uint8, [n_out][n_in / 32]       (Q4_K, Q5_K: m)
//   S16: float, [8][n_in / 16]          (the window's raw sums per 16, from xprep)
template <int F, int TM, int TN, int KS>
kernel void mx8_gemv(device half* A [[buffer(0)]], device int8_t* B [[buffer(1)]],
                     device const half* S0 [[buffer(2)]], device const int8_t* L [[buffer(3)]],
                     device const uint8_t* SC [[buffer(4)]], device const half* DM [[buffer(5)]],
                     device const uint8_t* MM [[buffer(6)]], device const float* S16 [[buffer(7)]],
                     device float* y [[buffer(8)]], constant Mx8Args& a [[buffer(9)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TK = (F == 11) ? 256 : (F == 42) ? 64 : (F == 14) ? 16 : 32;   // Q3_K 256, Q2_0 64, Q6_K 16,
                                                                                 // IQ4_XS / Q4_K / Q5_K 32
    constexpr int DBLOCK = (F == 42) ? 64 : 256;                // the block S0 is stored per
    constexpr int CPER = DBLOCK / TK;                           // chunks per S0 entry
    constexpr bool OFF = (F == 12 || F == 13);
    constexpr bool SUB = (F == 23 || F == 14 || OFF);           // L for IQ4_XS / Q6_K, SC for the K-quants

    const uint n_in = a.n_in, n_out = a.n_out, ntok = a.ntok;
    const int n0 = int(tg.x) * TN, m0 = int(tg.y) * TM;
    const int nchunks = int(n_in) / TK;
    const int lo = int(sg) * nchunks / KS, hi = (int(sg) + 1) * nchunks / KS;   // the chunks this simdgroup runs

    threadgroup float part[KS][TM * TN];

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false);
    matmul2d<desc, execution_simdgroup> op;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(int(n_in), TM));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(int(n_in), int(n_out)));
    auto fA = tA.slice(0, m0);
    auto fB = tB.slice(0, n0);
    auto tot = op.template get_destination_cooperative_tensor<decltype(fA), decltype(fB), float>();
    for (uint16_t i = 0; i < tot.get_capacity(); ++i)
        if (tot.is_valid_element(i)) tot[i] = 0.0f;

    for (int kc = lo; kc < hi; ++kc) {
        auto cA = tA.slice(kc * TK, m0);
        auto cB = tB.slice(kc * TK, n0);
        auto pg = op.template get_destination_cooperative_tensor<decltype(cA), decltype(cB), float>();
        op.run(cA, cB, pg);
        for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
            if (!tot.is_valid_element(i)) continue;
            const auto ix = tot.get_multidimensional_index(i);   // ix[0] = the weight row in the tile, ix[1] = the token row
            const int n = n0 + int(ix[0]), m = int(ix[1]);
            const size_t si = (size_t)n * nchunks + kc;
            float scale = float(S0[(size_t)n * (n_in / DBLOCK) + kc / CPER]);
            // IQ4_XS and Q6_K keep their sub-scale in the int8 L; the K-quants' is the uint8 SC
            if (SUB) scale *= (F == 12 || F == 13) ? float(SC[si]) : float(L[si]);
            float acc = scale * pg[i];
            if (OFF && m < 8) {
                const size_t bi = (size_t)n * (n_in / 256) + kc / 8;
                acc -= float(DM[bi]) * float(MM[si]) *
                       (S16[(size_t)m * (n_in / 16) + 2 * kc] + S16[(size_t)m * (n_in / 16) + 2 * kc + 1]);
            }
            tot[i] += acc;
        }
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(part[sg], dextents<int32_t, 2>(TN, TM));
    tot.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // the threadgroup's threads write the ntok x TN window: for each row m < ntok, the KS partials of m, then those
    // of m + 8, in a fixed order
    const int tid = int(sg) * 32 + int(lane);
    for (int i = tid; i < int(ntok) * TN; i += KS * 32) {
        const int m = i / TN, n = i - m * TN;
        float s = 0.0f;
        for (int j = 0; j < KS; ++j) s += part[j][m * TN + n];
        for (int j = 0; j < KS; ++j) s += part[j][(m + 8) * TN + n];
        y[(size_t)(m0 + m) * a.y_stride + n0 + n] = s;
    }
}

#define MXG(F) template [[host_name("mx8_gemv_" #F)]] kernel decltype(mx8_gemv<F, 16, 32, 4>) mx8_gemv<F, 16, 32, 4>;
MXG(11) MXG(42) MXG(23) MXG(12) MXG(13) MXG(14)
