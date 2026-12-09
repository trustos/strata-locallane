// metal/kernels/mx8_bench.metal - can the M5's matrix units (MetalPerformancePrimitives matmul2d) run a decode-time
// dense product at memory speed with 8-bit weights read straight from device memory?  (Bench 9's sibling; the host
// is metal/tests/mx8_bench.cpp.)  Shapes: C[M][N] = A[M][K] . B[N][K]^T, fp32 C, transpose_right = true as in
// mm_bench's mpp_mm.  Today's per-lane Q3_K kernel is 95 us for 10240 rows and 61 us for 6144 rows at 8 tokens.
//
//   mx_full<TA, TM, TN, SG>  A half or float, B int8 codes, the whole K in one run, no scales: the upper bound.
//   mx_q<TA, TM, TN, SG>     A half or float, B int8 codes, plus S[n * (K/256) + kc] - one half scale per row per
//                            256-wide K chunk (exactly Q3_K's block scale).  A cooperative destination is zeroed,
//                            each 256-chunk (a slice of the whole operands, so its rows keep their stride K) is run
//                            with a static K into a fresh cooperative destination (as gemv_mx2), scaled and added
//                            into the first, and the first is stored once.  No threadgroup memory, no barriers.
//   mx_h16<TM, TN, SG>       half x half, full K, as mpp_mm: the stream rate at 2 bytes a weight.
//   mx_sk<TA, TM, TN, KS>    half A, int8 B: the K of one tile split over KS simdgroups of the same threadgroup.
//                            Simdgroup s runs a single-simdgroup matmul2d over [s*K/KS, (s+1)*K/KS) into its own
//                            threadgroup tile; after a barrier the threadgroup's threads add the KS partials.
//                            Each simdgroup's operands are built with explicit extents (K/KS) and strides (1, K),
//                            because a plain slice of the whole tensor runs to the end of K.
//   mx_qk<TA, TM, TN, SG, TK> mx_q with the chunk TK in {32, 64, 128}: the 4-bit formats are exact in int8 only
//                            with a scale per 32 weights (Q4_K also needs an offset per 32 - see mx_qo).
//   mx_qo<TA, TM, TN, SG>    TK = 32 with a per-32 scale S and offset O (both half) and X[m * (K/32) + b], the
//                            sum of A's half values over block b, computed on the host: the Q4_K shape.
//   mx_skq<TA, TM, TN, KS, TK, OFF>  mx_sk's split-K over KS simdgroups with mx_qk/mx_qo's per-chunk scale (and
//                            offset): many simdgroups AND the 4-bit-exact scale shape.  See (e).
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

struct Mx8Args { int M, N, K; };

// Note on the operand pointers: matmul2d's tensor constructor takes a non-const handle for every element type, and
// run() takes its operands by lvalue reference, so slices are bound to named locals before the call.
template <typename TA, int TM, int TN, int SG>
kernel void mx_full(device TA* A [[buffer(0)]], device int8_t* B [[buffer(1)]], device float* C [[buffer(2)]],
                    constant Mx8Args& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]]) {
    tensor<device TA, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(a.K, a.M));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(a.K, a.N));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(a.N, a.M));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto rA = tA.slice(0, int(tg.y) * TM);
    auto rB = tB.slice(0, int(tg.x) * TN);
    auto rC = tC.slice(int(tg.x) * TN, int(tg.y) * TM);
    op.run(rA, rB, rC);
}

template <typename TA, int TM, int TN, int SG>
kernel void mx_q(device TA* A [[buffer(0)]], device int8_t* B [[buffer(1)]], device half* S [[buffer(2)]],
                 device float* C [[buffer(3)]], constant Mx8Args& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]]) {
    constexpr int TK = 256;
    const int n0 = int(tg.x) * TN, m0 = int(tg.y) * TM;
    const int nchunks = a.K / TK;
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    // the whole operands; a chunk is a slice of them, so its rows keep the operands' stride (K)
    tensor<device TA, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(a.K, a.M));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(a.K, a.N));
    auto fA = tA.slice(0, m0);
    auto fB = tB.slice(0, n0);
    auto tot = op.template get_destination_cooperative_tensor<decltype(fA), decltype(fB), float>();
    for (uint16_t i = 0; i < tot.get_capacity(); ++i)
        if (tot.is_valid_element(i)) tot[i] = 0.0f;
    for (int kc = 0; kc < nchunks; ++kc) {
        auto cA = tA.slice(kc * TK, m0);
        auto cB = tB.slice(kc * TK, n0);
        auto pg = op.template get_destination_cooperative_tensor<decltype(cA), decltype(cB), float>();
        op.run(cA, cB, pg);
        for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
            if (!tot.is_valid_element(i)) continue;
            const auto ix = tot.get_multidimensional_index(i);   // (column = weight row, row = token)
            tot[i] += float(S[ulong(n0 + ix[0]) * nchunks + kc]) * pg[i];
        }
    }
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(a.N, a.M));
    auto rC = tC.slice(n0, m0);
    tot.store(rC);
}

template <int TM, int TN, int SG>
kernel void mx_h16(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device float* C [[buffer(2)]],
                   constant Mx8Args& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]]) {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(a.K, a.M));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(a.K, a.N));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(a.N, a.M));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto rA = tA.slice(0, int(tg.y) * TM);
    auto rB = tB.slice(0, int(tg.x) * TN);
    auto rC = tC.slice(int(tg.x) * TN, int(tg.y) * TM);
    op.run(rA, rB, rC);
}

// (b) K split over KS simdgroups of one threadgroup, no scales.  Each simdgroup covers exactly K/KS of K: the
// tensor constructor with explicit strides (1, K) gives it those extents without a slice running to the end.
template <typename TA, int TM, int TN, int KS>
kernel void mx_sk(device TA* A [[buffer(0)]], device int8_t* B [[buffer(1)]], device float* C [[buffer(2)]],
                  constant Mx8Args& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const int n0 = int(tg.x) * TN, m0 = int(tg.y) * TM;
    const int kc = a.K / KS;                       // the K this simdgroup runs over
    threadgroup float part[KS][TM * TN];
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device TA, dextents<int32_t, 2>, tensor_inline>
        tA(A + ulong(m0) * a.K + ulong(sg) * kc, dextents<int32_t, 2>(kc, TM), array<int, 2>{1, a.K});
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>
        tB(B + ulong(n0) * a.K + ulong(sg) * kc, dextents<int32_t, 2>(kc, TN), array<int, 2>{1, a.K});
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(part[sg], dextents<int32_t, 2>(TN, TM));
    op.run(tA, tB, tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int tid = int(sg) * 32 + int(lane);
    for (int i = tid; i < TM * TN; i += KS * 32) {
        float s = 0.0f;
        for (int j = 0; j < KS; ++j) s += part[j][i];
        const int m = i / TN, n = i - m * TN;
        C[ulong(m0 + m) * a.N + n0 + n] = s;
    }
}

// (c) mx_q with the chunk as a template parameter: TK in {32, 64, 128}
template <typename TA, int TM, int TN, int SG, int TK>
kernel void mx_qk(device TA* A [[buffer(0)]], device int8_t* B [[buffer(1)]], device half* S [[buffer(2)]],
                  device float* C [[buffer(3)]], constant Mx8Args& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]]) {
    const int n0 = int(tg.x) * TN, m0 = int(tg.y) * TM;
    const int nchunks = a.K / TK;
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    tensor<device TA, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(a.K, a.M));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(a.K, a.N));
    auto fA = tA.slice(0, m0);
    auto fB = tB.slice(0, n0);
    auto tot = op.template get_destination_cooperative_tensor<decltype(fA), decltype(fB), float>();
    for (uint16_t i = 0; i < tot.get_capacity(); ++i)
        if (tot.is_valid_element(i)) tot[i] = 0.0f;
    for (int kc = 0; kc < nchunks; ++kc) {
        auto cA = tA.slice(kc * TK, m0);
        auto cB = tB.slice(kc * TK, n0);
        auto pg = op.template get_destination_cooperative_tensor<decltype(cA), decltype(cB), float>();
        op.run(cA, cB, pg);
        for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
            if (!tot.is_valid_element(i)) continue;
            const auto ix = tot.get_multidimensional_index(i);   // (column = weight row, row = token)
            tot[i] += float(S[ulong(n0 + ix[0]) * nchunks + kc]) * pg[i];
        }
    }
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(a.N, a.M));
    auto rC = tC.slice(n0, m0);
    tot.store(rC);
}

// (d) the Q4_K shape: TK = 32, a scale and an offset per 32 weights, and the activations' block sums X
template <typename TA, int TM, int TN, int SG>
kernel void mx_qo(device TA* A [[buffer(0)]], device int8_t* B [[buffer(1)]], device half* S [[buffer(2)]],
                  device half* O [[buffer(3)]], device const float* X [[buffer(4)]], device float* C [[buffer(5)]],
                  constant Mx8Args& a [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]]) {
    constexpr int TK = 32;
    const int n0 = int(tg.x) * TN, m0 = int(tg.y) * TM;
    const int nchunks = a.K / TK;
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    tensor<device TA, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(a.K, a.M));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(a.K, a.N));
    auto fA = tA.slice(0, m0);
    auto fB = tB.slice(0, n0);
    auto tot = op.template get_destination_cooperative_tensor<decltype(fA), decltype(fB), float>();
    for (uint16_t i = 0; i < tot.get_capacity(); ++i)
        if (tot.is_valid_element(i)) tot[i] = 0.0f;
    for (int kc = 0; kc < nchunks; ++kc) {
        auto cA = tA.slice(kc * TK, m0);
        auto cB = tB.slice(kc * TK, n0);
        auto pg = op.template get_destination_cooperative_tensor<decltype(cA), decltype(cB), float>();
        op.run(cA, cB, pg);
        for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
            if (!tot.is_valid_element(i)) continue;
            const auto ix = tot.get_multidimensional_index(i);   // (column = weight row, row = token)
            const int n = n0 + int(ix[0]), m = m0 + int(ix[1]);
            tot[i] += float(S[ulong(n) * nchunks + kc]) * pg[i] - float(O[ulong(n) * nchunks + kc]) * X[ulong(m) * nchunks + kc];
        }
    }
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(a.N, a.M));
    auto rC = tC.slice(n0, m0);
    tot.store(rC);
}

// (e) mx_sk and mx_qk/mx_qo combined: one threadgroup of KS simdgroups computes one TM x TN tile, the K of the
// tile split into chunks of TK over the simdgroups, each simdgroup running one matmul2d per chunk into its own
// cooperative destination, scaled (and, when OFF, offset by O and the activations' block sums X) into a per-
// simdgroup total, which is written to that simdgroup's threadgroup partial; after a barrier the threadgroup's
// threads add the KS partials.  The split is by integer division, so it can be uneven (K 2560, TK 256, KS 4 is
// 2,3,2,3 chunks) and a simdgroup can get no chunk at all (K 768, TK 256, KS 4 is 0,1,1,1) - an empty simdgroup
// still writes its zeroed total.
template <typename TA, int TM, int TN, int KS, int TK, int OFF>
kernel void mx_skq(device TA* A [[buffer(0)]], device int8_t* B [[buffer(1)]], device half* S [[buffer(2)]],
                   device half* O [[buffer(3)]], device const float* X [[buffer(4)]], device float* C [[buffer(5)]],
                   constant Mx8Args& a [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
                   ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const int n0 = int(tg.x) * TN, m0 = int(tg.y) * TM;
    const int nchunks = a.K / TK;
    const int lo = int(sg) * nchunks / KS, hi = (int(sg) + 1) * nchunks / KS;   // the chunks this simdgroup runs
    threadgroup float part[KS][TM * TN];
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false);
    matmul2d<desc, execution_simdgroup> op;
    // the whole operands, the A one already at the tile's first row; a chunk is a slice of them, so its rows keep
    // the operands' stride (K) and the descriptor's static TK limits the run
    tensor<device TA, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(a.K, a.M));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(a.K, a.N));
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
            const auto ix = tot.get_multidimensional_index(i);   // (column = weight row, row = token)
            const int n = n0 + int(ix[0]), m = m0 + int(ix[1]);
            tot[i] += float(S[ulong(n) * nchunks + kc]) * pg[i];
            if (OFF) tot[i] -= float(O[ulong(n) * nchunks + kc]) * X[ulong(m) * nchunks + kc];
        }
    }
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(part[sg], dextents<int32_t, 2>(TN, TM));
    tot.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int tid = int(sg) * 32 + int(lane);
    for (int i = tid; i < TM * TN; i += KS * 32) {
        float s = 0.0f;
        for (int j = 0; j < KS; ++j) s += part[j][i];
        const int m = i / TN, n = i - m * TN;
        C[ulong(m0 + m) * a.N + n0 + n] = s;
    }
}

#define MXF(TA, M, N, S) template [[host_name("mx_full_" #TA "_" #M "_" #N "_" #S)]] kernel decltype(mx_full<TA, M, N, S>) mx_full<TA, M, N, S>;
#define MXQ(TA, M, N, S) template [[host_name("mx_q_" #TA "_" #M "_" #N "_" #S)]] kernel decltype(mx_q<TA, M, N, S>) mx_q<TA, M, N, S>;
#define MXH(M, N, S) template [[host_name("mx_h16_" #M "_" #N "_" #S)]] kernel decltype(mx_h16<M, N, S>) mx_h16<M, N, S>;
#define MXS(M, N, K) template [[host_name("mx_sk_" #M "_" #N "_" #K)]] kernel decltype(mx_sk<half, M, N, K>) mx_sk<half, M, N, K>;
#define MXK(M, N, S, T) template [[host_name("mx_qk_" #M "_" #N "_" #S "_k" #T)]] kernel decltype(mx_qk<half, M, N, S, T>) mx_qk<half, M, N, S, T>;
#define MXO(M, N, S) template [[host_name("mx_qo_" #M "_" #N "_" #S)]] kernel decltype(mx_qo<half, M, N, S>) mx_qo<half, M, N, S>;
#define MXQ2(M, N, K, T) template [[host_name("mx_skq_" #M "_" #N "_" #K "_k" #T)]] kernel decltype(mx_skq<half, M, N, K, T, 0>) mx_skq<half, M, N, K, T, 0>;
#define MXQ2O(M, N, K, T) template [[host_name("mx_skq_" #M "_" #N "_" #K "_k" #T "o")]] kernel decltype(mx_skq<half, M, N, K, T, 1>) mx_skq<half, M, N, K, T, 1>;
#define MXQ2F(M, N, K, T) template [[host_name("mx_skqf_" #M "_" #N "_" #K "_k" #T)]] kernel decltype(mx_skq<float, M, N, K, T, 0>) mx_skq<float, M, N, K, T, 0>;
#define MXQ2FO(M, N, K, T) template [[host_name("mx_skqf_" #M "_" #N "_" #K "_k" #T "o")]] kernel decltype(mx_skq<float, M, N, K, T, 1>) mx_skq<float, M, N, K, T, 1>;

MXF(half, 8, 32, 1) MXF(half, 8, 64, 1) MXF(half, 8, 64, 2) MXF(half, 8, 128, 2) MXF(half, 8, 128, 4)
MXF(half, 16, 32, 1) MXF(half, 16, 64, 1) MXF(half, 16, 64, 2) MXF(half, 16, 128, 2) MXF(half, 16, 128, 4)
MXF(half, 8, 16, 1) MXF(half, 16, 16, 1)
MXF(float, 8, 32, 1) MXF(float, 8, 64, 1) MXF(float, 8, 64, 2) MXF(float, 8, 128, 2) MXF(float, 8, 128, 4)
MXF(float, 16, 32, 1) MXF(float, 16, 64, 1) MXF(float, 16, 64, 2) MXF(float, 16, 128, 2) MXF(float, 16, 128, 4)

MXQ(half, 8, 32, 1) MXQ(half, 8, 64, 1) MXQ(half, 8, 64, 2) MXQ(half, 8, 128, 2) MXQ(half, 8, 128, 4)
MXQ(half, 16, 32, 1) MXQ(half, 16, 64, 1) MXQ(half, 16, 64, 2) MXQ(half, 16, 128, 2) MXQ(half, 16, 128, 4)
MXQ(float, 8, 32, 1) MXQ(float, 8, 64, 1) MXQ(float, 8, 64, 2) MXQ(float, 8, 128, 2) MXQ(float, 8, 128, 4)
MXQ(float, 16, 32, 1) MXQ(float, 16, 64, 1) MXQ(float, 16, 64, 2) MXQ(float, 16, 128, 2) MXQ(float, 16, 128, 4)

MXH(8, 32, 1) MXH(8, 64, 1) MXH(8, 64, 2) MXH(8, 128, 2) MXH(8, 128, 4)
MXH(16, 32, 1) MXH(16, 64, 1) MXH(16, 64, 2) MXH(16, 128, 2) MXH(16, 128, 4)

MXS(8, 16, 2) MXS(8, 16, 4) MXS(8, 32, 2) MXS(8, 32, 4)
MXS(16, 16, 2) MXS(16, 16, 4) MXS(16, 32, 2) MXS(16, 32, 4)

MXK(8, 32, 1, 32) MXK(8, 32, 1, 64) MXK(8, 32, 1, 128)
MXK(16, 32, 1, 32) MXK(16, 32, 1, 64) MXK(16, 32, 1, 128)
MXK(16, 64, 2, 32) MXK(16, 64, 2, 64) MXK(16, 64, 2, 128)

MXO(8, 32, 1) MXO(16, 32, 1) MXO(16, 64, 2)

MXQ2(16, 16, 4, 256) MXQ2(16, 16, 4, 32) MXQ2O(16, 16, 4, 32)
MXQ2(16, 32, 4, 256) MXQ2(16, 32, 4, 32) MXQ2O(16, 32, 4, 32)
MXQ2(16, 16, 2, 256) MXQ2(16, 16, 2, 32) MXQ2O(16, 16, 2, 32)
MXQ2(8, 16, 4, 256) MXQ2(8, 16, 4, 32) MXQ2O(8, 16, 4, 32)
MXQ2(16, 32, 4, 64)
MXQ2F(16, 32, 4, 256) MXQ2F(16, 32, 4, 32) MXQ2FO(16, 32, 4, 32)
