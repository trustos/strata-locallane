// metal/kernels/mx8_bench.metal - can the M5's matrix units (MetalPerformancePrimitives matmul2d) run a decode-time
// dense product at memory speed with 8-bit weights read straight from device memory?  (Bench 9's sibling; the host
// is metal/tests/mx8_bench.cpp.)  Shapes: C[M][N] = A[M][K] . B[N][K]^T, fp32 C, transpose_right = true as in
// mm_bench's mpp_mm.  Today's per-lane Q3_K kernel is 95 us for 10240 rows and 61 us for 6144 rows at 8 tokens.
//
//   mx_full<TA, TM, TN, SG>  A half or float, B int8 codes, the whole K in one run, no scales: the upper bound.
//   mx_q<TA, TM, TN, SG>     A half or float, B int8 codes, plus S[n * (K/256) + kc] - one half scale per row per
//                            256-wide K chunk (exactly Q3_K's block scale).  A cooperative destination is zeroed,
//                            each 256-chunk (a slice of the whole operands, so rows keep their stride K) is run with
//                            a static K into a fresh cooperative destination (as gemv_mx2), scaled and added into the
//                            first, and the first is stored once.  No threadgroup memory, no barriers.
//   mx_h16<TM, TN, SG>       half x half, full K, as mpp_mm: the stream rate at 2 bytes a weight.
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

#define MXF(TA, M, N, S) template [[host_name("mx_full_" #TA "_" #M "_" #N "_" #S)]] kernel decltype(mx_full<TA, M, N, S>) mx_full<TA, M, N, S>;
#define MXQ(TA, M, N, S) template [[host_name("mx_q_" #TA "_" #M "_" #N "_" #S)]] kernel decltype(mx_q<TA, M, N, S>) mx_q<TA, M, N, S>;
#define MXH(M, N, S) template [[host_name("mx_h16_" #M "_" #N "_" #S)]] kernel decltype(mx_h16<M, N, S>) mx_h16<M, N, S>;

MXF(half, 8, 32, 1) MXF(half, 8, 64, 1) MXF(half, 8, 64, 2) MXF(half, 8, 128, 2) MXF(half, 8, 128, 4)
MXF(half, 16, 32, 1) MXF(half, 16, 64, 1) MXF(half, 16, 64, 2) MXF(half, 16, 128, 2) MXF(half, 16, 128, 4)
MXF(float, 8, 32, 1) MXF(float, 8, 64, 1) MXF(float, 8, 64, 2) MXF(float, 8, 128, 2) MXF(float, 8, 128, 4)
MXF(float, 16, 32, 1) MXF(float, 16, 64, 1) MXF(float, 16, 64, 2) MXF(float, 16, 128, 2) MXF(float, 16, 128, 4)

MXQ(half, 8, 32, 1) MXQ(half, 8, 64, 1) MXQ(half, 8, 64, 2) MXQ(half, 8, 128, 2) MXQ(half, 8, 128, 4)
MXQ(half, 16, 32, 1) MXQ(half, 16, 64, 1) MXQ(half, 16, 64, 2) MXQ(half, 16, 128, 2) MXQ(half, 16, 128, 4)
MXQ(float, 8, 32, 1) MXQ(float, 8, 64, 1) MXQ(float, 8, 64, 2) MXQ(float, 8, 128, 2) MXQ(float, 8, 128, 4)
MXQ(float, 16, 32, 1) MXQ(float, 16, 64, 1) MXQ(float, 16, 64, 2) MXQ(float, 16, 128, 2) MXQ(float, 16, 128, 4)

MXH(8, 32, 1) MXH(8, 64, 1) MXH(8, 64, 2) MXH(8, 128, 2) MXH(8, 128, 4)
MXH(16, 32, 1) MXH(16, 64, 1) MXH(16, 64, 2) MXH(16, 128, 2) MXH(16, 128, 4)

