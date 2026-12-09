// metal/kernels/gemv_mx.metal - the decode GEMV on the matrix units (docs/METAL_WRITE_SPEC.md, Design 3 / Bench 3):
//   Y[t][n] = sum_k W[n][k] * x[t][k] for a window of NTOK (1..8) tokens, W in Q3_K blocks as the engine stores them.
//   matmul2d (not simdgroup_matrix: Bench 3, matmul2d in half reaches 62 TFLOPS, simdgroup_matrix only 14).
//   TM = 8 tokens always - the window is zero-padded to 8, so a token's arithmetic is the same whatever the size;
//   TN = weight rows per threadgroup (16/32/64), SG = 1/2/4 simd groups.
//   No fp16 copy of W in device memory: per threadgroup each K chunk of 128 is decoded into a threadgroup buffer of
//   TN x 128 halves (<= 16 KB) with DW<T_Q3_K>::run, and the matmul runs on that. The fp32 tile sum is kept in the
//   destination cooperative tensor and added chunk by chunk (the API has no accumulate mode: matmul2d_descriptor's
//   matmul_mode is not read by the implementation - MPPTensorOpsMatMul2dImpl.h never mentions it), then stored once.
//   Rows of Y past n_out, and token rows past NTOK, are not written.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

struct MxArgs { int n_in, n_out, row_bytes; };

constant int MX_NTOK [[function_constant(10)]];   // 0 and 9 are gemv.metal's, 4 is mma.metal's

template <int TN, int SG>
kernel void gemv_mx(device const uchar* W [[buffer(0)]], device const half* xh [[buffer(1)]],
                    device float* Y [[buffer(2)]], constant MxArgs& a [[buffer(3)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TM = 8, TK = 128, NTH = SG * 32;
    threadgroup half wb[TN * TK];
    threadgroup half xa[TM * TK];
    threadgroup uint tab[32];   // Q3_K's decoder takes a table but does not use it
    const int n0 = int(tg.x) * TN;
    const int units = TN * 4;                 // 32-wide units: 4 per row per 128 chunk
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(xa, dextents<int32_t, 2>(TK, TM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(wb, dextents<int32_t, 2>(TK, TN));
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    for (int k0 = 0; k0 < int(a.n_in); k0 += TK) {
        // 1. decode TN rows x 128 weights into halves
        for (int it = tid; it < units; it += NTH) {
            const int r = it >> 2;                       // the TN rows this threadgroup covers
            thread float w[32];
            int p0, p1;
            // the last threadgroup of an n_out that is not a multiple of TN reads a clamped row; its outputs are not stored
            DW<T_Q3_K>::run(W + ulong(min(n0 + r, a.n_out - 1)) * a.row_bytes, (k0 >> 5) + (it & 3), k0, w, p0, p1, tab);
            threadgroup half* d = wb + r * TK;
            for (int j = 0; j < 16; ++j) { d[p0 + j] = half(w[j]); d[p1 + j] = half(w[16 + j]); }
        }
        // 2. the x slice for the chunk (the window is padded to 8 rows)
        for (int it = tid; it < TM * TK; it += NTH) {
            const int m = it / TK, k = it - m * TK;
            xa[it] = (m < MX_NTOK && k0 + k < int(a.n_in)) ? xh[ulong(m) * a.n_in + k0 + k] : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 3. the chunk's matmul, added into the tile's fp32 accumulator
        auto pg = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        op.run(tA, tB, pg);
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) acc[i] += pg[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(Y, dextents<int32_t, 2>(a.n_out, MX_NTOK));
    acc.store(tY.slice(n0, 0));
}

#define MX(TN, SG) template [[host_name("gemv_mx_" #TN "_" #SG)]] kernel decltype(gemv_mx<TN, SG>) gemv_mx<TN, SG>;
MX(16, 1) MX(16, 2) MX(16, 4)
MX(32, 1) MX(32, 2) MX(32, 4)
MX(64, 1) MX(64, 2) MX(64, 4)
