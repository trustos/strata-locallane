// metal/kernels/gemv_mxr.metal - variant 2 of the matrix-unit Q3_K decode GEMV (docs/METAL_WRITE_SPEC.md, Bench 4):
//   a register path with no threadgroup memory and no barriers.  Both operands are cooperative tensors: each lane
//   decodes exactly the weights its right-operand elements hold (Dec<T_Q3_K> + one fma per weight) straight into
//   registers, and loads its x elements as half into the left tensor.  The tile is M = 16 tokens (the window padded
//   to 16; only MXR_NTOK are real), N = 32 weight rows per threadgroup, K = 32 per step - one Q3_K unit per row -
//   which is the shape the API allows for cooperative operands (MPPTensorOpsMatMul2dImpl.h:6362-6366: M, N, K must
//   be 16 or 32 with at least one 32).  The fp32 tile sum is kept in a cooperative accumulator, added step by step
//   (matmul_mode is not read by the implementation), and stored once at the end.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

struct MxrArgs { int n_in, n_out, row_bytes; };

constant int MXR_NTOK [[function_constant(12)]];   // 0 and 9 are gemv.metal's, 4 mma.metal's, 10 gemv_mx, 11 gemv_mx2
// input cooperative tensors require a single simdgroup (MPPTensorOpsMatMul2dImpl.h:5264), so SG = 1 only

// Q3_K unit u of `row` -> its 32 weights as halves in w[0..32).  Dec<T_Q3_K> returns the codes as c + 4h with the
// odd positions inside each pair multiplied by 256 (the mask trick the lane GEMV cancels with its pre-scaled x
// plane, XKind<T_Q3_K> is XK_P2); undoing that factor and applying unit_combine's sc.x*q - sc.z (units.metal:311)
// gives d*(c + 4h - 4), exactly DW's arithmetic.
static inline void mxr_dec32(device const uchar* row, int u, thread half* w) {
    thread float q[32];
    thread float4 sc;
    Dec<T_Q3_K>::run(row, u, q, sc, nullptr);
    for (int j = 0; j < 16; ++j)
        w[j] = half(fma(sc.x, (j & 1) ? q[j] * 0.00390625f : q[j], -4.0f * sc.x));
    for (int j = 16; j < 32; ++j)
        w[j] = half(fma(sc.y, (j & 1) ? q[j] * 0.00390625f : q[j], -4.0f * sc.y));
}

template <int SG>
kernel void gemv_mxr(device const uchar* W [[buffer(0)]], device const half* xh [[buffer(1)]],
                     device float* Y [[buffer(2)]], constant MxrArgs& a [[buffer(3)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int M = 16, N = 32, K = 32;
    const int n0 = int(tg.x) * N;
    constexpr auto desc = matmul2d_descriptor(M, N, K, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto l = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto r = op.template get_right_input_cooperative_tensor<half, half, float>();
    using LT = __tensor_ops_detail::__remove_addrspace_t<decltype(l)>;
    using RT = __tensor_ops_detail::__remove_addrspace_t<decltype(r)>;
    auto acc = op.template get_destination_cooperative_tensor<LT, RT, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    thread half w[32];
    for (int k0 = 0; k0 < int(a.n_in); k0 += K) {
        // the weights this lane's right-operand elements hold: the elements come in runs of the same row, so one
        // decode per row covers them
        int lastn = -1;
        for (uint16_t i = 0; i < r.get_capacity(); ++i) {
            if (!r.is_valid_element(i)) continue;
            const auto ix = r.get_multidimensional_index(i);
            const int k = ix[0], n = ix[1];
            if (n != lastn) {
                lastn = n;
                if (k0 + K <= int(a.n_in))
                    mxr_dec32(W + ulong(min(n0 + n, a.n_out - 1)) * a.row_bytes, k0 / 32, w);
                else
                    for (int j = 0; j < 32; ++j) w[j] = half(0.0f);
            }
            r[i] = w[k];
        }
        for (uint16_t i = 0; i < l.get_capacity(); ++i) {
            if (!l.is_valid_element(i)) continue;
            const auto ix = l.get_multidimensional_index(i);
            const int k = ix[0], m = ix[1];
            l[i] = (m < MXR_NTOK && k0 + k < int(a.n_in)) ? xh[ulong(m) * a.n_in + k0 + k] : half(0.0f);
        }
        auto pg = op.template get_destination_cooperative_tensor<LT, RT, float>();
        op.run(l, r, pg);
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) acc[i] += pg[i];
    }
    // the tile is 16 token rows but only MXR_NTOK are real, and the last threadgroup can run past n_out, so the
    // store is done element by element rather than with acc.store (which would write rows and columns outside Y)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto ix = acc.get_multidimensional_index(i);   // (column, row), as for the operand tensors
        const int n = ix[0], m = ix[1];
        if (m < MXR_NTOK && n0 + n < int(a.n_out)) Y[ulong(m) * a.n_out + n0 + n] = acc[i];
    }
}

#define MXR(SG) template [[host_name("gemv_mxr_" #SG)]] kernel decltype(gemv_mxr<SG>) gemv_mxr<SG>;
MXR(1)
