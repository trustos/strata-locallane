// metal/kernels/dense_i8.metal - dense projections for a PROMPT chunk with 8-bit operands (after dense_mm.metal;
// STRATA_METAL_PF_I8, the idea of Qwental's qmm_i8): both operands a symmetric 8-bit code per row, stored + 128 as
// uchar, the matrix units multiply uchar x uchar into int32:
//   i8q      rows of half -> uchar codes q + 128 (q = rint(x / s), s = max|x| / 127), the row's s and sum of q
//   gemm_i8  Y[m][n] = sa[m] * sw[n] * (acc - 128 * asum[m] - 128 * wsum[n] - K * 16384), acc = sum (qa + 128)(qw + 128)
// int32 holds it: K <= 12288 gives acc <= 12288 * 255^2 = 8.0e8.
struct I8qArgs { uint K; uint rows; };

// one threadgroup of 256 a row: grid (rows, 1)
kernel void i8q(device const half* x [[buffer(0)]], device uchar* xu [[buffer(1)]], device float* sc [[buffer(2)]],
                device int* sum [[buffer(3)]], constant I8qArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    threadgroup int ipart[8];
    const uint r = tg.x, K4 = a.K / 4;
    if (r >= a.rows) return;
    device const half4* xr = (device const half4*) (x + ulong(r) * a.K);
    float m = 0;
    for (uint i = tid; i < K4; i += 256) {
        const float4 v = fabs(float4(xr[i]));
        m = max(m, max(max(v.x, v.y), max(v.z, v.w)));
    }
    m = simd_max(m);
    if (lane == 0) part[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float amax = 0;
    for (uint k = 0; k < 8; ++k) amax = max(amax, part[k]);
    const float s = amax > 0 ? amax / 127.0f : 1.0f, inv = 1.0f / s;
    int t = 0;
    device uchar4* dst = (device uchar4*) (xu + ulong(r) * a.K);
    for (uint i = tid; i < K4; i += 256) {
        const int4 q = int4(clamp(rint(float4(xr[i]) * inv), -127.0f, 127.0f));
        dst[i] = uchar4(q + 128);
        t += q.x + q.y + q.z + q.w;
    }
    t = simd_sum(t);
    if (lane == 0) ipart[sg] = t;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int u = 0;
        for (uint k = 0; k < 8; ++k) u += ipart[k];
        sc[r] = s;
        sum[r] = u;
    }
}

template <int TM, int TN, int SG>
kernel void gemm_i8(device uchar* A [[buffer(0)]], device uchar* B [[buffer(1)]], device float* Y [[buffer(2)]],
                    constant GemmArgs& a [[buffer(3)]], device const float* sa [[buffer(4)]], device const int* asum [[buffer(5)]],
                    device const float* sw [[buffer(6)]], device const int* wsum [[buffer(7)]],
                    uint3 tg [[threadgroup_position_in_grid]]) {
    tensor<device uchar, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(a.K, a.M));
    tensor<device uchar, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(a.K, a.N));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    const int m0 = int(tg.y) * TM, n0 = int(tg.x) * TN;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0;
    op.run(mA, mB, acc);
    const int kc = a.K * 16384;
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) {
            auto ix = acc.get_multidimensional_index(i);
            const int n = n0 + int(ix[0]), m = m0 + int(ix[1]);
            if (m < a.M && n < a.N) {
                const int v = acc[i] - 128 * asum[m] - 128 * wsum[n] - kc;
                Y[ulong(m) * a.N + n] = float(v) * sa[m] * sw[n];
            }
        }
}
template [[host_name("gemm_i8_64_64_4")]] kernel decltype(gemm_i8<64, 64, 4>) gemm_i8<64, 64, 4>;
template [[host_name("gemm_i8_64_32_4")]] kernel decltype(gemm_i8<64, 32, 4>) gemm_i8<64, 32, 4>;
template [[host_name("gemm_i8_128_64_4")]] kernel decltype(gemm_i8<128, 64, 4>) gemm_i8<128, 64, 4>;
template [[host_name("gemm_i8_64_128_4")]] kernel decltype(gemm_i8<64, 128, 4>) gemm_i8<64, 128, 4>;
