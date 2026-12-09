// metal/kernels/gemv_mx2.metal - variant 1 of the matrix-unit Q3_K decode GEMV (docs/METAL_WRITE_SPEC.md, Bench 4):
//   fewer, longer calls.  One matmul2d per 512 of K instead of one per 128 (a cooperative destination requires a
//   static K, so 512 is the longest single call; 5 calls for n_in 2560), the lane GEMV's fast decoder Dec<T_Q3_K>
//   (units.metal) plus one fma per weight for the scale and offset instead of DW's reference arithmetic, half4
//   stores into threadgroup memory, and - where the units per lane allow it - the next chunk's weights decoded into
//   registers right after the current chunk's matmul2d is issued, so the memory latency overlaps the matrix work.
//   Same contract as gemv_mx: TM = 8 tokens (the window padded to 8), TN = 16 or 32 weight rows per threadgroup,
//   SG = 1/2/4 simdgroups; rows past n_out and token rows past the window are not written.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

struct Mx2Args { int n_in, n_out, row_bytes; };

constant int MX2_NTOK [[function_constant(11)]];

// Q3_K unit u of `row` -> its 32 weights as halves in w[0..32).  Dec<T_Q3_K> (the lane GEMV's decoder) returns the
// codes as c + 4h (c the 2-bit code, h the hmask bit), with the odd positions inside each pair multiplied by 256 -
// the mask trick the lane GEMV cancels with its pre-scaled x plane (XKind<T_Q3_K> is XK_P2, so x there is NOT raw).
// Undoing that factor and applying unit_combine's sc.x*q - sc.z (sc.z = 4*sc.x, sc.y/4*sc.y for the second half)
// gives d*(c + 4h - 4), exactly DW's arithmetic, one fma per weight.
static inline void dec32(device const uchar* row, int u, thread half* w) {
    thread float q[32];
    thread float4 sc;
    Dec<T_Q3_K>::run(row, u, q, sc, nullptr);
    for (int j = 0; j < 16; ++j)
        w[j] = half(fma(sc.x, (j & 1) ? q[j] * 0.00390625f : q[j], -4.0f * sc.x));
    for (int j = 16; j < 32; ++j)
        w[j] = half(fma(sc.y, (j & 1) ? q[j] * 0.00390625f : q[j], -4.0f * sc.y));
}

template <int TN, int SG>
kernel void gemv_mx2(device const uchar* W [[buffer(0)]], device const half* xh [[buffer(1)]],
                     device float* Y [[buffer(2)]], constant Mx2Args& a [[buffer(3)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TM = 8, TK = 512, NTH = SG * 32, UNITS = TN * 16;   // 32-wide units per 512 chunk
    constexpr int NU = UNITS / NTH;                                   // units per lane
    constexpr bool PF = NU <= 4;                                     // register prefetch pays off
    threadgroup half wb[TN * TK];
    threadgroup half xa[TM * TK];
    const int n0 = int(tg.x) * TN;
    const int nchunks = (a.n_in + TK - 1) / TK;
    thread int myu[NU];
    for (int i = 0; i < NU; ++i) myu[i] = tid + i * NTH;
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(xa, dextents<int32_t, 2>(TK, TM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(wb, dextents<int32_t, 2>(TK, TN));
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    auto store4 = [&](threadgroup half* d, thread const half* s) {
        threadgroup half4* v = (threadgroup half4*)d;
        v[0] = half4(s[0], s[1], s[2], s[3]);
        v[1] = half4(s[4], s[5], s[6], s[7]);
        v[2] = half4(s[8], s[9], s[10], s[11]);
        v[3] = half4(s[12], s[13], s[14], s[15]);
        v[4] = half4(s[16], s[17], s[18], s[19]);
        v[5] = half4(s[20], s[21], s[22], s[23]);
        v[6] = half4(s[24], s[25], s[26], s[27]);
        v[7] = half4(s[28], s[29], s[30], s[31]);
    };
    auto loadx = [&](int k0) {
        for (int it = tid; it < TM * TK; it += NTH) {
            const int m = it / TK, k = it - m * TK;
            xa[it] = (m < MX2_NTOK && k0 + k < int(a.n_in)) ? xh[ulong(m) * a.n_in + k0 + k] : half(0.0f);
        }
    };
    auto matmul = [&]() {
        auto pg = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        op.run(tA, tB, pg);
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) acc[i] += pg[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    };

    auto decode = [&](int u, int k0, thread half* w) {
        const int ua = (k0 >> 5) + (u & 15);          // the unit's index in its row
        if (ua * 32 < a.n_in)
            dec32(W + ulong(min(n0 + (u >> 4), a.n_out - 1)) * a.row_bytes, ua, w);
        else
            for (int j = 0; j < 32; ++j) w[j] = half(0.0f);
    };
    if constexpr (PF) {
        thread half wq[NU * 32];
        for (int i = 0; i < NU; ++i) decode(myu[i], 0, wq + i * 32);
        for (int c = 0; c < nchunks; ++c) {
            const int k0 = c * TK;
            for (int i = 0; i < NU; ++i) store4(wb + (myu[i] >> 4) * TK + ((myu[i] & 15) << 5), wq + i * 32);
            loadx(k0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // the next chunk's raw bytes are pulled into registers before the matmul is issued, so their latency
            // is covered by the matrix work
            if (c + 1 < nchunks) {
                const int k1 = (c + 1) * TK;
                for (int i = 0; i < NU; ++i) decode(myu[i], k1, wq + i * 32);
            }
            matmul();
        }
    } else {
        for (int c = 0; c < nchunks; ++c) {
            const int k0 = c * TK;
            for (int it = tid; it < UNITS; it += NTH) {
                thread half w[32];
                if ((it >> 5) * 32 < a.n_in)
                    dec32(W + ulong(min(n0 + (it >> 4), a.n_out - 1)) * a.row_bytes, (k0 >> 5) + (it & 15), w);
                else
                    for (int j = 0; j < 32; ++j) w[j] = half(0.0f);
                store4(wb + (it >> 4) * TK + ((it & 15) << 5), w);
            }
            loadx(k0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            matmul();
        }
    }
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(Y, dextents<int32_t, 2>(a.n_out, MX2_NTOK));
    acc.store(tY.slice(n0, 0));
}

#define MX2(TN, SG) template [[host_name("gemv_mx2_" #TN "_" #SG)]] kernel decltype(gemv_mx2<TN, SG>) gemv_mx2<TN, SG>;
MX2(16, 1) MX2(16, 2) MX2(16, 4)
// TN = 32 is dropped: 32 rows x 512 halves is 32 KB of threadgroup memory on its own, and the pipeline reports
// "Threadgroup memory size (40960) exceeds the maximum threadgroup memory allowed (32768)" once the x slice is added.
