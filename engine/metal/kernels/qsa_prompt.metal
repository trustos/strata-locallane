// metal/kernels/qsa_prompt.metal - QSA attention for a PROMPT chunk on the matrix units (after qsa.metal: QH, QKV, QD,
// QBUDGET, QCH, QsaArgs).  The same split-K partials as qsa_attn (part [t][chunk][QH][QD + 2]: acc, then m, l), so
// qsa_merge is unchanged; per (chunk of QCH = 64 selected cells, kv head g, token t) one simdgroup:
//   S[12 x 64] = Qh[12 x 256] . K^T / 16      single-simdgroup matmul2d, K (int8 * fp16 scale per 64) decoded into
//                                             the right-input cooperative tensor, 32 dims a step
//   per head: m = max, p = exp(s - m), l = sum p (fp32, through threadgroup memory), P -> fp16
//   acc[12 x 256] = P[12 x 64] . V[64 x 256]  four 64-dim matmuls, V decoded into the right input
// The operands are fp16 (q rounded from fp32; k, v = int8 * scale rounded): to rounding of qsa_attn's fp32.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#ifndef STRATA_COOP_K4
#define STRATA_COOP_K4
// function constant 7: the right-input cooperative tensor holds runs of 4 consecutive k at one n per lane (the M5's
// layout; tests/coop_layout).  false (the M4: runs of 2 n at one k): every element decoded on its own.
constant bool COOP_K4 [[function_constant(7)]];
constant bool coop_k4 = is_function_constant_defined(COOP_K4) ? COOP_K4 : true;
#endif

// a bisection probe (function constant 8): stop at stage n and write m = n (1: after the ids, 2: after S, 3: after
// the softmax); 0 = normal
constant int QSA_STOP [[function_constant(8)]];
constant int qsa_stop = is_function_constant_defined(QSA_STOP) ? QSA_STOP : 0;

// R9 of docs/METAL_READ2_SPEC.md (STRATA_METAL_QSA_KVH=1), function constant 9: kq / vq are the layer's K / V rows
// already decoded to fp16 by qsa_kv_h below (int8 * scale rounded to fp16, the very expression this kernel decodes per
// element otherwise), so the operands, and with them the partials, are bit for bit the same; ksc and the V scales are
// then not read.  Undefined or false: the int8 rows, decoded here.
constant bool QSA_KVH [[function_constant(9)]];
constant bool qsa_kvh = is_function_constant_defined(QSA_KVH) && QSA_KVH;

// grid (chunks, QKV, n_tok), 32 threads.  qh: the q heads as fp16 [t][QH][QD] (qcur rounded).
kernel void qsa_attn_mm(device const half* qh [[buffer(0)]], device const char* kq [[buffer(1)]],
                        device const char* vq [[buffer(2)]], device const half* ksc [[buffer(3)]],
                        device const half* vsc [[buffer(4)]], device const int* ids [[buffer(5)]],
                        device float* part [[buffer(6)]], constant QsaArgs& a [[buffer(7)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int HPG = QH / QKV, NCH = (QBUDGET + QCH - 1) / QCH;
    threadgroup float s[16 * QCH];
    threadgroup half p[16 * QCH];
    threadgroup int cid[QCH];
    threadgroup half vs[QCH][4];
    const int chunk = int(tg.x), g = int(tg.y), t = int(tg.z);
    const uint n_kv = a.pos0 + uint(t) + 1, width = min(n_kv, uint(QBUDGET));
    const int c0 = chunk * QCH;
    device float* pp = part + ((uint(t) * NCH + chunk) * QH + g * HPG) * (QD + 2);
    if (uint(c0) >= width) {
        if (lane < HPG) { pp[lane * (QD + 2) + QD] = -INFINITY; pp[lane * (QD + 2) + QD + 1] = 0.0f; }
        return;
    }
    const int nc = min(QCH, int(width) - c0);
    for (int c = lane; c < QCH; c += 32) {
        const int id = c < nc ? ids[t * QBUDGET + c0 + c] : -1;
        cid[c] = id;
#ifndef QSA_V4
        if (!qsa_kvh)
            for (int j = 0; j < 4; ++j) vs[c][j] = id >= 0 ? vsc[(uint(id) * QKV + g) * 4 + j] : half(0.0f);
#endif
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (qsa_stop == 1) { if (lane < HPG) { pp[lane * (QD + 2) + QD] = 1.0f; pp[lane * (QD + 2) + QD + 1] = 1.0f; } return; }
    // ---- S = Q K^T
    {
        constexpr auto desc = matmul2d_descriptor(16, QCH, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ((device half*)qh + (uint(t) * QH + g * HPG) * QD,
                                                                   dextents<int32_t, 2>(QD, HPG));
        auto rk = op.template get_right_input_cooperative_tensor<half, half, float>();
        auto tA = tQ.template slice<32, 16>(0, 0);
        auto acc = op.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tA)>, __tensor_ops_detail::__remove_addrspace_t<decltype(rk)>, float>();
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        for (int k0 = 0; k0 < QD; k0 += 32) {
            if (!coop_k4) {
                for (uint16_t i = 0; i < rk.get_capacity(); ++i) {
                    const auto ix = rk.get_multidimensional_index(i);
                    const int k = k0 + ix[0], id = cid[ix[1]];
                    // the row is clamped and the select is on the value: a select with the device load in the arm
                    // loses the threadgroup on the M1 (macOS 26, measured); the discarded value cannot matter
                    const uint row = uint(max(id, 0)) * QKV + g;
#ifdef QSA_K4
                    const half v = qsa_kvh ? ((device const half*)kq)[row * QD + k]
                                           : half(q4_at((device const uchar*)kq + row * Q4ROW, k));
#else
                    const half v = qsa_kvh ? ((device const half*)kq)[row * QD + k]
                                           : half(float(kq[row * QD + k]) * float(ksc[row * 4 + (k >> 6)]));
#endif
                    rk[i] = id >= 0 ? v : half(0.0f);
                }
            } else
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < rk.get_capacity(); i += 4) {
                const auto ix = rk.get_multidimensional_index(i);
                const int k = k0 + ix[0], c = ix[1], id = cid[c];
                half4 w = half4(0.0h);
                if (id >= 0) {
                    const uint row = uint(id) * QKV + g;
                    if (qsa_kvh) {
                        w = *(device const half4*)((device const half*)kq + row * QD + k);
                    } else {
#ifdef QSA_K4
                        float sc;
                        const float4 c4 = q4_at4((device const uchar*)kq + row * Q4ROW, k, sc);
                        w = half4(c4 * sc);
#else
                        const char4 q4 = *(device const char4*)(kq + row * QD + k);
                        w = half4(float4(q4) * float(ksc[row * 4 + (k >> 6)]));
#endif
                    }
                }
                rk[i] = w.x; rk[i + 1] = w.y; rk[i + 2] = w.z; rk[i + 3] = w.w;
            }
            tA = tQ.template slice<32, 16>(k0, 0);
            op.run(tA, rk, acc);
        }
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(s, dextents<int32_t, 2>(QCH, 16));
        acc.store(tS);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (qsa_stop == 2) { if (lane < HPG) { pp[lane * (QD + 2) + QD] = 2.0f; pp[lane * (QD + 2) + QD + 1] = 1.0f; } return; }
    // ---- softmax pieces per head (lane = head for the reductions; 12 heads)
    float mh = -INFINITY, lh = 0.0f;
    if (lane < HPG) {
        for (int c = 0; c < nc; ++c) mh = max(mh, s[lane * QCH + c] * 0.0625f);
        for (int c = 0; c < QCH; ++c) {
            const float e = c < nc ? exp(s[lane * QCH + c] * 0.0625f - mh) : 0.0f;
            lh += e;
            p[lane * QCH + c] = half(e);
        }
    } else if (lane < 16) {
        for (int c = 0; c < QCH; ++c) p[lane * QCH + c] = half(0.0f);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (qsa_stop == 3) { if (lane < HPG) { pp[lane * (QD + 2) + QD] = 3.0f; pp[lane * (QD + 2) + QD + 1] = 1.0f; } return; }
    // ---- acc = P V, 64 dims at a time
    {
        // K = 32 cells a run (two runs a 64-cell chunk): K = 64 runs compute garbage on the M4
        constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(p, dextents<int32_t, 2>(QCH, 16));
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tO(pp, dextents<int32_t, 2>(QD + 2, HPG));
        for (int d0 = 0; d0 < QD; d0 += 64) {
            auto rv = op.template get_right_input_cooperative_tensor<half, half, float>();
            auto tPh = tP.template slice<32, 16>(0, 0);
            auto acc = op.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tPh)>, __tensor_ops_detail::__remove_addrspace_t<decltype(rv)>, float>();
            for (uint16_t i = 0; i < acc.get_capacity(); ++i)
                if (acc.is_valid_element(i)) acc[i] = 0.0f;
            for (int c0 = 0; c0 < QCH; c0 += 32) {
#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < rv.get_capacity(); ++i) {
                    const auto ix = rv.get_multidimensional_index(i);   // (cell, dim)
                    const int c = c0 + ix[0], d = d0 + ix[1], id = cid[c];
                    const uint row = uint(max(id, 0)) * QKV + g;   // clamped, as in the S fill above
#ifdef QSA_V4
                    const half v = qsa_kvh ? ((device const half*)vq)[row * QD + d]
                                           : half(q4_at((device const uchar*)vq + row * Q4ROW, d));
#else
                    const half v = qsa_kvh ? ((device const half*)vq)[row * QD + d]
                                           : half(float(vq[row * QD + d]) * float(vs[c][d >> 6]));
#endif
                    rv[i] = id >= 0 ? v : half(0.0f);
                }
                tPh = tP.template slice<32, 16>(c0, 0);
                op.run(tPh, rv, acc);
            }
            if (qsa_stop == 4) {   // the bisection: the old direct store into the 258-float rows
                auto mO = tO.slice(d0, 0);
                acc.store(mO);
                continue;
            }
            // through threadgroup memory (s is free now): a matmul2d store into rows of QD + 2 floats loses the
            // whole threadgroup on the M4
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tT(s, dextents<int32_t, 2>(64, 16));
            simdgroup_barrier(mem_flags::mem_threadgroup);
            acc.store(tT);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int it = lane; it < HPG * 64; it += 32) pp[(it >> 6) * (QD + 2) + d0 + (it & 63)] = s[it];
        }
    }
    if (lane < HPG) { pp[lane * (QD + 2) + QD] = mh; pp[lane * (QD + 2) + QD + 1] = lh; }
}

// R9 (STRATA_METAL_QSA_KVH=1): a QSA layer's K and V cache rows [0, nrow) (row = cell * QKV + kv head) as fp16, with
// qsa_attn_mm's own decode (K: half4(float4(int8) * scale); V: half(float(int8) * scale) an element; the scale an
// fp16 per 64 dims), 4 elements a thread: once a layer and prompt piece instead of once per selected cell and query
// token.  grid ceil(nrow * QD / 4 / 256) x 256.
kernel void qsa_kv_h(device const char* kq [[buffer(0)]], device const char* vq [[buffer(1)]],
                     device const half* ksc [[buffer(2)]], device const half* vsc [[buffer(3)]], device half* kh [[buffer(4)]],
                     device half* vh [[buffer(5)]], constant uint& nrow [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
    const uint e = gid * 4, row = e / QD, k = e % QD;
    if (row >= nrow) return;
#ifdef QSA_K4
    {
        float sc;
        const float4 c4 = q4_at4((device const uchar*)kq + row * Q4ROW, int(k), sc);
        *(device half4*)(kh + e) = half4(c4 * sc);
    }
#else
    *(device half4*)(kh + e) = half4(float4(*(device const char4*)(kq + e)) * float(ksc[row * 4 + (k >> 6)]));
#endif
#ifdef QSA_V4
    {
        float sc;
        const float4 c4 = q4_at4((device const uchar*)vq + row * Q4ROW, int(k), sc);
        *(device half4*)(vh + e) = half4(half(c4.x * sc), half(c4.y * sc), half(c4.z * sc), half(c4.w * sc));
    }
#else
    const float vs = float(vsc[row * 4 + (k >> 6)]);
    const char4 v4 = *(device const char4*)(vq + e);
    *(device half4*)(vh + e) = half4(half(float(v4.x) * vs), half(float(v4.y) * vs), half(float(v4.z) * vs), half(float(v4.w) * vs));
#endif
}

// M1 of docs/METAL_READ2_SPEC.md (STRATA_METAL_QSA_MERGE_H=1), the prompt path only: qsa_merge's arithmetic (qsa.metal)
// with only the first plane written, and as fp16 - what act_f16 made of that plane for attn_output's GEMM - so the
// merge and act_f16 in one pass, and the other planes and the sums (the decode GEMV's prepared activations, which the
// prompt chain never reads) not written.  xh [t][QH * QD].  grid (QH, n_tok) x 256 (QD).
// (Upstream's qsa_merge_h, STRATA_PROMPT_MERGEH, is this same kernel - qsa_merge's y, as half, at [t][h][d], bitwise the halves
// act_f16 makes of qsa_merge's first plane; one definition serves both, with upstream's empty-row guard.)
kernel void qsa_merge_h(device const float* part [[buffer(0)]], device const float* qfull [[buffer(1)]],
                        device half* xh [[buffer(2)]], constant QsaArgs& a [[buffer(3)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
#ifdef QSA_V4
    threadgroup float rb[256];
#endif
    const int h = int(tg.x), t = int(tg.y);
    const int nchunks = (QBUDGET + QCH - 1) / QCH;
    const uint n_kv = a.pos0 + uint(t) + 1, width = min(n_kv, uint(QBUDGET));
    const int nc = int((width + QCH - 1) / QCH);
    device const float* pp = part + (uint(t) * nchunks * QH + uint(h)) * (QD + 2);
    float M = -INFINITY;
    for (int k = 0; k < nc; ++k) M = max(M, pp[k * QH * (QD + 2) + QD]);
    float L = 0.0f, o = 0.0f;
    for (int k = 0; k < nc; ++k) {
        device const float* q = pp + k * QH * (QD + 2);
        const float e = exp(q[QD] - M);
        L = fma(q[QD + 1], e, L);
        o = fma(q[tid], e, o);
    }
    o = (L > 0.0f) ? o / L : 0.0f;   // an empty row (M stays -INFINITY) makes exp(-inf - -inf) NaN; see qsa.metal
#ifdef QSA_V4
    o = fwht256(o, rb, tid, tid & 31);   // the values were stored rotated
#endif
    const float gate = qfull[(t * QH + h) * 2 * QD + QD + tid];
    const float y = o * (1.0f / (1.0f + exp(-gate)));
    xh[uint(t) * (QH * QD) + uint(h) * QD + tid] = half(y);
}

// D2 (oMLX #4020's shape; STRATA_METAL_QSA_1P=1): the whole QSA attention of a (kv head g, token t) in one
// threadgroup over R9's fp16 K/V rows (qsa_kv_h), no partials and no merge: the selected cells in chunks of 64 with an
// online softmax, then qsa_merge_h's finish (/ l, the rotation back under QSA_V4, * sigmoid(gate), fp16).  4 simdgroups:
//   S[12 x 64]: simdgroup s takes cells 32 (s & 1) .. +31 over dims 128 (s >> 1) .. +127 (16x32x32 matmuls, 4 K steps);
//               a cell's score is the two dim halves' sum
//   softmax:    8 threads a head row, 8 cells each (max and sum by xor shuffles); P -> fp16 as qsa_attn_mm
//   O[12 x 256]: simdgroup s owns dims 64 s .. 64 s + 63; each chunk's P V lands in a fresh accumulator, then
//               O = O * exp(m_old - m_new) + acc
// grid (QKV, n_tok), 128 threads.  Not bit for bit qsa_attn_mm + qsa_merge_h (one softmax pass instead of 33 merged).
kernel void qsa_attn_1p(device const half* qh [[buffer(0)]], device const half* kh [[buffer(1)]],
                        device const half* vh [[buffer(2)]], device const int* ids [[buffer(3)]],
                        device const float* qfull [[buffer(4)]], device half* xh [[buffer(5)]], constant QsaArgs& a [[buffer(6)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int HPG = QH / QKV;
    threadgroup float smem[16 * QD];   // the score quarters [4][16][32] in the loop, O [16][256] at the end (a 12-row
                                       // tensor for O's store gives NaN; and 14.6 KB instead of 18.75 was no faster)
    threadgroup half p[16 * QCH];
    threadgroup int cid[QCH];
    threadgroup float fac[16];
    threadgroup float* sp = smem;
    const int g = int(tg.x), t = int(tg.y);
    const uint n_kv = a.pos0 + uint(t) + 1, width = min(n_kv, uint(QBUDGET));
    const int nch = int((width + QCH - 1) / QCH);
    const int row = tid >> 3, sub = tid & 7;   // the softmax: head row, its eighth of the chunk
    float mrun = -INFINITY, lrun = 0.0f;
    constexpr auto dS = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dO = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ((device half*)qh + (uint(t) * QH + g * HPG) * QD,
                                                               dextents<int32_t, 2>(QD, HPG));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(p, dextents<int32_t, 2>(QCH, 16));
    auto rv = opO.template get_right_input_cooperative_tensor<half, half, float>();
    auto tPh = tP.template slice<32, 16>(0, 0);
    auto acc = opO.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tPh)>,
                                                               __tensor_ops_detail::__remove_addrspace_t<decltype(rv)>, float>();
    auto tot = opO.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tPh)>,
                                                               __tensor_ops_detail::__remove_addrspace_t<decltype(rv)>, float>();
    for (uint16_t i = 0; i < tot.get_capacity(); ++i)
        if (tot.is_valid_element(i)) tot[i] = 0.0f;
    const int cs = (sg & 1) * 32, ds = (sg >> 1) * 128, d0 = sg * 64;
    const uint gq = uint(g);
    for (int ch = 0; ch < nch; ++ch) {
        const int c0 = ch * QCH, nc = min(QCH, int(width) - c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);   // the last chunk's P V has read cid and p
        if (tid < QCH) cid[tid] = tid < nc ? ids[t * QBUDGET + c0 + tid] : -1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // ---- this simdgroup's quarter of S: cells cs .. cs + 31, dims ds .. ds + 127
        {
            auto rk = opS.template get_right_input_cooperative_tensor<half, half, float>();
            auto tA = tQ.template slice<32, 16>(ds, 0);
            auto s = opS.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tA)>,
                                                                     __tensor_ops_detail::__remove_addrspace_t<decltype(rk)>, float>();
            for (uint16_t i = 0; i < s.get_capacity(); ++i)
                if (s.is_valid_element(i)) s[i] = 0.0f;
            for (int k0 = ds; k0 < ds + 128; k0 += 32) {
                if (!coop_k4) {
                    for (uint16_t i = 0; i < rk.get_capacity(); ++i) {
                        const auto ix = rk.get_multidimensional_index(i);
                        const int k = k0 + ix[0], id = cid[cs + ix[1]];
                        rk[i] = id < 0 ? half(0.0f) : kh[(uint(id) * QKV + gq) * QD + k];
                    }
                } else
#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < rk.get_capacity(); i += 4) {
                    const auto ix = rk.get_multidimensional_index(i);
                    const int k = k0 + ix[0], id = cid[cs + ix[1]];
                    const half4 w = id < 0 ? half4(0.0h) : *(device const half4*)(kh + (uint(id) * QKV + gq) * QD + k);
                    rk[i] = w.x; rk[i + 1] = w.y; rk[i + 2] = w.z; rk[i + 3] = w.w;
                }
                tA = tQ.template slice<32, 16>(k0, 0);
                opS.run(tA, rk, s);
            }
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sp + sg * 16 * 32, dextents<int32_t, 2>(32, 16));
            s.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // ---- the online softmax: thread (row, sub) takes cells 8 sub .. 8 sub + 7 of head row `row`
        {
            float v[8];
            float m = -INFINITY;
            for (int j = 0; j < 8; ++j) {
                const int c = sub * 8 + j, h = c >> 5, cc = c & 31;
                v[j] = (sp[(h * 16 + row) * 32 + cc] + sp[((h + 2) * 16 + row) * 32 + cc]) * 0.0625f;
                if (c < nc) m = max(m, v[j]);
            }
            for (ushort o = 1; o < 8; o <<= 1) m = max(m, simd_shuffle_xor(m, o));
            const float mnew = max(mrun, m);
            const float f = row < HPG ? exp(mrun - mnew) : 0.0f;
            float l = 0.0f;
            for (int j = 0; j < 8; ++j) {
                const int c = sub * 8 + j;
                const float e = row < HPG && c < nc ? exp(v[j] - mnew) : 0.0f;
                l += e;
                p[row * QCH + c] = half(e);
            }
            for (ushort o = 1; o < 8; o <<= 1) l += simd_shuffle_xor(l, o);
            lrun = lrun * f + l;
            mrun = mnew;
            if (sub == 0) fac[row] = f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // ---- acc = P V over this simdgroup's 64 dims, then O = O f + acc
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        for (int k0 = 0; k0 < QCH; k0 += 32) {   // K = 32 cells a run (K = 64 is wrong on the M4)
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < rv.get_capacity(); ++i) {
                const auto ix = rv.get_multidimensional_index(i);   // (cell, dim)
                const int c = k0 + ix[0], d = d0 + ix[1], id = cid[c];
                rv[i] = id < 0 ? half(0.0f) : vh[(uint(id) * QKV + gq) * QD + d];
            }
            tPh = tP.template slice<32, 16>(k0, 0);
            opO.run(tPh, rv, acc);
        }
        for (uint16_t i = 0; i < tot.get_capacity(); ++i)
            if (tot.is_valid_element(i)) {
                const auto ix = tot.get_multidimensional_index(i);   // (dim, row)
                tot[i] = fma(tot[i], fac[ix[1]], acc[i]);
            }
    }
    // ---- qsa_merge_h's finish: O / l, rotated back under QSA_V4, * sigmoid(gate), fp16
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sub == 0) fac[row] = lrun;
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOut(smem, dextents<int32_t, 2>(QD, 16));
    auto tOs = tOut.template slice<64, 16>(d0, 0);
    tot.store(tOs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // simdgroup s finishes head rows s, s + 4, s + 8; lane holds dims 8 lane .. 8 lane + 7
    for (int r = sg; r < HPG; r += 4) {
        float x[8];
        const float il = 1.0f / fac[r];
        for (int j = 0; j < 8; ++j) x[j] = smem[r * QD + lane * 8 + j] * il;
#ifdef QSA_V4
        // H x / 16 (fwht256's transform): strides 1, 2, 4 within the lane, 8 .. 128 across lanes
        for (int j = 0; j < 8; ++j) x[j] *= 0.0625f;
        for (int h = 1; h < 8; h <<= 1)
            for (int j = 0; j < 8; ++j)
                if (!(j & h)) { const float u = x[j], w = x[j + h]; x[j] = u + w; x[j + h] = u - w; }
        for (ushort h = 1; h < 32; h <<= 1)
            for (int j = 0; j < 8; ++j) {
                const float y = simd_shuffle_xor(x[j], h);
                x[j] = (lane & h) ? y - x[j] : x[j] + y;
            }
#endif
        const uint hh = uint(g * HPG + r);
        for (int j = 0; j < 8; ++j) {
            const uint d = uint(lane * 8 + j);
            const float gate = qfull[(uint(t) * QH + hh) * 2 * QD + QD + d];
            xh[uint(t) * (QH * QD) + hh * QD + d] = half(x[j] * (1.0f / (1.0f + exp(-gate))));
        }
    }
}

// qcur (fp32) -> fp16 for qsa_attn_mm
kernel void qsa_q_f16(device const float* q [[buffer(0)]], device half* qh [[buffer(1)]], constant uint& n [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid < n) qh[gid] = half(q[gid]);
}

// qsa_score as a GEMM (fp32 operands, so the selection sees qsa_score's values to fp32 rounding): S[(t, h)][b] =
// qidx[t][h] . pooled[b] for 16 tokens x IH heads (64 rows) by 64 blocks a threadgroup; the epilogue sums relu over
// the heads.  The tail block n_bid (the `dead` key, + 1e9 when it has cells) and blocks past it are left to the
// scalar path: the tail is scored here by one simdgroup a token; blocks > n_bid are not written (qsa_topk reads
// b <= n_bid).  grid (ceil(max blocks / 64), ceil(T / 16)), 128 threads.
kernel void qsa_score_mm(device const float* qidx [[buffer(0)]], device const float* pooled [[buffer(1)]],
                         device const float* dead [[buffer(2)]], device float* scores [[buffer(3)]],
                         constant QsaArgs& a [[buffer(4)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float ot[64 * 64];
    const int b0 = int(tg.x) * 64, t0 = int(tg.y) * 16;
    const uint nb_all = (a.pos0 + a.n_tok) / 4 + 1;   // blocks any token of the chunk can score
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tQ((device float*)qidx, dextents<int32_t, 2>(ID, int(a.n_tok) * IH));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tK((device float*)pooled, dextents<int32_t, 2>(ID, int(nb_all)));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(ot, dextents<int32_t, 2>(64, 64));
    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tQ.slice(0, t0 * IH);
    auto mB = tK.slice(0, b0);
    op.run(mA, mB, tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint stride = a.max_cells / 4 + 2;
    for (int idx = tid; idx < 16 * 64; idx += 128) {
        const int tt = idx >> 6, j = idx & 63, t = t0 + tt, b = b0 + j;
        if (t >= int(a.n_tok)) continue;
        const uint n_kv = a.pos0 + uint(t) + 1, n_bid = n_kv >> 2;
        if (uint(b) >= n_bid) continue;
        float s = 0.0f;
        for (int h = 0; h < IH; ++h) s += max(ot[(tt * IH + h) * 64 + j], 0.0f);
        scores[uint(t) * stride + b] = s;
    }
    // the tail block of each token in this threadgroup's block range (the first column threadgroup does it)
    if (tg.x == 0)
        for (int tt = sg; tt < 16; tt += 4) {
            const int t = t0 + tt;
            if (t >= int(a.n_tok)) break;
            const uint n_kv = a.pos0 + uint(t) + 1, n_bid = n_kv >> 2;
            float k[4];
            for (int i = 0; i < 4; ++i) k[i] = dead[lane + 32 * i];
            float s = 0.0f;
            for (int h = 0; h < IH; ++h) {
                float d = 0.0f;
                for (int i = 0; i < 4; ++i) d = fma(qidx[(t * IH + h) * ID + lane + 32 * i], k[i], d);
                d = simd_sum(d);
                s += max(d, 0.0f);
            }
            if ((n_kv & 3) != 0) s += 1e9f;
            if (lane == 0) scores[uint(t) * stride + n_bid] = s;
        }
}

// qsa_flash: the whole attention of a (kv head g, token t) in one threadgroup (no split-K partials, no merge): the
// width selected cells in chunks of 64 with an online softmax; 4 simdgroups, simdgroup s owns dims 64 s .. 64 s + 63
// (its slice of S's K sum and its 64 output dims).  Out: xq = (acc / l) * sigmoid(gate) as fp16 (attn_output's GEMM
// operand).  grid (QKV, n_tok), 128 threads.  Not with 4-bit K/V (its output is not rotated back): the host then
// takes the v1 path (qsa_attn + qsa_merge).
#if !defined(QSA_K4) && !defined(QSA_V4)
kernel void qsa_flash(device const half* qh [[buffer(0)]], device const char* kq [[buffer(1)]],
                      device const char* vq [[buffer(2)]], device const half* ksc [[buffer(3)]],
                      device const half* vsc [[buffer(4)]], device const int* ids [[buffer(5)]],
                      device const float* qfull [[buffer(6)]], device half* xqh [[buffer(7)]], constant QsaArgs& a [[buffer(8)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int HPG = QH / QKV;
    threadgroup float sp[4][16 * QCH];
    threadgroup half p[16 * QCH];
    threadgroup int cid[QCH];
    threadgroup float vs[QCH];
    threadgroup float fac[16], lsum[16], mrun[16];
    const int g = int(tg.x), t = int(tg.y);
    const uint n_kv = a.pos0 + uint(t) + 1, width = min(n_kv, uint(QBUDGET));
    const int nch = int((width + QCH - 1) / QCH);
    if (tid < 16) { mrun[tid] = -INFINITY; lsum[tid] = 0.0f; }
    constexpr auto dS = matmul2d_descriptor(16, QCH, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dO = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ((device half*)qh + (uint(t) * QH + g * HPG) * QD,
                                                               dextents<int32_t, 2>(QD, HPG));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(p, dextents<int32_t, 2>(QCH, 16));
    auto rv = opO.template get_right_input_cooperative_tensor<half, half, float>();
    auto tPh = tP.template slice<32, 16>(0, 0);
    auto acc = opO.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tPh)>,
                                                               __tensor_ops_detail::__remove_addrspace_t<decltype(rv)>, float>();
    // (a second destination tensor, not a copy of acc: the MetalPerformancePrimitives headers of macOS 26.3 cannot copy a
    // cooperative tensor - "cannot initialize a parameter of type 'void *' with an rvalue of type 'const void *'", #2323;
    // tot is zeroed right below, so the copy was only there for its type)
    auto tot = opO.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tPh)>,
                                                               __tensor_ops_detail::__remove_addrspace_t<decltype(rv)>, float>();   // the running output; acc takes one chunk (fresh each chunk: on the M4 a run does not accumulate
                      // into elements rescaled in place)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) tot[i] = 0.0f;
    const int d0 = sg * 64;
    for (int ch = 0; ch < nch; ++ch) {
        const int c0 = ch * QCH, nc = min(QCH, int(width) - c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < QCH) {
            const int id = tid < nc ? ids[t * QBUDGET + c0 + tid] : -1;
            cid[tid] = id;
            vs[tid] = id >= 0 ? float(vsc[(uint(id) * QKV + g) * 4 + sg * 0]) : 0.0f;   // (per-simdgroup scale below)
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // S partial over this simdgroup's 64 dims
        {
            auto rk = opS.template get_right_input_cooperative_tensor<half, half, float>();
            auto tA = tQ.template slice<32, 16>(d0, 0);
            auto s = opS.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tA)>,
                                                                     __tensor_ops_detail::__remove_addrspace_t<decltype(rk)>, float>();
            for (uint16_t i = 0; i < s.get_capacity(); ++i)
                if (s.is_valid_element(i)) s[i] = 0.0f;
            for (int k0 = d0; k0 < d0 + 64; k0 += 32) {
                if (!coop_k4) {
                    for (uint16_t i = 0; i < rk.get_capacity(); ++i) {
                        const auto ix = rk.get_multidimensional_index(i);
                        const int k = k0 + ix[0], id = cid[ix[1]];
                        const uint row = uint(max(id, 0)) * QKV + g;   // clamped, as in qsa_attn_mm
                        const float v = float(kq[row * QD + k]) * float(ksc[row * 4 + (k >> 6)]);
                        rk[i] = id >= 0 ? half(v) : half(0.0f);
                    }
                } else
#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < rk.get_capacity(); i += 4) {
                    const auto ix = rk.get_multidimensional_index(i);
                    const int k = k0 + ix[0], c = ix[1], id = cid[c];
                    half4 w = half4(0.0h);
                    if (id >= 0) {
                        const uint row = uint(id) * QKV + g;
                        const char4 q4 = *(device const char4*)(kq + row * QD + k);
                        w = half4(float4(q4) * float(ksc[row * 4 + (k >> 6)]));
                    }
                    rk[i] = w.x; rk[i + 1] = w.y; rk[i + 2] = w.z; rk[i + 3] = w.w;
                }
                tA = tQ.template slice<32, 16>(k0, 0);
                opS.run(tA, rk, s);
            }
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sp[sg], dextents<int32_t, 2>(QCH, 16));
            s.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // online softmax per head row: simdgroup 0, lane = row
        if (sg == 0 && lane < 16) {
            if (lane < HPG) {
                float m = mrun[lane];
                for (int c = 0; c < nc; ++c) {
                    const int q = lane * QCH + c;
                    m = max(m, (((sp[0][q] + sp[1][q]) + (sp[2][q] + sp[3][q])) * 0.0625f));
                }
                const float f = exp(mrun[lane] - m);
                float l = lsum[lane] * f;
                for (int c = 0; c < QCH; ++c) {
                    const int q = lane * QCH + c;
                    const float e = c < nc ? exp(((sp[0][q] + sp[1][q]) + (sp[2][q] + sp[3][q])) * 0.0625f - m) : 0.0f;
                    l += e;
                    p[q] = half(e);
                }
                mrun[lane] = m;
                lsum[lane] = l;
                fac[lane] = f;
            } else {
                for (int c = 0; c < QCH; ++c) p[lane * QCH + c] = half(0.0f);
                fac[lane] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // rescale this simdgroup's accumulator rows, then acc += P V over its 64 dims
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        for (int c0 = 0; c0 < QCH; c0 += 32) {   // K = 32 cells a run (K = 64 is wrong on the M4)
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < rv.get_capacity(); ++i) {
                const auto ix = rv.get_multidimensional_index(i);   // (cell, dim)
                const int c = c0 + ix[0], d = d0 + ix[1], id = cid[c];
                const uint row = uint(max(id, 0)) * QKV + g;   // clamped, as in qsa_attn_mm
                const float v = float(vq[row * QD + d]) * float(vsc[row * 4 + sg]);
                rv[i] = id >= 0 ? half(v) : half(0.0f);
            }
            tPh = tP.template slice<32, 16>(c0, 0);
            opO.run(tPh, rv, acc);
        }
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) tot[i] = fma(tot[i], fac[acc.get_multidimensional_index(i)[1]], acc[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) {
            const auto ix = acc.get_multidimensional_index(i);   // (dim, row)
            const int h = ix[1], d = d0 + ix[0];
            if (h < HPG) {
                const int hh = g * HPG + h;
                const float gate = qfull[(uint(t) * QH + hh) * 2 * QD + QD + d];
                // lsum starts at 0 and is only advanced by the online-softmax step, whose rescale is exp(mrun - m).
                // With no finite score in the row (mrun and m both -INFINITY) that is exp(NaN), so lsum stays 0 or
                // becomes NaN and this divide writes a canonical qNaN into xqh and from there into the residual.
                // An empty row attends to nothing, so zero is the answer the rest of the path expects.
                const float ls = lsum[h];
                xqh[(uint(t) * QH + hh) * QD + d] = half((ls > 0.0f ? tot[i] / ls : 0.0f) * (1.0f / (1.0f + exp(-gate))));
            }
        }
}
#endif
