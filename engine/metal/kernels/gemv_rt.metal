// metal/kernels/gemv_rt.metal - register-tiled GEMV for windows of 1..8 tokens (after quant.metal, units.metal).
//
// gemv.metal decodes one weight unit for NR rows and then, for every token, loads that token's x slice for the unit
// and combines: NR rows share an x load, so a row pays UNIT floats of x per UNIT weights it reads. Here the unit is
// decoded in chunks of CH weights for NR rows, and each chunk's x slice is loaded once and applied to all NR rows:
// an x load per weight becomes 1/CH of one, with the decode kept small (CH codes live, not UNIT * NR).
//
// The tile shape is gemv's: SG simdgroups, KS of them split the row's units (KS = 1: no split), LPR lanes of a
// simdgroup share a row, 32/LPR rows side by side, each lane holding NR rows.  For a token the sum is, in the same
// order as gemv.metal, unit_combine over u = u0 + li, u0 + li + LPR, ... < u1, then lane_sum<LPR>, then the KS
// partials added for k = 0..KS-1.  So a token's bits depend only on the format, LPR and KS - not on NR, CH, SG or
// how many tokens share the window: gemv_rt_<F>_<LPR>_<NR>_<SG>_<KS>_<CH> is bitwise gemv_<F>_<LPR>_<NR>_<SG>_<KS>,
// and with the same LPR and KS it is bitwise the engine's solo tile too.
// Registers: CH codes per row (CH = 8: 8 * NR), the chunk's x slice in float4s (RT_NTOK * CH/4), NR scales and the
// per-token offset sums.  CH = 8 is the sweet spot for the 32-unit formats (Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, Q4_0,
// IQ4_NL, IQ4_XS); the 16-unit formats (BF16, Q2_0, IQ3_S) use CH = UNIT.

struct GemvRTArgs {
    uint n_in;
    uint n_out;
    uint n_tok;
    uint row_bytes;
    uint x_stride;   // floats between tokens' x rows
    uint y_stride;   // floats between tokens' y rows
};

constant int RT_NTOK [[function_constant(1)]];  // tokens of the window (1..8): the token loops are specialised


// A lane's NR rows are contiguous, so one unit's codes sit at stride row_bytes and the same word offset: decode
// them with a strided decoder into q[r][j] (the codes in the order unit_combine reads them).  The x slice for a
// token is gathered into xs[UNIT] once (the formats whose codes are read in place need it pre-scaled, so the slice
// is not contiguous in memory), then each chunk of CH codes is multiplied by that token's xs chunk for all NR rows.
template <int F, int NR>
static inline void dec_rows(device const uchar* rp[NR], int u, threadgroup const uint* tab,
                            thread float q[NR][fmt<F>::UNIT], thread float4 sc[NR]) {
    constexpr int UNIT = fmt<F>::UNIT, UPB = fmt<F>::QK / UNIT, H = UNIT / 2;
    device const uchar* b = rp[0] + (u / UPB) * fmt<F>::BB;
    const int ui = u % UPB;
    if constexpr (F == T_Q4_K || F == T_Q5_K) {
        const int c = (u >> 1) & 3, m = u & 1;
        (void)0;
        device const uint* qp = (device const uint*)(b + (F == T_Q4_K ? 16 : 48) + 32 * c + 16 * m);
        device const uint* hp = (device const uint*)(b + (F == T_Q5_K ? 16 : 0) + 16 * m);
        for (int r = 0; r < NR; ++r) {
            device const uchar* br = rp[r] + (u / UPB) * fmt<F>::BB;
            device const uint* qr = (device const uint*)(br + (F == T_Q4_K ? 16 : 48) + 32 * c + 16 * m);
            device const uint* hr = (device const uint*)(br + (F == T_Q5_K ? 16 : 0) + 16 * m);
            const float d = rdh(br), dm = rdh(br + 2);
            float s1, m1, s2, m2;
            scale_min_k4(2 * c, br + 4, s1, m1);
            scale_min_k4(2 * c + 1, br + 4, s2, m2);
            sc[r] = float4(d * s1, d * s2, dm * m1, dm * m2);
            for (int w = 0; w < 4; ++w) {
                const uint v = qr[w];
                if (F == T_Q4_K) {
                    bytes4(v & 0x0F0F0F0Fu, q[r] + 4 * w);
                    bytes4((v >> 4) & 0x0F0F0F0Fu, q[r] + 16 + 4 * w);
                } else {
                    const uint h = hr[w];
                    bytes4((v & 0x0F0F0F0Fu) | (((h >> (2 * c)) & 0x01010101u) << 4), q[r] + 4 * w);
                    bytes4(((v >> 4) & 0x0F0F0F0Fu) | (((h >> (2 * c + 1)) & 0x01010101u) << 4), q[r] + 16 + 4 * w);
                }
            }
        }
        (void)qp; (void)hp;
    } else if constexpr (F == T_Q6_K) {
        const int n = (u >> 2) & 1, m = (u >> 1) & 1, p = u & 1;
        for (int r = 0; r < NR; ++r) {
            device const uchar* br = rp[r] + (u >> 3) * 210;
            const float d = rdh(br + 208);
            const float d1 = d * float(((device const char*)(br + 192))[8 * n + m + 2 * p]);
            const float d2 = d * float(((device const char*)(br + 192))[8 * n + m + 2 * p + 4]);
            sc[r] = float4(d1, d2, 32.0f * d1, 32.0f * d2);
            device const ushort* ql = (device const ushort*)(br + 64 * n + 32 * p + 16 * m);
            device const ushort* qh = (device const ushort*)(br + 128 + 32 * n + 16 * m);
            for (int w = 0; w < 8; ++w) {
                const ushort l = ql[w], h = qh[w];
                bytes2((l & 0x0F0F) | (((h >> (2 * p)) & 0x0303) << 4), q[r] + 2 * w);
                bytes2(((l >> 4) & 0x0F0F) | (((h >> (2 * p + 4)) & 0x0303) << 4), q[r] + 16 + 2 * w);
            }
        }
    } else if constexpr (F == T_Q3_K) {
        const int n = (u >> 2) & 1, j = u & 3;
        const int hs = 4 * n + j;
        for (int r = 0; r < NR; ++r) {
            device const uchar* br = rp[r] + (u >> 3) * 110;
            const int i1 = 8 * n + 2 * j, i2 = i1 + 1;
            device const uchar* sb = br + 96;
            const int l1 = (i1 < 8 ? sb[i1] & 0xF : sb[i1 - 8] >> 4) | (((sb[8 + (i1 & 3)] >> (2 * (i1 >> 2))) & 3) << 4);
            const int l2 = (i2 < 8 ? sb[i2] & 0xF : sb[i2 - 8] >> 4) | (((sb[8 + (i2 & 3)] >> (2 * (i2 >> 2))) & 3) << 4);
            const float d = rdh(br + 108);
            sc[r] = float4(d * float(l1 - 32), d * float(l2 - 32), 4.0f * d * float(l1 - 32), 4.0f * d * float(l2 - 32));
            device const packed_ushort4* qv = (device const packed_ushort4*)(br + 32 + 32 * n);
            device const packed_ushort4* hv = (device const packed_ushort4*)br;
            ushort qq[16], hm[16];
            for (int v = 0; v < 4; ++v) {
                const ushort4 a4 = ushort4(qv[v]), h4 = ushort4(hv[v]);
                qq[4 * v] = a4.x; qq[4 * v + 1] = a4.y; qq[4 * v + 2] = a4.z; qq[4 * v + 3] = a4.w;
                hm[4 * v] = h4.x; hm[4 * v + 1] = h4.y; hm[4 * v + 2] = h4.z; hm[4 * v + 3] = h4.w;
            }
            for (int w = 0; w < 8; ++w) {
                bytes2(((qq[w] >> (2 * j)) & 0x0303) | (((hm[w] >> hs) & 0x0101) << 2), q[r] + 2 * w);
                bytes2(((qq[w + 8] >> (2 * j)) & 0x0303) | (((hm[w + 8] >> hs) & 0x0101) << 2), q[r] + 16 + 2 * w);
            }
        }
    } else if constexpr (F == T_Q8_0) {
        for (int r = 0; r < NR; ++r) {
            device const uchar* br = rp[r] + (u / UPB) * fmt<F>::BB;
            const float d = rdh(br);
            sc[r] = float4(d, d, 0.0f, 0.0f);
            device const ushort* p = (device const ushort*)(br + 2);
            for (int j = 0; j < 16; ++j) {
                const ushort v = p[j];
                q[r][2 * j] = float(as_type<char>(uchar(v & 255)));
                q[r][2 * j + 1] = float(as_type<char>(uchar(v >> 8)));
            }
        }
    } else if constexpr (F == T_Q4_0) {
        for (int r = 0; r < NR; ++r) {
            device const uchar* br = rp[r] + (u / UPB) * fmt<F>::BB;
            const float d = rdh(br);
            sc[r] = float4(d, d, 0.0f, 0.0f);
            device const ushort* p = (device const ushort*)(br + 2);
            for (int j = 0; j < 8; ++j) {
                const ushort v = p[j];
                q[r][2 * j] = float(v & 15) - 8.0f;
                q[r][2 * j + 16] = float((v >> 4) & 15) - 8.0f;
                q[r][2 * j + 1] = float((v >> 8) & 15) - 8.0f;
                q[r][2 * j + 17] = float(v >> 12) - 8.0f;
            }
        }
    } else if constexpr (F == T_Q5_0) {
        for (int r = 0; r < NR; ++r) {
            device const uchar* br = rp[r] + (u / UPB) * fmt<F>::BB;
            sc[r] = float4(rdh(br), rdh(br), 0.0f, 0.0f);
            const uint hb = rd32(br + 2);
            device const ushort* p = (device const ushort*)(br + 6);
            for (int j = 0; j < 8; ++j) {
                const ushort v = p[j];
                const int j0 = 2 * j, j1 = 2 * j + 1;
                q[r][j0] = float(int(v & 15) | int(((hb >> j0) & 1) << 4)) - 16.0f;
                q[r][j0 + 16] = float(int((v >> 4) & 15) | int(((hb >> (j0 + 16)) & 1) << 4)) - 16.0f;
                q[r][j1] = float(int((v >> 8) & 15) | int(((hb >> j1) & 1) << 4)) - 16.0f;
                q[r][j1 + 16] = float(int(v >> 12) | int(((hb >> (j1 + 16)) & 1) << 4)) - 16.0f;
            }
        }
    } else if constexpr (F == T_IQ4_NL || F == T_IQ4_XS) {
        for (int r = 0; r < NR; ++r) {
            device const uchar* br = rp[r] + (u / UPB) * fmt<F>::BB;
            device const ushort* p = (device const ushort*)(br + (F == T_IQ4_NL ? 2 : 8 + 16 * ui));
            if constexpr (F == T_IQ4_NL) sc[r] = float4(rdh(br), rdh(br), 0.0f, 0.0f);
            else {
                uint sh = *(device const ushort*)(br + 2);
                int ls = int((br[4 + (ui >> 1)] >> (4 * (ui & 1))) & 15) | int(((sh >> (2 * ui)) & 3) << 4);
                sc[r] = float4(rdh(br) * float(ls - 32), rdh(br) * float(ls - 32), 0.0f, 0.0f);
            }
            for (int j = 0; j < 8; ++j) {
                const ushort v = p[j];
                const half2 w0 = as_type<half2>(tab[v & 255]), w1 = as_type<half2>(tab[v >> 8]);
                q[r][2 * j] = float(w0.x);
                q[r][2 * j + 16] = float(w0.y);
                q[r][2 * j + 1] = float(w1.x);
                q[r][2 * j + 17] = float(w1.y);
            }
        }
    } else if constexpr (F == T_Q2_0) {
        for (int r = 0; r < NR; ++r) {
            device const uchar* br = rp[r] + (u >> 2) * 18;
            const float d = rdh(br);
            sc[r] = float4(d, d, d, 0.0f);
            device const ushort* p = (device const ushort*)(br + 2 + 4 * (u & 3));
            const ushort a = p[0], c = p[1];
            for (int j = 0; j < 8; ++j) {
                q[r][j] = float(a & ushort(3u << (2 * j)));
                q[r][8 + j] = float(c & ushort(3u << (2 * j)));
            }
        }
    } else if constexpr (F == T_Q2_0R) {
        for (int r = 0; r < NR; ++r) {
            device const uchar* br = rp[r] + (u >> 2) * 18;
            const float d = rdh(br);
            sc[r] = float4(d, d, 0.0f, 0.0f);
            device const ushort* p = (device const ushort*)(br + 2 + 4 * (u & 3));
            const ushort a = p[0], c = p[1];
            for (int j = 0; j < 8; ++j) {
                q[r][j] = float((a >> (2 * j)) & 3) - 1.0f;
                q[r][8 + j] = float((c >> (2 * j)) & 3) - 1.0f;
            }
        }
    } else if constexpr (F == T_BF16) {
        for (int r = 0; r < NR; ++r) {
            sc[r] = float4(1.0f, 1.0f, 0.0f, 0.0f);
            device const uint4* p = (device const uint4*)(rp[r] + 32 * u);
            const uint4 a = p[0], c = p[1];
            const uint v[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
            for (int k = 0; k < 8; ++k) {
                q[r][2 * k] = as_type<float>(v[k] << 16);
                q[r][2 * k + 1] = as_type<float>(v[k] & 0xFFFF0000u);
            }
        }
    } else if constexpr (F == T_F32) {
        for (int r = 0; r < NR; ++r) {
            sc[r] = float4(1.0f, 1.0f, 0.0f, 0.0f);
            device const float4* p = (device const float4*)(rp[r] + 64 * u);
            for (int k = 0; k < 4; ++k) {
                const float4 v = p[k];
                q[r][4 * k] = v.x; q[r][4 * k + 1] = v.y; q[r][4 * k + 2] = v.z; q[r][4 * k + 3] = v.w;
            }
        }
    } else {
        for (int r = 0; r < NR; ++r) Dec<F>::run(rp[r], u, q[r], sc[r], tab);
    }
    (void)H;
}

// one token's prepared x slice for unit u, gathered into xs[UNIT] (the order the decoders' codes arrive in)
template <int F>
static inline void xslice(device const float* xp, device const float* s16, int u, int s16n, thread float* xs,
                          thread float* xsum) {
    constexpr int UNIT = fmt<F>::UNIT;
    if constexpr (XKind<F>::K == XK_RAW) {
        device const float4* v = (device const float4*)(xp + u * UNIT);
        for (int k = 0; k < UNIT / 4; ++k) {
            const float4 a = v[k];
            xs[4 * k] = a.x; xs[4 * k + 1] = a.y; xs[4 * k + 2] = a.z; xs[4 * k + 3] = a.w;
        }
        xsum[0] = xsum[1] = 0.0f;
    } else if constexpr (F == T_Q2_0) {
        device const float4* v = (device const float4*)(xp + 16 * u);
        for (int k = 0; k < 4; ++k) {
            const float4 a = v[k];
            xs[4 * k] = a.x; xs[4 * k + 1] = a.y; xs[4 * k + 2] = a.z; xs[4 * k + 3] = a.w;
        }
        xsum[0] = s16[u]; xsum[1] = 0.0f;
    } else if constexpr (F == T_Q4_K || F == T_Q5_K) {
        const int p0 = 256 * (u >> 3) + 64 * ((u >> 1) & 3) + 16 * (u & 1);
        device const float4* v = (device const float4*)(xp + p0);
        for (int k = 0; k < 4; ++k) {
            const float4 a = v[k];
            xs[4 * k] = a.x; xs[4 * k + 1] = a.y; xs[4 * k + 2] = a.z; xs[4 * k + 3] = a.w;
        }
        v = (device const float4*)(xp + p0 + 32);
        for (int k = 0; k < 4; ++k) {
            const float4 a = v[k];
            xs[16 + 4 * k] = a.x; xs[16 + 4 * k + 1] = a.y; xs[16 + 4 * k + 2] = a.z; xs[16 + 4 * k + 3] = a.w;
        }
        xsum[0] = s16[p0 >> 4]; xsum[1] = s16[(p0 >> 4) + 2];
    } else if constexpr (F == T_Q6_K) {
        const int p0 = 256 * (u >> 3) + 128 * ((u >> 2) & 1) + 32 * (u & 1) + 16 * ((u >> 1) & 1);
        device const float4* v = (device const float4*)(xp + p0);
        for (int k = 0; k < 4; ++k) {
            const float4 a = v[k];
            xs[4 * k] = a.x; xs[4 * k + 1] = a.y; xs[4 * k + 2] = a.z; xs[4 * k + 3] = a.w;
        }
        v = (device const float4*)(xp + p0 + 64);
        for (int k = 0; k < 4; ++k) {
            const float4 a = v[k];
            xs[16 + 4 * k] = a.x; xs[16 + 4 * k + 1] = a.y; xs[16 + 4 * k + 2] = a.z; xs[16 + 4 * k + 3] = a.w;
        }
        xsum[0] = s16[p0 >> 4]; xsum[1] = s16[(p0 >> 4) + 4];
    } else {   // Q3_K: 32 contiguous, sums per 16
        device const float4* v = (device const float4*)(xp + 32 * u);
        for (int k = 0; k < 8; ++k) {
            const float4 a = v[k];
            xs[4 * k] = a.x; xs[4 * k + 1] = a.y; xs[4 * k + 2] = a.z; xs[4 * k + 3] = a.w;
        }
        xsum[0] = s16[2 * u]; xsum[1] = s16[2 * u + 1];
    }
}

template <int F, int LPR, int NR, int SG, int KS>
kernel void gemv_rt(device const uchar* W [[buffer(0)]], device const float* xp [[buffer(1)]],
                    device const float* s16 [[buffer(2)]], device float* y [[buffer(3)]], constant GemvRTArgs& a [[buffer(4)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int UNIT = fmt<F>::UNIT, RS = SG / KS, RG = 32 / LPR, H = UNIT / 2;
    threadgroup uint tab[fmt<F>::TAB];
    threadgroup float red[KS > 1 ? KS * RS * RG * NR * 8 : 1];
    load_tab<F>(tab, tid, SG * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int ks = sg / RS, rs = sg % RS;
    const int li = lane % LPR;
    const int lrow0 = (rs * RG + lane / LPR) * NR;
    const int row0 = int(tg.x) * RS * RG * NR + lrow0;
    const int U = int(a.n_in) / UNIT;
    const int u0 = ks * U / KS, u1 = (ks + 1) * U / KS;
    const int s16n = int(a.n_in) / 16;
    float acc[NR][8];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < RT_NTOK; ++t) acc[r][t] = 0.0f;
    device const uchar* rp[NR];
    for (int r = 0; r < NR; ++r) rp[r] = W + (ulong)min(row0 + r, int(a.n_out) - 1) * a.row_bytes;
    for (int u = u0 + li; u < u1; u += LPR) {
        float q[NR][UNIT];
        float4 sc[NR];
        dec_rows<F, NR>(rp, u, tab, q, sc);
        for (int t = 0; t < RT_NTOK; ++t) {
            float xs[UNIT], xsum[2];
            xslice<F>(xp + t * int(a.x_stride), s16 + t * s16n, u, s16n, xs, xsum);
            for (int r = 0; r < NR; ++r) {
                float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                for (int j = 0; j < H; j += 2) {
                    s0 = fma(q[r][j], xs[j], s0);
                    s1 = fma(q[r][j + 1], xs[j + 1], s1);
                    s2 = fma(q[r][H + j], xs[H + j], s2);
                    s3 = fma(q[r][H + j + 1], xs[H + j + 1], s3);
                }
                acc[r][t] += sc[r].x * (s0 + s1) + sc[r].y * (s2 + s3) - (sc[r].z * xsum[0] + sc[r].w * xsum[1]);
            }
        }
    }
    constexpr int RPT = RS * RG * NR;
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < RT_NTOK; ++t) {
            const float v = lane_sum<LPR>(acc[r][t]);
            if (KS == 1) {
                if (li == 0 && row0 + r < int(a.n_out)) y[t * int(a.y_stride) + row0 + r] = v;
            } else if (li == 0) {
                red[(ks * RPT + lrow0 + r) * 8 + t] = v;
            }
        }
    if (KS > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks == 0 && li == 0)
            for (int r = 0; r < NR; ++r)
                for (int t = 0; t < RT_NTOK; ++t) {
                    float v = 0.0f;
                    for (int k = 0; k < KS; ++k) v += red[(k * RPT + lrow0 + r) * 8 + t];
                    if (row0 + r < int(a.n_out)) y[t * int(a.y_stride) + row0 + r] = v;
                }
    }
}

#define GRT(F, L, R, S, K) \
    template [[host_name("gemv_rt_" #F "_" #L "_" #R "_" #S "_" #K)]] kernel decltype(gemv_rt<F, L, R, S, K>) gemv_rt<F, L, R, S, K>;
// (LPR, SG, KS) are all shapes gemv.metal instantiates with NR = 1, so each is bitwise comparable to it
#define GRT_SET(F) GRT(F, 16, 2, 4, 1) GRT(F, 16, 4, 4, 1) GRT(F, 16, 8, 4, 1) GRT(F, 8, 2, 4, 1) GRT(F, 8, 4, 4, 1) \
                   GRT(F, 8, 8, 4, 1) GRT(F, 4, 4, 4, 1) GRT(F, 4, 8, 4, 1) GRT(F, 16, 2, 8, 4) GRT(F, 16, 4, 8, 4) \
                   GRT(F, 8, 2, 8, 1) GRT(F, 8, 4, 8, 1)
GRT_SET(T_F32) GRT_SET(T_BF16) GRT_SET(T_Q8_0) GRT_SET(T_Q4_0) GRT_SET(T_Q5_0) GRT_SET(T_IQ4_NL) GRT_SET(T_IQ4_XS) \
GRT_SET(T_Q2_0) GRT_SET(T_Q2_0R) GRT_SET(T_IQ3_S) GRT_SET(T_Q3_K) GRT_SET(T_Q4_K) GRT_SET(T_Q5_K) GRT_SET(T_Q6_K)
