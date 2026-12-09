// metal/tests/batch_rows_parity.cpp - EN2 (Metal batch slots, docs/METAL_BATCH_SPEC.md 1.2 and 5.1): a batch window's
// per-row dispatches against the solo one-token window, BITWISE, for S = 1..8 rows of distinct sequences.
//
//   GDN  gdn_step#1 (self-commit) per row: the inputs at row s of the per-layer buffers (qkvL_, alL_, beL_, zL_ by
//        buffer offset), the row's own state and conv history, and GDN_ROW0 = s (function constant 25; row 0 runs the
//        solo pipeline) into ONE activation - against each sequence's solo step into row 0 of its own: the row's 4
//        planes and per-16 sums, the state and the committed history.  Plane on (fused, XY_) and off (raw rows, yg_).
//   QSA  qsa_prep -> qsa_score -> qsa_topk2 -> qsa_attn -> qsa_merge per row, stage-major, score and top-k always,
//        merge with QSA_ROW0 = s (function constant 26) - against the solo chain (score and top-k only past 2051
//        cells, else the identity ids, as the fused window does) on random caches at positions
//        {0, 3, 700, 2049, 2050, 2051, 2052, 9000}: the XQ row, the K/V cells and scales, tail, dead and pooled.
//   PLE  ple_conv_add per row (norm_w, gated and R at row s, the row's own history) against a solo t = 0 dispatch.
//
// Each batch runs as the engine's batch window will: row 0 of a stage behind a barrier, its other rows beside it.
// Rows (and planes) the batch does not own keep their bytes.  For each S the 8 sequences run in ceil(8 / S) batches,
// in order and reversed, so every sequence is checked at several rows.  Random data, mtl_rt only (no model), seconds.
//   batch_rows_parity
#include "mtl_rt.h"
#include "ref_quant.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr int MAXT = 8, NSEQ = 8;
// GDN (window.cpp layer()): 16 k heads and 48 v heads of 128, 10240 conv channels, y of 6144
constexpr int GS = 128, HK = 16, HV = 48, GC = (2 * HK + HV) * GS, NY = HV * GS;
// QSA (qsa.metal)
constexpr int QH = 24, QKV = 2, QD = 256, IH = 4, ID = 128, BUDGET = 2051, NQ = QH * QD;
constexpr int QCHUNKS = (BUDGET + 63) / 64;   // qsa_attn's chunks (33)
// per token (Window::init): qfull 2 QH QD floats (q, gate), kcur / vcur QKV QD, the indexer's q IH ID and k ID;
// per cell: QKV QD int8 codes and QKV 4 fp16 scales for K and for V
constexpr int QFULL = 2 * QH * QD, KVT = QKV * QD, IQT = IH * ID;
// PLE (msl/ple.metal): 4 streams of 2560
constexpr int PN = 2560, PHC = 4, HCD = PN * PHC;
// the per-row strides of the spec's table (1.2), in bytes
static_assert(GC * 4 == 40960 && HV * 4 == 192 && NY * 4 == 24576, "qkvL_, alL_ / beL_, zL_");
static_assert(QFULL * 4 == 49152 && KVT * 4 == 2048 && IQT * 4 == 2048 && ID * 4 == 512 && NQ * 4 == 24576, "QSA inputs");
static_assert(BUDGET * 4 == 8204 && QCHUNKS * QH * (QD + 2) * 4 == 817344 && HCD * 4 == 40960, "qids_, part_, PLE rows");
struct GdnArgs { uint32_t h_k, h_v, channels, commit; float eps; uint32_t plane; };
struct QsaArgs { uint32_t pos0, pos_base, max_cells, n_tok; float eps; };
struct PleArgs { uint32_t n_embd, hc; float eps; };
constexpr uint8_t SENT = 0xA5;   // the bytes of what a batch must not write

using Bytes = std::vector<uint8_t>;
Bytes bytes_of(const mtl::Buffer& b, size_t off = 0, size_t n = 0) {
    const uint8_t* p = b.as<uint8_t>() + off;
    return Bytes(p, p + (n ? n : b.bytes - off));
}
void put(mtl::Buffer& b, size_t off, const Bytes& v) { std::memcpy(b.as<uint8_t>() + off, v.data(), v.size()); }
void put(mtl::Buffer& b, const Bytes& v) { put(b, 0, v); }
bool same(const mtl::Buffer& b, const Bytes& v, size_t off = 0) {
    return off + v.size() <= b.bytes && std::memcmp(b.as<uint8_t>() + off, v.data(), v.size()) == 0;
}
Bytes rnd_floats(ref::Rng& r, size_t n, float scale, float bias = 0.0f) {
    Bytes v(4 * n);
    for (size_t i = 0; i < n; ++i) {
        const float f = bias + r.sym() * scale;
        std::memcpy(v.data() + 4 * i, &f, 4);
    }
    return v;
}
void sentinel(mtl::Buffer& b) { std::memset(b.ptr, SENT, b.bytes); }

// a prepared activation (xprep layout): 4 planes of MAXT rows of n, then the per-16 sums
size_t act_bytes(int n) { return 4 * ((size_t) 4 * MAXT * n + (size_t) MAXT * n / 16); }
// row r of it: its 4 plane rows and its sums, concatenated
Bytes act_row(const mtl::Buffer& b, int n, int r) {
    Bytes v;
    const size_t plane = (size_t) MAXT * n * 4, row = (size_t) n * 4, srow = (size_t) n / 16 * 4;
    for (int k = 0; k < 4; ++k) {
        const uint8_t* p = b.as<uint8_t>() + k * plane + r * row;
        v.insert(v.end(), p, p + row);
    }
    const uint8_t* p = b.as<uint8_t>() + 4 * plane + r * srow;
    v.insert(v.end(), p, p + srow);
    return v;
}
// every byte of an activation outside rows 0..S-1 (planes and sums; `raw`: of plane 0 only) still the sentinel
bool rest_untouched(const mtl::Buffer& b, int n, int S, bool raw) {
    Bytes c = bytes_of(b);
    const size_t plane = (size_t) MAXT * n * 4, row = (size_t) n * 4, srow = (size_t) n / 16 * 4;
    for (int r = 0; r < S; ++r) {
        for (int k = 0; k < (raw ? 1 : 4); ++k) std::memset(c.data() + k * plane + r * row, SENT, row);
        if (!raw) std::memset(c.data() + 4 * plane + r * srow, SENT, srow);
    }
    for (uint8_t x : c)
        if (x != SENT) return false;
    return true;
}

// the batches for S rows: the 8 sequences in ceil(8 / S) batches of distinct ones, in order, then reversed
std::vector<std::vector<int>> batches(int S) {
    std::vector<std::vector<int>> out;
    for (int rev = 0; rev < 2; ++rev)
        for (int k = 0; k * S < NSEQ; ++k) {
            std::vector<int> b;
            for (int s = 0; s < S; ++s) {
                const int q = (k * S + s) % NSEQ;
                b.push_back(rev ? NSEQ - 1 - q : q);
            }
            out.push_back(b);
        }
    return out;
}

mtl::Dispatch disp(const mtl::Pipeline& p, std::vector<mtl::Arg> args, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tg) {
    mtl::Dispatch d;
    d.p = &p;
    d.args = std::move(args);
    d.grid[0] = gx;
    d.grid[1] = gy;
    d.grid[2] = gz;
    d.tg[0] = tg;
    return d;
}
using mtl::Arg;

// ---------------------------------------------------------------------------------------------------------------- GDN
int gdn_test(mtl::Context& cx) {
    const int lib = cx.compile({"gdn.metal"}, "#define NO_GGML_COMMON 1\n");   // as window.cpp
    // the solo window's pipeline "gdn_step#1" serves row 0; rows s >= 1 the GDN_ROW0 = s specializations
    std::vector<mtl::Pipeline> pr;
    pr.push_back(cx.pipeline(lib, "gdn_step", mtl::Constants().i(2, 1)));
    for (int s = 1; s < MAXT; ++s) pr.push_back(cx.pipeline(lib, "gdn_step", mtl::Constants().i(2, 1).i(25, s)));
    for (const auto& p : pr)
        if (p.max_threads < 512) {
            std::printf("gdn: a pipeline allows %d threads per threadgroup, the kernel needs 512: FAIL\n", p.max_threads);
            return 1;
        }
    const size_t st_bytes = 4ull * GS * HV * GS, hi_bytes = 4ull * GC * 3;
    // a layer index: the inputs are addressed as the window's per-layer buffers (o_qkv, o_ab, o_z of layer GI)
    const int GI = 5;
    const size_t o_qkv = (size_t) GI * MAXT * GC * 4, o_ab = (size_t) GI * MAXT * HV * 4, o_z = (size_t) GI * MAXT * NY * 4;
    auto A = [&](size_t n) { return cx.alloc(n); };
    ref::Rng r(41);
    mtl::Buffer cw = A(4 * GC * 4), dt = A(4 * HV), sa = A(4 * HV), gm = A(4 * GS);
    put(cw, rnd_floats(r, (size_t) GC * 4, 0.5f));
    put(dt, rnd_floats(r, HV, 1.0f));
    for (int i = 0; i < HV; ++i) sa.as<float>()[i] = -std::exp(r.sym());
    put(gm, rnd_floats(r, GS, 0.2f, 1.0f));
    // per sequence: the state and conv history before the step, the token's qkv / alpha / beta / z
    std::vector<Bytes> st0(NSEQ), h0(NSEQ), qkv(NSEQ), al(NSEQ), be(NSEQ), z(NSEQ);
    for (int q = 0; q < NSEQ; ++q) {
        st0[q] = rnd_floats(r, st_bytes / 4, 0.1f);
        h0[q] = rnd_floats(r, hi_bytes / 4, 1.0f);
        qkv[q] = rnd_floats(r, GC, 2.0f);
        al[q] = rnd_floats(r, HV, 2.0f);
        be[q] = rnd_floats(r, HV, 2.0f);
        z[q] = rnd_floats(r, NY, 2.0f);
    }
    // the solo window (one sequence at a time) and the batch window (a state per sequence, shared inputs and output)
    mtl::Buffer sqkv = A(4ull * (GI + 1) * MAXT * GC), sal = A(4ull * (GI + 1) * MAXT * HV), sbe = A(4ull * (GI + 1) * MAXT * HV),
                sz = A(4ull * (GI + 1) * MAXT * NY), sst = A(st_bytes), shi = A(hi_bytes), sho = A(hi_bytes), sy = A(act_bytes(NY));
    mtl::Buffer bqkv = A(sqkv.bytes), bal = A(sal.bytes), bbe = A(sbe.bytes), bz = A(sz.bytes), by = A(act_bytes(NY));
    for (mtl::Buffer* b : {&sqkv, &sal, &sbe, &sz, &bqkv, &bal, &bbe, &bz}) put(*b, rnd_floats(r, b->bytes / 4, 3.0f));   // rows not fed: noise
    std::vector<mtl::Buffer> bst, bhi, bho;
    for (int q = 0; q < NSEQ; ++q) { bst.push_back(A(st_bytes)); bhi.push_back(A(hi_bytes)); bho.push_back(A(hi_bytes)); }
    auto step = [&](const mtl::Pipeline& p, const mtl::Buffer& st, const mtl::Buffer& hi, const mtl::Buffer& ho,
                    const mtl::Buffer& xq, const mtl::Buffer& xa, const mtl::Buffer& xb, const mtl::Buffer& xz, int row,
                    const mtl::Buffer& y, uint32_t plane) {
        GdnArgs a{HK, HV, GC, 1u, 1e-6f, plane};
        return disp(p, {Arg::B(st), Arg::B(hi), Arg::B(xq, o_qkv + (size_t) row * GC * 4), Arg::B(xa, o_ab + (size_t) row * HV * 4),
                        Arg::B(xb, o_ab + (size_t) row * HV * 4), Arg::B(xz, o_z + (size_t) row * NY * 4), Arg::B(cw), Arg::B(dt),
                        Arg::B(sa), Arg::B(gm), Arg::B(y), Arg::V(a), Arg::B(ho)},
                    HV, 1, 1, 512);
    };
    int fails = 0;
    for (const uint32_t plane : {(uint32_t) (MAXT * NY), 0u}) {
        const bool raw = plane == 0;
        auto yrow = [&](const mtl::Buffer& y, int s) { return raw ? bytes_of(y, (size_t) s * NY * 4, (size_t) NY * 4) : act_row(y, NY, s); };
        // the reference: each sequence's solo one-token step, into row 0
        std::vector<Bytes> ry(NSEQ), rst(NSEQ), rho(NSEQ);
        bool solo_rows = true;
        for (int q = 0; q < NSEQ; ++q) {
            put(sqkv, o_qkv, qkv[q]); put(sal, o_ab, al[q]); put(sbe, o_ab, be[q]); put(sz, o_z, z[q]);
            put(sst, st0[q]); put(shi, h0[q]); sentinel(sho); sentinel(sy);
            cx.run_graph({step(pr[0], sst, shi, sho, sqkv, sal, sbe, sz, 0, sy, plane)});
            ry[q] = yrow(sy, 0);
            rst[q] = bytes_of(sst);
            rho[q] = bytes_of(sho);
            solo_rows = solo_rows && rest_untouched(sy, NY, 1, raw);
        }
        fails += !solo_rows;
        if (!solo_rows) std::printf("gdn plane %s: the solo step wrote outside its row 0  FAIL\n", raw ? "off" : "on");
        for (int S = 1; S <= MAXT; ++S) {
            int bad_rows = 0, bad_state = 0, bad_rest = 0, n = 0;
            for (const auto& bt : batches(S)) {
                std::vector<mtl::Dispatch> ds;
                for (int s = 0; s < S; ++s) {
                    const int q = bt[(size_t) s];
                    put(bst[q], st0[q]); put(bhi[q], h0[q]); sentinel(bho[q]);
                    put(bqkv, o_qkv + (size_t) s * GC * 4, qkv[q]); put(bal, o_ab + (size_t) s * HV * 4, al[q]);
                    put(bbe, o_ab + (size_t) s * HV * 4, be[q]); put(bz, o_z + (size_t) s * NY * 4, z[q]);
                }
                sentinel(by);
                for (int s = 0; s < S; ++s) {
                    const int q = bt[(size_t) s];
                    ds.push_back(step(pr[(size_t) s], bst[q], bhi[q], bho[q], bqkv, bal, bbe, bz, s, by, plane));
                    ds.back().barrier = s == 0;   // row 0 behind a barrier, rows 1.. beside it
                }
                cx.run_graph(ds);
                for (int s = 0; s < S; ++s) {
                    const int q = bt[(size_t) s];
                    bad_rows += yrow(by, s) != ry[q];
                    bad_state += !same(bst[q], rst[q]) || !same(bho[q], rho[q]) || !same(bhi[q], h0[q]);
                }
                bad_rest += !rest_untouched(by, NY, S, raw);
                ++n;
            }
            const bool ok = bad_rows == 0 && bad_state == 0 && bad_rest == 0;
            fails += !ok;
            std::printf("gdn plane %-3s S %d: %2d batches; rows (y%s) bitwise: %s, state + history bitwise: %s, other rows "
                        "untouched: %s  %s\n", raw ? "off" : "on", S, n, raw ? " raw" : " planes + sums",
                        bad_rows ? "NO" : "yes", bad_state ? "NO" : "yes", bad_rest ? "NO" : "yes", ok ? "PASS" : "FAIL");
        }
    }
    return fails;
}

// S4 step A (draft rows per slot): a sequence may hold 2 consecutive rows (its last accepted token and one draft).
// Such a pair runs gdn_step#2 with GDN_ROW0 = s and commit 0 (a verify, as the solo T = 2 window), and is committed
// later by the fold of its first k rows (gdn_step#k, commit 1, y to a dump: window.cpp fold()) from its own rows of
// the per-layer buffers; a single row keeps today's self-committing gdn_step#1 (#r<s>).  Against each sequence's solo
// T = 2 verify into rows 0, 1 and its fold of k: the pair's y rows, then the state and history after the fold.
int gdn_pair_test(mtl::Context& cx) {
    const int lib = cx.compile({"gdn.metal"}, "#define NO_GGML_COMMON 1\n");
    std::vector<mtl::Pipeline> p1, p2;   // p1[s]: one token at row s (today's); p2[s]: a pair at rows s, s + 1
    for (int s = 0; s < MAXT; ++s) {
        p1.push_back(s ? cx.pipeline(lib, "gdn_step", mtl::Constants().i(2, 1).i(25, s)) : cx.pipeline(lib, "gdn_step", mtl::Constants().i(2, 1)));
        p2.push_back(s == 0 ? cx.pipeline(lib, "gdn_step", mtl::Constants().i(2, 2))
                     : s < MAXT - 1 ? cx.pipeline(lib, "gdn_step", mtl::Constants().i(2, 2).i(25, s)) : mtl::Pipeline{});
    }
    for (int s = 0; s < MAXT - 1; ++s)
        if (p1[(size_t) s].max_threads < 512 || p2[(size_t) s].max_threads < 512) {
            std::printf("gdn pair: a pipeline allows fewer than 512 threads per threadgroup: FAIL\n");
            return 1;
        }
    const size_t st_bytes = 4ull * GS * HV * GS, hi_bytes = 4ull * GC * 3;
    const int GI = 5;
    const size_t o_qkv = (size_t) GI * MAXT * GC * 4, o_ab = (size_t) GI * MAXT * HV * 4, o_z = (size_t) GI * MAXT * NY * 4;
    auto A = [&](size_t n) { return cx.alloc(n); };
    ref::Rng r(43);
    mtl::Buffer cw = A(4 * GC * 4), dt = A(4 * HV), sa = A(4 * HV), gm = A(4 * GS);
    put(cw, rnd_floats(r, (size_t) GC * 4, 0.5f));
    put(dt, rnd_floats(r, HV, 1.0f));
    for (int i = 0; i < HV; ++i) sa.as<float>()[i] = -std::exp(r.sym());
    put(gm, rnd_floats(r, GS, 0.2f, 1.0f));
    // per sequence: state and history before, two tokens' inputs (row t of the sequence)
    std::vector<Bytes> st0(NSEQ), h0(NSEQ);
    std::vector<std::array<Bytes, 2>> qkv(NSEQ), al(NSEQ), be(NSEQ), z(NSEQ);
    for (int q = 0; q < NSEQ; ++q) {
        st0[q] = rnd_floats(r, st_bytes / 4, 0.1f);
        h0[q] = rnd_floats(r, hi_bytes / 4, 1.0f);
        for (int t = 0; t < 2; ++t) {
            qkv[q][t] = rnd_floats(r, GC, 2.0f); al[q][t] = rnd_floats(r, HV, 2.0f);
            be[q][t] = rnd_floats(r, HV, 2.0f); z[q][t] = rnd_floats(r, NY, 2.0f);
        }
    }
    mtl::Buffer xq = A(4ull * (GI + 1) * MAXT * GC), xa = A(4ull * (GI + 1) * MAXT * HV), xb = A(xa.bytes),
                xz = A(4ull * (GI + 1) * MAXT * NY), y = A(act_bytes(NY)), dump = A(act_bytes(NY));
    for (mtl::Buffer* b : {&xq, &xa, &xb, &xz}) put(*b, rnd_floats(r, b->bytes / 4, 3.0f));
    std::vector<mtl::Buffer> st, hi, ho;
    for (int q = 0; q < NSEQ; ++q) { st.push_back(A(st_bytes)); hi.push_back(A(hi_bytes)); ho.push_back(A(hi_bytes)); }
    auto step = [&](const mtl::Pipeline& p, int q, int row, const mtl::Buffer& out, uint32_t commit, uint32_t plane) {
        GdnArgs a{HK, HV, GC, commit, 1e-6f, plane};
        return disp(p, {Arg::B(st[(size_t) q]), Arg::B(hi[(size_t) q]), Arg::B(xq, o_qkv + (size_t) row * GC * 4),
                        Arg::B(xa, o_ab + (size_t) row * HV * 4), Arg::B(xb, o_ab + (size_t) row * HV * 4),
                        Arg::B(xz, o_z + (size_t) row * NY * 4), Arg::B(cw), Arg::B(dt), Arg::B(sa), Arg::B(gm), Arg::B(out),
                        Arg::V(a), Arg::B(ho[(size_t) q])}, HV, 1, 1, 512);
    };
    auto feed = [&](int q, int row, int n) {   // sequence q's tokens 0..n-1 into rows row..
        for (int t = 0; t < n; ++t) {
            put(xq, o_qkv + (size_t) (row + t) * GC * 4, qkv[q][t]); put(xa, o_ab + (size_t) (row + t) * HV * 4, al[q][t]);
            put(xb, o_ab + (size_t) (row + t) * HV * 4, be[q][t]); put(xz, o_z + (size_t) (row + t) * NY * 4, z[q][t]);
        }
        put(st[(size_t) q], st0[q]); put(hi[(size_t) q], h0[q]); sentinel(ho[(size_t) q]);
    };
    // the fold of k rows from `row` (window.cpp fold(): commit 1, plane 0, y to a dump)
    auto fold = [&](int q, int row, int k) { return step(k == 1 ? p1[0] : p2[0], q, row, dump, 1u, 0u); };
    // the layouts: each entry a sequence's row count (1 or 2), rows in order
    const std::vector<std::vector<int>> layouts = {{2}, {2, 1}, {1, 2}, {2, 2, 2, 2}, {2, 1, 2, 2, 1}, {1, 1, 2, 1, 2, 1}};
    int fails = 0;
    for (const uint32_t plane : {(uint32_t) (MAXT * NY), 0u}) {
        const bool raw = plane == 0;
        auto yrow = [&](const mtl::Buffer& b, int s) { return raw ? bytes_of(b, (size_t) s * NY * 4, (size_t) NY * 4) : act_row(b, NY, s); };
        // the reference per sequence: solo T = 2 verify (rows 0, 1), then each k; and solo one-token self-commit
        std::vector<std::array<Bytes, 2>> ry(NSEQ);
        std::vector<std::array<Bytes, 2>> rst(NSEQ), rho(NSEQ);
        std::vector<Bytes> r1y(NSEQ), r1st(NSEQ), r1ho(NSEQ);
        for (int q = 0; q < NSEQ; ++q) {
            for (int k = 1; k <= 2; ++k) {   // as the window: the verify, then the fold of k (no refeed between)
                feed(q, 0, 2); sentinel(y);
                cx.run_graph({step(p2[0], q, 0, y, 0u, plane)});
                if (k == 1) { ry[q][0] = yrow(y, 0); ry[q][1] = yrow(y, 1); }
                cx.run_graph({fold(q, 0, k)});
                rst[q][k - 1] = bytes_of(st[(size_t) q]); rho[q][k - 1] = bytes_of(ho[(size_t) q]);
            }
            feed(q, 0, 1); sentinel(y);
            cx.run_graph({step(p1[0], q, 0, y, 1u, plane)});
            r1y[q] = yrow(y, 0); r1st[q] = bytes_of(st[(size_t) q]); r1ho[q] = bytes_of(ho[(size_t) q]);
        }
        for (const auto& lay : layouts)
            for (int k = 1; k <= 2; ++k) {
                int bad_rows = 0, bad_state = 0, rows = 0;
                // place the sequences (q = index in the layout, shifted per k so every sequence meets both)
                std::vector<int> seq, base;
                for (size_t i = 0; i < lay.size(); ++i) { seq.push_back((int) ((i + (size_t) k * 3) % NSEQ)); base.push_back(rows); rows += lay[i]; }
                for (size_t i = 0; i < lay.size(); ++i) feed(seq[i], base[i], lay[i]);
                sentinel(y);
                std::vector<mtl::Dispatch> ds;
                for (size_t i = 0; i < lay.size(); ++i) {
                    const int s = base[i];
                    ds.push_back(lay[i] == 2 ? step(p2[(size_t) s], seq[i], s, y, 0u, plane) : step(p1[(size_t) s], seq[i], s, y, 1u, plane));
                    ds.back().barrier = i == 0;
                }
                cx.run_graph(ds);
                for (size_t i = 0; i < lay.size(); ++i) {
                    const int q = seq[i], s = base[i];
                    if (lay[i] == 2) bad_rows += (yrow(y, s) != ry[q][0]) + (yrow(y, s + 1) != ry[q][1]);
                    else bad_rows += yrow(y, s) != r1y[q];
                }
                const bool rest = rest_untouched(y, NY, rows, raw);
                // the commit: each pair's fold of k from its own rows; a single row committed itself already
                std::vector<mtl::Dispatch> fs;
                for (size_t i = 0; i < lay.size(); ++i)
                    if (lay[i] == 2) fs.push_back(fold(seq[i], base[i], k));
                if (!fs.empty()) cx.run_graph(fs);
                for (size_t i = 0; i < lay.size(); ++i) {
                    const int q = seq[i];
                    bad_state += lay[i] == 2 ? (!same(st[(size_t) q], rst[q][k - 1]) || !same(ho[(size_t) q], rho[q][k - 1]))
                                             : (!same(st[(size_t) q], r1st[q]) || !same(ho[(size_t) q], r1ho[q]));
                }
                const bool ok = bad_rows == 0 && bad_state == 0 && rest;
                fails += !ok;
                std::string ls;
                for (int n : lay) ls += n == 2 ? "P" : "1";
                std::printf("gdn pair plane %-3s layout %-6s keep %d: rows bitwise: %s, state + history after the commit bitwise: %s, "
                            "other rows untouched: %s  %s\n", raw ? "off" : "on", ls.c_str(), k, bad_rows ? "NO" : "yes",
                            bad_state ? "NO" : "yes", rest ? "yes" : "NO", ok ? "PASS" : "FAIL");
            }
    }
    return fails;
}

// ---------------------------------------------------------------------------------------------------------------- QSA
int qsa_test(mtl::Context& cx) {
    const int lib = cx.compile({"qsa.metal", "qsa2.metal"}, "#define NO_GGML_COMMON 1\n");   // as window.cpp
    const int pos[NSEQ] = {0, 3, 700, 2049, 2050, 2051, 2052, 9000};
    const int64_t max_cells = 9216;
    const int MAXC = (int) std::max<int64_t>(4096, (max_cells + 64) / 4 * 4 + 64), MB = MAXC / 4 + 2;   // as Window::init
    mtl::Pipeline pprep = cx.pipeline(lib, "qsa_prep"), pscore = cx.pipeline(lib, "qsa_score"),
                  ptopk = cx.pipeline(lib, "qsa_topk2"), pattn = cx.pipeline(lib, "qsa_attn");
    std::vector<mtl::Pipeline> pmerge;   // "qsa_merge" (the solo window's) for row 0, QSA_ROW0 = s for rows s >= 1
    pmerge.push_back(cx.pipeline(lib, "qsa_merge"));
    for (int s = 1; s < MAXT; ++s) pmerge.push_back(cx.pipeline(lib, "qsa_merge", mtl::Constants().i(26, s)));
    auto A = [&](size_t n) { return cx.alloc(n); };
    ref::Rng r(43);
    // weights, the RoPE table (base 1e7, as qsa_parity), the M-RoPE table (bound, unused: slots are text-only)
    mtl::Buffer qn = A(4 * QD), kn = A(4 * QD), iqn = A(4 * ID), ikn = A(4 * ID), cs = A(8 * (size_t) (MAXC + 16) * 32),
                mrope = A(12 * (size_t) (MAXC + 16));
    put(qn, rnd_floats(r, QD, 0.2f, 1.0f)); put(kn, rnd_floats(r, QD, 0.2f, 1.0f));
    put(iqn, rnd_floats(r, ID, 0.2f, 1.0f)); put(ikn, rnd_floats(r, ID, 0.2f, 1.0f));
    for (int p = 0; p < MAXC + 16; ++p)
        for (int i = 0; i < 32; ++i) {
            const double th = (double) p * std::pow(1e7, -2.0 * i / 64.0);
            cs.as<float>()[(p * 32 + i) * 2] = (float) std::cos(th);
            cs.as<float>()[(p * 32 + i) * 2 + 1] = (float) std::sin(th);
        }
    // a sequence's cache (per layer, as Window::init): 7 buffers
    const size_t kv_b = (size_t) MAXC * KVT, sc_b = 2 * (size_t) MAXC * QKV * 4, tail_b = 4 * 4 * ID, dead_b = 4 * ID,
                 pool_b = 4 * (size_t) MB * ID;
    const size_t cache_sz[7] = {kv_b, kv_b, sc_b, sc_b, tail_b, dead_b, pool_b};
    const char* cache_nm[7] = {"kq", "vq", "ksc", "vsc", "tail", "dead", "pooled"};
    struct Cache { mtl::Buffer b[7]; };
    auto cache_alloc = [&]() { Cache c; for (int k = 0; k < 7; ++k) c.b[k] = A(cache_sz[k]); return c; };
    // random caches holding cells 0..pos-1 (int8 codes, fp16 scales, the pooled keys of the complete blocks, the raw
    // tail keys and the dead key), and the window token's inputs
    std::vector<std::array<Bytes, 7>> init(NSEQ);
    std::vector<Bytes> qfull(NSEQ), kcur(NSEQ), vcur(NSEQ), iqr(NSEQ), ikr(NSEQ);
    for (int q = 0; q < NSEQ; ++q) {
        ref::Rng rq(100 + q);
        const int p = pos[q];
        for (int k = 0; k < 7; ++k) init[q][k].assign(cache_sz[k], 0);
        for (int k = 0; k < 2; ++k)
            for (size_t i = 0; i < (size_t) p * KVT; ++i) init[q][k][i] = (uint8_t) (int8_t) ((int) (rq.next() % 255) - 127);
        for (int k = 2; k < 4; ++k)
            for (size_t i = 0; i < (size_t) p * QKV * 4; ++i) {
                const uint16_t h = ref::f32_to_f16(0.004f + 0.012f * rq.uni());
                std::memcpy(init[q][k].data() + 2 * i, &h, 2);
            }
        init[q][4] = rnd_floats(rq, 4 * ID, 1.0f);
        if (p > 0) init[q][5] = rnd_floats(rq, ID, 1.0f);
        {
            const Bytes pl = rnd_floats(rq, (size_t) (p / 4) * ID, 1.0f);
            std::memcpy(init[q][6].data(), pl.data(), pl.size());
        }
        qfull[q] = rnd_floats(rq, QFULL, 2.0f);
        kcur[q] = rnd_floats(rq, KVT, 2.0f);
        vcur[q] = rnd_floats(rq, KVT, 1.0f);
        iqr[q] = rnd_floats(rq, IQT, 1.0f);
        ikr[q] = rnd_floats(rq, ID, 1.0f);
    }
    // the window's scratch, as Window::init sizes it: the solo window's and the batch window's
    struct Scratch { mtl::Buffer qfull, kcur, vcur, iqr, ikr, qcur, qidx, scores, qids, part, XQ; };
    auto scratch = [&]() {
        Scratch s;
        s.qfull = A(4 * MAXT * QFULL); s.kcur = A(4 * MAXT * KVT); s.vcur = A(4 * MAXT * KVT); s.iqr = A(4 * MAXT * IQT);
        s.ikr = A(4 * MAXT * ID); s.qcur = A(4 * MAXT * NQ); s.qidx = A(4 * MAXT * IQT);
        s.scores = A(4 * (size_t) MAXT * MB); s.qids = A(4 * MAXT * BUDGET);
        s.part = A(4 * (size_t) MAXT * 65 * QH * (QD + 2));   // 65: qsa_attn2's chunks (Window::init sizes for both)
        s.XQ = A(act_bytes(NQ));
        for (mtl::Buffer* b : {&s.qfull, &s.kcur, &s.vcur, &s.iqr, &s.ikr, &s.qcur, &s.qidx, &s.scores, &s.part})
            put(*b, rnd_floats(r, b->bytes / 4, 3.0f));   // rows not fed: noise
        return s;
    };
    Scratch so = scratch(), ba = scratch();
    Cache sc = cache_alloc();
    std::vector<Cache> bc;
    for (int q = 0; q < NSEQ; ++q) bc.push_back(cache_alloc());
    // the per-row byte offsets (spec 1.2: row s uses exactly the bytes solo row t = s would)
    struct Off { size_t qf, kv, iq, ik, qc, qi, sc, id, pt; };
    auto off = [&](int s) {
        return Off{(size_t) s * QFULL * 4, (size_t) s * KVT * 4, (size_t) s * IQT * 4, (size_t) s * ID * 4, (size_t) s * NQ * 4,
                   (size_t) s * IQT * 4, (size_t) s * MB * 4, (size_t) s * BUDGET * 4, (size_t) s * QCHUNKS * QH * (QD + 2) * 4};
    };
    auto feed = [&](Scratch& x, int s, int q) {
        const Off o = off(s);
        put(x.qfull, o.qf, qfull[q]); put(x.kcur, o.kv, kcur[q]); put(x.vcur, o.kv, vcur[q]); put(x.iqr, o.iq, iqr[q]);
        put(x.ikr, o.ik, ikr[q]);
    };
    auto qa = [&](int p, uint32_t nt) { return QsaArgs{(uint32_t) p, 0, (uint32_t) MAXC, nt, 1e-6f}; };
    auto prep = [&](const Scratch& x, const Cache& c, int s, int p) {
        const Off o = off(s);
        return disp(pprep, {Arg::B(x.qfull, o.qf), Arg::B(x.kcur, o.kv), Arg::B(x.vcur, o.kv), Arg::B(x.iqr, o.iq),
                            Arg::B(x.ikr, o.ik), Arg::B(qn), Arg::B(kn), Arg::B(iqn), Arg::B(ikn), Arg::B(cs),
                            Arg::B(x.qcur, o.qc), Arg::B(x.qidx, o.qi), Arg::B(c.b[0]), Arg::B(c.b[1]), Arg::B(c.b[2]),
                            Arg::B(c.b[3]), Arg::B(c.b[4]), Arg::B(c.b[5]), Arg::B(c.b[6]), Arg::V(qa(p, 1)), Arg::B(mrope)},
                    33, 1, 1, 256);
    };
    auto score = [&](const Scratch& x, const Cache& c, int s, int p) {
        const Off o = off(s);
        return disp(pscore, {Arg::B(x.qidx, o.qi), Arg::B(c.b[6]), Arg::B(c.b[5]), Arg::B(x.scores, o.sc), Arg::V(qa(p, 1))},
                    (uint32_t) (((p + 1) / 4 + 1 + 7) / 8), 1, 1, 256);
    };
    auto topk = [&](const Scratch& x, int s, int p) {
        const Off o = off(s);
        return disp(ptopk, {Arg::B(x.scores, o.sc), Arg::B(x.qids, o.id), Arg::V(qa(p, 1))}, 1, 1, 1, 1024);
    };
    auto attn = [&](const Scratch& x, const Cache& c, int s, int p) {
        const Off o = off(s);
        return disp(pattn, {Arg::B(x.qcur, o.qc), Arg::B(c.b[0]), Arg::B(c.b[1]), Arg::B(c.b[2]), Arg::B(c.b[3]),
                            Arg::B(x.qids, o.id), Arg::B(x.part, o.pt), Arg::V(qa(p, 1))},
                    33, 2, 1, 256);
    };
    auto merge = [&](const Scratch& x, int s, int p) {
        const Off o = off(s);
        return disp(pmerge[(size_t) s], {Arg::B(x.part, o.pt), Arg::B(x.qfull, o.qf), Arg::B(x.XQ), Arg::V(qa(p, MAXT))},
                    24, 1, 1, 256);
    };
    // the reference: each sequence's solo one-token window, as layer() pushes it with fuse_ on
    std::vector<Bytes> rxq(NSEQ), rqcur(NSEQ), rqidx(NSEQ);
    std::vector<std::array<Bytes, 7>> rc(NSEQ);
    int fails = 0;
    bool solo_rows = true;
    for (int q = 0; q < NSEQ; ++q) {
        const int p = pos[q];
        feed(so, 0, q);
        for (int k = 0; k < 7; ++k) put(sc.b[k], init[q][k]);
        for (int c = 0; c < MAXT * 2051; ++c) so.qids.as<int>()[c] = c % 2051;   // the identity ids (qdirty_ rewrite)
        sentinel(so.XQ);
        const bool sel = !(p + 1 <= 2051);
        std::vector<mtl::Dispatch> ds{prep(so, sc, 0, p)};
        if (sel) { ds.push_back(score(so, sc, 0, p)); ds.push_back(topk(so, 0, p)); }
        ds.push_back(attn(so, sc, 0, p));
        ds.push_back(merge(so, 0, p));
        cx.run_graph(ds);
        rxq[q] = act_row(so.XQ, NQ, 0);
        rqcur[q] = bytes_of(so.qcur, 0, 4 * NQ);
        rqidx[q] = bytes_of(so.qidx, 0, 4 * IQT);
        for (int k = 0; k < 7; ++k) rc[q][k] = bytes_of(sc.b[k]);
        solo_rows = solo_rows && rest_untouched(so.XQ, NQ, 1, false);
        // the window wrote cell p (its K/V row and scales) and nothing below it
        bool cell_ok = true;
        for (int k = 0; k < 2; ++k)
            cell_ok = cell_ok && std::memcmp(rc[q][k].data(), init[q][k].data(), (size_t) p * KVT) == 0 &&
                      rc[q][k] != init[q][k];
        if (!cell_ok) { solo_rows = false; std::printf("qsa: the solo window at %d did not write exactly its cell\n", p); }
    }
    fails += !solo_rows;
    if (!solo_rows) std::printf("qsa: the solo reference misbehaved  FAIL\n");
    for (int S = 1; S <= MAXT; ++S) {
        int bad_xq = 0, bad_cache = 0, bad_q = 0, bad_rest = 0, n = 0;
        std::string which;
        for (const auto& bt : batches(S)) {
            for (int s = 0; s < S; ++s) {
                const int q = bt[(size_t) s];
                feed(ba, s, q);
                for (int k = 0; k < 7; ++k) put(bc[q].b[k], init[q][k]);
            }
            std::memset(ba.qids.ptr, 0, ba.qids.bytes);   // no identity left behind: top-k writes every row it reads
            sentinel(ba.XQ);
            // stage-major: row 0 of each stage behind a barrier, its other rows beside it
            std::vector<mtl::Dispatch> ds;
            auto stage = [&](auto mk) {
                for (int s = 0; s < S; ++s) {
                    ds.push_back(mk(s, bt[(size_t) s], pos[bt[(size_t) s]]));
                    ds.back().barrier = s == 0;
                }
            };
            stage([&](int s, int q, int p) { return prep(ba, bc[q], s, p); });
            stage([&](int s, int q, int p) { return score(ba, bc[q], s, p); });
            stage([&](int s, int, int p) { return topk(ba, s, p); });
            stage([&](int s, int q, int p) { return attn(ba, bc[q], s, p); });
            stage([&](int s, int, int p) { return merge(ba, s, p); });
            cx.run_graph(ds);
            for (int s = 0; s < S; ++s) {
                const int q = bt[(size_t) s];
                const Off o = off(s);
                const bool xq = act_row(ba.XQ, NQ, s) == rxq[q];
                bool cache = true;
                for (int k = 0; k < 7; ++k)
                    if (!same(bc[q].b[k], rc[q][k])) {
                        cache = false;
                        which += std::string(" ") + cache_nm[k] + "@" + std::to_string(pos[q]);
                    }
                const bool qq = same(ba.qcur, rqcur[q], o.qc) && same(ba.qidx, rqidx[q], o.qi);
                if (!xq) which += " XQ@" + std::to_string(pos[q]) + "/row" + std::to_string(s);
                bad_xq += !xq;
                bad_cache += !cache;
                bad_q += !qq;
            }
            bad_rest += !rest_untouched(ba.XQ, NQ, S, false);
            ++n;
        }
        const bool ok = bad_xq == 0 && bad_cache == 0 && bad_q == 0 && bad_rest == 0;
        fails += !ok;
        std::printf("qsa S %d: %2d batches; XQ rows bitwise: %s, K/V + scales + tail + dead + pooled bitwise: %s, q + indexer q "
                    "rows bitwise: %s, other rows untouched: %s  %s%s\n", S, n, bad_xq ? "NO" : "yes", bad_cache ? "NO" : "yes",
                    bad_q ? "NO" : "yes", bad_rest ? "NO" : "yes", ok ? "PASS" : "FAIL", which.c_str());
    }
    return fails;
}

// ---------------------------------------------------------------------------------------------------------------- PLE
int ple_test(mtl::Context& cx) {
    // msl/ple.metal beside the engine (window.cpp compiles it from STRATA_METAL_ENGINE_KERNELS_DEFAULT): from this file
    std::string here = __FILE__;
    here = here.substr(0, here.find_last_of('/') + 1);
    std::string path = here + "../src/engine/msl/ple.metal";
    if (path[0] != '/') path = cx.kernel_dir + "/../src/engine/msl/ple.metal";
    const int lib = cx.compile({path}, "#define NO_GGML_COMMON 1\n");
    mtl::Pipeline pc = cx.pipeline(lib, "ple_conv_add");
    auto A = [&](size_t n) { return cx.alloc(n); };
    ref::Rng r(47);
    mtl::Buffer kw = A(2 * 4 * (size_t) HCD);
    for (int i = 0; i < 4 * HCD; ++i) kw.as<uint16_t>()[i] = ref::f32_to_f16(0.5f * r.sym());
    std::vector<Bytes> hist(NSEQ), nw(NSEQ), gated(NSEQ), R0(NSEQ);
    for (int q = 0; q < NSEQ; ++q) {
        hist[q] = rnd_floats(r, 9 * (size_t) HCD, 1.0f);
        nw[q] = rnd_floats(r, HCD, 1.0f);
        gated[q] = rnd_floats(r, HCD, 1.0f);
        R0[q] = rnd_floats(r, HCD, 4.0f);
    }
    const size_t rowb = 4 * (size_t) HCD;   // 40960: a row of normW_, gated_, R_
    mtl::Buffer shi = A(4 * 9 * (size_t) HCD), snw = A(MAXT * rowb), sga = A(MAXT * rowb), sR = A(MAXT * rowb);
    mtl::Buffer bnw = A(MAXT * rowb), bga = A(MAXT * rowb), bR = A(MAXT * rowb);
    for (mtl::Buffer* b : {&snw, &sga, &sR, &bnw, &bga, &bR}) put(*b, rnd_floats(r, b->bytes / 4, 3.0f));
    std::vector<mtl::Buffer> bhi;
    for (int q = 0; q < NSEQ; ++q) bhi.push_back(A(4 * 9 * (size_t) HCD));
    auto conv = [&](const mtl::Buffer& hi, const mtl::Buffer& n, const mtl::Buffer& g, const mtl::Buffer& R, int s) {
        PleArgs a{PN, PHC, 1e-6f};
        return disp(pc, {Arg::B(hi), Arg::B(n, s * rowb), Arg::B(kw), Arg::B(g, s * rowb), Arg::B(R, s * rowb), Arg::V(a)},
                    HCD / 256, 1, 1, 256);
    };
    std::vector<Bytes> rR(NSEQ);
    for (int q = 0; q < NSEQ; ++q) {
        put(shi, hist[q]); put(snw, 0, nw[q]); put(sga, 0, gated[q]); put(sR, 0, R0[q]);
        cx.run_graph({conv(shi, snw, sga, sR, 0)});   // the solo one-token window: t = 0
        rR[q] = bytes_of(sR, 0, rowb);
    }
    int fails = 0;
    for (int S = 1; S <= MAXT; ++S) {
        int bad = 0, bad_rest = 0, n = 0;
        for (const auto& bt : batches(S)) {
            for (int s = 0; s < S; ++s) {
                const int q = bt[(size_t) s];
                put(bhi[q], hist[q]); put(bnw, s * rowb, nw[q]); put(bga, s * rowb, gated[q]); put(bR, s * rowb, R0[q]);
            }
            const Bytes before = bytes_of(bR);
            std::vector<mtl::Dispatch> ds;
            for (int s = 0; s < S; ++s) {
                ds.push_back(conv(bhi[bt[(size_t) s]], bnw, bga, bR, s));
                ds.back().barrier = s == 0;
            }
            cx.run_graph(ds);
            for (int s = 0; s < S; ++s) {
                const int q = bt[(size_t) s];
                bad += !same(bR, rR[q], s * rowb) || !same(bhi[q], hist[q]);
            }
            bad_rest += std::memcmp(bR.as<uint8_t>() + S * rowb, before.data() + S * rowb, (MAXT - S) * rowb) != 0;
            ++n;
        }
        const bool ok = bad == 0 && bad_rest == 0;
        fails += !ok;
        std::printf("ple_conv_add S %d: %2d batches; R rows bitwise: %s, other rows untouched: %s  %s\n", S, n,
                    bad ? "NO" : "yes", bad_rest ? "NO" : "yes", ok ? "PASS" : "FAIL");
    }
    return fails;
}
}  // namespace

int main() {
    mtl::Context cx;
    std::printf("device %s\n", cx.device_name().c_str());
    const double t0 = mtl::now_s();
    int fails = gdn_test(cx);
    fails += gdn_pair_test(cx);
    fails += qsa_test(cx);
    fails += ple_test(cx);
    std::printf("%s (%.1f s)\n", fails ? "SOME FAILED" : "ALL PASS", mtl::now_s() - t0);
    return fails ? 1 : 0;
}
