// metal/tests/gemv_mx_parity.cpp - the matrix-unit decode GEMV (gemv_mx.metal) for Q3_K:
//
//   gemv_mx_parity            parity: against a CPU double reference built from the same Q3_K decode and the same
//                            half-rounded x and weights (relative L2 < 1e-5), identity (a token's outputs are
//                            bitwise the same alone as inside a window of N), every TN/SG variant, n_in 2560 with
//                            n_out 10240 / 6144 and small shapes
//   gemv_mx_parity --bench    speed on the two shapes, 1 / 3 / 8 tokens: today's lane GEMV vs every gemv_mx variant
//   gemv_mx_parity --bench I... only the shapes with these indices (0..1), so each run stays short
#include "mtl_rt.h"
#include "ref_quant.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using half = __fp16;

namespace {
struct MxArgs { int n_in, n_out, row_bytes; };
struct GemvArgs { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };
struct Cfg { int TN, SG; };

const std::vector<Cfg> mx_cfgs = {{16, 1}, {16, 2}, {16, 4}, {32, 1}, {32, 2}, {32, 4}, {64, 1}, {64, 2}, {64, 4}};
std::string mx_name(Cfg c) { return "gemv_mx_" + std::to_string(c.TN) + "_" + std::to_string(c.SG); }
float h16(float v) { return ref::f16_to_f32(ref::f32_to_f16(v)); }
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

// the tile gemv_rt_parity's bench picks for the lane GEMV
std::string lane_name(int type, int n_in, int n_out) {
    const int L = n_in >= 6144 ? 32 : (n_out <= 640 || type == ref::Q2_0 || type == ref::BF16) ? 32 : 16;
    const int S = n_in >= 6144 ? 8 : 4, K = n_in >= 6144 ? 2 : 1;
    return "gemv_" + std::to_string(type) + "_" + std::to_string(L) + "_1_" + std::to_string(S) + "_" +
           std::to_string(K);
}
mtl::Dispatch xprep_dispatch(const mtl::Pipeline& p, const mtl::Buffer& x, const mtl::Buffer& xp, uint32_t n,
                             uint32_t nt) {
    mtl::Dispatch d;
    d.p = &p;
    d.args = {mtl::Arg::B(x), mtl::Arg::B(xp), mtl::Arg::V(n), mtl::Arg::V(nt)};
    d.tg[0] = 256;
    d.grid[0] = (n / 16 * nt + 255) / 256;
    return d;
}

mtl::Dispatch mx_dispatch(const mtl::Pipeline& p, const mtl::Buffer& W, const mtl::Buffer& xh, const mtl::Buffer& Y,
                          MxArgs a, Cfg c, size_t woff) {
    mtl::Dispatch d;
    d.p = &p;
    d.args = {mtl::Arg::B(W, woff), mtl::Arg::B(xh), mtl::Arg::B(Y), mtl::Arg::V(a)};
    d.grid[0] = (a.n_out + c.TN - 1) / c.TN;
    d.tg[0] = c.SG * 32;
    return d;
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);  // a bench cut at its time cap keeps the lines it printed
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    const bool dbg = argc > 1 && std::string(argv[1]) == "--dbg";
    mtl::Context cx;
    const int lib = cx.compile({"quant.metal", "units.metal", "mma.metal", "gemv.metal", "gemv_mx.metal"});
    std::printf("device %s\n", cx.device_name().c_str());
    const int MAXT = 8;
    const int TY = ref::Q3_K;

    if (!bench) {
        int checks = 0, fails = 0;
        // Q3_K's blocks are 256 wide, so n_in must be a multiple of 256 (as dense_mm_parity also requires)
        const std::vector<std::pair<int, int>> shapes = {{2560, 10240}, {2560, 6144}, {512, 100}, {256, 48}};
        for (auto [n_in, n_out] : shapes) {
            const size_t rb = ref::row_bytes(TY, n_in);
            mtl::Buffer W = cx.alloc(rb * n_out), x = cx.alloc(4 * (size_t)n_in * MAXT),
                        xh = cx.alloc(2 * (size_t)n_in * MAXT), Y = cx.alloc(4 * (size_t)n_out * MAXT),
                        Y2 = cx.alloc(4 * (size_t)n_out * MAXT);
            ref::random_blocks(TY, W.as<uint8_t>(), n_out, n_in, 71 + n_in, 0.02f);
            ref::Rng r(13 + n_in);
            for (size_t i = 0; i < (size_t)n_in * MAXT; ++i) x.as<float>()[i] = r.sym();
            // the operands the kernel sees: x and W rounded to fp16
            std::vector<float> wh((size_t)n_out * n_in), xh16((size_t)n_in * MAXT);
            ref::dequant(TY, W.ptr, wh.data(), wh.size());
            for (size_t i = 0; i < (size_t)n_out * n_in; ++i) wh[i] = h16(wh[i]);
            for (size_t i = 0; i < (size_t)n_in * MAXT; ++i) { xh16[i] = h16(x.as<float>()[i]); xh.as<half>()[i] = half(xh16[i]); }
            std::vector<double> refv((size_t)n_out * MAXT, 0.0);
            for (int t = 0; t < MAXT; ++t)
                for (int n = 0; n < n_out; ++n) {
                    double s = 0;
                    for (int k = 0; k < n_in; ++k) s += (double)wh[(size_t)n * n_in + k] * xh16[(size_t)t * n_in + k];
                    refv[(size_t)t * n_out + n] = s;
                }
            if (dbg) {
                Cfg c{16, 1};
                mtl::Pipeline p = cx.pipeline(lib, mx_name(c), mtl::Constants().i(10, 1));
                MxArgs a{n_in, n_out, (int)rb};
                std::memset(Y.ptr, 0, Y.bytes);
                cx.run({mx_dispatch(p, W, xh, Y, a, c, 0)});
                for (int n = 0; n < 4; ++n) {
                    double cum = 0;
                    std::printf("dbg row %d kernel %.6f | chunk cum:", n, Y.as<float>()[n]);
                    for (int ch = 0; ch < n_in / 128; ++ch) {
                        for (int k = ch * 128; k < (ch + 1) * 128; ++k)
                            cum += (double)wh[(size_t)n * n_in + k] * xh16[(size_t)k];
                        std::printf(" %d:%.6f", ch, cum);
                    }
                    std::printf("\n");
                }
            }
            for (Cfg c : mx_cfgs) {
                for (int nt = 1; nt <= MAXT; ++nt) {
                    mtl::Pipeline p = cx.pipeline(lib, mx_name(c), mtl::Constants().i(10, nt));
                    MxArgs a{n_in, n_out, (int)rb};
                    std::memset(Y.ptr, 0, Y.bytes);
                    cx.run({mx_dispatch(p, W, xh, Y, a, c, 0)});
                    double se = 0, sr = 0;
                    for (int t = 0; t < nt; ++t)
                        for (int n = 0; n < n_out; ++n) {
                            const double e = Y.as<float>()[t * n_out + n] - refv[t * n_out + n];
                            se += e * e; sr += refv[t * n_out + n] * refv[t * n_out + n];
                        }
                    const double rel = std::sqrt(se / sr);
                    const bool ok = rel < 1e-5 && std::isfinite(rel);
                    ++checks; fails += !ok;
                    std::printf("mx parity %4dx%4d %-12s ntok %d: rel L2 %.2e  %s\n", n_in, n_out, mx_name(c).c_str(),
                                nt, rel, ok ? "PASS" : "FAIL");
                }
                // identity: every token of a window of N matches the same token run alone
                for (int nt = 2; nt <= MAXT; ++nt) {
                    mtl::Pipeline p = cx.pipeline(lib, mx_name(c), mtl::Constants().i(10, nt));
                    mtl::Pipeline p1 = cx.pipeline(lib, mx_name(c), mtl::Constants().i(10, 1));  // one token alone
                    MxArgs a{n_in, n_out, (int)rb};
                    std::memset(Y.ptr, 0, Y.bytes);
                    cx.run({mx_dispatch(p, W, xh, Y, a, c, 0)});
                    mtl::Buffer x1 = cx.alloc(2 * (size_t)n_in * MAXT);
                    int idiff = 0;
                    for (int t = 0; t < nt; ++t) {
                        // token t alone: its x row in row 0, the other 7 rows zero
                        std::fill(x1.as<half>(), x1.as<half>() + (size_t)n_in * MAXT, half(0.0f));
                        for (int k = 0; k < n_in; ++k) x1.as<half>()[k] = xh.as<half>()[t * n_in + k];
                        std::memset(Y2.ptr, 0, Y2.bytes);
                        cx.run({mx_dispatch(p1, W, x1, Y2, a, c, 0)});
                        if (std::memcmp(Y.as<float>() + (size_t)t * n_out, Y2.as<float>(), 4 * (size_t)n_out) != 0) ++idiff;
                    }
                    cx.free(x1);
                    ++checks; fails += (idiff != 0);
                    std::printf("mx identity %4dx%4d %-12s window %d: %d/%d tokens differ  %s\n", n_in, n_out,
                                mx_name(c).c_str(), nt, idiff, nt, idiff ? "FAIL" : "PASS");
                }
            }
            cx.free(W); cx.free(x); cx.free(xh); cx.free(Y); cx.free(Y2);
        }
        std::printf("%s (%d checks)\n", fails ? "SOME FAILED" : "ALL PASS", checks);
        return fails ? 1 : 0;
    }

    struct Shape { const char* name; int n_in, n_out; };
    const std::vector<Shape> shapes = {{"gdn qkv", 2560, 10240}, {"gdn out", 2560, 6144}};
    std::printf("%-9s %5s | %9s | %s\n", "shape", "ntok", "lane us", "gemv_mx us (best TN/SG)");
    std::vector<bool> pick(shapes.size(), argc <= 2);
    for (int a = 2; a < argc; ++a) pick.at(std::stoi(argv[a])) = true;
    mtl::Pipeline pprep = cx.pipeline(lib, "xprep");
    for (size_t si = 0; si < shapes.size(); ++si) {
        if (!pick[si]) continue;
        const Shape& s = shapes[si];
        const size_t rb = ref::row_bytes(TY, s.n_in), mb = rb * s.n_out;
        const int copies = (int)std::max<size_t>(4, std::min<size_t>(64, (1ull << 30) / mb));
        mtl::Buffer W = cx.alloc(mb * copies), x = cx.alloc(4 * (size_t)s.n_in * MAXT),
                    xh = cx.alloc(2 * (size_t)s.n_in * MAXT), Y = cx.alloc(4 * (size_t)s.n_out * MAXT),
                    xp = cx.alloc(4 * (4 * (size_t)s.n_in * MAXT + s.n_in / 16 * MAXT));
        {
            std::vector<uint8_t> tmp(mb);
            ref::random_blocks(TY, tmp.data(), s.n_out, s.n_in, 3, 0.02f);
            for (int c = 0; c < copies; ++c) std::memcpy(W.as<uint8_t>() + (size_t)c * mb, tmp.data(), mb);
        }
        ref::Rng r(5);
        for (size_t i = 0; i < (size_t)s.n_in * MAXT; ++i) x.as<float>()[i] = r.sym();
        for (size_t i = 0; i < (size_t)s.n_in * MAXT; ++i) xh.as<half>()[i] = half(x.as<float>()[i]);
        cx.run({xprep_dispatch(pprep, x, xp, s.n_in, MAXT)});
        const size_t plane = (size_t)4 * s.n_in * MAXT;
        auto time = [&](std::vector<mtl::Dispatch>& ds) {
            cx.warm(ds, 0.1);
            std::vector<double> t;
            for (int i = 0; i < 5; ++i) t.push_back(cx.run(ds) / ds.size());
            return median(t);
        };
        for (int nt : {1, 3, 8}) {
            // today's lane GEMV, its usual tile, weight copies rotated per dispatch
            const std::string ln = lane_name(TY, s.n_in, s.n_out);
            mtl::Pipeline pl = cx.pipeline(lib, ln, mtl::Constants().i(0, nt));
            GemvArgs ga{(uint32_t)s.n_in, (uint32_t)s.n_out, (uint32_t)nt, (uint32_t)rb, (uint32_t)s.n_in,
                        (uint32_t)s.n_out};
            const int L = s.n_in >= 6144 ? 32 : 16, S = s.n_in >= 6144 ? 8 : 4, K = s.n_in >= 6144 ? 2 : 1;
            const int rpr = (S / K) * (32 / L) * 1;
            std::vector<mtl::Dispatch> dl;
            for (int k = 0; k < std::max(copies, 16); ++k) {
                mtl::Dispatch d;
                d.p = &pl;
                d.args = {mtl::Arg::B(W, (size_t)(k % copies) * mb), mtl::Arg::B(xp, plane * 3),
                          mtl::Arg::B(xp, plane * 4), mtl::Arg::B(Y), mtl::Arg::V(ga)};
                d.grid[0] = (s.n_out + rpr - 1) / rpr;
                d.tg[0] = S * 32;
                dl.push_back(d);
            }
            const double tl = time(dl);
            double best = 1e9; std::string bk;
            MxArgs ma{s.n_in, s.n_out, (int)rb};
            for (Cfg c : mx_cfgs) {
                mtl::Pipeline p = cx.pipeline(lib, mx_name(c), mtl::Constants().i(10, nt));
                std::vector<mtl::Dispatch> dm;
                for (int k = 0; k < std::max(copies, 16); ++k)
                    dm.push_back(mx_dispatch(p, W, xh, Y, ma, c, (size_t)(k % copies) * mb));
                const double tm = time(dm);
                if (tm < best) { best = tm; bk = mx_name(c); }
            }
            std::printf("%-9s %5d | %9.2f | %9.2f (%s)  mx/lane %.2f\n", s.name, nt, tl * 1e6, best * 1e6, bk.c_str(),
                        best / tl);
        }
        cx.free(W); cx.free(x); cx.free(xh); cx.free(Y); cx.free(xp);
    }
    return 0;
}
