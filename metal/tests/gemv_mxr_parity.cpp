// metal/tests/gemv_mxr_parity.cpp - variant 2 of the matrix-unit Q3_K decode GEMV (gemv_mxr.metal): both operands
// are cooperative tensors, no threadgroup memory, no barriers, one matmul2d per 32 of K.
//   gemv_mxr_parity            parity against the same CPU double reference as gemv_mx_parity (the fp16-rounded
//                            weights and x; relative L2 < 1e-5), identity (a token's outputs are bitwise the same
//                            alone as inside a window of N), SG = 1 (input cooperative tensors need a single
//                            simdgroup), n_in 2560 with n_out 10240 / 6144 and the small shapes
//   gemv_mxr_parity --bench    speed on the two shapes, 1 / 3 / 8 tokens: the lane GEMV, gemv_mx, gemv_mx2, gemv_mxr
//   gemv_mxr_parity --bench I... only the shapes with these indices (0..1), so each run stays short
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

float h16(float v) { return ref::f16_to_f32(ref::f32_to_f16(v)); }
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

// the lane GEMV reads its x from xprep's planes (Q3_K: the pre-scaled plane 3, the sums in plane 4), not raw halves
mtl::Dispatch xprep_dispatch(const mtl::Pipeline& p, const mtl::Buffer& x, const mtl::Buffer& xp, uint32_t n,
                             uint32_t nt) {
    mtl::Dispatch d;
    d.p = &p;
    d.args = {mtl::Arg::B(x), mtl::Arg::B(xp), mtl::Arg::V(n), mtl::Arg::V(nt)};
    d.tg[0] = 256;
    d.grid[0] = (n / 16 * nt + 255) / 256;
    return d;
}

std::string lane_name(int type, int n_in, int n_out) {
    const int L = n_in >= 6144 ? 32 : (n_out <= 640 || type == ref::Q2_0 || type == ref::BF16) ? 32 : 16;
    const int S = n_in >= 6144 ? 8 : 4, K = n_in >= 6144 ? 2 : 1;
    return "gemv_" + std::to_string(type) + "_" + std::to_string(L) + "_1_" + std::to_string(S) + "_" +
           std::to_string(K);
}

mtl::Dispatch mx_dispatch(const mtl::Pipeline& p, const mtl::Buffer& W, const mtl::Buffer& xh, const mtl::Buffer& Y,
                          MxArgs a, int TN, int SG, size_t woff) {
    mtl::Dispatch d;
    d.p = &p;
    d.args = {mtl::Arg::B(W, woff), mtl::Arg::B(xh), mtl::Arg::B(Y), mtl::Arg::V(a)};
    d.grid[0] = (a.n_out + TN - 1) / TN;
    d.tg[0] = SG * 32;
    return d;
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    mtl::Context cx;
    const int lib = cx.compile({"quant.metal", "units.metal", "mma.metal", "gemv.metal", "gemv_mx.metal",
                                "gemv_mx2.metal", "gemv_mxr.metal"});
    std::printf("device %s\n", cx.device_name().c_str());
    const int MAXT = 8;
    const int TY = ref::Q3_K;
    // input cooperative tensors require a single simdgroup (MPPTensorOpsMatMul2dImpl.h:5264), so SG = 1 only
    const std::vector<int> sg_cfgs = {1};

    if (!bench) {
        int checks = 0, fails = 0;
        const std::vector<std::pair<int, int>> shapes = {{2560, 10240}, {2560, 6144}, {512, 100}, {256, 48}};
        for (auto [n_in, n_out] : shapes) {
            const size_t rb = ref::row_bytes(TY, n_in);
            mtl::Buffer W = cx.alloc(rb * n_out), xh = cx.alloc(2 * (size_t)n_in * MAXT),
                        Y = cx.alloc(4 * (size_t)n_out * MAXT), Y2 = cx.alloc(4 * (size_t)n_out * MAXT);
            ref::random_blocks(TY, W.as<uint8_t>(), n_out, n_in, 71 + n_in, 0.02f);
            ref::Rng r(13 + n_in);
            std::vector<float> xf((size_t)n_in * MAXT);
            for (size_t i = 0; i < (size_t)n_in * MAXT; ++i) xf[i] = r.sym();
            std::vector<float> wh((size_t)n_out * n_in), xh16((size_t)n_in * MAXT);
            ref::dequant(TY, W.ptr, wh.data(), wh.size());
            for (size_t i = 0; i < (size_t)n_out * n_in; ++i) wh[i] = h16(wh[i]);
            for (size_t i = 0; i < (size_t)n_in * MAXT; ++i) {
                xh16[i] = h16(xf[i]);
                xh.as<half>()[i] = half(xh16[i]);
            }
            std::vector<double> refv((size_t)n_out * MAXT, 0.0);
            for (int t = 0; t < MAXT; ++t)
                for (int n = 0; n < n_out; ++n) {
                    double s = 0;
                    for (int k = 0; k < n_in; ++k) s += (double)wh[(size_t)n * n_in + k] * xh16[(size_t)t * n_in + k];
                    refv[(size_t)t * n_out + n] = s;
                }
            for (int sg : sg_cfgs) {
                const std::string nm = "gemv_mxr_" + std::to_string(sg);
                for (int nt = 1; nt <= MAXT; ++nt) {
                    mtl::Pipeline p = cx.pipeline(lib, nm, mtl::Constants().i(12, nt));
                    MxArgs a{n_in, n_out, (int)rb};
                    std::memset(Y.ptr, 0, Y.bytes);
                    mtl::Dispatch d;
                    d.p = &p;
                    d.args = {mtl::Arg::B(W), mtl::Arg::B(xh), mtl::Arg::B(Y), mtl::Arg::V(a)};
                    d.grid[0] = (n_out + 31) / 32;
                    d.tg[0] = sg * 32;
                    cx.run({d});
                    double se = 0, sr = 0;
                    for (int t = 0; t < nt; ++t)
                        for (int n = 0; n < n_out; ++n) {
                            const double e = Y.as<float>()[t * n_out + n] - refv[t * n_out + n];
                            se += e * e; sr += refv[t * n_out + n] * refv[t * n_out + n];
                        }
                    const double rel = std::sqrt(se / sr);
                    const bool ok = rel < 1e-5 && std::isfinite(rel);
                    ++checks; fails += !ok;
                    std::printf("mxr parity %4dx%4d %-12s ntok %d: rel L2 %.2e  %s\n", n_in, n_out, nm.c_str(), nt,
                                rel, ok ? "PASS" : "FAIL");
                }
                for (int nt = 2; nt <= MAXT; ++nt) {
                    mtl::Pipeline p = cx.pipeline(lib, nm, mtl::Constants().i(12, nt));
                    mtl::Pipeline p1 = cx.pipeline(lib, nm, mtl::Constants().i(12, 1));
                    MxArgs a{n_in, n_out, (int)rb};
                    std::memset(Y.ptr, 0, Y.bytes);
                    mtl::Dispatch d;
                    d.p = &p;
                    d.args = {mtl::Arg::B(W), mtl::Arg::B(xh), mtl::Arg::B(Y), mtl::Arg::V(a)};
                    d.grid[0] = (n_out + 31) / 32;
                    d.tg[0] = sg * 32;
                    cx.run({d});
                    mtl::Buffer x1 = cx.alloc(2 * (size_t)n_in * MAXT);
                    int idiff = 0;
                    for (int t = 0; t < nt; ++t) {
                        std::fill(x1.as<half>(), x1.as<half>() + (size_t)n_in * MAXT, half(0.0f));
                        for (int k = 0; k < n_in; ++k) x1.as<half>()[k] = xh.as<half>()[t * n_in + k];
                        std::memset(Y2.ptr, 0, Y2.bytes);
                        mtl::Dispatch d1;
                        d1.p = &p1;
                        d1.args = {mtl::Arg::B(W), mtl::Arg::B(x1), mtl::Arg::B(Y2), mtl::Arg::V(a)};
                        d1.grid[0] = (n_out + 31) / 32;
                        d1.tg[0] = sg * 32;
                        cx.run({d1});
                        if (std::memcmp(Y.as<float>() + (size_t)t * n_out, Y2.as<float>(), 4 * (size_t)n_out) != 0)
                            ++idiff;
                    }
                    cx.free(x1);
                    ++checks; fails += (idiff != 0);
                    std::printf("mxr identity %4dx%4d %-12s window %d: %d/%d tokens differ  %s\n", n_in, n_out,
                                nm.c_str(), nt, idiff, nt, idiff ? "FAIL" : "PASS");
                }
            }
            cx.free(W); cx.free(xh); cx.free(Y); cx.free(Y2);
        }
        std::printf("%s (%d checks)\n", fails ? "SOME FAILED" : "ALL PASS", checks);
        return fails ? 1 : 0;
    }

    struct Shape { const char* name; int n_in, n_out; };
    const std::vector<Shape> shapes = {{"gdn qkv", 2560, 10240}, {"gdn out", 2560, 6144}};
    std::vector<bool> pick(shapes.size(), argc <= 2);
    for (int a = 2; a < argc; ++a) pick.at(std::stoi(argv[a])) = true;
    std::printf("%-9s %5s | %9s | %s\n", "shape", "ntok", "lane us", "gemv_mx us | gemv_mx2 us | gemv_mxr us");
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
        for (size_t i = 0; i < (size_t)s.n_in * MAXT; ++i) {
            x.as<float>()[i] = r.sym();
            xh.as<half>()[i] = half(x.as<float>()[i]);
        }
        mtl::Pipeline pprep = cx.pipeline(lib, "xprep");
        cx.run({xprep_dispatch(pprep, x, xp, s.n_in, MAXT)});
        const size_t plane = (size_t)4 * s.n_in * MAXT;
        auto time = [&](std::vector<mtl::Dispatch>& ds) {
            cx.warm(ds, 0.1);
            std::vector<double> t;
            for (int i = 0; i < 5; ++i) t.push_back(cx.run(ds) / ds.size());
            return median(t);
        };
        auto mxr = [&](const mtl::Pipeline& p, MxArgs a, int SG, size_t woff) {
            mtl::Dispatch d;
            d.p = &p;
            d.args = {mtl::Arg::B(W, woff), mtl::Arg::B(xh), mtl::Arg::B(Y), mtl::Arg::V(a)};
            d.grid[0] = (a.n_out + 31) / 32;
            d.tg[0] = SG * 32;
            return d;
        };
        for (int nt : {1, 3, 8}) {
            const std::string ln = lane_name(TY, s.n_in, s.n_out);
            mtl::Pipeline pl = cx.pipeline(lib, ln, mtl::Constants().i(0, nt));
            GemvArgs ga{(uint32_t)s.n_in, (uint32_t)s.n_out, (uint32_t)nt, (uint32_t)rb, (uint32_t)s.n_in,
                        (uint32_t)s.n_out};
            const int L = s.n_in >= 6144 ? 32 : 16, S = s.n_in >= 6144 ? 8 : 4, K = s.n_in >= 6144 ? 2 : 1;
            const int rpr = (S / K) * (32 / L);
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
            MxArgs ma{s.n_in, s.n_out, (int)rb};
            double best1 = 1e9, best2 = 1e9, best3 = 1e9;
            std::string bk1, bk2, bk3;
            for (int TN : {16, 32, 64})
                for (int SG : {1, 2, 4}) {
                    const std::string nm = "gemv_mx_" + std::to_string(TN) + "_" + std::to_string(SG);
                    mtl::Pipeline p = cx.pipeline(lib, nm, mtl::Constants().i(10, nt));
                    std::vector<mtl::Dispatch> dm;
                    for (int k = 0; k < std::max(copies, 16); ++k)
                        dm.push_back(mx_dispatch(p, W, xh, Y, ma, TN, SG, (size_t)(k % copies) * mb));
                    const double tm = time(dm);
                    if (tm < best1) { best1 = tm; bk1 = nm; }
                }
            // TN = 32 does not fit: 32 rows x 512 halves is 32 KB of threadgroup memory before the x slice
            for (int TN : {16})
                for (int SG : {1, 2, 4}) {
                    const std::string nm = "gemv_mx2_" + std::to_string(TN) + "_" + std::to_string(SG);
                    mtl::Pipeline p = cx.pipeline(lib, nm, mtl::Constants().i(11, nt));
                    std::vector<mtl::Dispatch> dm;
                    for (int k = 0; k < std::max(copies, 16); ++k)
                        dm.push_back(mx_dispatch(p, W, xh, Y, ma, TN, SG, (size_t)(k % copies) * mb));
                    const double tm = time(dm);
                    if (tm < best2) { best2 = tm; bk2 = nm; }
                }
            for (int SG : sg_cfgs) {
                const std::string nm = "gemv_mxr_" + std::to_string(SG);
                mtl::Pipeline p = cx.pipeline(lib, nm, mtl::Constants().i(12, nt));
                std::vector<mtl::Dispatch> dm;
                for (int k = 0; k < std::max(copies, 16); ++k)
                    dm.push_back(mxr(p, ma, SG, (size_t)(k % copies) * mb));
                const double tm = time(dm);
                if (tm < best3) { best3 = tm; bk3 = nm; }
            }
            std::printf("%-9s %5d | %9.2f | %9.2f (%s) | %9.2f (%s) | %9.2f (%s)  mxr/lane %.2f\n", s.name, nt,
                        tl * 1e6, best1 * 1e6, bk1.c_str(), best2 * 1e6, bk2.c_str(), best3 * 1e6, bk3.c_str(),
                        best3 / tl);
        }
        cx.free(W); cx.free(x); cx.free(xh); cx.free(Y); cx.free(xp);
    }
    return 0;
}
