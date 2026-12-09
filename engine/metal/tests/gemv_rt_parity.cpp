// metal/tests/gemv_rt_parity.cpp - the register-tiled GEMV (gemv_rt.metal) against gemv.metal:
//
//   gemv_rt_parity            parity: every format, n_in 2560 / 6144 (and 640 where the format allows),
//                            NTOK 1..8, every tile: gemv_rt_<F>_<L>_<R>_<S>_<K>_<C> bitwise == gemv_<F>_<L>_<R>_<S>_<K>
//   gemv_rt_parity --bench    speed on the packs' shapes, 1 / 3 / 8 tokens: today's lane tile vs the best rt tile
//   gemv_rt_parity --bench I... only the shapes with these indices (0..7), so each run stays short
#include "mtl_rt.h"
#include "ref_quant.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
struct GemvArgs { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };
struct Cfg { int L, R, S, K; };

// the tiles gemv_rt.metal instantiates (CH = 8 for the 32-unit formats, 16 for the 16-unit ones)
std::vector<Cfg> rt_cfgs() {
    return {{16, 2, 4, 1}, {16, 4, 4, 1}, {16, 8, 4, 1}, {8, 2, 4, 1}, {8, 4, 4, 1}, {8, 8, 4, 1},
            {4, 4, 4, 1},  {4, 8, 4, 1},  {16, 2, 8, 4}, {16, 4, 8, 4}, {8, 2, 8, 1}, {8, 4, 8, 1}};
}
int unit_of(int t) {
    switch (t) {
        case ref::Q2_0: case ref::IQ3_S: case ref::IQ3_XXS: case ref::IQ2_XXS: case ref::IQ2_XS: case ref::IQ2_S:
        case ref::BF16: case ref::F32: return 16;
        default: return 32;
    }
}
int rows_per_tg(int S, int K, int L, int R) { return (S / K) * (32 / L) * R; }
bool cfg_ok(int n_in, int unit, int L, int K) {
    const int U = n_in / unit;
    return U % K == 0 && U / K >= L / 2;
}
std::string base_name(int t, int L, int R, int S, int K) {
    return "gemv_" + std::to_string(t) + "_" + std::to_string(L) + "_" + std::to_string(R) + "_" +
           std::to_string(S) + "_" + std::to_string(K);
}
std::string rt_name(int t, Cfg c) {
    return "gemv_rt_" + std::to_string(t) + "_" + std::to_string(c.L) + "_" + std::to_string(c.R) + "_" +
           std::to_string(c.S) + "_" + std::to_string(c.K);
}
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
int xkind(int t) {
    switch (t) {
        case ref::Q2_0: return 1;
        case ref::Q4_K: case ref::Q5_K: return 2;
        case ref::Q6_K: case ref::Q3_K: return 3;
        default: return 0;
    }
}
mtl::Dispatch xprep_dispatch(const mtl::Pipeline& p, const mtl::Buffer& x, const mtl::Buffer& xp, uint32_t n, uint32_t nt) {
    mtl::Dispatch d;
    d.p = &p;
    d.args = {mtl::Arg::B(x), mtl::Arg::B(xp), mtl::Arg::V(n), mtl::Arg::V(nt)};
    d.tg[0] = 256;
    d.grid[0] = (n / 16 * nt + 255) / 256;
    return d;
}
mtl::Dispatch gemv_dispatch(const mtl::Pipeline& p, const mtl::Buffer& W, const mtl::Buffer& xp, const mtl::Buffer& y,
                            GemvArgs a, size_t plane, int type, int n_out, int S, int K, int L, int R) {
    mtl::Dispatch d;
    d.p = &p;
    d.args = {mtl::Arg::B(W), mtl::Arg::B(xp, plane * xkind(type)), mtl::Arg::B(xp, plane * 4), mtl::Arg::B(y),
              mtl::Arg::V(a)};
    d.grid[0] = (n_out + rows_per_tg(S, K, L, R) - 1) / rows_per_tg(S, K, L, R);
    d.tg[0] = S * 32;
    return d;
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);  // a bench cut at its time cap keeps the lines it printed
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    const bool dbg = argc > 1 && std::string(argv[1]) == "--dbg";
    mtl::Context cx;
    const int lib = cx.compile({"quant.metal", "units.metal", "gemv.metal", "gemv_rt.metal"});
    std::printf("device %s\n", cx.device_name().c_str());
    const int MAXT = 8;
    mtl::Pipeline pprep = cx.pipeline(lib, "xprep");
    const std::vector<int> types = {ref::BF16, ref::Q8_0, ref::Q4_0, ref::Q5_0, ref::IQ4_NL, ref::IQ4_XS, ref::Q2_0,
                                    ref::IQ3_S, ref::Q3_K, ref::Q4_K, ref::Q5_K, ref::Q6_K, ref::F32};
    if (!bench) {
        int checks = 0, fails = 0;
        for (int t : types) {
            const int unit = unit_of(t);
            for (int n_in : {2560, 6144, 640}) {
                if (n_in % ref::block_elems(t)) continue;
                const int n_out = 100;   // deliberately not a multiple of the rows per threadgroup
                const size_t rb = ref::row_bytes(t, n_in);
                mtl::Buffer W = cx.alloc(rb * n_out), x = cx.alloc(4 * n_in * MAXT), y = cx.alloc(4 * n_out * MAXT),
                            y2 = cx.alloc(4 * n_out * MAXT);
                mtl::Buffer xp = cx.alloc(4 * (4 * n_in * MAXT + n_in / 16 * MAXT));
                ref::random_blocks(t, W.as<uint8_t>(), n_out, n_in, 41 + t + n_in);
                ref::Rng r(11 + n_in);
                for (int i = 0; i < n_in * MAXT; ++i) x.as<float>()[i] = r.sym();
                cx.run({xprep_dispatch(pprep, x, xp, n_in, MAXT)});
                const size_t plane = (size_t)4 * n_in * MAXT;
                std::vector<float> wf((size_t)n_in * n_out);
                ref::dequant(t, W.ptr, wf.data(), wf.size());
                for (int nt = 1; nt <= MAXT; ++nt) {
                    double se = 0, sr = 0;
                    int diff = 0;
                    std::string bestk;
                    for (Cfg c : rt_cfgs()) {
                        if (!cfg_ok(n_in, unit, c.L, c.K)) continue;
                        mtl::Pipeline pr = cx.pipeline(lib, rt_name(t, c), mtl::Constants().i(1, nt));
                        mtl::Pipeline pb = cx.pipeline(lib, base_name(t, c.L, 1, c.S, c.K), mtl::Constants().i(0, nt));  // gemv's NR=1 tile: same LPR, SG, KS
                        GemvArgs a{(uint32_t)n_in, (uint32_t)n_out, (uint32_t)nt, (uint32_t)rb, (uint32_t)n_in,
                                   (uint32_t)n_out};
                        std::memset(y.ptr, 0, y.bytes);
                        std::memset(y2.ptr, 0, y2.bytes);
                        cx.run({gemv_dispatch(pr, W, xp, y, a, plane, t, n_out, c.S, c.K, c.L, c.R)});
                        cx.run({gemv_dispatch(pb, W, xp, y2, a, plane, t, n_out, c.S, c.K, c.L, 1)});
                        ++checks;
                        if (std::memcmp(y.ptr, y2.ptr, 4 * (size_t)n_out * nt) != 0) {
                            ++diff; bestk = rt_name(t, c);
                            if (dbg) {
                                std::printf("tile %s vs %s\n", rt_name(t, c).c_str(), base_name(t, c.L, 1, c.S, c.K).c_str());
                                for (int tt = 0; tt < nt; ++tt)
                                    for (int o = 0; o < n_out; ++o)
                                        if (y.as<float>()[tt * n_out + o] != y2.as<float>()[tt * n_out + o]) {
                                            double refv = 0;
                                            for (int k = 0; k < n_in; ++k)
                                                refv += (double)wf[(size_t)o * n_in + k] * x.as<float>()[tt * n_in + k];
                                            std::printf("   first diff t %d row %d: rt %.6f gemv %.6f ref %.6f\n", tt, o,
                                                      y.as<float>()[tt * n_out + o], y2.as<float>()[tt * n_out + o], refv);
                                            break;
                                        }
                            }
                        }
                        for (int tt = 0; tt < nt; ++tt)
                            for (int o = 0; o < n_out; ++o) {
                                double refv = 0;
                                for (int k = 0; k < n_in; ++k)
                                    refv += (double)wf[(size_t)o * n_in + k] * x.as<float>()[tt * n_in + k];
                                const double e = y.as<float>()[tt * n_out + o] - refv;
                                se += e * e;
                                sr += refv * refv;
                            }
                    }
                    const double rel = std::sqrt(se / sr);
                    const bool ok = diff == 0 && rel < 1e-5 && std::isfinite(rel);
                    fails += !ok;
                    std::printf("rt parity %-7s n_in %5d ntok %d: %d tiles, bitwise vs gemv %s, rel L2 %.2e  %s%s\n",
                                ref::type_name(t), n_in, nt, checks, diff ? "NO" : "yes", rel, ok ? "PASS" : "FAIL",
                                diff ? (" last " + bestk).c_str() : "");
                }
                cx.free(W); cx.free(x); cx.free(y); cx.free(y2); cx.free(xp);
            }
        }
        std::printf("%s (%d checks)\n", fails ? "SOME FAILED" : "ALL PASS", checks);
        return fails ? 1 : 0;
    }

    struct Shape { const char* name; int type, n_in, n_out; };
    const std::vector<Shape> shapes = {{"gdn qkv", ref::IQ4_XS, 2560, 10240}, {"gdn qkv", ref::Q3_K, 2560, 10240},
                                       {"gdn qkv", ref::Q4_K, 2560, 10240},   {"gdn qkv", ref::Q6_K, 2560, 10240},
                                       {"gdn out", ref::Q5_K, 6144, 2560},    {"qsa q", ref::Q2_0, 2560, 12288},
                                       {"router", ref::BF16, 2560, 512},      {"lm head", ref::Q5_K, 2560, 248320}};
    std::printf("%-9s %-7s %5s | %9s %9s | %s\n", "shape", "type", "ntok", "lane us", "rt us", "rt GB/s (best tile)");
    std::vector<bool> pick(shapes.size(), argc <= 2);
    for (int a = 2; a < argc; ++a) pick.at(std::stoi(argv[a])) = true;
    for (size_t si = 0; si < shapes.size(); ++si) {
        if (!pick[si]) continue;
        const Shape& s = shapes[si];
        const size_t rb = ref::row_bytes(s.type, s.n_in), mb = rb * s.n_out;
        const int copies = (int)std::max<size_t>(4, std::min<size_t>(64, (1ull << 30) / mb));
        mtl::Buffer W = cx.alloc(mb * copies), x = cx.alloc(4 * s.n_in * MAXT),
                    y = cx.alloc(4 * (size_t)s.n_out * MAXT),
                    xp = cx.alloc(4 * (4 * s.n_in * MAXT + s.n_in / 16 * MAXT));
        {
            std::vector<uint8_t> tmp(mb);
            ref::random_blocks(s.type, tmp.data(), s.n_out, s.n_in, 3, 0.02f);
            for (int c = 0; c < copies; ++c) std::memcpy(W.as<uint8_t>() + (size_t)c * mb, tmp.data(), mb);
        }
        ref::Rng r(5);
        for (int i = 0; i < s.n_in * MAXT; ++i) x.as<float>()[i] = r.sym();
        cx.run({xprep_dispatch(pprep, x, xp, s.n_in, MAXT)});
        const size_t plane = (size_t)4 * s.n_in * MAXT;
        auto time = [&](std::vector<mtl::Dispatch>& ds) {
            cx.warm(ds, 0.1);
            std::vector<double> t;
            for (int i = 0; i < 5; ++i) t.push_back(cx.run(ds) / ds.size());
            return median(t);
        };
        double t1 = 0;
        for (int nt : {1, 3, 8}) {
            // today's lane GEMV with its usual tile (as mma_parity picks it)
            const int L = s.n_in >= 6144 ? 32 : (s.n_out <= 640 || s.type == ref::Q2_0 || s.type == ref::BF16) ? 32 : 16;
            const int S = s.n_in >= 6144 ? 8 : 4, K = s.n_in >= 6144 ? 2 : 1;
            mtl::Pipeline pl = cx.pipeline(lib, base_name(s.type, L, 1, S, K), mtl::Constants().i(0, nt));
            GemvArgs ga{(uint32_t)s.n_in, (uint32_t)s.n_out, (uint32_t)nt, (uint32_t)rb, (uint32_t)s.n_in,
                        (uint32_t)s.n_out};
            std::vector<mtl::Dispatch> dl;
            for (int k = 0; k < std::max(copies, 16); ++k)
                dl.push_back(gemv_dispatch(pl, W, xp, y, ga, plane, s.type, s.n_out, S, K, L, 1));
            const double tl = time(dl);
            double best = 1e9;
            std::string bk;
            for (Cfg c : rt_cfgs()) {
                if (!cfg_ok(s.n_in, unit_of(s.type), c.L, c.K)) continue;
                mtl::Pipeline pr = cx.pipeline(lib, rt_name(s.type, c), mtl::Constants().i(1, nt));
                std::vector<mtl::Dispatch> dr;
                for (int k = 0; k < std::max(copies, 16); ++k)
                    dr.push_back(gemv_dispatch(pr, W, xp, y, ga, plane, s.type, s.n_out, c.S, c.K, c.L, c.R));
                const double tr = time(dr);
                if (tr < best) { best = tr; bk = rt_name(s.type, c); }
            }
            if (nt == 1) t1 = best;
            std::printf("%-9s %-7s %5d | %9.2f %9.2f | %6.1f GB/s (%s)  rt 8/1 %.2f\n", s.name, ref::type_name(s.type),
                        nt, tl * 1e6, best * 1e6, mb / best / 1e9, bk.c_str(), best / t1);
        }
        cx.free(W); cx.free(x); cx.free(y); cx.free(xp);
    }
    return 0;
}
