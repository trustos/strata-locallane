// metal/tests/dense_i8_bench.cpp - dense prompt projections with 8-bit operands (dense_i8.metal) against the fp16
// ones (dense_mm.metal): the error against the fp16 result and the speed, on the packs' shapes for a 2048-token chunk.
#include "mtl_rt.h"
#include "ref_quant.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {
struct GemmArgs { int M, N, K, pad; };
struct I8qArgs { uint32_t K, rows; };
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
}  // namespace

int main() {
    mtl::Context cx;
    const int lib = cx.compile({"quant.metal", "units.metal", "mma.metal", "dense_mm.metal", "dense_i8.metal"});
    std::printf("device %s\n", cx.device_name().c_str());
    mtl::Pipeline pq = cx.pipeline(lib, "i8q");
    struct Shape { const char* name; int n_in, n_out; };
    const std::vector<Shape> shapes = {{"gdn qkv", 2560, 10240}, {"gdn gate", 2560, 6144}, {"gdn out", 6144, 2560},
                                       {"qsa q", 2560, 12288},   {"qsa k", 2560, 512},     {"hc down", 10240, 324}};
    const int T = 2048;
    for (const Shape& s : shapes) {
        const size_t nx = (size_t) T * s.n_in, nw = (size_t) s.n_out * s.n_in, ny = (size_t) T * s.n_out;
        mtl::Buffer xh = cx.alloc(2 * nx), wh = cx.alloc(2 * nw), y = cx.alloc(4 * ny), y8 = cx.alloc(4 * ny), xu = cx.alloc(nx + 4096),
                    wu = cx.alloc(nw + 4096), sa = cx.alloc(4 * T), as = cx.alloc(4 * T), sw = cx.alloc(4 * s.n_out), ws = cx.alloc(4 * s.n_out);
        ref::Rng r(7);
        // a bell shape with a few outliers a row, as activations and weights have
        auto fill = [&](mtl::Buffer& b, size_t n, float sc) {
            for (size_t i = 0; i < n; ++i) {
                float v = (r.sym() + r.sym() + r.sym() + r.sym()) * 0.5f * sc;
                if ((i % 977) == 0) v *= 4;
                b.as<uint16_t>()[i] = ref::f32_to_f16(v);
            }
        };
        fill(xh, nx, 1.0f);
        fill(wh, nw, 0.02f);
        auto build = [&](std::vector<mtl::Dispatch>& ds, int which, const std::string& gk) {
            static std::vector<mtl::Pipeline*> keep;
            mtl::Pipeline* pg = new mtl::Pipeline(cx.pipeline(lib, gk));
            keep.push_back(pg);
            int tm = 64, tn = 64;
            std::sscanf(gk.c_str(), gk[5] == 'f' ? "gemm_f16_%d_%d" : "gemm_i8_%d_%d", &tm, &tn);
            GemmArgs g{T, s.n_out, s.n_in, 0};
            if (which & 1) {
                I8qArgs a{(uint32_t) s.n_in, (uint32_t) T};
                mtl::Dispatch d; d.p = &pq; d.args = {mtl::Arg::B(xh), mtl::Arg::B(xu), mtl::Arg::B(sa), mtl::Arg::B(as), mtl::Arg::V(a)};
                d.grid[0] = T; d.tg[0] = 256; ds.push_back(d);
            }
            if (which & 2) {
                I8qArgs a{(uint32_t) s.n_in, (uint32_t) s.n_out};
                mtl::Dispatch d; d.p = &pq; d.args = {mtl::Arg::B(wh), mtl::Arg::B(wu), mtl::Arg::B(sw), mtl::Arg::B(ws), mtl::Arg::V(a)};
                d.grid[0] = s.n_out; d.tg[0] = 256; ds.push_back(d);
            }
            if (which & 4) {
                mtl::Dispatch d; d.p = pg;
                d.args = {mtl::Arg::B(xu), mtl::Arg::B(wu), mtl::Arg::B(y8), mtl::Arg::V(g), mtl::Arg::B(sa), mtl::Arg::B(as), mtl::Arg::B(sw), mtl::Arg::B(ws)};
                d.grid[0] = (s.n_out + tn - 1) / tn; d.grid[1] = (T + tm - 1) / tm; d.tg[0] = 128; ds.push_back(d);
            }
            if (which & 8) {
                mtl::Dispatch d; d.p = pg; d.args = {mtl::Arg::B(xh), mtl::Arg::B(wh), mtl::Arg::B(y), mtl::Arg::V(g)};
                d.grid[0] = (s.n_out + tn - 1) / tn; d.grid[1] = (T + tm - 1) / tm; d.tg[0] = 128; ds.push_back(d);
            }
        };
        {
            std::vector<mtl::Dispatch> ds;
            build(ds, 7, "gemm_i8_64_64_4");
            build(ds, 8, "gemm_f16_64_64_4");
            cx.run(ds);
        }
        double se = 0, sr = 0;
        for (size_t i = 0; i < ny; ++i) {
            const double a = y.as<float>()[i], b = y8.as<float>()[i];
            se += (a - b) * (a - b); sr += a * a;
        }
        auto timeit = [&](int which, const std::string& gk) {
            std::vector<mtl::Dispatch> ds;
            for (int i = 0; i < 4; ++i) build(ds, which, gk);
            cx.warm(ds, 0.2);
            std::vector<double> t;
            for (int i = 0; i < 5; ++i) t.push_back(cx.run(ds) / 4);
            return median(t);
        };
        const double tqx = timeit(1, "gemm_i8_64_64_4"), tqw = timeit(2, "gemm_i8_64_64_4");
        double b8 = 1e9, b16 = 1e9;
        std::string k8, k16;
        for (const char* gk : {"gemm_i8_64_64_4", "gemm_i8_128_64_4", "gemm_i8_64_128_4", "gemm_i8_64_32_4"}) {
            const double t = timeit(4, gk);
            if (t < b8) { b8 = t; k8 = gk; }
        }
        for (const char* gk : {"gemm_f16_64_64_4", "gemm_f16_128_64_4", "gemm_f16_64_128_4", "gemm_f16_64_32_4"}) {
            const double t = timeit(8, gk);
            if (t < b16) { b16 = t; k16 = gk; }
        }
        const double fl = 2.0 * T * s.n_in * s.n_out;
        std::printf("%-9s %5d -> %5d, T %d: rel err vs fp16 %.2e; quant x %6.1f us, quant W %7.1f us; GEMM i8 %7.1f us (%5.1f T/s, %s), "
                    "fp16 %7.1f us (%5.1f T/s, %s); i8 with both quants %.2fx of fp16\n",
                    s.name, s.n_in, s.n_out, T, std::sqrt(se / sr), tqx * 1e6, tqw * 1e6, b8 * 1e6, fl / b8 / 1e12, k8.c_str(), b16 * 1e6,
                    fl / b16 / 1e12, k16.c_str(), (tqx + tqw + b8) / b16);
    }
    return 0;
}
