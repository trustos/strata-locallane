// metal/tests/mx8_window_parity.cpp - the wiring of the int8 (STRATA_METAL_MX8) path in
// metal/src/engine/window.cpp's Window::gemv, checked on made-up weights (no model, no engine run): the exact
// dispatch pair mx8_dispatch.h builds (mx8_prep then mx8_gemv_<F>) against the exact dispatch the lane path
// builds, for ntok 1..8.
//
// Window::gemv is a private member of a class whose init() needs a real GGUF, so the closest drivable piece is
// the dispatch builder itself: the int8 half is the engine's own mx8::mx8_pair, and the lane half here mirrors
// gemv's tile selection and argument binding (window.cpp:856-896).  Pass:
//   (a) ntok >= MIN: the int8 path's y matches the lane's within rel L2 1e-5, and both dispatches sit behind a
//       barrier (the ordering the shared A scratch needs);
//   (b) ntok < MIN: the dispatch list is the lane's, so the answer is bitwise the same;
//   (c) the race the barriers are there for: two tensors of the same shape, different x, sharing one A scratch
//       with the barriers dropped - the second prep overwrites the tile the first gemv is reading.
//
//   mx8_window_parity [MIN]      (MIN = STRATA_METAL_MX8_MIN, default 5)
#include "mx8_convert.h"
#include "mx8_dispatch.h"
#include "mtl_rt.h"
#include "ref_quant.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int MAXT = 8, TN = 32;
const int fmts[] = {ref::Q3_K, ref::Q2_0, ref::IQ4_XS, ref::Q4_K, ref::Q5_K, ref::Q6_K};

// the engine's struct (metal/src/engine/window.cpp:66)
struct GemvArgs { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };

struct Act {
    mtl::Buffer b;
    int n = 0;
    size_t plane_bytes() const { return (size_t) 4 * MAXT * n; }
};

int xkind(int t) {
    switch (t) {
        case ref::Q2_0: return 1;
        case ref::Q4_K: case ref::Q5_K: return 2;
        case ref::Q6_K: case ref::Q3_K: return 3;
        default: return 0;
    }
}

// the tile Window::gemv picks with the flags off (window.cpp:856-859; the KSPLIT/NR opt-ins are off here)
struct Tile { int L, Rr, S, K; };
Tile window_tile(int t, int n_in, int n_out) {
    int L = 16, Rr = 1, S = 4, K = 1;
    if (n_in >= 6144) { L = 32; Rr = 1; S = 8; K = 2; }
    else if (n_in == 640) { L = 8; Rr = 1; S = 4; K = 1; }
    else if (n_out <= 640 || t == ref::Q2_0 || t == ref::BF16) { L = 32; Rr = 1; S = 4; K = 1; }
    return {L, Rr, S, K};
}

struct Rng {
    uint64_t s;
    uint64_t next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return s >> 33; }
};

// a window's raw x: [MAXT][n]; rows ntok.. hold a sentinel, so mx8_prep's zeroing of them is not a free win
void fill_x(std::vector<float>& x, int ntok, int n, uint64_t seed) {
    Rng r(seed);
    for (int tk = 0; tk < MAXT; ++tk)
        for (int k = 0; k < n; ++k)
            x[(size_t) tk * n + k] = tk < ntok ? (float) ((int) (r.next() % 2001) - 1000) / 1000.0f : 7.25f;
}

// Window::xprep (window.cpp:898-905)
void run_xprep(mtl::Context& cx, const mtl::Pipeline& p, const Act& out, const std::vector<float>& x, int n) {
    std::memcpy(out.b.ptr, x.data(), x.size() * 4);
    mtl::Dispatch d;
    d.p = &p;
    d.args = {mtl::Arg::B(out.b), mtl::Arg::B(out.b), mtl::Arg::V((uint32_t) n), mtl::Arg::V((uint32_t) MAXT)};
    d.tg[0] = 256;
    d.grid[0] = (uint32_t) ((n / 16 * MAXT + 255) / 256);
    cx.run_graph({d});
}

// Window::push (window.cpp:256): a barrier before every dispatch pushed while nb_ is set, then nb_ clears
void push(std::vector<mtl::Dispatch>& ds, mtl::Dispatch d, bool& nb) {
    d.barrier = !nb;
    nb = false;
    ds.push_back(std::move(d));
}

// ---- Window::gemv (window.cpp:818-896), mirrored: the int8 branch is the engine's own mx8::mx8_pair
void gemv(std::vector<mtl::Dispatch>& ds, bool mx8_on, int mx8_min, const mtl::Pipeline& lane_p,
          const mtl::Pipeline& prep_p, const mtl::Pipeline& mx8_p, int ty, int n_in, int n_out, const Act& x,
          const mtl::Buffer& W, const mtl::Buffer& MX8, size_t mx8_off, const mx8::Arrays& ar,
          const mtl::Buffer& A8, const mtl::Buffer& y, size_t y_stride, int ntok, bool& nb) {
    if (mx8_on && ntok >= mx8_min && n_in % 256 == 0 && n_out % 32 == 0) {
        auto [pr, gm] = mx8::mx8_pair(prep_p, mx8_p, x.b, A8, MX8, mx8_off, ar, n_in, n_out, ntok, y, 0, y_stride);
        nb = false;
        push(ds, pr, nb);
        push(ds, gm, nb);
        return;
    }
    const Tile c = window_tile(ty, n_in, n_out);
    mtl::Dispatch d;
    d.p = &lane_p;
    d.args = {mtl::Arg::B(W, 0), mtl::Arg::B(x.b, x.plane_bytes() * xkind(ty)),
              mtl::Arg::B(x.b, x.plane_bytes() * 4), mtl::Arg::B(y, 0),
              mtl::Arg::V(GemvArgs{(uint32_t) n_in, (uint32_t) n_out, (uint32_t) ntok, (uint32_t) ref::row_bytes(ty, n_in),
                                   (uint32_t) n_in, (uint32_t) y_stride})};
    const int rpt = (c.S / c.K) * (32 / c.L) * c.Rr;
    d.grid[0] = (uint32_t) ((n_out + rpt - 1) / rpt);
    d.tg[0] = (uint32_t) c.S * 32;
    push(ds, d, nb);
}

double rel2(const float* a, const float* b, size_t count) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double d = (double) a[i] - b[i];
        num += d * d;
        den += (double) b[i] * b[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int MIN = argc > 1 ? std::atoi(argv[1]) : 5;
    mtl::Context cx;
    const int lib = cx.compile({"quant.metal", "units.metal", "gemv.metal", "mx8.metal"});
    std::printf("mx8 window parity on %s (MIN = %d)\n", cx.device_name().c_str(), MIN);

    mtl::Pipeline xprep = cx.pipeline(lib, "xprep");
    mtl::Pipeline prep = cx.pipeline(lib, "mx8_prep");
    int fails = 0, checks = 0;

    for (int t : fmts) {
        for (int n_in : {2560, 6144}) {
            const int n_out = t == ref::Q2_0 ? 6144 : (n_in == 2560 ? 10240 : 2560);
            const size_t rb = (size_t) ref::row_bytes(t, n_in);
            std::vector<uint8_t> raw(rb * (size_t) n_out, 0);
            ref::random_blocks(t, raw.data(), n_out, n_in, 0x5eed1234ULL, 0.05f);
            mtl::Buffer W = cx.alloc(rb * (size_t) n_out);
            std::memcpy(W.ptr, raw.data(), raw.size());

            // the int8 copy sits in one engine-owned buffer, like MX8_
            const size_t need = mx8::mx8_bytes(t, n_out, n_in);
            mtl::Buffer MX8 = cx.alloc((need + 4095) / 4096 * 4096 + 4096);
            const size_t mx8_off = 0;
            mx8::Arrays ar = mx8::mx8_layout(MX8.as<uint8_t>() + mx8_off, t, n_out, n_in);
            mx8::mx8_convert_row(t, raw.data(), rb, ar, 0, n_out, n_in);

            Act x;
            x.n = n_in;
            x.b = cx.alloc(4 * ((size_t) 4 * MAXT * n_in + (size_t) MAXT * n_in / 16));
            mtl::Buffer A8 = cx.alloc((size_t) 16 * n_in * 2 + 4096);
            mtl::Buffer yA = cx.alloc((size_t) MAXT * n_out * 4);
            mtl::Buffer yB = cx.alloc((size_t) MAXT * n_out * 4);
            const Tile c = window_tile(t, n_in, n_out);
            const std::string lane_fn = "gemv_" + std::to_string(t) + "_" + std::to_string(c.L) + "_" +
                                        std::to_string(c.Rr) + "_" + std::to_string(c.S) + "_" + std::to_string(c.K);
            mtl::Pipeline mx8p = cx.pipeline(lib, "mx8_gemv_" + std::to_string(t));

            double worst = 0.0;
            for (int ntok = 1; ntok <= MAXT; ++ntok) {
                // the engine specialises the lane kernel on ntok (gemv.metal:18, function_constant 0)
                mtl::Pipeline lane = cx.pipeline(lib, lane_fn, mtl::Constants().i(0, ntok));
                std::vector<float> xv((size_t) MAXT * n_in, 0.0f);
                fill_x(xv, ntok, n_in, 0x9e3779b9ULL + (uint64_t) ntok * 7919ULL);
                run_xprep(cx, xprep, x, xv, n_in);
                std::memset(yA.ptr, 0, yA.bytes);
                std::memset(yB.ptr, 0, yB.bytes);

                std::vector<mtl::Dispatch> off_ds, on_ds;
                bool nb = false;
                gemv(off_ds, false, MIN, lane, prep, mx8p, t, n_in, n_out, x, W, MX8, mx8_off, ar, A8, yA,
                    (size_t) n_out, ntok, nb);
                cx.run_graph(off_ds);
                nb = false;
                gemv(on_ds, true, MIN, lane, prep, mx8p, t, n_in, n_out, x, W, MX8, mx8_off, ar, A8, yB,
                    (size_t) n_out, ntok, nb);
                cx.run_graph(on_ds);

                ++checks;
                // a guard so a 0.0 difference cannot mean "neither dispatch wrote anything"
                double mag = 0.0;
                for (size_t i = 0; i < (size_t) MAXT * n_out; ++i) mag = std::max(mag, (double) yA.as<float>()[i]);
                if (mag == 0.0) {
                    ++fails;
                    std::printf("  FAIL %-7s %dx%-4d ntok=%d: the lane dispatch wrote nothing\n",
                                ref::type_name(t), n_out, n_in, ntok);
                }
                if (ntok < MIN) {
                    const bool same = on_ds.size() == off_ds.size() && on_ds.size() == 1 && on_ds[0].p == off_ds[0].p &&
                                    on_ds[0].grid[0] == off_ds[0].grid[0] && on_ds[0].tg[0] == off_ds[0].tg[0];
                    const bool bit = same && std::memcmp(yA.as<uint8_t>(), yB.as<uint8_t>(), (size_t) MAXT * n_out * 4) == 0;
                    if (!bit) {
                        ++fails;
                        std::printf("  FAIL %-7s %dx%-4d ntok=%d: below MIN, not the lane dispatch "
                                    "(%zu vs %zu dispatches)\n", ref::type_name(t), n_out, n_in, ntok,
                                    on_ds.size(), off_ds.size());
                    }
                } else {
                    const double r = rel2(yB.as<float>(), yA.as<float>(), (size_t) MAXT * n_out);
                    worst = std::max(worst, r);
                    if (r > 1e-5) {
                        ++fails;
                        std::printf("  FAIL %-7s %dx%-4d ntok=%d: int8 vs lane rel L2 %.3e\n",
                                    ref::type_name(t), n_out, n_in, ntok, r);
                    }
                    if (on_ds.size() != 2 || !on_ds[0].barrier || !on_ds[1].barrier) {
                        ++fails;
                        std::printf("  FAIL %-7s %dx%-4d ntok=%d: the int8 pair is not behind barriers\n",
                                    ref::type_name(t), n_out, n_in, ntok);
                    }
                }
            }
            std::printf("  %-7s %dx%-4d: %d windows (worst int8-vs-lane rel L2 %.3e)\n", ref::type_name(t), n_out,
                        n_in, MAXT, worst);

            // (c) the race the barriers are there for: two tensors, different x, sharing one A8_, with the second
            // tensor's prep encoded before the first tensor's gemv and no barrier between them.  If the encoder
            // overlaps them, the prep writes the tile the gemv is reading.  30 runs, the worst deviation.
            {
                const int ntok = MAXT;
                mtl::Pipeline lane8 = cx.pipeline(lib, lane_fn, mtl::Constants().i(0, MAXT));
                std::vector<float> x1((size_t) MAXT * n_in, 0.0f), x2((size_t) MAXT * n_in, 0.0f);
                fill_x(x1, ntok, n_in, 0x1234567890ULL);
                fill_x(x2, ntok, n_in, 0x0F0F0F0F0FULL);
                Act x2a;
                x2a.n = n_in;
                x2a.b = cx.alloc(4 * ((size_t) 4 * MAXT * n_in + (size_t) MAXT * n_in / 16));
                mtl::Buffer yR = cx.alloc((size_t) MAXT * n_out * 4), yB2 = cx.alloc((size_t) MAXT * n_out * 4);
                run_xprep(cx, xprep, x, x1, n_in);
                run_xprep(cx, xprep, x2a, x2, n_in);
                // the reference: each pair behind its own barrier (what the engine emits)
                std::vector<mtl::Dispatch> g;
                bool nb = false;
                gemv(g, true, MIN, lane8, prep, mx8p, t, n_in, n_out, x, W, MX8, mx8_off, ar, A8, yR,
                    (size_t) n_out, ntok, nb);
                nb = false;
                gemv(g, true, MIN, lane8, prep, mx8p, t, n_in, n_out, x2a, W, MX8, mx8_off, ar, A8, yB2,
                    (size_t) n_out, ntok, nb);
                cx.run_graph(g);
                std::vector<float> ref_y((size_t) MAXT * n_out);
                std::memcpy(ref_y.data(), yR.as<float>(), ref_y.size() * 4);
                // the same work with the barriers dropped and both preps hoisted ahead of both gemvs: the second
                // prep writes the shared A8_ while the first gemv is still reading it
                auto [p1, k1] = mx8::mx8_pair(prep, mx8p, x.b, A8, MX8, mx8_off, ar, n_in, n_out, ntok, yR, 0, n_out);
                auto [p2, k2] = mx8::mx8_pair(prep, mx8p, x2a.b, A8, MX8, mx8_off, ar, n_in, n_out, ntok, yB2, 0, n_out);
                p1.barrier = p2.barrier = k1.barrier = k2.barrier = false;
                std::vector<mtl::Dispatch> g3 = {p1, p2, k1, k2};
                double worst_race = 0.0;
                for (int rep = 0; rep < 30; ++rep) {
                    std::memset(yR.ptr, 0, yR.bytes);
                    cx.run_graph(g3);
                    worst_race = std::max(worst_race, rel2(yR.as<float>(), ref_y.data(), (size_t) MAXT * n_out));
                    ++checks;
                }
                // informational: a big number here is the proof the barriers are load-bearing, not a failure
                std::printf("  %-7s %dx%-4d race probe: 30 runs of two x into one A8_ with the barriers dropped, "
                            "worst deviation %.3e (with the barriers the engine sets: 0)\n", ref::type_name(t), n_out,
                            n_in, worst_race);
                cx.free(x2a.b); cx.free(yR); cx.free(yB2);
            }

            cx.free(W); cx.free(MX8); cx.free(x.b); cx.free(A8); cx.free(yA); cx.free(yB);
        }
    }
    std::printf("%s: %d checks, %d failures\n", fails ? "FAIL" : "PASS", checks, fails);
    return fails ? 1 : 0;
}
