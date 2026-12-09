// metal/tests/mx8_parity.cpp - the first build step of the int8 (STRATA_METAL_MX8) path: does metal/src/mx8_convert.h
// convert every supported format bit-exactly, and does metal/kernels/mx8.metal (mx8_prep + mx8_gemv) match the lane
// gemv and a CPU double reference?  (docs/METAL_WRITE_SPEC.md, "The int8 path (STRATA_METAL_MX8)").
//
// Default mode is correctness; `mx8_parity bench` (written, not run here) times the lane against prep + mx8 at the
// real shapes.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "mx8_convert.h"
#include "mtl_rt.h"
#include "ref_quant.h"

namespace {

// the kernels' argument structs (metal/kernels/gemv.metal:9, metal/kernels/mx8.metal:29)
struct GemvArgs { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };
struct Mx8Args { uint32_t n_in, n_out, ntok, y_stride; };

const int MAXT = 8;
const int TM = 16, TN = 32, KS = 4;

const int fmts[] = {ref::Q3_K, ref::Q2_0, ref::IQ4_XS, ref::Q4_K, ref::Q5_K, ref::Q6_K};

// the largest real shapes of each format (the lm head is 102400 x 2560; a 4096-row cut stands in for it)
struct Shape { int t, n_out, n_in; };
const Shape real_shapes[] = {
    {ref::Q3_K, 10240, 2560}, {ref::Q2_0, 6144, 2560}, {ref::IQ4_XS, 12288, 2560},
    {ref::Q4_K, 2560, 6144},  {ref::Q5_K, 2560, 6144}, {ref::Q5_K, 4096, 2560},
    {ref::Q6_K, 10240, 2560},
};

// the tile Window::gemv picks with the flags off (metal/src/engine/window.cpp:757-796)
struct Tile { int L, Rr, S, K; };
Tile window_tile(int t, int n_in, int n_out) {
    int L = 16, Rr = 1, S = 4, K = 1;
    if (n_in >= 6144) { L = 32; S = 8; K = 2; }
    else if (n_in == 640) { L = 8; }
    else if (n_out <= 640 || t == ref::Q2_0 || t == ref::BF16) { L = 32; S = 4; K = 1; }
    return {L, Rr, S, K};
}

struct Rng {
    uint64_t s;
    Rng(uint64_t seed) : s(seed) {}
    uint64_t next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return s >> 33; }
};

// x [MAXT][n]: tokens 0..ntok-1 filled, the rest zero
void fill_x(std::vector<float>& x, int ntok, int n, uint64_t seed) {
    Rng r(seed);
    std::fill(x.begin(), x.end(), 0.0f);
    for (int tk = 0; tk < ntok; ++tk)
        for (int k = 0; k < n; ++k)
            x[(size_t)tk * n + k] = (float)((int)(r.next() % 2001) - 1000) / 1000.0f;
}

double rel2(const float* a, const std::vector<double>& b, size_t count) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double d = (double)a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

// one tensor: the raw GGUF blocks (host and on the GPU), the float dequant, and the int8 arrays
struct Weights {
    std::vector<uint8_t> raw;
    std::vector<float> wf;
    size_t row_bytes;
    mtl::Buffer Wraw;      // the raw blocks, for the lane
    mtl::Buffer W8;        // the int8 form
    uint8_t* base;
    mx8::Arrays a;
};

Weights make_weights(mtl::Context& cx, int t, int n_out, int n_in) {
    Weights w;
    w.row_bytes = (size_t)ref::row_bytes(t, n_in);
    w.raw.assign(w.row_bytes * (size_t)n_out, 0);
    ref::random_blocks(t, w.raw.data(), n_out, n_in, 0x5eed1234ULL, 0.05f);
    w.wf.assign((size_t)n_out * n_in, 0.0f);
    ref::dequant(t, w.raw.data(), w.wf.data(), (size_t)n_out * n_in);
    w.Wraw = cx.alloc(w.row_bytes * (size_t)n_out);
    std::memcpy(w.Wraw.ptr, w.raw.data(), w.raw.size());
    w.W8 = cx.alloc(mx8::mx8_bytes(t, n_out, n_in));
    w.base = (uint8_t*)w.W8.ptr;
    w.a = mx8::mx8_layout(w.base, t, n_out, n_in);
    mx8::mx8_convert_row(t, w.raw.data(), w.row_bytes, w.a, 0, n_out, n_in);
    return w;
}

// (a) the conversion, rebuilt in float with the same operations as ref::deq_block, against ref::dequant, bitwise
int convert_exact(int t, int n_out, int n_in) {
    std::vector<uint8_t> raw((size_t)ref::row_bytes(t, n_in) * n_out, 0);
    ref::random_blocks(t, raw.data(), n_out, n_in, 0x5eed1234ULL, 0.05f);
    std::vector<float> want((size_t)n_out * n_in, 0.0f);
    ref::dequant(t, raw.data(), want.data(), want.size());

    std::vector<uint8_t> buf(mx8::mx8_bytes(t, n_out, n_in));
    mx8::Arrays a = mx8::mx8_layout(buf.data(), t, n_out, n_in);
    mx8::mx8_convert_row(t, raw.data(), (size_t)ref::row_bytes(t, n_in), a, 0, n_out, n_in);

    const int chunk = mx8::mx8_chunk(t), dblock = mx8::mx8_d_block(t), sblock = mx8::mx8_sub_block(t);
    const int nd = n_in / dblock, nsub = n_in / sblock;
    int bad = 0;
    for (int r = 0; r < n_out; ++r) {
        for (int i = 0; i < n_in; ++i) {
            const int kc = i / chunk, b = i / dblock;
            const float d = ref::f16_to_f32(a.s256[(size_t)r * nd + b]);
            const float code = (float)a.codes[(size_t)r * n_in + i];
            float v;
            if (t == ref::IQ4_XS || t == ref::Q6_K) {
                v = d * (float)a.sub[(size_t)r * nsub + kc] * code;
            } else if (t == ref::Q4_K || t == ref::Q5_K) {
                const float dd = d * (float)a.sub[(size_t)r * nsub + kc];
                const float dl = ref::f16_to_f32(a.dmin[(size_t)r * nd + b]) * (float)a.m[(size_t)r * nsub + kc];
                v = dd * code - dl;
            } else {
                v = d * code;
            }
            // equal values (+0 and -0 are the same weight: Q3_K's -d x 0 against d x (l-32) x 0)
            if (!(v == want[(size_t)r * n_in + i])) ++bad;
        }
    }
    return bad;
}

// the prepared activation: XP = [4 planes][MAXT][n] then S16 [MAXT][n / 16]
void run_xprep(mtl::Context& cx, const mtl::Pipeline& xprep, const mtl::Buffer& xp, const std::vector<float>& x, int n) {
    std::memcpy(xp.ptr, x.data(), x.size() * 4);
    mtl::Dispatch d;
    d.p = &xprep;
    d.args = {mtl::Arg::B(xp), mtl::Arg::B(xp), mtl::Arg::V((uint32_t)n), mtl::Arg::V((uint32_t)MAXT)};
    d.tg[0] = 256;
    d.grid[0] = (uint32_t)(((n / 16) * MAXT + 255) / 256);
    cx.run({d});
}

size_t plane_bytes(int n) { return (size_t)4 * n * MAXT; }   // one of xprep's four planes, in bytes
int xkind(int t) {
    switch (t) {
        case ref::Q2_0: return 1;
        case ref::Q4_K: case ref::Q5_K: return 2;
        case ref::Q6_K: case ref::Q3_K: return 3;
        default: return 0;
    }
}

struct Case {
    int t, n_out, n_in;
    Weights w;
    mtl::Buffer xp, A, y1, y2;
};

Case make_case(mtl::Context& cx, int t, int n_out, int n_in) {
    Case c;
    c.t = t; c.n_out = n_out; c.n_in = n_in;
    c.w = make_weights(cx, t, n_out, n_in);
    c.xp = cx.alloc(4 * plane_bytes(n_in) + (size_t)MAXT * (n_in / 16) * 4);
    c.A = cx.alloc((size_t)TM * n_in * 2);
    c.y1 = cx.alloc((size_t)MAXT * n_out * 4);
    c.y2 = cx.alloc((size_t)MAXT * n_out * 4);
    return c;
}

void free_case(mtl::Context& cx, Case& c) {
    cx.free(c.w.Wraw); cx.free(c.w.W8); cx.free(c.xp); cx.free(c.A); cx.free(c.y1); cx.free(c.y2);
}

// CPU double reference: the exact dequantized weights times the float x, [ntok][n_out]
std::vector<double> cpu_ref(const Weights& w, const std::vector<float>& x, int ntok, int n_out, int n_in) {
    std::vector<double> r((size_t)ntok * n_out, 0.0);
    for (int tk = 0; tk < ntok; ++tk)
        for (int ro = 0; ro < n_out; ++ro) {
            double s = 0.0;
            const float* wr = &w.wf[(size_t)ro * n_in];
            const float* xr = &x[(size_t)tk * n_in];
            for (int k = 0; k < n_in; ++k) s += (double)wr[k] * (double)xr[k];
            r[(size_t)tk * n_out + ro] = s;
        }
    return r;
}

std::string lane_name(int t, Tile c) {
    return "gemv_" + std::to_string(t) + "_" + std::to_string(c.L) + "_" + std::to_string(c.Rr) + "_" +
           std::to_string(c.S) + "_" + std::to_string(c.K);
}

mtl::Dispatch lane_dispatch(const mtl::Pipeline& p, const Weights& w, const mtl::Buffer& xp, const mtl::Buffer& y,
                            int t, int n_out, int n_in, int ntok, Tile c) {
    mtl::Dispatch d;
    d.p = &p;
    d.args = {mtl::Arg::B(w.Wraw), mtl::Arg::B(xp, plane_bytes(n_in) * xkind(t)),
              mtl::Arg::B(xp, plane_bytes(n_in) * 4), mtl::Arg::B(y),
              mtl::Arg::V(GemvArgs{(uint32_t)n_in, (uint32_t)n_out, (uint32_t)ntok, (uint32_t)w.row_bytes,
                                        (uint32_t)n_in, (uint32_t)n_out})};
    const int rpt = (c.S / c.K) * (32 / c.L) * c.Rr;
    d.grid[0] = (uint32_t)((n_out + rpt - 1) / rpt);
    d.tg[0] = (uint32_t)c.S * 32;
    return d;
}

mtl::Dispatch prep_dispatch(const mtl::Pipeline& p, const mtl::Buffer& xp, const mtl::Buffer& A, int n_in, int ntok) {
    mtl::Dispatch d;
    d.p = &p;
    d.args = {mtl::Arg::B(xp), mtl::Arg::B(A), mtl::Arg::V((uint32_t)n_in), mtl::Arg::V((uint32_t)ntok)};
    d.grid[0] = (uint32_t)(8 * n_in / 32);   // 8 x n threads, each writes its hi and lo
    d.tg[0] = 32;
    return d;
}

mtl::Dispatch mx8_dispatch(const mtl::Pipeline& p, const Case& c, const mtl::Buffer& w, size_t w_off,
                           const mtl::Buffer& y, size_t y_off, uint32_t y_stride, int ntok) {
    // an array the format lacks binds at 0 (the kernel never reads it)
    auto off = [&](const void* ptr) { return ptr ? (size_t)((uintptr_t)ptr - (uintptr_t)c.w.base) : (size_t)0; };
    mtl::Dispatch d;
    d.p = &p;
    d.args = {mtl::Arg::B(c.A), mtl::Arg::B(w, w_off),
              mtl::Arg::B(w, off(c.w.a.s256)), mtl::Arg::B(w, off(c.w.a.sub)), mtl::Arg::B(w, off(c.w.a.sub)),
              mtl::Arg::B(w, off(c.w.a.dmin)), mtl::Arg::B(w, off(c.w.a.m)),
              mtl::Arg::B(c.xp, plane_bytes(c.n_in) * 4), mtl::Arg::B(y, y_off),
              mtl::Arg::V(Mx8Args{(uint32_t)c.n_in, (uint32_t)c.n_out, (uint32_t)ntok, y_stride})};
    d.grid[0] = (uint32_t)(c.n_out / TN);
    d.grid[1] = 1;
    d.tg[0] = KS * 32;
    return d;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const bool bench = argc > 1 && std::strcmp(argv[1], "bench") == 0;
    mtl::Context cx;
    const int lib = cx.compile({"quant.metal", "units.metal", "gemv.metal", "mx8.metal"});
    std::printf("mx8 parity on %s\n", cx.device_name().c_str());

    mtl::Pipeline xprep = cx.pipeline(lib, "xprep");
    mtl::Pipeline prep = cx.pipeline(lib, "mx8_prep");
    int bugs = 0;

    // ---- (a) the conversion is bit-exact
    std::printf("\n(a) conversion: float(code, scales) vs ref::dequant, bitwise (mismatches must be 0)\n");
    for (int t : fmts)
        for (int n_in : {2560, 6144}) {
            const int bad = convert_exact(t, 1024, n_in);
            std::printf("  %-7s 1024x%-5d: %d mismatches%s\n", ref::type_name(t), n_in, bad, bad ? "  <-- BUG" : "");
            if (bad) ++bugs;
        }

    // ---- (b) mx8 vs the CPU double reference vs the lane
    std::printf("\n(b) mx8_gemv vs a CPU double reference and the lane gemv (rel L2; > 1e-5 is a bug)\n");
    double worst_mx_ref = 0.0, worst_lane_ref = 0.0, worst_mx_lane = 0.0;
    for (int t : fmts) {
        for (int n_in : {2560, 6144}) {
            const int n_out = 1024;
            Case c = make_case(cx, t, n_out, n_in);
            mtl::Pipeline gemv = cx.pipeline(lib, "mx8_gemv_" + std::to_string(t));
            Tile tile = window_tile(t, n_in, n_out);
            std::vector<float> x((size_t)MAXT * n_in, 0.0f);
            for (int ntok : {5, 6, 7, 8}) {
                fill_x(x, ntok, n_in, 0x900d + (uint64_t)ntok * 7);
                run_xprep(cx, xprep, c.xp, x, n_in);
                std::fill((float*)c.y1.ptr, (float*)c.y1.ptr + c.y1.bytes / 4, 0.0f);
                std::fill((float*)c.y2.ptr, (float*)c.y2.ptr + c.y2.bytes / 4, 0.0f);

                mtl::Pipeline lane = cx.pipeline(lib, lane_name(t, tile), mtl::Constants().i(0, ntok));
                cx.run({prep_dispatch(prep, c.xp, c.A, n_in, ntok),
                        mx8_dispatch(gemv, c, c.w.W8, 0, c.y1, 0, (uint32_t)n_out, ntok),
                        lane_dispatch(lane, c.w, c.xp, c.y2, t, n_out, n_in, ntok, tile)});

                std::vector<double> refv = cpu_ref(c.w, x, ntok, n_out, n_in);
                const double r_mx = rel2((const float*)c.y1.ptr, refv, (size_t)ntok * n_out);
                const double r_ln = rel2((const float*)c.y2.ptr, refv, (size_t)ntok * n_out);
                const double r_ml = rel2((const float*)c.y1.ptr,
                                         std::vector<double>((float*)c.y2.ptr, (float*)c.y2.ptr + (size_t)ntok * n_out),
                                         (size_t)ntok * n_out);
                std::printf("  %-7s %5dx%-5d ntok %d: mx8/ref %.3e  lane/ref %.3e  mx8/lane %.3e%s\n",
                            ref::type_name(t), n_out, n_in, ntok, r_mx, r_ln, r_ml,
                            (r_mx > 1e-5 || r_ln > 1e-5 || r_ml > 1e-5) ? "  <-- BUG" : "");
                worst_mx_ref = std::max(worst_mx_ref, r_mx);
                worst_lane_ref = std::max(worst_lane_ref, r_ln);
                worst_mx_lane = std::max(worst_mx_lane, r_ml);
                if (r_mx > 1e-5 || r_ln > 1e-5 || r_ml > 1e-5) ++bugs;
            }
            free_case(cx, c);
        }
    }
    std::printf("  worst: mx8/ref %.3e, lane/ref %.3e, mx8/lane %.3e\n", worst_mx_ref, worst_lane_ref, worst_mx_lane);

    // ---- (c) the same tokens give the same bits at ntok 5 and ntok 8
    std::printf("\n(c) the same tokens at ntok 5 and ntok 8 (bitwise, the first 5 rows)\n");
    for (int t : fmts) {
        const int n_out = 1024, n_in = 2560;
        Case c = make_case(cx, t, n_out, n_in);
        mtl::Pipeline gemv = cx.pipeline(lib, "mx8_gemv_" + std::to_string(t));
        std::vector<float> x((size_t)MAXT * n_in, 0.0f);
        fill_x(x, 8, n_in, 0xfeed);
        run_xprep(cx, xprep, c.xp, x, n_in);
        for (int ntok : {5, 8})
            cx.run({prep_dispatch(prep, c.xp, c.A, n_in, ntok),
                    mx8_dispatch(gemv, c, c.w.W8, 0, ntok == 5 ? c.y1 : c.y2, 0, (uint32_t)n_out, ntok)});
        int diff = 0;
        for (int tk = 0; tk < 5; ++tk)
            for (int r = 0; r < n_out; ++r)
                if (c.y1.as<float>()[(size_t)tk * n_out + r] != c.y2.as<float>()[(size_t)tk * n_out + r]) ++diff;
        std::printf("  %-7s: %d differing values%s\n", ref::type_name(t), diff, diff ? "  <-- BUG" : "");
        if (diff) ++bugs;
        free_case(cx, c);
    }

    // ---- (b2) the real shapes, ntok 8, a padded y and a non-zero y offset: nothing outside is written
    std::printf("\n(b2) the real shapes at ntok 8, y_stride = n_out + 64, y_off = 256 floats: nothing outside is touched\n");
    for (const Shape& sh : real_shapes) {
        const int t = sh.t, n_out = sh.n_out, n_in = sh.n_in;
        Case c = make_case(cx, t, n_out, n_in);
        mtl::Pipeline gemv = cx.pipeline(lib, "mx8_gemv_" + std::to_string(t));
        std::vector<float> x((size_t)MAXT * n_in, 0.0f);
        fill_x(x, 8, n_in, 0xbeef);
        run_xprep(cx, xprep, c.xp, x, n_in);
        const uint32_t y_stride = (uint32_t)n_out + 64;
        const size_t y_off = 256;
        mtl::Buffer y = cx.alloc((y_off + (size_t)MAXT * y_stride) * 4);
        const float sentinel = 12345.0f;
        for (size_t i = 0; i < y.bytes / 4; ++i) y.as<float>()[i] = sentinel;
        cx.run({prep_dispatch(prep, c.xp, c.A, n_in, 8),
                mx8_dispatch(gemv, c, c.w.W8, 0, y, y_off * 4, y_stride, 8)});
        int unwritten = 0, outside = 0;
        for (int tk = 0; tk < MAXT; ++tk)
            for (uint32_t col = 0; col < y_stride; ++col) {
                const float v = y.as<float>()[y_off + (size_t)tk * y_stride + col];
                if (col < (uint32_t)n_out) { if (v == sentinel) ++unwritten; }
                else if (v != sentinel) ++outside;
            }
        double worst = 0.0;
        for (int ro : {0, 7, n_out - 1}) {
            // token 7's row against token 7's x; the error is scaled by sum |w x| (one dot can sit near zero)
            double s = 0.0, mag = 0.0;
            for (int k = 0; k < n_in; ++k) {
                const double p = (double)c.w.wf[(size_t)ro * n_in + k] * (double)x[(size_t)7 * n_in + k];
                s += p;
                mag += std::fabs(p);
            }
            const double got = y.as<float>()[y_off + 7 * y_stride + ro];
            worst = std::max(worst, std::fabs(got - s) / (mag + 1e-30));
        }
        std::printf("  %-7s %5dx%-5d: %d written, %d rows unwritten, %d outside changed%s, spot rel %.3e%s\n",
                    ref::type_name(t), n_out, n_in, MAXT * n_out, unwritten, outside, outside ? "  <-- BUG" : "",
                    worst, worst > 1e-5 ? "  <-- BUG" : "");
        if (outside || unwritten || worst > 1e-5) ++bugs;
        cx.free(y);
        free_case(cx, c);
    }

    std::printf("\nsummary: %d bugs\n", bugs);

    if (bench) {
        // (d) the lane against prep + mx8 at the real shapes, ntok 8.  Weight copies rotate so the timing is not
        // served from cache (as mx8_bench.cpp's timing() does).
        std::printf("\n(d) bench: lane vs prep + mx8 (ms per GEMV, warm 0.1 s, median of 5 runs of 100)\n");
        const int NCOPY = 8;
        for (const Shape& sh : real_shapes) {
            const int t = sh.t, n_out = sh.n_out, n_in = sh.n_in;
            Case c = make_case(cx, t, n_out, n_in);
            std::vector<mtl::Buffer> copies, raws;   // int8 copies and raw-format copies, rotated alike
            for (int i = 0; i < NCOPY; ++i) {
                mtl::Buffer b = cx.alloc(c.w.W8.bytes);
                std::memcpy(b.ptr, c.w.W8.ptr, b.bytes);
                copies.push_back(b);
                mtl::Buffer r = cx.alloc(c.w.Wraw.bytes);
                std::memcpy(r.ptr, c.w.Wraw.ptr, r.bytes);
                raws.push_back(r);
            }
            std::vector<float> x((size_t)MAXT * n_in, 0.0f);
            fill_x(x, 8, n_in, 0x1234);
            run_xprep(cx, xprep, c.xp, x, n_in);

            mtl::Pipeline gemv = cx.pipeline(lib, "mx8_gemv_" + std::to_string(t));
            Tile tile = window_tile(t, n_in, n_out);
            mtl::Pipeline lane = cx.pipeline(lib, lane_name(t, tile), mtl::Constants().i(0, 8));

            // run() returns seconds for all reps; this is ms per item (an item = per_item dispatches)
            auto timed = [&](const std::vector<mtl::Dispatch>& ds, int per_item) {
                cx.warm(ds, 0.1);
                std::vector<double> v;
                for (int i = 0; i < 5; ++i) v.push_back(cx.run(ds, 100) * 1e3 / (100.0 * ds.size() / per_item));
                std::sort(v.begin(), v.end());
                return v[2];
            };

            std::vector<mtl::Dispatch> lds;
            for (int i = 0; i < NCOPY; ++i) {
                Weights wi = c.w;
                wi.Wraw = raws[i];
                lds.push_back(lane_dispatch(lane, wi, c.xp, c.y1, t, n_out, n_in, 8, tile));
            }
            const double tl = timed(lds, 1);

            std::vector<mtl::Dispatch> pds;
            for (int i = 0; i < NCOPY; ++i) pds.push_back(prep_dispatch(prep, c.xp, c.A, n_in, 8));
            const double tp = timed(pds, 1);

            std::vector<mtl::Dispatch> mds;
            for (int i = 0; i < NCOPY; ++i) {
                mds.push_back(prep_dispatch(prep, c.xp, c.A, n_in, 8));
                mds.push_back(mx8_dispatch(gemv, c, copies[i], 0, c.y1, 0, (uint32_t)n_out, 8));
            }
            const double tm = timed(mds, 2);
            std::printf("  %-7s %5dx%-5d: lane %.4f  prep %.4f  prep+mx8 %.4f  (%.2fx)\n", ref::type_name(t), n_out,
                        n_in, tl, tp, tm, tl / tm);
            for (mtl::Buffer& b : copies) cx.free(b);
            for (mtl::Buffer& b : raws) cx.free(b);
            free_case(cx, c);
        }
    }
    return 0;
}
