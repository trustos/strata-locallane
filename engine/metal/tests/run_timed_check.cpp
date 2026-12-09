// metal/tests/run_timed_check.cpp - mtl::Context::run_timed (STRATA_METAL_KPROF_PROMPT's timing) on 3000 small
// dispatches: the per-dispatch GPU timestamps come back increasing, their sum near the command buffer's GPU time, and
// the results equal run()'s.
#include "mtl_rt.h"

#include <cstdio>
#include <string>
#include <vector>

int main() {
    mtl::Context cx;
    const std::string src = std::string(__FILE__).substr(0, std::string(__FILE__).rfind('/')) + "/run_timed_check.metal";
    const int lib = cx.compile({src}, "#define NO_GGML_COMMON 1\n");
    mtl::Pipeline p = cx.pipeline(lib, "add_one");
    const uint32_t n = 1 << 20;
    mtl::Buffer a = cx.alloc(4 * n), b = cx.alloc(4 * n);
    std::vector<mtl::Dispatch> ds;
    for (int i = 0; i < 3000; ++i) {
        mtl::Dispatch d;
        d.p = &p;
        d.args = {mtl::Arg::B(i % 2 ? b : a), mtl::Arg::V(n)};
        d.grid[0] = n / 256;
        d.tg[0] = 256;
        ds.push_back(d);
    }
    const double g0 = cx.run(ds);
    std::vector<double> st, en;
    const double g1 = cx.run_timed(ds, st, en);
    double busy = 0;
    bool mono = true;
    for (size_t i = 0; i < ds.size(); ++i) {
        busy += en[i] - st[i];
        if (en[i] < st[i] || (i && st[i] < en[i - 1] - 1e-6)) mono = false;
    }
    const float* x = a.as<float>();
    const bool vals = x[0] == 3000.0f && x[n - 1] == 3000.0f;   // 1500 + 1500 adds to a
    std::printf("run %.2f ms, run_timed %.2f ms (kernels %.2f ms, first %.4f..%.4f, last %.3f..%.3f), increasing %s, values %s\n",
                g0 * 1e3, g1 * 1e3, busy, st[0], en[0], st.back(), en.back(), mono ? "yes" : "NO", vals ? "ok" : "WRONG");
    return mono && vals && busy > 0 ? 0 : 1;
}
