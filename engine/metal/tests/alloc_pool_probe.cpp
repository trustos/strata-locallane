// metal/tests/alloc_pool_probe.cpp - UP2 (2) (REPORT-2026-11-01-forks.md; upstream #3600 / #3527): does a buffer the
// engine frees give its memory back when no autorelease pool is in place (the engine has none outside mtl_rt.mm's
// run paths)?  30 cycles of alloc (128 MiB, zeroed) -> a dispatch writing it -> free, the process's phys_footprint read
// after each, in four ways: plain free, purge then free (the engine's slot retire), and both inside an autorelease pool
// pushed / popped around each cycle (#3600's fix).  A free that keeps its pages shows as a climb of ~128 MiB a cycle.
//   alloc_pool_probe [cycles]
#include "mtl_rt.h"

#include <mach/mach.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

extern "C" void* objc_autoreleasePoolPush(void);
extern "C" void objc_autoreleasePoolPop(void*);

namespace {
double footprint_mib() {
    task_vm_info_data_t vi{};
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vi, &n) != KERN_SUCCESS) return -1;
    return vi.phys_footprint / 1048576.0;
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const int cycles = argc > 1 ? std::atoi(argv[1]) : 30;
    const size_t MB = 128u << 20;
    mtl::Context cx;
    std::printf("device %s, %d cycles of %zu MiB a way\n", cx.device_name().c_str(), cycles, MB >> 20);
    const int lib = cx.compile({"qsa.metal", "qsa_prompt.metal"}, "#define NO_GGML_COMMON 1\n#define QSA_V4 1\n");
    mtl::Pipeline pq = cx.pipeline(lib, "qsa_q_f16");
    const uint32_t n = (uint32_t)(MB / 2);   // halves the dispatch writes: the whole buffer
    mtl::Buffer src = cx.alloc(4 * (size_t)n);
    for (int way = 0; way < 4; ++way) {
        const bool purge = way & 1, pool = way & 2;
        const double f0 = footprint_mib();
        double fmax = f0;
        for (int c = 0; c < cycles; ++c) {
            void* p = pool ? objc_autoreleasePoolPush() : nullptr;
            mtl::Buffer b = cx.alloc(MB);
            mtl::Dispatch d;
            d.p = &pq; d.args = {mtl::Arg::B(src), mtl::Arg::B(b), mtl::Arg::V(n)};
            d.grid[0] = (n + 255) / 256; d.grid[1] = 1; d.grid[2] = 1; d.tg[0] = 256;
            cx.run({d});
            if (purge) cx.purge(b);
            cx.free(b);
            if (pool) objc_autoreleasePoolPop(p);
            fmax = std::max(fmax, footprint_mib());
        }
        const double f1 = footprint_mib();
        std::this_thread::sleep_for(std::chrono::seconds(3));
        const double f2 = footprint_mib();
        std::printf("%-22s footprint %+8.1f MiB after %d cycles (highest %+8.1f), %+8.1f MiB 3 s later (%.2f MiB a cycle)\n",
                    way == 0 ? "free" : way == 1 ? "purge + free" : way == 2 ? "pool: free" : "pool: purge + free", f1 - f0,
                    cycles, fmax - f0, f2 - f0, (f2 - f0) / cycles);
    }
    return 0;
}
