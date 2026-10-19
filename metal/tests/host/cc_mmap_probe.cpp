// B4 (docs/METAL_ELASTIC_B_SPEC.md 12): does an eviction from the conversation cache give its memory back to macOS?
// CPU only, no GPU.  The CC review's test (METAL_BATCH_SPEC, 2026-10-15) with the cache itself: park conversations whose
// K/V is 16 MiB segments, lower the budget so the cache evicts them, and read the process footprint (phys_footprint)
// for up to 1 s.  Then the same with the other large part of a parked conversation, a checkpoint's running state
// (~120 MB at this model's size, most of a short conversation's 236 MB), which B4 maps too (ConversationBytes).
//   cc_mmap_probe            both on malloc (as today): reports, exits 0
//   STRATA_METAL_CC_MMAP=1   both on mmap: exits 1 unless the footprint drops by >= 90% of the bytes evicted within 1 s
// It also times making a checkpoint's state again (a resize and fill of 120 MB) after one was freed: malloc reuses the
// freed pages, mmap takes fresh ones (page faults) - the price of giving memory back.
#include "strata/core/conversation_cache.hpp"

#include <mach/mach.h>
#include <malloc/malloc.h>

#include <chrono>
#include <cstdio>
#include <thread>

using namespace strata::core;

namespace {
double footprint_mib() {
    task_vm_info_data_t vm{};
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &vm, &n) != KERN_SUCCESS) return -1;
    return (double) vm.phys_footprint / 1048576.0;
}

SavedConversation conv(int32_t id, size_t kv_segments, size_t gdn_bytes) {
    SavedConversation s;
    s.live.ids = {id, id + 1, id + 2};
    if (kv_segments) {
        ConversationKv layer;
        layer.k.resize(kv_segments * ConversationBuffer::segment_bytes, (uint8_t) (id | 1));   // every page written
        s.kv.push_back(std::move(layer));
    }
    if (gdn_bytes) {
        ConversationCheckpoint c;
        c.ids = {id, id + 1};
        c.gdn.resize(gdn_bytes, (uint8_t) (id | 3));
        s.checkpoints.push_back(std::move(c));
    }
    return s;
}

struct Phase {
    double parked_mib = 0, freed_mib = 0, before = 0, after_put = 0, after_evict = 0, after_1s = 0, drop_ms = -1;
};

// park n conversations, then lower the budget to the bytes of `keep` of them: the oldest n - keep are evicted
Phase phase(size_t n, size_t keep, size_t kv_segments, size_t gdn_bytes) {
    Phase r;
    r.before = footprint_mib();
    ConversationCache cache((size_t) 64 << 30, n + 1);
    for (size_t i = 0; i < n; ++i) cache.put(conv((int32_t) (10 * i + 10), kv_segments, gdn_bytes));
    r.parked_mib = cache.bytes() / 1048576.0;
    r.after_put = footprint_mib();
    const size_t one = n ? cache.bytes() / n : 0;
    const auto t0 = std::chrono::steady_clock::now();
    const auto sb = cache.set_budget(keep * one);
    r.freed_mib = sb.freed / 1048576.0;
    r.after_evict = footprint_mib();
    double ms = 0;
    for (;;) {
        const double f = footprint_mib();
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (r.drop_ms < 0 && r.after_put - f >= 0.9 * r.freed_mib) r.drop_ms = ms;
        if (ms >= 1000) { r.after_1s = f; break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return r;
}

void say(const char* what, const Phase& r) {
    std::printf("cc_mmap_probe: %-34s parked %7.1f MiB, evicted %7.1f MiB; footprint %7.1f -> %7.1f (put) -> %7.1f (evict) "
                "-> %7.1f MiB (1 s): dropped %7.1f MiB (%5.1f%% of evicted)%s\n",
                what, r.parked_mib, r.freed_mib, r.before, r.after_put, r.after_evict, r.after_1s, r.after_put - r.after_1s,
                r.freed_mib > 0 ? 100.0 * (r.after_put - r.after_1s) / r.freed_mib : 0.0,
                r.drop_ms >= 0 ? (std::string(", 90% within ") + std::to_string((int) r.drop_ms) + " ms").c_str() : "");
}
} // namespace

int main() {
    const bool mm = conversation_segments_mmap();
    std::printf("cc_mmap_probe: segments from %s (STRATA_METAL_CC_MMAP%s)\n", mm ? "mmap" : "malloc", mm ? "=1" : " unset");
    // the CC review's shape: 32 segments of 16 MiB (8 conversations of 4), all evicted, then half
    const Phase all = phase(8, 0, 4, 0);
    say("K/V segments, all 8 evicted:", all);
    const Phase half = phase(8, 4, 4, 0);
    say("K/V segments, 4 of 8 evicted:", half);
    // a checkpoint's running state: on the same allocator (ConversationBytes)
    const Phase gdn = phase(4, 0, 0, (size_t) 120 << 20);
    say("checkpoint state, 4 evicted:", gdn);
    double remake_ms = 0;
    {
        const int reps = 6;
        for (int i = 0; i < reps; ++i) {
            ConversationCheckpoint c;
            const auto t0 = std::chrono::steady_clock::now();
            c.gdn.resize((size_t) 120 << 20, (uint8_t) i);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (i > 0) remake_ms += ms / (reps - 1);   // the first one makes the pages either way
        }
    }
    std::printf("cc_mmap_probe: a checkpoint's 120 MiB state made again after a free: %.1f ms (mean of 5)\n", remake_ms);
    const size_t pr = malloc_zone_pressure_relief(nullptr, 0);
    std::printf("cc_mmap_probe: malloc_zone_pressure_relief gave back %.1f MiB; footprint now %.1f MiB; mapped %zu B\n",
                pr / 1048576.0, footprint_mib(), conversation_segments_mapped());
    const bool ok = all.after_put - all.after_1s >= 0.9 * all.freed_mib && all.drop_ms >= 0 && all.drop_ms <= 1000 &&
                    half.after_put - half.after_1s >= 0.9 * half.freed_mib && gdn.after_put - gdn.after_1s >= 0.9 * gdn.freed_mib;
    std::printf("cc_mmap_probe: %s\n", !mm ? "malloc (informational)" : ok ? "PASS: the evicted conversations' memory left the process within 1 s"
                                                                          : "FAIL: the footprint did not drop by the evicted bytes");
    return mm && !ok ? 1 : 0;
}
