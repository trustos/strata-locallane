// metal/src/engine/elastic_driver.h - B2 (docs/METAL_ELASTIC_B_SPEC.md 4, 6, 7): the driver's side of elastic slots
// (STRATA_METAL_SLOTS_ELASTIC=1) that is plain arithmetic: the settings, which idle slot a retire takes, and the
// swap-out counter the SLOTS line carries.  src/program/generate.cpp includes it under STRATA_GPU_METAL only; case (j)
// of metal/tests/arena_budget_test.cpp tests the choice.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>
#if defined(__APPLE__)
#include <mach/mach.h>
#endif

namespace strata::metal_engine {

/// The driver's settings (spec section 2), read once when the slots are elastic.
struct ElasticSettings {
    double idle_s = 120;             // STRATA_METAL_SLOTS_IDLE_S: ranks 1-2 retire after this long idle, without pressure
    double idle_cached_s = 0;        // STRATA_METAL_SLOTS_IDLE_CACHED_S: ranks 3-4 the same (0: never)
    double retire_min_idle_s = 5;    // STRATA_METAL_SLOTS_RETIRE_MIN_IDLE_S: no retire sooner after a request ended
    int keep_present = 0;            // STRATA_METAL_SLOTS_KEEP_PRESENT: idleness alone never goes below this many
    double tick_ms = 1000;           // STRATA_METAL_SLOTS_TICK_MS: the least time between two ticks
    double cc_floor_mib = 2048;      // STRATA_METAL_CC_FLOOR_MIB: A2's floor
    static double num(const char* name, double dflt) {
        const char* e = std::getenv(name);
        return e && *e ? std::atof(e) : dflt;
    }
    static ElasticSettings from_env() {
        ElasticSettings s;
        s.idle_s = std::max(0.0, num("STRATA_METAL_SLOTS_IDLE_S", s.idle_s));
        s.idle_cached_s = std::max(0.0, num("STRATA_METAL_SLOTS_IDLE_CACHED_S", s.idle_cached_s));
        s.retire_min_idle_s = std::max(0.0, num("STRATA_METAL_SLOTS_RETIRE_MIN_IDLE_S", s.retire_min_idle_s));
        s.keep_present = std::max(0, (int) num("STRATA_METAL_SLOTS_KEEP_PRESENT", s.keep_present));
        s.tick_ms = std::max(0.0, num("STRATA_METAL_SLOTS_TICK_MS", s.tick_ms));
        s.cc_floor_mib = std::max(0.0, num("STRATA_METAL_CC_FLOOR_MIB", s.cc_floor_mib));
        return s;
    }
};

/// One slot as the retire choice sees it.  busy: active, partial (a read that gave way) or the slot being read into
/// (admit_slot, a BYIELD's slot); named: a BGEN or BYIELD for it still waits in the input (4.1).  rank (4.2): 1 holds
/// nothing, 2 its conversation is held elsewhere, 3 sequence 0 may take it (B3), 4 held only here.
struct ElasticSlotView {
    bool present = false, busy = false, named = false;
    int rank = 4;
    double idle_s = 0;   // since its idle_since stamp (an add, a BDONE, a BADM)
};

inline bool elastic_may_retire(const ElasticSlotView& v, double min_idle_s, int max_rank) {
    return v.present && !v.busy && !v.named && v.idle_s >= min_idle_s && v.rank <= max_rank;
}

/// The slot a retire takes (4.2): the best rank first, then the one idle longest; -1 when none may go.
inline int elastic_pick(const std::vector<ElasticSlotView>& v, double min_idle_s, int max_rank) {
    int best = -1;
    for (int b = 0; b < (int) v.size(); ++b) {
        if (!elastic_may_retire(v[(size_t) b], min_idle_s, max_rank)) continue;
        if (best < 0 || v[(size_t) b].rank < v[(size_t) best].rank ||
            (v[(size_t) b].rank == v[(size_t) best].rank && v[(size_t) b].idle_s > v[(size_t) best].idle_s))
            best = b;
    }
    return best;
}

/// The idle slots a pressure retire may take now (ElasticIn::idle): every rank, RETIRE_MIN_IDLE_S kept.
inline int elastic_retirable(const std::vector<ElasticSlotView>& v, double min_idle_s) {
    int n = 0;
    for (const ElasticSlotView& x : v) n += elastic_may_retire(x, min_idle_s, 4);
    return n;
}

/// Idleness without pressure (4.3): ranks 1-2 after IDLE_S, ranks 3-4 after IDLE_CACHED_S (when set), one per tick,
/// while more than KEEP_PRESENT slots are present.  -1: none.
inline int elastic_pick_idle(const std::vector<ElasticSlotView>& v, const ElasticSettings& s) {
    int present = 0;
    for (const ElasticSlotView& x : v) present += x.present;
    if (present <= s.keep_present) return -1;
    int b = elastic_pick(v, std::max(s.retire_min_idle_s, s.idle_s), 2);
    if (b < 0 && s.idle_cached_s > 0) b = elastic_pick(v, std::max(s.retire_min_idle_s, s.idle_cached_s), 4);
    return b;
}

/// macOS's cumulative swap-outs (host_statistics64), logged in SLOTS lines, not counted as pressure (6.2 step 0).
inline uint64_t elastic_swapouts() {
#if defined(__APPLE__)
    vm_statistics64_data_t vs{};
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    static const mach_port_t host = mach_host_self();   // once: each call takes a send right
    if (host_statistics64(host, HOST_VM_INFO64, (host_info64_t) &vs, &n) == KERN_SUCCESS) return (uint64_t) vs.swapouts;
#endif
    return 0;
}

}  // namespace strata::metal_engine
