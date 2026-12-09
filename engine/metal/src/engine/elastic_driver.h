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
    double cc_grow_s = 10;           // STRATA_METAL_CC_GROW_S: B4, the cache grows back after this long of room (5.4)
    double cc_grow_quiet_s = 30;     // STRATA_METAL_CC_GROW_QUIET_S: ... and this long after a withdraw, eviction or retire
    double swapout_pps = 1000;       // STRATA_METAL_SLOTS_SWAPOUT_PPS: B5, swap-outs above this (pages/s) on two intervals
                                     // running count as WARN (0: off; ElasticSwapRate)
    bool own_file = true;            // STRATA_METAL_SLOTS_OWN_FILE: the reading takes the wrapped pack's own pages out of the
                                     // file cache (20.1, OwnFileCache; 0: arena_avail as before)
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
        s.cc_grow_s = std::max(0.0, num("STRATA_METAL_CC_GROW_S", s.cc_grow_s));
        s.cc_grow_quiet_s = std::max(0.0, num("STRATA_METAL_CC_GROW_QUIET_S", s.cc_grow_quiet_s));
        s.swapout_pps = std::max(0.0, num("STRATA_METAL_SLOTS_SWAPOUT_PPS", s.swapout_pps));
        s.own_file = num("STRATA_METAL_SLOTS_OWN_FILE", 1) != 0;
        return s;
    }
};

/// B4 (5.4; STRATA_METAL_CC_MMAP=1): when the conversation cache's budget grows back.  The target T
/// (ElasticPlan::grow_to) must stand at least `step` (256 MiB) above the budget on every reading for grow_s, with the
/// level NORMAL (a reading that fails either starts the run again), and nothing withdrawn, evicted or retired, and no
/// add's cut, for quiet_s.  feed: the budget to grow to now, or 0.
struct ElasticGrow {
    double since = -1;          // the first reading of the current run with room to grow (< 0: none)
    double last_cut = -1e300;   // the last withdraw, eviction, retire or add's cut (s)
    void cut(double t_s) { last_cut = t_s; since = -1; }
    double feed(double t_s, double budget, double target, int level, double grow_s, double quiet_s, double step) {
        if (level > 1 || target < budget + step) { since = -1; return 0; }
        if (since < 0) since = t_s;
        if (t_s - since < grow_s || t_s - last_cut < quiet_s) return 0;
        since = -1;
        return target;
    }
};

/// B5 (6.2 step 0): macOS's swap-outs as pressure.  The background rate measured on this Mac was 0 pages/s: the
/// cumulative count stood at 73,759,187 from 15:28 to 21:12 on 2026-10-16 (every elastic run's SLOTS lines, the UTM VM
/// up), and each of the 1,704 one-second samples of a 30-minute probe (20:42-21:12, the test queue's engine at a
/// 69.7 GB footprint, then at 8 slots; free memory down to 9.3 GB) read 0 (METAL_ELASTIC_B_SPEC.md 19.1).  So a rate above `pps` over an interval of at least 1 s, on two intervals running, counts as WARN (the
/// gate opens, nothing is added) until an interval at or below it.  A reading sooner than 1 s after the interval's
/// start keeps the verdict; a counter that went down counts as 0; pps 0 is off.  feed: true while the rule holds.
struct ElasticSwapRate {
    double t_prev = -1;   // the interval's start (s); < 0: no reading yet
    uint64_t n_prev = 0;  // the count there
    int above = 0;        // intervals above pps running
    double rate = 0;      // the last interval's pages/s
    bool feed(double t_s, uint64_t swapouts, double pps) {
        if (pps <= 0) { above = 0; return false; }
        if (t_prev < 0) { t_prev = t_s; n_prev = swapouts; return false; }
        if (t_s - t_prev < 1.0) return above >= 2;
        rate = swapouts >= n_prev ? (double) (swapouts - n_prev) / (t_s - t_prev) : 0.0;
        t_prev = t_s;
        n_prev = swapouts;
        above = rate > pps ? above + 1 : 0;
        return above >= 2;
    }
};

/// One slot as the retire choice sees it.  busy: active, partial (a read that gave way) or the slot being read into
/// (admit_slot, a BYIELD's slot); named: a BGEN or BYIELD for it still waits in the input (4.1).  rank (4.2): 1 holds
/// nothing, 2 its conversation is held elsewhere, 3 sequence 0 may take it (B3: elastic_seq0_may_take), 4 held only here.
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

/// B3 (4.4): sequence 0 and an idle slot whose conversation is held nowhere else, as the move into sequence 0 sees them
/// (sites a and b only: the caller).
struct ElasticSeq0 {
    bool on = true;               // STRATA_METAL_SLOTS_MOVE0 (0: never - rank 3 is then rank 4, as in B2)
    bool live = false;            // sequence 0 holds a live conversation (live_ok, not empty)
    double live_used = 0;         // when it was last set: a request's DONE, or a move (the moved conversation's idle_since)
    double slot_idle_since = 0;   // the slot's idle_since stamp
    bool cache_parks = false;     // the conversation cache will park the live one (enabled, and it wants its length)
    bool held_by_slot = false;    // another present slot, running or idle, holds it (its ids start with it)
};

/// Rank 3: sequence 0 may take the slot's conversation when that loses no newer one - nothing is live, the live
/// conversation is older than the slot's, the move's own park (the normal one) keeps it, or another slot holds it.
inline bool elastic_seq0_may_take(const ElasticSeq0& x) {
    return x.on && (!x.live || x.live_used < x.slot_idle_since || x.cache_parks || x.held_by_slot);
}

/// After the move's park (20.2): the copy into sequence 0 goes ahead only when it loses no newer conversation.
/// park_current returns true when it skipped the park as well (make_room, the RAM admission, the RAM floor after the
/// capture, bad_alloc), so `cache_parks` (the cache wants it) does not say it was kept: the cache must now hold it, its
/// best match all of it but at most the last token (`cached_tokens` of `live_tokens`).  x is as before the park.
inline bool elastic_seq0_move_keeps_live(const ElasticSeq0& x, int64_t live_tokens, int64_t cached_tokens) {
    if (!x.on) return false;
    if (!x.live || x.live_used < x.slot_idle_since || x.held_by_slot) return true;
    return cached_tokens >= live_tokens - 1;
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
