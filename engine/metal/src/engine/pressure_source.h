// metal/src/engine/pressure_source.h - B5 (docs/METAL_ELASTIC_B_SPEC.md 6.1, 6.2 step 0, 6.4, R8): macOS's
// memory-pressure events for the elastic slots (STRATA_METAL_SLOTS_ELASTIC=1 only: window_pressure_watch, which only
// the driver's elastic block calls).  A dispatch source of type MEMORYPRESSURE (NORMAL | WARN | CRITICAL) on a private
// serial queue.  Its handler stores the level, its time and a count in atomics and wakes the tick (the driver's input
// condition variable, so the idle wait returns at once).  Nothing else: it never touches engine state (R8).  The tick
// reads the level as one of the three of step 0 (the max of kern.memorystatus_vm_pressure_level, this, the sim file's
// level), and runs outside its rate limit when the count moved.
//
// Test only: with STRATA_METAL_SLOTS_SIM set, a timer on the same queue looks at the sim file every 100 ms, and each
// change of it that carries a line "event <1|2|4>" calls the same handler with that level: the event injected.  Never
// `memory_pressure -S`: it presses the whole system (every process reacts, the UTM VM and the live engine among them).
// metal/tests/host/pressure_source_test.cpp tests this file.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <sys/stat.h>
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

namespace strata::metal_engine {

/// An event's mask -> its level, in kern.memorystatus_vm_pressure_level's numbers: 4 critical, 2 warn, 1 normal (the
/// highest flag set), 0 none.
inline int pressure_level_of(unsigned long mask) {
    return (mask & 0x4) ? 4 : (mask & 0x2) ? 2 : (mask & 0x1) ? 1 : 0;
}

inline int64_t pressure_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct PressureSource {
    std::atomic<int> level{0};          // the last event's level (0: none yet)
    std::atomic<int64_t> at_ns{0};      // when it came (steady clock)
    std::atomic<uint64_t> events{0};    // events so far (stored last: a reader that sees the count sees its level)
    std::function<void()> wake;         // the tick's wake: the driver's in_cv (set before the source starts)
    std::string sim;                    // test: STRATA_METAL_SLOTS_SIM ("" none)
    // the injector's view of the sim file (on the queue only)
    uint64_t sim_ino = 0;
    int64_t sim_size = -1, sim_mtime_ns = -1;
#if defined(__APPLE__)
    dispatch_queue_t q = nullptr;
    dispatch_source_t src = nullptr;    // DISPATCH_SOURCE_TYPE_MEMORYPRESSURE
    dispatch_source_t timer = nullptr;  // test: the sim file's injector
#endif
};

/// The handler (R8): the level, its time and the count into atomics, then the tick woken.  Nothing else.  A mask
/// without a level changes nothing.
inline void pressure_event(PressureSource& s, unsigned long mask) {
    const int lv = pressure_level_of(mask);
    if (lv == 0) return;
    s.level.store(lv, std::memory_order_relaxed);
    s.at_ns.store(pressure_now_ns(), std::memory_order_relaxed);
    s.events.fetch_add(1, std::memory_order_release);
    if (s.wake) s.wake();
}

/// Test: the sim file looked at (the injector's timer, on the queue).  When its inode, size or mtime changed and it
/// carries "event <1|2|4>", the handler is called with that level, once for this change.
inline void pressure_sim_poll(PressureSource& s) {
    struct stat st;
    if (s.sim.empty() || stat(s.sim.c_str(), &st) != 0) {
        s.sim_size = -1;
        return;
    }
    const int64_t mt = (int64_t) st.st_mtimespec.tv_sec * 1000000000ll + st.st_mtimespec.tv_nsec;
    if ((uint64_t) st.st_ino == s.sim_ino && (int64_t) st.st_size == s.sim_size && mt == s.sim_mtime_ns) return;
    s.sim_ino = (uint64_t) st.st_ino;
    s.sim_size = (int64_t) st.st_size;
    s.sim_mtime_ns = mt;
    int lv = 0;
    if (std::FILE* f = std::fopen(s.sim.c_str(), "r")) {
        char line[256], key[64];
        int v = 0;
        while (std::fgets(line, sizeof line, f))
            if (std::sscanf(line, "%63s %d", key, &v) == 2 && std::string(key) == "event" && (v == 1 || v == 2 || v == 4)) lv = v;
        std::fclose(f);
    }
    if (lv > 0) pressure_event(s, (unsigned long) lv);   // 1, 2, 4 are the flags themselves
}

/// The source registered (and, with s.sim, the injector).  s must outlive it: the engine never frees it.
inline bool pressure_watch(PressureSource& s, std::string& err) {
#if defined(__APPLE__)
    s.q = dispatch_queue_create("strata.metal.memory-pressure", DISPATCH_QUEUE_SERIAL);
    if (s.q == nullptr) { err = "dispatch_queue_create failed"; return false; }
    s.src = dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
                                   DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL, s.q);
    if (s.src == nullptr) {
        dispatch_release(s.q);
        s.q = nullptr;
        err = "dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE) failed";
        return false;
    }
    dispatch_set_context(s.src, &s);
    dispatch_source_set_event_handler_f(s.src, [](void* ctx) {
        PressureSource& p = *(PressureSource*) ctx;
        pressure_event(p, dispatch_source_get_data(p.src));
    });
    dispatch_activate(s.src);
    if (!s.sim.empty()) {
        s.timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, s.q);
        if (s.timer != nullptr) {
            dispatch_set_context(s.timer, &s);
            dispatch_source_set_event_handler_f(s.timer, [](void* ctx) { pressure_sim_poll(*(PressureSource*) ctx); });
            dispatch_source_set_timer(s.timer, dispatch_time(DISPATCH_TIME_NOW, 0), 100 * NSEC_PER_MSEC, 10 * NSEC_PER_MSEC);
            // the file as it is now is the baseline: only a later change injects
            dispatch_async_f(s.q, &s, [](void* ctx) {
                PressureSource& p = *(PressureSource*) ctx;
                struct stat st;
                if (stat(p.sim.c_str(), &st) == 0) {
                    p.sim_ino = (uint64_t) st.st_ino;
                    p.sim_size = (int64_t) st.st_size;
                    p.sim_mtime_ns = (int64_t) st.st_mtimespec.tv_sec * 1000000000ll + st.st_mtimespec.tv_nsec;
                }
            });
            dispatch_activate(s.timer);
        }
    }
    return true;
#else
    (void) s;
    err = "no memory-pressure source on this platform";
    return false;
#endif
}

/// Tests only (the engine keeps its source for the process's life): the sources cancelled, the queue drained.
inline void pressure_unwatch(PressureSource& s) {
#if defined(__APPLE__)
    if (s.timer) dispatch_source_cancel(s.timer);
    if (s.src) dispatch_source_cancel(s.src);
    if (s.q) dispatch_sync_f(s.q, nullptr, [](void*) {});   // a handler already running has returned
    if (s.timer) dispatch_release(s.timer);
    if (s.src) dispatch_release(s.src);
    if (s.q) dispatch_release(s.q);
    s.timer = s.src = nullptr;
    s.q = nullptr;
#else
    (void) s;
#endif
}

}  // namespace strata::metal_engine
