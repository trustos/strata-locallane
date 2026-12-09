// metal/tests/host/pressure_source_test.cpp - B5 of docs/METAL_ELASTIC_B_SPEC.md (6.1, 6.4, R8;
// metal/src/engine/pressure_source.h), host only: macOS's memory-pressure source for the elastic slots.  The event is
// injected - the handler called directly with each level, on this thread and from the source's own kind of queue -
// never `memory_pressure -S` (it presses the whole system: every process reacts, the UTM VM and the live engine too).
//  (p1) an event's mask -> its level (the highest flag; unknown bits and 0: none);
//  (p2) the handler: the level, its time and the count into atomics, the wake called once; mask 0 changes nothing;
//  (p3) the wake reaches a waiter of the driver's kind (the idle wait: wait_for 1 s with a predicate on the count) at
//       once for each level, from a private serial queue, never at its 1 s timeout; and 200 events in a row, none lost;
//  (p4) the real source registers (a MEMORYPRESSURE dispatch source on a private serial queue); without the sim file
//       no injector timer;
//  (p5) the injector (test only: STRATA_METAL_SLOTS_SIM's "event <1|2|4>"): each change of the file that carries an
//       event line delivers one event through the same handler; a change without one delivers none.
//
//   pressure_source_test     exit 0 when every check passed
#include "pressure_source.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>

namespace me = strata::metal_engine;

namespace {

int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                    \
    do {                                                                 \
        ++g_checks;                                                      \
        if (!(c)) {                                                      \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);    \
            std::fprintf(stderr, __VA_ARGS__);                           \
            std::fprintf(stderr, "\n");                                  \
            ++g_fail;                                                    \
        }                                                                \
    } while (0)

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// the driver's input: its mutex and condition variable (generate.cpp's StdinShared), and the wake it hands the source
struct Input {
    std::mutex mu;
    std::condition_variable cv;
    int wakes = 0;
};
std::function<void()> wake_of(Input& in) {
    return [&in] {
        {
            std::lock_guard<std::mutex> lk(in.mu);
            ++in.wakes;
        }
        in.cv.notify_all();
    };
}

void masks() {
    CHECK(me::pressure_level_of(0) == 0, "mask 0");
    CHECK(me::pressure_level_of(0x1) == 1, "NORMAL");
    CHECK(me::pressure_level_of(0x2) == 2, "WARN");
    CHECK(me::pressure_level_of(0x4) == 4, "CRITICAL");
    CHECK(me::pressure_level_of(0x3) == 2, "NORMAL|WARN: the highest");
    CHECK(me::pressure_level_of(0x6) == 4, "WARN|CRITICAL: the highest");
    CHECK(me::pressure_level_of(0x7) == 4, "all three");
    CHECK(me::pressure_level_of(0x10) == 0, "an unknown bit alone: none");
    CHECK(me::pressure_level_of(0x12) == 2, "an unknown bit beside WARN");
#if defined(__APPLE__)
    CHECK(DISPATCH_MEMORYPRESSURE_NORMAL == 0x1 && DISPATCH_MEMORYPRESSURE_WARN == 0x2 && DISPATCH_MEMORYPRESSURE_CRITICAL == 0x4,
          "dispatch's flags are kern.memorystatus_vm_pressure_level's numbers");
#endif
}

void handler() {
    me::PressureSource s;
    Input in;
    s.wake = wake_of(in);
    CHECK(s.level.load() == 0 && s.events.load() == 0 && s.at_ns.load() == 0, "nothing before the first event");
    uint64_t n = 0;
    for (int lv : {2, 1, 4, 1, 2, 2}) {
        const int64_t t0 = me::pressure_now_ns();
        me::pressure_event(s, (unsigned long) lv);
        ++n;
        CHECK(s.level.load() == lv, "level %d stored (got %d)", lv, s.level.load());
        CHECK(s.events.load() == n, "event %llu counted (got %llu)", (unsigned long long) n, (unsigned long long) s.events.load());
        CHECK(s.at_ns.load() >= t0 && s.at_ns.load() <= me::pressure_now_ns(), "its time stored");
        CHECK(in.wakes == (int) n, "the wake called once per event (%d after %llu)", in.wakes, (unsigned long long) n);
    }
    me::pressure_event(s, 0);
    me::pressure_event(s, 0x10);
    CHECK(s.level.load() == 2 && s.events.load() == n && in.wakes == (int) n, "a mask with no level changes nothing, wakes nobody");
    me::PressureSource bare;   // no wake set: stores only
    me::pressure_event(bare, 4);
    CHECK(bare.level.load() == 4 && bare.events.load() == 1, "no wake: the atomics still set");
}

#if defined(__APPLE__)
struct Fire {
    me::PressureSource* s;
    unsigned long mask;
};

// the driver's idle wait (generate.cpp next_line): wait_for(1 s) with the predicate "an event since the last tick"; the
// handler runs on a private serial queue.  Returns the ms from the handler's call to the waiter's return, or < 0 when
// the waiter woke at its timeout.
double wake_ms(me::PressureSource& s, Input& in, dispatch_queue_t q, unsigned long mask, uint64_t& seen) {
    static Fire f;
    f = {&s, mask};
    double fired = 0;
    std::unique_lock<std::mutex> lk(in.mu);
    std::thread t([&] {   // the handler starts once the waiter holds the lock and is about to wait
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        fired = now_ms();
        dispatch_async_f(q, &f, [](void* ctx) { auto* x = (Fire*) ctx; me::pressure_event(*x->s, x->mask); });
    });
    const bool got = in.cv.wait_for(lk, std::chrono::seconds(1), [&] { return s.events.load(std::memory_order_acquire) != seen; });
    const double back = now_ms();
    lk.unlock();
    t.join();
    seen = s.events.load();
    return got ? back - fired : -1.0;
}

void wakes() {
    me::PressureSource s;
    Input in;
    s.wake = wake_of(in);
    dispatch_queue_t q = dispatch_queue_create("strata.test.pressure", DISPATCH_QUEUE_SERIAL);
    uint64_t seen = 0;
    for (int lv : {2, 1, 4, 1}) {
        const double ms = wake_ms(s, in, q, (unsigned long) lv, seen);
        CHECK(ms >= 0 && ms < 100, "level %d: the idle wait woke %.2f ms after the handler's call (not at its 1 s timeout)", lv, ms);
        CHECK(s.level.load() == lv, "level %d read by the woken waiter", lv);
    }
    double worst = 0;
    int lost = 0;
    for (int i = 0; i < 200; ++i) {
        const double ms = wake_ms(s, in, q, i % 2 ? 0x1 : 0x2, seen);
        if (ms < 0) ++lost;
        else worst = std::max(worst, ms);
    }
    CHECK(lost == 0 && worst < 100, "200 events from the queue: %d lost, the slowest wake %.2f ms", lost, worst);
    std::printf("pressure_source_test: wakes from the queue: the slowest of 204 took %.2f ms\n", worst);
    dispatch_sync_f(q, nullptr, [](void*) {});
    dispatch_release(q);
}

std::string tmp_path() {
    char buf[] = "/tmp/strata-pressure-sim-XXXXXX";
    const int fd = mkstemp(buf);
    if (fd >= 0) close(fd);
    std::remove(buf);
    return buf;
}

void write_sim(const std::string& path, const char* body) {   // whole, then renamed in (a new inode), as batch_e2e's SimFile
    const std::string tmp = path + ".tmp";
    if (std::FILE* f = std::fopen(tmp.c_str(), "w")) {
        std::fputs(body, f);
        std::fclose(f);
    }
    std::rename(tmp.c_str(), path.c_str());
}

bool wait_events(const me::PressureSource& s, uint64_t n, double ms) {
    const double end = now_ms() + ms;
    while (now_ms() < end) {
        if (s.events.load() >= n) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return s.events.load() >= n;
}

void sources() {
    {   // (p4) the real source, no sim file: registered, no timer
        auto* s = new me::PressureSource();
        Input in;
        s->wake = wake_of(in);
        std::string err;
        CHECK(me::pressure_watch(*s, err), "the memory-pressure source registers: %s", err.c_str());
        CHECK(s->q != nullptr && s->src != nullptr && s->timer == nullptr, "a private queue and a MEMORYPRESSURE source, no timer");
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        CHECK(s->events.load() == 0 || s->level.load() >= 1, "no event (or a real one, with its level) within 0.3 s");
        me::pressure_unwatch(*s);
        CHECK(s->src == nullptr && s->q == nullptr, "unwatched");
        delete s;
    }
    {   // (p5) the injector
        const std::string sim = tmp_path();
        auto* s = new me::PressureSource();
        Input in;
        s->wake = wake_of(in);
        s->sim = sim;
        std::string err;
        CHECK(me::pressure_watch(*s, err), "registers with the sim file: %s", err.c_str());
        CHECK(s->timer != nullptr, "the injector's timer runs with the sim file");
        const uint64_t e0 = s->events.load();   // a real event could come; none expected
        write_sim(sim, "keep_gb 30.000\nevent 2\n");
        CHECK(wait_events(*s, e0 + 1, 1000) && s->level.load() == 2, "an injected WARN arrives through the handler (level %d)", s->level.load());
        int wakes2 = 0;
        {
            std::lock_guard<std::mutex> lk(in.mu);
            wakes2 = in.wakes;
        }
        CHECK(wakes2 >= 1, "the injected WARN woke the tick");
        write_sim(sim, "keep_gb 31.000\n");   // a change without an event line: none
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
        CHECK(s->events.load() == e0 + 1 && s->level.load() == 2, "a change without an event line delivers none (events %llu)",
              (unsigned long long) (s->events.load() - e0));
        write_sim(sim, "event 1\n");
        CHECK(wait_events(*s, e0 + 2, 1000) && s->level.load() == 1, "an injected NORMAL arrives (level %d)", s->level.load());
        write_sim(sim, "event 4\n");
        CHECK(wait_events(*s, e0 + 3, 1000) && s->level.load() == 4, "an injected CRITICAL arrives (level %d)", s->level.load());
        write_sim(sim, "event 4\n");   // the same level again: a new change, a new event
        CHECK(wait_events(*s, e0 + 4, 1000) && s->level.load() == 4, "the same level written again: one more event");
        write_sim(sim, "event 3\n");   // not a level: none
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
        CHECK(s->events.load() == e0 + 4, "\"event 3\" is no level: no event");
        std::remove(sim.c_str());
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        CHECK(s->events.load() == e0 + 4 && s->level.load() == 4, "the file gone: no event, the last level stays");
        write_sim(sim, "event 1\n");
        CHECK(wait_events(*s, e0 + 5, 1000) && s->level.load() == 1, "the file back with an event: delivered");
        me::pressure_unwatch(*s);
        CHECK(s->timer == nullptr, "the timer cancelled");
        const uint64_t e1 = s->events.load();
        write_sim(sim, "event 2\n");
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        CHECK(s->events.load() == e1, "unwatched: no more events");
        std::remove(sim.c_str());
        delete s;
    }
}
#endif

}  // namespace

int main() {
    masks();
    handler();
#if defined(__APPLE__)
    wakes();
    sources();
#endif
    std::printf("pressure_source_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
