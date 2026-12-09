// metal/tests/arena_budget_test.cpp - the SSD-streaming arena's size rule (src/engine/arena_budget.h), on the sizes of
// the Macs it was measured on.  No GPU: plain arithmetic.  Exit 0 = every check passed.
#include "../src/engine/arena_budget.h"
#include "../src/engine/elastic_driver.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace strata::metal_engine;

static int failures = 0;
static void check(bool ok, const char* what, double got) {
    std::printf("%s %-70s %.2f GB\n", ok ? "ok  " : "FAIL", what, got / kGB);
    failures += !ok;
}

int main() {
    // the M5 Max as it froze: 137.4 GB RAM, 115.4 GB working set, 7.0 GB allocated, 97.7 GB available
    ArenaMem m5{137.4 * kGB, 115.4 * kGB, 7.0 * kGB, 97.7 * kGB};
    check(std::fabs(arena_keep(m5) - 0.15 * 137.4 * kGB) < 1e6, "M5 Max: macOS keeps 15% of the RAM (20.6 GB)", arena_keep(m5));
    const double b5 = arena_budget(m5);
    check(b5 <= 97.7 * kGB - 20.6 * kGB - 0.5 * kGB + 1e6, "M5 Max: the arena leaves >= 20 GB + the n-gram reserve", b5);
    check(b5 > 70 * kGB, "M5 Max: still a large arena (UD-Q5's 98 GB of experts mostly cached)", b5);
    // the n-gram table mapped whole (--ple-io ram, 50.7 GB): it comes out of the arena
    ArenaMem m5r = m5;
    m5r.ple_mapped = 50.7 * kGB;
    check(arena_budget(m5r) <= b5 - 48.0 * kGB, "M5 Max, table in RAM: the arena gives up the table's 50.7 GB", arena_budget(m5r));
    // the M4 Mac mini, 32 GB: the 7 GB floor (15% would be 5.16 GB)
    ArenaMem m4{34.4 * kGB, 26.8 * kGB, 3.3 * kGB, 17.8 * kGB};
    check(std::fabs(arena_keep(m4) - 7.0 * kGB) < 1e6, "M4 32 GB: macOS keeps the 7 GB floor", arena_keep(m4));
    {   // a Mac under 64 GB plans from the footprint cap (#7849); the free-memory rule is STRATA_METAL_ARENA_FROM_AVAIL=1
        ArenaMem old = m4;
        old.from_avail = true;
        check(std::fabs(arena_budget(old) - (17.8 - 7.0 - 0.5) * kGB) < 1e6, "M4 32 GB, FROM_AVAIL: available - 7 - 0.5 (the old rule)", arena_budget(old));
        check(std::fabs(arena_budget(m4) - (26.8 - 3.3 - 1.0) * kGB) < 1e6, "M4 32 GB: the cap and the working set bound it (22.5 GB), not the free memory", arena_budget(m4));
    }
    ArenaMem m16{17.2 * kGB, 11 * kGB, 3 * kGB, 9 * kGB};
    check(std::fabs(arena_keep(m16) - 7.0 * kGB) < 1e6, "a 16 GB Mac: the 7 GB floor", arena_keep(m16));
    // the overrides
    ArenaMem o = m4;
    o.keep_gb = 12.0;
    o.from_avail = true;
    check(std::fabs(arena_budget(o) - (17.8 - 12.0 - 0.5) * kGB) < 1e6, "STRATA_METAL_KEEP_FREE_GB=12 (FROM_AVAIL)", arena_budget(o));
    o.arena_gb = 10.0;
    check(std::fabs(arena_budget(o) - 10.0 * kGB) < 1e6, "STRATA_METAL_ARENA_GB=10 wins", arena_budget(o));
    check(std::fabs(arena_shrink(o, 10.0 * kGB, 1.0 * kGB) - 10.0 * kGB) < 1e6, "an explicit arena is not shrunk", 10.0 * kGB);
    // never below 1 GB; the GPU working set bounds it too
    ArenaMem tiny{16 * kGB, 10 * kGB, 9.5 * kGB, 8 * kGB};
    check(std::fabs(arena_budget(tiny) - 1.0 * kGB) < 1e6, "a 16 GB Mac with nothing left: 1 GB (low hit rate)", arena_budget(tiny));
    // the caps.  Anonymous memory (arena, Metal buffers, host memory): 40% of the RAM left on a big Mac; a resident pack: 30%.
    check(std::fabs(footprint_cap(m5) - 0.60 * 137.4 * kGB) < 1e6, "M5 Max: the footprint cap is 60% of the RAM (82.4 GB; 40% left)", footprint_cap(m5));
    check(std::fabs(resident_cap(m5) - 0.70 * 137.4 * kGB) < 1e6, "M5 Max: a resident pack may hold 70% (30% left)", resident_cap(m5));
    check(std::fabs(footprint_cap(m4) - 26.8 * kGB) < 1e6, "M4 32 GB: the cap is its 26.8 GB working set (7 GB left, as measured)", footprint_cap(m4));
    check(std::fabs(resident_cap(m4) - 26.8 * kGB) < 1e6, "M4 32 GB: same for a resident pack", resident_cap(m4));
    ArenaMem fc = m5;   // the kernel's file-cache floor (37.2 GB here) + 12 GB: never less than that is left
    fc.filecache_min = 37.2 * kGB;
    check(std::fabs(footprint_cap(fc) - 0.60 * 137.4 * kGB) < 1e6, "M5 Max with its 37.2 GB file-cache floor: 49.2 GB < 55 GB, the share binds", footprint_cap(fc));
    fc.filecache_min = 50.0 * kGB;   // a macOS that keeps more: 62 GB left
    check(std::fabs(footprint_cap(fc) - (137.4 - 62.0) * kGB) < 1e6, "a larger file-cache floor (50 GB): the cap follows it (75.4 GB)", footprint_cap(fc));
    ArenaMem gpu = m5;
    gpu.available = 200 * kGB;
    check(std::fabs(arena_budget(gpu) - (0.60 * 137.4 - 7.0 - 0.5) * kGB) < 1e6, "plenty free: the footprint cap bounds it (cap - 7 GB held - 0.5 reserve)", arena_budget(gpu));
    ArenaMem q6 = m5;   // UD-Q6_K_XL after a reboot: 7.5 GB allocated, 125 GB "available" (cache); 84 GB ran, 90 GB swapped
    q6.allocated = 7.5 * kGB;
    q6.available = 125 * kGB;
    check(arena_budget(q6) <= 74.5 * kGB && arena_budget(q6) > 74.0 * kGB, "M5 Max, UD-Q6 with 125 GB available: 74.4 GB, not 104", arena_budget(q6));
    // the process holds more than the Metal buffers (host memory): the larger count is the base.  UD-Q6 on the M5 held 11.6-15.1 GB
    // against 7.5 GB of Metal buffers; the arena gives up the difference, so the total stays at the cap
    ArenaMem held = q6;
    held.proc_footprint = 15.1 * kGB;
    check(std::fabs(arena_budget(held) - (arena_budget(q6) - 7.6 * kGB)) < 1e6, "the process holds 15.1 GB against 7.5 GB of Metal buffers: the arena gives up the 7.6 GB", arena_budget(held));
    FootprintPlan fp = footprint_plan(held, arena_budget(held));
    check(!fp.over() && std::fabs(fp.total - fp.cap) < 1e6, "the planned total (arena + held + n-gram reserve) ends at the cap, not over it", fp.total);
    check(137.4 * kGB - fp.total >= 0.40 * 137.4 * kGB - 1e6, "RAM less the planned total is at least 40% of the RAM", 137.4 * kGB - fp.total);
    check(std::fabs(fp.total - 82.4 * kGB) < 0.1 * kGB && std::fabs(fp.arena - 66.8 * kGB) < 0.1 * kGB, "= the measured 66.8 GB arena / 82.4 GB total of the clear run", fp.total);
    // a footprint smaller than the Metal buffers never makes the arena grow
    ArenaMem less = q6;
    less.proc_footprint = 1.0 * kGB;
    check(std::fabs(arena_budget(less) - arena_budget(q6)) < 1e6, "a smaller process count than the Metal buffers changes nothing", arena_budget(less));
    // little free memory (a 24 GB program already running): the free-memory rule binds below the cap
    ArenaMem busy = held;
    busy.available = 60 * kGB;
    check(arena_budget(busy) < arena_budget(held) && std::fabs(arena_budget(busy) - (60.0 - 20.61 - 0.5) * kGB) < 0.1 * kGB, "a program already holds memory: the free-memory rule binds (38.9 GB)", arena_budget(busy));
    // the explicit arena is kept (never forced) but the plan says it is over the cap
    ArenaMem ex = q6;
    ex.arena_gb = 90.0;
    fp = footprint_plan(ex, arena_budget(ex));
    check(std::fabs(fp.arena - 90.0 * kGB) < 1e6 && fp.over(), "STRATA_METAL_ARENA_GB=90 on the M5: kept, and flagged over the cap", fp.total);
    ex.arena_gb = 60.0;
    check(!footprint_plan(ex, arena_budget(ex)).over(), "STRATA_METAL_ARENA_GB=60: under the cap", footprint_plan(ex, arena_budget(ex)).total);
    ArenaMem sh = q6;   // STRATA_METAL_LEAVE_SHARE (for measuring)
    sh.leave_share = 0.30;
    check(std::fabs(footprint_cap(sh) - 0.70 * 137.4 * kGB) < 1e6, "STRATA_METAL_LEAVE_SHARE=0.30: the old 30% (96.2 GB)", footprint_cap(sh));
    // the working set still binds where it is tighter than the RAM share
    ArenaMem m64{68.7 * kGB, 48.0 * kGB, 5.0 * kGB, 55.0 * kGB};
    check(std::fabs(footprint_cap(m64) - 41.2 * kGB) < 0.1 * kGB, "64 GB Mac: 60% of the RAM (41.2 GB), under the 48 GB working set", footprint_cap(m64));
    check(std::fabs(resident_cap(m64) - 48.0 * kGB) < 1e6, "64 GB Mac: a resident pack: the 48 GB working set (30% left would give 48.1)", resident_cap(m64));
    ArenaMem m96{103.1 * kGB, 77.3 * kGB, 6.0 * kGB, 90.0 * kGB};
    check(std::fabs(footprint_cap(m96) - 0.60 * 103.1 * kGB) < 1e6, "96 GB Mac: 60% of the RAM (61.9 GB)", footprint_cap(m96));
    check(std::fabs(resident_cap(m96) - 0.70 * 103.1 * kGB) < 1e6, "96 GB Mac: resident 70% (72.2 GB), under its 77.3 GB working set", resident_cap(m96));
    // a resident pack: its bytes + 12 GiB must fit the resident cap (stream.cpp: wanted)
    const double G12 = 12.0 * 1073741824.0;
    check(resident_fits(137.4 * kGB, 115.4 * kGB, 54.8 * kGB, G12), "M5 Max: IQ3_S (54.8 GB) stays resident", 54.8 * kGB);
    check(resident_fits(137.4 * kGB, 115.4 * kGB, 82.5 * kGB, G12), "M5 Max: UD-Q4_K_XL (82.5 GB) stays resident (measured: wired 91.7 GB, nothing compressed)", 82.5 * kGB);
    check(!resident_fits(137.4 * kGB, 115.4 * kGB, 103.9 * kGB, G12), "M5 Max: UD-Q5_K_XL (103.9 GB) streams", 103.9 * kGB);
    check(!resident_fits(34.4 * kGB, 26.8 * kGB, 37.6 * kGB, G12), "M4 32 GB: Q2_0 (37.6 GB) streams", 37.6 * kGB);
    // memory taken between planning and committing: it shrinks, never grows
    const double s1 = arena_shrink(m5, b5, 60.0 * kGB);
    check(s1 < b5 && std::fabs(s1 - (60.0 - 20.61 - 0.5) * kGB) < 0.1 * kGB, "less free when committing: it shrinks", s1);
    check(std::fabs(arena_shrink(m5, b5, 130.0 * kGB) - b5) < 1e6, "more free when committing: it stays as planned", b5);
    // the stepped fill (arena_grow / arena_fill_plan): 1.5 GB steps of 1.75 MB experts on the M4 (7 GB kept + 0.5)
    ArenaMem s4 = m4;
    s4.available = 17.8 * kGB;
    s4.from_avail = true;   // the 7.5 GB rule (STRATA_METAL_ARENA_FROM_AVAIL=1; a Mac of 64 GB or more)
    check(arena_grow(s4, 17.8 * kGB, 1.5 * kGB), "a step with room: it fills", 17.8 * kGB);
    check(!arena_grow(s4, 8.9 * kGB, 1.5 * kGB), "a step that would leave < 7.5 GB: it stops", 8.9 * kGB);
    check(arena_grow(s4, 9.0 * kGB, 1.5 * kGB), "a step that leaves exactly 7.5 GB: it fills", 9.0 * kGB);
    ArenaMem pin = s4;
    pin.arena_gb = 12.0;
    check(arena_grow(pin, 1.0 * kGB, 1.5 * kGB), "STRATA_METAL_ARENA_GB: always fills", 1.0 * kGB);
    std::vector<double> cost(6000, 1.75e6);   // 10.5 GB of experts planned
    // macOS gives exactly what is filled: the plan fills all of it while free stays >= 7.5 GB
    const size_t all = arena_fill_plan(s4, cost.data(), cost.size(), 1.5 * kGB, [](double f) { return 18.5 * kGB - f; });
    check(all == cost.size(), "free memory follows the fill: every planned expert is filled", all * 1.75e6);
    // another program takes 4 GB while the arena fills (after 3 GB): the fill stops at the floor, a step short
    const size_t part = arena_fill_plan(s4, cost.data(), cost.size(), 1.5 * kGB,
                                        [](double f) { return 18.5 * kGB - f - (f >= 3 * kGB ? 4 * kGB : 0); });
    const double left = 18.5 * kGB - part * 1.75e6 - 4 * kGB;
    check(part < cost.size() && left >= 7.5 * kGB && left - 1.5 * kGB < 7.5 * kGB + 1.75e6,
          "4 GB taken meanwhile: it stops with >= 7.5 GB free, less than a step above", part * 1.75e6);
    // no room even for the first step: nothing is filled (the min slots still exist, unfilled)
    check(arena_fill_plan(s4, cost.data(), cost.size(), 1.5 * kGB, [](double) { return 8.0 * kGB; }) == 0,
          "no room for one step: nothing filled", 0);
    // what counts as available: the M4 at the engine's start (16 KiB pages: 6.3 GB free + purgeable, 10.4 GB
    // inactive, 14 GB file-backed) - the clean file cache counts; another program's inactive memory does not
    check(std::fabs(arena_avail(6.3 * kGB, 0.07 * kGB, 10.4 * kGB, 0.1 * kGB, 14.1 * kGB) - 16.87 * kGB) < 1e6,
          "inactive file cache counts", arena_avail(6.3 * kGB, 0.07 * kGB, 10.4 * kGB, 0.1 * kGB, 14.1 * kGB));
    check(std::fabs(arena_avail(6.3 * kGB, 0.07 * kGB, 10.4 * kGB, 0.1 * kGB, 2.0 * kGB) - 8.37 * kGB) < 1e6,
          "inactive anonymous memory does not (only 2 GB file-backed)", arena_avail(6.3 * kGB, 0.07 * kGB, 10.4 * kGB, 0.1 * kGB, 2.0 * kGB));

    // ---- EN2: the batch slots' memory rule (slots_fit; window_batch.inc's init_slots)
    // (a) the user's shape: M5 Max 128 GiB, working set 0.75 x RAM, Q2_0 wrapped (37.6 GB), 45 GB of Metal buffers, the
    // process holding 12 GB, --ple-io direct (0.5 GB reserve), 1.055 GB a slot (65,536 cells), 8 asked
    const double phys128 = 128.0 * 1073741824.0;
    ArenaMem us;
    us.phys = phys128;
    us.working_set = 0.75 * phys128;
    us.allocated = 45.0 * kGB;
    us.proc_footprint = 12.0 * kGB;
    const double wq2 = 37.6 * kGB, per65 = 1.055 * kGB;
    SlotFit fa = slots_fit(us, false, wq2, per65, 8);
    check(fa.n == 8, "(a) the user's shape: all 8 slots fit", fa.n * fa.per);
    check(std::fabs(fa.res_cap - resident_cap(us)) < 1 && std::fabs(fa.foot_cap - footprint_cap(us)) < 1 &&
              std::fabs(fa.res_cap - 0.70 * phys128) < 1e6 && std::fabs(fa.foot_cap - 0.60 * phys128) < 1e6,
          "(a) caps: resident 70% of the RAM (96.2 GB), anonymous 60% (82.5 GB)", fa.res_cap);
    check(fa.res_base == 45.0 * kGB && fa.foot_base == 12.0 * kGB && fa.ple == 0.5 * kGB && fa.margin == 1.0 * kGB &&
              fa.arena_min == 0 && fa.per == per65,
          "(a) terms: resident base = the buffers, anonymous base = the footprint, 0.5 + 1 GB", fa.foot_base);
    check(fa.res_base + 8 * per65 + 1.5 * kGB <= fa.res_cap && fa.foot_base + 8 * per65 + 1.5 * kGB <= fa.foot_cap,
          "(a) the closed form: 45 + 8 x 1.055 + 1.5 = 54.9 <= 96.2; 12 + 9.9 <= 82.5", fa.res_base + 8 * per65 + 1.5 * kGB);
    // (b) a 50 GB n-gram table mapped whole (--ple-io ram|mmap): 45 + 50 + 1 = 96.0 GB leaves 0.2 GB under the
    // resident cap, less than a slot: none (the anonymous rule alone would allow 18)
    ArenaMem usr = us;
    usr.ple_mapped = 50.0 * kGB;
    SlotFit fb = slots_fit(usr, false, wq2, per65, 8);
    check(fb.n == 0 && fb.ple == 50.0 * kGB, "(b) a 50 GB mapped n-gram table: 0 slots (the resident rule binds)", fb.ple);
    check(fb.res_base + fb.ple + fb.margin <= fb.res_cap && fb.res_base + per65 + fb.ple + fb.margin > fb.res_cap &&
              fb.foot_base + 8 * per65 + fb.ple + fb.margin <= fb.foot_cap,
          "(b) the closed form: 96.0 <= 96.2 < 97.1, and the anonymous sum fits all 8", fb.res_base + fb.ple + fb.margin);
    // (c) streamed, a 32 GiB Mac (the M4's 26.8 GB working set binds the cap), 0.59 GB a slot (32,768 cells), the
    // process holding 20 GB (the host weight copies are purged only later, by stream_arena): the footprint rule with the
    // 2 GB arena floor binds.  n is the largest n with base + n x per + 0.5 + 2 + 1 <= cap.
    ArenaMem s32;
    s32.phys = 32.0 * 1073741824.0;
    s32.working_set = 26.8 * kGB;
    s32.allocated = 3.3 * kGB;
    s32.proc_footprint = 20.0 * kGB;
    const double per32 = 0.59 * kGB;
    SlotFit fc2 = slots_fit(s32, true, 0, per32, 8);
    const int closed = std::max(0, std::min(8, (int) std::floor((footprint_cap(s32) - footprint_base(s32) - 0.5 * kGB - 2.0 * kGB -
                                                                  1.0 * kGB) / per32)));
    check(fc2.n == closed && closed == 5, "(c) streamed 32 GiB: n = floor((26.8 - 20 - 0.5 - 2 - 1) / 0.59) = 5", fc2.n * per32);
    check(fc2.foot_base + 5 * per32 + 3.5 * kGB <= fc2.foot_cap && fc2.foot_base + 6 * per32 + 3.5 * kGB > fc2.foot_cap &&
              fc2.arena_min == 2.0 * kGB && fc2.res_cap == 0 && fc2.foot_cap == 26.8 * kGB,
          "(c) 5 fit, 6 do not; the arena floor is 2 GB; no resident term", fc2.foot_base + 5 * per32 + 3.5 * kGB);
    check(slots_fit(s32, true, 0, per32, 4).n == 4, "(c) 4 asked: 4", 4 * per32);
    {   // without the 2 GB floor all 8 would fit: the floor is what binds
        const double no_floor = footprint_base(s32) + 8 * per32 + 1.5 * kGB;
        check(no_floor <= footprint_cap(s32), "(c) without the arena floor the 8 would fit (it binds)", no_floor);
    }
    // (d) edge cases
    check(slots_fit(us, false, wq2, per65, 0).n == 0, "(d) none asked: 0", 0);
    check(slots_fit(us, false, wq2, per65, -3).n == 0, "(d) a negative ask: 0", 0);
    check(slots_fit(us, false, wq2, per65, 3).n == 3 && slots_fit(us, false, wq2, per65, 1).n == 1,
          "(d) n never exceeds what is asked (3 -> 3, 1 -> 1)", 3 * per65);
    check(slots_fit(us, false, wq2, 1000.0 * kGB, 8).n == 0, "(d) a slot larger than the Mac: 0", 1000.0 * kGB);
    {   // n never grows as the mapped table grows (0 .. 60 GB), and ends at 0
        int prev = 1 << 30;
        bool mono = true;
        for (int g = 0; g <= 60; ++g) {
            ArenaMem x = us;
            x.ple_mapped = g * kGB;
            const int n = slots_fit(x, false, wq2, per65, 8).n;
            mono = mono && n <= prev && n >= 0 && n <= 8;
            prev = n;
        }
        check(mono && prev == 0, "(d) n does not grow as ple_mapped grows from 0 to 60 GB (8 .. 0)", 60 * kGB);
    }
    {   // a sum exactly at the cap fits (<=): 10 + 33 x 0.5 + 0.5 + 1 + 2 = 30 GB = min(30 working set, 40 - 7)
        ArenaMem e;
        e.phys = 40.0 * kGB;
        e.working_set = 30.0 * kGB;
        e.allocated = 10.0 * kGB;
        check(slots_fit(e, true, 0, 0.5 * kGB, 40).n == 33, "(d) a sum exactly at the cap fits: 33", 30.0 * kGB);
    }
    {   // wrapped with a small process count: the anonymous base is the buffers less the pack
        ArenaMem w = us;
        w.proc_footprint = 0;
        check(slots_fit(w, false, wq2, per65, 8).foot_base == 45.0 * kGB - wq2, "(d) wrapped, footprint unknown: anonymous base = 45 - 37.6", 45.0 * kGB - wq2);
    }
    {   // STRATA_METAL_KEEP_FREE_GB raised on the user's shape until one slot fits (init_slots then makes none)
        ArenaMem k = us;
        k.keep_gb = 89.3;
        check(slots_fit(k, false, wq2, per65, 8).n == 1, "(d) KEEP_FREE_GB=89.3: 1 fits (fewer than 2: init_slots allocates none)", 1 * per65);
    }
    // (e) the caps pass, what macOS can give does not: a second engine resident beside this one (the caps are shares of
    // the RAM and never see it).  The user's shape, keep = 15% of 128 GiB = 20.6 GB; n is the largest n with
    // n x 1.055 + 0.5 + 1 <= available - 20.6.
    {
        const double keep = arena_keep(us);
        auto closed_e = [&](double avail) {
            return std::max(0, std::min(8, (int) std::floor((avail - keep - 0.5 * kGB - 1.0 * kGB) / per65)));
        };
        ArenaMem e = us;
        e.available = 51.9 * kGB;   // E1's reading with sf stopped: all 8 (8.44 + 1.5 = 9.9 <= 31.3)
        SlotFit f1 = slots_fit(e, false, wq2, per65, 8);
        check(f1.n == 8 && f1.avail == 51.9 * kGB && std::fabs(f1.keep - keep) < 1, "(e) available 51.9 GB (sf stopped): all 8", f1.avail);
        e.available = 25.0 * kGB;   // a co-resident engine: 25 - 20.6 - 1.5 = 2.9 GB, 2 slots
        SlotFit f2 = slots_fit(e, false, wq2, per65, 8);
        check(fa.n == 8 && f2.n == closed_e(25.0 * kGB) && f2.n == 2,
              "(e) available 25 GB: the caps allow 8, the RAM term 2 = floor((25 - 20.6 - 1.5) / 1.055)", f2.n * per65);
        check(f2.res_base + 8 * per65 + 1.5 * kGB <= f2.res_cap && f2.foot_base + 8 * per65 + 1.5 * kGB <= f2.foot_cap &&
                  2 * per65 + 1.5 * kGB <= f2.avail - f2.keep && 3 * per65 + 1.5 * kGB > f2.avail - f2.keep,
              "(e) the closed form: both caps hold 8; 2 fit under available - keep, 3 do not", 2 * per65 + 1.5 * kGB);
        e.available = 22.0 * kGB;   // 22 - 20.6 = 1.4 GB: not even the reserve and the margin
        check(slots_fit(e, false, wq2, per65, 8).n == 0, "(e) available 22 GB: 0 (the reserve and margin do not fit)", 22.0 * kGB);
        bool mono = true;
        int prev = -1;
        for (int g = 0; g <= 60; ++g) {   // n never shrinks as available grows; 0 is no reading (the term skipped)
            ArenaMem x = us;
            x.available = (g == 0 ? 0.0 : 15.0 + g) * kGB;
            const int n = slots_fit(x, false, wq2, per65, 8).n;
            if (g == 0) mono = mono && n == 8;
            else mono = mono && n >= prev && n == closed_e(x.available);
            prev = g == 0 ? -1 : n;
        }
        check(mono, "(e) n = the closed form for available 16..75 GB, never shrinking; no reading (0): the term skipped", 0);
        // streamed: the 2 GB arena floor counts in the RAM term too (the arena itself shrinks to what is left later)
        ArenaMem t = s32;
        t.available = 14.0 * kGB;   // keep 7 GB (the floor on 32 GiB): 14 - 7 - 0.5 - 2 - 1 = 3.5 GB, 5 slots of 0.59
        const int nt = slots_fit(t, true, 0, per32, 8).n;
        const int nt_closed = (int) std::floor((14.0 * kGB - arena_keep(t) - 3.5 * kGB) / per32);
        check(nt == std::min(nt_closed, fc2.n) && nt_closed == 5, "(e) streamed 32 GiB, available 14 GB: floor((14 - 7 - 3.5) / 0.59) = 5", nt * per32);
        t.available = 11.0 * kGB;   // 11 - 7 - 3.5 = 0.5 GB: none (the footprint cap alone allows 5)
        check(slots_fit(t, true, 0, per32, 8).n == 0, "(e) streamed 32 GiB, available 11 GB: 0 (the footprint cap alone allows 5)", 11.0 * kGB);
    }

    // (f) the conversation cache's budget (host_reserve, --conversation-cache-mib): every rule counts it as held
    const double cc16 = 16384.0 * 1048576.0;   // 16 GiB = 17.18 GB, LocalLane's --conversation-cache-mib 16384
    {   // 0 (the default: the cache off) gives the plan of before, bit for bit: the old arithmetic, written out
        const ArenaMem& z = held;
        const double gpu = z.working_set - footprint_base(z) - 1.0 * kGB;
        const double ram = z.available - arena_keep(z) - arena_ple_reserve(z);
        const double foot = footprint_cap(z) - footprint_base(z) - arena_ple_reserve(z);
        const double before = std::max(1.0 * kGB, std::min(std::min(gpu, ram), foot));
        bool same = z.host_reserve == 0 && arena_budget(z) == before &&
                    footprint_plan(z, 50 * kGB).total == 50 * kGB + footprint_base(z) + arena_ple_reserve(z);
        for (double a = 10 * kGB; a < 60 * kGB; a += 0.37 * kGB)
            same = same && arena_grow(z, a, 1.5 * kGB) == (a - 1.5 * kGB >= arena_keep(z) + arena_ple_reserve(z));
        for (double per = 0.1 * kGB; per < 4 * kGB; per += 0.013 * kGB) {
            int n_old = 0;
            for (int n = 8; n >= 0; --n)
                if (footprint_base(s32) + (n * per + arena_ple_reserve(s32) + 1.0 * kGB) + 2.0 * kGB <= footprint_cap(s32)) { n_old = n; break; }
            same = same && slots_fit(s32, true, 0, per, 8).n == n_old;
        }
        check(same, "(f) no conversation cache: the plan of before, bit for bit (arena, plan, fill, slots)", arena_budget(z));
    }
    {   // streamed (UD-Q6 on the M5 Max, the process holding 15.1 GB): the arena gives up the cache's 17.2 GB, and the
        // planned total, the cache included, still ends at the cap
        ArenaMem c = held;
        c.host_reserve = cc16;
        check(std::fabs(arena_budget(c) - (arena_budget(held) - cc16)) < 1e6, "(f) streamed: the arena gives up the cache's 17.2 GB", arena_budget(c));
        const FootprintPlan p = footprint_plan(c, arena_budget(c));
        check(!p.over() && std::fabs(p.total - p.cap) < 1e6 && p.reserve == cc16,
              "(f) streamed: arena + held + n-gram + cache ends at the cap (82.4 GB), not 17.2 GB over it", p.total);
        // memory taken by another program while it fills: the fill keeps the cache's room free too
        check(!arena_grow(c, 20.61 * kGB + 0.5 * kGB + cc16 + 1.4 * kGB, 1.5 * kGB) &&
                  arena_grow(c, 20.61 * kGB + 0.5 * kGB + cc16 + 1.6 * kGB, 1.5 * kGB),
              "(f) the stepped fill stops where the next step would eat into the cache's room", cc16);
        check(arena_shrink(c, arena_budget(held), 125 * kGB) <= arena_budget(c) + 1e6,
              "(f) a plan made without the cache shrinks to the plan with it", arena_shrink(c, arena_budget(held), 125 * kGB));
    }
    {   // wrapped, the user's shape (Q2_0, 45 GB of buffers, 12 GB held): all 8 slots still fit beside the cache;
        // resident 45 + 8 x 1.055 + 1.5 + 17.2 = 72.1 <= 96.2, anonymous 12 + 8.4 + 1.5 + 17.2 = 39.1 <= 82.5
        ArenaMem c = us;
        c.host_reserve = cc16;
        const SlotFit f = slots_fit(c, false, wq2, per65, 8);
        check(f.n == 8 && f.reserve == cc16, "(f) wrapped, the user's shape: all 8 slots fit beside the cache", f.n * f.per);
        // a cache that leaves room for fewer: resident 45 + n x 1.055 + 1.5 + cache <= 96.2 binds (n = 3 with 46 GB)
        c.host_reserve = 46.0 * kGB;
        const SlotFit g = slots_fit(c, false, wq2, per65, 8);
        check(g.n == 3, "(f) wrapped, a 46 GB cache: 3 slots (45 + 3 x 1.055 + 1.5 + 46 = 95.7 <= 96.2 < 96.7)", g.n * g.per);
    }
    {   // streamed slots (the 32 GiB case): the cache comes out of the slots' room
        ArenaMem c = s32;
        c.host_reserve = 2.0 * kGB;
        check(slots_fit(c, true, 0, per32, 8).n == 2, "(f) streamed 32 GiB with a 2 GB cache: n = floor((26.8 - 20 - 0.5 - 2 - 1 - 2) / 0.59) = 2",
              slots_fit(c, true, 0, per32, 8).n * per32);
    }
    // the resident-or-stream choice (stream.cpp: wanted): UD-Q4_K_XL stays resident alone, streams beside a 16 GiB cache;
    // Q2_0 (the user's pack) stays resident with it
    check(!resident_fits(137.4 * kGB, 115.4 * kGB, 82.5 * kGB, G12 + cc16), "(f) M5 Max: UD-Q4_K_XL + a 16 GiB cache streams (112.6 > 96.2)", 82.5 * kGB + G12 + cc16);
    check(resident_fits(137.4 * kGB, 115.4 * kGB, 37.6 * kGB, G12 + cc16), "(f) M5 Max: Q2_0 + a 16 GiB cache stays resident (67.7 <= 96.2)", 37.6 * kGB + G12 + cc16);
    // (g) both: what macOS can give (e) and the cache's budget (f).  The reserve is on the needed side of the RAM term,
    // once: init_slots reads memory before the cache holds anything, so `available` does not contain it.  The user's
    // shape, available 45 GB, a 16 GiB cache: the caps hold 8 (72.1 of 96.2 resident, 39.1 of 82.5 anonymous); the RAM
    // term gives floor((45 - 20.6 - 1.5 - 17.2) / 1.055) = 5.  Not counted there it would give 8; counted twice (also
    // taken off available) 0.
    {
        const double keep = arena_keep(us);
        auto closed_g = [&](double avail, double reserve) {
            return std::max(0, std::min(8, (int) std::floor((avail - keep - 0.5 * kGB - 1.0 * kGB - reserve) / per65)));
        };
        ArenaMem c = us;
        c.available = 45.0 * kGB;
        check(slots_fit(c, false, wq2, per65, 8).n == 8, "(g) available 45 GB, no cache: all 8", 45.0 * kGB);
        c.host_reserve = cc16;
        const SlotFit f = slots_fit(c, false, wq2, per65, 8);
        check(f.n == closed_g(45.0 * kGB, cc16) && f.n == 5 && f.reserve == cc16,
              "(g) available 45 GB + a 16 GiB cache: 5 = floor((45 - 20.6 - 1.5 - 17.2) / 1.055)", f.n * per65);
        check(f.res_base + 8 * per65 + 1.5 * kGB + cc16 <= f.res_cap && f.foot_base + 8 * per65 + 1.5 * kGB + cc16 <= f.foot_cap &&
                  5 * per65 + 1.5 * kGB + cc16 <= f.avail - f.keep && 6 * per65 + 1.5 * kGB + cc16 > f.avail - f.keep &&
                  closed_g(45.0 * kGB - cc16, cc16) == 0,
              "(g) both caps hold 8 with the cache; the RAM term counts it once (5 fit, 6 do not; twice: 0)", 5 * per65 + 1.5 * kGB + cc16);
        bool mono = true;
        int prev = 1 << 30;
        for (int r = 0; r <= 30; ++r) {   // n follows the closed form and never grows as the cache's budget grows
            ArenaMem x = c;
            x.host_reserve = r * kGB;
            const int n = slots_fit(x, false, wq2, per65, 8).n;
            mono = mono && n <= prev && n == closed_g(x.available, x.host_reserve);
            prev = n;
        }
        check(mono && prev == 0, "(g) available 45 GB, a 0..30 GB cache: n = the closed form, never growing (8 .. 0)", 30.0 * kGB);
        // streamed 32 GiB, a 2 GB cache: the footprint cap allows 2 (f); 13 GB available leaves 13 - 7 - 0.5 - 2 - 1 - 2 =
        // 0.5 GB, none (without the cache in the RAM term it would allow 4, so 2)
        ArenaMem t = s32;
        t.host_reserve = 2.0 * kGB;
        t.available = 14.0 * kGB;
        check(slots_fit(t, true, 0, per32, 8).n == 2, "(g) streamed 32 GiB, a 2 GB cache, available 14 GB: 2 (both terms allow 2)", 2 * per32);
        t.available = 13.0 * kGB;
        check(slots_fit(t, true, 0, per32, 8).n == 0, "(g) streamed 32 GiB, a 2 GB cache, available 13 GB: 0 (the cache in the RAM term)", 13.0 * kGB);
    }
    // (h) A2 (STRATA_METAL_CC_YIELD=1, slots_fit_cc): the conversation cache gives way to the slots at start, down to a
    // floor (STRATA_METAL_CC_FLOOR_MIB, 2048).  The live engine's shape (daily-engine.log 2026-10-16): Q2_0 wrapped
    // (38.51 GB), 45.99 GB of Metal buffers, the process holding 15.81 GB, working set 128.8 GB, 137.4 GB of RAM (keep
    // 20.6), 1.987 GB a slot (131,200 cells), 8 asked, a 16 GiB cache (17.18 GB), n-gram 0.5 + margin 1.0.  The caps hold
    // 8 slots and the whole cache (resident 80.6 <= 96.2, anonymous 50.4 <= 82.4), so the RAM term decides.
    {
        ArenaMem lv;
        lv.phys = 137.4 * kGB;
        lv.working_set = 128.8 * kGB;
        lv.allocated = 45.99 * kGB;
        lv.proc_footprint = 15.81 * kGB;
        lv.host_reserve = cc16;
        const double wlv = 38.51 * kGB, per131 = 1.987 * kGB, fl = 2048.0 * 1048576.0, keep = arena_keep(lv);
        auto at = [&](double avail) { ArenaMem x = lv; x.available = avail * kGB; return x; };
        // the closed forms of the RAM term: n = floor((avail - keep - 1.5 - floor) / per), cache = avail - keep - 1.5 - n x per
        auto n_closed = [&](double avail, double reserve) {
            return std::max(0, std::min(8, (int) std::floor((avail * kGB - keep - 1.5 * kGB - reserve) / per131)));
        };
        auto cache_closed = [&](double avail, int n) { return avail * kGB - keep - 1.5 * kGB - n * per131; };
        // memory free (58.0 available, as before the VM): 8 slots and the whole 16 GiB cache, flag off and on alike
        {
            const SlotCacheFit y = slots_fit_cc(at(58.0), false, wlv, per131, 8, fl);
            check(slots_fit(at(58.0), false, wlv, per131, 8).n == 8 && y.made == 8 && y.cache == cc16 && y.f.reserve == fl,
                  "(h) memory free, available 58.0: 8 slots and the whole 16 GiB cache (off: 8 too)", y.cache);
            check(y.room >= cc16 && std::fabs(y.room - cache_closed(58.0, 8)) < 1e6 && y.bind == 0,
                  "(h) available 58.0: the RAM term leaves 20.0 GB beside 8 slots, more than the 17.2 GB budget", y.room);
        }
        // the VM (~17-22 GB taken): 39.0 and 36.0 available.  Off: the 17.2 GB reserve alone is over what is left: 0.
        // On: 7 slots with a 2.98 GB cache, and 5 with 3.96 GB (METAL_ELASTIC_SPEC 1.7: 7 / 2.99 and 5 / 3.96)
        for (double av : {39.0, 36.0}) {
            const int want_n = av == 39.0 ? 7 : 5;
            const double want_c = av == 39.0 ? 2.98 : 3.96;
            const SlotFit off = slots_fit(at(av), false, wlv, per131, 8);
            const SlotCacheFit y = slots_fit_cc(at(av), false, wlv, per131, 8, fl);
            char what[160];
            std::snprintf(what, sizeof what, "(h) VM, available %.1f: off 0 slots; on %d slots, cache %.2f GB (floor 2.15)", av, want_n, want_c);
            check(off.n == 0 && y.made == want_n && y.made == n_closed(av, fl) && std::fabs(y.cache - cache_closed(av, want_n)) < 1e6 &&
                      std::fabs(y.cache - want_c * kGB) < 0.01 * kGB && y.bind == 0 && y.cache >= fl && y.cache < fl + per131,
                  what, y.cache);
        }
        // the stand-in for the VM in the real-weight test: STRATA_METAL_KEEP_FREE_GB=42.6 (keep + 22 GB) at 58.0 available
        // is the 36.0 reading with the default keep
        {
            ArenaMem k = at(58.0);
            k.keep_gb = 42.6;
            const SlotCacheFit y = slots_fit_cc(k, false, wlv, per131, 8, fl);
            const SlotCacheFit z = slots_fit_cc(at(58.0 - 42.6 + keep / kGB), false, wlv, per131, 8, fl);   // the same room, default keep
            check(slots_fit(k, false, wlv, per131, 8).n == 0 && y.made == 5 && y.made == z.made && std::fabs(y.cache - z.cache) < 1e6,
                  "(h) KEEP_FREE_GB=42.6 at 58.0 available: off 0, on 5 slots (the 36.0 reading)", y.cache);
        }
        // the A0 config (a 4 GiB cache) at 39.0: off 6 slots; on 7 with the cache at 2.98 GB (the floor is 2 GiB of 4)
        {
            ArenaMem c4 = at(39.0);
            c4.host_reserve = 4096.0 * 1048576.0;
            const SlotCacheFit y = slots_fit_cc(c4, false, wlv, per131, 8, fl);
            check(slots_fit(c4, false, wlv, per131, 8).n == 6 && y.made == 7 && std::fabs(y.cache - cache_closed(39.0, 7)) < 1e6,
                  "(h) a 4 GiB cache at 39.0: off 6 slots, on 7 (cache 2.98 GB)", y.cache);
        }
        // extreme pressure: 2 slots do not fit beside the floor.  27.0 available: 1 would (6.39 - 1.5 - 2.15 = 2.74 GB);
        // fewer than 2 make none, so the cache gets what is left beside none: 4.89 GB.  24.0: 1.89 GB left, under the
        // floor: the cache keeps its floor (2.15 GB), no slot.
        {
            const SlotCacheFit y = slots_fit_cc(at(27.0), false, wlv, per131, 8, fl);
            check(y.f.n == 1 && y.made == 0 && std::fabs(y.cache - cache_closed(27.0, 0)) < 1e6 && y.cache > fl && y.cache < cc16 &&
                      slots_fit(at(27.0), false, wlv, per131, 8).n == 0,
                  "(h) extreme, available 27.0: 1 slot fits (none made); the cache gets the 4.89 GB beside none", y.cache);
            const SlotCacheFit u = slots_fit_cc(at(24.0), false, wlv, per131, 8, fl);
            check(u.f.n == 0 && u.made == 0 && u.room < fl && u.cache == fl,
                  "(h) extreme, available 24.0: no slot; 1.89 GB left is under the floor: the cache keeps the floor", u.cache);
        }
        // the floor, on a sweep of 20..70 GB available: the cache never goes under it; whenever slots are made, the floor
        // was there beside them; a slot more would not fit beside it; the slots never fewer than the flag-off rule's, and
        // more slots for more memory; the slots made + the cache given pass slots_fit itself (no term over its cap)
        {
            bool ok = true;
            int prev = 0;
            for (double av = 20.0; av <= 70.0; av += 0.05) {
                const SlotCacheFit y = slots_fit_cc(at(av), false, wlv, per131, 8, fl);
                ArenaMem given = at(av);
                given.host_reserve = y.cache;
                ok = ok && y.cache >= fl && y.cache <= cc16 && y.made >= slots_fit(at(av), false, wlv, per131, 8).n && y.made >= prev;
                if (y.made >= 2) ok = ok && y.room >= fl && slots_fit(given, false, wlv, per131, y.made).n == y.made;
                if (y.made >= 2 && y.made < 8) ok = ok && slot_room(y.f, false, y.made + 1) < fl;
                prev = y.made;
            }
            check(ok && prev == 8, "(h) the floor, available 20..70 GB: cache in [floor, budget], slots >= off's and growing, the sum fits", fl);
        }
        // the identities: a floor at or over the budget is slots_fit itself (its n, the whole budget); no cache: 0 and slots_fit's n
        {
            bool same = true;
            for (double av = 20.0; av <= 70.0; av += 0.37) {
                const SlotFit off = slots_fit(at(av), false, wlv, per131, 8);
                const SlotCacheFit y = slots_fit_cc(at(av), false, wlv, per131, 8, 2 * cc16);
                same = same && y.f.n == off.n && y.floor == cc16 && y.cache == cc16;
                ArenaMem none = at(av);
                none.host_reserve = 0;
                const SlotCacheFit z = slots_fit_cc(none, false, wlv, per131, 8, fl);
                same = same && z.f.n == slots_fit(none, false, wlv, per131, 8).n && z.cache == 0;
            }
            check(same, "(h) floor >= budget: slots_fit's n and the whole budget; no cache: 0 and slots_fit's n", cc16);
        }
        // forced (STRATA_METAL_SLOTS_FORCE=1): want slots, the cache at its floor when nothing is left beside them
        {
            const SlotCacheFit y = slots_fit_cc(at(36.0), false, wlv, per131, 8, fl, true);
            check(y.made == 8 && y.room < fl && y.cache == fl, "(h) forced at 36.0: 8 slots, the cache at its floor", y.cache);
        }
        // a binding cap, not the RAM term: a 50 GB mapped n-gram table (b) leaves 0.2 GB under the resident cap: no slot,
        // and the cache keeps the floor (the resident term binds)
        {
            ArenaMem r = at(80.0);
            r.ple_mapped = 50.0 * kGB;
            const SlotCacheFit y = slots_fit_cc(r, false, wlv, per131, 8, fl);
            check(y.made == 0 && y.bind == 2 && y.cache == fl, "(h) a 50 GB mapped n-gram table: the resident cap binds, no slot, the floor", y.room);
        }
    }
    // (i) the int8 copies after the slots (STRATA_METAL_MX8, mx8_fit).  IQ3_S's 133 candidates come to 3.51 GB (the
    // biggest output.weight, 0.64 GB); the night of 2026-10-19 the copies were made before the slot rule and took 3.5
    // GB off `available`: 7 of 8 slots on 3 of 5 starts.  After the slots they never cost one.  Sizes here: the biggest
    // first, as Window::init sorts them (0.64, then 0.12 x 20, then 0.0235 x 20 = 3.51 GB).
    {
        std::vector<double> sz{0.64 * kGB};
        for (int i = 0; i < 20; ++i) sz.push_back(0.12 * kGB);
        for (int i = 0; i < 20; ++i) sz.push_back(0.0235 * kGB);
        double all = 0;
        for (double b : sz) all += b;
        const double fl = 2048.0 * 1048576.0, cc16 = 16384.0 * 1048576.0;
        // a calm start (6.50 GB left beside 8 slots, the 07:00 start's reading): every copy, the cache 2.99 GB
        {
            const Mx8Fit r = mx8_fit(6.50 * kGB, fl, cc16, sz);
            check(r.picked.size() == sz.size() && std::fabs(r.bytes - all) < 1e6 && std::fabs(r.cache - (6.50 * kGB - all)) < 1e6,
                  "(i) 6.50 GB beside 8 slots: all 3.51 GB of copies, the cache the 2.99 GB left", r.cache);
        }
        // a tight start (4.00 GB left): 1.85 GB beside the floor; the copies that fit, biggest first, the cache at
        // least its floor and the two together within the room
        {
            const Mx8Fit r = mx8_fit(4.00 * kGB, fl, cc16, sz);
            check(r.bytes <= 4.00 * kGB - fl + 1 && r.bytes > 4.00 * kGB - fl - 0.0235 * kGB - 1 && r.picked.front() == 0 &&
                      r.cache >= fl && r.cache + r.bytes <= 4.00 * kGB + 1,
                  "(i) 4.00 GB beside 8 slots: copies up to the floor (1.85 GB), output.weight first", r.bytes);
        }
        // nothing beside the floor (under it, the 2.25 GB start of 06:06 without the copies): none, the cache its floor
        for (double room : {2.0, 2.147, 0.5}) {
            const Mx8Fit r = mx8_fit(room * kGB, fl, cc16, sz);
            check(r.picked.empty() && r.bytes == 0 && r.cache == fl, "(i) no room beside the floor: no copies, the cache at its floor", room * kGB);
        }
        // the copy that does not fit is skipped and the smaller ones still go in (0.70 GB beside the floor: not
        // output.weight's 0.64 + a 0.12, so 0.64 + two 0.0235 ... up to the room)
        {
            const Mx8Fit r = mx8_fit(fl + 0.70 * kGB, fl, cc16, sz);
            check(r.picked.front() == 0 && r.picked.size() > 1 && r.bytes <= 0.70 * kGB + 1 && r.bytes > 0.68 * kGB,
                  "(i) 0.70 GB beside the floor: output.weight and the small ones that fit after it", r.bytes);
        }
        // without A2 the cache is fixed (floor == budget == 4 GiB): the copies get the room beside the whole of it
        {
            const double c4 = 4096.0 * 1048576.0;
            const Mx8Fit r = mx8_fit(c4 + 2.0 * kGB, c4, c4, sz);
            check(r.cache == c4 && r.bytes <= 2.0 * kGB + 1 && r.bytes > 2.0 * kGB - 0.0235 * kGB - 1,
                  "(i) no A2, a fixed 4 GiB cache: the copies get the 2.0 GB beside it, the cache stays 4 GiB", r.bytes);
        }
        // a sweep: the cache never under its floor nor over its budget, copies + cache within the room when the room
        // is over the floor, and more room never fewer copies
        {
            bool ok = true;
            double last = -1;
            for (double room = 0.0; room <= 25.0; room += 0.13) {
                const Mx8Fit r = mx8_fit(room * kGB, fl, cc16, sz);
                ok = ok && r.cache >= fl && r.cache <= cc16 && r.bytes <= std::max(0.0, room * kGB - fl) + 1 &&
                     (room * kGB < fl || r.bytes + r.cache <= std::max(room * kGB, fl) + 1) && r.bytes >= last - 1;
                last = r.bytes;
            }
            check(ok, "(i) sweep 0-25 GB: cache in [floor, budget], copies within the room, monotone", 0);
        }
    }
    // (i) elastic slots, step B (STRATA_METAL_SLOTS_ELASTIC=1, elastic_plan; docs/METAL_ELASTIC_B_SPEC.md 5, 6, 13.2): the
    // run-time ledger on the live engine's shape of (h): 45.99 GB of Metal buffers and 15.81 GB held before any slot,
    // Q2_0 wrapped (38.51 GB), 1.987 GB a slot, 8 the cap, keep 20.6 (or the stand-in 42.6), n-gram 0.5, margin 1.0,
    // A2's floor 2048 MiB, --conversation-cache-mib 16384.  A reading holds what is held: each present slot adds its
    // bytes to the live Metal bytes and to the footprint, and the cache's held bytes to the footprint.
    {
        const double per = 1.987 * kGB, wlv = 38.51 * kGB, fl = 2048.0 * 1048576.0, cmax = 16384.0 * 1048576.0;
        auto reading = [&](double avail, int present, double budget, double held, int idle) {
            ElasticIn in;
            in.m.phys = 137.4 * kGB;
            in.m.working_set = 128.8 * kGB;
            in.m.available = avail * kGB;
            in.m.proc_footprint = 15.81 * kGB + present * per + held * kGB;
            in.live = 45.99 * kGB + present * per;
            in.wrapped = wlv;
            in.per = per;
            in.present = present;
            in.range = 8;
            in.idle = idle;
            in.cc_budget = budget * kGB;
            in.cc_held = held * kGB;
            in.cc_floor = fl;
            in.cc_max = cmax;
            return in;
        };
        auto near = [](double bytes, double gb, double tol_gb) { return std::fabs(bytes - gb * kGB) <= tol_gb * kGB; };
        // i1: 5.5 row 1 - after start under the stand-in keep: 4 of 8 made, the cache A2 gave (3.96 GB), nothing held
        {
            ElasticIn in = reading(48.06, 4, 3.96, 0, 4);
            in.m.keep_gb = 42.6;
            const ElasticPlan p = elastic_plan(in);
            check(near(p.slack, 0, 0.05) && near(p.room, 1.81, 0.02) && p.addable == 0 && !p.withdraw && !p.deficit && p.retire == 0 &&
                      p.bind == 0 && near(p.free, 3.96, 0.01),
                  "(i1) after start, stand-in keep: slack 0, room 1.81, addable 0, no withdraw, no retire", p.room);
        }
        // i2: row 2 - the VM stops (+22 GB): 4 can be added; each add leaves the cache its 3.96 GB; after the 4, T = 17.0
        {
            ElasticIn in = reading(70.06, 4, 3.96, 0, 4);
            in.m.keep_gb = 42.6;
            const ElasticPlan p = elastic_plan(in);
            bool ok = p.addable == 4 && near(p.slack, 22.0, 0.05) && near(p.room, 23.81, 0.02);
            double avail = 70.06;
            for (int k = 0; k < 4; ++k) {   // one admission at a time: the add's budget, then the slot is held
                ElasticIn a = reading(avail, 4 + k, 3.96, 0, 4);
                a.m.keep_gb = 42.6;
                const ElasticPlan pa = elastic_plan(a);
                const ElasticAdd ad = elastic_add(a, pa);
                ok = ok && pa.addable >= 1 && ad.evict == 0 && near(ad.budget_to, 3.96, 0.001);
                avail -= per / kGB;
            }
            ElasticIn after = reading(avail, 8, 3.96, 0, 8);
            after.m.keep_gb = 42.6;
            const ElasticPlan pf = elastic_plan(after);
            check(ok && pf.addable == 0 && near(pf.grow_to, 17.0, 0.05) && pf.grow_to <= cmax,
                  "(i2) +22 GB: addable 4, each add keeps the cache's 3.96 GB, then T = 17.0 GB", pf.grow_to);
        }
        // i2b (R-AUTO A3.1): holdable, in full slots F: the room less the hysteresis plus what the present slots hold (each
        // up to F).  Row 1's room (1.81 GB) with 4 seeds of 0.24 GB: 0 (the seeds still grow); the 4 at full size: 4 (they
        // hold what they hold); row 2's 23.81 GB: 11, so the cap, 8; at WARN 0; without F: present + addable, 8
        {
            auto hold = [&](double avail, double slots_gb, double full_gb, int level) {
                ElasticIn in = reading(avail, 4, 3.96, 0, 4);
                in.m.keep_gb = 42.6;
                in.full = full_gb * kGB;
                in.slots_bytes = slots_gb * kGB;
                in.level = level;
                return elastic_plan(in).holdable;
            };
            const int a = hold(48.06, 4 * 0.24, 1.987, 1), b = hold(48.06, 4 * 1.987, 1.987, 1), c = hold(70.06, 4 * 0.24, 1.987, 1),
                      d = hold(70.06, 4 * 0.24, 1.987, 2), e = hold(70.06, 4 * 0.24, 0, 1);
            check(a == 0 && b == 4 && c == 8 && d == 0 && e == 8,
                  "(i2b) holdable: seeds in 1.81 GB 0, full slots 4, 23.81 GB 8 (the cap), WARN 0, no F: present + addable 8",
                  (double) (a * 10000 + b * 1000 + c * 100 + d * 10 + e) * kGB);
        }
        // i3: row 3 - the real VM beside 8 slots (5 running, 3 idle), the default keep, 7.1 GB available, the cache at
        // 4.29 GB holding 3.0: withdraw to 3.0; the gate opens on the second reading 1 s later; retire 3, one per plan;
        // then nothing left at -9.0 and no admission
        {
            ElasticIn in = reading(7.1, 8, 4.29, 3.0, 3);
            ElasticPlan p = elastic_plan(in);
            ElasticGate g;
            bool ok = near(p.free, -15.0, 0.05) && near(p.slack, -16.3, 0.05) && p.withdraw && near(p.budget_to, 3.0, 0.001) &&
                      near(p.slack_w, -15.0, 0.05) && p.deficit && p.evict == 0 && p.retire == 1 && p.retire_need == 3 &&
                      p.addable == 0 && !g.feed(p, 0.0) && g.feed(p, 1.0);
            double avail = 7.1, budget = p.budget_to / kGB;
            int present = 8, idle = 3, retired = 0;
            for (int tick = 2; tick < 10 && idle > 0; ++tick) {
                if (p.retire != 1) { ok = false; break; }
                --present; --idle; ++retired; avail += per / kGB;   // the retire's memory back (read at the next tick)
                p = elastic_plan(reading(avail, present, budget, 3.0, idle));
                ok = ok && !p.withdraw && g.feed(p, (double) tick);
            }
            check(ok && retired == 3 && p.nothing_left && p.retire == 0 && near(p.slack, -9.04, 0.05) && p.addable == 0,
                  "(i3) the VM beside 8: withdraw to 3.0, the gate on the 2nd reading, 3 retired one per plan, then nothing left", p.slack);
        }
        // i4: slack -0.5 - the withdraw clears it, the gate stays closed, nothing is retired
        {
            ElasticIn in = reading(48.06 - 0.5, 4, 3.96, 0, 4);
            in.m.keep_gb = 42.6;
            const ElasticPlan p = elastic_plan(in);
            ElasticGate g;
            check(near(p.slack, -0.5, 0.01) && p.withdraw && near(p.budget_to, 3.46, 0.01) && !p.deficit && p.retire == 0 &&
                      !g.feed(p, 0) && !g.feed(p, 5),
                  "(i4) slack -0.5: withdraw only (to 3.46), the gate closed", p.budget_to);
        }
        // i5: the gate - a deficit at 0, 0.5 and 1.1 s opens on the third reading; a reading without one resets it
        {
            ElasticPlan d;
            d.deficit = true;
            ElasticPlan none;
            ElasticGate g;
            const bool a = !g.feed(d, 0.0) && !g.feed(d, 0.5) && g.feed(d, 1.1);
            ElasticGate h;
            const bool b = !h.feed(d, 0.0) && !h.feed(none, 0.6) && !h.feed(d, 1.2) && !h.feed(d, 2.1) && h.feed(d, 2.3);
            check(a && b, "(i5) the gate: two deficit readings >= 1 s apart; a reading without one resets the count", 0);
        }
        // i6: no flap - after a retire at any deficit that opened the gate, the room is under a slot + 1 GB: addable 0
        {
            bool ok = true;
            for (double D = 1.01; D <= 20.0; D += 0.01) {
                ElasticIn x = reading(20.61 + 1.5 - D, 6, 0, 0, 2);   // free = -D (the RAM term binds)
                x.cc_floor = 0;   // no cache: the floor does not hide the room
                x.cc_max = 0;
                const ElasticPlan p = elastic_plan(x);
                if (!(p.deficit && p.retire == 1)) { ok = false; break; }
                ElasticIn after = x;
                after.present = 5;
                after.idle = 1;
                after.live -= per;
                after.m.proc_footprint -= per;
                after.m.available += per;
                ok = ok && elastic_plan(after).addable == 0;
            }
            check(ok, "(i6) after a retire at a deficit of 1.01..20 GB: addable 0 (no flap)", 0);
        }
        // i7: WARN with room to spare - addable 0, the gate opens on one reading, an idle slot retires
        {
            ElasticIn in = reading(70.06, 4, 3.96, 0, 2);
            in.m.keep_gb = 42.6;
            in.level = 2;
            const ElasticPlan p = elastic_plan(in);
            ElasticGate g;
            check(p.addable == 0 && p.warn && g.feed(p, 0) && p.retire == 1 && p.retire_need == 2 && !p.withdraw,
                  "(i7) level 2, ample room: addable 0, the gate open on one reading, the idle slots retire", p.room);
        }
        // i8: CRITICAL, cc_mmap - the floor is 0 for the plan: evict to the floor, retire the idle slots, then (none
        // idle) the floor goes too, down to the pinned bytes
        {
            ElasticIn in = reading(7.1 + 3 * 1.987, 5, 3.0, 3.0, 0);
            in.level = 4;
            in.cc_mmap = true;
            ElasticPlan p = elastic_plan(in);
            const bool a = p.warn && near(p.evict, 3.0 - fl / kGB, 0.001) && p.retire == 0 && near(p.evict_floor, fl / kGB, 0.001) &&
                           p.nothing_left;
            in.cc_pinned = 0.5 * kGB;
            p = elastic_plan(in);
            const bool b = near(p.evict_floor, fl / kGB - 0.5, 0.001);
            ElasticIn idle = reading(7.1, 8, 3.0, 3.0, 3);
            idle.level = 4;
            idle.cc_mmap = true;
            p = elastic_plan(idle);
            const bool c = p.retire == 1 && p.retire_need == 3 && p.evict_floor == 0 && near(p.evict, 3.0 - fl / kGB, 0.001);
            check(a && b && c, "(i8) level 4: evict to the floor, retire the idle, then the floor to the pinned bytes", fl);
        }
        // i9: cc_mmap off and on - off: no eviction, retire at once; on: the eviction first, which may clear the deficit
        {
            ElasticIn in = reading(20.61 + 1.5 - 3.0, 6, 6.0, 6.0, 2);   // free -3.0, nothing unfilled
            const ElasticPlan off = elastic_plan(in);
            in.cc_mmap = true;
            const ElasticPlan on = elastic_plan(in);
            in.m.available -= 5.0 * kGB;   // free -8.0: the eviction (3.85 above the floor) does not clear it
            const ElasticPlan on2 = elastic_plan(in);
            check(off.evict == 0 && off.retire == 1 && near(on.evict, 3.0, 0.001) && on.retire == 0 && near(on2.evict, 6.0 - fl / kGB, 0.001) &&
                      on2.retire == 1 && on2.retire_need == 2,
                  "(i9) MMAP off: retire at once; on: evict first (3.0 clears it; at -8.0 3.85 does not, then retire)", on2.evict);
        }
        // i10: Us - 2 present slots with 10K and 60K cells touched, the rest promised
        {
            const double us = elastic_untouched(per, 10000) + elastic_untouched(per, 60000);
            ElasticIn in = reading(30.0, 2, 0, 0, 0);
            const ElasticPlan p0 = elastic_plan(in);
            in.us = us;
            const ElasticPlan p1 = elastic_plan(in);
            check(near(us, 2 * 1.987 - (0.2645 + 0.975), 0.002) && near(p0.free_ram - p1.free_ram, us / kGB, 1e-9) &&
                      near(p0.free_anon - p1.free_anon, us / kGB, 1e-9) && p1.free_res == p0.free_res,
                  "(i10) Us for 10K and 60K cells: 2 x 1.987 - (0.2645 + 0.975) GB, off the RAM and anonymous terms", us);
        }
        // i11: a sweep - available 20..80 GB, held 0..budget, 0..8 present, 0..present idle, levels 1/2/4, mmap off/on
        {
            bool ok = true;
            int cases = 0;
            for (int level : {1, 2, 4})
                for (int mm = 0; mm < 2; ++mm)
                    for (int present = 0; present <= 8; ++present)
                        for (int idle = 0; idle <= present; idle += std::max(1, present / 3))
                            for (double budget : {0.0, 2.15, 4.29, 17.18})
                                for (double held = 0; held <= budget + 1e-9; held += std::max(0.5, budget / 4)) {
                                    int prev_addable = 1 << 20;
                                    for (double av = 80.0; av >= 20.0; av -= 0.25) {
                                        ElasticIn in = reading(av, present, budget, held, idle);
                                        in.level = level;
                                        in.cc_mmap = mm == 1;
                                        in.cc_pinned = held / 3 * kGB;
                                        const ElasticPlan p = elastic_plan(in);
                                        const double Fl = std::min(fl, std::max(cmax, budget * kGB)), Fp = level >= 4 ? 0.0 : Fl;
                                        ++cases;
                                        ok = ok && p.addable >= 0 && p.addable <= 8 - present && p.retire_need <= idle && p.retire <= 1 &&
                                             p.addable <= prev_addable && p.grow_to >= Fl - 1 && p.grow_to <= std::max(cmax, budget * kGB) + 1;
                                        if (budget > 0) ok = ok && p.budget_to <= budget * kGB + 1 && (p.budget_to >= std::min(Fp, budget * kGB) - 1 || held * kGB >= p.budget_to);
                                        ok = ok && (p.slack_end >= -in.retire_hyst - 1 || p.retire_need == idle || level >= 2);
                                        ok = ok && p.evict + p.evict_floor <= held * kGB - in.cc_pinned + 1;
                                        if (level >= 2) ok = ok && p.addable == 0;
                                        prev_addable = p.addable;
                                    }
                                }
            check(ok, "(i11) sweep: addable <= absent and falls with memory, retires <= idle, budgets in range, the plan clears or no idle is left",
                  (double) cases);
        }
        // the back-off after a real refusal: addable 0 whatever the room
        {
            ElasticIn in = reading(70.06, 4, 3.96, 0, 4);
            in.m.keep_gb = 42.6;
            in.backoff = true;
            check(elastic_plan(in).addable == 0, "(i) a refusal's back-off: addable 0 with room for 4", 0);
        }
        // i12 (CCP, STRATA_METAL_CC_PURGE): the parked bytes are volatile - the reading's "available" counts them
        // (purgeable pages) and the footprint no longer holds them, while Hc still counts them as held.  With
        // cc_volatile the ledger sees the SAME physical state as in ordinary memory: free, room, slack and evict
        // unchanged.  Left at 0 (the fault), the same reading gives a room V GB larger and slots would be added on
        // memory the parked conversations occupy.
        {
            const double H = 3.0;   // held above the 2.147 GB floor, cc_mmap on: the plan evicts 0.853 GB
            ElasticIn p0 = reading(40.0, 4, 3.96, H, 4);
            p0.m.keep_gb = 42.6;
            p0.cc_mmap = true;
            p0.level = 2;           // WARN: the reactive path, where the parity with ordinary memory stands.  At
                                    // NORMAL the purge cache keeps file-mode parity for its own budget (i13): its
                                    // volatile bytes are room there, so slack and evict differ by design.
            const ElasticPlan a = elastic_plan(p0);
            auto purge = [&](double V, double vol) {
                ElasticIn in = p0;
                in.m.available += V * kGB;        // the volatile bytes are in the system's purgeable count
                in.m.proc_footprint -= V * kGB;   // and out of the footprint that feeds base
                in.cc_volatile = vol * kGB;
                return in;
            };
            bool ok = a.bind == 0 && near(a.free, -4.1, 0.02) && near(a.evict, 0.853, 0.002);   // the RAM term binds
            for (double V : {H, H / 2}) {
                const ElasticPlan q = elastic_plan(purge(V, V));
                ok = ok && std::fabs(q.free - a.free) <= 1.0 && std::fabs(q.room - a.room) <= 1.0 &&
                     std::fabs(q.slack - a.slack) <= 1.0 && std::fabs(q.evict - a.evict) <= 1.0 && q.bind == a.bind;
            }
            const ElasticPlan fault = elastic_plan(purge(H, 0));   // the switch's reading, cc_volatile left at 0
            check(ok && near(fault.free - a.free, H, 1e-9) && near(fault.room - a.room, H, 1e-9) && fault.room > a.room,
                  "(i12) purge parity: available +V, footprint -V, cc_volatile V: free/room/slack/evict unchanged (V = H, H/2); cc_volatile 0: room +3.0 GB (the fault)", a.room);
        }
        // i13 (CCP): the cache's own volatile bytes are room for its own budget at NORMAL.  The fault, 2026-11-12
        // (the fan-out replay on the purge arm): the tick withdrew the budget 107 times at free 12-15 GB with
        // nothing evicted yet, each later park then evicted the oldest to fit (83 conversations), and every one was
        // re-prefilled: 2.98M read tokens, +26 min of wall.  The file arm withdrew none: its parked bytes sit in the
        // file cache the free reading counts as room.  Here the budget stands at NORMAL (no withdraw, no evict);
        // under WARN the raw free stands and the withdraw fires as before - the reactive path is unchanged.
        {
            ElasticIn p0 = reading(40.0, 4, 16.0, 14.0, 4);   // budget 16 GB, 14 held: unfilled 2 GB
            p0.m.keep_gb = 42.6;
            p0.cc_mmap = true;
            p0.m.available += 14.0 * kGB;                     // the parked bytes are in the purgeable count...
            p0.m.proc_footprint -= 14.0 * kGB;                // ...and out of the footprint (as i12)
            p0.cc_volatile = 14.0 * kGB;
            const ElasticPlan q = elastic_plan(p0);
            ElasticIn wn = p0;
            wn.level = 2;
            const ElasticPlan w = elastic_plan(wn);
            check(!q.withdraw && q.slack > 0 && q.evict == 0 && q.budget_to >= 16.0 * kGB &&
                  w.withdraw && w.budget_to < 16.0 * kGB,
                  "(i13) purge at NORMAL: the volatile bytes are room for the cache's own budget (no withdraw, no evict); WARN: the raw free stands, the withdraw fires", q.slack / kGB);
        }
    }
    // (j) B2: which idle slot a retire takes (METAL_ELASTIC_B_SPEC.md 4.1-4.3, elastic_driver.h)
    {
        auto V = [](bool present, bool busy, bool named, int rank, double idle) {
            ElasticSlotView x;
            x.present = present; x.busy = busy; x.named = named; x.rank = rank; x.idle_s = idle;
            return x;
        };
        std::vector<ElasticSlotView> v = {V(true, true, false, 1, 99), V(true, false, true, 1, 99), V(true, false, false, 1, 3),
                                          V(false, false, false, 1, 99), V(true, false, false, 4, 50), V(true, false, false, 2, 20),
                                          V(true, false, false, 2, 40), V(true, false, false, 4, 90)};
        check(elastic_pick(v, 5, 4) == 6, "(j1) busy, named, under RETIRE_MIN_IDLE_S and absent are never taken; rank 2 before 4, the longest idle first", elastic_pick(v, 5, 4));
        check(elastic_retirable(v, 5) == 4, "(j2) the idle slots a pressure retire may take", elastic_retirable(v, 5));
        check(elastic_pick(v, 5, 4) != 2 && elastic_pick(v, 2, 4) == 2, "(j3) RETIRE_MIN_IDLE_S protects a slot that just ended", elastic_pick(v, 2, 4));
        ElasticSettings st;
        st.idle_s = 30; st.retire_min_idle_s = 5;
        check(elastic_pick_idle(v, st) == 6, "(j4) idleness: rank 2 after IDLE_S (40 s >= 30)", elastic_pick_idle(v, st));
        st.idle_s = 45;
        check(elastic_pick_idle(v, st) == -1, "(j5) idleness: ranks 3-4 stay without IDLE_CACHED_S", elastic_pick_idle(v, st));
        st.idle_cached_s = 60;
        check(elastic_pick_idle(v, st) == 7, "(j6) IDLE_CACHED_S set: rank 4 after it (90 s)", elastic_pick_idle(v, st));
        st.keep_present = 7;
        check(elastic_pick_idle(v, st) == -1, "(j7) KEEP_PRESENT: idleness never goes below it (7 present)", elastic_pick_idle(v, st));
        std::vector<ElasticSlotView> none = {V(true, true, false, 1, 99), V(false, false, false, 1, 99)};
        check(elastic_pick(none, 0, 4) == -1 && elastic_retirable(none, 0) == 0, "(j8) every present slot busy: none", 0);
        // B3 (4.4): rank 3 (moved into sequence 0 first) after ranks 1-2, before 4 even when 4 is idle longer
        std::vector<ElasticSlotView> r3 = {V(true, false, false, 4, 90), V(true, false, false, 3, 10), V(true, false, false, 2, 6)};
        check(elastic_pick(r3, 5, 4) == 2, "(j9) rank 2 before 3", elastic_pick(r3, 5, 4));
        r3[2].present = false;
        check(elastic_pick(r3, 5, 4) == 1, "(j10) rank 3 before 4 (idle longer)", elastic_pick(r3, 5, 4));
    }
    // (k) B3: sequence 0 may take an idle slot's conversation (rank 3) when that loses no newer one (4.4)
    {
        ElasticSeq0 x;
        x.live = true; x.live_used = 200; x.slot_idle_since = 100;   // the live conversation is newer than the slot's
        check(!elastic_seq0_may_take(x), "(k1) a newer live conversation, held nowhere else, no cache to park it: no", 0);
        x.cache_parks = true;
        check(elastic_seq0_may_take(x), "(k2) ... the cache parks it (the move's park): yes", 0);
        x.cache_parks = false; x.held_by_slot = true;
        check(elastic_seq0_may_take(x), "(k3) ... another slot holds it: yes", 0);
        x.held_by_slot = false; x.live_used = 50;
        check(elastic_seq0_may_take(x), "(k4) the live conversation older than the slot's: yes", 0);
        x.live_used = 200; x.live = false;
        check(elastic_seq0_may_take(x), "(k5) nothing live: yes", 0);
        x.on = false; x.cache_parks = true;
        check(!elastic_seq0_may_take(x), "(k6) STRATA_METAL_SLOTS_MOVE0=0: never", 0);
    }
    // (l) B4 (5.4): the cache's budget grows back to T only after grow_s of T >= B + 256 MiB on every reading, at NORMAL,
    // and quiet_s after the last withdraw, eviction, retire or an add's cut
    {
        const double step = 256.0 * 1048576.0, B = 2.0 * kGB, T = 6.0 * kGB;
        ElasticGrow g;
        bool ok = g.feed(100, B, T, 1, 10, 30, step) == 0 && g.feed(105, B, T, 1, 10, 30, step) == 0;
        check(ok && g.feed(110, B, T, 1, 10, 30, step) == T, "(l1) 10 s of room, nothing cut: grows to T", T);
        ok = g.feed(111, B, B + step * 0.5, 1, 10, 30, step) == 0;
        check(ok && g.feed(112, B, T, 1, 10, 30, step) == 0 && g.feed(121, B, T, 1, 10, 30, step) == 0 &&
              g.feed(122, B, T, 1, 10, 30, step) == T, "(l2) a reading under B + 256 MiB starts the 10 s again", T);
        g = ElasticGrow{};
        g.feed(0, B, T, 1, 10, 30, step);
        ok = g.feed(5, B, T, 2, 10, 30, step) == 0 && g.feed(14, B, T, 1, 10, 30, step) == 0;
        check(ok && g.feed(24, B, T, 1, 10, 30, step) == T, "(l3) WARN starts it again too", T);
        g = ElasticGrow{};
        g.cut(100);
        ok = g.feed(101, B, T, 1, 10, 30, step) == 0 && g.feed(111, B, T, 1, 10, 30, step) == 0 &&
             g.feed(129, B, T, 1, 10, 30, step) == 0;
        check(ok && g.feed(130, B, T, 1, 10, 30, step) == T, "(l4) a cut: 30 s quiet first (10 s of room inside them)", T);
        g = ElasticGrow{};
        g.feed(0, B, T, 1, 10, 30, step);
        g.cut(8);
        check(g.feed(12, B, T, 1, 10, 30, step) == 0 && g.feed(38, B, T, 1, 10, 30, step) == T,
              "(l5) a cut resets the run of readings", T);
        g = ElasticGrow{};
        check(g.feed(0, T, T, 1, 0, 0, step) == 0 && g.feed(1, B, T, 1, 0, 0, step) == T,
              "(l6) at T already: nothing; grow_s 0 and quiet_s 0: at once", T);
        const ElasticSettings st = ElasticSettings::from_env();
        check(st.cc_grow_s == 10 && st.cc_grow_quiet_s == 30, "(l7) the defaults: STRATA_METAL_CC_GROW_S 10, quiet 30 s", 0);
    }
    // (m) B5 (6.2 step 0): swap-outs as pressure.  The rate over an interval of at least 1 s above pps on two intervals
    // running counts as WARN, until an interval at or below it; a reading sooner than 1 s after the last keeps the
    // verdict; pps 0 is off; a counter that went down counts as 0
    {
        ElasticSwapRate r;
        bool ok = !r.feed(0, 1000, 1000) && !r.feed(1, 1000 + 500, 1000);
        check(ok && !r.feed(2, 1500 + 5000, 1000), "(m1) one interval above 1000 pages/s: not yet", 0);
        check(r.feed(3, 6500 + 2000, 1000) && r.rate == 2000, "(m2) two running: WARN (the rate 2000 pages/s)", 0);
        check(r.feed(3.5, 8500 + 10, 1000), "(m3) a reading 0.5 s later: the verdict kept", 0);
        check(!r.feed(4.5, 8510 + 900, 1000), "(m4) the next interval below 1000 pages/s (607): cleared", 0);
        check(!r.feed(5.5, 9410 + 3000, 1000) && r.feed(6.5, 12410 + 3000, 1000), "(m5) two more above: WARN again", 0);
        ElasticSwapRate z;
        check(!z.feed(0, 0, 0) && !z.feed(1, 1000000, 0) && !z.feed(2, 2000000, 0), "(m6) pps 0: off", 0);
        ElasticSwapRate d;
        ok = !d.feed(0, 5000, 100) && !d.feed(1, 10, 100) && !d.feed(2, 20, 100);
        check(ok && d.rate == 10, "(m7) the counter went down: that interval counts 0", 0);
        ElasticSwapRate g;   // a long gap between readings (the idle wait's tick is 1 s; a solo decode's TICK_MS)
        ok = !g.feed(0, 0, 1000) && !g.feed(10, 5000, 1000) && !g.feed(20, 10000, 1000);
        check(ok && g.rate == 500, "(m8) 5000 pages over 10 s: 500 pages/s, below", 0);
        const ElasticSettings st = ElasticSettings::from_env();
        check(st.swapout_pps == 1000, "(m9) the default: STRATA_METAL_SLOTS_SWAPOUT_PPS 1000", st.swapout_pps);
    }
    // (n) The memory reading's swing (METAL_ELASTIC_B_SPEC.md 20.1).  The wrapped pack (--mmap-experts: the GGUF mapped
    // and wrapped as one Metal buffer) is wired while the GPU uses it - out of every paging queue - and released some
    // seconds after its last command buffer, back onto the queues as file-backed pages, which arena_avail counts as
    // cache macOS can drop.  The rows are host_statistics64 recorded once a second (agent-sdk-mvp
    // logs/strata/rounds/elastic-b5-probe/vm_stat_1s.log, t - 1792172525 s): a wave of agents ran until about 607
    // (busy: a window committed just before each reading), Metal released 2.35M pages (38.5 GB, the 38.51 GB wrapped)
    // at 614, the engine idle and alive to 627.  arena_avail read 29.0 GB running and 67.7 GB idle.  OwnFileCache takes
    // the engine's own pages out of both queues at every reading: what the file-backed and the inactive + speculative
    // counts rose by since the last busy reading (the first at most the pack's bytes, the second at most the first)
    {
        struct Row {
            double t, free, spec, inact, purg, file;
            bool busy;
        };
        const Row rec[] = {
            {596, 707759, 67069, 2122266, 123849, 940927, true},
            {597, 710541, 67069, 2122802, 131509, 940934, true},
            {598, 707951, 67069, 2122494, 123838, 940936, true},
            {599, 700562, 67069, 2121923, 131500, 940936, true},
            {600, 696615, 67069, 2120935, 123814, 940936, true},
            {601, 702381, 67069, 2126813, 139189, 940937, true},
            {602, 701269, 67069, 2126624, 129991, 940937, true},
            {603, 704311, 67069, 2125898, 136651, 940938, true},
            {604, 702905, 67069, 2125590, 127929, 940938, true},
            {605, 706757, 67069, 2125299, 134719, 940938, true},
            {606, 702213, 67069, 2125301, 126524, 941091, true},
            {607, 722616, 67070, 2123973, 133689, 940878, false},
            {608, 743785, 67074, 2139310, 126003, 886551, false},
            {609, 747155, 67074, 2167300, 133206, 886554, false},
            {610, 746081, 67074, 2169478, 123863, 886554, false},
            {611, 748741, 67074, 2183971, 131551, 886554, false},
            {612, 746106, 67074, 2183649, 123861, 886554, false},
            {613, 762969, 67074, 2180603, 131525, 886482, false},
            {614, 764711, 66839, 3293161, 130818, 3236267, false},
            {615, 758064, 66535, 3330652, 137326, 3235417, false},
            {616, 759647, 66535, 3365324, 136462, 3235433, false},
            {617, 764663, 66535, 3395797, 141590, 3235459, false},
            {618, 762540, 66537, 3397844, 132364, 3235495, false},
            {619, 766721, 66537, 3428797, 138515, 3235519, false},
            {620, 765819, 66537, 3431604, 129277, 3235547, false},
            {621, 769504, 66537, 3454089, 135957, 3235573, false},
            {622, 767290, 66537, 3453959, 127743, 3235596, false},
            {623, 772203, 66537, 3453819, 133825, 3235628, false},
            {624, 770010, 66537, 3453811, 125654, 3235656, false},
            {625, 774894, 66537, 3453131, 131807, 3235680, false},
            {626, 758140, 66537, 3452578, 123975, 3235657, false},
            {627, 756083, 66524, 3452818, 143944, 3232335, false},
        };
        const int nrec = (int) (sizeof rec / sizeof rec[0]);
        const double pg = 16384.0, W = 38.51 * kGB;   // the page; the wrapped pack (GGUF 37.6 GB + the MTP layer)
        // the run: the recorded rows, then the busy ones again (the next requests: the pack wired once more)
        std::vector<Row> run(rec, rec + nrec);
        for (int i = 0; i < 11; ++i) {
            Row r = rec[i];
            r.t += 32;
            run.push_back(r);
        }
        auto old_avail = [&](const Row& r) { return arena_avail(r.free * pg, r.purg * pg, r.inact * pg, r.spec * pg, r.file * pg); };
        OwnFileCache oc;
        std::vector<double> a_old, a_new;
        double lo_old = 1e300, hi_old = 0, lo_new = 1e300, hi_new = 0, own_max = 0;
        for (const Row& r : run) {
            a_old.push_back(old_avail(r));
            a_new.push_back(oc.avail(r.free * pg, r.purg * pg, r.inact * pg, r.spec * pg, r.file * pg, W, r.busy));
            own_max = std::max(own_max, oc.own_file);
            lo_old = std::min(lo_old, a_old.back()), hi_old = std::max(hi_old, a_old.back());
            lo_new = std::min(lo_new, a_new.back()), hi_new = std::max(hi_new, a_new.back());
        }
        // the cache term alone (available less free and purgeable): the free count itself rose 1.2 GB as the wave ended
        double clo_old = 1e300, chi_old = 0, clo_new = 1e300, chi_new = 0;
        for (size_t i = 0; i < run.size(); ++i) {
            const double fp = (run[i].free + run[i].purg) * pg;
            clo_old = std::min(clo_old, a_old[i] - fp), chi_old = std::max(chi_old, a_old[i] - fp);
            clo_new = std::min(clo_new, a_new[i] - fp), chi_new = std::max(chi_new, a_new[i] - fp);
        }
        check(hi_old - lo_old > 38 * kGB && chi_old - clo_old > 38 * kGB,
              "(n1) the recorded run: arena_avail swings 38.7 GB (29.0 running, 67.7 idle)", hi_old - lo_old);
        check(chi_new - clo_new < 1.0 * kGB && hi_new - lo_new < 1.5 * kGB,
              "(n2) the engine's own pages out: the cache term within 0.9 GB (a file wired at 608), available 1.4", hi_new - lo_new);
        check(std::fabs(own_max - 2295176 * pg) < 1e6, "(n3) the most taken out: the file-backed rise from 606 to 614 (37.6 GB)", own_max);
        bool same_busy = true;
        for (size_t i = 0; i < run.size(); ++i) same_busy = same_busy && (!run[i].busy || a_new[i] == a_old[i]);
        check(same_busy, "(n4) a busy reading (the pack wired) is arena_avail's, unchanged", 0);
        // the ledger over the run: the M5 Max with the live engine's numbers (elastic13-on: 44.83 GB allocated, 12.91 GB
        // held by the process, 38.51 wrapped), 8 slots of 1.055 GB present, 3 answering and 5 idle, the cache 4096 MiB
        // with 1500 held and its floor 2048.  The keep set at an idle reading for 4 GB of room (13.3 part 1's step);
        // then the requests run again.  Read with arena_avail the run opens the gate and retires for nothing
        auto plan_at = [&](double avail, double keep) {
            ElasticIn in;
            in.m.phys = 137438953472.0;
            in.m.working_set = 128.8 * kGB;
            in.m.proc_footprint = 25.0 * kGB;
            in.m.available = avail;
            in.m.keep_gb = keep / kGB;
            in.live = 44.83 * kGB + 8 * 1.055 * kGB;
            in.wrapped = W;
            in.per = 1.055 * kGB;
            in.present = 8;
            in.range = 8;
            in.idle = 5;
            in.cc_budget = 4096.0 * 1048576;
            in.cc_held = 1500.0 * 1048576;
            in.cc_floor = 2048.0 * 1048576;
            in.cc_max = 4096.0 * 1048576;
            return elastic_plan(in);
        };
        const int i_keep = 24;   // t = 620: idle, released
        auto keep_for = [&](double avail, double room) {   // room = A - K - P - M - (Fl - Hc), the RAM term binding
            return avail - 0.5 * kGB - 1.0 * kGB - (2048.0 - 1500.0) * 1048576 - room;
        };
        auto replay = [&](const std::vector<double>& a, double keep, int from, double raise_at_t, int& retire_i, int& deficits,
                          bool& normal_all) {
            ElasticGate gate;
            retire_i = -1;
            deficits = 0;
            normal_all = true;
            for (int i = from; i < (int) run.size(); ++i) {
                const double k = run[i].t >= raise_at_t ? keep + 17.0 * kGB : keep;
                const ElasticPlan p = plan_at(a[(size_t) i], k);
                deficits += p.deficit;
                normal_all = normal_all && p.normal && p.bind == 0;
                if (gate.feed(p, run[i].t) && p.retire > 0 && retire_i < 0) retire_i = i;
            }
        };
        int ri = 0, nd = 0;
        bool nall = false;
        const double k_old = keep_for(a_old[i_keep], 4.0 * kGB), k_new = keep_for(a_new[i_keep], 4.0 * kGB);
        replay(a_old, k_old, i_keep, 1e300, ri, nd, nall);
        check(ri >= 0 && nd > 0 && run[(size_t) ri].busy,
              "(n5) arena_avail, keep set idle for 4 GB of room: the requests' readings retire a slot for nothing", a_old[(size_t) ri]);
        replay(a_new, k_new, i_keep, 1e300, ri, nd, nall);
        check(ri < 0 && nd == 0 && nall, "(n6) the engine's own pages out: no deficit, no retire, NORMAL on every reading", k_new);
        // a real shortfall still retires within the gate's time: the sim file's keep raised by 17 GB (the VM) at 622
        replay(a_new, k_new, i_keep, 622, ri, nd, nall);
        check(ri >= 0 && run[(size_t) ri].t == 623, "(n7) the keep raised by 17 GB at 622 (idle): the gate's second reading retires (623)",
              ri >= 0 ? run[(size_t) ri].t : -1);
        replay(a_new, k_new, i_keep, 628, ri, nd, nall);   // the busy rows again start at 628
        check(ri >= 0 && run[(size_t) ri].busy && run[(size_t) ri].t == 629,
              "(n8) the keep raised while the requests run (628 on): retired at the second reading", ri >= 0 ? run[(size_t) ri].t : -1);
        // edges
        OwnFileCache e;
        e.start_whole = false;
        const double a0 = e.avail(10 * kGB, 2 * kGB, 30 * kGB, 1 * kGB, 50 * kGB, W, false);
        check(a0 == arena_avail(10 * kGB, 2 * kGB, 30 * kGB, 1 * kGB, 50 * kGB) && e.own_file == 0,
              "(n9) no busy reading yet, STRATA_METAL_SLOTS_OWN_START=0: nothing taken out (arena_avail)", a0);
        {   // 20.6: no busy reading yet (the default): the whole pack out of both terms, never above arena_avail
            OwnFileCache z;
            const double i1 = 30 * kGB + W, f1 = 50 * kGB + W;   // the pack idle on the inactive queue: 12 + min(31, 50) = 43
            const double b1 = z.avail(10 * kGB, 2 * kGB, i1, 1 * kGB, f1, W, false);
            check(std::fabs(b1 - 43 * kGB) < 1e6 && std::fabs(z.own_file - W) < 1e6 && std::fabs(z.own_queue - W) < 1e6 &&
                      std::fabs(b1 - arena_avail_own_out(10 * kGB, 2 * kGB, i1, 1 * kGB, f1, W)) < 1e6,
                  "(n9a) no busy reading yet: the pack idle on the inactive queue comes out whole (43 GB, not 81.5)", b1);
            const double b2 = arena_avail_own_out(10 * kGB, 2 * kGB, 20 * kGB, 1 * kGB, 50 * kGB + W, W);   // the pack active
            check(std::fabs(b2 - 12 * kGB) < 1e6 && b2 <= arena_avail(10 * kGB, 2 * kGB, 20 * kGB, 1 * kGB, 50 * kGB + W),
                  "(n9b) the pack active (not on the inactive queue): the reading errs low (12 GB), never high", b2);
            const double b3 = arena_avail_own_out(10 * kGB, 2 * kGB, 5 * kGB, 0, 3 * kGB, W);   // fewer pages than the pack
            check(b3 == 12 * kGB, "(n9c) less file cache than the pack: free + purgeable only", b3);
            // the live Mac, 2026-10-19 09:25 (vm_stat): free 11.6, inactive 65.4, file-backed 68.2 GB, pack 55.7 GB
            const double b4 = arena_avail_own_out(11.6 * kGB, 1.1 * kGB, 65.4 * kGB, 0, 68.2 * kGB, 55.7 * kGB);
            check(std::fabs(b4 - 22.4 * kGB) < 1e7, "(n9d) the live Mac with the VM up: 22.4 GB, not 78.1", b4);
            {   // 20.7: the live Mac's low start, 2026-10-19 10:57: free + purgeable 12.6, inactive 27.0, file-backed 14.2 GB,
                // the pack 55.7 GB still wired by the GPU (65.4 GB wired); 24 GB were there (the first admission's room)
                const double P = 55.7 * kGB;
                OwnFileCache y;
                const double c1 = y.avail(11.5 * kGB, 1.1 * kGB, 27.0 * kGB, 0, 14.2 * kGB, P, false, 65.4 * kGB);
                check(std::fabs(c1 - 26.8 * kGB) < 1e7 && y.own_file == 0 && y.own_queue == 0 && y.last_wired &&
                          y.file_base == 14.2 * kGB && y.queue_base == 27.0 * kGB,
                      "(n9f) the pack wired at the start: nothing out of the file cache (26.8 GB, not 12.6), the base", c1);
                // a few seconds later the pack unwired: its 55.7 GB back in the file-backed count, 40 of them inactive
                const double c1b = y.avail(11.5 * kGB, 1.1 * kGB, 67.0 * kGB, 0, 69.9 * kGB, P, false, 6.5 * kGB);
                check(std::fabs(c1b - 26.8 * kGB) < 1e7 && std::fabs(y.own_file - P) < 1e6 && std::fabs(y.own_queue - 40 * kGB) < 1e6,
                      "(n9f2) the pack unwired after it: the rise out (26.8 GB, not 12.6 by the whole pack nor 79.5)", c1b);
                y = OwnFileCache{};
                const double c2 = y.avail(11.5 * kGB, 1.1 * kGB, 27.0 * kGB, 0, 14.2 * kGB, P, false, 6.5 * kGB);
                check(c2 == arena_avail_own_out(11.5 * kGB, 1.1 * kGB, 27.0 * kGB, 0, 14.2 * kGB, P) && !y.last_wired,
                      "(n9g) the pack unwired (6.5 GB wired): the whole pack out as 20.6", c2);
                const double c3 = y.avail(11.5 * kGB, 1.1 * kGB, 27.0 * kGB, 0, 14.2 * kGB, P, false);
                check(c3 == c2, "(n9h) no wired count given: 20.6 as before", c3);
                y.start_wired = false;
                const double c4 = y.avail(11.5 * kGB, 1.1 * kGB, 27.0 * kGB, 0, 14.2 * kGB, P, false, 65.4 * kGB);
                check(c4 == c2 && y.file_base < 0, "(n9i) STRATA_METAL_SLOTS_OWN_WIRED=0: 20.6 even with the pack wired, no base", c4);
                y.start_wired = true;
                y.avail(11.5 * kGB, 1.1 * kGB, 27.0 * kGB, 0, 14.2 * kGB, P, true, 65.4 * kGB);   // a busy reading: the base
                const double c5 = y.avail(11.5 * kGB, 1.1 * kGB, 27.0 * kGB, 0, 14.2 * kGB, P, false, 65.4 * kGB);
                check(c5 == arena_avail(11.5 * kGB, 1.1 * kGB, 27.0 * kGB, 0, 14.2 * kGB) && !y.last_wired,
                      "(n9j) after a busy reading: the base rule (20.1), the wired count unused", c5);
                check(!arena_pack_wired(-1, P) && !arena_pack_wired(22 * kGB, P) && arena_pack_wired(78 * kGB, P) &&
                          !arena_pack_wired(78 * kGB, 0), "(n9k) wired: at least the pack's bytes (22 GB with the VM up: no)", 0);
            }
            z.avail(10 * kGB, 2 * kGB, 30 * kGB, 1 * kGB, 50 * kGB, W, true);   // the first busy reading: the base as before
            const double b5 = z.avail(10 * kGB, 2 * kGB, 30 * kGB, 1 * kGB, 50 * kGB, W, false);
            check(b5 == arena_avail(10 * kGB, 2 * kGB, 30 * kGB, 1 * kGB, 50 * kGB) && z.own_file == 0,
                  "(n9e) after the first busy reading: the base rule (20.1) as before", b5);
        }
        e.avail(10 * kGB, 2 * kGB, 30 * kGB, 1 * kGB, 15 * kGB, W, true);
        const double a1 = e.avail(10 * kGB, 2 * kGB, 30 * kGB, 1 * kGB, 12 * kGB, W, false);
        check(e.own_file == 0 && a1 == arena_avail(10 * kGB, 2 * kGB, 30 * kGB, 1 * kGB, 12 * kGB),
              "(n10) the file-backed count below the base (others' cache dropped): nothing taken out, the drop counts", a1);
        const double a2 = e.avail(10 * kGB, 2 * kGB, 90 * kGB, 1 * kGB, 70 * kGB, W, false);
        check(std::fabs(e.own_file - W) < 1e6 && std::fabs(a2 - (12 * kGB + (70 * kGB - W))) < 1e6,
              "(n11) a rise beyond the pack's bytes: the pack's 38.51 GB out, the rest counts", a2);
        OwnFileCache s;
        s.avail(10 * kGB, 2 * kGB, 30 * kGB, 1 * kGB, 15 * kGB, 0, true);
        const double a3 = s.avail(10 * kGB, 2 * kGB, 60 * kGB, 1 * kGB, 50 * kGB, 0, false);
        check(s.own_file == 0 && a3 == arena_avail(10 * kGB, 2 * kGB, 60 * kGB, 1 * kGB, 50 * kGB),
              "(n12) nothing wrapped (a streamed engine): nothing taken out", a3);
        // the inactive term too: others' inactive pages fewer than others' file pages (the inactive term binds), the
        // pack released into the inactive queue.  Taking it out of the file term alone would read 11 GB high
        OwnFileCache q;
        const double qb = q.avail(10 * kGB, 2 * kGB, 8 * kGB, 1 * kGB, 20 * kGB, W, true);
        const double qi = q.avail(10 * kGB, 2 * kGB, 8 * kGB + W, 1 * kGB, 20 * kGB + W, W, false);
        check(std::fabs(qi - qb) < 1e6 && std::fabs(qb - 21 * kGB) < 1e6,
              "(n13) released into the inactive queue, the inactive term binding: the busy reading (21 GB), not 32", qi);
        const double qa = q.avail(10 * kGB, 2 * kGB, 8 * kGB + 5 * kGB, 1 * kGB, 20 * kGB + W, W, false);
        check(std::fabs(qa - qb) < 1e6, "(n14) released mostly onto the active queue (5 GB inactive): still the busy reading", qa);
        const ElasticSettings st = ElasticSettings::from_env();
        check(st.own_file, "(n15) the default: STRATA_METAL_SLOTS_OWN_FILE on (0 reads arena_avail as before)", 0);
    }
    // (o) B3's move after a skipped park (20.2).  park_current returns true when it skipped the park as well (make_room,
    // the RAM admission or floor, bad_alloc): the copy into sequence 0 may go ahead only when it loses no newer
    // conversation - nothing was live, the live one is older than the slot's, another slot holds it, or the cache now
    // holds it (its best match all of it but at most the last token, the reuse rule)
    {
        ElasticSeq0 x;
        x.on = true;
        x.live = true;
        x.live_used = 200;         // a request's DONE after the slot's turn ended
        x.slot_idle_since = 100;
        x.cache_parks = true;      // what made it rank 3
        check(elastic_seq0_move_keeps_live(x, 1500, 1499) && elastic_seq0_move_keeps_live(x, 1500, 1500),
              "(o1) live newer, the park stored it (1499 or 1500 of 1500): the move goes ahead", 0);
        check(!elastic_seq0_move_keeps_live(x, 1500, 0), "(o2) live newer, the park skipped (nothing cached): no move, rank 4", 0);
        check(!elastic_seq0_move_keeps_live(x, 1500, 1200), "(o3) live newer, only an older shorter entry (1200): no move", 0);
        ElasticSeq0 y = x;
        y.live = false;
        check(elastic_seq0_move_keeps_live(y, 0, 0), "(o4) nothing live: the move loses nothing", 0);
        y = x;
        y.live_used = 50;
        check(elastic_seq0_move_keeps_live(y, 1500, 0), "(o5) the live one older than the slot's: the move goes ahead", 0);
        y = x;
        y.held_by_slot = true;
        check(elastic_seq0_move_keeps_live(y, 1500, 0), "(o6) another slot holds the live one: the move goes ahead", 0);
        y = x;
        y.on = false;
        check(!elastic_seq0_move_keeps_live(y, 1500, 1500), "(o7) STRATA_METAL_SLOTS_MOVE0=0: never", 0);
    }
    // #7849: a 32 GB M1 Max, Qwen4 UD-Q4_K_XL (24.7 GB of experts): 34.4 GB RAM, 26.8 GB working set, 6.58 GB held before the arena
    {
        ArenaMem m1{34.4 * kGB, 26.8 * kGB, 3.23 * kGB, 12.3 * kGB};
        m1.proc_footprint = 6.58 * kGB;
        ArenaMem was = m1;
        was.from_avail = true;
        check(std::fabs(arena_budget(was) - 4.8 * kGB) < 0.1 * kGB, "M1 Max 32 GB, the old plan from 12.3 GB available: 4.8 GB (the report's 4.84)", arena_budget(was));
        check(std::fabs(arena_budget(m1) - 19.2 * kGB) < 0.05 * kGB, "M1 Max 32 GB, the cap plan: 19.2 GB whatever the free memory was", arena_budget(m1));
        ArenaMem lo = m1;
        lo.available = 5.0 * kGB;
        check(std::fabs(arena_budget(lo) - 19.2 * kGB) < 0.05 * kGB, "M1 Max 32 GB, 5 GB available at the plan: still 19.2 GB", arena_budget(lo));
        // the fill: 1.6 GB steps of 19.2 GB; wrapping the chunks took 19.2 GB of the 22.06 GB macOS could give (2.86 GB left), nothing else changes
        std::vector<double> c2(12000, 1.6e6);   // 19.2 GB of experts
        const auto avail = [](double) { return 2.86 * kGB; };
        const size_t old_fill = arena_fill_plan(was, c2.data(), c2.size(), 1.6 * kGB, avail);   // (no add-back: the engine before the fix)
        check(old_fill == 0, "the old rule: the chunk buffers read as external pressure, nothing is filled", old_fill * 1.6e6);
        const size_t new_fill = arena_fill_plan(m1, c2.data(), c2.size(), 1.6 * kGB, avail, 19.2 * kGB);
        check(new_fill == c2.size(), "chunk buffers not counted as pressure: the whole 19.2 GB arena is filled", new_fill * 1.6e6);
        // another program takes 5 GB after 8 GB are filled: the fill stops before the free memory is gone
        const size_t ext = arena_fill_plan(m1, c2.data(), c2.size(), 1.6 * kGB,
                                           [](double f) { return 2.86 * kGB - (f >= 8.0 * kGB ? 5.0 * kGB : 0.0); }, 19.2 * kGB);
        check(ext < c2.size() && ext * 1.6e6 >= 8.0 * kGB && ext * 1.6e6 < 11.0 * kGB, "another program takes the memory meanwhile: the fill stops a step later", ext * 1.6e6);
    }
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
