// metal/tests/arena_budget_test.cpp - the SSD-streaming arena's size rule (src/engine/arena_budget.h), on the sizes of
// the Macs it was measured on.  No GPU: plain arithmetic.  Exit 0 = every check passed.
#include "../src/engine/arena_budget.h"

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
    check(std::fabs(arena_budget(m4) - (17.8 - 7.0 - 0.5) * kGB) < 1e6, "M4 32 GB: available - 7 - 0.5", arena_budget(m4));
    ArenaMem m16{17.2 * kGB, 11 * kGB, 3 * kGB, 9 * kGB};
    check(std::fabs(arena_keep(m16) - 7.0 * kGB) < 1e6, "a 16 GB Mac: the 7 GB floor", arena_keep(m16));
    // the overrides
    ArenaMem o = m4;
    o.keep_gb = 12.0;
    check(std::fabs(arena_budget(o) - (17.8 - 12.0 - 0.5) * kGB) < 1e6, "STRATA_METAL_KEEP_FREE_GB=12", arena_budget(o));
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
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
