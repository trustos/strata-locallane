// metal/src/engine/arena_budget.h - how big the SSD-streaming expert arena may be (stream.h), and how much the engine may
// hold resident in all, as plain arithmetic so it can be tested without a Mac (metal/tests/arena_budget_test.cpp).
//
// The arena is anonymous memory the GPU needs resident while a command buffer runs.  It must leave room for macOS and the
// desktop, and for the other big memory the engine itself uses while it runs:
//   keep      macOS and the desktop: max(7 GB, 15% of the RAM) - STRATA_METAL_KEEP_FREE_GB sets it.  The M5 Max
//             (128 GB) froze with an 89 GB arena and 7 GB kept beside a 50 GB n-gram table; with 15% it keeps 20.6 GB.
//             The 32 GB M4 (IQ3_XXS after a 6K prompt, 5 interleaved runs, memory_pressure every 3 s, vm_stat
//             swapouts): 7 GB kept + 2 GB reserve 5.93 tok/s (arena ~8.5 GB, least free 50%), 7 + 0.5 6.59 (~10 GB,
//             49%), 5 + 0.5 7.47 (~12 GB, 43%); no swap-out in any run.  But a 34-minute server soak with 5 GB kept
//             swapped out 93 MB while its 11.7 GB arena filled (none after): 7 GB again.
//   ple       the n-gram table: mapped whole in RAM (--ple-io ram) it is all of it; read row by row (the default,
//             F_NOCACHE: no file cache) only its bounded row cache, 1M rows of at most 192 bytes: 0.5 GB reserved.
//   GPU       the Metal working set less what is already allocated, less 1 GB.
//   footprint the engine's WHOLE anonymous footprint - arena + every Metal buffer + what the process holds beside them
//             (host memory) - stays under footprint_cap() (below): on a big Mac 60% of the RAM.  The 67% rule it replaces
//             counted only the Metal buffers (cx.allocated(), 7.5 GB) while the process held 11-15 GB, and 67% was too
//             much anyway (see kLeaveShare).
//   cache     host memory the engine does not hold yet but will (host_reserve): the conversation cache's budget,
//             --conversation-cache-mib (0 when it is off).  Every rule counts it as if it were held already: the
//             arena, the batch slots and the choice between a resident pack and streaming leave room for it.
// STRATA_METAL_ARENA_GB sets the arena outright (the engine says when that goes over the cap; it is the user's choice).
// The arena is placed just before it is filled, and the memory macOS can give is asked again then: when it has dropped
// (another program), the arena shrinks (arena_shrink).
// "Available" (arena_avail) counts free and purgeable pages and the file cache macOS drops without writing anything:
// inactive pages, but no more of them than there are file-backed pages.  Inactive anonymous memory (other programs')
// is left out: macOS frees it only by compressing or swapping it (the soak's 93 MB swapped out while an arena planned
// with every inactive page filled).  Free + purgeable alone is too little: at the engine's start the model file's own
// pages fill the cache (6.4 GB free + purgeable on the 32 GB M4 against 15 GB a minute later).  The arena is filled in
// steps (STRATA_METAL_ARENA_STEP_GB, default 1.5): before each step the free memory is asked again, and the fill stops -
// the rest of the arena's slots unused - when a step would take macOS below what it keeps (arena_grow).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace strata::metal_engine {

struct ArenaMem {
    double phys = 0;          // bytes of RAM
    double working_set = 0;   // the Metal device's recommended working set
    double allocated = 0;     // already allocated by the engine (Metal buffers)
    double available = 0;     // what macOS can give now without paging anything out (arena_avail)
    double ple_mapped = 0;    // the n-gram table's bytes when it is mapped whole in RAM, else 0
    double proc_footprint = 0;   // what the process holds right now, whatever it is (task_info phys_footprint); 0: unknown
    double filecache_min = 0;    // sysctl vm.vm_page_filecache_min in bytes: the file cache macOS keeps before it compresses (0: unknown)
    double keep_gb = -1;      // STRATA_METAL_KEEP_FREE_GB (< 0: unset)
    double arena_gb = -1;     // STRATA_METAL_ARENA_GB (< 0: unset)
    double leave_share = -1;  // STRATA_METAL_LEAVE_SHARE: the share of the RAM a big Mac leaves to macOS (< 0: kLeaveShare)
    double host_reserve = 0;  // host memory the engine will hold later: the conversation cache's budget (0: none)
    bool from_avail = false;  // STRATA_METAL_ARENA_FROM_AVAIL=1: a Mac under kBigMac plans from the free memory too (the old rule)
};

constexpr double kGB = 1e9;

// Why a cap at all.  macOS keeps a floor of file cache (vm.vm_page_filecache_min: 37.2 GB, 27% of the 128 GB M5 Max) and,
// when anonymous memory wants more than the rest, compresses the anonymous pages (then swaps) instead of dropping file
// cache below it.  The arena is anonymous and the GPU wires it only while a command buffer runs: while it is being filled,
// or idle, it is ordinary pageable memory.  Measured on the M5 Max (UD-Q6_K_XL streaming, memwatch every second):
//   the old build, a 100 GB arena (what it planned after a fresh boot): 19 GB of the arena compressed in 7 s, 29,000 pages
//     swapped out, pressure "warn" - the signature of the two panics (compressor at 3.9M pages, free memory 13 MB, the
//     engine 95.3 and 89.9 GiB resident, watchdogd starved for 92 s);
//   the old build, auto arena 69 GB, a 40 GB file write and a 16 GB program beside it: compressor 21k -> 4.07M pages in
//     10 s, swapouts +29,000, pressure warn (stopped by the watchdog);
//   footprint cap at 70% of the RAM (wired 94.5 GB), 40 GB file write: compressor 1.8M pages, swapouts +12,000, stopped;
//   35% left (89 GB): clear with the write alone (compressor 0.28M pages, 316 pages swapped), not with more beside it;
//   40% left (cap 82.5 GB, footprint 77 GB): 40 GB write + 16 GB program, swapouts 0, compressor 0.3M pages, decode and
//     prompt speed equal to the 80 GB arena's (51 tok/s story, 1,020 tok/s for 15K).
// And the arena is wired (mlock, stream.cpp) once it is filled: unwired it is pageable whenever the GPU is idle (the GPU's own wiring
// ends seconds after its last command buffer; a Metal residency set did not hold it either), and a 20 GB file written beside the
// idle engine took tens of GB of the arena into the compressor and froze the Mac (a third watchdog panic, in a control run of this
// work: wired 2.4 GB, file cache 50 GB, compressor 1.9M pages, 45M compressions).  Wired, the same write (full speed, 20 GB in 2.5 s)
// raised the compressor by 0.7M pages (the ~11 GB of the engine that is not arena), swapped out 408 pages and changed nothing else.
// A pack that stays RESIDENT is different: its bytes are clean file pages (macOS drops them, never compresses them) and they
// count as file cache, not against the floor.  UD-Q4_K_XL resident on the M5 Max (wired 91.7 GB, 67%), 40 GB write + 16 GB
// program beside it: swapouts 0, compressor 5,500 pages, 63 tok/s.  So two caps:
//   footprint_cap    anonymous memory (the streaming arena, Metal buffers, host memory): kLeaveShare = 40% of the RAM left
//                    on a big Mac (at least the file-cache floor + 12 GB)
//   resident_cap     a resident pack's mapped bytes: kResidentLeaveShare = 30% left (the old rule, measured as above)
constexpr double kLeaveShare = 0.40;
constexpr double kResidentLeaveShare = 0.30;
constexpr double kBigMac = 64.0 * kGB;
constexpr double kFileCacheHeadroom = 12.0 * kGB;   // beside the file-cache floor: macOS itself (~6 GB) and one more program

inline double arena_keep(const ArenaMem& m) {
    return m.keep_gb >= 0 ? m.keep_gb * kGB : std::max(7.0 * kGB, 0.15 * m.phys);
}

/// The most the engine may hold as anonymous memory, all counted (arena + Metal buffers + host memory).
inline double footprint_cap(const ArenaMem& m) {
    const double share = m.leave_share >= 0 ? m.leave_share : kLeaveShare;
    double leave = arena_keep(m);
    if (m.phys >= kBigMac) leave = std::max({leave, share * m.phys, m.filecache_min > 0 ? m.filecache_min + kFileCacheHeadroom : 0.0});
    return std::min(m.working_set, m.phys - leave);
}

/// The most a resident pack (its mapped bytes + the engine's buffers) may hold.
inline double resident_cap(const ArenaMem& m) {
    double leave = arena_keep(m);
    if (m.phys >= kBigMac) leave = std::max(leave, kResidentLeaveShare * m.phys);
    return std::min(m.working_set, m.phys - leave);
}

/// What the engine holds before the arena: the Metal buffers (alloc + wrap) or, when the process holds more, all of it
/// (host memory, mapped tables).
inline double footprint_base(const ArenaMem& m) { return std::max(m.allocated, m.proc_footprint); }

/// Bytes macOS can give without compressing or swapping: free + purgeable + the clean file cache (inactive and
/// speculative pages, at most the file-backed ones).
inline double arena_avail(double free_b, double purgeable_b, double inactive_b, double speculative_b, double file_b) {
    return free_b + purgeable_b + std::min(inactive_b + speculative_b, file_b);
}

/// 20.7: the pack still wired by the GPU (the wiring lasts a few seconds after the last command buffer, stream.cpp):
/// macOS's wired count is at least the pack's bytes.  Unwired, the Mac's wired count is a few GB (6.5 GB, 22 GB with the
/// VM up, 2026-10-19); wired with the pack, the pack's 55.7 GB more (65.4 GB): the two sides lie far apart.  The wired
/// pages are in neither the file-backed nor the inactive count, so the start's reading leaves them as they are: 20.6
/// took the whole pack out of a 14 GB file cache that held none of it (12.6 GB read where 24 GB were, 2026-10-19 10:57).
inline bool arena_pack_wired(double wired_b, double wrapped) { return wired_b >= 0 && wrapped > 0 && wired_b >= wrapped; }

/// Elastic slots' run-time reading (docs/METAL_ELASTIC_B_SPEC.md 20.1): arena_avail with the engine's own wrapped pack
/// taken out of the file cache at every reading.  A wrapped pack (--mmap-experts: the GGUF mapped and wrapped as one
/// Metal buffer, 38.51 GB with the MTP layer) is wired while the GPU uses it, so its pages sit in no paging queue and in
/// no term of arena_avail.  Some seconds after the last command buffer (1.2 s in a 2 GB probe, 6 s after a wave of
/// agents) Metal releases them: they go back onto the active and inactive queues as file-backed pages, and arena_avail
/// counts up to all of them as cache macOS could drop - 32 to 39 GB more "available" while the engine idles than while it
/// runs, for the same memory.  The engine holds those pages either way (dropping them means reading them from the SSD at
/// the next request), so they are never available to it.  macOS does not say which pages on its queues are the
/// engine's: at a reading taken with the GPU busy (a window committed just before it: the pack wired) the file-backed
/// count and the inactive + speculative count are kept as the base; at any other reading what each rose by since is the
/// engine's own - the file-backed rise at most the pack's bytes, the inactive rise at most the file-backed one - and it
/// comes out of both before arena_avail's min.  A busy reading is arena_avail's.  Before the first busy reading, or with
/// nothing wrapped (a streamed engine), nothing comes out.  Others' file cache that grows while the GPU idles is taken
/// for the engine's too (the reading errs low by it, at most the pack); others' that is dropped meanwhile still counts
/// until the next busy reading (the reading errs high by it).
struct OwnFileCache {
    double file_base = -1, queue_base = -1;   // the file-backed and inactive + speculative bytes at the last busy reading
    double own_file = 0, own_queue = 0;       // the last reading's: the engine's bytes taken out of each
    bool start_whole = true;                  // 20.6 (STRATA_METAL_SLOTS_OWN_START, default 1): before any busy reading
                                              // the whole pack comes out of the file-backed count (0: nothing, as 20.1)
    bool start_wired = true;                  // 20.7 (STRATA_METAL_SLOTS_OWN_WIRED, default 1): not while the GPU still
                                              // holds the pack wired (macOS's wired count at least the pack's bytes)
    bool last_wired = false;                  // the last reading's: the pack seen wired before any busy reading
    double avail(double free_b, double purgeable_b, double inactive_b, double speculative_b, double file_b, double wrapped,
                 bool busy, double wired_b = -1) {
        const double queue = inactive_b + speculative_b;
        // 20.7: before any busy reading, a reading with the pack still wired (the GPU's wiring of the last command buffer
        // lasts a few seconds, stream.cpp) is one: the pack in neither term, so it is the base, and the readings after it
        // take the rise as 20.1 (the pack unwired a few seconds later, its pages back in the file-backed count)
        last_wired = file_base < 0 && wrapped > 0 && start_whole && start_wired && arena_pack_wired(wired_b, wrapped);
        if (busy || last_wired) {
            file_base = file_b;
            queue_base = queue;
        }
        own_file = own_queue = 0;
        if (file_base < 0 && wrapped > 0 && start_whole) {
            own_file = std::min(wrapped, file_b);   // 20.6: before the first busy reading the GPU has not wired the pack:
            own_queue = std::min(queue, own_file);  // its resident pages are all file-backed, so all of it comes out of both
                                                    // terms (which queue they sit on is unknown: the reading errs low)
        } else if (file_base >= 0 && wrapped > 0) {
            own_file = std::clamp(file_b - file_base, 0.0, wrapped);
            own_queue = std::clamp(queue - queue_base, 0.0, own_file);
        }
        return free_b + purgeable_b + std::min(queue - own_queue, file_b - own_file);
    }
};

/// 20.6: the start's reading for elastic slots (init_slots, before any window): arena_avail with the wrapped pack's
/// bytes out of the file-backed count.  The GPU has not wired the pack yet, so its resident pages are all file-backed
/// (active or inactive); arena_avail counted up to all of them as cache macOS could drop (26 to 82 GB on the same Mac,
/// 2026-10-19, as the pack's pages sat active or inactive).  Which queue they sit on is unknown, so the pack comes out of
/// both terms: the reading errs low (by the pack's pages not resident or active), never high; the driver's first busy
/// reading (OwnFileCache) then gives the exact base, and slots are added at admission.
inline double arena_avail_own_out(double free_b, double purgeable_b, double inactive_b, double speculative_b, double file_b,
                                  double wrapped) {
    const double queue = inactive_b + speculative_b;
    return free_b + purgeable_b + std::min(queue - std::min(wrapped, queue), file_b - std::min(wrapped, file_b));
}

inline double arena_ple_reserve(const ArenaMem& m) { return m.ple_mapped > 0 ? m.ple_mapped : 0.5 * kGB; }

/// The arena's bytes (at least 1 GB: a smaller arena still runs, at a low hit rate).  The host reserve comes out of
/// every term, as if the process held it already (it is not taken from `available` yet either).
inline double arena_budget(const ArenaMem& m) {
    if (m.arena_gb >= 0) return m.arena_gb * kGB;
    const double gpu = m.working_set - footprint_base(m) - m.host_reserve - 1.0 * kGB;
    const double foot = footprint_cap(m) - footprint_base(m) - m.host_reserve - arena_ple_reserve(m);   // the whole footprint under the cap
    // A Mac under kBigMac plans from the footprint cap alone (#7849: 'available now' moves 4.8-14 GB run to run with the file cache of the
    // model's own pages, and a 32 GB M1 Max planned 4.84 GB of a 19.2 GB cap: decode 13.5 tok/s against 41.3 with every expert resident).  The
    // fill still checks the free memory before every step (arena_grow), and arena_shrink at the commit.  STRATA_METAL_ARENA_FROM_AVAIL=1 (from_avail)
    // brings the old rule back.  A big Mac keeps it: there the cap is far from what the RAM can give.  (LocalLane: the host reserve, the
    // conversation cache's budget, comes out of every term as before.)
    const bool use_ram = m.phys >= kBigMac || m.from_avail;
    const double ram = m.available - arena_keep(m) - arena_ple_reserve(m) - m.host_reserve;
    return std::max(1.0 * kGB, std::min(std::min(gpu, use_ram ? ram : gpu), foot));
}

/// The plan as numbers, for the log line and the tests: what the engine will hold with `arena` bytes of arena.
struct FootprintPlan {
    double arena = 0, base = 0, ple = 0, reserve = 0, total = 0, cap = 0;
    bool over() const { return total > cap + 1e6; }
};
inline FootprintPlan footprint_plan(const ArenaMem& m, double arena) {
    FootprintPlan p;
    p.arena = arena;
    p.base = footprint_base(m);
    p.ple = arena_ple_reserve(m);
    p.reserve = m.host_reserve;
    p.total = p.arena + p.base + p.ple + p.reserve;
    p.cap = footprint_cap(m);
    return p;
}

/// A pack that stays resident (no SSD streaming) holds its mapped bytes plus `overhead` (the prompt buffers, KV, the draft
/// layer, ..., and the host reserve): does that fit under the resident cap?  (stream.cpp: ExpertStream::wanted)
inline bool resident_fits(double phys, double working_set, double model_bytes, double overhead) {
    ArenaMem m;
    m.phys = phys;
    m.working_set = working_set;
    return model_bytes + overhead <= resident_cap(m);
}

/// EN2 (Metal batch slots, window_batch.inc): how many of `want` slot sequences of `per` bytes fit beside what the
/// engine holds now.  `wrapped`: the bytes of the mapped packs the window wraps (W_, Wm_; 0 when the model streams).
/// Wrapped: the Metal buffers (pack included) + the slots + the n-gram reserve + 1 GB under resident_cap, AND the
/// anonymous part (the process footprint, or the buffers less the pack when that is more) + the same under
/// footprint_cap.  Streamed: footprint_base + the slots + the n-gram reserve + the least arena worth running (2 GB,
/// where stream_arena warns of a low hit rate) + 1 GB under footprint_cap.
/// And in both, the memory macOS can give now (`available`, arena_avail: another program's memory - a second engine
/// beside this one - is not in it): the slots + the n-gram reserve (+ the 2 GB arena floor streamed) + 1 GB <=
/// available - keep (arena_keep), the arena's own RAM term (arena_budget).  The caps are shares of the RAM and never
/// see what other programs hold; without this term a wrapped engine beside a co-resident one gets slots macOS can
/// only give by compressing or swapping.  available <= 0 (no reading) skips the term.
/// The host reserve (the conversation cache's budget) is added to every sum, the RAM term's included.
struct SlotFit {
    int n = 0;                                    // slot sequences that fit (0..want)
    double per = 0, ple = 0, margin = 0, arena_min = 0, reserve = 0;
    double res_base = 0, res_cap = 0;             // wrapped only
    double foot_base = 0, foot_cap = 0;
    double avail = 0, keep = 0;                   // the RAM term (avail 0: not read, not applied)
};
inline SlotFit slots_fit(const ArenaMem& m, bool streamed, double wrapped, double per, int want) {
    SlotFit f;
    f.per = per;
    f.ple = arena_ple_reserve(m);
    f.margin = 1.0 * kGB;
    f.reserve = m.host_reserve;
    f.foot_cap = footprint_cap(m);
    f.avail = m.available > 0 ? m.available : 0.0;
    f.keep = arena_keep(m);
    if (streamed) {
        f.arena_min = 2.0 * kGB;
        f.foot_base = footprint_base(m);
    } else {
        f.res_base = m.allocated;
        f.res_cap = resident_cap(m);
        f.foot_base = std::max(m.proc_footprint, m.allocated - wrapped);
    }
    for (int n = std::max(want, 0); n >= 0; --n) {
        // The host reserve is in `add`, so each of the three terms counts it once.  In the RAM term it belongs on the
        // needed side, not taken off `available`: init_slots reads memory before the conversation cache holds
        // anything (the cache fills as conversations park, after startup), so the reading does not contain it.  This is
        // arena_budget's RAM term too: available - keep - n-gram - reserve, the reserve counted once.
        const double add = n * per + f.ple + f.margin + f.reserve;
        if (f.foot_base + add + f.arena_min <= f.foot_cap && (streamed || f.res_base + add <= f.res_cap) &&
            (f.avail <= 0 || add + f.arena_min <= f.avail - f.keep)) { f.n = n; break; }
    }
    return f;
}

/// What the slot rule's terms leave beside `n` slots, the conversation cache not counted: the least of
///   RAM        available - keep - (n x per + n-gram + margin [+ 2 GB arena streamed])     (when there is a reading)
///   anonymous  footprint_cap - (foot_base + n x per + n-gram + margin [+ 2 GB arena streamed])
///   resident   resident_cap - (res_base + n x per + n-gram + margin)                         (wrapped only)
/// A cache of exactly this many bytes passes slots_fit's test for n (every term is "<="). `bind`: the least term,
/// 0 RAM, 1 anonymous, 2 resident.
inline double slot_room(const SlotFit& f, bool streamed, int n, int* bind = nullptr) {
    const double add = n * f.per + f.ple + f.margin;
    double room = f.foot_cap - (f.foot_base + add + f.arena_min);
    int b = 1;
    if (!streamed && f.res_cap - (f.res_base + add) < room) { room = f.res_cap - (f.res_base + add); b = 2; }
    if (f.avail > 0 && (f.avail - f.keep) - (add + f.arena_min) < room) { room = (f.avail - f.keep) - (add + f.arena_min); b = 0; }
    if (bind) *bind = b;
    return room;
}

/// A2 (STRATA_METAL_CC_YIELD=1; window_batch.inc init_slots): at start the conversation cache gives way to the slots.
/// The slots are decided by slots_fit with the cache's reserve at `floor` (at most its budget, m.host_reserve); the
/// cache then gets what the three terms leave beside the slots made (none when fewer than 2 fit, `want` when forced),
/// at least the floor and at most its budget.  A floor at or over the budget is slots_fit itself: its n, the whole
/// budget.  With no cache (budget 0) the cache gets 0 and n is slots_fit's.
struct SlotCacheFit {
    SlotFit f;            // the slot rule with the cache at the floor (f.reserve == floor)
    int made = 0;         // the slots init_slots makes: f.n, 0 when f.n < 2, want when forced
    double budget = 0;    // the cache's budget asked (m.host_reserve)
    double floor = 0;     // the floor used: min(floor asked, budget)
    double room = 0;      // what the least term leaves beside the `made` slots (slot_room; before the clamp)
    int bind = 0;         // that term: 0 RAM, 1 anonymous, 2 resident
    double cache = 0;     // the cache's budget given: room clamped to [floor, budget]
};
inline SlotCacheFit slots_fit_cc(const ArenaMem& m, bool streamed, double wrapped, double per, int want, double floor,
                                 bool forced = false) {
    SlotCacheFit r;
    r.budget = m.host_reserve > 0 ? m.host_reserve : 0.0;
    r.floor = std::min(std::max(floor, 0.0), r.budget);
    ArenaMem at = m;
    at.host_reserve = r.floor;
    r.f = slots_fit(at, streamed, wrapped, per, want);
    r.made = forced ? std::max(want, 0) : (r.f.n < 2 ? 0 : r.f.n);
    r.room = slot_room(r.f, streamed, r.made, &r.bind);
    r.cache = std::min(r.budget, std::max(r.floor, r.room));
    return r;
}

/// The int8 path's copies (STRATA_METAL_MX8; window_batch.inc init_slots) come after the slots: they never cost a
/// slot.  `room` is what the slot rule's terms leave beside the slots made (slot_room, the cache not counted); the
/// copies get what is left of it beside the cache's floor, each copy whole, in the order given, one that does not fit
/// skipped; the cache then gets the rest of the room, clamped to [floor, budget].  Without A2 the cache is fixed:
/// floor == budget == the cache's budget, and the copies get the room beside the whole of it.
struct Mx8Fit {
    std::vector<int> picked;   // indices into `sizes`, in order
    double bytes = 0;          // their sum
    double cache = 0;          // the cache's budget once they are in
};
inline Mx8Fit mx8_fit(double room, double floor, double budget, const std::vector<double>& sizes) {
    Mx8Fit r;
    double left = room - floor;
    for (int i = 0; i < (int) sizes.size(); ++i)
        if (sizes[i] <= left) { r.picked.push_back(i); r.bytes += sizes[i]; left -= sizes[i]; }
    r.cache = std::min(budget, std::max(floor, room - r.bytes));
    return r;
}

/// Elastic slots, step B (STRATA_METAL_SLOTS_ELASTIC=1; docs/METAL_ELASTIC_B_SPEC.md 5 and 6): the run-time ledger.
/// A2's start rule turned around.  At start nothing is held yet, so every term adds what will be held.  While the
/// engine runs, one reading (mem_reading with allocated := the live Metal bytes) already contains everything held -
/// the slots present, the conversation cache's bytes, the row cache, the arena - so only what was promised and not
/// taken yet is added on top: the cache's unfilled budget U = max(0, B - Hc), and the K/V pages present slots have not
/// touched (Us).  m.host_reserve (A2's budget, which mem_reading folds in) is not read: counting it would count U twice.
///   free_ram  = A - K - P - M - Us - Vc                    (only with a reading, A > 0; Vc = cc_volatile, CCP: the
///   free_anon = footprint_cap - (base + P + M + Us + Vc)    parked bytes that are volatile now - the reading counts
///                                                           them free and outside the footprint, Hc still holds them)
///                                                           base = wrapped ? max(F, L - W) : max(L, F)
///   free_res  = resident_cap - (L + P + M)                 (wrapped only; L counts every slot in full)
///   free      = the least (bind: which)        slack = free - U        room = free - max(0, Fl - Hc) [+ evictable]
///   addable   = level >= WARN or a refusal back-off ? 0 : clamp(floor((room - add_hyst) / per), 0, absent)
/// Pressure, in order (each only when the one before did not clear it): 1 withdraw the unfilled budget (free and
/// reversible); 2 (B4, cc_mmap) evict parked bytes down to the floor; 3 retire one idle slot per tick; at CRITICAL,
/// once no idle slot is left, the floor goes too (down to the pinned bytes); 4 nothing left: admissions stop.  Steps 2
/// and 3 need the gate (ElasticGate): a deficit (slack after the withdraw < -retire_hyst) on two readings at least
/// 1 s apart, or the level at WARN or above on one.
struct ElasticIn {
    ArenaMem m;              // the reading: phys, working_set, available, proc_footprint, filecache_min, keep_gb (the
                             // sim file's keep when set), leave_share, ple_mapped (allocated and host_reserve unused)
    double live = 0;         // L: the live Metal bytes (mtl::Context::live)
    double wrapped = 0;      // W: the wrapped packs' bytes (0 streamed)
    bool streamed = false;
    double per = 0;          // one slot's bytes (seq_bytes_at)
    double full = 0;         // F (R-AUTO A3.1): the bytes a full conversation's slot takes; 0: holdable = present + addable
    double slots_bytes = 0;  // the bytes the present slots hold now, each counted up to F (a seed grows to F under its
                             // conversation; a slot past F holds one conversation)
    int present = 0;         // slots present
    int range = 0;           // the table's size: the cap (at most 8)
    int idle = 0;            // present slots that may be retired now (idle, not protected: the driver's count)
    double us = 0;           // Us: K/V promised to present slots and not touched yet (elastic_untouched)
    double cc_budget = 0;    // B: the conversation cache's budget now (0: no cache)
    double cc_held = 0;      // Hc: the bytes it holds (ConversationCache::bytes)
    double cc_pinned = 0;    // of those, the bytes no eviction frees (pinned shared prefixes)
    double cc_volatile = 0;  // CCP (STRATA_METAL_CC_PURGE): of Hc, the parked bytes volatile now: the reading counts them free and outside the footprint, so both free terms subtract them again
    double cc_floor = 0;     // Fl: A2's floor (STRATA_METAL_CC_FLOOR_MIB, at most Cmax)
    double cc_max = 0;       // Cmax: --conversation-cache-mib asked
    bool cc_mmap = false;    // B4 (STRATA_METAL_CC_MMAP): an eviction gives memory back to macOS
    int level = 1;           // macOS's memory pressure: 1 normal, 2 warn, 4 critical
    bool backoff = false;    // Metal refused a slot's memory within the back-off: addable 0
    double add_hyst = 1.0 * kGB, retire_hyst = 1.0 * kGB;
    bool own_out = false;    // 20.1 (the driver: STRATA_METAL_SLOTS_OWN_FILE): the reading takes the wrapped pack's own
                             // pages out of the file cache (OwnFileCache; the window's slot_room)
    bool gpu_busy = false;   // 20.1 (the driver): a window committed just before the reading (the pack wired): the base
    double file = 0, own = 0;   // 20.1, logged (the window's): the file-backed bytes; the engine's taken out of them
};

struct ElasticPlan {
    // the ledger
    double free_ram = 0, free_anon = 0, free_res = 0;   // the terms (+inf when not applied)
    double free = 0;          // the least term
    int bind = 0;             // which: 0 RAM, 1 anonymous, 2 resident
    double unfilled = 0;      // U
    double slack = 0;         // free - U (>= 0: everything held and promised fits)
    double room = 0;          // what slots may take
    int addable = 0;          // slots an admission may add now
    int holdable = 0;         // conversations of F bytes the slots can hold at once (R-AUTO A3.1; /health's "holdable")
    // pressure (6.2)
    double budget_to = 0;     // step 1: the cache's budget after the withdraw (= B when nothing is withdrawn)
    bool withdraw = false;    // budget_to < B
    double slack_w = 0;       // the slack after the withdraw
    bool deficit = false;     // slack_w < -retire_hyst (ElasticGate)
    bool warn = false;        // level >= WARN (opens the gate on one reading)
    bool normal = false;      // slack >= 0 and level NORMAL
    // what to do when the gate is open, in this order
    double evict = 0;         // step 2 (cc_mmap only): parked bytes to evict, oldest unpinned first, never below the floor
    int retire = 0;           // step 3: idle slots to retire at this tick (0 or 1)
    int retire_need = 0;      // the idle slots the deficit (or WARN: every idle one) asks for in all, one per tick
    double evict_floor = 0;   // CRITICAL with no idle slot left (cc_mmap only): bytes below the floor, down to the pinned
    double slack_end = 0;     // the slack once all of the above is done (retire_need slots retired)
    bool nothing_left = false;   // step 4: the pressure stays with no idle slot: admissions stop
    // growth (5.4)
    double grow_to = 0;       // T, in [Fl, Cmax]: the budget the cache may grow back to (B4; after CC_GROW_S of room)
};

/// Bytes of a slot's state (cleared at an add: GDN states, both conv histories, tails, dead keys, the PLE history)
/// and of one K/V cell over the 12 QSA layers (keys, values, their scales, a quarter of a pooled row).
constexpr double kSlotStateBytes = 122505216.0, kSlotCellBytes = 14208.0;
/// Us's term for one present slot: what it was promised (per) less what it has touched (its state and its cells up to
/// the highest written).  0 for a slot cleared or touched at its add.
inline double elastic_untouched(double per, double cells_touched) {
    return std::max(0.0, per - (kSlotStateBytes + kSlotCellBytes * std::max(0.0, cells_touched)));
}

inline ElasticPlan elastic_plan(const ElasticIn& in) {
    ElasticPlan p;
    const ArenaMem& m = in.m;
    const double inf = 1e300;
    const double P = arena_ple_reserve(m), M = 1.0 * kGB, K = arena_keep(m);
    p.free_ram = m.available > 0 ? m.available - K - P - M - in.us - in.cc_volatile : inf;
    const double base = in.streamed ? std::max(in.live, m.proc_footprint) : std::max(m.proc_footprint, in.live - in.wrapped);
    p.free_anon = footprint_cap(m) - (base + P + M + in.us + in.cc_volatile);
    p.free_res = in.streamed ? inf : resident_cap(m) - (in.live + P + M);
    p.free = p.free_anon;
    p.bind = 1;
    if (p.free_res < p.free) { p.free = p.free_res; p.bind = 2; }
    if (p.free_ram < p.free) { p.free = p.free_ram; p.bind = 0; }
    const double B = std::max(0.0, in.cc_budget), Hc = std::max(0.0, in.cc_held), Cmax = std::max(in.cc_max, B);
    const double Fl = std::min(std::max(in.cc_floor, 0.0), Cmax);
    const double Fp = in.level >= 4 ? 0.0 : Fl;                    // the floor the withdraw keeps (0 at CRITICAL)
    const double keep = std::max(Fl, std::max(0.0, in.cc_pinned));  // what eviction never goes below (steps 2, add)
    const int absent = std::max(0, in.range - in.present);
    p.unfilled = std::max(0.0, B - Hc);
    p.warn = in.level >= 2;
    // CCP: at NORMAL the cache's own volatile parked bytes are room for its own budget.  macOS empties a volatile
    // block when it needs the memory, so the budget must not be cut by the bytes the cache itself holds.  The fault,
    // 2026-11-12 (the fan-out replay on the purge arm): the tick withdrew the budget 107 times at free 12-15 GB with
    // nothing evicted yet, each later park then evicted the oldest to fit (83 conversations), and every one was
    // re-prefilled - 2.98M read tokens, +26 min of wall; the file arm withdrew none and evicted none.  The file
    // mapping has this parity already: its parked bytes sit in the file cache the free reading counts as room.
    // Under WARN the assumption has failed (macOS is paging or swapping): the raw free stands, and steps 2-4 evict
    // and retire as before.
    const double free_cc = (!p.warn && in.cc_volatile > 0) ? p.free + std::min(in.cc_volatile, Hc) : p.free;
    p.slack = free_cc - p.unfilled;
    p.room = p.free - std::max(0.0, Fl - Hc) + (in.cc_mmap ? std::max(0.0, Hc - keep) : 0.0);
    if (!p.warn && !in.backoff && in.per > 0 && absent > 0) {
        const double k = std::floor((p.room - in.add_hyst) / in.per);
        p.addable = k <= 0 ? 0 : (int) std::min<double>(k, absent);
    }
    // holdable (R-AUTO A3.1): how many conversations of F bytes the slots can hold at once - the room less the add
    // hysteresis plus what the present slots hold already, in units of F, 0..range; 0 at WARN or in a back-off.  addable
    // counts every present slot as full: 2026-10-23 (T1, the VM up) 3 seeds of 0.24 GB and 3.17 GB of room said 5 where
    // the memory held 2.  Without F: present + addable, the count the gateway used before.
    if (in.full > 0) {
        const double k = p.warn || in.backoff ? 0.0 : std::floor((p.room - in.add_hyst + std::max(0.0, in.slots_bytes)) / in.full);
        p.holdable = k <= 0 ? 0 : (int) std::min<double>(k, std::max(0, in.range));
    } else {
        p.holdable = std::min(std::max(0, in.range), std::max(0, in.present) + p.addable);
    }
    // 1. withdraw: the unfilled budget cut to what is free (nothing evicted, no memory moves); free_cc: at NORMAL the
    // cache's volatile bytes are room for its own budget (above), so a purge cache is withdrawn only on a real shortage
    p.budget_to = B;
    if (p.slack < 0 && B > 0) p.budget_to = std::min(B, std::max(Fp, Hc + std::max(0.0, free_cc)));
    p.withdraw = p.budget_to < B;
    p.slack_w = free_cc - std::max(0.0, p.budget_to - Hc);
    p.deficit = p.slack_w < -in.retire_hyst;
    p.normal = p.slack >= 0 && in.level <= 1;
    double s = p.slack_w, held = Hc;
    // 2. evict (B4): parked conversations above the floor, the oldest unpinned first
    if (in.cc_mmap && (p.deficit || p.warn) && s < 0) {
        p.evict = std::min(std::max(0.0, held - keep), -s);
        held -= p.evict;
        s += p.evict;
    }
    // 3. retire idle slots, one per tick
    if ((s < -in.retire_hyst || p.warn) && in.idle > 0 && in.per > 0) {
        p.retire_need = p.warn ? in.idle : std::min(in.idle, (int) std::ceil((-s - in.retire_hyst) / in.per));
        p.retire = 1;
    }
    double s_end = s + p.retire_need * in.per;
    // CRITICAL, once no idle slot is left: the floor too, down to the pinned bytes
    if (in.level >= 4 && in.cc_mmap && in.idle == 0 && s < 0) {
        p.evict_floor = std::min(std::max(0.0, held - std::max(0.0, in.cc_pinned)), -s);
        held -= p.evict_floor;
        s += p.evict_floor;
        s_end = s;
    }
    p.slack_end = s_end;
    // 4. nothing left: the pressure stays and every remaining slot is running
    p.nothing_left = (s < -in.retire_hyst || p.warn) && in.idle == 0;
    // growth target: the cache grows only into memory beyond what every absent slot would need
    p.grow_to = std::min(Cmax, std::max(Fl, Hc + std::max(0.0, p.free - absent * in.per - in.add_hyst)));
    return p;
}

/// What one add does to the cache (5.3): the slot takes `per`; the cache keeps at most what is left free,
/// B' = Hc + max(max(0, Fl - Hc), min(U, free - per)).  With cc_mmap and free < per + add_hyst, parked bytes are evicted
/// first (oldest first, never below the floor).
struct ElasticAdd {
    double evict = 0;       // parked bytes to evict before the add (cc_mmap only)
    double budget_to = 0;   // the cache's budget after the add
};
inline ElasticAdd elastic_add(const ElasticIn& in, const ElasticPlan& p) {
    ElasticAdd a;
    const double B = std::max(0.0, in.cc_budget), Cmax = std::max(in.cc_max, B);
    const double Fl = std::min(std::max(in.cc_floor, 0.0), Cmax), keep = std::max(Fl, std::max(0.0, in.cc_pinned));
    double held = std::max(0.0, in.cc_held), free = p.free;
    if (in.cc_mmap && free < in.per + in.add_hyst) {
        a.evict = std::min(std::max(0.0, held - keep), in.per + in.add_hyst - free);
        held -= a.evict;
        free += a.evict;
    }
    const double U = std::max(0.0, B - held);
    a.budget_to = B > 0 ? std::min(B, held + std::max(std::max(0.0, Fl - held), std::min(U, free - in.per))) : 0.0;
    return a;
}

/// The gate for eviction and retirement: a deficit on two readings at least 1 s apart (a deficit is ElasticPlan::deficit;
/// a reading without one resets the count), or the level at WARN or above on one reading.
struct ElasticGate {
    double first = -1;   // the time (s) of the first reading of the current run of deficit readings; < 0: none
    bool feed(const ElasticPlan& p, double t_s) {
        if (p.warn) return true;
        if (!p.deficit) { first = -1; return false; }
        if (first < 0) { first = t_s; return false; }
        return t_s - first >= 1.0;
    }
};

/// Just before the arena is filled: the bytes it may still have when macOS can now give `available_now` (it shrinks,
/// never grows; the explicit STRATA_METAL_ARENA_GB is kept as it is).
inline double arena_shrink(const ArenaMem& m, double planned, double available_now) {
    if (m.arena_gb >= 0) return planned;
    ArenaMem now = m;
    now.available = available_now;
    return std::min(planned, arena_budget(now));
}

/// The stepped fill: may the next `step` bytes of the arena be filled while macOS has `available_now` free + purgeable?
/// (the explicit STRATA_METAL_ARENA_GB always fills; the host reserve stays free for the cache that will take it)
/// unfilled = the bytes of the arena's own chunk buffers the fill has not reached.  Wrapping a chunk (up to 8 GB) takes its pages from macOS
/// at once or as the GPU first touches it, so available_now has dropped by up to the whole chunk before a byte of it is filled; that is the
/// arena's memory, not another program's, and it is added back (#7849: the fill stopped 8 GB short of its plan, 4.84 GB of a 19.2 GB arena).
/// A Mac under kBigMac also keeps only a floor free (the cap already leaves keep of the RAM to macOS); the free memory before the step must
/// stay above 1 GB (below it macOS compresses).
inline bool arena_grow(const ArenaMem& m, double available_now, double step, double unfilled = 0) {
    if (m.arena_gb >= 0) return true;
    if (m.phys >= kBigMac || m.from_avail)
        return available_now + unfilled - step >= arena_keep(m) + arena_ple_reserve(m) + m.host_reserve;
    const double floor = std::max(2.0 * kGB, 0.0625 * m.phys) + arena_ple_reserve(m) + m.host_reserve;
    return available_now + unfilled - step >= floor && available_now >= 1.0 * kGB;
}

/// The fill as a plan, for the test: the pairs' bytes in rank order, steps of `step` bytes, `avail(filled)` the free
/// memory once `filled` bytes are in.  Returns how many pairs are filled.
template <class Avail>
inline size_t arena_fill_plan(const ArenaMem& m, const double* cost, size_t n, double step, Avail avail, double reserved = 0) {
    size_t i = 0;
    double filled = 0;
    while (i < n) {
        double s = 0;
        size_t j = i;
        while (j < n && (s < step || j == i)) s += cost[j++];
        if (!arena_grow(m, avail(filled), s, std::max(0.0, reserved - filled))) break;
        filled += s;
        i = j;
    }
    return i;
}

}  // namespace strata::metal_engine
