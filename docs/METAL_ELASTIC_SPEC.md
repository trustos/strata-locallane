# Elastic batch slots on Metal: design (how many agents run at once follows what memory allows)

Branch `mb-elastic`, from `mb-read` at `cbd91a4` (R1 and R2a on top of the daily engine `67ce601`). Every line number
below was read at `cbd91a4`. This is research and design only: no code changes on this branch yet, and no measurement
was run for it (section 1.5 says why none was needed).

The ask (2026-10-16): "the queue with agents should be dynamic to whats available and whats possible at a time", and
"we should be able to dynamically pick with every agents schedule - and it should not be just 0 2 4 8 or 14 but
anything that's possible. the others I imagine could queue one at a time."

Rules this design follows:
- **AGENTS.md.** CUDA and HIP stay byte-identical: every change under `src/` and `include/` sits inside
  `#if defined(STRATA_GPU_METAL)`, checked with
  `diff <(git show 67ce601:F | unifdef -USTRATA_GPU_METAL) <(unifdef -USTRATA_GPU_METAL F)`. Everything else goes in
  `metal/`, `serve/` or `docs/`.
- **Opt-in.** Each new behaviour has its own switch. Without the switches the engine does what `cbd91a4` does.
- **No running conversation is ever cut.** Only an idle slot is retired, and only a parked conversation is evicted.

---

## Summary

**The six questions, one answer each:**

1. **Slot count.** Slots are made once at start (`init_slots`, `window_batch.inc:81`) and never freed. Nothing in the
   GPU path stops the count from changing between windows: every command buffer is waited on (`mtl_rt.mm:240`), and
   batch dispatches bind a slot's buffers through per-window copies (`rb_`). So a slot can be added when memory frees
   and an idle one retired, without touching a running one. Adding one 131K-cell slot costs 82 ms on the main thread
   (328 ms for 4, 661 ms for 8 in today's log). That is 24 GB/s, the rate of the `memset` in `mtl::Context::alloc`.
2. **Sizing.** 94% of a slot is K/V that grows with its cells: 14,208 B per cell plus 122 MB fixed. The kernels use
   `max_cells` only as the stride of shared scratch. So a slot can be sized to its conversation and grown in steps by a
   copy between windows. That is 0.47 to 1.05 GB at 24K to 64K cells, against 1.987 GB today. Metal 4 sparse buffers
   could avoid the copy; that is unprobed.
3. **The conversation cache.** Its budget (16 GiB) is reserved in full, ahead of the slots, in every rule. That reserve
   is what gave "0 of 8" once the VM ran. The cache can become the elastic buffer: a budget that can be lowered, LRU
   eviction, and the rule counting what the cache holds rather than its budget. One condition: freed 16 MiB malloc
   segments do not go back to macOS (measured in the CC review), so the segments must be mmap'd.
4. **Memory signals.** Read today:
   - `hw.memsize`;
   - `recommendedMaxWorkingSetSize`;
   - the engine's own buffer tally (never lowered by a free);
   - `phys_footprint`;
   - `host_statistics64` page counts;
   - `vm.vm_page_filecache_min`.

   `os_proc_available_memory` is iOS-only (`API_UNAVAILABLE(macos)`). The dispatch memory-pressure source and
   `kern.memorystatus_vm_pressure_level` exist on macOS, and nothing reads them yet. The "keep 20.6 GB" is
   `arena_keep` = max(7 GB, 15% of the RAM). The 15% comes from the M5 Max freeze.
5. **Past 8 rows.** 8 is a hard limit in the code:
   - `MAXT = 8` sizes every scratch buffer;
   - `gemv` specializes 1 to 8 tokens;
   - `gr` has `[8]` arrays;
   - the MoE plan has 128 entries (12 rows at most).

   The measured rates fit S / (4.67 + 4.75·S ms). That predicts 195 tok/s at 12 rows and 198 at 16, against 187.5 at
   8 (+4%, +6%). Not worth the kernel work; agents past 8 should queue.
6. **Admission today.** The gateway has no queue. It sends every agent local (LOCAL 8, BUDGET 0), and the waiting
   happens inside Strata's server, in no fixed order. `/metrics` already shows the slots; `/health` does not.

**Ranked options** (section 2 has each one in full):

| # | Option | Effort | Risk | Gain |
|---|---|---|---|---|
| A0 | Config: `parallel 8` with a 4 GiB cache | minutes, the user's approval | low (more cache misses in big waves) | 8 slots when memory is free, 4 to 6 with the VM; 4 always today |
| A2 | At start, the cache gives way to the slots (down to a floor) | 1 day | low | 5 to 7 slots with the VM and the full 16 GiB cache when free |
| D1 | Strata server: FIFO for the waiting requests, and the slots in `/health` | 0.5–1 day | low | the rest wait in arrival order, visibly |
| B | Slots added at admission and retired when idle under memory pressure; the cache shrinks first | 4–6 days | medium | the count follows memory while the engine runs |
| C1 | Slots sized to their conversation, grown in 8K-cell steps | 3–5 days on B | medium | 8 slots in 4.7–8.4 GB instead of 15.9 |
| D2 | Gateway admits by the engine's live room, FIFO; LOCAL_FANOUT_LOCAL=auto | 1–2 days on B | low | order and lane choice from the real room |
| C2 | C1 without the copy: Metal 4 placement sparse buffers | 1-day probe, then 3–4 days | unknown | same as C1, no copy |
| — | More than 8 rows; a page-table K/V in the kernels | weeks | high | +4–8% (rows); nothing over C1 (page table) |

**Soonest:**
- A0 today, if the user approves the config (the live engine keeps the 4-slot config until then).
- Then A2 and D1, about 2 days. That gives any count from 2 to 8 at every engine start, the cache giving way to the
  slots, and the rest waiting in arrival order.
- The gateway already stops the engine after LOCAL_ENGINE_IDLE_MIN idle minutes and starts it on demand, so every
  wave after a pause gets a fresh fit.

**The proper end state** is B + C1 + the elastic cache + D2:
- One memory ledger in the engine: running slots and their next growth step first, then idle slot caches, then parked
  conversations.
- A slot is made at admission, sized to its conversation, and grown as it goes.
- When macOS needs memory, idle slots retire and the cache shrinks.
- The engine reports its live room. The gateway admits by it and queues the rest in arrival order.
- Up to 8 rows per window, any number.

**First step:** A2 (with A0 meanwhile, if approved). Its test runs in under 10 minutes: `arena_budget_test` cases, then
one engine start through `tests/engine-pause.sh` with `STRATA_METAL_KEEP_FREE_GB=42.6` standing in for the VM.

---

## 1. What the code does today

### 1.1 Slot windows: allocated once, any count from 2 to 8 (question 1)

**How they are made.** `Window::init_slots` (`window_batch.inc:81-218`) runs once: `slots_asked_` refuses a second
call.
- It first makes the prompt buffers at the full chunk (4.28 GB, so they are counted).
- It reads memory (`mem_reading`, `window.cpp:1326`) and asks `slots_fit` (`arena_budget.h:169`) for the most
  slots, at most `want`, that pass three terms. Each term counts the conversation cache's whole budget (`host_reserve`):
  - resident: allocated + n·per + n-gram 0.5 + margin 1 + reserve ≤ `resident_cap`;
  - anonymous: footprint + the same ≤ `footprint_cap`;
  - RAM: n·per + 0.5 + 1 + reserve ≤ available − keep.
- The loop counts down from `want` (`arena_budget.h:186`), so **any count from 2 to 8 already comes out of the rule.**
  Fewer than 2 allocates nothing and turns `--batch` off.
- `want` is `min(--batch, MAXT)`. The driver caps `--batch` at `kVerifyMaxT` = 8 (`generate.cpp:4528-4537`). The
  server passes `"parallel": N` as `--batch N` for any N from 2 to 8 (`server.py:2706`).

So "0, 2, 4, 8" were config choices, not engine limits. The count is fixed for the engine's life, because nothing calls
the rule again.

**Why a runtime change is possible:**
- **The GPU is idle between windows.** Every command buffer is `commitWithUnretainedReferences` followed by
  `waitUntilCompleted` (`mtl_rt.mm:230-474`). "Never freed: the command buffers do not retain what they bind"
  (`window_batch.inc:6`) is therefore only about buffers in flight. Between two window calls, freeing a slot's buffers
  is safe.
- **No dispatch list holds a slot's buffers.** The batch dispatch cache `bcache_` is keyed by S and the selection only.
  Each row's buffers are struct-copied into `rb_[s]` before every window (`window_batch.inc:711`). A slot added,
  retired or re-sized changes no cached dispatch list.
- **Rows are any S from 1 to 8 already** (`run_batch`, `:654`).

**What a runtime change needs:**
- **Window.** `seqs_` is a vector, and slot b is sequence b + 1. Retiring from the middle would renumber the slots, so
  it needs a fixed table of 8 entries with empty ones.
  - `mtl::Context::free` does not lower `allocated()`. It counts "bytes of alloc() + wrap() buffers so far"
    (`mtl_rt.h:81`, `mtl_rt.mm:200-206`), so a runtime rule needs a live counter.
  - `mtl::Context::alloc` exits the process when Metal says no (`mtl_rt.mm:173-176`), so a runtime allocation needs a
    variant that returns empty.
- **Driver.** The `BSlot` vector (`generate.cpp:9964`), the verifier's `slots_` and `slot_sp_` (`verify.cpp:2772-2775`)
  and the shells (`bslot_ss`) are sized once.
- **Server.** It learns the count once, from `INFO batch_slots=N` (`server.py:916-938`, printed at
  `generate.cpp:9730`), and sizes `slot_busy`, `slot_order`, `slot_live` and `slot_held` from it.

**What adding one costs:**
- Today's log: `4 sequences made (7.95 GB) in 328 ms`, `8 sequences made (15.89 GB) in 661 ms`. That is 82 ms and
  24 GB/s per 131,200-cell slot, on the main thread: every running row waits while it happens.
- It matches the `memset` in `Context::alloc` (`mtl_rt.mm:177`). The split between the `memset` and Metal's own
  allocation was not measured.
- The K/V cells and pooled rows need no zeroing: they are written before they are read (`window_batch.h:101`, and the
  pooled rows past a copy are written before `qsa_score` reaches them). The GDN state is overwritten by the admission
  copy from sequence 0. A slot for runtime use can therefore skip the `memset`, or be made on a helper thread
  (MTLDevice allocation is thread-safe) and handed over at a window boundary.

**What retiring frees:** a slot's whole size, at once. A retired slot also loses its **slot cache**: the tokens it holds
for its conversation's next turn (`BSlot::cached`, `generate.cpp:9950`; the server's `pick_slot` prefers the slot
holding a prompt's start, `server.py:1901`). That next turn then reads its prompt again. For a 20K to 60K conversation
that is about 12 to 37 s at the 1,600 tok/s read rate of the 14-agent waves (METAL_READ_SPEC 1.6), unless the
conversation is also parked in the cache.

### 1.2 What a slot holds, and sizing it to its conversation (question 2)

Per slot (`seq_bytes_at`, `window_batch.inc:21-25`; Q2_0, 36 GDN and 12 QSA layers):

| part | bytes | grows with cells |
|---|---|---|
| GDN recurrence, 36 × 3,145,728, and conv history, 36 × 2 × 122,880 | 122.1 MB | no |
| QSA K and V int8, 12 × 2 × 512 B per cell | 12,288 B per cell | yes |
| QSA K and V scales, 12 × 2 × 16 B per cell | 384 B per cell | yes |
| indexer pooled rows f32, 12 × 512 B per 4 cells | 1,536 B per cell | yes |
| tails, dead keys, PLE history | 0.4 MB | no |

So **122.5 MB + 14,208 B per cell**:

| cells | 8,192 | 24,576 | 32,768 | 49,152 | 65,536 | 131,200 (today) |
|---|---|---|---|---|---|---|
| GB per slot | 0.239 | 0.472 | 0.588 | 0.821 | 1.054 | 1.987 |

The caller's figure: a wave's agents use 20K to 60K tokens of context. Sized to that plus one 8K step, they need 0.47
to 1.05 GB each, 2 to 4 times less than today.

**Layout.** Each QSA layer of a slot has its own buffers:
- `kq`, `vq`: `[cell][kv head 2][256]` int8;
- `ksc`, `vsc`: `[cell][2][4]` fp16;
- `pooled`: `[cell/4][128]` f32.

They are contiguous by cell (`window_batch.h:124-137`). The snapshot code's "page" is 4 cells, one indexer block
(`kv_stream.hpp:5`), and its pooled row is the same 4 cells. A snapshot is a prefix of cells taken as a prefix of bytes
(`conversation_snapshot.cpp:23-50`).

At 512 B per cell per buffer, a 4-cell page is 2 KiB. That is too small to allocate one at a time, but it is the right
unit for a copy.

**Why the kernels do not care about a slot's size:**
- `QsaArgs.max_cells` is used only as the row stride of the shared `scores_` scratch (`qsa.metal:182`, `:202`;
  `qsa2.metal:131`).
- `qsa_prep` writes cell `pos`, and `qsa_attn` reads the selected ids, all at most `pos`.
- `qsa_score` reads pooled rows up to `(pos+1)/4+1`.

So a slot's K/V buffers can hold fewer cells than the window's `max_cells_`, as long as `pos + 2` is below the slot's
own capacity. **Growing** means:
1. new buffers;
2. a copy of cells [0, pos) with the existing threaded `CopyJobs` (`window_batch.inc:40-70`), layer by layer, so the
   extra memory at any moment is one layer's share;
3. free the old buffers.

`rb_` picks up the new buffers at the next window.

**Estimated cost of a growth** (not measured): 60K cells is 0.85 GB copied. That is about 10 to 20 ms, assuming 40 to
80 GB/s of threaded memcpy (not measured on this Mac), once every 8K or more tokens of that conversation.

**The checks that assume the full size:**
- `run_batch` (`window_batch.inc:675`);
- `seq_copy` (`:250`) and `seq_copy_kv`;
- `seq_checkpoint_restore`;
- `window_kv_of` (`:380`), whose `WindowKv.cells` the snapshot code turns into the state's `max_cells`
  (`conversation_snapshot.cpp:48-50`). A restore past a slot's capacity must grow the slot first.

Sequence 0, where every prompt is read, keeps the full 131K cells.

### 1.3 The conversation cache as the elastic buffer (question 3)

**Today:**
- `--conversation-cache-mib` is set as a host reserve before anything is made (`generate.cpp:2774-2776`). The reserve
  is counted in full in the arena rule, the slot rule and the resident-pack choice (`arena_budget.h:19-21`).
- The cache object is built after the slots (`generate.cpp:8197`) with a fixed `budget_` (`conversation_cache.hpp:200`,
  `:350`). `make_room` evicts the oldest unpinned entry until a park fits (`:266-295`).
- A park also needs the memory guard's floor of free memory (`--conversation-cache-min-free-mib`, 2560 MiB,
  `generate.cpp:639`).
- The cache's held bytes start at 0 and fill as conversations park. The slot rule counts the 17.2 GB budget either way.

**What can be elastic:**
- **At start (A2).** The rule decides the slots with the cache at a floor, and the cache gets the rest, up to its
  budget. The cache is built after `init_slots` (`generate.cpp:8017` before `:8197`), so its budget can come from the
  window.
- **At run time (B3).**
  - A `set_budget(bytes)` that lowers `budget_` and evicts the oldest unpinned entries until `bytes()` fits. It is a
    Metal-only member under `#if`, so the CUDA text is unchanged.
  - The budget goes back up to the configured maximum when room returns.
  - The slot rule counts `conversations.bytes()`, what the cache holds, not its budget.
- **The memory must leave the process.** `ConversationBuffer` holds 16 MiB `std::vector` segments
  (`conversation_buffer.hpp:20`). The CC review (METAL_BATCH_SPEC, 2026-10-15) measured that after freeing 32 such
  segments the process footprint stayed at 514 MiB, `malloc_zone_pressure_relief` gave back 0 bytes, and the next 32
  reused the same memory.
  - So an eviction makes room for the next park, but not for a slot (Metal buffers do not come from malloc) and not for
    another program.
  - The elastic cache therefore needs segments from `mmap(MAP_ANON)`, freed with `munmap`: a Metal-only allocator for
    `ConversationBuffer`'s segment type. `madvise(MADV_FREE_REUSABLE)` is the other way. Neither is measured.

**The trade.** At 40K tokens a parked conversation is about 0.7 GB: 40K × 14,208 B of K/V + 122 MB of GDN checkpoint +
the draft layer's K/V. That estimate is from the layouts, not measured. One 131K slot (1.987 GB) is therefore worth
about 3 parked conversations; one 40K-sized slot (C1, 0.70 GB) about 1.

### 1.4 Memory signals on macOS, and where "keep 20.6 GB" comes from (question 4)

| signal | read today | where | note |
|---|---|---|---|
| `hw.memsize` | yes | `window.cpp:1329` | 137.4 GB |
| `MTLDevice.recommendedMaxWorkingSetSize` | yes | `mtl_rt.mm:65` | 128.8 GB; static |
| `cx_->allocated()` | yes | `mtl_rt.h:81` | the engine's buffers, **never lowered by a free** |
| `task_info(TASK_VM_INFO).phys_footprint` | yes | `window.cpp:1296` | everything the process holds |
| `host_statistics64` free, purgeable, inactive, speculative, file-backed | yes | `window.cpp:1313` (`mem_avail`), `conversation_memory.cpp:301` | the window's reading counts all clean file cache. The cache guard's reading counts only the file cache above the floor below. The two differ by up to that floor |
| `vm.vm_page_filecache_min` | yes | `window.cpp:1340`, `conversation_memory.cpp:311` | 1,627,429 pages = **26.7 GB** read 2026-10-16. The comment in `arena_budget.h:55` says 37.2 GB, an older reading |
| `MTLDevice.currentAllocatedSize` | only in the CUDA shim (`runtime.cpp:371`) | — | a live figure of what Metal holds for the process |
| `os_proc_available_memory` | — | — | **iOS only**: `API_UNAVAILABLE(macos)` in this Mac's SDK (`os/proc.h:85`) |
| `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` (NORMAL, WARN, CRITICAL) | no | `dispatch/source.h:142` | an event when macOS changes level. The right trigger for shrinking |
| `kern.memorystatus_vm_pressure_level` | no | sysctl | 1 = normal (read 2026-10-16); the polled form of the same |
| `host_statistics64` compressor pages, swapouts | no | same call | a direct sign that macOS is already compressing |

**Keep.** `arena_keep` = `max(7 GB, 0.15 × RAM)` = 20.6 GB on this Mac (`arena_budget.h:84`; set with
`STRATA_METAL_KEEP_FREE_GB`). The 15% is from the M5 Max freeze: an 89 GB arena with 7 GB kept, beside a 50 GB n-gram
table (`arena_budget.h:7`). It was measured for the streaming arena, a different load from batch slots.

A live pressure signal is what would justify a smaller keep: an engine that can give memory back (idle slots, the
cache) when macOS asks needs to keep less in reserve. That is a measured change for later, not part of this design.

### 1.5 Past 8 rows (question 5)

**The limit is in the code:**
- `MAXT = 8` (`window.cpp:63`, Metal's own constant) sizes every per-row scratch buffer (`:625-640`).
- `gemv` specializes `NTOK` from 1 to 8 with `acc[NR][8]` register tiles (`gemv.metal:18`, `:40`, `:179`).
- The hyper-connection kernels have `threadgroup float gate[8][4][16]` and `acc[8]` (`gr.metal:121-129`,
  `gr2.metal:139-156`).
- The MoE plan has `P_MAXE = 128` entries (`moe.metal:17`): 10 experts × 12 rows at most.
- The driver's `BSlot::draft` is a `kVerifyMaxT` array (`generate.cpp:9941`), and the verifier clamps to
  `kBatchMaxRows` (`verify.cpp:2763`).

**The measured rates** (the caller's, all agents at once):

| rows | 2 | 4 | 8 |
|---|---|---|---|
| measured, tok/s | 127–138 | 160–178 | 184–191 |
| window, ms (midpoint) | 15.1 | 23.7 | 42.7 |

A line through 4 and 8 rows: window = 4.67 ms + 4.75 ms per row. It predicts 141 tok/s at 2 rows, against 127–138
measured.

The rate is S / (4.67 + 4.75·S). It flattens towards 210 tok/s, and 8 rows already reach 89% of that:

| rows | 8 | 10 | 12 | 16 |
|---|---|---|---|---|
| model, tok/s | 187.5 | 191.7 | 194.6 | 198.4 |
| over 8 rows | — | +2% | +4% | +6% |

The GPU-only spike (METAL_BATCH_SPEC: 11.07, 13.65, 20.23, 35.28 ms at 1, 2, 4, 8 rows) gives 5.18 + 3.76 ms per row:
227 tok/s at 8, 238 at 12, 245 at 16 (+5%, +8%).

**Why a row costs so much.** A row brings its own 10 of 512 experts per layer, and they hardly overlap. For uniform
routing the distinct experts are 74.7 of 80 at 8 rows and 138.6 of 160 at 16 (an upper bound; real routing overlaps
more). Each row also has its own GDN step (0.77 ms per sequence) and about 97 small dispatches. At long contexts each
row's `qsa_score` grows as pos/32 threadgroups, so the row cost rises and the gain past 8 shrinks.

**Conclusion.** More than 8 rows would mean new `gemv`, `gr` and MoE-plan variants, bigger scratch buffers and driver
arrays, for +4% to +8% at most. Agents past 8 should wait in order. A slot count above 8, with 8 rows chosen per window,
would give the same total rate, each agent at a fraction of it. It only keeps more agents' K/V warm, which the cache
already does. Lowering the per-row cost would help every count from 2 to 8 as much: that is a separate study.

**No measurement was run.** The kernels cannot run more than 8 rows without that new code, and 2 to 8 rows are already
measured.

### 1.6 Admission today: gateway, server, engine (question 6)

- **Gateway (LocalLane).** `fanout::admit` (`core/src/gw/fanout.rs:117`) picks a lane per agent at its first request:
  local while fewer than LOCAL_FANOUT_LOCAL (8) run locally, Anthropic past that only if BUDGET > 0 and the meter has
  room. With BUDGET 0 every agent is local. There is no queue: each request goes straight to the engine, which the
  gateway starts on demand and stops after LOCAL_ENGINE_IDLE_MIN idle minutes (`ondemand.rs`).
- **Strata server.**
  - One request alone runs solo with MTP drafts, 107–111 tok/s. A second arrival STOPs it into a slot.
  - Waiting requests first wait for the control lines: `_take_control` loops on `self.ctl.acquire(timeout=0.5)`
    (`server.py:1461-1462`). Then they wait for a free slot: `pick_slot` under `slot_cv`, with every waiter woken
    together (`server.py:1660-1700`).
  - Neither wait keeps arrival order.
  - `/metrics` reports `live.parallel`, `running`, `slots` (each slot's state), `waiting` and `admitting`
    (`server.py:3776-3782`). `/health` reports none of it (`server.py:5434-5438`).
- **Engine.** It tells the server its slot count once (`INFO batch_slots`). A `BGEN` to a slot that does not exist gets
  `ERR BGEN: no such free slot` (`generate.cpp:10518`), which the server already handles as a refusal and tries
  another slot (`server.py:1752`).

### 1.7 Today, in the rule's numbers

From `logs/strata/daily-engine.log` (n-gram reserve 0.5 GB, margin 1.0 GB, slot 1.987 GB, cache 16 GiB = 17.2 GB or
4 GiB = 4.3 GB):

| engine start | available | − keep 20.6 | asked | result |
|---|---|---|---|---|
| before the VM | 58.0 | 37.4 | 8 × 1.987 + 0.5 + 1.0 + 17.2 = 34.6 | 8 of 8 |
| VM running | 39.0 | 18.4 | 34.6; even 0 slots needs 18.7 | 0 of 8 |
| VM running | 36.0 | 15.4 | the same | 0 of 8 |
| the 4-slot config | 53.8 | 33.2 | 4 × 1.987 + 0.5 + 1.0 + 4.3 = 13.7 | 4 of 4 |

"0 of 8" was not all-or-nothing: the cache's reserve alone (17.2 GB) was larger than what was left. What each option
would give at these three readings, from the same arithmetic:

| config | available 36.0 | available 39.0 | available 58.0 |
|---|---|---|---|
| today's 8 slots, 16 GiB cache | 0 | 0 | 8, cache 17.2 |
| the 4-slot config, 4 GiB cache | 4, cache 4.3 | 4, cache 4.3 | 4, cache 4.3 |
| **A0**: 8 slots, 4 GiB cache | 4, cache 4.3 | 6, cache 4.3 | 8, cache 4.3 |
| **A2**: 8, 16 GiB cache, floor 2 GiB | 5, cache 3.96 | 7, cache 2.99 | 8, cache 17.2 |
| **A2 + C1**, 64K-cell slots (1.054 GB) | 8, cache 5.47 | 8, cache 8.47 | 8, cache 17.2 |

---

## 2. Options

### A0. At start, the most that fit: the config alone (no code)

- **What.** A config `locallane-strata-67ce601-8x4g.json`: `"parallel": 8` and `--conversation-cache-mib 4096`. The
  existing rule then picks 4 to 8 slots at every engine start (the table in 1.7).
- **Effort.** Minutes. It changes LocalLane's engine config, so it is the user's to approve.
- **Risk.** A 4 GiB cache instead of 16 GiB holds about 5 parked 40K conversations instead of about 20. Big waves will
  re-read more prompts; that is unmeasured. In four 14-agent waves at 16 GiB, one miss was seen (METAL_READ_SPEC 1.6).
- **Gain.** 8 slots when memory is free (4 today), and the same 4 with the VM.
- **Test (3 min, the live engine).**
  1. Set `engine.flags.config` to the new file and run `locallane engine restart`.
  2. Read `batch slots: N of 8 fit` in `logs/strata/daily-engine.log`.
  3. Run `make cc-proof-free`.

### A2. At start, the cache gives way to the slots (opt-in `STRATA_METAL_CC_YIELD=1`)

- **What.** The slots are decided with the cache at a floor (`STRATA_METAL_CC_FLOOR_MIB`, default 2048). The cache then
  gets what the three terms leave beside those slots, up to `--conversation-cache-mib`. The streamed arena, planned
  after the slots, counts the new figure through `g_host_reserve`.
- **Changes.**
  - `arena_budget.h`: `slots_fit_cc(m, streamed, wrapped, per, want, floor)` returns n and the cache bytes. It is pure
    arithmetic.
  - `window_batch.inc` `init_slots`: uses it under the switch, sets `g_host_reserve`, and logs `conversation cache X of
    Y GB`.
  - New hook `window_cc_budget()`.
  - `generate.cpp`, inside a Metal guard before `:8197`: `o.conversation_cache_mib = min(asked, window_cc_budget())`,
    so the cache and the `INFO conversation_cache_mib` line (`:9715`) both say the real budget.
- **Effort.** 1 day. **Risk.** Low: start-up arithmetic only, and nothing changes without the switch.
- **Gain.** With the VM: 5 to 7 slots, against 4 for A0 and 0 today. Without it: 8 slots and the full 16 GiB cache.
- **Test (≤10 min).**
  1. New `arena_budget_test` case (h), with this morning's readings (36.0 and 39.0 available, keep 20.6, budget
     16 GiB, floor 2 GiB). Expect 5 slots with a 3.96 GB cache, and 7 slots with 2.99 GB. Seconds, no GPU.
  2. One start through `tests/engine-pause.sh -- …` with `STRATA_METAL_CC_YIELD=1` and
     `STRATA_METAL_KEEP_FREE_GB=42.6`. That is keep + 22 GB, the drop from 58.0 to 36.0 available that the VM caused.
     Expect "N of 8 fit … conversation cache X" in the log, with N and X from the real reading.
  3. `batch_e2e.py parity` at 4: the answers equal their solo answers.
  4. Stop with SIGINT and wait.

### D1. The Strata server: FIFO for the waiting requests, and the slots in /health (opt-in `STRATA_PARALLEL_FIFO=1`)

- **What.**
  - Each waiting request takes a ticket. Only the oldest ticket may take the control lines (`_take_control`) or claim a
    slot (`pick_slot`); the rest wait on `slot_cv` as now.
  - `/health` gains `"slots": {"max", "present", "busy", "free", "waiting", "admitting"}`, from what `/metrics` already
    keeps (`server.py:3776-3782`), plus `"addable"` once B exists.
- **Changes.** `serve/server.py` only.
- **Effort.** 0.5 to 1 day. **Risk.** Low.
  - A request with pictures (it never takes a slot, `vision_waiting`) must not hold the head of the queue.
  - A read that gave way (BYIELD) keeps its earlier ticket.
- **Gain.** "The others queue one at a time" holds in arrival order, and a client can see the queue. Throughput is
  unchanged.
- **Test (≤2 min, no GPU).** The fake-engine tests (`serve/test_parallel.py` style): 6 requests against 2 slots finish
  in arrival order with the switch on, in any order without it; `/health` shows the slots.

### B. Slots added and retired while the engine runs (opt-in `STRATA_METAL_SLOTS_ELASTIC=1`)

**Engine (`metal/`).**
- `mtl::Context`:
  - `live()`, lowered by `free`. `allocated()` keeps its meaning, so the default rules are unchanged.
  - `try_alloc(bytes, zero)`, which returns an empty `Buffer` instead of exiting.
- The window's slot table becomes 8 fixed entries; an empty entry is a retired slot. `seq_of`, `view` and the range
  checks use "present" instead of `q <= n_slots()`.
- `window_slot_add(b, owner)`:
  - The rule runs for one more slot with a fresh `mem_reading()`. In elastic mode it counts the cache's held bytes and
    `live()`.
  - The buffers come from `try_alloc` without the K/V `memset`.
  - Returns 1 when added, 0 when there is no room, and -1 for a programming error.
  - It may be prepared on a helper thread and published at a window boundary. In a first version it runs on the main
    thread and is measured.
- `window_slot_retire(b)` frees the slot's buffers. Preconditions: no uncommitted batch window, and the driver says the
  slot is idle.
- `window_slot_room()` returns present, addable (how many more slots of today's size fit now), headroom bytes and the
  pressure level.
- **The watcher**, run at window boundaries and at most once a second, also while idle:
  - `mem_reading()` (microseconds);
  - `kern.memorystatus_vm_pressure_level`;
  - a flag set by a `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` handler on a GCD queue.
  - Pressure means headroom < 0 (available − keep − n-gram − margin − the next growth step of each running slot) on two
    readings 1 s apart, or level WARN or worse.

**Driver (`generate.cpp`, Metal-only).**
- With the switch, `BSlot`, the verifier's slots and the shells are always sized to `--batch` (at most 8), each with a
  `present` flag.
- Fewer than 2 at start no longer turns `--batch` off: the protocol stays up with 0 to 8 present, so slots can come
  later.
- A `BGEN b` for an absent slot calls `window_slot_add`. On 0 the engine answers `ERR BGEN: no room`.
- **Under pressure:**
  1. the cache shrinks first (B3);
  2. then the least recently used idle slot is retired, one per watcher tick, until the headroom is ≥ 0.
  - An active slot, one holding a read that gave way (`partial`), and the one being admitted are never retired.
  - Among idle slots, retire first those whose conversation is also parked in the cache.
- After every change, and on a new control line `BROOM`, the engine prints
  `SLOTS present=<mask> addable=<n> room_mib=<x>`.
- No eager growth: a slot is added only when a request needs one.

**Server (`serve/server.py`, when `INFO slots_elastic=1`).**
- The slot lists are sized to the cap, with `slot_present` taken from `SLOTS` lines. The reader thread handles them at
  any time, as it does `INFO`.
- `pick_slot`: first a free present slot (held-prefix affinity as now); then, when `addable > 0`, an absent one (its
  `BGEN` adds it); else wait, in FIFO order with D1.
- `ERR BGEN: no room` sends the request back to waiting and asks `BROOM`.

**B3, the elastic cache** (part of B):
- `ConversationCache::set_budget` (Metal-only, under `#if`).
- Segments from mmap and munmap on Metal (1.3).
- `slots_fit` counts the held bytes.
- A park also leaves each running slot's next growth step free.

**Summary.**
- **Effort.** 4 to 6 days.
- **Risk.** Medium.
  - The slot's lifetime against the slot cache, BYIELD and "solo again" (`generate.cpp:11100`).
  - Races between `SLOTS` and a `BGEN` in flight: the engine decides, and the server retries.
  - Thrash: an add needs headroom of at least one slot + 1 GB; a retire needs the two readings above.
- **Gain.** The count follows memory while the engine runs. When the VM starts, idle slots retire and nothing running
  is cut. When it stops, slots come back at the next admissions, with no restart.
- **Test (≤10 min).**
  1. A self-test section M (`STRATA_METAL_BATCH_SELFTEST=1`, real weights, under a minute):
     - make 2 slots and add a third;
     - decode all three;
     - retire slot 2 while 1 and 3 decode, then add slot 2 again;
     - expect each sequence byte-equal to a twin that was never retired, and `live()` lowered by exactly one slot's
       bytes.
  2. `batch_e2e.py` with a test-only `BROOM-TEST <room_mib>` (pretended headroom, `STRATA_METAL_SLOTS_TEST=1`):
     - 8 requests with room for 3; raise the room, and slots are added at admission;
     - lower it, and idle slots retire while running ones keep going;
     - expect every answer equal to its solo golden.
  3. Through `tests/engine-pause.sh`; stop with SIGINT and wait.

### C1. Slots sized to their conversation, grown in steps (opt-in `STRATA_METAL_SLOT_STEP=<cells>`, on B)

- **What.**
  - Each slot's 12 QSA layers hold `cap` cells: at admission
    `min(max_cells_, roundup(prompt + STEP, STEP))`, with STEP 8192 cells (0.116 GB).
  - Before a batch window, a row with `pos + 2 >= cap` grows its slot to `min(max_cells_, cap + max(STEP, cap/2))`:
    new buffers, a copy of [0, pos), the old ones freed, layer by layer (1.2).
  - Kernels and dispatch lists are unchanged. The range checks listed in 1.2 use the slot's `cap`.
  - `slots_fit` and `addable` use the bytes a slot needs at its admission size.
  - The ledger keeps one growth step per running slot free, so admissions stop before running slots run short.
  - A growth still refused after the cache has shrunk and idle slots have retired is taken anyway, down to a hard floor
    (keep / 2). Below that floor the request ends with finish "length" and a log line. It is never cut silently.
- **Effort.** 3 to 5 days on B.
- **Risk.** Medium: the copy's correctness at every bound, and growth under pressure.
- **Gain.** 8 slots of 32K to 64K in 4.7 to 8.4 GB instead of 15.9. With the VM, 8 slots and a 5.5 GB cache (1.7).
- **Test (≤10 min).**
  1. Self-test section N: a slot with `cap` 4096 decodes past 4096 cells. At every step through the growth, its K/V
     cells, pooled rows and logits are byte-equal to a full-size twin's.
  2. `batch_e2e.py parity` at 8 with `STRATA_METAL_SLOT_STEP=1024` (many growths): the answers equal the goldens, and
     the log shows each slot's bytes.

### C2. C1 without the copy: Metal 4 placement sparse buffers (a probe first)

- **What.** This Mac (macOS 27.0.1) has the APIs in its SDK:
  - `newBufferWithLength:options:placementSparsePageSize:` (`MTLDevice.h:1503`);
  - `updateBufferMappings:heap:operations:count:` on `MTL4CommandQueue` (`MTL4CommandQueue.h:406`);
  - pages of 16, 64 or 256 KiB (`MTLResource.h:196-198`).

  Each slot buffer would be sparse at the full 131K cells, with pages from shared placement heaps mapped as the
  conversation grows and unmapped when it ends. No copy, no capacity checks.
- **Unknowns, for a 1-day probe in `metal/probe`:**
  - whether such a buffer binds in the `MTLCommandQueue` command buffers the engine uses (the mappings go through an
    `MTL4CommandQueue`);
  - what a mapping costs;
  - whether residency stays correct.
- **Effort.** The probe, then 3 to 4 days. **Risk.** Unknown until the probe. **Gain.** C1's, without the copy and its
  peak.

### D2. The gateway admits by the engine's live room (LocalLane, on B)

- **What.**
  - A gate for local requests in `core/src/gw`. Capacity = the engine's `/health` `slots.free + slots.addable`, at
    least 1, read at most once a second and again at each local request's end.
  - A request past capacity waits in arrival order with its stream kept alive, as the on-demand start already does.
  - `LOCAL_FANOUT_LOCAL=auto` takes the fan-out mix's local threshold from the engine's present + addable. With
    BUDGET > 0, the overflow choice then sees the real room.
  - `/__status` shows the queue.
  - The Strata server's own wait stays as the backstop.
- **Effort.** 1 to 2 days. **Risk.** Low: a stale reading only delays one request, and the server still queues.
- **Gain.** The order and the lane follow the engine's real room. With BUDGET 0 the gain over D1 is the status and the
  lane choice, not speed.
- **Test (≤5 min, no GPU).**
  1. `cargo test` with a fake `/health`.
  2. `tests/e2e` with a fake upstream: 12 requests at a capacity of 4 run 4 at a time, in arrival order, and
     `/__status` shows the queue.

### Not recommended

- **More than 8 rows (1.5).** New kernel variants, scratch, MoE-plan and driver arrays, for +4% to +8%.
- **A page-table K/V in the kernels.** It changes `qsa_prep`, `qsa_score` and `qsa_attn`, with parity risk. On unified
  memory the copy in C1 is cheap, and C2 avoids it without kernel changes.

---

## 3. Ranking, combinations, and the end state

**Ranked by how soon each gives what the user asked for:**
1. **A0**: today, when the user approves.
2. **A2**: day 1.
3. **D1**: day 2. With A0 or A2, this is "any number that fits, the rest queue in order", decided at every engine start.
4. **B with B3**: the count changes at any moment. This is the ask in full.
5. **C1**: more agents in the same memory.
6. **D2**: the gateway sees the room.
7. **C2**: only if its probe passes.

**Combinations:**
- **A2 + D1** (about 2 days): what the user gets soonest. The count follows memory at wave granularity, because the
  gateway restarts the engine on demand after idle gaps.
- **B + B3 + D1** (about a week more): the count follows memory within a wave.
- **B + B3 + C1 + D2** (about 2 weeks in all): **the proper end state**.
  - The engine keeps one ledger, in this priority: running slots and their next growth step, then idle slot caches,
    then parked conversations.
  - It makes each slot at admission, sized to its conversation, and grows it in 8K-cell steps.
  - When macOS signals pressure it gives memory back: the cache first, then idle slots.
  - It reports `present`, `addable` and `room`.
  - The gateway admits by that room and queues the rest in arrival order.
  - Each window runs 1 to 8 rows, any number.

**First step:** A2, with the test in section 2. If the user approves A0, it can run meanwhile with no code.

## 4. Build steps, in order

| step | what | worktree | gate |
|---|---|---|---|
| E1 | A2: `slots_fit_cc`, `init_slots` under `STRATA_METAL_CC_YIELD`, `window_cc_budget`, `generate.cpp` (Metal-guarded) | `Strata-wt/elastic` | `arena_budget_test` (h); unifdef check; one start under engine-pause; `batch_e2e.py parity` at 4 |
| E2 | D1: tickets and `/health` slots | same | fake-engine tests |
| E3 | B: `live()`, `try_alloc`, the 8-entry table, add, retire, room, the watcher, `SLOTS` and `BROOM`, the driver's present flags, the server's `slots_elastic` | same | self-test M; `batch_e2e.py` with `BROOM-TEST`; unifdef check |
| E4 | B3: `set_budget`, mmap'd segments (Metal-only), the ledger counting held bytes | same | `conversation_cache_test` with a lowered budget; footprint drops after an eviction (CPU-only, as in the CC review) |
| E5 | C1: per-slot `cap`, growth, the capacity checks | same | self-test N; `batch_e2e.py parity` with `STRATA_METAL_SLOT_STEP=1024` |
| E6 | D2 in LocalLane | `agent-sdk-mvp` | `cargo test`; e2e with a fake upstream |
| (E7) | C2 probe | `metal/probe` | binds and maps on this Mac |

Each real-weight test goes through `agent-sdk-mvp/tests/engine-pause.sh` in 10 minutes or less, and test servers stop
with SIGINT and a wait. The live engine keeps its config until the user changes it.

## 5. Risks

- **A retired slot's next turn reads again** (1.1). Retire only under pressure, the least recently used first, and
  first the slots whose conversation is also parked.
- **Pressure while every slot runs** (the VM starts beside 8 decoding agents). Nothing can be retired without a cut.
  The cache shrinks, admissions stop, and slots that finish are retired instead of kept as caches. The 20.6 GB keep
  is what absorbs the rest meanwhile.
- **The two "available" readings.** The window's counts all clean file cache; the cache guard's only the part above the
  26.7 GB floor (1.4). The ledger should use one of them. Which one is a measured choice, not made here: switching the
  window to the stricter one would lower today's slot counts by up to the floor.
- **`allocated()` and `alloc`'s exit** (1.1). The runtime paths use `live()` and `try_alloc`, and the start-up rule is
  left as it is.
- **Estimates in this spec, not measurements:**
  - the rates past 8 rows (1.5);
  - the copy time of a growth (1.2);
  - a parked conversation's size (1.3);
  - the cache misses at 4 GiB (A0);
  - every slot count in 1.7's second table (the rule's arithmetic on today's readings).

  The log line of the rule at each start, and the tests above, give the real numbers.

---

## Results (2026-10-16): A2 and D1 built

Built on `mb-elastic` (commits `0c8d0ca`, `f3b7544`, `e5386c8`), both opt-in. Measured on the M5 Max (137.4 GB) with the
UTM VM running, the live engine paused through `tests/engine-pause.sh` (three pauses: 34 s, 39 s, 14 s).

### A2: at start the conversation cache gives way to the slots (`STRATA_METAL_CC_YIELD=1`)

- **What.** `slots_fit_cc` (`arena_budget.h`) runs the slot rule with the cache at its floor
  (`STRATA_METAL_CC_FLOOR_MIB`, default 2048, at most the budget), then gives the cache what the least of the three terms
  leaves beside the slots made (`slot_room`), at least the floor and at most `--conversation-cache-mib`. Fewer than 2
  slots: none are made and the cache gets the room beside none. `init_slots` sets the host reserve to it and logs one
  line; the driver builds the cache with it through `window_cc_budget_mib()` (the spec's `window_cc_budget`, in MiB),
  so `INFO conversation_cache_mib` says the budget given. Without the switch, or with no cache, nothing changes.
- **Log line**, from the stand-in run below:
  `batch slots: the conversation cache gives way (STRATA_METAL_CC_YIELD=1): 4 slots made, conversation cache 3779 of
  16384 MiB (floor 2048 MiB); why: slot 5 does not fit beside the floor; the RAM term (available - keep) leaves 3.96 GB
  beside 4 slots, all of it to the cache`.
- **`arena_budget_test` (h)**, the live engine's shape (45.99 GB of buffers, 15.81 GB held, 1.987 GB a slot), all pass:

| available (GB) | flag off | flag on (16 GiB budget, 2 GiB floor) |
|---|---|---|
| 58.0 (memory free) | 8 slots | 8 slots, cache 17.18 GB (all of it) |
| 39.0 (the VM) | 0 | 7 slots, cache 2.98 GB |
| 36.0 (the VM) | 0 | 5 slots, cache 3.96 GB |
| 27.0 (extreme: 1 slot would fit) | 0 | 0 slots, cache 4.89 GB (the room beside none) |
| 24.0 (extreme: under the floor) | 0 | 0 slots, cache 2.15 GB (the floor) |

  Also: the A0 config (4 GiB) at 39.0, off 6 slots and on 7; a sweep of 20 to 70 GB (the cache always in
  [floor, budget], the slots never fewer than flag off and never fewer for more memory, slots + cache passing
  `slots_fit` itself); a floor at or over the budget is `slots_fit` exactly; forced slots keep the floor; a binding
  resident cap (a 50 GB mapped n-gram table) gives no slot and the floor.
- **Real weights, `STRATA_METAL_KEEP_FREE_GB=42.6` standing in for 22 GB more pressure** (each engine read 56.0 to
  56.2 GB available after loading, so 13.4 to 13.6 GB above the keep):

| config | flag off | flag on |
|---|---|---|
| parallel 8, 16 GiB cache | 0 of 8 (twice) | 4 of 8, cache 3779 of 16384 MiB |
| parallel 8, 4 GiB cache (the live config) | 3 of 8 | 4 of 8, cache 3920 of 4096 MiB |
| parallel 8, 4 GiB, no stand-in (D1 run) | — | 8 of 8, cache 4096 of 4096 MiB |

  The spec's 5 slots at 36.0 assumed 58.0 available before the VM; this run had 56.1, so 4.
  One reading did not fit the rest: the first engine of the first pause, started a moment after the live engine
  stopped, read 83.9 GB available and so got 8 of 8 with the flag off. Every later start (seven) read 56.0 to 56.2.
  The second pause repeated the flag-off run twice at 56.1 and 56.2 (0 of 8). Not explained.
- **Answers.** The flag-on engine under the stand-in (4 slots, cache 3679 MiB) against a flag-off engine with the same
  4 slots and 3679 MiB, no stand-in: 4 prompts at once, temperature 0, 128 tokens at most. All 4 equal (126, 128,
  128 and 66 tokens).
- **CUDA/HIP.** The only shared file touched is `src/program/generate.cpp` (5 lines inside the existing Metal guard).
  `diff <(git show 67ce601:F | unifdef -USTRATA_GPU_METAL) <(unifdef -USTRATA_GPU_METAL F)` is empty for it, and for
  `src/core/mtp.cpp` (from R2a). The rest is in `metal/` and `serve/`.

### D1: FIFO for the waiting requests, and the slots in /health (`STRATA_PARALLEL_FIFO=1`)

- **What** (`serve/server.py`). Each text request takes a ticket on arrival and keeps it when its read gives way
  (BYIELD) or it moves from the solo path to a slot. Only the oldest ticket waiting takes the control lines
  (`_ctl_head`; a read that gave way is not eligible until the requests that waited then have gone) or claims a free
  slot (`_slot_turn`). A request with pictures beside text-only slots takes no ticket and waits as before. A waiter that
  leaves (cancelled, engine gone) leaves the queue and wakes the next. Without the switch no ticket is taken and every
  wait is today's.
- **`/health`** gains `"slots": {"max", "present", "busy", "free", "waiting", "admitting"}` and
  `"conversation_cache": {"budget_mib"}`, read without a lock (a snapshot), with or without the switch. `addable`
  comes with B.
- **Fake-engine tests** (`serve/test_parallel_fifo.py`, 11 s): 6 requests on 2 slots are admitted in arrival order and
  `/health` shows 2 busy, 0 free and the waiters; a waiter cancelled in the queue does not hold it (0, 1, 3, 4
  admitted, the queues and counts back to 0); off, no ticket is taken. Five repeats passed. For comparison, 8 requests
  on 2 slots came in `0 1 2 4 3 7 5 6`, `0 1 2 5 3 6 7 4` and `0 1 6 4 7 5 2 3` off, and `0 1 2 3 4 5 6 7` each time
  on. The server's existing tests (491, 15 modules) pass.
- **Real weights**, 12 streamed requests 0.3 s apart on 8 slots (the 4 GiB config, the flag on): the first claim of a
  slot came in ticket order 1 to 12. Requests 9 to 12 got slots 6, 7, 0 and 2 as they freed, their first tokens at
  10.4, 11.1, 11.8 and 12.3 s. `/health` at the full point: `max 8, present 8, busy 8, free 0, waiting 0, admitting 4`
  (at most 7 waiting or admitting during the arrivals), and `busy 0, free 8` after; `conversation_cache.budget_mib`
  4096.

### Not done here

- B, B3, C1, D2 and the C2 probe.
- The spec's `batch_e2e.py parity` at 4 was replaced by the 4-prompt equality check above.
- The streamed arena's view of the given budget is wired (`g_host_reserve`) but untested: the live engine is wrapped.
