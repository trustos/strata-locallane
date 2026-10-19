# Elastic slots, step B: slots added and retired while the engine runs (detailed design)

Branch `mb-elastic-b`, from `mb-elastic` at `4059b91` (A2 `STRATA_METAL_CC_YIELD=1` and D1 `STRATA_PARALLEL_FIFO=1`, on
`mb-read`: R1 and R2a). Every line number was read at `4059b91`. The parent design is `docs/METAL_ELASTIC_SPEC.md` (§1
the code today, §2 option B); this file replaces its option B with the detail needed to build it. B1, B2 (with B6
folded in), B3 and B4 are built; their results are at the end (§15 to §18).

**Revised after review (2026-10-16).** A skeptic's review asked for these changes, all made below:
- `set_budget` stops when only pinned entries are left, clamps the budget to at least the bytes held, never 0, and
  `retain` is guarded against the wrap (§11, §6.2; blocking 1).
- A fourth tick site, (d), at the solo decode's window boundary, so pressure is answered during a long solo decode
  (§6.1, R7, §13.3 step 7; blocking 2).
- Rank 2 through the live conversation needs `live_ok` and is not taken at sites (c) and (d) (§4.2).
- `idle_since` is stamped at an add and at every `BDONE` and `BADM 0` (§4.2, §11).
- Swapouts are logged only; a rate rule waits for a measured background rate (§6.2, §6.4).
- B5 is tested by injecting the event, not with `memory_pressure -S` (§12).
- An absent slot's session is "known but absent": `window_seq_of` aborts for it instead of falling through to
  sequence 0 (§9 R12).
- B1 keeps empty entries only inside the self-test, so a running engine has no dangling owner, and `seq_of`/`kv_of`
  scan present slots only (§13.1).
- `window_slots()` is the range; `window_slots_present()` is the count present (§13.1).
- The sim file is part of B1 (§13.1).
- B2's start with 0 or 1 present sizes `rb_` and the shells to the range (§7.1).
- After a real allocation refusal, `addable` is 0 for a back-off (§3.1).
- Site (b) releases `in_mu` before the tick (§6.1).
- The race's guarantee is reworded (§8.2).
- B2's retire-before-evict is a temporary inversion (§5.2).
- The ledger does not count `host_reserve` again (§5.1).
- §5.5 names one keep per row.
- X5 fills with a NaN pattern (§13.2).

The ask (2026-10-16): the number of agents the local engine serves at once follows what memory allows at each moment
(for example the user's UTM VM takes about 17 GB). Any number up to the kernels' 8; the rest wait in order.

The rules this design keeps:
- **Opt-in.** `STRATA_METAL_SLOTS_ELASTIC=1`. With it unset the engine does exactly what `4059b91` does (§10).
- **CUDA and HIP byte-identical.** Every change in a shared file sits inside `#if defined(STRATA_GPU_METAL)`, checked
  with `diff <(git show 67ce601:F | unifdef -USTRATA_GPU_METAL) <(unifdef -USTRATA_GPU_METAL F)` (§11).
- **Identity.** A slot's answer equals the same conversation continued alone from the same point (the user's
  wording, agreed 2026-10-16 22:20). Adding a slot, retiring another one, or moving a conversation between sequences
  never changes an answer. A conversation continued from a batch slot reads its prompt from one token later than a
  replay of it read from the start alone, so the two can part (char 741 in 17.3); that is true of the live engine
  too and is not what the rule compares.
- **No running conversation is ever cut.** Only an idle slot is retired. A request already decoding is never stopped
  for lack of room, and a solo request is not moved into a slot unless one can be had (§7.3).
- **Changes happen between windows only.** No command buffer is in flight and no batch window is uncommitted (§9).

---

## Summary

- **Add.** A slot is added when a request needs one (`BGEN` or `BYIELD` to an absent slot), never ahead of need. It is
  added if the run-time rule leaves room for one slot plus 1 GB. The cache first gives up the budget it has not filled
  yet. A slot added this way skips the 2 GB `memset` in `Context::alloc`, which is what makes today's slots cost 82 ms
  each. Only the 122 MB of state is cleared (§3).
- **Retire.** An idle slot is retired in two cases:
  - after 120 s idle, when it holds nothing that is not held elsewhere;
  - under pressure.

  Under pressure the cache shrinks first, then idle slots retire one per tick. The order: empty slots first, then
  slots whose conversation is also held elsewhere, then the least recently used. In the last case the conversation is
  first moved into sequence 0, as the live conversation. The previous live one is parked by the normal park.
  Running slots, slots holding a read that gave way, and the slot being admitted are never retired (§4).
- **Pressure.** The trigger is the engine's own ledger going below zero by more than 1 GB on two readings 1 s apart,
  or macOS's level reaching WARN. The ledger is what macOS can give now, less the keep, the n-gram reserve, the margin
  and the cache's unfilled budget. macOS's level comes from `kern.memorystatus_vm_pressure_level`, and later from the
  `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` source as well (§6).
- **Hysteresis by construction.** An add needs room for a whole slot plus 1 GB. A retire needs a deficit of 1 GB. The
  gap between the two thresholds is about 3 GB, so a retire's own freed memory never triggers an add.
- **The run-time rule** is A2's rule turned around (§5). At start nothing is held yet. At run time the reading already
  contains everything the engine holds, so only what has been promised and not yet taken is added on top: the cache's
  unfilled budget, and the K/V pages a slot has not touched yet.
- **The server** learns of changes from `SLOTS` lines. It claims an absent slot only when the engine says `addable > 0`.
  It treats `ERR BGEN: no room` as "wait", not as a refusal that ends in a 503. `/health` gains `addable`, `room_mib`,
  `pressure` and the cache's live budget, which is what D2 reads (§8).
- **Build in six steps.** B1 is today's step: the window layer, the pure ledger with its unit tests, and self-test
  section X on the real weights. Its one engine run is under a minute inside a pause (§13). B2 adds the driver and the
  server, tested end to end with a simulated keep. B3 to B6 follow (§12).

---

## 1. What the code does today (at `4059b91`)

| piece | where | what it does | what B needs |
|---|---|---|---|
| slot table | `window.cpp:374` `std::vector<std::unique_ptr<Seq>> seqs_`; `n_slots()` `:209` is its size | filled once by `init_slots` (`window_batch.inc:85-248`), "never freed" | entries that can be empty: `seqs_[q-1] == nullptr` is an absent slot |
| a slot's buffers | `init_slots` `:198-225`: 36 × (gst, ghist×2), 12 × (kq, vq, ksc, vsc, tail, dead, pooled), pleHist, each `cx_->alloc` | 1.987 GB per slot at 131,200 cells (`seq_bytes_at`, `:21`) | the same buffers made one slot at a time |
| `Context::alloc` | `mtl_rt.mm:171-185` | `memset` of the whole buffer; `exit(4)` when Metal says no; `allocated_ += bytes` | `try_alloc(bytes, zero)` that returns empty instead of exiting and can skip the `memset` |
| `Context::free` | `mtl_rt.mm:200-206` | releases the MTLBuffer and does not lower `allocated_` | a `live_` counter that `free` lowers |
| range checks | `seq_copy` `:271`, `seq_reset` `:314`, `seq_checkpoint_*` `:340/:362`, `kv_of` `:398`, `run_batch` `:699`, `seq_of` `:253` | `q > n_slots()` is refused | `!present(q)` is refused. Without the switch the two are the same, because no entry is empty |
| row binding | `run_batch` `:739-758` struct-copies each row's buffers into `rb_[s]`; `bcache_` (keyed by S) points at `rb_` | refilled before every window, for rows < S only | nothing: a retired slot's stale copies in `rb_` are never encoded (§9) |
| the driver's slots | `BSlot` `generate.cpp:9943`, `bs` `:9969` sized `o.batch`; start-up clamps `o.batch` to the window's count (`:8030-8044`) | the count is fixed for the engine's life; fewer than 2 turns `--batch` off | `bs` sized to the cap with a present flag from the window; 0 to 8 present |
| admission | `BGEN b` parsed at `:10506-10528`; the prompt is read into sequence 0, then `copy_to_slot(b)` at `:13137` | `ERR BGEN: no such free slot` for a bad or active slot | an absent slot is added here first, or refused with `ERR BGEN: no room` |
| a read that gives way | `BYIELD ys` at `:11775-11812` copies the part read into slot `ys` | not taken when the copy fails | add `ys` first when it is absent |
| idle wait | `next_line` `:9609-9616` blocks on `in_cv` with no timeout; with slots running the loop polls (`:10472-10480`) | nothing runs while idle | a timed wait (1 s) that runs the tick |
| the cache | `ConversationCache` (`conversation_cache.hpp:191-354`): `budget_` fixed at construction (`generate.cpp:8202`); `make_room`, `evict_oldest`; segments are `std::vector<uint8_t>` of 16 MiB (`conversation_buffer.hpp:125`) | the budget never changes; freed segments stay in the process (measured in the CC review) | `set_budget`; segments from `mmap` (B4) |
| the server | `self.batch` from `INFO batch_slots` (`server.py:919`); `pick_slot` `:1957`; `slots_health` `:1993`; `_pump` `:981` routes `BT`/`BDONE` and puts every other line on the control queue | the slot count is learned once | `SLOTS` lines routed by `_pump`; present and addable in `pick_slot` and `/health` |

Two facts from the parent spec that the whole design rests on (§1.1 there):
- Every command buffer is committed and waited on (`mtl_rt.mm:230-474`). Between two window calls the GPU holds
  nothing.
- No cached dispatch list holds a slot's buffers directly. Rows are rebound by struct copy before each window.

---

## 2. The switch and its settings

All of these are read only when `STRATA_METAL_SLOTS_ELASTIC=1`.

| variable | default | meaning |
|---|---|---|
| `STRATA_METAL_SLOTS_ELASTIC` | unset | `1`: the slot table can change while the engine runs. Needs `--serve --batch N` (N ≥ 2) on Metal. Not with `--batch-groups` > 1 or pipelined stages; Metal has neither today |
| `STRATA_METAL_SLOTS_IDLE_S` | 120 | an idle slot that holds nothing unique (rank 1 or 2, §4.2) is retired after this long, without pressure |
| `STRATA_METAL_SLOTS_IDLE_CACHED_S` | 0 (never) | the same for a slot whose conversation is held nowhere else. Off by default: today's slot-cache hits stay as they are |
| `STRATA_METAL_SLOTS_RETIRE_MIN_IDLE_S` | 5 | no slot is retired sooner than this after its request ended, even under pressure. This protects "solo again" and a next turn that is already on its way |
| `STRATA_METAL_SLOTS_KEEP_PRESENT` | 0 | idleness alone never retires below this many present slots. Pressure can |
| `STRATA_METAL_SLOTS_ADD_HYST_GB` | 1.0 | an add needs room for the slot plus this |
| `STRATA_METAL_SLOTS_RETIRE_HYST_GB` | 1.0 | a retire needs a deficit of more than this, on two readings |
| `STRATA_METAL_SLOTS_TICK_MS` | 1000 | the least time between two ticks |
| `STRATA_METAL_CC_GROW_S` | 10 | the cache's budget grows back only after this long of room (B4, with `STRATA_METAL_CC_MMAP` only) |
| `STRATA_METAL_CC_GROW_QUIET_S` | 30 | B4: ... and only this long after the last withdraw, eviction, retire or add's cut (§5.4's 30 s, a setting as built) |
| `STRATA_METAL_CC_FLOOR_MIB` | 2048 | A2's floor; the cache never shrinks below it except at CRITICAL |
| `STRATA_METAL_CC_MMAP` | unset | B4: the cache's segments and its checkpoints' state come from `mmap` and an eviction gives memory back (§18). Without it, step 2 of §6.2, the add's eviction (§5.3) and the growth (§5.4) are skipped |
| `STRATA_METAL_SLOTS_SIM` | unset | **test only**: a file read at each tick (and at each `slot_add`) when its mtime, size or inode changes. It holds lines `keep_gb <x>` (replaces `STRATA_METAL_KEEP_FREE_GB` in the run-time rule), `level <1\|2\|4>` (macOS's level) and `refuse_alloc <k>` (in the next `slot_add`, the k-th buffer's `try_alloc` returns empty, once; k = 1 is the first buffer, a larger k tests the buffers already made being freed). This is how a test changes the keep while the engine runs. B5 adds `event <1\|2\|4>`: each change of the file that carries it calls the dispatch source's handler with that level, from the source's own queue (§19). The main thread's reading ignores this line |
| `STRATA_METAL_SLOTS_SWAPOUT_PPS` | 1000 | B5: swap-outs above this many pages a second, on two intervals of at least 1 s running, count as WARN in §6.2 step 0. `0` turns the rule off (§19.1) |
| `STRATA_METAL_SLOTS_REFUSAL_BACKOFF_S` | 10 | after Metal refused a slot's memory, `addable` is 0 for this long (§3.1) |
| `STRATA_METAL_SLOTS_MOVE0` | 1 | B3: `0` turns off the move into sequence 0 (§4.4). A rank-3 slot then retires as rank 4, as in B2 |

A2 (`STRATA_METAL_CC_YIELD=1`) is recommended with B: it decides the start. B works without it; the start then uses
today's rule.

---

## 3. When a slot is added

### 3.1 Trigger: admission only

- **`BGEN b` for an absent slot b.** The driver calls `window_slot_add(b + 1)` before the prompt is read, so the slot's
  memory is taken before the read starts. The outcomes:
  - **1, added.** Print `SLOTS …`, then go on as for a present slot.
  - **0, no room.** The rule said no, or Metal refused. Print `SLOTS …` with `addable=0`, then
    `ERR BGEN: no room for slot b (room X MiB, a slot needs Y MiB)`, in that order. The server's pump then has
    `addable=0` before the request thread reads the ERR.
  - **After a real allocation refusal** (Metal said no while the ledger said there was room), `addable` stays 0 for
    `STRATA_METAL_SLOTS_REFUSAL_BACKOFF_S` (default 10 s; `ElasticIn::backoff`). Otherwise `BROOM` → `SLOTS addable=1`
    → `BGEN` → "no room" could repeat at once, and each loop is a new admission, so none of them counts toward the
    server's `BGEN_REFUSALS_MAX`.
  - **-1.** A programming error: `ERR BGEN: …`.
- **`BYIELD ys` for an absent slot ys.** The same add, then the copy at `:11788`. On 0 the yield is not taken, as when
  the copy fails today (`:11813`). The read goes on.
- **No eager add.** A slot is never made because memory became free, only because a request needs one. Memory that
  frees goes to the cache instead, within the limit of §5.4.

### 3.2 The rule (§5)

The rule is `addable ≥ 1`: the room for slots (R) is at least one slot's bytes plus `ADD_HYST_GB`, and macOS's level is
below WARN. The add then cuts the cache's unfilled promise by what the slot takes (§5.3).

### 3.3 Making the slot

`Window::slot_add(q)`. Pre: elastic, 1 ≤ q ≤ `n_slots()`, `!present(q)`, `!bpending_`.
1. Each buffer of `init_slots`' list comes from `cx_->try_alloc(bytes, /*zero*/ false)`. On the first empty one: free
   the buffers already made, return 0, log once per refusal streak.
2. Zero the state that is read before it is written: gst, ghist[0..1], tail, dead and pleHist. That is `seq_reset`'s
   set, about 122 MB, about 5 ms at 24 GB/s. Set `hp = 0`.
   - The K/V and pooled rows are not cleared. They are written before they are read (`window_batch.h:101`;
     `qsa_score` reads pooled rows only up to `(pos+1)/4+1`). Admission overwrites cells [0, n) and the GDN state with
     `seq_copy` from sequence 0.
   - Self-test X5 proves it: it fills the new slot's K/V, scales and pooled rows with 0xFF (a NaN as fp16 and as f32) before admission.
3. Set `owner = owners_[q-1]`, the shell kept from `init_slots`, and the owner's `ple_prev = {-1,-1}` and
   `ple_token = -1`.
4. Publish: `seqs_[q-1] = std::move(s)`, then log
   `batch slots: slot b added (1.987 GB, K/V not cleared) in N ms; present P of W, live L GB`.

**The unknown B1 measures: does the cost move to the first window?** Shared MTLBuffers are likely zero-fill-on-demand.
But the GPU may need every page of a buffer resident when a command buffer binds it. If so, the first batch window
after an add faults in the whole 2 GB, and every running row waits for it.

Self-test X3 measures it:
- the add's ms;
- the process footprint right after the add;
- the footprint and the window's ms at the first window that binds the slot, against the window before.

Decision for B6:
- If the first window stalls by more than 10 ms, the slot is made and its pages touched on a helper thread (one byte
  per 16 KB page, up to 8 threads; MTLDevice allocation is thread-safe). It is published at the next window boundary.
- If not, nothing more is needed, and §5.1's "untouched promise" applies.

---

## 4. When a slot is retired

### 4.1 Never

A slot is never retired when it is:
- active;
- `partial`, holding a read that gave way;
- `admit_slot`, being read into;
- named by a `BGEN` or `BYIELD` line still waiting in `in_lines` (scanned under `in_mu` before each retire);
- idle for less than `RETIRE_MIN_IDLE_S`.

### 4.2 Which one: four ranks, then least recently used

| rank | the idle slot | what retiring it loses |
|---|---|---|
| 1 | holds nothing: `!cached`, or `ids` empty | nothing |
| 2 | its conversation is held elsewhere, either:<br>- in sequence 0's live conversation (`live` starts with `ids`), only when `live_ok` and only at sites (a) and (b): during a prompt read (site c) `live_ok` is false (`generate.cpp:11306`) and sequence 0 is being overwritten, and during a solo decode (site d) it is the running request's;<br>- in a parked entry (`conversations.best(ids).tokens ≥ ids.size() - 1`);<br>- in another idle slot whose `ids` start with this one's | nothing |
| 3 | its conversation is held only here, and sequence 0 may take it (§4.4) | nothing: it becomes the live conversation. The previous live one is parked by the normal park, if the cache takes it |
| 4 | its conversation is held only here, and sequence 0 may not take it now | the slot cache. Its next turn reads its prompt again: about 12 to 37 s for 20K to 60K tokens at 1,600 tok/s |

Within a rank the slot idle longest goes first. The driver tracks idle time in a Metal-only side vector
`idle_since`, stamped:
- when the slot is added;
- at every `BDONE` (the request in the slot ended);
- at every `BADM 0` (a `BGEN` admission that ended at once).

Comparing `active` between ticks is not enough: a slot that never went from active to idle, or a request that starts
and ends between two ticks, would keep an old stamp, and `RETIRE_MIN_IDLE_S` would not protect it. Each stamp is one
Metal-only line beside the `BDONE`/`BADM` print (§11).

### 4.3 When

- **Pressure** (§6.2, step 3): one slot per tick, the best-ranked first, while the deficit lasts. All four ranks are
  allowed.
- **Idleness, with no pressure:**
  - ranks 1 and 2 after `IDLE_S` (120 s);
  - ranks 3 and 4 only after `IDLE_CACHED_S`, which is off by default;
  - one per tick, while more than `KEEP_PRESENT` are present.

  The memory goes back to macOS and other programs, the VM for one. The ledger keeps it promised to slots (§5.4), so
  the cache does not take it.

### 4.4 Parking the conversation first: the move into sequence 0 (B3)

The cache can only park sequence 0. A slot's shell owns no QSA states (`qsa_alloc` is 0, `generate.cpp:4573-4582`), so
`window_kv_of` never finds a slot's K/V for a snapshot. The design therefore does not snapshot a slot. It moves the
slot's conversation into sequence 0, with the same steps a request takes when it continues from a slot
(`slot_source`, `:11194-11228`):
1. `park_current(0)` parks the live sequence-0 conversation. This is the switch-time park every new request does. It
   keeps its rules: the minimum tokens, `drop_superseded`, `make_room` within the current budget, and the RAM-floor
   guard. Under pressure the budget is low, so this park may evict older entries or be skipped. Then the old live one
   is lost, which is no worse than what the next request would do.
2. `copy_from_slot(b, nullptr)`: the slot's K/V and state go into sequence 0. It also calls
   `conversations.limit_reuse(0)` itself.
3. Then:
   - `live = bs[b].ids`;
   - `live_imgs.clear()`;
   - `checks = std::move(bs[b].checks)`, with each one's `used = ++check_clock`;
   - `cvec_cached = bs[b].cvec`;
   - `live_ok = true`;
   - `tail_ckpt_len = -1`.
4. `window_slot_retire(b + 1)`.

If step 1 fails, nothing moved, and the slot retires as rank 4 (its line says "the move failed"). If step 2 fails,
sequence 0 holds nothing, and the next request reads its prompt.

**When sequence 0 may take it:** only at a tick in the main loop between lines (sites (a) and (b) of §6.1). Not while a
prompt is being read (site (c)) or a solo decode runs (site (d)): there a slot held only here is rank 4. And only
when the move loses no newer conversation (`elastic_seq0_may_take`, `metal/src/engine/elastic_driver.h`), which is
any of these:
- nothing is live (`!live_ok` or `live` empty);
- the live conversation is older than the slot's (`live_used < idle_since[b]`). `live_used` is stamped at every
  request's `DONE`, and a move sets it to the moved conversation's own `idle_since`, not to the time of the move;
- the conversation cache will park the live one (it is enabled and `wants(live.size())`: the minimum tokens);
- another present slot holds the live one (running or idle, its `ids` start with `live`).

**As built (B3), this differs from the first design.** The first design had only `live_used < idle_since[b]`. That
alone almost never holds: every request's `DONE` refreshes `live`, and solo-again leaves the last request's
conversation live. So B3 would almost never run. The move always does the normal park first (step 1), as the
`slot_source` path does, so the three added cases lose nothing that a next request would not lose too. The
park can still be skipped (the RAM floor, or a conversation larger than the budget). Then the live one is lost,
which is what the next request's switch would do.

**The draft layer.** Its K/V is whatever it held before. This is exactly the state the `slot_source` path leaves, so
this move adds nothing new. Drafts are verified, and the answers do not depend on them (`batch_e2e.py` `drafts`
stage). At worst fewer drafts are accepted on that conversation's next turn.

**Cost:** one park (about 100 to 300 ms for a large conversation, unmeasured) plus a slot-to-0 copy (10 to 20 ms for
0.85 GB). Running slots wait meanwhile, so it happens only at rank 3, at most one per tick.

### 4.5 Making the retire

`Window::slot_retire(q)`. Pre: elastic, `present(q)`, q ≥ 1, `!bpending_`.
1. Free every buffer of the Seq (`free_seq`, `:193`). `live_` drops by `seq_bytes_at(max_cells_)`.
2. `seqs_[q-1].reset()`.
3. Log `batch slots: slot b retired (idle N s, <rank's reason>); present P of W, live L GB`.

The driver then clears `bs[b]`: `cached = false`, `ids.clear()`, `checks.clear()`. It then prints `SLOTS …`.

---

## 5. The memory accounting: the fit rule at run time

### 5.1 One reading, everything held is in it

A tick takes one `mem_reading()` (`window.cpp:1326`), changed in two ways:
- `allocated := cx_->live()`;
- `keep_gb` taken from the sim file when one is set.

This is the same reading the start rule uses. The cache guard's own reading (`sample_host_memory`, which counts only
the file cache above its floor) stays as it is for parks (parent spec §5, "two readings").

`mem_reading` also folds `g_host_reserve` (A2's cache budget) into `am.host_reserve`. The run-time ledger ignores that
field: the cache's unfilled part is U below, and the held part is already in the reading. Counting `host_reserve` as
well would count U twice.

What is already held is inside this reading: the slots present, the cache's bytes, the row cache and the arena. So,
unlike at start, only what was promised and not yet taken is added on top:
- **U**, the cache's unfilled budget: `max(0, B − Hc)`, with budget B and held bytes `Hc = conversations.bytes()`.
- **Us**, the K/V not yet touched in present slots: `Σ max(0, per − touched_q)`, with `touched_q = 122.5 MB + 14,208 B ×
  (the highest cell written)`. It is 0 when slots are cleared or touched at add (today's `alloc`, or B6's helper). It
  counts only if B1 shows lazy pages. It is the same ledger term C1 needs later.

The terms, with A = available, K = keep, P = the n-gram reserve (`arena_ple_reserve`, 0.5 GB), M = 1 GB margin, F =
footprint, L = live Metal bytes, W = wrapped pack bytes, and Fl = the cache floor (0 at CRITICAL):

```
free_ram  = A − K − P − M − Us                                  (only with a reading, A > 0)
free_anon = footprint_cap − (base + P + M + Us)                 base = wrapped ? max(F, L − W) : max(L, F)
free_res  = resident_cap − (L + P + M)                          (wrapped only; L already counts every slot in full)
free      = min of the above                                    (bind: which term)
slack     = free − U                                            (≥ 0: everything held and promised fits)
room      = free − max(0, Fl − Hc)  [+ max(0, Hc − Fl) with STRATA_METAL_CC_MMAP]   (what slots may take)
addable   = level ≥ WARN ? 0 : clamp(floor((room − ADD_HYST) / per), 0, absent)
```

Us is counted twice when `base = L − W` binds the anonymous term, because L already counts every slot in full. That
also errs toward fewer slots only.

P is counted although the row cache may already hold part of it. That bias is conservative, at most 0.5 GB. The resident
and anonymous caps are the start rule's own (`arena_budget.h:84-101`). A streamed engine's arena is filled once and held,
so no `arena_min` is added at run time.

### 5.2 Priority: the ledger's order

What has the strongest claim on memory, first to last:
1. running slots, which are never cut;
2. a new admission;
3. idle slots' caches;
4. parked conversations above the floor;
5. the floor itself, given up only at CRITICAL.

So:
- an add may take the cache's whole unfilled budget, and with B4 parked bytes above the floor;
- pressure takes from the cache first and from idle slots second.

**A temporary inversion before B4.** Without `STRATA_METAL_CC_MMAP`, evicting a parked conversation frees nothing back
to macOS (its segments are `std::vector`s; parent spec `METAL_ELASTIC_SPEC.md:37`). So B2 under pressure withdraws the
unfilled budget and then retires idle slots, rank 4 included, while parked conversations above the floor stay. That
puts idle slots' caches (3) below parked conversations (4) for as long as B4 is not built. B4 restores the order: evict
down to the floor first (§6.2 step 2), retire second.

### 5.3 What an add does to the cache

The slot takes `per` bytes. The cache keeps at most what is left free:

```
B' = Hc + max( max(0, Fl − Hc), min(U, free − per) )
```

With `STRATA_METAL_CC_MMAP` and `free < per + ADD_HYST`, the cache first evicts `per + ADD_HYST − free` bytes of parked
conversations, oldest first and never below the floor. It then sets the budget as above.

### 5.4 The cache grows back

Target: `T = min(Cmax, Hc + max(0, free − absent × per − ADD_HYST))`. Absent slots keep their claim, so the cache grows
only into memory beyond what every slot up to the cap would need.

B rises to T only when all of these hold:
- T ≥ B + 256 MiB on every reading for `CC_GROW_S` (10 s);
- the level is NORMAL;
- nothing was retired or withdrawn in the last 30 s.

It never grows above `--conversation-cache-mib` (Cmax).

**Why the budget does not shrink just because slots are absent.** At start with A2, the cache got exactly the room
beside the slots that fit, and the absent ones did not fit. Taking it back would undo A2. The cache yields only on an
add (§5.3) and under pressure (§6.2).

### 5.5 The numbers today

Rows 1 and 2 are A2's run under the stand-in (`STRATA_METAL_KEEP_FREE_GB=42.6`; 56.0 GB available after loading and
before the slots, so about 48.05 GB once the 4 slots hold their 7.95 GB). Row 3 is the real VM with the default keep
(20.6 GB = 15% of 137.4 GB) and no stand-in: 7.1 GB available with 8 slots and the VM.

| moment | keep | free | U | slack | room | addable | what happens |
|---|---|---|---|---|---|---|---|
| after start: 4 of 8 made, cache 3.96 GB, held 0 | 42.6 (stand-in) | 3.95 | 3.96 | ≈ 0 | 3.95 − 2.15 = 1.80 | 0 | nothing (the 5th slot did not fit at start either) |
| the VM stops (+22 GB available) | 42.6 (stand-in) | 25.95 | 3.96 | 22.0 | 23.8 | min(4, 11) = 4 | 4 slots added at the next 4 admissions, each 1.987 GB; the cache keeps its 3.96 GB; afterwards T = min(17.18, 0 + 25.95 − 7.95 − 0 − 1) = 17.0, so the cache grows to 17.0 GB after 10 s |
| the VM starts beside 8 slots (5 running, 3 idle); cache 4.29 GB, held 3.0; 7.1 available | 20.6 (default) | −15.0 | 1.29 | −16.3 | — | 0 | (1) withdraw: B' = 3.0, slack −15.0; (2) skipped without MMAP, else evict 0.85 down to the 2.15 floor; (3) retire the 3 idle slots over 3 ticks, slack −9.0; then "pressure with every remaining slot running: admissions stop". The 20.6 GB keep absorbs the 9 GB |

The arithmetic is in `arena_budget_test` case (i) (§13).

---

## 6. Pressure: signals, the tick, and the order of response

### 6.1 The tick

One function, `elastic_tick(site)`, on the main thread. It runs at most once per `TICK_MS`, or sooner on a level change
from the dispatch source (B5). Its four sites:
- **(a) after every `batch_step()`** in the main loop (`:10476`), that is at a window boundary. The window is committed
  and the GPU is idle.
- **(b) the idle wait.** `next_line` becomes `wait_for(1 s)` in a loop that runs the tick on each timeout. This is a
  Metal-only branch inside the lambda (§11). The wait **releases `in_mu` before it calls `elastic_tick`** and takes it
  again after: the tick scans `in_lines` under `in_mu` (the rank checks, the `BGEN`/`BYIELD` protection), so calling
  it with the lock held would deadlock. B5 adds the dispatch handler's `in_cv.notify_all()`, which wakes it at once.
- **(c) a prompt read's chunk boundary**, after the `in_lines` scan at `:11768-11782`. Here a retire is allowed for
  every slot but the read's (`admit_slot`, `ys`), and the sequence-0 move of §4.4 is not.
- **(d) the solo decode's window boundary.** A request alone takes the solo `GEN` path (`server.py:1643-1653` sends
  `GEN` when no slot is busy and nobody waits), and its whole decode, tens of seconds to minutes, runs inside the `GEN`
  handler until `DONE`. It never returns to the main loop and never reaches sites (a) to (c). So the tick also runs at
  the end of each round of that loop (`generate.cpp` ~:12943, after `p += a + 1`), after the round's commit. On Metal
  the commit is synchronous (`Verifier::wait_commit` returns at once), so no command buffer is in flight there. Site (d)
  is limited:
  - rate-limited by `TICK_MS` like the others (a round is 10 to 40 ms; the tick's cost is one reading, about 10 µs);
  - only step 1 (withdraw), with B4 step 2 (an eviction touches no slot and no sequence) and the growth (a budget
    only), and the retirement of present idle slots of ranks 1, 2 (not through the live conversation) and 4;
  - no `slot_add`, no sequence-0 move (rank 3), and sequence 0 is never touched: it is the running request's.

It also runs at once, outside the rate limit, on `BROOM` (§8.1).

### 6.2 Response, in order (each step only if the one before did not clear it)

0. **Read.** Take one reading (§5.1) and the level: the max of `kern.memorystatus_vm_pressure_level`, the dispatch
   source's last level (B5) and the sim file's `level`. A rise of the cumulative swapouts alone says nothing: this Mac
   showed 73.7M of them over 9 days of uptime while its level read 1. As built (B5, §19.1): their rate counts as WARN
   when it is above `STRATA_METAL_SLOTS_SWAPOUT_PPS` (1,000 pages/s) on two intervals of at least 1 s running. The
   measured background rate was 0.
1. **Withdraw** (free and reversible), if `slack < 0` on this one reading. Set
   `B' = max(Fl, Hc + max(0, free))`: the cache's unfilled budget is cut to what is free. Nothing is evicted and no
   memory moves.
2. **Evict** (only with `STRATA_METAL_CC_MMAP`), if the gate below holds. Evict
   `min(Hc − Fl, −slack')` bytes of parked conversations, the oldest unpinned first.
3. **Retire** one idle slot per tick, ranked by §4.2, if the gate still holds after step 2.
4. **Nothing left:** every remaining slot is running. Admissions stop: `addable = 0`, and the server neither
   promotes a solo request nor claims an absent slot (§8.2). The engine logs once per episode:
   `pressure with every remaining slot running: X GB beside the keep (K GB): admissions stop until it clears`. The keep
   absorbs the rest. Nothing is cut.

**The gate for steps 2 and 3:**
- `slack' < −RETIRE_HYST` on two readings at least 1 s apart, with no reading between them without a deficit (any
  reading without one resets the count: `ElasticGate`), or the level ≥ WARN on one reading.
- At CRITICAL, Fl = 0 for the plan: after the idle slots, the cache may give up its floor too, down to its pinned
  bytes. It never reaches a budget of 0: `set_budget` clamps the budget to at least the bytes it still holds and at
  least 1 byte (§11), so `enabled()` stays true and every park path keeps working (a park that does not fit is
  skipped).

**Back to normal:** `slack ≥ 0` and the level NORMAL. The gate's two-reading counter was already reset by the first
reading without a deficit.

### 6.3 Why it does not flap

- An add needs `room ≥ per + 1 GB`. A retire needs `slack < −1 GB`. A retire frees `per`, which leaves
  `slack < per − 1 GB`. The next admission's `room` is then below `per + 1 GB` unless memory really rose by more than
  about 2 GB.
- The cache regrows only after 10 s of room, and not within 30 s of a withdraw or retire.
- Step 1 can run on every tick and costs nothing.

### 6.4 The signals on macOS

The parent spec §1.4 surveyed them. B uses:
- `mem_reading()`: microseconds, already used at start;
- `sysctlbyname("kern.memorystatus_vm_pressure_level")`: 1 normal, 2 warn, 4 critical. Read 1 on 2026-10-16;
- `host_statistics64` `swapouts` and `compressor_page_count`: logged in each `SLOTS` line's tail and on `/health`. The
  count itself is not pressure; from B5 the swapouts' rate is (below);
- **B5:** `dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0, NORMAL|WARN|CRITICAL, q)` on a private serial
  queue. Its handler stores the level in a `std::atomic<int>` and calls `in_cv.notify_all()`. Nothing else: it never
  touches engine state. It is registered only with the switch on. As built (§19): the handler also stores the
  event's time and a count, and takes `in_mu` around nothing before the notify, so a wake between the idle wait's
  predicate and its sleep is not lost. The tick runs outside its rate limit when the count moved;
- **B5, the swapout rate** (§6.2 step 0): `host_statistics64`'s `swapouts`, read in each tick's reading, counted as
  WARN above 1,000 pages/s on two intervals of at least 1 s running (`ElasticSwapRate`, §19.1).

`os_proc_available_memory` is iOS-only (`API_UNAVAILABLE(macos)`). The keep stays `max(7 GB, 15% of RAM)` = 20.6 GB.
A smaller keep, now that the engine can give memory back, is a later measured change.

---

## 7. The driver (`src/program/generate.cpp`, every change Metal-only)

### 7.1 Start

- With the switch, `init_slots` keeps every shell as an owner: `owners_[0..want)`, where `want` = min(`--batch`, 8).
- `seqs_` is sized `want`: the rule's count present at the front, `nullptr` after them.
- It returns the count present, which may be 0 or 1. The verifier keeps every `want` shell (Metal branch,
  `verify.cpp:2772`). The driver keeps `o.batch = want`, `bs` sized `want` and `bslot_ss[0]` with `want` shells
  (`:8030-8044`), so `--batch` stays on with 0 or 1 present.
- **0 or 1 present at start.** Today `init_slots` returns early when `fit < 2` (`window_batch.inc:183-189`), and
  `verify.cpp:2770-2775` clears `slots_` when `got < 2`. Then `rb_` is never sized, the owners and their `ple_prev` are
  never set, and a later `slot_add` fails in `run_batch` with "the batch row bindings are not set". The elastic path
  therefore does the table's set-up whatever count is present: `rb_` sized (36/12), `owners_[0..want)` kept with
  `ple_prev = {-1,-1}`, `seqs_` sized `want`, and the verifier's elastic branch keeps every shell and `slot_sp_` for
  each.
- `INFO` (the Metal block at `:9706-9715`): `INFO slots_elastic=1 slots_present=<decimal mask>`; `batch_slots=` is the cap.
- The cache keeps A2's start budget. The driver keeps `cc_floor` and `cc_max = --conversation-cache-mib asked` for the
  ledger.

### 7.2 Control lines (Metal-only, only answered when elastic)

- `BROOM`: run the tick now and print a `SLOTS` line. It is handled in the main loop beside `BSTOP` (`:10485`) and in
  the read loop's `in_lines` scan, so it is answered during a read too.
- `SLOTS present=<mask> addable=<n> room_mib=<x> cache_mib=<B> held_mib=<Hc> level=<1|2|4> pressure=<0|1>
  swapouts=<n>`: printed after every add, retire or budget change, on `BROOM`, and on any tick where `addable` or the
  level changed. Only the main thread prints, so lines never interleave.

### 7.3 The state the driver adds (Metal-only, beside `bs`)

- `std::vector<Clock::time_point> idle_since(want)`;
- the last tick's active mask;
- the gate's two-reading counter;
- the last withdraw or retire time;
- `live_used`: when sequence 0's live conversation last ran a request.

`BSlot` itself does not change.

---

## 8. The server (`serve/server.py`) and `/health`

Everything here is keyed on `INFO slots_elastic=1`. An engine without the switch never prints it, so these paths never
run then.

### 8.1 State and lines

- `slot_present[b]`, `slot_addable`, `room_mib`, `cache_budget_live`, `mem_level` and `pressure`.
- They are set at READY from `INFO slots_present`, then from every `SLOTS` line.
- `_pump` routes `SLOTS ` lines like `BT`/`BDONE`: they are applied under `slot_cv` and never reach the control queue.
- A slot that goes absent has its `slot_held[b]` cleared, and `notify_all` wakes the waiters.
- `absent_claims`: absent slots claimed by a `BGEN` not yet confirmed by a `SLOTS` line. They are taken off `addable`,
  so two requests never count on one add.

### 8.2 Choosing a slot

**`pick_slot`, elastic, in this order:**
1. a present free slot holding a prefix of the prompt;
2. a present free empty slot;
3. an absent slot, when `addable − absent_claims > 0`. It costs memory but keeps the other slots' caches;
4. the present free slot used least recently;
5. none.

**`ERR BGEN: no room`:**
- set `addable = 0`, send `BROOM`, and wait on `slot_cv` like a request with no free slot (FIFO with D1);
- it does not count toward `BGEN_REFUSALS_MAX`, so it never ends in a 503;
- no `_park_slot`.

**Solo promotion.** `others()` (`:1656`) is true only when, besides text waiting, the capacity is at least 2. Capacity
= present free + (`addable` − `absent_claims`): one slot for the promoted request and one for the waiter. Otherwise the
solo request runs on and the waiter waits in order. This is what keeps a running solo request from being stopped into
a slot it cannot get.

**No slot can come** (`_no_slot_coming`, added after the B2 review). The state: no slot present, none busy (no add
claimed, no read parked by `BYIELD`, none parked after a refusal), and `addable − absent_claims = 0`. A daily build
reaches it: `KEEP_PRESENT` is 0, so idle retires bring present to 0, and a deficit or WARN reading sets addable 0.
Nothing will then free or add a slot, perhaps for as long as the memory stays taken. So the oldest request waiting
(D1: no earlier ticket waits for a slot) goes to the solo path:
- in the `alone` decision, even with others waiting for the control lines;
- from the wait for a slot: it leaves `admitting` and the slot queue, and goes solo with the control lines it holds.

The requests behind it wait their turn for the control lines, so they follow on the solo path one at a time, in
arrival order. Nothing changes while a request with pictures waits for the slots to drain (EN2: it goes first). Once
the engine says `addable > 0` again, the slot path comes back.

**The race.** `addable` can fall between the server's look and the engine's `BGEN`. Then a promoted request waits for a
slot with its state live in sequence 0. If another request takes sequence 0 meanwhile, that state is parked when the
cache takes it, and it is restored at the promoted request's `BGEN`. Under a withdrawn budget the park can be skipped
(`make_room` refuses); the promoted request then reads its prompt again at its `BGEN`. Either way the request is
delayed, never cut, and its answer is the same; only how much later it comes differs.

### 8.3 `/health` (and `/metrics`)

`slots_health` adds, only when elastic:

```
"slots": {"max": 8, "present": 5, "busy": 3, "free": 2, "absent": 3, "addable": 2, "waiting": 0, "admitting": 1,
          "elastic": true, "room_mib": 4321, "pressure": "normal|deficit|pressure|warn|critical",
          "added": 7, "retired": 4},
"conversation_cache": {"budget_mib": 3000, "configured_mib": 16384, "held_mib": 2900, "floor_mib": 2048}
```

- `free` counts present slots only.
- `addable` is the engine's figure less `absent_claims`.
- D2's capacity is `free + addable`.
- `/metrics` `slots_view` shows absent slots as `{"slot": b, "state": "absent"}`.
- Without elastic, `/health` keeps D1's keys exactly.

---

## 9. Races (changes happen between windows only)

| # | what could race | why it cannot |
|---|---|---|
| R1 | the GPU using a slot's buffers | Every command buffer is committed and waited on before `run`, `run_batch` or `commit` returns (`mtl_rt.mm:230-474`; `commandBufferWithUnretainedReferences`, nothing kept). Add and retire run on the main thread, never inside those calls, and refuse while `bpending_` |
| R2 | cached dispatch lists | `bcache_[S]` points at `rb_[s]` vectors, which are never resized (`window.cpp:375`). Before each window `run_batch` refills rows `s < S` from the rows' current sequences (`:739-758`). A retired slot's stale handles in `rb_` are never encoded, because only rows < S are |
| R3 | host threads | `CopyJobs` threads are joined inside `seq_copy` (`:53-72`). The R1 PLE-ahead helper reads the n-gram table and sequence 0's tokens only (`ple_ahead.h:11`). The stdin reader only queues lines. The watchdog reads progress atomics. The streamed arena's helper runs inside a committed command buffer (`at_cut`). None of them touches slot buffers or the table |
| R4 | pointers handed out | `WindowKv` (`kv_of`) is used inside one park, restore or snapshot call on the main thread, and nothing keeps it across calls. The driver holds no slot buffer pointer |
| R5 | the driver's own slot state | A slot that is active, `partial` or `admit_slot` is never retired. Neither is one named by a `BGEN` or `BYIELD` waiting in `in_lines` (scanned under `in_mu` just before the retire), or one idle for less than 5 s |
| R6 | engine and server | `SLOTS` is advisory, and the engine decides at `BGEN`: an absent slot is added, or refused with "no room". A retire never meets a `BGEN` already parsed, because both are on the main thread. A `BGEN` still queued protects its slot (R5). A stale `addable` costs at most one refusal and a wait |
| R7 | the cache | `set_budget` and evictions run on the main thread at ticks, and a tick runs only at sites (a) to (d) of §6.1: after `batch_step()`, in the idle wait with `in_mu` released, at a prompt read's chunk boundary, and at a solo decode's round end after its commit. None of them is inside `park_current`, a restore or a snapshot, because those run to completion on the same thread. Site (d) only withdraws and retires idle slots (ranks 1, 2, 4); it never touches sequence 0 or the cache's entries except through `set_budget` |
| R8 | the dispatch handler (B5) | It writes an atomic and notifies a condition variable. That is all |
| R9 | the verifier | `slot_sp_` is indexed by slot and stays valid through a retire. Admission sets it again (`set_slot_sampling`, `:13141`) |
| R10 | pictures and #879 | The slots are text-only, unchanged. After `nan_flush` the cached slots are cleared (rank 1), and running ones are tainted as today |
| R11 | sequence 0 during a read or a solo decode | The §4.4 move runs only at sites (a) and (b), never at (c) or (d) |
| R12 | a hook aimed at an absent slot's session | `window_seq_of` returns -1 for a session it does not know, and the shared hooks (`conversation_state.cpp:172/198` checkpoint save and restore, `session.cpp:158` `session_zero`) treat -1 as sequence 0. A checkpoint, reset or `session_zero` aimed at an absent slot's shell would then act on the live sequence. So `window_seq_of` tells the two apart: a session that owns an absent slot (known, not present) makes it print the slot and abort, rather than fall through to sequence 0. No Metal caller does this today; the abort makes a future one loud. `Window::seq_of` itself returns -1 for it (it scans present slots only), and `Window::owner_absent(ss)` says which case it is |

---

## 10. The default path: the switch unset

- `seqs_` is filled exactly as today, with no empty entry. Every `!present(q)` check is then the same as
  `q > n_slots()`, so every refusal and every success is unchanged.
- `Context::free` lowers a new `live_` counter that nothing reads. `allocated()` is unchanged, so the start rule, the
  arena and every log figure are unchanged. `alloc` keeps its `memset` and its `exit(4)`.
- `next_line` keeps its untimed wait. No tick runs, no sysctl is read, no dispatch source is made, and the sim file
  is never opened.
- No `INFO slots_elastic`, `SLOTS` or `ERR BGEN: no room` line. `BROOM` is never sent. The server's elastic paths and
  `/health` keys are off, and D1's `/health` is unchanged.
- `ConversationCache::set_budget` is never called, and the segments stay `std::vector` (B4 has its own switch).
- The checks:
  - the self-test with the switch unset gives today's PASS with the same check count (51);
  - the server's existing tests pass (491, 15 modules, as D1 recorded);
  - `batch_e2e.py parity` at 4 equals its goldens;
  - the start log's slot lines are the same apart from times and memory figures;
  - the unifdef diff of every shared file is empty.

---

## 11. Files touched, and the guard each change sits under

| file | shared? | change | guard |
|---|---|---|---|
| `metal/src/mtl_rt.h`, `metal/src/mtl_rt.mm` | no (Metal build only) | `live()`, `live_`, `try_alloc(bytes, zero)` | none needed |
| `metal/src/engine/window.cpp` | no | `present(q)`, `owners_`, `slot_add`, `slot_retire`, `slot_room`, the reading with `live()` and the sim file; B5's pressure source | none needed |
| `metal/src/engine/window_batch.inc` | no | `init_slots` (elastic table), the `present` checks, the add and retire bodies, self-test section X, the hooks | none needed |
| `metal/src/engine/window_batch.h` | no (included under Metal only) | `window_slots_elastic`, `window_slot_present`, `window_slot_add`, `window_slot_retire`, `window_slot_room` | none needed |
| `metal/src/engine/arena_budget.h` | no | `ElasticIn`, `ElasticPlan`, `elastic_plan()` (§5, pure arithmetic), `ElasticGate` (the two-reading counter, pure) | none needed |
| `metal/tests/arena_budget_test.cpp` | no | case (i) | none needed |
| `src/program/generate.cpp` | **yes** | §7: the start block (inside the existing guard at `:8023`); the INFO line (existing guard `:9706`); `BGEN`/`BYIELD` add; `BROOM`; the tick and its side state; the tick at site (d) in the solo decode loop; the `idle_since` stamps beside each `BDONE` and `BADM 0`; `next_line`'s timed wait | each its own `#if defined(STRATA_GPU_METAL)` block; the unifdef diff must be empty |
| `src/core/verify.cpp` | **yes** | keep every shell when elastic, also with 0 or 1 present (inside the existing Metal branch, `:2760-2779`) | the existing guard |
| `include/strata/core/conversation_cache.hpp` | **yes** | `SetBudget set_budget(size_t target)`, `budget()`, `configured()`, and the `retain` guard below | `#if defined(STRATA_GPU_METAL)` around the members and the guard |

**The `set_budget` contract** (it must terminate and must never leave `budget_ < bytes_`):
1. If `bytes() > target`, drop `reuse_` first.
2. While `bytes() > target`, call `evict_oldest()`; **stop as soon as it returns false** (only pinned entries are left).
   A loop on `bytes() > budget_` alone would never end once only pinned entries remain, and would hang the main thread
   at a tick.
3. Set `budget_ = max(target, bytes(), 1)`. The floor is the pinned bytes, and the budget is never 0, so `enabled()`
   stays true.
4. Return `{freed, budget_}`: the bytes freed and the budget in effect, which may be above the target.

And `retain()` gets the guard `bytes_ <= budget_ &&` before `candidate.bytes() <= budget_ - bytes_`
(`conversation_cache.hpp:225`). Without it the `size_t` subtraction wraps when `bytes_ > budget_`, and retained K/V
would be accepted with no limit at all: the opposite of a memory cut. With the clamp in step 3 this cannot happen
through `set_budget`; the guard is there anyway, as `make_room` (`:266-275`) and `can_fit` already have theirs.

`conversation_cache_test` gets the case: a pinned entry larger than the target, then `set_budget(0)`; it terminates,
`budget() >= bytes()`, `budget() >= 1`, `enabled()` is true, and a following `retain()` of a large candidate is
refused.
| `include/strata/core/conversation_buffer.hpp` | **yes** | B4: `Segment` as `std::vector<uint8_t, MmapAlloc>` when `STRATA_METAL_CC_MMAP=1` (runtime choice inside a Metal-only allocator: `mmap(MAP_ANON)` / `munmap` for ≥ 1 MiB, `operator new` below). As built (§18): `ConversationSegmentAlloc`, and `ConversationBytes` for a checkpoint's state too | `#if defined(STRATA_GPU_METAL)` |
| `include/strata/core/conversation_cache.hpp` (B4), `src/core/conversation_copy.hpp`, `src/core/conversation_file.cpp`, `src/core/conversation_file_test.cpp` | **yes** | B4 as built (§18): `ConversationCheckpoint`'s five byte arrays as `ConversationBytes`, `pinned_bytes()`; `copy_beating` and the session file's `vec` take any allocator | `#if defined(STRATA_GPU_METAL)` |
| `src/core/conversation_cache_test.cpp` | **yes** | `set_budget` cases | `#if defined(STRATA_GPU_METAL)` |
| `serve/server.py`, `serve/test_parallel_elastic.py` (new) | Python (both backends) | §8 | keyed on `INFO slots_elastic=1`, which only a Metal engine with the switch prints |
| `metal/tools/batch_e2e.py` | no | stage `elastic` (§13.2) | none needed |

**B1 touches no shared file.** B2 touches `generate.cpp` and `verify.cpp`. B4 touches the two cache headers and their
test.

---

## 12. Build steps

| step | what | gate (tests) | engine time |
|---|---|---|---|
| **B1** (today) | `live`/`try_alloc`; the table with empty entries; `present`; `slot_add`/`slot_retire`; `elastic_plan` + `ElasticGate`; self-test X; hooks. Without driver changes the driver never sees an absent slot (§13.1) | `arena_budget_test` (i); self-test with the switch (X) and without (unchanged); no shared file touched | under 1 min of engine time per start (self-test 23 s + load), 2 starts in one pause |
| **B2** | the driver (§7: start with 0 to 8 present, add at `BGEN`/`BYIELD`, the tick at its 4 sites, idle retire ranks 1-2, pressure: withdraw + retire ranks 1, 2, 4, `SLOTS`/`BROOM`, the `idle_since` stamps); the server (§8); `ConversationCache::set_budget` (withdraw only, with §11's contract and the `retain` guard) | `conversation_cache_test` (the pinned case of §11); fake-engine tests (`serve/test_parallel_elastic.py`, no GPU); `batch_e2e.py elastic` (§13.3) with the sim file; unifdef for `generate.cpp`, `verify.cpp`, `conversation_cache.hpp` | one pause of at most 10 min |
| **B3** | rank 3: the conversation moved into sequence 0 before retiring (§4.4) | `batch_e2e.py elastic` part 4: the moved conversation's next turn continues from the live one (`cached_tokens` = its length) and equals its replay. As run (`elastic3`, 17.3): it equals the same turn continued from its slot, which reads from the same point; the replay alone reads from one token later | in B2's stage |
| **B4** | `STRATA_METAL_CC_MMAP`: mmap'd segments; eviction in §5.3 and §6.2 step 2; the cache grows back (§5.4) | `conversation_cache_test` with a lowered and raised budget; a CPU-only probe: the footprint drops by the evicted bytes within 1 s (the CC review's test, with mmap). As built (§18): also `batch_e2e.py elastic4` on the real weights | none (as built: two pauses, 313 s for `elastic4` and 127 s for the self-test) |
| **B5** | the dispatch memory-pressure source; a swapout rate rule, if the measured background rate allows one | unit: the handler sets the atomic and notifies, by injecting the event (the handler called directly with each level). Not `memory_pressure -S -l warn`: it simulates pressure system-wide, so every process reacts (the UTM VM and the live engine among them), and it likely needs root. The sim `level` path is already in B2. As built (§19): also `pressure_source_test` (the real source and the sim file's injector), `arena_budget_test` (m1)-(m9) for the swapout rule, and `batch_e2e.py elastic5` and `elastic13` on the real weights | none (as built: the pauses in §19) |
| **B6** | only if B1's X3 shows a first-window stall: the slot is made and touched on a helper thread, then published at a window boundary | self-test X3 again: the first window after an add within 10% of the one before | under 1 min |

After B: C1 (slots sized to their conversation) reuses the `Us` term and the add/retire paths. D2 reads `/health`
`free + addable`.

---

## 13. The first testable step: B1, with its tests

B1 is small: about 300 lines in `metal/` and one test case. It needs no driver change. With the switch on, B1's
`init_slots` still returns 0 when fewer than 2 fit, and today's driver uses only the slots made at the front (it sizes
`bs` to `min(verifier, window)`, and the verifier keeps `made` shells in B1). So no running engine ever sees an absent
slot, and only the self-test adds and retires.

### 13.1 What B1 builds

- `mtl::Context::live()`, `try_alloc(bytes, zero)` (`mtl_rt.h/.mm`).
- In `Window`:
  - `owners_` and `seqs_` sized `want` with the switch **inside the self-test only**, the slots made at the front.
    Outside it, B1's table is the slots made, as today: the driver frees the shells beyond `got`
    (`generate.cpp:8040` `bslot_ss[0].resize`), so `owners_` entries for slots not present would dangle, and in B1
    nothing outside the self-test can add a slot. B2 keeps every shell (§7.1) and then sizes the table `want` always;
  - `present(q)`, which replaces `q > n_slots()` in the 8 checks of §1;
  - `seq_of` and `kv_of` scan present slots only (never an absent entry's owner), and `owner_absent(ss)` (R12);
  - `slot_add`, `slot_retire`, `slot_room` (the §5.1 reading plus `elastic_plan`), refused without the switch;
  - the sim file (`STRATA_METAL_SLOTS_SIM`: `keep_gb`, `level`, `refuse_alloc`), read by `slot_room` and `slot_add`
    when its mtime, size or inode changes, because X6 and X7 need it.
- The hooks (`window_batch.h`): `window_slots_elastic`, `window_slot_present(q)`, `window_slots_present()`,
  `window_slot_add`, `window_slot_retire`, `window_slot_room`. **`window_slots()` stays the range** (`n_slots()`, the
  table's size); `window_slots_present()` is the count present. In B1 the driver calls none of the new hooks.
  `window_seq_of` aborts for an absent slot's session (R12).
- `selftest()` uses `n` = the present prefix (= `n_slots()` without the switch). Check L's `window_slots() == n`
  becomes `window_slots() == n_slots() && window_slots_present() == n`; the two are the same without the switch.
- `arena_budget.h`: `elastic_plan` and `ElasticGate`.

### 13.2 Tests

**Unit, no GPU: `arena_budget_test` case (i)**, on the live engine's shape (45.99 GB of buffers, 1.987 GB a slot,
keep 20.6, P 0.5, M 1.0):

| case | input | expect |
|---|---|---|
| i1 | §5.5 row 1 (4 present, cache 3.96 GB, held 0, available 48.05 with the stand-in keep 42.6) | slack within ±0.05 GB of 0; room 1.80; addable 0; no withdraw, no retire |
| i2 | row 2 (+22 GB) | addable 4; each add's B' as §5.3 (the cache keeps 3.96 while free − per ≥ U); T after the 4 adds = 17.0 GB |
| i3 | row 3 (VM beside 8, 3 idle, B 4.29, held 3.0, available 7.1, the default keep 20.6) | withdraw to 3.0; with the gate on: retire 3, one per plan; then "nothing left" with slack −9.0; addable 0 |
| i4 | slack −0.5 | withdraw only, gate closed |
| i5 | slack −1.5 on one reading, then −1.5 0.5 s later, then −1.5 1.1 s later | gate opens only on the third (two readings ≥ 1 s apart) |
| i6 | after a retire at deficit D | room < per + 1 GB, so addable 0 (no flap) |
| i7 | level 2, room ample | addable 0; the gate opens on one reading |
| i8 | level 4 | Fl = 0: after the idle slots, evict to 0 (with MMAP) |
| i9 | MMAP off and on | off: no evict step, retire at once; on: evict down to the floor first, then retire |
| i10 | Us: 2 present slots with 10K and 60K cells touched | Us = 2 × 1.987 − (0.2645 + 0.975) GB; free_ram lowered by it |
| i11 | sweep: available 20 to 80 GB, held 0 to the budget, 0 to 8 present, 0 to present idle, levels 1/2/4 | addable ≤ absent; retire ≤ idle; B' and T within [Fl, Cmax]; after the plan, slack ≥ −RETIRE_HYST or no idle slot is left; addable never rises when available falls |

**Real weights: self-test section X** (`STRATA_METAL_BATCH_SELFTEST=1 STRATA_METAL_SLOTS_ELASTIC=1`, the live config,
`--batch 8`, at least 4 present; run after W2, so the twins and references exist):

| check | what | pass |
|---|---|---|
| X1 | retire slot n, an idle twin | `live()` drops by exactly `seq_bytes_at(max_cells_)`; `present(n)` false; `seq_of(owner n)` −1 and `owner_absent(owner n)` true (R12: `window_seq_of` would abort, so it is not called); `run_batch` with row n, `seq_copy` to n, `seq_reset(n)` and `seq_checkpoint_save(n)` refuse ("no sequence") and change no state hash; `kv_of` finds nothing for it; footprint and available read before and 1 s after (logged: does the memory leave at once?) |
| X2 | no running row cut: batch windows over slots 1..k run, and between two of them slot n−1 (idle) is retired | every row's token and logits equal its reference at every step (the identity rule) |
| X3 | add slot n back (`try_alloc`, no K/V clear) | 1; `live()` back up by `per`; the state hash equals a freshly zeroed sequence's. Logged: the add's ms (today 82 with the `memset`), the footprint right after, and at the first window that binds slot n that window's ms against the one before (B6's decision) |
| X4 | admission into the re-added slot: `seq_copy(twin i → n)`, then decode n beside slots 1..k | equal to prompt i's reference at every step |
| X5 | as X4, but the new slot's K/V, scales and pooled rows filled with 0xFF bytes after the add: a NaN as fp16 (0xFFFF) and as f32 (0xFFFFFFFF), so any read of a cell or pooled row the admission and the decode did not write shows in the logits (0xA5A5 would be a finite half and prove nothing) | equal to the reference (no clear is needed) |
| X6 | the ledger on the device: `slot_room` with a pretended keep that puts the RAM term 1 GB + 1.5 slots under 0 (the sim file's `keep_gb` = keep + free_ram + 1 GB + 1.5 × per; "available − 1 GB" would leave −0.5 GB, inside the hysteresis), Us counted for a slot made again with its K/V untouched | `elastic_plan` asks for retires; retire the idle ones it picks; with the keep put back: addable ≥ the number retired; add them back; everything equals the pure function's output for the same reading |
| X7 | `try_alloc` refused (sim `refuse_alloc 1`) | `slot_add` returns 0; nothing changes: the slot stays absent, `live()` is unchanged, the other hashes are unchanged |
| X8 | programming errors | `slot_add` of a present slot, of 0 or past the range, or while `bpending_`; `slot_retire` of an absent slot, of 0, or while `bpending_`: -1, nothing changes |

**The default unchanged:**
- the self-test without the switch: PASS, 51 checks, as before;
- `git diff --stat 4059b91 -- src include` empty (B1 touches no shared file);
- `ctest` for the host tests.

**How it runs:**
- one `tests/engine-pause.sh --max-s 600 -- …` call with both starts (switch on, then off), each ending by itself
  (`_Exit` after the self-test);
- about 2 × (load + 23 s), under 3 minutes in all;
- before 21:45, and not near the 22:00 night queue;
- if the pause cannot start by 21:30, stop and report.

### 13.3 B2's end-to-end test (for the record; the next step)

`batch_e2e.py elastic`, on `--batch 8` with `STRATA_METAL_SLOTS_ELASTIC=1 STRATA_METAL_CC_YIELD=1
STRATA_METAL_SLOTS_SIM=<file> STRATA_METAL_SLOTS_IDLE_S=10`, with the parity prompts and their goldens:
1. **Few fit.** The sim keep leaves room for 3 slots. Send 8 requests 0.25 s apart.
   - `/health`: present ≤ 3, addable 0, and the rest waiting in arrival order (D1);
   - every answer equals its golden.
2. **Room returns.** Lower the sim keep while requests wait.
   - slots are added at the next admissions (`SLOTS` lines, `added` in `/health`);
   - no slot is added without an admission;
   - answers equal.
3. **Pressure.** Raise the sim keep while 4 decode and 4 sit idle.
   - the cache withdraws first (log);
   - then the 4 idle slots retire, one per tick;
   - the 4 running ones finish with answers equal to their goldens. No request has finish `cancel` or an error, and
     none waits mid-decode: tokens keep coming at every window;
   - then `addable` 0 and a new request waits (not a 503).
4. **Rank 3 (B3).** A two-turn conversation: turn 1 ends in a slot, pressure retires that slot, turn 2 arrives.
   - turn 2 continues from the live conversation (`cached_tokens` = turn 1's length);
   - it equals its replay alone.
5. **Idle retire.** No pressure, 10 s idle: empty slots retire, slots holding a unique conversation stay.
6. **The solo rule.** Present 0 and addable 0 while a solo request runs. A second request waits; the solo one is not
   stopped (its token stream has no gap of more than 2 s).
7. **Pressure during a solo decode (site d).** 3 idle slots present, one long solo request (`max_tokens` 2048) running.
   Raise the sim file's `keep_gb` while it decodes.
   - a retire is logged (and a `SLOTS` line printed) before its `DONE`;
   - its answer equals its golden, and its token stream has no gap of more than 2 s;
   - no slot is added and sequence 0 is not touched until `DONE`.

Then stop the server with SIGINT and wait. One pause of at most 10 minutes.

---

## 14. Risks and unknowns

- **The first window after an add** may fault in the whole slot (§3.3). B1 measures it, and B6 handles it.
- **The pages a retire frees** may not show in `available` at once, if Metal caches freed buffers. X1 measures it. If
  they lag, the gate's two readings 1 s apart absorb it. A longer lag would need the retire counted in the ledger
  until the reading shows it.
- **Rank 4 loses a slot cache.** That is a 12 to 37 s re-read for that conversation's next turn. It happens only under
  pressure, when sequence 0 cannot take the conversation, and the log says so.
- **The n-gram reserve is counted twice** once the row cache is full: at most 0.5 GB, which makes the rule cautious.
  It is not a fault.
- **The keep (20.6 GB)** absorbs pressure while every slot runs. An engine that gives memory back could keep less;
  that is a measured change for later, not part of B.
- **The cache's malloc segments** do not give memory back until B4, so before B4 the cache can only withdraw its
  unfilled budget. B2's tests pass without B4. Under real pressure before B4, slots retire sooner than they would
  with it.
- **Estimates, not measurements:** the park time (§4.4), the state-clear time (§3.3), every figure in §5.5 (the rule's
  arithmetic on A2's readings), and the 23 s self-test (from earlier runs).

---

## 15. Results: B1 (2026-10-16)

Built on `mb-elastic-b` in its own build directory (`Strata-wt/elastic-b/build-metal`), in four code commits:
`4d09f22` (`mtl::Context::live`, `try_alloc`), `58a54d2` (`elastic_plan`, `elastic_add`, `ElasticGate`, test case
(i)), `cb97b56` (the table with absent slots, `slot_add` / `slot_retire` / `slot_room`, the sim file, the hooks,
self-test X), `826a9d9` and `e40cdef` (the test's fixes below, and `mtl::Context::purge`). Everything is in
`metal/`; no shared file is touched.

### 15.1 Unit: `arena_budget_test` case (i)

All 12 checks pass (and every earlier case): i1 slack 0, room 1.81 GB, addable 0; i2 addable 4, each add keeps the
cache's 3.96 GB, T = 17.01 GB after them; i3 free −15.01 GB, withdraw to 3.0, the gate open on the second reading,
3 retires one per plan, then nothing left at slack −9.05; i4 withdraw to 3.46 alone; i5 the gate and its reset;
i6 no flap for deficits 1.01 to 20 GB; i7 WARN; i8 CRITICAL with B4: evict 0.853, then the floor 2.147 GB (1.647
with 0.5 pinned); i9 MMAP off retires at once, on evicts first; i10 Us = 2.734 GB; i11 a sweep of about 0.5M
readings; the refusal back-off.

### 15.2 Real weights: the self-test, switch on and off

Three pauses (`tests/engine-pause.sh --max-s 600`), each with both starts on the live config (`--batch 8`,
`--max-context 65536`: 1.055 GB a slot), 134 + 126 + 124 s in all, 14:17-14:26. Logs:
`agent-sdk-mvp/logs/strata/rounds/elastic-b-{cb97b56,826a9d9,e40cdef}/`.

| build | switch on | switch off |
|---|---|---|
| `cb97b56` | FAIL, 62 checks, 2 failed (X6) | PASS, 51 checks |
| `826a9d9` | FAIL, 62 checks, 1 failed (X6) | PASS, 51 checks |
| `e40cdef` | **PASS, 62 checks** (51 + 11 in X) | **PASS, 51 checks** |

The two failures were the test's, not the code's:
- macOS's `available` rose by about 28 GB within a second during section X in every run (44.6 → 72.5, 47.6 → 77.0,
  46.8 → 74.8 GB), so the gate's second reading, 1 s after the first, had no deficit left. The pretended keep is now
  pinned to a reading taken just before each of the two readings.
- X7's refusal back-off (10 s) was still on when X6 read `addable`. The test ends it after X7.

What section X measured (`e40cdef`; the other runs alike):
- **X1, a retire with a plain free:** the footprint went 21.88 → 21.88 GB at once → 21.74 GB 3 s later: 0.14 of
  the slot's 1.055 GB came back. `available` did not show it at once either. §14's risk is real: Metal keeps a freed
  slot's pages.
- **X2, the pages purged first** (`setPurgeableState: Empty`, then the free): the footprint went 21.88 → 20.82 GB at
  once, and `available` rose 1.06 GB at once. Decision for B2: `slot_retire` purges first, always. Without it the
  RAM term does not see a retire, and the next tick would retire another slot.
- **X3, an add:** 5.5 to 6.5 ms (the start's `alloc` with its clears takes 339 to 371 ms for 8 slots, about 44 ms
  each). The footprint rose 0.12 GB at the add (the state cleared) and 0.93 GB at the first window that binds the
  slot: the GPU makes the whole buffer resident. That window took 38.3 ms (S = 5) against 25.8 ms for the next one,
  a 12.5 ms stall, in all three runs. Decision for B6: over the 10 ms bar, so the pages are touched on a helper
  thread before the slot is published.
- **X2, X4, X5, identity:** rows decoding while a slot is retired between two windows, a re-added slot admitted by
  `seq_copy` (2107 cells, past the 2051-cell selection threshold), and one whose K/V, scales and pooled rows were
  0xFF (NaN) before admission: every token and logits row equals the solo reference. No K/V clear is needed.
- **X6, the ledger on the device:** `slot_room` equals `elastic_plan` on its reading. The pretended keep gave free
  −2.58 GB on the RAM term and 2 retires. After them, with plain frees, the RAM term moved only by the Us of the
  untouched slot (−2.58 → −1.65 GB): the same lag as X1. With the keep back: addable 2, and both were added back.
- **X7:** Metal refusing at buffer 1 and at buffer 100: `slot_add` 0, the slot absent, `live()` unchanged (the 99
  buffers made were freed); the ledger's back-off holds addable at 0.
- **X8:** every programming error returns −1 and changes nothing.
- Step 9's window times are unchanged by the switch: S = 8 36.82 ms on, 37.23 ms off; solo T = 1 11.53 and 11.57 ms.

### 15.3 The default and the other backends

- The switch unset: the self-test PASSes with 51 checks, as before, in all three pauses.
- `git diff --stat 4059b91 -- src include` is empty: B1 touches no shared file. The shared files changed since
  `67ce601` (`src/core/mtp.cpp` and `src/program/generate.cpp`, from A2 and D1) give 0 lines under
  `diff <(git show 67ce601:F | unifdef -USTRATA_GPU_METAL) <(unifdef -USTRATA_GPU_METAL F)`: CUDA and HIP are
  byte-identical.
- `ctest` in the build directory: 4 of 4 pass.

### 15.4 What is left of B

B2 (the driver and the server: adds at admission, retires at the four tick sites, every shell kept, `SLOTS` lines,
`/health`, and `slot_retire` purging first), B3 (parking a conversation into sequence 0), B4 (the cache's
segments from `mmap`), B5 (macOS's pressure events), B6 (the page touch before a slot is published), and the
end-to-end test of §13.3.

---

## 16. Results: B2 (2026-10-16)

Built on `mb-elastic-b`, on B1 (`3d1c867`), in these commits:
- `9d942e6` (window): the switch now works in serving. The table keeps every slot asked for, with whatever the start's
  fit allows present (0 or 1 too). `window_slot_retire` always purges first. B6 is folded in: an added slot's K/V,
  scale and pooled pages are touched on 4 helper threads, joined before any use of the slot, and counted in `Us`
  while they run. `STRATA_METAL_SLOTS_WARM=0` turns the touch off.
- `84d1c04`: `ConversationCache::set_budget`, `budget()`, `configured()` and the `retain` guard, to §11's contract.
- `9f46dd1`: `verify.cpp` keeps every shell.
- `8cd7af7`, `7793aaf`, `85ff484` (driver): §7, with the retire choice in the new `metal/src/engine/elastic_driver.h`.
  A `SLOTS` line is also printed whenever the room moves by 256 MiB, so `/health`'s room stays live. The line also
  carries `free_mib`, `avail_mib` and `bind`, and the retire line names its tick site.
- `c8be538` (server, §8) and `test_parallel_elastic.py`.
- `1f65bfe`, `863cfb6`, `7822de6`: `batch_e2e.py elastic`. Test servers now stop with SIGINT and a wait.

Not built: §5.4's growth. It is B4's: without `STRATA_METAL_CC_MMAP` a withdrawn budget stays withdrawn.

### 16.1 Unit and fake-engine tests

- `arena_budget_test`: every case passes, with the new (j1-j8) for the retire choice (rank, then the longest idle;
  busy, named and recently ended slots never; idleness stops at `KEEP_PRESENT`).
- `conversation_cache_test`: 4,231 checks in the Metal build (the `set_budget` cases among them), 4,219 without Metal.
- `ctest`: 4 of 4.
- `test_parallel_elastic` runs the fake engine behind the real server. Its 8 tests:
  - adds at admission;
  - "no room" is not a refusal: BROOM, and the request waits in FIFO order;
  - a retired slot is absent and is added back;
  - the solo rule, both ways;
  - §8.2's order;
  - `/health` without the switch keeps D1's keys.
- The server's other tests: 491 in 44 modules (11 skipped) and 314 in `test_server` (`StartCrashReported` left out),
  805 in all. All pass. (The first report said 496; the review counted 491, and 805 ran.)

### 16.2 Real weights

Three pauses (`tests/engine-pause.sh --max-s 600`), about 11 minutes of engine time in all (15:28-15:55). Logs are in
`agent-sdk-mvp/logs/strata/rounds/elastic-b2-{1f65bfe,863cfb6,7822de6}/`.

Setup:
- `--batch 8` with the live config, plus the night candidate's cache (`--conversation-cache-mib 4096
  --conversation-cache-slots 16`).
- `STRATA_METAL_CC_YIELD=1 STRATA_PARALLEL_FIFO=1 STRATA_METAL_SLOTS_IDLE_S=3600`, so only pressure retires.
- The same schedule ran on a switch-off server first. Those answers are the references.
- "The VM" means the sim file's `keep_gb` raised by 17 GB. Before it, the keep was set so the room was 12.3 GB, with
  answers running, which makes the deficit ask for 4 retires.

**`7822de6`: 9 of 9 checks pass.**
- **Start.** 8 of 8 present, room 20.8 GB. With 3 long answers running, keep 29.3 GB: room 12.6 GB, nothing retired.
- **The VM.**
  - The cache's unfilled budget went first: 4096 to 2579 MiB (held 2579, free −4.51 GB).
  - Then 4 idle slots retired, one per tick, 1.86, 2.89, 3.91 and 4.94 s after the write. Each was purged first.
  - The footprint went 25.12 to 20.90 GB (4.23 GB, 4 × 1.055), and `avail` went 41.3 to 45.3 GB. The room went
    −4.30 to −0.31 GB.
  - The 3 running answers went on. Their largest token gap was 0.49 s, from the queued requests' prompt reads.
  - `/health`: present 4, absent 4, addable 0, room_mib −443, pressure `deficit`, retired 4. The cache: budget 2578
    of 4096 configured MiB, floor 2048.
- **Queue.** 4 requests sent 0.4 s apart were served through the one free slot, in arrival order. Their first tokens
  came at +0, 6.9, 13.9 and 20.9 s. `admitting` peaked at 3, all four got 200, and no slot was added.
- **The keep lowered.** Room 24.1 GB, addable 4. The next 8 requests added 4 slots at their `BGEN` (each in about
  6 ms), and 8 were present again.
- **A 4096-token solo decode.** The keep was set while it ran (room 12.0 GB, nothing retired). Then the VM retired 4
  slots at site (d), 30.0 to 32.9 s before its `DONE`. 4.22 GB came back, and the largest token gap was 0.052 s.
- **Answers.** All 24 equal the switch-off engine's at temperature 0.

**`1f65bfe` (the first run): 6 of 9.**
- The 3 failures were the test's own:
  - this config has no conversation cache, so there was nothing to withdraw;
  - the retires were counted before the last two of them came.
- The engine itself behaved as designed:
  - all 5 idle slots retired;
  - `pressure with every remaining slot running: −1.66 GB ... admissions stop`, and 4 requests queued in order;
  - 5 slots were added back;
  - answers 24 of 24 equal.
- **A finding.** The RAM term moved by about 30 GB within seconds: the room read 22.5 GB, then 41 GB, then about
  −17 GB. A keep set during one of these swings retired 2 slots that no VM had asked for. Likely causes are the
  previous engine's memory being given back after it exited, or the pages of the mapped experts. The stage now sets
  the keep while answers run. The third run saw `avail` steady at 40-45 GB.

**Self-test** (`863cfb6`'s pause): switch on PASS, 62 checks; off PASS, 51 checks. X3 is B6's gate:

| | first window after the add | next window |
|---|---|---|
| B1 | 38.28 ms | 25.77 ms (12.5 ms stall) |
| B2 | 27.91 ms | 25.59 ms |

The B2 figure is within 10%. The pages were touched 289 ms after the add, before the slot's first use. In serving
the result was mixed:
- `1f65bfe`: 4 of 5 adds were touched in 327 to 498 ms, done before the slot's first use.
- `7822de6`, with the cache on: each touch took 13 ms, probably because the pages were already resident. 3 of the 4
  first uses came right after the add and waited 12 to 13 ms on the main thread, about B1's stall.

A touch that reads instead of writes could skip the joins before a copy. That is left open.

### 16.3 The default and the other backends

- The switch unset: the self-test passes with 51 checks, and the reference servers ran the same schedule.
- Under `diff <(git show 67ce601:F | unifdef -USTRATA_GPU_METAL) <(unifdef -USTRATA_GPU_METAL F)`, every shared file
  gives 0 lines: `generate.cpp`, `verify.cpp`, `mtp.cpp`, `conversation_cache.hpp` and `conversation_cache_test.cpp`.
  CUDA and HIP are byte-identical.
- The server's elastic path is keyed on `INFO slots_elastic=1`, which only a Metal engine with the switch prints.

### 16.4 What is left of B

- **B3** (rank 3: park the conversation into sequence 0 before a retire). Today a rank-4 retire loses that
  conversation, and its next turn reads the prompt again.
- **B4** (`STRATA_METAL_CC_MMAP`: evictions that give memory back, and the cache growing back, §5.4).
- **B5** (macOS's pressure events). The RAM term's swings (16.2) may also need smoothing there.
- **B6's touch.** It waits 13 ms when the first use comes right after the add (16.2).
- Parts of §13.3 not yet run on the real weights: 1 (few slots fit at the start), 4 (B3; run since as `elastic3`,
  17.3), 5 (the idle retire), and 6 (the solo rule; the fake engine covers it).
- `batch_e2e.py elastic0` (16.5): run since; see 16.5 and 17.1.

### 16.5 The review's blocking finding: no slot can come (fixed)

**The finding.** With the switch on, no slot present and `addable` 0, two or more concurrent requests hung. None was
`alone`, because each saw the others waiting, so all of them waited for a slot that could not come. A daily build
reaches this state:
- `KEEP_PRESENT` defaults to 0, so idle retires bring present to 0;
- a pressure retire takes every idle slot;
- a deficit or WARN reading sets `addable` 0.

That is the 8-way local fan-out under memory pressure. The gateway's D2 `room()` only lowers the risk: its reading is
up to 3 s old, and clients that call the port directly are not gated.

**The fix** (`826c261`, server only): `_no_slot_coming` (§8.2). The oldest request waiting goes to the solo path. It
does so in the `alone` decision and also from the wait for a slot. The others follow one at a time, in arrival order.
Once `addable > 0`, the slot path comes back.

**Tests, failing first.** `test_parallel_elastic.NoSlotCanCome` (start: 2 slots, 0 present, 0 addable):
- 3 requests and 5 requests with D1: all end on the solo path in arrival order, with no `BGEN` and no 503;
- 5 requests without D1's order: all end;
- `addable` going 0 to 1 mid-wait: a slot is added and `BGEN` is used again, with no `NOROOM`.

Results:
- Run against `2eac33b`'s `server.py`, 3 of the 4 fail. With 3 requests, request 1 times out (only 0 and 2 end). With
  5 requests, requests 1 to 4 time out. The room-back test passes there, because it guards the slot path.
- With the fix: `test_parallel_elastic` 12 of 12. The whole serve suite: 809 tests, 0 failed, 11 skipped
  (`StartCrashReported` left out).

**Real weights.** No run is needed, because the C++ side did not change. `39b61a0` adds `batch_e2e.py elastic0`, the
same case on the real weights:
- the sim file's keep is set beyond the Mac, so every idle slot retires and none can be added;
- 5 concurrent requests go solo in arrival order;
- the keep is lowered, and the slot path comes back;
- every answer is checked against the same request alone on `--batch 0`.

It ran in the B2 review's pause (16:41, on `39b61a0`), which this section missed: 4 of 4. Every idle slot was retired
12.4 s after the keep was raised. z0 to z4 ended solo in arrival order (13.6 s wall). 3 slots were added back once
the keep was lowered, and 8 of 8 answers equal. It passed again on B3's binary (17.1).

**What the review confirmed:**
- 0 lines in the `unifdef` diff for the 5 shared files;
- `arena_budget_test` (120 ok);
- `conversation_cache_test` (4,231 / 4,219 checks), clean under ASan and UBSan;
- the switch-off self-test logs match B1 and `67ce601` once times and addresses are masked;
- the binary matches `2eac33b`, and the report's numbers match the logs.

### 16.6 Known limits (the review's minor points, not fixed)

- **A pressure retire can drop a conversation.** `el_tick` calls `elastic_pick(v, retire_min_idle_s, 4)`, so a rank-4
  slot can go, and until B3 its cache is dropped. The cost is a re-prefill on the next turn, never a wrong answer or a
  cut. An idle retire takes rank 4 only with `STRATA_METAL_SLOTS_IDLE_CACHED_S`, which is 0 by default.
- **Rank 2 is not re-ranked.** "Held elsewhere" is read at the tick. If that holder is retired or evicted later, the
  slot is not re-ranked to 4 first (the cost: a re-prefill).
- **The cache budget only goes down.** A withdraw (4096 to 2579 MiB) is never given back, so on a long day the cache
  shrinks until restart. `ConversationCache::configured()` exists, but nothing grows the budget back (B4, §5.4).
  Since B4, with `STRATA_METAL_CC_MMAP=1` it grows back (§18); without it, still as here.
- **The 30 GB jump in the RAM term (16.2) has no known cause yet.** The `addable` and deficit readings swing with it.
- **`warm_join`'s numbering is a trap.** `warm_join(0)` means every slot, while `1..n` means one slot, 1-based
  (`b+1` at the call sites; slots are 0-based elsewhere). A named `warm_join_all()` would be safer.
- **B6 saves no time in serving yet.** `warm_us` is counted in `Us`, and the first use still waits 13 ms (16.2).
- **The real weights did not cover these paths** (only the fake engine does): site (c) BYIELD-add, BROOM after
  `ERR BGEN: no room`, a WARN-only gate, and a pressure retire under real memory pressure.
- **No stored parity goldens.** The 24/24 check compares with a solo decode from the same run, so a change that moves
  both paths the same way would not show.
- **A failed `el_read` is silent.** The tick returns with no stderr line and no `/health` counter, so a stuck reading
  looks like "no change".
- **A real add failure is untested.** `generate.cpp:10208` prints `ERR BGEN: slot %d: ...` when `window_slot_add`
  returns r<0. The server special-cases only `BGEN: no room`, so this goes out as a generic error, not a retry or
  BROOM. That is right for a real fault.

---

## 17. Results: B3 (2026-10-16)

Built on `mb-elastic-b`, on B2 (`12686d9`), in these commits:
- `dcc9bba`, `72d4209`: the B2 review's follow-ups (a) and (b), in 17.1.
- `26c0512` (driver): rank 3 and the move into sequence 0 (§4.4 as built). `ElasticSeq0` and
  `elastic_seq0_may_take` are in `metal/src/engine/elastic_driver.h`. `STRATA_METAL_SLOTS_MOVE0=0` turns the move
  off (§2).
- `cee378e`, `a53af2c`: `batch_e2e.py elastic3` (§13.3 part 4).

### 17.1 The B2 review's follow-ups

- **(a) The 'with D1' fake-engine cases ran without D1** (`dcc9bba`). The env was patched only around the server's
  start, and the server reads `STRATA_PARALLEL_FIFO` when a request arrives. They now keep it set for the whole test
  and assert `fifo_next == n`: 12 of 12.
- **(b) A rare reorder in the `alone` decision** (`72d4209`). With D1, the slots could free just before an earlier
  request, waiting for a slot, came back for the control lines. A later arrival then saw no slot busy and nobody
  waiting, went solo and read its prompt first. The fix: `alone` also needs `_slot_turn(ticket)` (no earlier ticket
  waiting for a slot). Without D1 there is no ticket, so nothing changes there. The test came first:
  `D1AloneOrder` holds the earlier request's return to the lines for 1 s once every slot is free (the fake engine's
  control file gains `hold`: no batch window runs). Before the fix it fails: the later request goes solo (`GEN`) and
  its read comes first (2 `GEN` rows, not 1). With the fix: `test_parallel_elastic` 13 of 13; the serve suite 810
  tests, 0 failed, 11 skipped (`StartCrashReported` left out).
- **(c) `elastic0` on the real weights.** It had already passed at 16:41 on `39b61a0` (16.5). On B3's binary
  (`26c0512`, 18:46): 4 of 4. Every idle slot was retired 11.5 s after the keep was raised. 5 concurrent requests
  ended solo in arrival order (13.6 s wall), none refused, none added. With the keep lowered, 3 at once were admitted
  to added slots. 8 of 8 answers equal the same request alone.

### 17.2 Unit

`arena_budget_test` gains (j9) rank 2 before rank 3, (j10) rank 3 before rank 4 even when the rank-4 slot has been
idle longer, and (k1) to (k6) for `elastic_seq0_may_take`. The cases: nothing live; live older; live newer, so no
move; live newer but the cache parks it; live newer but another slot holds it; `MOVE0=0`, so never. It failed first
(the type did not exist). Now 128 ok, all passed.

### 17.3 Real weights

Three pauses, about 10 minutes of engine time in all (295 s, 247 s and 72 s), on the binary at `26c0512`, with
`--conversation-cache-mib 4096 --conversation-cache-slots 16`, FIFO and solo-again on. Logs:
`agent-sdk-mvp/logs/strata/rounds/elastic-b3-26c0512/` (`a`: `elastic3` first version and `elastic0`; `b`: `elastic`;
`c`: `elastic3` with the control).

**`elastic3` (in `c`): 6 of 6.** Two conversations, about 1.5K tokens each (convcache's Lima and November). Their
first turns go at once on `--batch 8` and decode in slots. Then the sim file's keep is raised beyond the Mac:
- the 6 empty slots retire first (rank 1, site b);
- then the two slots that held a conversation, both rank 3. Every slot had retired 10.2 s after the keep was raised.
  Slot 0's 1,747 tokens moved into sequence 0 in 44.0 ms. The park of the live one before it, d's prompt of 1,547
  tokens, took 42.8 ms of that. Slot 1's 1,746 tokens moved in 14.0 ms, the park 11.7 ms. The first run's times
  were 51.3 ms (49.1 ms) and 20.4 ms (18.2 ms);
- each second turn then continued from its whole first turn. `cached_tokens` was 1,747 and 1,746, the lengths moved.
  That is the first turn less its last token, which a slot never reads. The cache gave them back in 4.0 and 2.1 ms;
- the same with `MOVE0=0` (B2): both slots retire as rank 4 ("held only there"), and the second turns reuse only
  1,549 and 1,547 tokens (parked from their prompt reads), so they read about 200 tokens again. A conversation of
  an agent's size (20K to 60K tokens) whose prompt was not parked reads all of it again;
- **the control**: the same server settings with no retire. Each second turn continued from its idle slot by
  `slot_source` ("gave back 1747 / 1746 tokens ... all it holds", 1.2 and 1.3 ms). It read from the same points,
  1,747 and 1,746;
- **each moved second turn equals the control's, 2 of 2** (temperature 0, 200 tokens each);
- against the replay alone on `--batch 0`, d's second turn is equal. c's parts at char 741, **in the control too, with
  the same text**. So the gap is B2's slot path, not the move (next paragraph).

**The comparison, and why it changed.** The first run (in `a`: 4 of 6) judged each second turn against its replay
alone on `--batch 0`. The moved conversations matched it on `cached_tokens` minus one. d's answer was equal; c's
parted at char 741 ("hardware (e.g., 64GB+" against "hardware constraints"). The replay alone reads from one token
later: the solo path's live end holds the last sampled token's K/V, and a slot's does not. Convcache's E1 already
says that a turn's answer depends on where its read starts, so such turns are counted, not judged. That holds for
every turn that continues from a slot today, not just for B3. `elastic3` therefore now judges the moved turn
against the same turn continued from its idle slot, with no retire: B2's `slot_source` path, which does the same
`copy_from_slot`, from the same point. The replay alone is recorded, not judged. So is the `MOVE0=0` run's
comparison: its second turns read from 1,549 and 1,547, and in both runs they happened to equal the replay alone.

**`elastic` (B2's stage) on B3's binary: 9 of 9, 24 of 24 answers equal.** Under the VM's pressure, with 3 answers
running, the 4 idle slots now retire as rank 3 at site (a). Each moved its conversation (915 to 1,275 tokens) in 6.0
to 13.8 ms, the park 4.9 to 11.7 ms of it; the running answers waited that long, once per tick. Under the withdrawn
budget, three of the four parks evicted an older entry (parked 11, 10, 9, 8, 8). The 4 retires during the long solo
decode (site d) stay rank 4.

### 17.4 The default and the other backends

- Every B3 line sits inside the elastic block. The move is set only when `STRATA_METAL_SLOTS_ELASTIC=1`. With the
  switch unset, the one new statement is a timestamp stored at `DONE`, which nothing reads. The `elastic` stage's
  switch-off engine gave the same 24 answers.
- `unifdef` diff for `generate.cpp`: 0 lines. B3 touches no other shared file (`elastic_driver.h` and
  `arena_budget_test.cpp` are Metal-only; `server.py`'s change is D1-only). CUDA and HIP are byte-identical.

### 17.5 What is left, and known limits

- **B4** (`STRATA_METAL_CC_MMAP`), **B5** (macOS's pressure events), **B6's touch** (13 ms at the first use).
- **Sites (c) and (d) still lose a conversation.** During a prompt read or a solo decode, a slot held only there
  retires as rank 4. A move there would have to wait for sequence 0.
- **The park may be skipped** (the RAM floor, or a conversation larger than the budget). Then the live one is lost,
  as the next request's switch would lose it. Under a withdrawn budget, each move's park evicts the oldest entry
  (17.3).
- **A redundant park.** When another slot holds the live conversation, the move still parks it.
- **The one-token gap to the replay alone** (17.3) belongs to every slot continuation. Closing it would mean reading
  the last token into the slot at its `BDONE`, a separate change to the batch path.
- §13.3 parts 1, 5 and 6 are still not run on the real weights.

---

## 18. Results: B4 (2026-10-16)

Built on `mb-elastic-b`, on B3 (`1fecd68`), under its own switch `STRATA_METAL_CC_MMAP=1`, in these commits:
- `e69c2a7` (core): the allocator, Metal only. `ConversationSegmentAlloc` maps a block of 1 MiB or more with
  `mmap(MAP_ANON)` and gives it back with `munmap`. A smaller block, and every block without the switch, goes to
  `operator new` and `delete`, as `std::allocator` does. The switch is read once, at the first allocation, so each
  block is freed the way it was made. `ConversationBuffer`'s segments use it. So does a checkpoint's state
  (`ConversationBytes`: `gdn`, `ple`, `tails`, `dead`, `block_pos`), which §11 had left on malloc (18.1). Also
  `ConversationCache::pinned_bytes()`. `copy_beating` and the session file's `vec` take any allocator under Metal.
- `033b5f6`: `ElasticGrow` (§5.4's rule, in `elastic_driver.h`), `STRATA_METAL_CC_GROW_S` and
  `STRATA_METAL_CC_GROW_QUIET_S` (§2).
- `5ed50dc` (driver):
  - §6.2 step 2: once the gate holds, evict down to the floor, then read again, then retire if the gate still holds.
    It runs at every site, (d) included, since an eviction touches no slot and no sequence (§6.1).
  - At CRITICAL with no idle slot left, the floor goes too, down to the pinned bytes.
  - §5.3: an add evicts first the parked bytes its room counted.
  - §5.4: the growth.
  - The reading carries `cc_mmap` and the pinned bytes. Each eviction logs the footprint and `available` before and
    after it. `SLOTS` gains `evicted=` (conversations) and `grown=`.
- `ddb2952`: `batch_e2e.py elastic4`.

### 18.1 The probe, and why a checkpoint's state is mapped too

`cc_mmap_probe` (CPU only, `metal/tests/host/`) parks conversations in a `ConversationCache`, lowers its budget so
that it evicts them, and reads `phys_footprint` for 1 s:

| what is evicted | malloc (switch unset) | mmap (`STRATA_METAL_CC_MMAP=1`) |
|---|---|---|
| 32 K/V segments of 16 MiB (512 MiB, the CC review's shape) | 0.0 MiB back (514.1 MiB stays) | 512.3 MiB back, 90% within 9 ms |
| 16 of them (256 MiB) | 0.0 MiB back | 256.1 MiB back, within 2 ms |
| 4 checkpoint states of 120 MiB (480 MiB) | 0.0 MiB back | 480.2 MiB back, within 3 ms |

`malloc_zone_pressure_relief` gives back 0 bytes on malloc. So freed malloc blocks of either kind stay in the process.

§11 put only the segments on `mmap`. But a parked conversation is mostly checkpoint state when it is short: B3's
log shows 236.5 MB for one of 24 tokens and 259.8 MB for one of 1,549 tokens, while its K/V is 14,208 B a token.
Segments alone would give back about a tenth of such a conversation. So the checkpoint's five byte arrays use the
same allocator.

The price: making a 120 MiB checkpoint state again after one was freed takes 5.5 ms on fresh mapped pages, against
0.9 ms on the pages malloc reuses. That is 4.6 ms more for each checkpoint made, with the switch only.

### 18.2 Unit

- `conversation_cache_test`, Metal build: 4,261 checks with the switch unset and set, and under ASan/UBSan both ways.
  There were 4,231 before. The 30 new ones:
  - a lowered and a raised budget;
  - segments mapped at a park and unmapped at each eviction;
  - a copy maps its own;
  - `pinned_bytes()`, and `set_budget(0)` keeping the pinned one mapped;
  - a checkpoint's state mapped and unmapped with its conversation.

  They failed first: the functions did not exist. Without Metal: 4,219, as before.
- `conversation_file_test` (198), `session_save_reclaim` (119), `conversation_memory_test` (23) and
  `conversation_split_failure_test` (16): Metal build, both ways, ASan/UBSan. All pass.
- `arena_budget_test`: (l1) to (l7) for `ElasticGrow`. They failed first (no type). Now 135 ok, all passed.
- `ctest` in `build-metal`: 7 of 7. The new ones are `conversation_cache_test_metal`, its `_mmap` run and
  `cc_mmap_probe`.

### 18.3 Real weights: `batch_e2e.py elastic4`

One pause (`tests/engine-pause.sh --max-s 600`), 313 s, 19:54-19:59. **7 of 7 checks passed.** Logs are in
`agent-sdk-mvp/logs/strata/rounds/elastic-b4-ddb2952/a/`, with the binary frozen beside them.

Setup:
- Two servers ran the same schedule: `elastic4-on` (`STRATA_METAL_CC_MMAP=1`) and `elastic4-off`, the control.
- Both used `--batch 8` with the live config, plus the night candidate's cache (4096 MiB, 16) with its floor at
  256 MiB (`STRATA_METAL_CC_FLOOR_MIB`).
- Both also set `STRATA_METAL_CC_YIELD=1`, `STRATA_METAL_SLOTS_IDLE_S=3600`, `STRATA_METAL_SLOTS_ELASTIC=1`, the sim
  file and `STRATA_PARALLEL_FIFO=1`.
- Five first turns ran one at a time, 64 tokens each. That left 1,220 MiB parked: the warm-up of 24 tokens and four
  conversations of 1,611-1,613 tokens, about 250 MB each.

What happened:

| | `STRATA_METAL_CC_MMAP=1` | the control |
|---|---|---|
| the keep raised to 420.6 GB, first tick (site b) | budget withdrawn 4096 → 1220 MiB, then **4 conversations evicted, oldest first, 972 MiB** (asked 964): held 1220 → 249 MiB, mapped 1234 → 337 MiB, **footprint 22.71 → 21.77 GB** | budget withdrawn 4096 → 1220 MiB; nothing evicted |
| then | 8 slots retired, one a tick, each rank 1 (it held nothing); 0 present after 10.7 s | the same; 0 present after 10.5 s |
| the keep lowered to 0 | **budget grown back 256 → 4096 MiB after 28.6 s** | still 1220 MiB after 50 s |
| second turns of the newest parked and of the last live conversation | restored, 1,613 and 1,612 tokens, in 3.3 and 9.6 ms | 7.5 and 2.2 ms |
| the oldest conversation's second turn | evicted: its prompt read again (cached 0) | evicted too, by the cache's own order under the withdrawn budget: cached 0 |

The footprint fell 0.94 GB, which matches the 897 MiB unmapped. That is 92% of the 972 MiB evicted. The other 75 MiB
were blocks under 1 MiB (among them a short conversation's per-layer K/V buffers), which stay on malloc (18.5).

Answers:
- All five first turns equal the control's.
- The two restored second turns had the control's `cached_tokens` (1,613 and 1,612), and their answers equal the
  control's.
- The oldest conversation's second turn read its prompt again on both servers. It is recorded, not judged (E1), and
  it was equal too.

Timing and the rest:
- The eviction came before the first retire, in the same tick: log line 217 against 219.
- The 28.6 s growth is §5.4's quiet time, 30 s after the last cut, which was the last retire. The 10 s of room had
  already passed.
- Parks took 15-32 ms on both servers. The one park after every slot retired took 269 ms with the switch and 246 ms
  without, so it is the same on both, not the mapping.
- At the end, the switch's cache held 817 MiB under 4,096. The control held 1,220 MiB under a budget of 1,220 and had
  evicted 3 by its own order.
- `SLOTS` ended `evicted=4 grown=1`. No cache failure line on either server.
- `available`, a system count read in the same tick, did not move (79.80 → 79.80 GB). The footprint is the process's
  own count, so the B4 check uses it.

### 18.4 The default and the other backends

- `unifdef` diff against `67ce601`: 0 lines for each touched shared file:
  - `generate.cpp`
  - `conversation_buffer.hpp`, `conversation_cache.hpp` and `conversation_cache_test.cpp`
  - `conversation_copy.hpp`, `conversation_file.cpp` and `conversation_file_test.cpp`

  The rest are Metal-only: `elastic_driver.h`, `arena_budget_test.cpp`, `cc_mmap_probe.cpp`, `metal/CMakeLists.txt`
  and `batch_e2e.py`. **CUDA and HIP are byte-identical.**
- With the switch unset on Metal, the allocator makes the same `operator new` and `delete` calls as `std::allocator`.
  No B4 path in the driver runs: each one checks `el_cc_mmap`, or the reading's `cc_mmap`, which comes from it. The
  control above is that case: no eviction and no growth, as B2.
- `SLOTS` gains `evicted=` and `grown=` with `STRATA_METAL_SLOTS_ELASTIC=1` only. `/health` keeps its keys, since
  `server.py` is unchanged.
- The batch self-test with the frozen binary, in a second pause (127 s of engine time, 20:20-20:22; logs in
  `elastic-b4-ddb2952/st/`):
  - with `STRATA_METAL_SLOTS_ELASTIC=1 STRATA_METAL_CC_MMAP=1`: PASS, 62 checks (W1 + W2 + X);
  - with neither switch: PASS, 51 checks (W1 + W2), as B1's (15.2).

### 18.5 What is left, and known limits

- **Not run on the real weights:**
  - §5.3's eviction at an add (the 8th slot of a full table under a tight keep);
  - the CRITICAL floor eviction;
  - an eviction at sites (c) and (d).

  The unit tests and the code paths cover them, since they are the same `el_evict`.
- **Blocks under 1 MiB stay on malloc:** 7.7% of what was evicted here. A lower threshold, such as 64 KiB, would give
  those back too, at more mappings a conversation.
- **Whole conversations.** The last one evicted may take the cache below the floor (249 against 256 MiB here).
- **Fresh pages cost** 4.6 ms for each 120 MiB checkpoint made with the switch (18.1).
- **B5** (macOS's pressure events) and **B6's touch** are not built.
- Sites (c) and (d) still lose a conversation that only a slot held (17.5). B4 does not change that.
- The VM's 17 GB is still the sim file's `keep_gb`. The keep the user's machine needs is not set yet.

---

## 19. Results: B5 (2026-10-16)

Built on `mb-elastic-b`, on B4 (`76d1f74`). It has no switch of its own: all of it runs with
`STRATA_METAL_SLOTS_ELASTIC=1` only, and the swapout rule turns off with `STRATA_METAL_SLOTS_SWAPOUT_PPS=0`. Commits:
- `f6d225f`: `metal/src/engine/pressure_source.h` (Metal only, new).
  - `dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0, NORMAL|WARN|CRITICAL, q)` on a private serial
    queue (`strata.metal.memory-pressure`), with the function-pointer API (no blocks).
  - The handler (R8) stores the level, its time and a count in atomics and calls the wake. Nothing else.
  - Test only: with the sim file set, a 100 ms timer on the same queue looks at the file. Each change of the file
    that carries `event <1|2|4>` calls the same handler with that level. The file as it was at the start does not
    count.
- `392b5e4`: `ElasticSwapRate` in `elastic_driver.h` and `STRATA_METAL_SLOTS_SWAPOUT_PPS` (19.1).
- `452b706` (driver, `generate.cpp`, inside the existing Metal blocks):
  - **Registration.** The elastic start registers the source through `window_pressure_watch`, which refuses
    without the switch. The wake takes `in_mu` around nothing, then calls `in_cv.notify_all()`. Without that lock,
    an event that came between the idle wait's predicate and its sleep would wait for the 1 s timeout.
  - **The idle wait** (site b) has a third predicate: the event count moved.
  - **Every site's tick** runs at once, outside `TICK_MS`, when the count moved. It logs
    `macOS memory-pressure event <n>: level <l>; the tick <ms> after it (site <s>)` and prints a `SLOTS` line.
  - **Step 0's level** is the max of four: the sysctl, the last event's level (`slot_room` reads the atomic), the
    sim file's `level`, and the swapout rule's WARN.
  - **`SLOTS` gains** `events=` and `swap_pps=`.
  - The window gains four hooks in `window_batch.h`: `window_pressure_watch`, `window_pressure_event_level`,
    `window_pressure_events` and `window_pressure_event_age_ms`.
- `07fe720`, `486159d`, `718c261`: `batch_e2e.py`.
  - `elastic5` is B5 on the real weights.
  - `elastic13` is §13.3's parts 5, 1, 2 and 6.
  - `SimFile.inject(level)` writes an `event` line.
- `fb7f380`: `ElasticSwapRate`'s comment cites the finished probe.

### 19.1 The background swapout rate, and the rule

A read-only probe: `vm_stat 1`, with `kern.memorystatus_vm_pressure_level` read each second, for 30 minutes
(20:42:05-21:12:05). The machine was busy throughout:
- the UTM VM was up (a 5.2 GB footprint);
- the night queue's base engine ran a wave of 14 agents until 20:52, at a footprint of up to 69.7 GB;
- then the candidate's 30-minute soak ran at 8 slots.

Logs: `agent-sdk-mvp/logs/strata/rounds/elastic-b5-probe/` (the log, the script, the summary).

| what | measured |
|---|---|
| one-second samples | 1,704. vm_stat's 86 header and cumulative lines were left out |
| swapouts | **0 in every sample.** The cumulative count read 73,759,187 at the start and at the end |
| swapins / pageouts | 4 pages in one sample / 0 |
| pressure level | 1 throughout |
| free memory | 9.3 GB at the lowest, 17.3 GB on average |

Every `SLOTS` line of every elastic run also read the same 73,759,187. That covers B2's first run at 15:28 through
this step's last at 21:38. The 73.7M came in earlier bursts during the 9 days of uptime; `vm.swapusage` showed 1,051
of 2,048 MiB used. So the background rate is 0, and the rule was built:
- **The rule.** The rate counts as WARN when it is above `STRATA_METAL_SLOTS_SWAPOUT_PPS` (default 1,000 pages/s)
  on two intervals running, each at least 1 s long. Under WARN the gate opens and nothing is added. It stops
  counting at the first interval at or below the rate.
- **Edge cases.** A reading sooner than 1 s after the interval's start keeps the verdict. A count that went down
  counts as 0. `0` turns the rule off.
- **Why 1,000.** The arena notes' episodes of real pressure (`arena_budget.h`) swapped out 29,000 pages in 7 to 10 s,
  with WARN, that is 2,900 to 4,100 pages/s. One clear case swapped out 316 pages in all. 1,000 pages/s sits far
  above the measured 0 and below those episodes.
- It was not met in any run here: `swap_pps` read 0 in every `SLOTS` line.

### 19.2 Unit and fake-engine tests

- **`pressure_source_test`** (new, `metal/tests/host/`): **63 checks, 0 failed.** It failed first, since there was no
  header. Its five cases:
  - (p1) masks to levels;
  - (p2) the handler's atomics and its wake;
  - (p3) a waiter of the driver's kind, woken from a private serial queue for each level, and 200 events in a row:
    none lost, and the slowest wake 0.06 to 0.17 ms across runs;
  - (p4) the real source registers, with no timer without the sim file;
  - (p5) the injector:
    - an event line delivers one event;
    - a change without one delivers none, and so does `event 3`;
    - the file gone, then back;
    - after unwatching, none.

  TSan flagged a race in the test itself: a counter read without its lock. That was fixed. It now runs clean under
  TSan and under ASan/UBSan.
- **`arena_budget_test`** (m1)-(m9) for `ElasticSwapRate`. They failed first, since there was no type. Now 144 ok,
  all passed.
- **`ctest`** in `build-metal`: 8 of 8 (with `pressure_source_test`).
- **`serve.test_parallel_elastic`**: 13 of 13. `server.py` is unchanged.

### 19.3 Real weights: `batch_e2e.py elastic5`, WARN then NORMAL injected

The run is pause A, 21:23:18-21:27:20, on the frozen binary (`elastic-b5-07fe720/strata`, built at `452b706`).
**7 of 7 checks passed.**
- One server, `elastic5-on`. Its settings:
  - `--batch 8` with the live config, and the cache at 4096 MiB with 16 slots;
  - `STRATA_METAL_CC_YIELD=1 STRATA_METAL_SLOTS_ELASTIC=1 STRATA_METAL_CC_MMAP=1 STRATA_METAL_SLOTS_IDLE_S=3600`;
  - the sim file, and `STRATA_PARALLEL_FIFO=1`.
- References: each request alone on `--batch 0`.
- Every event came through the sim file's `event` line. That is the source's own handler, on its own queue.

| | what happened |
|---|---|
| start | `macOS memory-pressure events watched (NORMAL, WARN, CRITICAL); the sim file's "event" lines injected; swap-outs above 1000 pages/s ...`; 8 of 8 present, `/health` normal |
| WARN, engine idle | event 1, level 2: **the tick 0.0 ms after the handler, at site (b)**. The idle wait woke at once. All 8 slots retired one per tick (rank 1, "pressure"), the first 0.32 s after the write and the last at 7.54 s. `/health`: present 0, addable 0, `warn` |
| NORMAL | event 2: back to `normal` with addable 8, **0.21 s** after the write |
| 8 requests | 8 slots added, each at its `BGEN` (8 add lines) |
| WARN, 3 long answers running | event 3: **the tick 5.9 ms after the handler, at site (a)**, the next window boundary. The 5 idle slots retired one per tick, the first 0.17 s after the write and the last at 4.29 s. Each was rank 3: its conversation of 791 to 1,191 tokens moved into sequence 0 in 17.2 to 20.1 ms. The footprint went 25.23 → 19.61 GB. The 3 kept running; `/health`: present 3, addable 0, `warn` |
| NORMAL, 3 still running, 5 more requests | event 4 (tick 14.4 ms after it, site a): back within **0.31 s**. The 5 were admitted to 5 slots, each added at its `BGEN`: 5.6 to 6.9 ms, pages touched in 13 to 15 ms. The long answers' largest token gaps were 0.79, 0.97 and 1.10 s, all under 2 s. In that span the 5 new prompt reads of 300 to 700 tokens (325 to 511 ms each) ran; B2's 0.49 s had one read at a time. All 200 |
| answers | **16 of 16 equal** the same request alone (temperature 0) |

The `SLOTS` trace ended `events=4`. No real macOS event came: this server's 4 were the injected ones.

### 19.4 §13.3 with B2-B5 all in

The runs:
- **Pause B**, 21:29:51-21:37:59 (488 s), **20 of 20 checks passed.** It ran `elastic13`, `elastic3` and `elastic`.
  `--engine-env STRATA_METAL_CC_MMAP=1` put B4 on every server. Elastic, FIFO and B3's move were on in each elastic
  server, so the B5 source was registered in every one (the "watched" line).
- **Pause A** ran `elastic13` too: 4 of 5. Part 1's check read `/health`'s `waiting`, the count for the control
  lines, where the requests waiting for a slot are `admitting`. The engine had done what the part asks, with 5
  admitting. `718c261` fixed the check, and pause B passed it.

Logs: `agent-sdk-mvp/logs/strata/rounds/elastic-b5-07fe720/{a,b}/`.

| part | stage | result |
|---|---|---|
| 1. few fit | `elastic13` | **pass.** 8 requests 0.25 s apart: present at most 3, addable 0, 5 admitting, nothing added or retired. See the note below the table |
| 2. room returns | `elastic13` | **pass.** The keep lowered: 5 slots added at their `BGEN`, 0.43 to 2.49 s after, and none before. First tokens in arrival order. All 200 |
| 3. pressure | `elastic` | **pass**, in four steps: |
| | | (1) The VM (17 GB more keep) with 3 answers running. The cache's unfilled budget went first (4096 → 2579 MiB). Then **B4 evicted 3 conversations, 686 MiB** (footprint 25.24 → 24.54 GB) |
| | | (2) Then 4 idle slots retired, rank 3 at site (a), 1.92 to 4.98 s after the write. Footprint 25.24 → 19.85 GB in all (5.4 GB) |
| | | (3) The 3 running answers' largest gaps: 0.51 to 0.59 s |
| | | (4) 4 more requests queued in order through the free slot: first tokens +0.4, 8.9, 17.5 and 25.8 s, admitting at most 3, no slot added, all 200. Then the keep lowered: 4 added at their `BGEN`, 8 present |
| 4. rank 3 | `elastic3` | **pass, 6 of 6.** The two slots' conversations moved into sequence 0: 1,747 tokens in 42.0 ms (park 39.2 ms) and 1,746 in 32.2 ms (park 29.9 ms). The second turns had `cached_tokens` 1,747 and 1,746 and equal the control's. The replay alone parts at char 741 for c, as in B3 (17.3); that is recorded, not judged. `MOVE0=0`: 1,549 and 1,547 |
| 5. idle retire | `elastic13` (A and B) | **pass.** No pressure, `IDLE_S=10`: the 5 empty slots retired ("idle", rank 1, 10.9 to 15.0 s idle). The 3 holding a conversation stayed |
| 6. the solo rule | `elastic13` | **pass.** Present 0 and addable 0. The long solo request's largest gap was 0.02 s. The second request's first token came 0.36 s after the first's end. Nothing added |
| 7. site (d) | `elastic` | **pass.** A 4,096-token solo decode under the raised keep. At site (d), **B4 evicted 1 conversation (231 MiB)**, then 4 slots retired (rank 4), 35.7 to 38.6 s before its `DONE`. 4.93 GB came back. The largest gap was 0.089 s |
| answers | all | `elastic13` 13 of 13 (in both pauses), `elastic` 24 of 24 against the switch-off engine, `elastic3` as above |

**Part 1's note.** The keep was set while the engine sat idle, for a room of −0.29 GB. Once the 3 requests ran, the
room read −31.2 GB: `avail` fell about 32 GB, from 79 to 47 GB. That is the RAM term's swing between idle and running
that B2 found (16.2). So the gate opened, and with every present slot running, step 4 logged `pressure with every
remaining slot running ... admissions stop until it clears`. Nothing was cut and nothing retired, and the waiting
requests were admitted in order once the keep came down.

B5's own part in these runs: no macOS event came (`events=0` in every server's `SLOTS` lines) and `swap_pps` read 0,
so step 0's level came from the sysctl and the sim file alone.

### 19.5 The default and the other backends

- **`unifdef` diff against `67ce601`: 0 lines.** B5's only shared file is `generate.cpp`. B's other shared files
  stay at 0 too: `verify.cpp`, `mtp.cpp`, `conversation_buffer.hpp`, `conversation_cache.hpp`,
  `conversation_cache_test.cpp`, `conversation_copy.hpp`, `conversation_file.cpp` and `conversation_file_test.cpp`.
  The rest is Metal-only: `pressure_source.h`, `pressure_source_test.cpp`, `elastic_driver.h`, `window.cpp`,
  `window_batch.{h,inc}`, `arena_budget_test.cpp` and `metal/CMakeLists.txt`, plus `batch_e2e.py`. **CUDA and HIP
  are byte-identical.**
- **With the switch unset on Metal**, nothing of B5 runs:
  - no source is registered (`window_pressure_watch` is called only in the elastic block, and refuses without the
    switch);
  - `g_pressure` stays null, `el_event_new` and `el_idle_tick` stay empty, and `next_line` keeps its untimed wait;
  - no `SLOTS` line is printed.

  The switch-off servers here (`elastic-ref`, `elastic3-alone`, every `-ref`) logged no "watched" line and no `SLOTS`
  line.
- **`/health`** keeps its keys, since `server.py` is unchanged. Its `SLOTS` parser ignores the new `events=` and
  `swap_pps=`.
- **The batch self-test** with the frozen binary, pause C (127 s, 21:41:38-21:43:44, logs in `st/`):
  - with `STRATA_METAL_SLOTS_ELASTIC=1 STRATA_METAL_CC_MMAP=1`: PASS, 62 checks;
  - with neither switch: PASS, 51 checks, as before.

Engine time in all: 242 + 488 + 127 = 857 s (14.3 minutes) in three pauses.

### 19.6 What is left, and known limits

- **The event's level is sticky.** It stays at the last event's level until the next event (§6.2's max). macOS sends
  NORMAL when the pressure ends. If that NORMAL were lost, the engine would hold WARN: no adds, and every idle slot
  retired. A fix would let the sysctl's NORMAL, read for some seconds after the event, clear it. Not built.
- **No real macOS event** was seen: the source's registration is tested (p4), and every delivery here was injected.
  CRITICAL was injected only in the unit tests; the plan at CRITICAL is `arena_budget_test` (i8).
- **The swapout rule** has not met a real rate. It is tested in (m1)-(m9) only.
- **The injector** adds up to 100 ms of polling. A real event goes to the handler directly.
- **The RAM term swings** by about 32 GB between idle and running (part 1, and 16.2). It is still not smoothed.
  (Fixed at the cause in 20.1.)
- **Sites (c) and (d) still lose a conversation that only a slot held** (17.5). Part 7's 4 retires were rank 4.
- **Not run on the real weights** (B4's list, 18.5, less the site (d) eviction, which part 7 ran): §5.3's eviction at
  an add, the CRITICAL floor eviction, and an eviction at site (c).
- **B6's touch** is not built. Each add's first use waited 12 to 14 ms for its pages here.
- The VM's 17 GB is still the sim file's `keep_gb`. The keep the user's machine needs is not set yet.

## 20. Results: the two go-live fixes (2026-10-16)

Before going live, two fixes were asked for (19.6 and the B3-B5 review): the reading's ~32 GB swing between an idle
and a running engine, and B3's move into sequence 0 after a park that was skipped. Both are opt-in like the rest of B:
they run only with `STRATA_METAL_SLOTS_ELASTIC=1`.

Commits on `mb-elastic-b`:
- `06e71a4`: fix 1, the reading (20.1);
- `3c27494`: fix 2, the move (20.2);
- `ee7e452` and `c86a265`: `batch_e2e.py` stages `elastic8`, `elastic8off` and `elastic3s`.

The binary under test was built at `3c27494` and frozen as `agent-sdk-mvp/logs/strata/rounds/elastic-bfix-ee7e452/strata`.
`c86a265` changes only `batch_e2e.py`.

### 20.1 The reading's swing: the cause, and the fix at the cause

**The cause.** The engine's own wrapped pack, counted as droppable file cache whenever the GPU idles.
- `--mmap-experts` maps the GGUF and wraps it as one no-copy Metal buffer: 38.51 GB with the MTP layer.
- While command buffers run, Metal wires those pages. Wired pages sit in no paging queue, so no term of `arena_avail`
  counts them.
- Some seconds after the last command buffer, Metal releases them. They go back onto the active and inactive queues
  as file-backed pages. `arena_avail` = free + purgeable + min(inactive + speculative, file-backed) then counts up to
  all of them as cache macOS could drop.
- They are never available to the engine: dropping them means reading them from the SSD at the next request.

The numbers:
- **`elastic13` part 1 (19.4).** The keep was set at an idle reading for a room of −0.29 GB. With 3 requests running,
  the room read −31.2 GB (−31,156 MiB): `avail` fell from 79 to 47 GB. B2's first-run jump of ~30 GB (16.2) is the
  same thing.
- **A 1 s probe of the host counters across a wave's end** (t 596-627 s, 16 KiB pages):
  - at 614 s, wired fell 41.7 GB;
  - file-backed rose 38.5 GB (886,482 → 3,236,267 pages) and inactive rose 18.2 GB;
  - `arena_avail` went from 29.0 to 67.7 GB, with nothing else changing.
- **A 2 GB Metal probe** (a no-copy buffer over a `MAP_SHARED`, read-only file mapping, as `gguf_lite.cpp` maps the
  GGUF):
  - the pages stay wired while command buffers run, and are released ~1.2 s after the last one, onto the active queue;
  - `task_vm_info`'s external count does not move (it counts only CPU-mapped resident pages), and the footprint drops
    only 117 MB.

  So no per-process count shows where the pack's pages are.

**The fix: the engine's own pages out at every reading** (`OwnFileCache`, `arena_budget.h`). This is not smoothing.
- **The base.** A reading taken with the GPU busy is the base: the pack is wired then. The driver marks a reading busy
  when a window committed within 0.5 s, which means the tick sites a, c and d, but not BROOM or the idle wait b. At a
  busy reading, the file-backed and the inactive + speculative counts are kept.
- **Every other reading** takes out what each count rose by since the base:
  - the file-backed rise, at most the pack's bytes;
  - the inactive rise, at most the file-backed one.

  Both come out before `arena_avail`'s min. A busy reading is `arena_avail`'s, unchanged.
- **Before the first busy reading, or with nothing wrapped** (a streamed engine), nothing comes out.
- **The setting and the logs.** `STRATA_METAL_SLOTS_OWN_FILE` (default 1; 0 reads as before). `SLOTS` lines add
  `file_mib`, `own_mib` and `busy`, and the first base is logged once ("the reading's base ...").

**Unit tests: `arena_budget_test` (n1)-(n15).** They failed first: they did not build without `OwnFileCache`. Now all
166 checks pass. The 32 recorded readings were replayed, with the busy ones again at the end:
- **(n1)** The old reading swings 38.7 GB: 29.0 GB running, 67.7 GB idle.
- **(n2)** The new one: the cache term stays within 0.9 GB, and the available bytes within 1.4 GB.
- **(n3)** At most 37.6 GB is taken out: the file-backed rise from 606 to 614 s.
- **(n4)** A busy reading is unchanged.
- **(n5), (n6)** The ledger of the live engine, with the keep set at an idle reading for 4 GB of room:
  - the old reading retires a slot at a busy reading, for nothing;
  - the new one has no deficit, NORMAL on every reading, and no retire.
- **(n7)** A shortfall that is real, the keep raised 17 GB at 622 s while idle, still retires at 623 s: the gate's
  second reading.
- **(n8)** The same raise while running, at 628 s, retires at 629 s.
- **(n9)-(n14)** The edges:
  - no base yet;
  - file-backed below the base (others' cache dropped);
  - a rise beyond the pack;
  - nothing wrapped;
  - the pack released into the inactive queue, or mostly onto the active queue.
- **(n15)** The default is on.

**Real weights: `elastic8`** (pause 1, CC_MMAP on):
1. A warm-up wave of 8 requests. Then 8 s idle, so the pack is released.
2. The keep was set at that idle reading for elastic's room: 29.75 GB of keep for 12.47 GB of room.
3. 8 requests at once (8 × 256 tokens, 13.6 s):
   - all 53 `/health` rows read `normal`, with the room between 11.43 and 12.47 GB;
   - `SLOTS` `avail` read 40.1-40.7 GB with `deficit` 0;
   - 8 stayed present, and nothing was withdrawn or retired.
4. Idle after the wave: room 12.31 GB, with 35,881 MiB (37.6 GB) of the engine's own pages taken out. The base was
   24.2 GB file-backed and 34.85 GB inactive + speculative.
5. The VM: the keep raised 17 GB (to 46.75 GB) with 3 long answers running.
   - The cache's budget was withdrawn first. Then 4 idle slots retired, 1.88, 2.90, 3.93 and 4.96 s after the write.
   - The 3 answers ran on and completed.

**The control: `elastic8off`.** The same binary and steps, with `STRATA_METAL_SLOTS_OWN_FILE=0`: the old reading.
- The idle keep came out at 59.44 GB, from an idle `avail` of 71.3 GB.
- During the wave, `avail` read 40.2-42.6 GB and the room fell to −18.04 GB. `/health` went from `normal` to
  `deficit` to `pressure`, and 1 slot retired for nothing (7 present).
- The two keeps, 59.44 and 29.75 GB, differ by 29.7 GB, which is the pack's pages that the old reading counted.

**`elastic13` part 1 with the fix** (pause 1): set at −0.44 GB, the room read −0.47 GB with the 3 requests running.
In B5 it was −31.2 GB.

### 20.2 B3's move after a park that was skipped

**The bug.** `park_current` returns true when it skips the park as well: `make_room` fails, the RAM admission or the
RAM floor after the capture fails, or `bad_alloc`. `el_move0` copied the slot's conversation over sequence 0 on that
true. `elastic_seq0_may_take`'s `cache_parks` only says that the cache wants the conversation, not that it kept it.
So a newer live conversation that no cache held was lost.

**The fix** (`elastic_seq0_move_keeps_live`, `elastic_driver.h`; the check in `el_move0`). Before the park, the live
conversation's ids, images and control-vector state are kept. After the park, the copy goes ahead only when one of
these holds:
- nothing was live;
- the live conversation is older than the slot's;
- another present slot holds it;
- the cache's best match now holds all of it but at most the last token, which is the reuse rule.

Otherwise nothing moves and `el_move0` returns false. The slot then retires as rank 4, "the move failed", and the
engine logs "... the live one (N tokens, newer) was not parked (the park was skipped; the cache holds K of it)". The
`held_by_slot` scan moved into a lambda that `el_may_take0` shares.

**Unit tests: (o1)-(o7).** They failed first (did not build), then passed:
- the park stored 1,499 or 1,500 of 1,500 tokens: the move goes ahead;
- nothing cached, or only an older 1,200-token entry: no move;
- nothing live, the live one older, or another slot holding it: the move goes ahead;
- `MOVE0=0`: never.

**Real weights: `elastic3s`** (CC_MMAP on). The setup:
- A 64 MiB conversation cache, so a parked conversation never fits (`make_room` fails).
- Two first turns (November, Papa) run in batch slots. Then Lima's first turn runs alone on the solo path: the live
  conversation, newer than both slots.
- The keep is raised beyond the Mac.

Results:
- **On B5's binary** (`07fe720`, before the fix, pause 2): it fails, as the test should. Both slots moved into
  sequence 0 (1,746 and 1,747 tokens), each over Lima: the logs show "skip parking (snapshot 247-250 MiB exceeds available
  budget)". Lima's second turn read its whole 3,298-token prompt again (`cached_tokens` 0); its answer still equalled the replay's.
- **On the fixed binary** (pause 1): **3 of 3 pass.**
  - Nothing moved. Two "not parked" lines: live 1,748 tokens, the cache holding 0.
  - Both slots retired as rank 3, "the move failed", after the 6 empty ones.
  - Lima's second turn had `cached_tokens` 1,748, the same as its replay alone, and its 200 tokens equal the
    replay's.

The normal move is unchanged: `elastic3` passed 6 of 6. The slots' conversations moved into sequence 0, 1,747 tokens
in 48.3 ms (park 44.6 ms) and 1,746 tokens in 36.8 ms (park 34.6 ms). The second turns had `cached_tokens` 1,747 and
1,746 and equal the control's. With `MOVE0=0`, `cached_tokens` was 1,549 and 1,547.

### 20.3 The re-runs on the final binary

The runs went through four pauses (`engine-pause.sh --max-s 600`), with CC_MMAP on except in `elastic4` and
`elastic5`, which set their own. Command time: 406 + 310 + 266 + 127 = 1,109 s, or 18.5 minutes. Logs are in
`agent-sdk-mvp/logs/strata/rounds/elastic-bfix-ee7e452/{p0,p1,p2,p3,st}/` and `pause{1,2,3,4}.log`.

| stage | result |
|---|---|
| `elastic3s` | **3 of 3.** 20.2. On B5's binary (`p0`) it fails, as the test should |
| `elastic8` | **4 of 4.** 20.1 |
| `elastic8off` | **1 of 1.** The old reading, recorded in 20.1: a deficit and a retire for nothing |
| `elastic3` | **6 of 6.** 20.2 |
| `elastic13` | **5 of 5.** Part 5: the 5 empty slots retired idle (10.9 s and on). Part 1: room −0.47 GB running (B5: −31.2 GB), present at most 3. Part 2: 5 added at their `BGEN`. Part 6: largest gap 0.021 s. 13 of 13 answers equal |
| `elastic` | **9 of 9.** The VM with 3 answers running: withdrawn 4096 → 2579 MiB, B4 evicted 3 conversations (686 MiB), then 4 slots retired, rank 3, at 1.78, 2.81, 3.85 and 8.98 s. 5.4 GB came back. FIFO under pressure (first tokens 6.9-7.0 s apart, admitting at most 3), and the 4 added back. Site (d): 4 retired 28.9-31.7 s before the solo DONE, 4.93 GB back, largest gap 0.044 s. 24 of 24 answers equal the switch-off engine's |
| `elastic5` | **7 of 7.** The source registered. WARN idle: every idle slot retired. NORMAL: back in 0.31 s, 8 added. WARN with 3 running: idle slots retired, the 3 went on. NORMAL: back in 0.21 s, 5 added. 16 of 16 answers equal |
| `elastic4` | **7 of 7.** Withdrawn 4096 → 1220 MiB. Then 4 conversations evicted (972 MiB; footprint 22.70 → 21.76 GB) before the first retire. Grown back 256 → 4096 MiB after 28.7 s. The newest parked and the last live conversation were restored (1,613 and 1,612 tokens) and equal the control's |
| self-test | elastic and CC_MMAP on: **PASS, 62 checks.** Both off: **PASS, 51 checks**, as before |

**`elastic`'s fourth retire** came at 8.98 s, where B5's came at 4.98 s. After the third retire, the room read
−0.93 GB, inside the 1 GB retire hysteresis, so nothing retired until it fell to −1.32 GB. All of those readings
were busy ones (`busy=1`), and the gap is the hysteresis, not the reading.

### 20.4 The default and the other backends

- **`unifdef` diff against `67ce601`: 0 lines.** The only shared file touched is `generate.cpp`, and every change
  there is in the `STRATA_GPU_METAL` elastic block. The rest is Metal-only: `arena_budget.h`, `elastic_driver.h`,
  `window.cpp`, `window_batch.inc` and `arena_budget_test.cpp`, plus `batch_e2e.py`. **CUDA and HIP are
  byte-identical.**
- **With the switch unset**, none of it runs:
  - `slot_room` refuses without the switch;
  - `el_tick` returns at once, so `el_gpu_t` is never set;
  - `el_move0` is never set.

  `own_out` defaults to false, so the self-test's X calls to `slot_room` read as before. No switch-off server here
  (every `-ref` and `-alone`) logged a `SLOTS` line, a base line or a "not parked" line.
- **`/health`** keeps its keys, since `server.py` is unchanged. Its `SLOTS` parser ignores `file_mib=`, `own_mib=`
  and `busy=`.
- **ctest**: 8 of 8 pass. **`arena_budget_test`**: 166 checks pass.

### 20.5 What is left, and known limits

- **Others' file cache that grows while the engine idles** is taken for the engine's own pages, at most the pack's
  38.51 GB. That reading errs low: a retire may come early under pressure, never an add that does not fit.
- **Others' file cache dropped while the engine idles** still counts until the next busy reading. That reading errs
  high. It was not seen here.
- **Before the first window there is no base.** The reading is then `arena_avail`'s, so right after the load, if the
  pack is still in the file cache, it counts as available. The start reading (`stream_arena`, `init_slots`) is
  unchanged as well.
- **The MTP pack** (`Wm_`, about 0.9 GB) may not be wired at a busy reading if the window did not use it. It then
  counts in the base, at most 0.9 GB high.
- **The 0.5 s busy window** holds because the release comes at least ~1.2 s after the last command buffer, and 6 s
  after a wave of agents. A Metal that released sooner would make a busy base too high, and the reading would err
  high until the next busy reading.
- **The pack's own pages evicted while the engine idles** (a VM growing past free memory takes them) shrink the
  file-backed count by the same amount, so the idle reading stays flat, too high by that part, until the next busy
  reading (the next request's first window). An add after idle can then go through and be retired once windows run.
- **Another process mapping a pack** (a second engine, or any program wiring or releasing a large mapped file) moves
  the file-backed count, and that move is taken for this engine's own, up to the pack's size.
- **The inactive term** takes the whole inactive + speculative rise, up to the pack. On a host with few inactive
  pages at the base, other programs' pages going inactive while the engine idles would read as the engine's own
  (up to ~20 GB here), so an idle retire could come for nothing. On this Mac the file-backed term binds instead.
- **20.2 covers sites a and b only.** At sites (c) and (d), a conversation that only a slot held is still lost (17.5).
- **Still open from 19.6:**
  - the sticky event level;
  - no real macOS event seen;
  - the swap-out rule not met on a real rate;
  - B6's touch;
  - §5.3's add eviction, the CRITICAL floor eviction and an eviction at site (c) not run on the real weights;
  - the VM's 17 GB is still the sim file's.

### 20.6 The start's reading without the pack's own pages (2026-10-19, d7b4992)

20.5's "before the first window there is no base" showed on the live Mac: the same Mac read 26 to 82 GB at a start, as
the pack's pages (IQ3_S, 55.71 GB wrapped) sat in the file cache or not, so the start made 8 slots on one restart and
0 on the next. With the VM up the honest figure was about 22-25 GB.

- **The rule.** Before the first busy reading (`init_slots` under `STRATA_METAL_SLOTS_ELASTIC=1`, and the driver's
  readings until a window runs) the whole wrapped pack comes out of both the file-backed and the inactive + speculative
  terms (`arena_avail_own_out`; `OwnFileCache::start_whole`). Which queue its pages sit on is unknown, so the reading
  errs low (by the pack's pages that are active or not resident), never high; the first busy reading gives 20.1's base.
- **The setting.** `STRATA_METAL_SLOTS_OWN_START` (default 1; 0: as 20.1, nothing taken out before the base).
- **Checks.** `arena_budget_test` n9a-n9e. The live start at 10:45: available 79.7 -> 24.0 GB, 4 slots, a fifth added
  at the first agent.
- **The cost.** A start can make few slots, even 0; slots are then added at admission once the first agents arrive
  (seconds, 7 ms an add).

### 20.7 The start's reading while the GPU still holds the pack wired (2026-10-19, db37817 + b60c6dd)

One live start read 12.6 GB where about 24 GB were (0 slots; the first admission's room was 11.0 GB).

- **The cause.** The GPU's wiring of the last command buffer lasts a few seconds (stream.cpp), and the load's own GPU
  work comes just before `init_slots`. A wired pack is in neither the file-backed nor the inactive count: measured
  with the engine idle, `vm_stat` read 65.4 GB wired and 13.4 GB file-backed, while `mincore` found all 54.82 GB of the
  shard resident. 20.6 took the whole pack out of a 14 GB file cache that held none of it.
- **The rule.** macOS's wired count at least the pack's bytes means the pack is still wired: nothing comes out
  (`arena_pack_wired`). Unwired, this Mac's wired count is 6.2-6.5 GB (about 22 GB with the VM up); wired, 61-65 GB,
  so the two sides lie far apart. That reading is then the base, as a busy one is (20.7b: `OwnFileCache` takes its
  file-backed and queue counts; `init_slots` sets them), so the readings after it take the rise as 20.1 when the pack
  unwires a few seconds later. Without 20.7b the first start read right (43.1 GB, 8 slots) and then dipped 11 GB low
  (room -1.4 GB, then 0.08 GB) once the pack unwired, until the first request.
- **The setting.** `STRATA_METAL_SLOTS_OWN_WIRED` (default 1; 0: 20.6 even with the pack wired).
- **Measured and dropped:** `mincore` on the pack: it works across processes but takes 0.8 s a pass over 54.8 GB, and
  it reports wired pages as resident, so it cannot tell the two cases apart.
- **Checks.** `arena_budget_test` n9f-n9k; batch_e2e's slot stages 22 of 22 (twice) and the self-test 62 of 62; four
  back-to-back starts at keep 11 with the VM off: 42.6-42.8 GB, 8 slots, room 11.6-12.0 GB before the first request
  and about 10.6 GB after it, no retire. Live since 13:10 (pinned worktree daily-b60c6dd).
- **Left.** A start that comes after the pack unwired still takes 20.6's path and can read low until the first
  request (live 13:10: room 1.8 GB at the start, 8.6 GB after the first requests). It never reads high.
