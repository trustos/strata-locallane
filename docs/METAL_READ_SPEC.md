# Faster prompt reading on Metal (the read study): design

Branch `mb-read` in `Strata-wt/read`, on the daily engine's commit `67ce601` plus `795cbce` (the per-kernel profile
tooling: `STRATA_METAL_KPROF_PROMPT`, `metal/tools/read_prof.py`). Line numbers below were read at `795cbce`.

This spec is built from two studies made on 2026-10-16: a profile of the read on the GPU (10 min of GPU in 5 pauses;
logs in `agent-sdk-mvp/logs/strata/rounds/read-prof-1..4`) and an account of where a wave's fresh prompt tokens come
from (logs and code only; `logs/strata/rounds/read-acct`). I re-checked every number this spec relies on against those
logs, the wave logs (`strata-i3-*`, `strata-n1-*`) and the code. Where a number differs from what the studies
reported, the one here is the one I recomputed. Anything I could not check is marked **(not checked)** or
**(estimate)**. No GPU was used to write this spec.

Rules for everything below:
- **AGENTS.md:** a new feature is opt-in, and the default path stays byte-identical. CUDA and HIP code stays
  byte-identical: every change under `src/` and `include/` sits inside `#if defined(STRATA_GPU_METAL)`. New code goes
  in `metal/` where it can.
- **Identity:** an answer decoded in a batch slot must equal the same conversation decoded alone (`batch_e2e.py`
  parity). For each lever this spec says whether it keeps today's numbers bit for bit (no quality re-test needed) or
  changes the numerics (then it needs the canaries before it can be the default).
- **The daily engine decodes greedily.** Agents send temperature 0.6, but `STRATA_METAL_SAMPLING` is not set in the
  daily config, so every answer is the greedy one (the wave log says so: "a request asked for temperature > 0, but
  STRATA_METAL_SAMPLING is not 1: decoded greedily", `strata-i3-int-67ce601-1/engine.log`). This matters for the
  drafter lever (R2).

## Summary

- A 2,048-token piece takes about 1.3 s. About 86% of it is the main model on the GPU. The other 14% is two steps
  around it: reading the piece's PLE rows on the host while the GPU waits (7%), and the MTP drafter layer over the
  piece's rows, run as 256 small groups through the decode kernels (7%).
- On the GPU, the matrix work is already near the chip's rate: dense GEMMs at 57-63 TFLOPS, expert GEMMs at 44-46.
  The time beyond the matrix math sits in QSA attention (15% of GPU time at the start of a prompt, 27% at 16K cells,
  about the wave's average position), the HC norm and GEMMs (12%), the GDN scan (10%) and expert glue.
- A 14-agent wave reads about 468K fresh tokens. That is about 400 s of read wall clock, but about 110 s of that is
  the other slots decoding between pieces, so the read itself is about 290 s at about 1,600 tok/s.
- The three best read levers together make the read about 13-16% faster (about 1,600 -> 1,850-1,900 tok/s in a
  wave), which saves about 40 s of the wave's 1,070 s (about 4%). The first one is bit-identical and takes under a
  day.
- Separately, the replay itself reads about 89K tokens per wave that a real fan-out would not (each replayed agent
  has its own session id in the system prompt). Fixing the replay is a measurement correction worth about 55 s at
  today's speed, not an engine speedup.
- The 7% gap between the merged build and the cache-only build is not the read (both read at the same speed). It is
  the slowest agent's path. Section 6 says what that means for testing these levers.

---

## 1. Where a read's time goes today

### 1.1 One 2,048-token piece

136 pieces in the profile runs (`"strata metal: prompt 2048 tokens in"` lines, `read-prof-1`, `-2`, `-4`, all
folders; printed by `Window::prompt`, `prompt_chain.inc:522`):

| Part | Mean per piece | Share | Range of run means | What it is |
|---|---|---|---|---|
| Wall | 1,306 ms (median 1,293) | 100% | 1,172-1,509 | |
| GPU | 1,117 ms | 86% | 1,001-1,310 | the chunk's one command buffer |
| Host rows | 93 ms | 7.1% | 79-131 | the embedding (about 2 ms) and the PLE rows; the GPU is idle |
| Drafter rows | 89 ms | 6.8% | 76-106 | the MTP drafter layer over the piece's rows (`mtp_prefill`) |

The three run one after another: in the steadiest run (`read-prof-4/solo-2048`), 1,001 + 88 + 80 = 1,169 ms against
a wall of 1,172 ms.

Code (checked):
- `pc_chunk` (`prompt_chain.inc:105-131`) dequantizes the embedding rows, then computes the PLE row ids with
  `ngram_rows` from the token ids and the two tokens before them (`ss.ple_prev`), then calls
  `ss.ple.table->gather_batch`, which issues one reader ticket for all the piece's rows and waits for it
  (`ngram.cpp:507-543`). Only then does it build the dispatch list and call `cx_->run(ds)` (`:374`), which blocks
  until the GPU is done.
- The PLE row ids depend only on the token ids and `ple_prev`. So the next piece's rows can be known before the
  current piece runs.
- The reader was built to allow this: "a chunk's reads can run while the previous chunk computes"
  (`ple_reader.hpp:11-12`). The Metal prompt path does not use it.
- `mtp_prefill` (`window.cpp:2053-2075`) runs the drafter layer over the piece in groups of `MAXT` = 8 rows through
  the decode kernels (`mtp_encode`), 256 groups for a 2,048-row piece, in one command buffer.

Not pinned down: how the 93 ms of host rows splits between waiting for the SSD, the row cache and decoding rows on
the CPU **(not checked)**. More I/O threads changed little (`STRATA_IO_THREADS` 16 / 32 / 64: 88 / 83 / 79 ms per
piece, `read-prof-4`). The levers below do not depend on the split.

### 1.2 GPU time by kernel class

From `read-prof-1/profile/engine.log` (`STRATA_METAL_KPROF_PROMPT`). That mode runs every dispatch in its own
encoder, so its totals are close to a normal run but not equal to one. Grouped here by class:

| Class | Chunk 1, cell 0 | Chunk 10, cell 16,384 | Rate |
|---|---|---|---|
| Routed experts (mm_gu3, mm_down3, gather, combine, place, out) | 296 ms (34%) | 296 ms (30%) | gate/up 45.9, down 43.9 TFLOPS on padded rows |
| Dense GEMMs (attention q/k/v/gate, out, shared expert, router) | 213 ms (24%) | 210 ms (21%) | 57-63 TFLOPS for the big ones |
| QSA attention (prep, scores, top-k, attention, merge) | 133 ms (15%) | 267 ms (27%) | not counted by the profile |
| HC norm (gr_norm_h) and HC GEMMs | 114 ms (13%) | 115 ms (12%) | HC GEMMs 39-41 TFLOPS |
| GDN scan (gdn_scanr_4, pre, post) | 92 ms (11%) | 91 ms (9%) | a serial recurrence |
| Dequantizing dense weights (dq_f16) | 19 ms (2%) | 19 ms (2%) | 460-750 GB/s |
| Kernels in total | 871 ms | 1,002 ms | |

Also from the same log:
- The expert plan pads 20,480 routed rows (2,048 x 10) to 23,072-24,080 rows in 16-row tiles: 85-89% are real rows.
- QSA at 16K cells: `qsa_attn_mm` 184 ms, `qsa_merge` 46 ms, `qsa_topk` 12 ms, `qsa_score_mm` 8 ms.
- `qsa_attn_mm` (`qsa_prompt.metal:25`) gives one simdgroup to one token, one KV head and one chunk of 64 selected
  cells: a 12-row matrix. It writes a partial result per chunk (`part[t][chunk][QH][QD + 2]`), and `qsa_merge`
  reads them back. That partial traffic is the target of lever R3.

The wave's fresh tokens sit at cell 20-23K on average (weighted by tokens, from the four waves' engine logs), so the
16K table is close to a wave's average. QSA grows slowly past it: `qsa_prompt_parity --bench` at cell 30,000 gives
16.5 + 3.8 = 20.3 ms per layer for attention and merge, against 19.1 ms in the 16K profile
(`read-prof-3/qsa_prompt_parity_bench.txt`).

### 1.3 The rate against the chip

- The model does about 13.2 GFLOP per token (6.6B active parameters). During the GPU part of a piece (1.0-1.1 s)
  that is about 24-27 TFLOPS. Over a whole piece it is about 21 TFLOPS. Over a wave's read wall clock
  (1,170 tok/s, with the other slots' decoding between pieces) it is about 15 TFLOPS.
- The chip multiplies at 45-60 TFLOPS (MLX, measured). The dense GEMMs already run at that rate. The expert GEMMs
  run at 44-46 TFLOPS on padded rows, about 39 on real rows. So the matrix math has little left to give. The rest of
  the gap is QSA, HC, GDN and expert glue (about half of GPU time together), the 7% of the piece the GPU sits idle,
  and the 7% the drafter takes.
- The prompt-chain bench (GPU only, no host rows, no drafter) reads 20,480 tokens in 10,357 ms of GPU: 1,977 tok/s
  (`read-prof-3/prompt_chain_mm.txt`). The engine reads at about 1,600-1,700. Most of the difference is the 14%
  of host work above.
- The study's estimate that `qsa_attn_mm` does only about 6-7 TFLOPS of useful work **(not checked; the profile does
  not count QSA FLOPs)**.

### 1.4 Settings that exist and do not help

| Setting | Measured | Verdict |
|---|---|---|
| Piece 4096 / 8192 rows (`STRATA_METAL_PROMPT_CHUNK`) | a 20K read alone: 1,485-1,593 / 1,526-1,529 tok/s against 1,631-1,746 at 2,048 (`read-prof-1`, `-4`). At 4,096 only 7 of 8 slots fit ("batch slots: 7 of 8 fit", `read-prof-2/mixed-4096/engine.log`) | slower, and costs a slot |
| Piece 1024 rows | a 20K read beside 7 decoding slots: 22.5 s against 17.5 s at 2,048 (`read-prof-2`) | 25% slower; the longest stall for the slots drops 1.50 -> 0.89 s |
| Decode share 0.25 / 1.0 (`STRATA_BATCH_DECODE_SHARE`, today 0.5) | read 18.3 / 28.5 s against 17.5; decoders 23 / 69 tok/s against 53 during the read | moves time between the reader and the decoders. Those two runs came later in the pause, after the GPU had slowed (GPU per piece 1,282 / 1,253 ms against 1,014), so they are not a clean comparison |
| PLE I/O threads 32 / 64 (`STRATA_IO_THREADS`, default 16) | host rows per piece 83 / 79 ms against 88 | about 5-10 ms |
| The existing `qsa_flash` kernel | one layer, 2,048 tokens: 9.44 against 9.60 ms (attention + merge) at cell 0, 20.95 against 20.31 at cell 30,000; the whole chain 10,656 against 10,357 ms (`read-prof-3`) | not faster |
| The existing `mm_gu4` (32-row tiles) | gate/up 4,637 against 4,762 us at T 3,000; down 3,300 against 2,496 us (`moe_mm_parity.txt`) | net slower: 32-row tiles pad more |

### 1.5 The GPU slows down under load

The same settings run back to back went from 1,001 to 1,146 ms of GPU per piece (`read-prof-4/solo-2048`, then
`solo-2048-io_threads16`, which is the default too), and from 1,014 to 1,282 ms within one pause (`read-prof-2`).
That is 15-25% within a few minutes. The cause is not known **(not checked; heat is a guess)**. Any A/B must
alternate the two versions within one pause (A B A B), never run all of A and then all of B.

### 1.6 Where a wave's fresh tokens come from

Recomputed from the `strata serve: prompt` lines of the four 14-agent waves (BYIELD parts included):

| Wave | Prompt tokens | Fresh read | Reused | Read wall | Of it, slots decoding between pieces | Read alone | Rate alone |
|---|---|---|---|---|---|---|---|
| `strata-i3-cc-706ee4d` | 2,409K | 487.3K | 80% | 416 s | 115 s | 301 s | 1,620 tok/s |
| `strata-i3-cc-706ee4d-2` | 2,083K | 449.3K | 78% | 396 s | 109 s | 287 s | 1,564 |
| `strata-i3-int-67ce601-1` | 2,172K | 456.9K | 79% | 392 s | 108 s | 284 s | 1,609 |
| `strata-i3-int-67ce601-2` | 3,054K | 478.0K | 84% | 407 s | 109 s | 298 s | 1,603 |

The canary rounds (`strata-n1-int-67ce601-r1..r3`, 6 agents) read 181-209K fresh tokens each, in 145-176 s of read
wall clock.

What the fresh tokens are (`read-acct/table.md`, `appended.md`; I checked the totals per wave and the one miss):
- **First requests, 113K a wave (24%).** Every agent's first request reads from token 0. The replay starts each
  agent as its own `claude -p` session, and that session's id is in the system prompt at token 6,206, before the
  root checkpoint at about 7,530 (6,960 for agents without the output schema; `read-acct/prefix.md`). So no agent can reuse another agent's start. With one
  parent session id, as real subagents have, 86% of the first prompts would be shared, and the root checkpoint could
  serve 89,376 tokens a wave **(from rendering the prompts with Strata's template; not measured on a live run)**.
- **Appended each turn, 336-365K (74%).** Almost all of it is tool results (326-353K), mostly whole episode files of
  8K-34K tokens. No agent got the same result twice. Tool calls read back: 7.5-9.5K (about 2%).
- **Re-reads after a cache miss: one event in four waves.** Conversation `c4f40ffe` in `strata-i3-cc-706ee4d`: a
  28,493-token prompt read from 0 (25.5 s, `engine.log:377`) right after the cache went over its 16 GiB budget and
  evicted (`:362-374`).
- Nothing else.

The rule that keeps fan-out agents from sharing a start in production: a new request can start from a parked
conversation or an idle slot's checkpoint, but never from a running slot (`generate.cpp:11094`:
`if (sl.active || !sl.cached || sl.cvec != want_cvec) continue;`).

---

## 2. The levers, ranked by wave seconds saved per day of work

How read seconds turn into wave seconds: a read stops every slot, so a second of read saved is about a second of
wave saved. The load model says so: making the read 1.5x faster removes about 97 s of read and 1.6 min of wave
(`logs/strata/studies/sens.out`, "prompt read speed x"). That model was built on `eac9240` **(modelled, not
measured)**. Below, a lever's wave seconds = its share of read time x about 290 s of reading a wave.

About a third of the fresh tokens (28-32%) are in the first piece of their read. The wave has 2.8-3.1 pieces per
read (84-98 reads a wave).

| # | Lever | Read time saved | Wave s saved | Work | s per day | Identity |
|---|---|---|---|---|---|---|
| R1 | Read the next piece's PLE rows while the GPU runs this piece | about 85 ms of the 93 on pieces 2 and on; 4.5-5% of read time (6.5% with first pieces too, R1b) | 13-14 (19 with R1b) | 1 day (+1 for R1b) | about 13 | **bit-identical** |
| L1 | Replay with one parent session id (agent-sdk-mvp, not Strata) | up to 89K fresh tokens (19%) in the replay | up to about 55 | half a day + 2 waves at night | high, but it fixes the measurement | engine unchanged |
| L3 | Conversation cache 16 -> 24 GiB (config) | 6.9K a wave on average (1.5%), 27.7K in the worst wave | about 4 (17 in the worst) | an hour + a memory check | high, but small | no new code path |
| R2 | The drafter's prompt rows through the prompt GEMM kernels | 55-65 ms of the 89 (estimate); about 4.5-5% | 13-15 | 3-5 days | about 3-4 | the drafter's numbers change; **answers should stay equal under greedy decoding (to test)** |
| R3 | Fewer QSA partials (3-4 cell chunks per simdgroup) | 25-55 ms per piece past 2K cells (estimate); 2-4% | 6-12 | 2-3 days | about 3-4 | **numerics change** |
| L2 | A new conversation may start from a running slot's checkpoint | production fan-outs: about 52K a 14-agent wave (11%); in today's replay probably close to 0 | about 30 in production | 3-5 days | about 6-10 (production only) | like a restored turn: not bit-identical to reading from 0 |
| R6 | GDN scan in chunks on the matrix units | 40-50 ms of 92 (estimate); 3.5% | about 10 | about a week | about 2 | numerics change |
| R4 | QSA attention shared by neighbouring tokens | unproven: 100-150 ms if 2-3x faster | 0-33 | 1-2 weeks | unknown | numerics change |
| R5 | Less expert-tile padding (an 8-row last tile per expert) | about 13 ms (half the padding) | about 3 | 2-3 days | about 1 | probably bit-identical (to prove) |
| R7 | A decode window in the middle of a piece | 0 | 0 | 2-3 days | 0 | bit-identical; halves the slots' longest stall |
| L4 | Cap large tool results in the gateway | 85-101K at an 8K cap | 0-60, unclear | gateway + quality runs | — | changes what agents read: not recommended |
| L5 | Stop reading back the agent's own tool calls | 7.5-9.5K | about 5-6 | — | — | changes the model's input: not worth it |

### R1. Read the next piece's PLE rows while the GPU runs this piece

- **What.** While `cx_->run(ds)` (`prompt_chain.inc:374`) blocks on the GPU for about 1 s, a helper thread computes
  the next piece's PLE row ids and runs `gather_batch` for them into a second row buffer. The next `pc_chunk` uses
  those rows if they were made for exactly its tokens, its first cell and its `ple_prev`. Otherwise it drops them and
  gathers as today.
- **Where the next piece comes from.**
  - With `--batch` (the daily engine: `"parallel": 8`), `read_part` (`generate.cpp:11728`) reads one piece per
    `sp.run` call. It knows the next piece `[r, r2)` before it reads `[q, r)`. A new call,
    `strata::metal_engine::window_prompt_ahead(ids + r, r2 - r, r)`, goes inside the `#if defined(STRATA_GPU_METAL)`
    block that is already there (`:11739-11743`), with `r2` computed by the same rule as `r`.
  - Without `--batch`, `Window::prompt`'s own loop (`prompt_chain.inc:508`) passes `tokens + c + C`.
- **Safety.** `PleTable` is not built for two callers at once. The helper is joined before `pc_chunk` returns, so the
  decode windows between pieces (which gather their own rows, `window_batch.inc:698`) never run beside it. The helper
  needs about 90 ms; the GPU takes about 1 s, so the join waits for nothing. A BYIELD, a BSTOP, a cancel or a picture
  between pieces only means the ahead rows do not match and are dropped.
- **Cost.** One more row buffer of 2,048 x 2,560 floats (21 MB), one thread, about 150 lines in `metal/` plus a
  3-line hint in `generate.cpp` inside the Metal block. No change to `src/kernels/ngram.cpp`.
- **Identity: bit-identical.** The same row ids, the same table, the same decoding of the bytes into the same buffer
  the GPU reads. Only when the rows are fetched moves.
- **Tests.**
  - `STRATA_METAL_PLE_AHEAD=check`: also gathers the normal way and compares the two buffers byte for byte; the
    profile line counts mismatches (must be 0).
  - `batch_e2e.py` parity stage with the flag on (slot answers equal solo answers), and answers equal with the flag
    off.
  - `read_prof.py solo:2048` and `mixed:2048` with `STRATA_METAL_PLE_AHEAD=0` and `=1` alternated (A B A B) in one
    pause of at most 10 minutes. Expected: host rows below 10 ms on pieces 2 and on, and a 20K read about 6% faster
    alone.
- **R1b, the first piece of a read** (about 30% of fresh tokens): nothing runs on the GPU before it inside the read.
  Two ways, decided by a host-only bench (step 2):
  - gather the first piece's rows on the helper while the driver runs one more decode window for the slots, when
    some slot is decoding (a change in the driver, inside a Metal block);
  - or, if most of the 93 ms turns out to be SSD wait, prefetch the rows into the reader's row cache when the request
    arrives.

### L1. Replay a wave the way production runs it

- **What.** `tests/replay.py` (or the replay gateway) gives all agents of a wave one parent session id in the system
  prompt, as real subagents have. This is in `agent-sdk-mvp`, not in Strata.
- **Why it ranks high.** It moves the baseline that every later number is measured against. Up to 89K of the wave's
  468K fresh tokens are a replay artifact.
- **How much the engine would reuse today.** In `strata-i3-int-67ce601-1`, 13 of the 14 first requests generated 1
  token and were parked right away (`engine.log:61-97`: "parked 8185 tokens", then the next agent's read). If the
  next agent's request picks where to resume only after that, it would find the root checkpoint parked and read only
  about 600 tokens. Whether it does **(not checked)**: the re-run will show it.
- **Identity.** Engine unchanged. The agents' input changes by one path string, so both the cache-only and the
  merged build need new baselines under the new replay.

### L3. A bigger conversation cache

- `--conversation-cache-mib 24576` instead of 16384 removes the one miss seen (27.7K re-read, about 17 s of reading
  in that wave). The memory plan grows by about 8 GB, to about 89 of the 96.2 GB cap **(the study's arithmetic; the
  engine's memory-rule line at start-up shows the real numbers)**.
- Another way: evict a finished agent's conversation first (its last reply was a final answer), not the oldest.
- This is a change to LocalLane's engine config, which is the user's to approve.
- **Identity.** No new code path. A turn that would have missed restores like every other turn.

### R2. The drafter's prompt rows through the prompt GEMM kernels

- **What.** Run the one drafter layer over the piece as one pass, like `pc_chunk` does for the 48 main layers:
  dequantize its dense weights once, use `gemm_f16` for the projections, the QSA prompt kernels for attention, and
  `mm_gu3`/`mm_down3` for its experts. Today it runs 256 groups of 8 rows through the decode kernels, each group
  reading the weights it touches again. Opt-in: `STRATA_METAL_MTP_PROMPT_GEMM=1`.
- **Gain (estimate).** One main layer takes about 1,000 / 48 = 21 ms of GPU per piece; the drafter adds two input
  projections. So about 25-30 ms instead of 89, saving 55-65 ms per piece.
- **First, half a day of tooling.** Split the drafter rows' time into host (building 256 groups of dispatches) and
  GPU, in the profile line. If the host part is large, building the drafter's dispatch list while the main chunk runs
  on the GPU is a cheaper, bit-identical step.
- **Identity.** The drafter's K/V for prompt cells change (fp16 GEMM operands instead of the decode kernels), so the
  drafts change.
  - The answers should not: the daily engine decodes greedily, the main model checks every draft, and the tail repair
    makes a drafted answer equal the undrafted one (`METAL_BATCH_SPEC.md`, "Solo identity"). This must be tested,
    not assumed: `batch_e2e.py` drafts and parity stages, flag on against flag off.
  - What can move is draft acceptance, and with it the speed of solo turns. That matters: the wave's last request is
    a solo final answer that decodes for 33-41 s with drafts, accepting 1,763-1,769 of 2,415-2,463
    (`strata-i3-int-67ce601-1/-2`, the last request).
  - With `STRATA_METAL_SAMPLING=1` some day, sampled answers would differ token by token.

### R3. Fewer QSA partials

- **What.** Each `qsa_attn_mm` simdgroup takes 3-4 chunks of 64 cells instead of one, with a running softmax across
  them, so there are 9-11 partials per token and head instead of 33, and `qsa_merge` reads that many. The one-pass
  `qsa_flash` is not faster (1.4); the study's reading is that it puts all 33 chunks in one threadgroup and loses the
  parallelism **(not checked)**. This is the middle ground. Opt-in for the wrapped path.
- **Gain (estimate).** The partials are 33 x 24 x 258 floats per token, about 1.7 GB per layer written and read back
  at 2,048 tokens. The merge alone is 46 ms per piece at 16K cells. Expected saving 25-55 ms per piece past 2K cells.
- **Identity: numerics change** (another order of the softmax sums). Today's `qsa_attn_mm` is within rel L2
  3.1-3.6e-4 of the fp32 `qsa_attn`; `qsa_flash` is within 3.7-4.2e-4 (`read-prof-3/qsa_prompt_parity.txt`). The new
  variant should stay within that, and then the canaries decide.
- **Tests.** `qsa_prompt_parity` (rel L2 at cell 0 and 30,000), `prompt_chain` bench at 20,480 tokens,
  `read_prof.py` A/B, then 3 canary rounds at night.

### L2. Start a new conversation from a running slot's checkpoint

- In production, a fan-out's first agents start together, and each first request decodes a long reply. While agent
  1's slot runs, agents 2-8 cannot use its root checkpoint (`generate.cpp:11094`) and read their about 7,500 tokens
  from 0: about 52K a 14-agent wave.
- **Engine way.** At a window boundary, copy the running slot's cells `[0, L)` and its root checkpoint's GDN state
  into the new slot, without stopping the running one. New code in the resume choice, opt-in, Metal only.
- **No-engine way.** The gateway sends one warm-up request (the shared start, `max_tokens` 1) when a fan-out begins,
  so later agents restore it from the parked copy. Today's replay already behaves like this (its 1-token first
  requests), so the L1 re-run tells whether parking happens early enough.
- **Identity.** First requests then resume at the root instead of reading from 0. That is the same restore every
  later turn already uses, but not bit-identical to today's first requests.

### R4-R7 (later or not at all)

- **R4, QSA shared by neighbouring tokens.** Each simdgroup decodes the int8 K/V of its cells for one token only.
  Inside the first 2K cells all tokens use the same cells; past that, each token picks its own top-k blocks, and how
  much neighbouring tokens' picks overlap is not known. First step: dump the picks of a real 20K read (one short
  pause) and measure the overlap on the host. Build only if the overlap promises at least 2x.
- **R5, padding.** Real rows are 85-89% of the padded rows. An 8-row last tile per expert would remove about half of
  the padding: about 5% of the 250 ms of expert GEMMs, about 13 ms. The study's 25-30 ms assumes all padding goes.
  Prove bit-identity with `moe_mm_parity` first.
- **R6, GDN in chunks.** `gdn_scanr_4` is 69 ms over 36 layers. A chunked form on the matrix units might save 40-50
  ms **(estimate)**. A new kernel and GDN parity; numerics change.
- **R7, a decode window mid-piece.** Splitting the piece's command buffer at layer 24 and running one decode window
  there halves the slots' longest stall (1.5 s -> about 0.75 s at 2,048 rows) without the 25% loss of 1,024-row
  pieces. No throughput gain. Should be bit-identical (the same dispatches, one more boundary): check with parity.

---

## 3. Expected read rate and wave time

Base: a wave's piece takes about 1,280 ms (2,048 tokens at 1,600 tok/s), and the wave reads about 468K fresh tokens
in about 290 s of reading. Wave seconds follow read seconds about 1 to 1 (section 2, modelled).

| After | Saved per piece | Read rate in a wave | Reading a wave | Wave (today 1,070 s) |
|---|---|---|---|---|
| Today | — | about 1,600 tok/s | about 290 s | 1,070 s |
| + R1 (pieces 2 and on) | about 60 ms on average | about 1,680 | about 279 s | about 1,056 s |
| + R1b (first pieces too) | about 85 ms | about 1,715 | about 273 s | about 1,050 s |
| + R2 | about 145 ms | about 1,800 | about 260 s | about 1,040 s |
| + R3 | 170-200 ms | about 1,850-1,900 | about 247-254 s | **about 1,025-1,035 s (-3% to -4%)** |
| + L1 (the replay as production runs it) | 89K fewer tokens | same | about 200-205 s | **about 980 s** |

- Alone (no slots decoding), a 20K read would go from about 1,680 to about 1,950-2,000 tok/s.
- L1 is a correction of the measuring stick, not a speedup of real fan-outs. At today's read speed it alone moves
  the replayed wave by about 55 s.
- The ceiling of this direction: with no host time at all and QSA twice as fast, a piece would be about 960 ms
  (about 2,130 tok/s), and the wave about 1,000 s. The read is not where most of the wave goes; decoding is.

---

## 4. Build steps, in order

Each step is opt-in (off by default), Metal only, and testable alone. GPU use goes through `tests/engine-pause.sh`,
at most 10 minutes a pause while the user works. Canary rounds run at night.

1. **R1: PLE rows ahead** (under a day of code + one pause).
   - `STRATA_METAL_PLE_AHEAD=1|check`.
   - The second row buffer and the helper thread in `window.cpp`.
   - In `pc_chunk`: use the ahead rows when they match; start the helper just before `cx_->run(ds)` (and before
     `pc_kprof`'s timed run); join after it.
   - `window_prompt_ahead` in `window_batch.h/.inc`, called from `read_part`'s Metal block and from
     `Window::prompt`'s loop.
   - Done when: the check mode finds 0 mismatches over a 20K read; parity answers are equal with the flag on and off;
     the A/B (alternated) shows host rows under 10 ms on pieces 2 and on, and a 20K read at least 5% faster alone.
2. **A host-only bench of the PLE gather** (half a day, no GPU). A small tool under `metal/tests/` that runs
   `ngram_rows` + `gather_batch` over the 2,048-token pieces of a recorded wave prompt against the real table, with
   the reader's stats: time hashing, waiting on the SSD, hitting the row cache, decoding. It decides R1b's form.
3. **R1b: first pieces** (a day, only if step 2 shows at least 40 ms of a first piece can be hidden). Same check and
   A/B as step 1.
4. **L1: the replay with one parent id** (half a day, in `agent-sdk-mvp`; can run in parallel with steps 1-3).
   Re-baseline the cache-only and merged builds at night, 2 waves each, alternated. Report fresh tokens, the first
   requests' reuse, and wall clock.
5. **R2, part 1: split the drafter rows' time** (half a day + a pause): host building against GPU, in the profile
   line. Bit-identical tooling.
6. **R2, part 2: the drafter's GEMM pass** (3-4 days). `STRATA_METAL_MTP_PROMPT_GEMM=1`. A new
   `metal/tests/mtp_prompt_parity` (the drafter's K/V against today's, within fp16 rounding), `batch_e2e.py` drafts
   and parity (answers equal, flag on against off), acceptance within 1 point of today on the drafts stage, A/B.
7. **R3: fewer QSA partials** (2-3 days). `STRATA_METAL_QSA_GROUP=3|4`. `qsa_prompt_parity`, the `prompt_chain`
   bench, A/B, then 3 canary rounds at night before it may become the daily default.
8. **R4, first step only: the overlap of QSA picks** (a short pause for the dump, then host analysis). Build R4 only
   if it promises at least 2x on `qsa_attn_mm`.
9. Later, if still worth it after 1-7: L2, R6, R5, R7.

Shipping: steps 1, 3 and 5 can go into the daily engine on parity + A/B alone. Step 6 needs parity, drafts and an
acceptance check. Step 7 needs the canaries.

---

## 5. Risks, and what would make a lever not worth it

- **The gains are smaller than one wave's noise.** The top three levers save about 40 s of a 1,070 s wave. The same
  build's two waves differ by 42 s (16.0 against 16.7 min), and the 7% gap is 70-90 s. One wave cannot show these
  levers. Measure them on fixed inputs (`read_prof.py`, alternated), and on waves report read seconds and the summed
  agent seconds next to the wall clock (section 6).
- **The GPU slows under load** (1.5). A lever that removes GPU idle time keeps the GPU busier, and part of the gain
  might be lost if the slowdown comes from heat **(not checked)**. Long A/Bs alternate versions; the final check is
  a wave.
- **R1.** Not worth it if the alternated A/B shows less than 3% on a 20K read. Risks: a hidden second user of
  `PleTable` while the helper runs (the join at the end of `pc_chunk` rules out the known ones; the check mode would
  catch a wrong row); the SSD busy with expert reads at the same moment (the daily engine maps experts in RAM:
  "files 0 blobs" in the wave logs, so this is unlikely).
- **R1b.** Not worth it if step 2 shows the first piece's rows cannot be hidden by at least 40 ms.
- **R2.** Not worth it if the GEMM pass is not under 35 ms per piece, or acceptance drops more than 1 point: the
  wave's last, solo answer leans on drafts (33-41 s of decoding), so a worse drafter can cost the tail more than the
  read saves. Also a risk: an answer that differs with the flag on would mean the drafted-equals-undrafted rule does
  not hold for these drafts; then R2 needs the canaries too.
- **R3.** Not worth it if it saves less than 20 ms per piece at 16K cells, or its rel L2 is worse than `qsa_flash`'s
  4.2e-4. It always needs the canaries, which take nights.
- **L1.** The replay's agents may differ from production in more than the session id. The 86% share comes from
  rendering prompts, not from a live run.
- **L3.** About 8 GB more memory with a thinner margin under the cap; on a day with other heavy apps open the memory
  rule may refuse slots.
- **L2.** Copying a running slot's cells at a window boundary touches the batch scheduler; if production fan-outs turn
  out not to start together, it saves little.
- **R4.** If neighbouring tokens pick mostly different blocks past 2K cells, there is no sharing to exploit.

---

## 6. The 7% gap

- **What it is.** The merged build's two waves took 17.8 and 17.9 min; the cache-only build's took 16.0 and 16.7
  (`BACKLOG.md`, the overnight row).
- **It is not the read.** Read wall clock per wave: 392 and 407 s on the merged build against 416 and 396 s on the
  cache-only one; reading alone at 1,603-1,609 tok/s against 1,564-1,620 (section 1.6, from the four engine logs).
  On fixed inputs, alternated in one pause, a 31.8K read took 18.3-19.1 s on the merged build against 18.6-18.8 s
  (`BACKLOG.md`; `logs/strata/rounds/ab-cc-int-20261016.log` **(not re-read)**).
- **It is the slowest agent's path.** A wave lasts as long as its slowest agent, and that agent's path changes from
  run to run (one took 9 turns on the merged build, 3 on the cache-only one). All 14 agents' seconds added up: merged
  9,908 and 11,073, cache-only 11,248 and 10,879 (`BACKLOG.md`).
- **What this spec does about it.** Nothing aimed at it. A faster read shortens every agent's path, the slowest one's
  too: it waits through everyone else's reads as well as its own. The agent that reads the most in each wave reads
  for 69-76 s of read wall clock (`read-acct/turns.csv`); whether that is the slowest agent was not checked.
- **What it means for testing.** Compare builds on fixed inputs first. On waves, run at least 2 per build,
  alternated, and report the read seconds and the summed agent seconds, not only the wall clock.
- **Not studied here.** The tail of a wave is one agent decoding alone (the last request: 33-41 s of solo decoding
  with drafts). Shortening that is a decode question (solo speed, drafts), not a read question.

---

## 7. Claims from the two studies that this spec does not rely on, or corrects

- **"55 pieces, median 1,232 ms, host rows 8.2%, drafter rows 6.7%."** Recomputed over all 136 pieces of the profile
  runs: mean 1,306 ms, host rows 7.1%, drafter rows 6.8% (1.1).
- **"Routed experts 24%, dense GEMMs 27%."** Grouped by kernel class here: routed experts with their glue are 30-34%,
  dense GEMMs 21-24% (1.2).
- **"About 432K tokens per wave in about 375 s."** The four waves read 449-487K in 392-416 s once BYIELD parts are
  counted (1.6). The study's figure of about 267 s of reading alone is about 290 s here.
- **"Only agents 9-14 would reuse the root with one session id."** The replay's first requests mostly end after 1
  token and park, so more may reuse it (L1). Marked not checked.
- **"Up to 12% of expert GEMM time from an 8-row last tile."** That is the whole padding; an 8-row last tile removes
  about half of it (R5).
- **Unchecked and not relied on:** `qsa_attn_mm` at 6-7 TFLOPS of useful work; `gr_norm_h` at about 465 GB/s;
  the reason `qsa_flash` is slow; the cause of the PLE row time.

---

## 8. R1 results (2026-10-16)

- **Built (opt-in, `STRATA_METAL_PLE_AHEAD=1|check`; unset = today's engine).** `metal/src/engine/ple_ahead.h` runs
  the helper thread. The window gets a second 21 MB row buffer, made in `pc_setup`, so the slot memory rule counts it.
  In `pc_chunk`, the helper starts just before `cx_->run` and is joined right after it. The next piece first computes
  its row ids the normal way. It takes the rows read ahead (a buffer swap) only when those ids equal the ids that were
  gathered; otherwise it drops them. The next piece comes from `read_part`'s Metal block in `generate.cpp`
  (`window_prompt_ahead`, 5 lines) or from `Window::prompt`'s own loop. There is no hint across read parts: the first
  piece of each part is read the normal way (R1b, not built).
- **CUDA/HIP:** `unifdef -USTRATA_GPU_METAL` of `generate.cpp` against 67ce601 shows no difference. Every other
  change is under `metal/`.
- **Unit tests:** `ple_reader_selftest` OK. `ple_ahead_test` (Direct, Direct+cache, Mmap; decode-window gathers
  between pieces): 238 checks, 0 failed.
- **Check mode:** two 20K reads alone (the internal loop): 18 pieces read ahead, 18 checked, 0 bytes differ. A 20K
  read beside 7 decoding slots (8 of 8 fit, 10 parts, the `read_part` hint): 9 checked, 0 bytes differ.
- **Parity** (`batch_e2e.py parity`, flag on for every server, references included): all PASS. `--batch` 2/4/8: 8 of 8
  equal. Together: 2, 4 and 8 equal. The flag-on references equal the flag-off 67ce601 references
  (`e2e-int-67ce601`): 22 of 22.
- **A/B** (`read_prof.py`, `strata-q2_0.json`, so 8 of 8 slots fit; the daily config fit none at 40.8 GB free). Flag
  off and on ran in ABBA order, 3 runs of each, in one pause of 402 s. Medians:

  | | read tok/s off | on | host rows, pieces 2+ (ms) | longest slot stall (ms) | decode tok/s during |
  |---|---|---|---|---|---|
  | 20K alone (6 reads each) | 1,580 | 1,622 (+2.6%) | 78.5 -> 2.0 | - | - |
  | 20K beside 7 decoders | 958 | 1,028 (+7.3%) | 103 -> 2.0 | 1,651 -> 1,528 | 48.2 -> 48.5 |

- **Below the 5% goal for a read alone.** The hidden rows are 9 x ~78 ms of a 12.5-13.8 s read once the GPU is warm
  (5.5%). The first piece (~120 ms) stays. The GPU time per piece ran 1-2% longer with the flag on (fewer idle gaps;
  the cause was not measured). The first pair ran from a cold GPU (off first, at 999 ms a piece against
  1,196-1,231 later). The two warm pairs give +4.3% (on first) and +3.9% (off first). Beside decoders, the pairs give
  +12.8%, +3.1% and +4.8%, and the slots' longest stalls are not longer.
- **Logs:** `agent-sdk-mvp/logs/strata/rounds/read-r1-{check,check-mixed,parity,ab}/`.

## 9. R2a results (2026-10-16)

- **What.** During a prompt read, the draft (MTP) layer skips the prompt rows no draft can read. A draft at cell c
  reads the cells [c - 2,050, c], and it drafts only at or past the prompt's last row, or past a checkpoint that a
  later request resumes at. So the layer keeps the last 2,114 rows (2,050 + CUDA's 64-cell margin) before three
  places: the prompt's end, each checkpoint the read saves at a cut (root, message, turn, pin), and the periodic
  checkpoint (the first chunk end at or past `pp_next_check`). Each bound is rounded down to a multiple of 4. CUDA's
  `MtpDrafter::prefill` already skips this way (`first_needed`); Metal's branch did not.
- **Built (opt-in `STRATA_METAL_MTP_PREFILL_WINDOW=1`; unset = today's engine).** mb-read `da8d8df`, plus `a282336`.
  - `metal/src/engine/mtp_window.h` holds the rule. `Window::mtp_prefill` skips whole groups of today's 8-row
    grouping, so the rows it keeps have the same K/V bytes.
  - The driver tells the window the cut checkpoints and the next periodic one: `window_mtp_keep` and
    `window_mtp_next_check`, two Metal blocks in `generate.cpp`. `mtp.cpp`'s Metal call passes `prompt_len_`.
  - `a282336`: with the opt-in `--prompt-cache-tail`, every row is computed. Its checkpoint can land at any chunk end
    near the prompt's end. The daily config does not use it, and with it off the binary is the one measured here.
- **The saving, sized from `full=false`.** `mtp_prefill` runs `mtp_encode` with `full=false`: the host embedding
  rows, the input projections, the k/v/indexer GEMVs and `qsa_prep`, with no attention and no experts. That is the
  profile's "drafter rows", 88-97 ms per 2,048-row piece. A 20K read from 0 computes 4,241 of its 20,000 rows: 2,120
  before the periodic checkpoint at 16,384, and 2,121 before the turn cut and the end. Drafter time per 20K read fell
  from about 850 to 200 ms alone, and from 950 to 210 ms beside decoders.
- **CUDA/HIP:** `unifdef -USTRATA_GPU_METAL` of `generate.cpp` and `mtp.cpp` against 67ce601 shows no difference.
- **Unit tests:** `mtp_window_test` runs 671 checks, 0 failed. It simulates the driver's parts, pieces, chunks and
  periodic and tail checkpoints, then tests:
  - the bounds (multiples of 4, 2,114);
  - prompts from 1 to 65,000 tokens (today's groups; prompts shorter than the window skip nothing);
  - resumes at every checkpoint with 1-9,000 new rows;
  - BYIELD continuations;
  - that broken rules are caught.
- **Answers** (temperature 0):
  - `batch_e2e.py parity` with R2a and R1 on for every server: 14 of 14 PASS (`--batch` 2/4/8 8 of 8, together 2/4/8).
  - The references equal 67ce601's: 22 of 22.
  - In four more `--batch 0` servers (flag 0 1 1 0), all 22 answers were equal in every server.
- **Drafts.** In solo use the drafts are unchanged, because a draft never reads a skipped cell:
  - Twelve 20K reads followed by 200 tokens, alternated: 81/121 and 83/118 accepted/offered in every read of both arms.
  - A resume test, flag off/on:
    - A: a 20K prompt: 83/120 both.
    - B1: A's first 17,273 tokens plus a new question. It resumes at A's periodic checkpoint (16,384) and reads 914
      tokens, so its drafts reach 1,136 cells that only A wrote: 33/49 both.
    - B2: the same at 18,973 tokens: 22/40 and 22/38.
    - C: A's next turn: 54/80 both.
  - On the 22 parity prompts, `--batch 0` drafting varies from run to run with the same binary and flag. Total
    accepted/offered: off 2,569/3,253 and 2,654/3,463; on 2,605/3,361 and 2,523/3,139. Two runs with the same flag
    differ as much as on against off. The `--parallel 8` servers above repeat exactly.
  - So R2a has no measurable acceptance cost.
- **Speed** (`read_prof.py --after 200`, `strata-q2_0.json`, R1 on in both arms). R2a off and on ran in ABBA order,
  3 runs of each, in one pause of 562 s:

  | | read tok/s off | on | pairs | drafter rows per piece (ms) | GPU per piece (ms) | first 200 tokens after the read (tok/s) |
  |---|---|---|---|---|---|---|
  | 20K alone (6 reads each) | 1,664 | 1,665 (+0.0%; mean of read times +1.6%) | -1.5%, +1.0%, +5.4% | 88.5 -> 20.5 | 1,145 -> 1,175 | 93.7 -> 94.4 (engine 95.9 -> 96.7) |
  | 20K beside 7 decoders | 1,041 | 1,103 (+5.9%; mean +3.9%) | +11.3%, -2.2%, +3.4% | 97 -> 21 | 1,216 -> 1,218 | 20.7 -> 20.9 (slots do not draft) |

  Beside decoders, the slots' longest stall went from 1,520 to 1,465 ms and their rate during the read from 49.4 to
  49.0 tok/s.
- **Why a read alone gains little.** It saves about 650 ms of drafter time a read (5%), but its pieces ran 2.6% longer
  on the GPU. The same happened with R1 (1-2%). The likely cause, not proven: without the light-load gap between pieces
  the GPU runs hotter (section 1.5). The pairs spread over 7 points, so 3 pairs cannot resolve a 2% gain.
- **Not covered.** On Metal the draft layer's K/V is one buffer per process.
  - A request that returns from a batch slot to solo drafting may read cells that other reads overwrote. That is true
    today as well.
  - With R2a, other reads overwrite fewer cells, so that request's drafts can differ. Its answers cannot.
- **GPU use:** three pauses, 311 + 562 + 358 s. Test servers now stop only when idle (`batch_e2e` waits for
  `in_flight` 0; `read_prof`'s mixed mode cancels its decoders first). There were no exit crashes.
- **Logs:** `agent-sdk-mvp/logs/strata/rounds/read-r2a-{resume,parity,ab,accept}/`.
