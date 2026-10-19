# METAL_WRITE_SPEC: writing (decode) speed with 8 slots

Step 1, a study from logs and code only (2026-10-17; no GPU run). **Checked against the raw logs the same evening
(section "Validation"): levers 1-3 below are small; the large lever is the per-row cost of the dense projections.** Goal: the 14-agent wave's writing, ~70% of its
~1,000 s (Anthropic: 228 s). Rule for every lever: a slot's answer equals the same conversation continued alone from
the same point.

## Where an 8-row window's time goes

Source: kprof-b8-eac9240/tput-b8/engine.log (STRATA_METAL_KPROF): GPU 39.32 ms, 1,617 dispatches, wall minus GPU
0.75 ms median.

| family | ms |
|---|---|
| attention + QSA | ~10.4 |
| experts (gate-up 5.83, down 2.79, route 0.55, combine 0.15) | 9.3 |
| hyperconnect (down 2.04 + 2.04, up 1.81, norm 0.49) | 6.4 |
| GDN (288 dispatches) | 4.00 |
| SSM out | 3.11 |
| lm_head | 2.66 |
| shared expert | 2.3 |
| rest | ~2 |

Bytes per window (pack index, 1.3824 MB per expert): experts 8 x 10 x 48 x 1.3824 MB = 5.31 GB, dense ~2.3 GB,
lm_head 0.44 GB: ~8 GB in ~39 ms = ~204 GB/s, 36% of the chip's 572 GB/s. Bandwidth-bound, not compute-bound.
Below the roofline: lm_head 437 MB at 164 GB/s, hyperconnect 1.34 GB at 210 GB/s.

## Occupancy

Today's waves (strata-i3-20261017r-cand-*): 20,764 windows, 6.33 rows on average (79%), 40.07 ms: 158 tok/s.
Full windows: 41.76 ms, 192 tok/s; a row above 5 costs ~4.4 ms. e2e agent-b8: 689 windows, never 8 rows (6 most).

Open question before any lever here: are rows missing because agents are elsewhere (a tool running, a prompt being
read) or because the scheduler leaves a waiting request out? Check from server.log: queued requests while a window
has fewer than 8 rows. If agents are elsewhere, the lever is more rows than 8 (the kernels' limit) or reads that do not
take a window from the writers, not the scheduler.

## Expert overlap

80 picks (8 rows x 10) from 512 experts give ~76 distinct per layer, so grouping rows by expert saves at most ~5%. The
64-entry expert cache never hits at 8 rows (76 distinct > 64).

## Levers, ranked

1. **Fuller windows** (158 -> up to 192 tok/s, ~+21% writing, up to ~200 s of a 1,000 s wave). No memory, identical
   answers. First the occupancy check above (logs, no GPU).
2. **Expert kernel shape.** gate-up and down run 32-thread threadgroups (gl=32/gr=1/gs=1 and gl=8/gs=4) on 720-byte
   rows (not 128-aligned). Bench bench/moe_bench.cpp with gl=16/gs=4, and rows padded to 768 bytes (padding changes
   the pack: a later step). Target 9.3 -> 6.5 ms (~7%, ~70 s a wave). Identical if the sum order is kept; check bytes.
3. **Fewer dispatches.** 1,617 a window (1,130 + 77 per extra row): fuse route + swiglu + combine + gr_norm +
   qsa_prep per layer. Bench: a 200-step KPROF run before and after (~5 min). Gain unknown until measured; GPU time
   dominates wall (0.75 ms host).
4. **lm_head and hyperconnect at the roofline** (dense; ~4.5 ms together, 164-210 GB/s): a kernel bench each.

Every bench is a GPU run: through tests/engine-pause.sh with the user's OK (on Pro a pause sends agents to Anthropic).

## Validation (2026-10-17 evening, from the raw logs)

- **A window's cost by rows.** kprof-b8-eac9240 (batch window lines, median GPU ms): 1 row 13.86, 2 rows 15.63, 4 rows
  23.87, 8 rows 40.80 (positions ~1.3K); at ~32K: 14.24, 15.42, 24.89, 43.09. Today's waves (the engine's own
  summaries): 1 row 11.7-12.8 ms, 2 rows 17.2-17.4, 5.99-6.39 rows 36.7-40.1. So a row past the second costs
  4.2-4.9 ms and the fixed part is ~7 ms.
- **Lever 1 is ~4%, not 21%.** 6.3 -> 8 rows at ~4.9 ms a row: ~38.4 -> ~46.7 ms, 164 -> 171 tok/s. (The 192 tok/s
  above is a short-context window; the waves' windows are longer.)
- **The experts are near the chip's limit.** The log says 51 distinct experts in the last layer at 8 rows (not 76);
  the 2026-10-15 benches (mb-rows 3d7b379) measured the expert reads at 526 of 572 GB/s. Lever 2 has at most ~0.7 ms a
  window (~2%). Lever 3 (fewer dispatches) measured ~3% then (41.8 -> 40.6 ms). "Attention + QSA ~10.4 ms" is mostly
  weight projections; attention over the context (qsa_attn + merge + prep) is ~1.0 ms at 8 rows.
- **Where a row's 4.2-4.9 ms goes** (the 8-row kprof against the 1-row window): the dense projections take ~11 ms at
  1 row and ~26 ms at 8 (about 2 ms a row): gemv.metal decodes a weight unit once but each lane loads every token's x
  for it (NR = 1-2 rows a lane), so x traffic is ~8 x 4 bytes per weight against ~0.5 byte of weight. Then the experts
  (~1 ms a row after overlap) and the per-row state steps (gdn_step, qsa: 72 dispatches and ~0.6 ms a row).
  mb-rows' fix (two decoded blocks a lane) lost on registers.
- **Untried: the matrix-unit GEMV already in the tree** (metal/kernels/mma.metal: windows of 1..8 tokens, 8 x 128
  weight tiles in threadgroup memory, x loaded once per 8 rows, each token bitwise a one-token call, so the identity
  rule holds when the solo path uses it too). Not wired into the decode window; its bench was never run:
  `build-metal/mma_parity --bench` (1 / 3 / 8 tokens against the per-lane GEMV, the packs' shapes, made-up weights;
  a GPU run, so in a pause). If the dense part stayed at its 1-row cost: 8 rows ~40.8 -> ~26.5 ms, ~300 tok/s
  (+50%); the load model's row G (per-row 4.9 -> 2.5 ms) put the wave 30-40% shorter.

## Bench 1: the matrix-unit GEMV against the per-lane GEMV (2026-10-17 20:58, a 23 s pause)

`mma_parity` (read2-live build): ALL PASS, 91 checks; every format's window bitwise its one-token call.
`mma_parity --bench` (made-up weights in the packs' shapes, ~1 GB rotated so reads come from memory; microseconds a
call; log `agent-sdk-mvp/logs/strata/rounds/mma-bench-20261017.log`):

| shape | type | lane 1 tok | lane 3 | lane 8 | 8 vs 1 | mma 8 | lane GB/s 1 -> 8 |
|---|---|---|---|---|---|---|---|
| gdn qkv 2560x10240 | IQ4_XS | 27.7 | 41.7 | 89.3 | 3.2x | 190.2 | 502 -> 156 |
| gdn qkv | Q3_K | 27.9 | 54.2 | 106.8 | 3.8x | 196.8 | 404 -> 106 |
| gdn qkv | Q4_K | 30.6 | 54.3 | 121.9 | 4.0x | 141.0 | 482 -> 121 |
| gdn qkv | Q6_K | 39.9 | 58.3 | 124.3 | 3.1x | 156.2 | 539 -> 173 |
| gdn out 6144x2560 | Q5_K | 23.1 | 39.2 | 90.0 | 3.9x | 162.1 | 469 -> 120 |
| qsa q 2560x12288 | Q2_0 | 20.3 | 63.3 | 167.3 | 8.3x | 148.1 | 437 -> 53 |
| router 2560x512 | BF16 | 6.2 | 6.4 | 12.8 | 2.0x | 54.7 | 421 -> 206 |
| lm head 2560x248320 | Q5_K | 782 | 1191 | 3109 | 4.0x | 3070 | 559 -> 141 |

- **The matrix-unit GEMV as built is not the lever:** at 8 tokens 1.2-4x slower than the lane GEMV on most shapes,
  even only on Q2_0 qsa q (-11%) and the head (-1%). Its time hardly grows with tokens, but its base (decoding
  8 x 128 tiles into threadgroup memory) runs at 48-185 GB/s.
- **The per-row cost is confirmed at the kernel:** the lane GEMV reads at the memory limit for one token
  (420-560 GB/s) and 8 tokens cost 3-4x one (8.3x on Q2_0). Arithmetic: each lane loads every token's x for each
  weight it decodes (NR = 1-2 rows a lane), ~32 bytes of x per ~0.5 byte of weight at 8 tokens; at ~150 GB/s of
  weights that is ~9 TB/s of L1 loads, about the GPU's L1 limit. The kernel is bound by x loads, not memory.
  (Bench 2 refutes the last sentence: halving the x loads per weight leaves the extra token's cost where it was.)
- **What could fix it:** register tiling: decode a weight unit in small chunks (8 weights) for 4 rows a lane, load
  each token's x chunk once for those 4 rows: x traffic / 4, registers ~8 x (4 + 8) floats. Prior art: llama.cpp's
  Metal `mul_mv_ext` kernels for 2-8 columns. Target: 8 tokens at <= 1.5x one token's time on these shapes. Identity:
  a token's sums in the same order whatever the window's size (as gemv.metal keeps today), so a slot equals the
  same conversation alone; answers change against today's engine (a new golden set).

## Bench 2: the register-tiled GEMV against the lane GEMV (2026-10-17, two pauses of 40 s and 54 s)

`gemv_rt` 4908506, timed by `gemv_rt_parity --bench 0 1 2 3` and `--bench 4 5 6 7` (b3934e1); logs
`agent-sdk-mvp/logs/strata/rounds/gemv-rt-bench-b3934e1-{a,b}.log`. Times in us, the best rt tile per shape and
token count; the last column is the cost of each token past the first, (8 tokens - 1 token) / 7.

| shape | type | lane 1 | rt 1 | lane 8 | rt 8 | rt / lane at 8 | extra token, lane / rt |
|---|---|---|---|---|---|---|---|
| gdn qkv 2560x10240 | IQ4_XS | 25.7 | 20.3 | 80.3 | 65.9 | 0.82 | 7.8 / 6.5 |
| gdn qkv | Q3_K | 25.2 | 47.4 | 94.2 | 125.4 | 1.33 | 9.9 / 11.2 |
| gdn qkv | Q4_K | 20.9 | 21.6 | 90.7 | 121.0 | 1.33 | 10.0 / 14.2 |
| gdn qkv | Q6_K | 24.0 | 24.3 | 91.9 | 119.6 | 1.30 | 9.7 / 13.6 |
| gdn out 6144x2560 | Q5_K | 16.0 | 17.0 | 82.3 | 87.2 | 1.06 | 9.5 / 10.0 |
| qsa q 2560x12288 | Q2_0 | 19.6 | 15.1 | 124.9 | 115.1 | 0.92 | 15.0 / 14.3 |
| router 2560x512 | BF16 | 3.7 | 3.2 | 11.4 | 10.0 | 0.88 | 1.1 / 1.0 |
| lm head 2560x248320 | Q5_K | 764 | 769 | 2406 | 2417 | 1.00 | 234.5 / 235.6 |

- **Correct, not faster.** Bitwise equal to gemv's one-row tile (3,104 checks), but 8 tokens still cost 3.2-7.6x
  one token. On Q3_K, the format of 52 of the model's dense matrices, it is 1.3x slower at 8 tokens and 1.9x at one.
- **The bench reads one copy of the weights.** Its `copies` buffers are filled but every dispatch reads the first,
  so every shape but the head sits in the chip's cache (one-token reads up to 884 GB/s, past the memory's speed).
  The head (437 MB) streams from memory as in the engine; there the extra token costs the same in both kernels.
- **The extra token's cost is the arithmetic.** Two rows a lane halve the x loads per weight and the extra token's
  cost does not move. Each format runs its extra tokens at a similar rate: 1.7-3.4 trillion weight x token products
  a second, 3-7 TFLOPS counting a multiply-add as two. The matrix units run the prompt path's dense GEMMs at
  57-63 TFLOPS (METAL_READ_SPEC), about 10x that.
- **Times move between runs.** The lane GEMV's 8-token head took 3,109 us in Bench 1 and 2,406 us here (same kernel,
  same shape). Compare kernels only within one run.
- **Next:** the multi-token arithmetic on the matrix units (MPP matmul2d, as `dense_mm.metal` does for prompts), with
  the weights decoded on chip at the memory's speed. Bench 1's matrix kernel decoded into threadgroup memory at
  48-185 GB/s; that decode is the problem to solve. Identity: one kernel for 1..8 rows, a token's sums independent
  of the window's size. The CH=8 register-tiling work stops here (its patch is kept).

## Design 3: the multi-token arithmetic on the matrix units (2026-10-17 22:50, checked against the code and Bench 2)

- **The shader-core path has little left.** `unit_combine` (`metal/kernels/units.metal:311`) does one multiply-add
  per weight per token plus ~8 operations per 32-weight unit (scales, offsets); `X<F>::load` adds about a quarter of
  a load per product. A leaner combine can win a fraction, not the 3-6x that 8 tokens cost over one.
- **The matrix units have ~10x the arithmetic** (57-63 TFLOPS on the prompt path's dense GEMMs, METAL_READ_SPEC). At
  8 tokens the arithmetic would take a fraction of the weights' read, so 8 tokens would cost about one token's read.
- **What it could save (estimate).** One token's time with the weights streamed from memory (Bench 1, copies
  rotated) against 8 tokens today:

| shape | type | MB | 1 token, memory (Bench 1) | 8 tokens today (Bench 1) |
|---|---|---|---|---|
| gdn qkv 2560x10240 | Q3_K | 11.3 | 27.9 us | 106.8 us |
| gdn qkv | IQ4_XS | 13.9 | 27.7 us | 89.3 us |
| qsa q 2560x12288 | Q2_0 | 8.9 | 20.3 us | 167.3 us |
| lm head 2560x248320 | Q5_K | 437 | 782 us | 3109 us |

  In the window: the dense projections take ~26 ms at 8 rows against ~11 ms at 1 row. At ~1.3x one row's time
  they would take ~14 ms, so the 8-row window would take ~29 ms instead of 40.8 ms, ~1.4x the writing speed at 8 rows
  (estimate; the waves average 6.3 rows a window).
- **The hard part is the decode.** The weights must be decoded on chip into the matrix operands. An fp16 copy in
  device memory costs more than today's kernel at 8 tokens (4 bytes moved per weight against ~0.43 for Q3_K).
  Bench 1's matrix kernel decoded into threadgroup memory at 48-185 GB/s. The new one has to decode near the
  memory's speed (the lane GEMV reads at 400-570 GB/s for one token).
- **Identity.** One kernel for 1..8 rows. A token's column is computed by the same instructions whatever the
  window's size (one tile shape, padded), checked bit for bit: a window of N tokens against each token alone. One
  token must be no slower than today's lane GEMV, because solo conversations run it too. Answers change against
  today's engine (fp16 operands, as the prompt path already uses; a new golden set).
- **Corrections to the agent's note** (written without reading the files): it put gdn qkv Q3_K at 90.1 MB and qsa q
  Q2_0 at 35.4 MB, so it found no gain on gdn qkv. The bench's own bytes say 11.3 and 8.9 MB, and that finding
  fell with the sizes.
- **First build, a spike:** Q3_K only (52 of the model's dense matrices), on gdn qkv 2560x10240 and gdn gate
  2560x6144. It needs a parity and identity test and a bench with the copies rotated, each run under a minute. Go on
  to the other formats only if 8 tokens cost <= 1.5x the lane GEMV's one token, and one token is no slower.

## Bench 3: the matrix units through the old and the new API (2026-10-18 00:25, a 16 s pause)

`mm_bench` with `MMB_ONLY` = `sg_mm`, `mpp_mm_half_64_64_4`, `_16_`; log
`agent-sdk-mvp/logs/strata/rounds/mm-bench-sg-vs-mpp-20261018.log`. TFLOPS (multiply-add = 2):

| kernel | square 4096^3 | dense qkv 2048 tok | expert gu 16 tok x 1280 x 2560 |
|---|---|---|---|
| simdgroup_matrix float (`sg_mm_float`) | 0.94 | 0.93 | - |
| simdgroup_matrix half (`sg_mm_half`) | 14.2 | 14.0 | - |
| MPP matmul2d half, 64x64 tiles (as `dense_mm.metal`) | 61.7 | 59.7 | - |
| MPP matmul2d half, 16x64 / 16x16 tiles | 40.7 / 27.7 | 38.9 / 31.4 | 4.5 / 5.6 (23.3 / 18.8 us) |

- **Only the new API reaches the matrix units' rate:** matmul2d in half runs 4.4x simdgroup_matrix in half and 66x
  simdgroup_matrix in float.
- **Bench 1's matrix kernel uses `simdgroup_float8x8`** (`mma.metal:182`), the slowest path here: that, more than
  its decode, is why it lost.
- **At 16 tokens matmul2d is bound by its weight read, not the arithmetic:** 6.55 MB of fp16 weights in 18.8 us
  (~350 GB/s); the arithmetic alone would take ~2 us at 60 TFLOPS. Q3_K decoded on chip reads 0.43 bytes a weight
  instead of 2.
- **The next kernel:** matmul2d with half operands and fp32 sums, a tile of 8 tokens x 64 weight rows (the API
  takes 8 when the other side is a multiple of 16), K in Q3_K's 256-weight blocks. The threadgroup's lanes decode
  Q3_K into threadgroup memory as half, then matmul2d reads it from there (pattern: `dense_mm.metal:44-56`).

## Bench 4: the matrix-unit GEMV, Q3_K (gemv_mx a82dae3, 2026-10-18 00:45, a 17 s pause)

`gemv_mx_parity` (473d490) and `--bench 0 1`, weight copies rotated; logs
`agent-sdk-mvp/logs/strata/rounds/gemv-mx-{parity,bench}-473d490.log`. Times in us, the best TN/SG variant.

| shape, Q3_K | lane 1 / 3 / 8 | matrix 1 / 3 / 8 | matrix / lane at 1, 8 |
|---|---|---|---|
| 2560x10240 | 27.4 / 47.1 / 110.8 | 89.3 / 103.1 / 104.7 | 3.26, 0.95 |
| 2560x6144 | 17.8 / 30.5 / 61.1 | 63.3 / 66.6 / 73.5 | 3.56, 1.20 |

- **Correct:** ALL PASS (540 checks, rerun here), a token alone equal bit for bit to the same token in a window.
- **The matrix arithmetic is as cheap as expected:** 8 tokens cost 1.17x one token (2560x10240).
- **The decode and feed are the problem:** 11.3 MB in 89 us is 126 GB/s, a quarter of the memory's speed, against
  ~410 GB/s for the lane GEMV at one token. It must come near that, for one token too: solo conversations run it.
- **Likely costs (to test, not measured):** 20 matmul2d calls per tile (K is static 128 a call, which a
  cooperative destination requires), each between two barriers, with no overlap of the next chunk's loads; and
  the reference-arithmetic decoder (`DW`) instead of the lane GEMV's `Dec`.
- **Next round, two variants:** (1) fewer, longer calls: K 512 a call, the lane's `Dec` plus the scale and offset,
  half4 stores, the next chunk's bytes loaded before the current matmul; (2) a register path: both operands
  cooperative tensors (16 tokens padded x 32 rows x K 32), the weights decoded straight into the cooperative
  tensor's elements (`coop_layout` prints the per-lane map), no threadgroup memory and no barriers.

## Bench 5: the two faster-decode variants (gemv_mx2 7438522, gemv_mxr c73c92b, 2026-10-18 02:04, a 19 s pause)

`gemv_mxr_parity --bench` at 0c763ae, which fixes its lane column: the agent's version gave the lane GEMV raw halves
and the output buffer in the sums' slot; it now reads xprep's planes as `gemv_mx2_parity` does. Weight copies
rotated; log `agent-sdk-mvp/logs/strata/rounds/gemv-mxr-bench-0c763ae.log`. Times in us, the best variant of each.

| shape, Q3_K | lane 1 / 3 / 8 | gemv_mx 1 / 3 / 8 | gemv_mx2 1 / 3 / 8 | gemv_mxr 1 / 3 / 8 |
|---|---|---|---|---|
| 2560x10240 | 27.1 / 47.0 / 95.2 | 88.0 / 92.1 / 103.1 | 150.1 / 172.7 / 218.9 | 560.9 / 561.6 / 564.4 |
| 2560x6144 | 17.8 / 30.4 / 61.2 | 63.0 / 65.5 / 72.4 | 92.7 / 135.2 / 172.3 | 546.5 / 547.4 / 549.1 |

- **Correct:** gemv_mx2 ALL PASS (180 checks), gemv_mxr ALL PASS (60), both rerun here; rel L2 <= 2.1e-7 against
  the fp16-operand reference; a token alone equals the same token in a window bit for bit.
- **Both are slower than gemv_mx.** At one token on 2560x10240 the weights stream at 128 GB/s (gemv_mx), 75
  (gemv_mx2) and 20 (gemv_mxr), against 416 for the lane GEMV.
- **gemv_mx2:** K 512 a call takes 24 KB of threadgroup memory a group (16 rows x 512 halves, plus 8 tokens x 512),
  so fewer groups fit on a core to hide the decode's memory latency. Its cost also grows with tokens (8 cost 1.46x
  one); the cause is not measured.
- **gemv_mxr:** flat in tokens and 20-31x the lane. With cooperative operands the API takes one simdgroup a group
  and 32-wide steps (80 for n_in 2560), and each lane decodes a whole 32-weight unit for every row its elements
  touch.
- **Decision** (the rule set before the bench: one token near the lane's ~27 us, and 8 tokens <= 1.5x the lane's
  one token): neither is near, so **the matrix-unit decode GEMV stops here.** It would need the weights decoded
  and fed to the matrix units at memory speed with the lane GEMV's occupancy; each of the API's two paths breaks
  one of those (threadgroup operands cost occupancy, cooperative operands allow one simdgroup a group).
- **A latent bug, left as is since the line stops:** gemv_mx2's path without prefetch (TN 16, SG 1) checks
  `(it >> 5) * 32 < n_in` instead of the unit's place in its row, so for an n_in that is not a multiple of 512 it
  decodes past a row's end (harmless in the tests: x is zero there).

## Bench 6: where an 8-row step's time goes, and two smaller wins (2026-10-18, pauses under a minute)

With the matrix units out, the next question is which kernels make an extra row cost. The step profile, from the
kernel profiles (one row: `agent-sdk-mvp/logs/strata/parity/20261015-163119-integ-r2-kp1/engine.log`; 8 rows:
`agent-sdk-mvp/logs/strata/rounds/kprof-b8-eac9240/tput-b8/engine.log`), in ms a step:

| group | 1 row | 8 rows | 8 / 1 | per extra row |
|---|---|---|---|---|
| dense quantized GEMVs | 3.660 | 14.682 | 4.01 | 1.57 |
| experts | 1.722 | 8.619 | 5.01 | 0.99 |
| HC read (Q8_0 down / up + norm) | 2.266 | 6.435 | 2.84 | 0.60 |
| gdn_step | 0.614 | 4.004 | 6.52 | 0.48 |
| small BF16 GEMVs | 0.786 | 3.712 | 4.72 | 0.42 |
| lm head | 0.765 | 2.662 | 3.48 | 0.27 |
| attention | 0.405 | 1.012 | 2.50 | 0.09 |
| misc | 0.478 | 0.825 | 1.73 | 0.05 |
| **total** | **10.696** | **41.951** | 3.92 | **4.47** |

**The HC read** (`gr2_parity --bench` at 8cd4b95, log `agent-sdk-mvp/logs/strata/rounds/gr2-bench-8tok-20261018.log`;
us a read, 96 reads a step, 7.01 MB of Q8_0 or 13.19 MB of BF16 a read):

| read | 1 token | 3 tokens | 8 tokens |
|---|---|---|---|
| today: 3 dispatches, Q8_0 (gr.metal) | 23.28 | 30.47 | 66.54 |
| 3 dispatches, BF16 | 35.57 | 35.61 | 72.26 |
| gr2.metal's 2 dispatches, Q8_0, best tile | 24.00 | 36.04 | 79.75 |
| gr2.metal's 2 dispatches, BF16, best tile | 37.08 | 48.33 | 88.65 |

- 66.54 us x 96 = 6.39 ms, the profile's 6.44: the bench measures the step's kernel.
- The existing 2-dispatch path is slower at 3 and 8 tokens, so it is no gain.
- At 8 tokens the Q8_0 read streams at 105 GB/s against 300 at one token. The likely cause (not measured):
  gr_down runs one threadgroup a row (324 rows), and each one reads all 8 tokens' normed x (320 KB), about
  104 MB of cache traffic a read for 7 MB of weights.
- **A split-K read** (each threadgroup takes a slice of K for a few rows and all tokens, then a fixed-order sum)
  is estimated at ~32 us at 8 tokens and ~15 at one. That saves ~3.3 ms of the 42 at 8 rows (8%) and ~0.8 of
  the 10.7 at one row (7.5%). An estimate, to be checked by a kernel and its bench.

**The small BF16 GEMVs** (`gemv_parity --one BF16 2560 N --ntok T --all`, log
`agent-sdk-mvp/logs/strata/rounds/gemv-bf16-small-20261018.log`; us at 1 / 8 tokens):

| shape (calls a step) | today's tile 32,1,4,1 | tile 32,1,8,8 | best |
|---|---|---|---|
| 2560x1, the shared expert's gate (48) | 2.72 / 13.73 | 1.54 / 3.80 | 32,1,8,8 |
| 2560x48, GDN alpha and beta (72) | 3.02 / 14.15 | 2.09 / 4.83 | 32,1,8,8 |
| 2560x512, the router (48) | 6.15 / 12.85 | 6.27 / 13.45 | 32,1,4,1 / 32,2,4,2 (12.33 at 8) |

- Today's tile gives a tiny output one simdgroup a row, which walks the whole window's x in one chain; the 8-way K
  split cuts that chain. Summed over the calls: ~1.2 ms of the 42 at 8 rows (3%), ~0.12 ms at one row. The
  indexer's k (2560x128, 12 calls) takes the same tile and was not benched.
- **In the engine as `STRATA_METAL_GEMV_KSPLIT=1`** (054fa96, opt-in; off is today's tile): BF16, n_in 2560,
  n_out <= 128. The same tile for every window size, so a token's bits still do not depend on the window. With
  the flag on, those outputs differ from today's in the low bits (another sum order): the canaries and a real-model
  check come before any default change. Only BF16: for the 32-weight formats at n_in 2560 the tile fails
  `cfg_ok` (80 units, 10 a K slice, under the 16 the tile needs).
- The router is already near its best; no change.

**What the levers add up to at 8 rows**, ms of the 42:

| lever | ms | source |
|---|---|---|
| split-K HC read | ~3.3 | estimate above |
| expert kernels from ~390 to ~500 GB/s | ~1.9 | estimate from the profile's bytes |
| small BF16 tile (`STRATA_METAL_GEMV_KSPLIT`) | ~1.2 | measured per call, summed |
| register-tiled GEMV on IQ4_XS / Q2_0 (bitwise drop-in) | ~0.8 | Bench 2 |
| **total** | **~7** | ~15-20% of the step |

- gdn_step already reads its state at ~450 GB/s; no lever found there.
- **Against the bar** (several agents not far behind Haiku): a 14-agent wave took 4.3-5.1x the original's time
  (wf_11d5d120-804). Taking 15-20% off the 8-row step does not close that by itself; the writing kernels are one
  lever among reading speed, cache reuse and scheduling.

## Bench 7: gr_down's tiles at 1 / 3 / 8 tokens (2026-10-18 03:36, a 9 s pause)

`gr2_parity --grdown bench` at b0aa51c (log `agent-sdk-mvp/logs/strata/rounds/grdown-bench-20261018.log`): every
Q8_0 gr_down tile in gr.metal, timed in the 3-dispatch read (gr_norm, gr_down, gr_up; 96 reads, 48 weight sets
rotated). `SG_KS` = SG simdgroups, a row's 320 units split KS ways, SG / KS rows a threadgroup. us a read
(gr_down alone):

| tile | rows a group | 1 token | 3 tokens | 8 tokens | bits |
|---|---|---|---|---|---|
| 8_8 (today) | 1 | 23.34 (8.83) | 30.56 (13.78) | 66.82 (42.16) | today's |
| 8_4 | 2 | 23.25 (8.65) | 29.69 (12.87) | 55.71 (31.41) | new |
| 8_2 | 4 | 24.11 (9.65) | 31.50 (14.54) | 53.42 (29.32) | new |
| 8_1 | 8 | 27.02 (12.05) | 36.48 (19.55) | 62.13 (38.03) | new |
| 4_1 | 4 | 24.66 (10.15) | 33.64 (16.89) | 55.93 (31.80) | new |
| 16_8 | 2 | 23.58 (9.10) | 32.01 (15.06) | 66.31 (41.43) | today's |
| 32_8 | 4 | 24.93 (10.35) | 35.60 (18.59) | 66.26 (41.47) | today's |

- **Correct:** `--grdown` ALL PASS for all 10 tiles: lo and inject within 2.1e-7 of the double reference; each
  token's bits the same at 1, 3 and 8 tokens; 16_8 and 32_8 give today's bits exactly (the same 8-way split).
- **The gain is the split, not x sharing.** 16_8 and 32_8 share each x unit among 2 and 4 rows through the cache and
  are no faster. 8_4 and 8_2 split a row into 80- and 160-unit runs, which the 32 lanes take evenly or nearly so
  (today's 40-unit runs leave 24 lanes idle on their second pass).
- **In the engine as `STRATA_METAL_GR_TILE=1`** (2f029f7, opt-in, off = today): the Q8_0 read takes 8_4, never
  slower at 1 and 3 tokens. At 8 tokens 11.1 us a read x 96 = **~1.1 ms of the 42 ms step (2.5%)**; Bench 6's split-K
  estimate (~3.3 ms) was too high. 8_2 would add 0.2 ms at 8 tokens but costs ~0.8 us a read at 1 and 3. The bits
  differ from today's in the low places, so the canaries and a real-model check come before a default change.
- gr_down at 8 tokens is still 31 us against 9 at one token (26.5M multiply-adds a call); gr_up is ~20 against 9.
  A deeper rewrite might save another ~1 ms a step; not started.

## Bench 8: the expert kernels at 1 and 8 tokens (2026-10-18 03:52 and 03:54, two pauses of 20 s)

`expert_parity --bench` (8 distinct copies of a 512-expert layer, 5.66 GB, so every dispatch reads memory, not the
chip's cache), `--sweep` now limited to one `--ntok`; logs `agent-sdk-mvp/logs/strata/rounds/expert-sweep-20261018{,b}.log`.
Today's tiles (gate-up `moe_gu_42_32_1_4`, down `moe_down_142_8_1_4`), us a layer:

| window | distinct experts a layer | gate-up | down |
|---|---|---|---|
| 1 token | 10.0 | 20.7 (446 GB/s) | 14.3 (322 GB/s) |
| 8 tokens, random routing | 74.7 | 131.6 (523 GB/s) | 85.1 (405 GB/s) |
| 8 tokens, `--share 0.5` | 47.7 | 114.9 (382 GB/s) | 66.6 (330 GB/s) |
| the engine's profile, 8 rows (kprof-b8-eac9240) | 51 in its last layer | 121.4 (5.829 ms / 48) | 58.1 (2.790 / 48) |

- **At 8 tokens the experts are bound by arithmetic, not memory.** Going from 74.7 to 47.7 distinct experts cuts the
  bytes by 36% but the gate-up time by 13%: the work is the 80 (token, expert) pairs either way. 80 x 1,280 rows x
  2,560 weights = 262M weight x token products a layer in ~115 us is 2.3 trillion a second, the same wall as the dense
  GEMVs (Bench 2: 1.7-3.4). The engine's numbers sit next to the 47.7-expert run. Bench 6's "~390 -> ~500 GB/s,
  ~1.9 ms" lever came from the bytes alone (51 experts) and does not exist.
- **Tiles:** none of the tiles that keep today's sums (gate-up 32,R,S; down 8,R,S) beats today's by more than ~2% at
  8 tokens, inside the noise (the same tile took 128 to 140 us within a minute). Tiles with another LPR (another sum
  order) are slower everywhere.
- **The prepared-h down** (`--dn-prep`, an xprep dispatch for h): 75.2 us (tile 8,2,4) against today's 84.6 at 8
  tokens and 74.7 experts, slower at one token (18.4 against 14.3 us), plus a dispatch a layer: ~0.2 ms a step at
  most. Not pursued.
- At one token the experts are memory-bound (446 and 322 GB/s); the room there is ~0.2 ms of a 10.7 ms step.

**The levers at 8 rows, corrected** (ms of the 42): `STRATA_METAL_GEMV_KSPLIT` 1.2 and `STRATA_METAL_GR_TILE` 1.1
(both measured, both in the engine, opt-in); the register-tiled GEMV on IQ4_XS ~0.8 (Bench 2 read one cached copy,
not checked against memory; the Q2_0 rt tiles have another LPR, so only IQ4_XS keeps today's bits); a deeper gr_down /
gr_up ~1; the experts ~0. Together ~4 ms (~10%), not the 15-20% Bench 6 estimated. The dense and expert kernels (~23
of the 42 ms) run at the ALU's rate for decode-and-multiply; only the matrix units go past it, and their decode was
the problem (Benches 4 and 5).

## Bench 9: the HC read with several rows a simdgroup (2026-10-18 04:40-05:05, three pauses of 14-22 s)

Kernels on mb-write: `gr_down_nr` e78341b (codes converted per token), `gr_down_nd` 5c3322d (each block decoded
once, the codes as half or float), `gr_up_nd` b4c72fe. Timed by `gr2_parity --grdown bench` (48 weight sets rotated,
so the weights come from memory); logs `agent-sdk-mvp/logs/strata/rounds/grdown-{nr,nd}-20261018.log` and
`grup-nd-20261018.log`. Every variant is bitwise equal to its one-row kernel at 1, 3 and 8 tokens (memcmp of all 324
outputs; for gr_up the whole xp buffer). Written by a local agent, checked here. us a call, 96 calls a step:

| kernel | 1 token | 3 tokens | 8 tokens |
|---|---|---|---|
| gr_down 8_8 (default) | 8.76 | 13.76 | 42.08 |
| gr_down 8_4 (`GR_TILE=1`) | 8.63 | 12.88 | 31.37 |
| 8_4_r2: 2 rows, codes converted per token | 9.09 | 13.76 | 27.67 |
| **8_4_h2: 2 rows, each block decoded once (half)** | 9.13 | 13.16 | **24.80** |
| 8_4_h3 / 8_4_h4 | 9.64 / 12.08 | 14.36 / 18.81 | 26.86 / 35.23 |
| 8_4_f2: 2 rows, float codes | 9.46 | 13.92 | 29.48 |
| gr_up_q8 (today) | 8.69 | 11.19 | 18.46 |
| gr_up_q8_h2 / gr_up_q8_h4 | 8.87 / 14.32 | 11.25 / 18.15 | 19.00 / 29.59 |

(The third run repeated 8_4 at 31.38 and 8_4_h2 at 24.72 us at 8 tokens.)

- **gr_down:** two rows sharing each load of x, with each block decoded once, cut 8 tokens by 21% (31.4 -> 24.8 us).
  More rows, float codes (registers) and converting the codes per token (8x the conversions) are slower. Wired as
  `STRATA_METAL_GR_TILE=2` (window.cpp `gr_read`, opt-in): GR_TILE=1's tile below 4 tokens, 8_4_h2 from 4. Same bits
  as GR_TILE=1, so a token's bits still do not depend on its window; ~0.64 ms a step at 8 rows (the read 56.0 -> 49.0
  us), nothing at one row.
- **gr_up:** no variant is faster. Its x (lo, 10 KB at 8 tokens) stays in the cache, so the loads were not its limit.
  The kernels are kept, not wired.
- **gdn_step is at the memory's speed** (a read-only study by a local agent, the sizes checked against window.cpp:671):
  each GDN layer reads and writes its row's whole state each token (48 heads x 128 x 128 FP32 = 3.15 MB, so ~6.6 MB a
  dispatch with the conv history), ~387 GB/s at one row and ~475 GB/s at 8 in the profile, which runs each dispatch
  alone. No kernel lever; only a smaller state type (FP16: ~1.9 ms a step at 8 rows) would move it, and that is a
  numerics decision against the FP32 reference, not taken.

**The measured writing levers at 8 rows** (ms of the 42): `STRATA_METAL_GEMV_KSPLIT` 1.2 and `STRATA_METAL_GR_TILE=2`
~1.7 (1.1 + 0.64), both opt-in on mb-write, to be checked on the real model together.

## Bench 10: the matrix units with 8-bit weights read straight from memory (2026-10-18 06:50, a 19 s pause)

Benches 4-5 stopped because the shader cores had to decode Q3_K and feed the matrix units. The toolkit
(`MPPTensorOpsMatMul2dImpl.h:4378` in the MacOSX27.0 SDK) also takes int8 operands from device memory, which needs
no decode. Q3_K converts to int8 exactly: per 256-weight block, code = -(l-32)(q-4) in [-128, 124] and scale = -d
(the plain product reaches +128). `mx8_bench` (kernels `mx8_bench.metal`) checks this. It finds 0 mismatches over
1,024,000 random weights, against both the port of `Dec<T_Q3_K>` and `ref::dequant(Q3_K)`. All 50 kernels check
at rel L2 <= 5.1e-7. Kernels:
- `mx_full`: int8 weights, the whole K in one run, no scales (the upper bound).
- `mx_q`: the exact form. Each 256 of K is its own run into a fresh cooperative destination, then scaled by the
  block's scale and added (as gemv_mx2).
- `mx_h16`: half weights.

Activations are half or float; tiles are 8 or 16 tokens by 32-128 rows. The weight copies rotate (>= 256 MB a
pass). Log: `agent-sdk-mvp/logs/strata/rounds/mx8-bench-20261018.log`. Times are at 8 tokens, the best variant of each:

| shape | lane Q3_K (Bench 5) 1 / 8 tok | mx_q half x | mx_q float x | mx_full half x | mx_h16 |
|---|---|---|---|---|---|
| 2560x10240 | 27.1 / 95.2 | 70.9 (16_64_2) | 73.5 (8_32_1) | 68.2 (384 GB/s) | 130.0 (403 GB/s) |
| 2560x6144 | 17.8 / 61.2 | 50.7 (16_32_1) | 55.4 (8_64_2) | 48.9 (322 GB/s) | 89.1 (353 GB/s) |

- **Faster at 8 tokens, by less than memory speed would give.**
  - The exact form is 1.34x / 1.21x the lane with half activations, and 1.29x / 1.10x with float.
  - int8 streams at 345-384 GB/s, against the lane's ~410 at one token and gdn_step's ~475.
  - A window costs the same at 1 token as at 8, so the path loses below about 5-6 tokens (the lane is 27.1 us at
    one token).
- **The scales cost little:** a run per 256 of K costs 3-4% over one run for the whole K.
- **Tiles:** speed follows the number of simdgroups, each with an 8 x 32 tile. 320 of them reach the same rate
  whatever the threadgroup grouping (8_32_1 = 8_64_2 = 8_128_4). 16 x 64 on one simdgroup is the slow case.
- **What it is worth in a step:**
  - The 8-row profile's Q3_K GEMVs are attn_qkv x18 (1.96 ms; the 10240-row shape), attn_gate x25 (1.70 ms; the
    6144-row shape), attn_q x6 (0.75 ms) and the shared-expert ones (0.50 ms).
  - At these ratios that is ~0.8 ms (float) to ~1.0 ms (half) of 42.
  - Using it would cost int8 copies of those tensors (~1.2 GB). A token's low bits would also depend on its
    window's size, because small windows keep the lane path.
- **Not wired.** The larger version would cover the 4-bit formats too: IQ4_XS 3.76 ms and Q4_K 1.99 ms at 8 rows.
  They are exact in int8 only with a scale (and for Q4_K an offset) per 32 weights, so its cost turns on the price
  of a run per 32 of K.

## Bench 11: more simdgroups, and a scale per 32 weights (2026-10-18 07:36, a 15 s pause)

Bench 10's open questions: do more simdgroups lift the int8 rate, and what does a run per 32 of K cost? The 4-bit
formats are exact in int8 only with a scale per 32 weights (IQ4_XS: the kvalues in [-127, 113] times d*(ls-32);
Q4_K: q times d*sc, minus dmin*m times the block's activation sum). New kernels in `mx8_bench`:
- `mx_sk`: K split over KS simdgroups of a threadgroup, each with its own single-simdgroup matmul2d over K/KS
  (operands built with explicit strides (1, K)), added through threadgroup memory in order.
- `mx_qk`: mx_q with a run per 32 / 64 / 128 of K.
- `mx_qo`: a run per 32 with a scale and an offset per 32, plus the activations' block sums (Q4_K's form).
- `mx_full` at 16-row tiles.

All 80 checks pass, at rel L2 <= 4.9e-7 (`mx_sk` also at K 6144). The third shape is the GDN output projection
(ssm_out). Log: `agent-sdk-mvp/logs/strata/rounds/mx8-bench2-20261018.log`. Times in us at 8 tokens. In the
lane columns, "in step" is the 8-row profile's time per dispatch of that format:

| shape | lane, Bench 5 / in step | mx_full 8_32_1 / 8_16_1 | mx_sk 8_16_4 | mx_q 16_32_1 (per 256) | mx_qk 16_32_1 k32 / k128 | mx_qo 16_32_1 |
|---|---|---|---|---|---|---|
| 10240x2560 | 95.2 / Q3_K 108.8, IQ4_XS 97.5 | 67.2 / 65.2 | 59.2 (443 GB/s) | 68.9 | 76.7 / 69.3 | 82.2 |
| 6144x2560 | 61.2 / Q3_K 68.1 | 48.6 / 46.1 | 38.2 (411 GB/s) | 50.6 | 58.0 / 51.0 | 63.3 |
| 2560x6144 | - / IQ4_XS 88.1, Q4_K 101.7 | 80.8 / 66.7 | 39.6 (398 GB/s) | 87.0 | 119.2 / 92.0 | 136.1 |

- **K split over 4 simdgroups lifts int8 to ~400-440 GB/s.** That is 1.61x / 1.60x the lane on the input shapes,
  and it halves the output shape (81 -> 40 us; 2560 rows are only 80 simdgroups of 32 rows without a split).
  16-row tiles alone gain 3-17%.
- **A run per 32 of K is cheap only with 16-token tiles:**
  - +11-15% over one run per 256 on the input shapes, +37% on the output shape (192 runs a simdgroup).
  - With 8-token tiles it is 1.7-2.7x.
  - Q4_K's offset adds 7-9% more.
  - So a 16-row tile is the shape for every format. With half activations its rows 8-15 can carry the low halves
    of the 8 tokens' activations (x = hi + lo), which gives near-float inputs at no cost.
- **Not measured yet:** the split and the per-32 runs together, which is the kernel the 4-bit formats need.

## Bench 12: the split and the per-block scales together (2026-10-18 07:45, a 10 s pause)

The kernel the 4-bit formats need. New in `mx8_bench`: `mx_skq<TA, TM, TN, KS, TK, OFF>`:
- mx_sk's KS simdgroups, each running its share of the K chunks (TK 256 for Q3_K, 32 for IQ4_XS / Q4_K / Q5_K).
- One matmul2d per chunk into a fresh destination, scaled per chunk (minus the offset times the activations'
  block sum when OFF).
- Each simdgroup stores its total to a threadgroup partial, and the partials are added in order.
- The split is by integer division, so it can be uneven, and at K 768 with TK 256 one simdgroup gets no chunk.

Written by a local agent, checked by me. All 104 checks pass at rel L2 <= 4.9e-7 (mx_skq <= 2.7e-7, also at
K 6144). Logs:
- `agent-sdk-mvp/logs/strata/rounds/mx8-check3-20261018.log` (identical to my own run);
- `mx8-bench3-20261018.log`.

The Bench 11 kernels repeated within 1%. Times in us at 8 tokens:

| shape | lane, Bench 5 / in step | mx_sk 8_16_4 (no scales) | skq 16_32_4 k256 (Q3_K) | skq 16_32_4 k32 (IQ4_XS) | skq 16_32_4 k32o (Q4_K, Q5_K) | skq 16_16_4 k32 / k32o | skq 8_16_4 k32 / k32o |
|---|---|---|---|---|---|---|---|
| 10240x2560 | 95.2 / Q3_K 108.8 | 59.5 | 62.6 | 64.8 | 66.9 | 105.1 / 127.4 | 86.7 / 97.7 |
| 6144x2560 | 61.2 / Q3_K 68.1 | 37.9 | 41.2 | 43.5 | 48.9 | 60.6 / 82.7 | 50.7 / 64.1 |
| 2560x6144 | - / IQ4_XS 88.1, Q4_K 101.7 | 39.2 | 42.2 | 46.8 | 50.7 | 65.2 / 78.0 | 55.6 / 61.7 |

- **With 32 weight rows a threadgroup the scales cost little** (vs mx_sk without scales):

  | form | extra time |
  |---|---|
  | a scale per 256 | +5-9% |
  | per 32 | +9-19% |
  | per 32 with the offset | +12-29% |

  - 16-column tiles (16_16_4) run 1.6-2.0x slower per 32, and 8-row tiles 1.2-1.5x slower.
  - 16_32_4 is the shape for every format, and its 16 rows carry the low halves of the activations.
- **Against the lane in the step** (int8 times the lane's measured in-step factor, 1.128):

  | matrix | speedup |
  |---|---|
  | Q3_K 10240x2560 | 1.54x |
  | Q3_K 6144x2560 | 1.47x |
  | ssm_out IQ4_XS | 1.67x |
  | ssm_out Q4_K | 1.78x |

- **The step estimate.** Made with `metal/tests/mx8_step_est.py`, run over eac9240's 8-row profile and this log;
  output in `agent-sdk-mvp/logs/strata/rounds/mx8-step-est-20261018.txt`. Method:
  - It covers every large dense matrix with an exact int8 form: Q3_K, IQ4_XS, Q4_K, Q5_K and Q2_0. Q2_0 is per
    64 but timed as per 32, an upper bound.
  - Each uses the best 16-row kernel at its shape. attn_q (12288 rows) and the lm head (248320 rows) are scaled
    from 10240. All shapes were read from the model file's header.

  Result:
  - These matrices take 14.95 ms of the 41.95 ms step now, and 10.08 ms with int8. That saves **4.87 ms: a
    37.08 ms step, 1.13x at 8 agents.**
  - The largest gains:

    | matrix | saved |
    |---|---|
    | the lm head (Q5_K, 2.66 -> 1.83 ms) | 0.83 ms |
    | attn_qkv Q3_K | 0.69 ms |
    | ssm_out IQ4_XS | 0.60 ms |
    | attn_gate Q3_K | 0.54 ms |
    | ssm_out Q4_K | 0.49 ms |

  - Q6_K (attn_output x4, ssm_out x2, 0.61 ms) needs a scale per 16 and is left as is.
- **Costs and limits:**
  - The int8 copies take 3.39 GB, kept beside the originals. The 1-row lane stays: a tile costs the same at 1
    token as at 8, so the path wins only from ~5 rows, and the engine picks by the window's rows.
  - The low halves use rows 8-15, so a window of more than 8 rows needs a second tile, or no low halves.
  - These matrices read ~2x the bytes (8 bits against 3-5.5). The in-step factor is the lane's, assumed rather
    than measured, and the machine already draws on its battery under load.
  - Building it takes several steps:
    - the conversion at load;
    - the kernel in the engine's dense path, with the dispatch by rows;
    - a parity check against the lane;
    - a real-model check in a pause with real weights, which is the user's call.

## Bench 13: float activations, and Q2_0's run per 64 (2026-10-18 07:53, a 4 s pause)

Does the int8 kernel need the half hi/lo split, or can it take the engine's float activations as they are? New
instantiations:
- `mx_skqf_16_32_4_*`: mx_skq with float A;
- `mx_skq_16_32_4_k64`: Q2_0's form.

All 112 checks pass. The float ones are at 1.3-3.1e-7 against a reference that uses the full float values, so the
matrix units keep float precision for float operands; a rounding to half would show ~1e-4. Log:
`agent-sdk-mvp/logs/strata/rounds/mx8-bench4-20261018.log`. Times in us at 8 tokens; the repeats are within 1% of
Bench 12:

| shape | 16_32_4 half k256 / k64 / k32 / k32o | 16_32_4 float k256 / k32 / k32o |
|---|---|---|
| 10240x2560 | 62.9 / 63.3 / 64.9 / 67.1 | 72.2 / 77.2 / 82.5 |
| 6144x2560 | 41.9 / 41.6 / 43.6 / 46.8 | 48.1 / 51.5 / 55.3 |
| 2560x6144 | 42.3 / 44.0 / 46.6 / 50.5 | 64.0 / 71.8 / 76.8 |

- **Float activations cost +15-23% on the input shapes and +51-54% on the output shape.** So the engine path
  takes half activations split in two: rows 0-7 take hi = half(x) and rows 8-15 take lo = half(x - hi), and the
  kernel adds rows m and m+8.
  - The error of lo has an absolute floor of the half subnormal step, ~6e-8. That is float's own rounding at
    |x| ~ 1, which is fine for a dot product over K terms. A per-row power-of-2 scale before the split would remove
    the floor exactly, if the parity test asks for it.
  - Q4_K's block sums go on the hi rows only.
- **Q2_0 at a run per 64 sits between per 256 and per 32**, as the step estimate assumed (it timed Q2_0 at per 32,
  an upper bound).
- **Exact scales for the engine.** IQ4_XS's d*(ls-32), and Q4_K/Q5_K's d*sc and dmin*m, are 17-bit products.
  They are exact in float but not in half (the benches used half scales, which is enough for timing). The engine
  stores them in two parts, the format's own half d (and dmin) per 256 and the integer sub-scale per 32, and
  multiplies in float. That is exact, and smaller than the benches' half per 32:

  | format | bytes a weight |
  |---|---|
  | IQ4_XS | 0.039 |
  | Q4_K / Q5_K | 0.078 |

## The int8 path (`STRATA_METAL_MX8`): the design (2026-10-18 08:10)

An opt-in path for the large dense projections of a decode window of 5-8 rows:
- what it does: it runs them on the matrix units with int8 copies of the weights made at load;
- what it covers: attn_qkv, attn_gate, attn_q, ssm_out, attn_output and output.weight, in Q3_K, Q2_0, IQ4_XS, Q4_K,
  Q5_K or Q6_K;
- the default: off, and the off path is byte-identical.

Benches 10-13 measured it at ~4.87 ms of the 41.95 ms 8-row step. The engine facts below were mapped by a local
agent and checked here against the code:
- `Window::gemv` (`window.cpp:757`) runs every one of these, the lm head included (and the batch window's set,
  `window_batch.inc:461-598`).
- Its x is a prepared `Act` (`window.cpp:119`):
  - plane 0 = the raw float x, MAXT rows of n_in;
  - after the 4 planes, S16 = the sum of every 16 raw x of each row.
- Its y goes to `y + y_off`, with rows `y_stride` floats apart.
- Decode windows never exceed 8 rows (`MAXT`, `kBatchMaxRows`).

**The int8 forms**, all exact. Each weight is code x scale (minus an offset), with the products in float equal to
`ref::dequant`:

| format | code (int8) | scale | offset |
|---|---|---|---|
| Q3_K | -(sc-32)(q-4) | -d per 256 (half) | - |
| Q2_0 | c-1 | d per 64 (half) | - |
| IQ4_XS | kvalue | d per 256 (half) x (ls-32) per 32 (int8) | - |
| Q4_K, Q5_K | q | d per 256 (half) x sc per 32 (uint8) | dmin per 256 (half) x m per 32 (uint8) |
| Q6_K | q-32 | d per 256 (half) x sc per 16 (int8) | - |

The products d x sub-scale are 17 bits, exact in float, and the kernel forms them in float. Q6_K is the one format
whose sub-scale is per 16 rather than per 32, so its kernel chunk (TK) is 16.

**The pieces.**
1. **`metal/src/mx8_convert.h`** (header-only, so the engine and the tests share it): it converts one tensor's rows
   to the codes [n_out][n_in] and its scale arrays (row-major [n_out][n_in/block]). It is run at load on up to 16
   threads, like the HC Q8_0 repack (`window.cpp:684-727`), into one buffer `MX8_` with 256-byte aligned arrays. A
   map from the tensor's offset leads to its arrays. Tensors are converted only when the flag is on, and only from
   W_. The load prints one line (tensors, GB, ms).
2. **`metal/kernels/mx8.metal`**:
   - `mx8_prep`: x plane 0 rows [0, ntok) -> a half tile [16][n_in]. Row r is hi = half(x), and row 8+r is
     lo = half(x - hi). Rows past ntok are zero.
   - `mx8_gemv<F>` (F = Q3_K, Q2_0, IQ4_XS, Q4_K/Q5_K, Q6_K): bench 12's mx_skq_16_32_4 with each format's scales
     (TK 256 / 64 / 32 / 32 / 16):
     - The offset uses X(m, b) = S16[m][2b] + S16[m][2b+1], on the hi rows only.
     - The final sum adds the 4 partials of rows m and m+8, in a fixed order, and writes y[m * y_stride + n] for
       m < ntok.
     - n_out must divide by 32 and n_in by the block (all of these tensors do).
3. **The dispatch.** In `Window::gemv`, when `STRATA_METAL_MX8=1`, `ntok >= STRATA_METAL_MX8_MIN` (default 5),
   no `wb`, and the tensor has a copy: one `mx8_prep` (into one shared half buffer; the dispatches run in order),
   then `mx8_gemv`. Otherwise today's code, untouched.
4. **`metal/tests/mx8_parity.cpp`** (made-up weights from `ref::random_blocks`):
   - the conversion, bit-exact against `ref::dequant` for every format;
   - the kernel against a double reference and against the lane (`gemv_<type>_...` with `xprep`), for every
     format at the real shapes and ntok 5-8;
   - a token's bits identical at ntok 5 and 8;
   - `bench`: the lane against prep + mx8 at 8 tokens, run only in an engine pause.

**What it changes:**
- Low bits, like the other writing flags.
- **It makes a token's answer depend on the window.** Today's tiles give a token the same bits at any row count
  (`gr2_parity`'s 1/3/8 check). With the int8 path from 5 rows, a token computed while 5 or more agents run
  differs in its low bits from the same token with 4 or fewer. Quality is unaffected (both are within float
  rounding of exact), but bitwise batch-against-single parity (`strata_parity.py` at 8) no longer holds with the
  flag on. The canaries judge the answers, not the bits.
- Memory: ~3.3 GB of copies.

## The int8 copies after the slots (2026-10-19 09:10)

On the night of 2026-10-19 (IQ3_S, 133 copies, 3.51 GB) the copies were made in `Window::init`, before the slot
rule read memory, so they came off its RAM term: 3 of 5 live starts made 7 of 8 slots, and the conversation cache
got 2.1-3.9 GiB (5.0-6.2 without them). They act only from `STRATA_METAL_MX8_MIN` rows, which only batch slots
reach, so they now wait for the slots: `Window::init` lists the candidates (biggest first, ties by name), and
`init_slots`, once the slots are decided, gives them what the slot rule's terms leave beside the slots made and the
cache's floor (A2) or its whole budget (no A2) (`arena_budget.h` `mx8_fit`: each copy whole, in order, one that does
not fit skipped); the cache gets the rest, clamped to [floor, budget]. Fewer slots made than `STRATA_METAL_MX8_MIN`:
no copies. Each start logs the pick ("the int8 copies after the slots: N of M tensors, X of Y GB, from Z GB left
beside n slots and the cache's floor"). A tensor without a copy runs the lane path, as before. With the flag off
nothing changes, the log included. Tests: `arena_budget_test` (i).

First starts (strata_parity, a pause): calm, 81.9 GB available: 8 slots, 133 of 133 copies, cache 11,234 MiB.
Back to back, 28-29 GB available: 2 slots, no copies (the rule's reading counts the engine's own wrapped weights
when macOS has them inactive: the same engine read 81.9 and 29.0 GB within minutes, and a 2-minute wait did not
change the second; a test engine's reading, not the live one's 39.7-45.2).
