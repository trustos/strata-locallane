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
