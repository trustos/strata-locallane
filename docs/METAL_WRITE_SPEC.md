# METAL_WRITE_SPEC: writing (decode) speed with 8 slots

Step 1, a study from logs and code only (2026-10-17; no GPU run). Goal: the 14-agent wave's writing, ~70% of its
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
