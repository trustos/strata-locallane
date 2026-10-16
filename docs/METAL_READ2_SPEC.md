# Faster prompt reading on Metal, round 2 (read study 2): plan

Date: 2026-10-16. Branch mb-read2 (from 4059b91, the live engine). Status: a plan. Nothing here is built for production yet;
the branch holds the study's prototypes (all opt-in, default off) and tools.

Update 2026-10-17: steps 1-3 (R9, M1, R1b) are built for production on branch mb-read2-live (from 4059b91), each behind
its own opt-in flag, and measured on real weights. Results in section 6. This copy of the plan is otherwise mb-read2's
(3309885).

Round 1 (docs/METAL_READ_SPEC.md on mb-read) is done and live: R1 (the next piece's PLE rows read ahead, +7.3% beside
decoders) and R2a (the draft layer skips far-back rows, +5.9% beside decoders) are in 4059b91. Every number below
already includes them.

Sources (all under agent-sdk-mvp/logs/strata/rounds/; "wave" = the live setup's cand16 replay waves
strata-i3-20261016-cand16-4059b91-shared-w1 / -w2):

| key | file |
|---|---|
| [il] | read2-interleave/acct.txt (a wave's reads split into pure read and the decode windows inside them; GPU-busy budget) |
| [qs] | read2-interleave/queue_sim.txt (read orderings and decode share replayed on a wave) |
| [pm] | read2-interleave/pmset_20261016.txt (charge and adapter over the day) |
| [prof] | read2-prof/acct.txt (44K reads alone and beside 7 decoders, per piece, with kprof bins) |
| [ovl] | read2-prof/qsa_overlap.txt (R4: QSA picks shared by neighbouring tokens) |
| [bench] | read2-bench/qsa_r2_bench.txt and read2-kvh/qsa_r2_bench.txt (QSA stage split, identity and speed on real picks) |
| [kvh] | read2-kvh/acct.txt (R9 engine A/B, alternated) |
| [graph] | read2-graph/acct.txt (R8 engine A/B) |
| [cls] | read2-reads/classify.md (a wave's fresh tokens by kind) |
| [sim] | read2-reads/cachesim.md (why a conversation's own checkpoint was gone) |

## Summary

- Reading is a quarter of a live wave. Of w1's 967 s and w2's 1,211 s, pure reading is 239.6 / 352.1 s (25% / 29%),
  at 1,625 / 1,685 tok/s, the same as a read alone. Decode windows are 709.7 / 829.4 s (73% / 68%). The engine is
  busy for the whole wall (968.1 / 1,212.1 s) [il]. The "1,159 / 1,198 tok/s" in the night report includes 96 / 143 s
  of other slots' decoding that ran between pieces.
- A read is GPU-kernel bound: 98% of a 44K read alone is GPU time in the pieces [prof]. Overlapping kernels (R8)
  gained nothing [graph]; there is no idle GPU to fill.
- The best measured lever is new: **R9**, decode a QSA layer's int8 K/V to fp16 once per piece instead of per element
  inside the attention. Bit-identical, 1-1.5 days, 9.5-18 s (w1) / 14.5-28 s (w2) per wave.
- The biggest single block of avoidable reading is in the cache, not the kernels: w2 re-read 187,214 tokens
  (about 95-111 s of engine time) because its conversations lost their own snapshots, to a sibling's root restore
  (91,846 tokens) and to the physical-RAM gate (40,546), set off by one eviction [sim]. w1 re-read only 3,681.
- Ceiling: all read levers together are worth about 20-45 s on a w1-type wave and 60-150 s on a w2-type wave. Even
  infinitely fast reading leaves 728 / 860 s, against Anthropic's 228 s. Decode is the larger term (section 4).
- Low battery on AC costs more than any lever: the r2 rounds ran at 1,065-1,105 tok/s pure against 1,606-1,685, while
  the charge fell to 8% on AC [pm]. That needs the user (section 5).

## 1. Where a live wave's reading goes now

### 1.1 The wave in seconds

| | w1 | w2 | source |
|---|---|---|---|
| wall | 967 s | 1,211 s | run.json |
| engine busy (sum of its phases) | 968.1 s | 1,212.1 s | [il] |
| decode windows, all | 709.7 s (73%) | 829.4 s (68%) | [il] |
| of them inside reads (between pieces, share 0.5) | 96.1 s | 143.2 s | [il] |
| pure read | 239.6 s (25%) | 352.1 s (29%) | [il] |
| solo answers | 14.5 s | 25.7 s | [il] |
| restore, park, take, give | 4.2 s | 4.8 s | [il] |
| fresh tokens read | 389,417 | 593,284 | [il] |
| pure read rate | 1,625 tok/s | 1,685 tok/s | [il] |
| printed read rate (pure + windows inside reads) | 1,160 tok/s | 1,198 tok/s | [il] |

Decode + pure read + solo + cache work = 968.0 / 1,212.0 s: the budget closes.

### 1.2 Pure read by kind of token

Tokens from [cls]; seconds at the wave's pure rate (an average; small reads run slower, see 2.2 #12).

| kind | w1 tokens | w1 s | w2 tokens | w2 s | avoidable? |
|---|---|---|---|---|---|
| first prompts | 44,439 | 27 | 44,459 | 26 | 23.4K of them are 3 roots that exist only because three replay agents' prompts differ by 1 token: 12.6-13 s (see 2.1) |
| appended tool results and replies | 341,297 | 210 | 361,611 | 215 | no (the work itself); only faster kernels help |
| re-reads (own snapshot lost) | 3,681 | 2 | 187,214 | 111 (95-107 at the marginal rate) | yes: the cache levers |

Every re-read fell back to the shared root or to 0; none resumed from an older checkpoint of the conversation's own
(c-own = 0 in all 7 waves studied) [cls]. w2's 14 re-read events split as [sim]:

- 9 events, 91,846 tokens: a sibling's root restore took the entry. ConversationCache::best prefers the newest entry
  holding the root, and take() removes that whole entry, which is another conversation's snapshot
  (include/strata/core/conversation_cache.hpp:240-262, src/program/generate.cpp:11154).
- 3 events, 40,546 tokens: the physical-RAM admission gate (all 8 w2 evictions came from it; the cache held 14,280 of
  16,384 MiB).
- 2 events, 54,822 tokens: not seen leaving (no mechanism yet).

One RAM-gate eviction (conv 0 at turn 4, 24,974 tokens) set off a take ping-pong, conv 13 -> conv 0 -> conv 13
(13,268 + 35,778 + 22,988 = 72,034 tokens) [sim]. So the memory levers also remove most of the take cascade, and the
take fix removes it too.

### 1.3 One piece's GPU time, scaled to a wave

GPU per 2,048-token piece at about 20K cells, alone: 1,224 ms (kprof, [prof] deepk read-0-s). Wave seconds = ms per
piece x 190 / 290 piece-equivalents (fresh tokens / 2,048). The product (233 / 355 s) matches the waves' pure read
(240 / 352 s) within 3%; the waves' mix is shallower than 20K, so the QSA rows are a little high.

| kernel class | ms per piece | w1 s | w2 s | levers |
|---|---|---|---|---|
| routed experts (GEMMs 314 + plan, gather, combine 42) | 356 | 68 | 103 | R5 (ruled out), fusion |
| dense GEMMs (267) + weight dequantization (20) | 287 | 55 | 83 | dq caching (ruled out) |
| QSA attention | 230 | 44 | 67 | **R9**, R3, R4 (ruled out) |
| HC (gemm_hc_up 39, hc_down+inject 34, gr_norm_h 48.5) | 123 | 23 | 36 | HC tiles, gr_norm_h fusion |
| GDN scan (87) + glue (26) | 113 | 21 | 33 | R6 |
| QSA merge (47) + glue (22) | 69 | 13 | 20 | **M1**, R3 |
| QSA top-k + score (grow with depth: 6 at 0, 28 at 20K, 47 at 40K) | 28 | 5 | 8 | hierarchical top-k |
| other glue + gaps | 19 | 4 | 6 | fusion |

Outside the GPU: the first piece's PLE rows on the host, 133-183 ms per read (6.8 / 9.2 s a wave, R1b), and the
drafter, 7-10 s a wave (R2 rest) [prof].

Beside 7 decoders a piece's GPU time is the same; a 44K read takes 39.3 s instead of 26.8 s because 13.1 s of decode
windows run between its pieces [prof]. That is the decode-share policy (other slots' progress), not read work.

## 2. The levers, ranked by wave seconds saved per day of work

Wave seconds use the skeptic's re-derivation where it differs from the lens. "s/day" = the middle of the w1 and w2
ranges, averaged, over the middle of the days. Identity labels follow the agreed rule ("a slot's answer equals the same
conversation continued alone from the same point"):

- **bit-identical**: the same bits as today's build, alone and batched.
- **numerics alike**: changes the numbers for alone and batched in the same way. Keeps the rule; changes answers
  against today's build, so it needs parity benches and a quality-canary night.
- **toward the rule**: no kernel change; fewer conversations lose their own snapshot, and those that no longer do get
  the answer they would get alone (today they do not, see 5.1).
- **breaks the rule**: a batched answer would differ from the same request alone. Needs the user's explicit OK.
  None is proposed.

### 2.1 No build needed (measurement, settings, the user's choices)

| lever | wave s saved | days | identity | first test | what kills it |
|---|---|---|---|---|---|
| Power: keep the Mac charged on a strong adapter; log pmset before and after every run; hold a run below 20% or while charge falls on AC | 0 when power is fine; about 290-460 s on a wave that runs capped | 0.25 | engine unchanged | free: match pmset -g log against the read rates of earlier night runs | slow rounds that do not coincide with falling charge |
| UTM VM (~17 GB) off during fan-outs | w1 ~0.5; w2 ~50-64 (with the cascade) | 0 | toward the rule | one w2 replay with the VM stopped: expect 0 "evicted N parked conversation to admit" lines | evictions or takes still happen at the same rate |
| Report the pure read rate (wave_read_acct.py in the night report) | 0 (stops a 1.4x misreading) | 0.25 | engine unchanged | run it beside the next night report | none |
| The replay's 1-token per-agent variant (3 extra roots) | 12-13 s per replay wave; 0 in production unless the variant is there | 0.25-0.5 | engine unchanged | diff two first-request bodies from the replay gateway (offsets 0 and 8 s) | production has the same variant: then the replay is right and the cost is real |
| File-backed parking (B4, STRATA_METAL_CC_MMAP=1) | w2 ~50-64 minus SSD page-ins | 0 here (elastic-b workflow wf_c3e7f52e-979) | toward the rule | in elastic-b's go-live queue, one w2 replay with mmap on vs off, counting evictions and re-reads | page-ins slower than about 1 s each |

### 2.2 Build levers, ranked

| # | lever | w1 s | w2 s | days | s/day | identity | status |
|---|---|---|---|---|---|---|---|
| 1 | --prompt-cache-every 0 (no periodic 16K checkpoints; keep --prompt-cache 6) | 0 | 0-60 | 0.25 | ~60 | toward the rule (a flag) | unproven; a free counterfactual decides |
| 2 | **R9** QSA K/V staged as fp16 once per layer and piece | 9.5-18 | 14.5-28 | 1-1.5 | ~14 | bit-identical | measured (bench and engine) |
| 3 | Release finished conversations' snapshots (gateway hint) | 0-1 | 0-64 | 1-2 | ~11 | toward the rule | unproven; same events as #1, #4 |
| 4 | **Root restore copies the root instead of taking a sibling's snapshot** | ~1 | 43-52 gross, net 0-52 | 1-2 (or 0.5 to re-measure mb-start's start store) | ~9 net (~16 gross) | toward the rule | mechanism confirmed in code; net unproven |
| 5 | Lower decode share while another read waits | 0-5 | 0-8 | 0.5 | ~6.5 (doubtful) | bit-identical | unproven; zero-sum on the GPU |
| 6 | **R1b** the first piece's PLE rows read ahead / in parallel | 4-6.8 | 5-9.2 | 1-2 | ~4 | bit-identical | holds (counted once; the interleave lens's "live form" is the same seconds) |
| 7 | Share the root's attention K/V between parked entries | 0-0.5 | 0-60 | 3-5 | ~4 | toward the rule | unproven; collides with elastic-b's arena |
| 8 | **M1** QSA merge straight to fp16 | 1.1-1.3 | 1.7-2.0 | 0.5 | ~3 | bit-identical | bench-measured |
| 9 | HC GEMM tiles (M/N tiling only) | 0-3.2 | 0-4.9 | 1-2 | ~1.4 | bit-identical if each element's K order is kept | unproven |
| 10 | R3 fewer QSA partials (G = 4 chunks per threadgroup), after R9 + M1 | 2.5 | 3.8 | 2-3 + canaries | ~1.3 | numerics alike | bench-measured (prototype) |
| 11 | R6 chunked GDN scan | 0-11 | 0-17 | 5-8 | ~1.1 | numerics alike | unproven, no prototype |
| 12 | Small-piece kernel path (the ~217 ms per-piece floor) | 0-6.8 | 0-8.7 | 3-5 (est.) | ~1.0 | numerics alike | unproven, no prototype |
| 13 | gr_norm_h fused into the HC GEMM | 0-4.5 | 0-7 | 3-5 | ~0.7 | likely numerics alike | unproven |
| 14 | Small-kernel fusion (gather into gate/up, QSA/GDN glue) | 0-5 | 0-8 | 3-6 | ~0.7 | bit-identical (keep mm_combine separate) | unproven |
| 15 | Hierarchical QSA top-k and score | 1-1.5 | 1.5-3 | 2-3 | ~0.7 | bit-identical only if the same set, ties included | unproven |
| 16 | Fixed cost per read (beyond R1b) | 1-2 | 1-3 | 1.5-3.5 | ~0.7 | bit-identical (syncs) or numerics alike (turn split) | mostly a per-piece floor, see #12 |
| 17 | R2 rest: drafter rows at 16K parks | 0.2 | 1.2 | 1-2 | ~0.5 | bit-identical | smaller than the lens said |
| 18 | Cache restore, park, slot copies | 0.5-1 | 0.5-2 | 2-3 | ~0.4 | bit-identical | small (4.2 / 4.8 s in all) |
| 19 | Order reads by fresh tokens (shortest first) | -10 to +5 | -10 to +9 | 1 | ~0 | bit-identical per read | unproven; can delay the longest chain |
| 20 | Keep the subagent root pinned across waves | 0 | 0 | 0.5-1 | production only | bit-identical | unmeasured: 0-20 s per later production wave |

The cache levers #1, #3, #4, #7 (and VM off, mmap parking) all aim at the same w2 events. Their union ceiling is about
95-107 s in w2 and about 2 s in w1, not the sum of the rows.

What each one rests on, its first test, and what kills it:

1. **--prompt-cache-every 0.** Periodic checkpoints are about 40% of a snapshot's bytes (a fit over 161 parked lines:
   ~14.8 KB a token + ~175 MB a checkpoint; 8,191 tokens = 479 MB, 32,324 = 848 MB, w2 engine.log), and no re-read
   ever resumed from one (c-own = 0). The checkpoints fall at resume + 16,384 (generate.cpp:11374), a multiple of
   2,048, so piece boundaries do not move. Do not lower --prompt-cache to 2-3: eviction_victim works by "used" stamps
   (generate.cpp:8582-8603) and the root, used only on turn 0, would go first.
   First test (free): in cachesim.py, rebuild each w2 snapshot without its periodic checkpoints and re-run the RAM
   gate. Kill: conv 0's turn-4 eviction and the other two still happen.
2. **R9.** Per QSA layer and piece, qsa_kv_h decodes the int8 K/V rows [0, pos0 + nT) to fp16 with the same expression
   qsa_attn_mm used per element (half4(float4(q4) * float(ksc)), half(float(v) * float(vs))), so the operand bits and
   the partials are the same. Bench: 15.76 -> 7.07 ms per layer at 20,480 cells, 15.80 -> 7.07 at 40,960, 0 floats
   differ at cells 0 / 20K / 40K; kv_h costs 0.09-0.21 ms [bench]. 76% of qsa_attn_mm was the P·V step decoding int8
   V. Engine, alternated: alone -3.5% (mean-based; -4.7 / -5.5% with linear drift correction), beside 7 decoders
   GPU 11,965 -> 10,993 ms (-8.1%), -97 ms per piece; chunk-state hashes equal on a 6K read [kvh]. 190 / 290
   piece-equivalents x 50-97 ms gives the range. Memory: 2 x 134 MB = 268 MB at 131,072 cells; the prototype
   allocates it lazily after CC_YIELD sized the cache (prompt_chain.inc:322-326), which eats the RAM-gate margin.
   First test: section 3, step 1. Kill: kprof shows qsa_attn falling less than 40 ms per piece at 20K, any hash
   differs, or the night wave's RAM-gate evictions rise.
3. **Release finished snapshots.** The gateway knows when an agent is done (finish=stop, StructuredOutput sent). First
   test (free): in cachesim.py, at each w2 eviction or take, was a finished conversation's snapshot parked? Kill: that
   covers under 25% of the lost tokens.
4. **Root restore copies.** When the best match is the shared root inside another conversation's entry, copy the root
   part out (attention K/V up to the root and the recurrent state at that checkpoint) and leave the sibling parked.
   Gross 43-52 s in w2 at the marginal 0.44-0.55 ms a token. Net is unproven: siblings kept parked add RAM pressure in a
   wave whose evictions all came from the RAM gate. The copy is ~115 MB in the replay, ~290 MB at production's
   19.5K-token roots. First test (free): cachesim.py counterfactual where a root restore leaves the sibling parked and
   the copy's bytes count against the RAM gate. Kill: fewer than half of w2's re-read tokens go away.
5. **Lower decode share while a read waits** (0.25 between pieces when another read is queued, 0.5 otherwise). It
   moves 48-72 s of windows out of the printed read time, but that is zero-sum on the GPU; any wave gain rests on
   fuller decode windows, which the replay does not show for a closed loop. Its real effect is time to first token:
   slot-s before first token 632 / 1,031 -> 508 / 817 [qs]. Decoders slow from 53 to 23 tok/s during a read
   (METAL_READ_SPEC.md line 128). Not additive with #19. First test (free): a closed-loop replay per agent chain with
   share 0.25 and 0. Kill: under 4 s of wave time.
6. **R1b.** R1 hides the PLE rows of pieces 2 and on; the first piece's 2,048 rows are still read on the host before
   its GPU work: 133-183 ms per read, nearly all of host rows [prof, kvh]. First pieces of reads are 104,293 / 141,769
   rows a wave at ~65 µs a row = 6.8 / 9.2 s. The rate does not warm up: the PLE shard (28.8 GB) is read with
   F_NOCACHE (direct_file.cpp:309-311), and a server's second read still spends 120-124 ms. First test: time the first
   piece's rows on 8 threads in ple_ahead_test. Kill: 8 threads are not at least 2x faster than one and the
   during-the-windows hint raises the windows' ms per row by more than 1%.
7. **Share the root's K/V.** Pays only through fewer RAM-gate evictions; 3-5 days in the Metal arena that elastic-b
   is editing. First test (free): at each w2 RAM-gate eviction, sum the root bytes duplicated across parked entries.
   Kill: removing them would not have avoided the eviction.
8. **M1.** qsa_merge writes plane 0 as fp16 directly (what act_f16 made of it) instead of four fp32 planes, a sum
   plane and act_f16. Only plane 0 feeds act16 and the out GEMM (prompt_chain.inc:356-358). Bench: merge + act16
   3.94-4.11 ms per layer, merge_h 3.37-3.54, 0 halves differ [bench]. The decode path keeps the 5-plane merge. First
   test: PC_HASH equal on a 6K read. Kill: a hash differs (then it joins R3's canary night) or kprof gain < 3 ms a piece.
9. **HC tiles.** gemm_hc_up (K = 320) runs at 33 TFLOPS and hc_down+inject (M 2,048, N 324, K 16,384) at 38, against
   44-49 for the other GEMMs (kprof at 22.5K). At 46 TFLOPS: 73.1 -> 56.2 ms per piece. Bit-identical only if each
   element's K accumulation, including the matrix unit's K step, is unchanged. First test: a micro-bench of the two
   shapes with 64x32 / 32x64 tiles. Kill: < 8 ms per piece, or the gain needs a different K order.
10. **R3.** On top of R9 + M1: mm_kh + merge_h 7.07 + 3.52 = 10.59 ms per layer, against tg4kh + merge_g4h
    8.50 + 0.99 = 9.49, so -13 ms per piece; no gain at cell 0 (2% of wave tokens). 6,161-6,415 of 12.58M halves
    differ from today; rel L2 against fp32 4.12-4.15e-04, the same as today [bench]. Never add the "without R9"
    figure on top of R9. First test: tg4 rewritten with simdgroup barriers on the R9 path, qsa_r2_bench at 20K / 40K.
    Kill: < 8 ms per piece after R9 + M1, or rel L2 worse than today's.
11. **R6.** gdn_scanr_4 is latency-bound (~3.3 TFLOPS), 68.6-87 ms per piece, flat with depth. A chunked WY scan on
    the matrix units, 2-3x faster, would give 35-58 ms per piece. First test: a chunked kernel in
    gdn_prompt_parity --bench at T = 2048, time and rel error against gdn_step. Kill: < 1.5x, or fp32 state error
    above today's prompt-scan error against the decode step.
12. **Small-piece path.** A refit of w1's 75 reads: about 17 ms per read + 217 ms per piece + 0.45 ms per token; 255
    rows cost 366 ms, 687 rows 541 ms. Reads under 2,048 tokens cost 18.0 / 25.9 s for 20K / 31K tokens, 6.8 / 8.7 s
    above the full-piece rate; the partial last piece of each bigger read pays the floor too. The floor is weight
    decoding in the expert and dense GEMMs that does not shrink with rows. Chosen by the read's own size, so the rule
    holds. First test: kprof of 10 small reads (64-511 tokens at 8-24K depth) alone, split by class. Kill: the floor
    is spread over many classes with no single kernel above 40 ms at 256 rows.
13. **gr_norm_h fusion.** 48.5 ms per piece near bandwidth. A fused prologue must repeat the row reduction and the
    fp16 rounding of xnh exactly, so expect numerics alike. Kill: the fp32 read of R costs what the fusion saves.
14. **Small-kernel fusion.** The kprof gaps are one encoder per dispatch, and R8 showed no idle GPU, so only saved
    memory traffic counts. First test: mm_gu3 with indexed A rows against mm_gather + mm_gu3 in moe_mm_parity --bench.
15. **Hierarchical top-k.** Most wave tokens start below 8K (224K of 389K, 341K of 593K [cls]), where top-k + score is
    6-28 ms per piece. Kill: not the exact same set, ties included (it would then become numerics alike for 1-3 s).
16. **Fixed cost per read.** Mostly the first piece's PLE rows (R1b) and the per-piece floor (#12); the proposed cuts
    (merge the turn split, fewer syncs) touch neither. Measure only after #6 and #12.
17. **R2 rest.** Periodic checkpoints fall every 16,384 tokens from the resume point, so only reads over 16K fresh
    tokens have them: 2 boundaries in w1, 12 in w2, ~98 ms each. #1 removes them anyway. The tail-window rows are
    needed for drafting.
18. **Copies.** restore 0.5 / 0.9, park 2.8 / 2.7, take 0.7 / 1.0, give 0.2 / 0.2 s [il]. Not worth new copy paths.
19. **Shortest-first.** Measured waiting 296 / 528 slot-s; FIFO replay 296 / 536; fresh-first 209 / 378; with
    preemption 171 / 289 [qs]. Converted correctly (T(r) = 11.5 + 4.2r ms; +0.13 / +0.20 rows lowers ms per row by
    0.7 / 1.1%) that is at most 5 / 9 s, and shortest-first delays the longest chain (conv 0 reaches a 54K prompt).
    First test (free): closed-loop replay per agent chain with a critical-path check. Kill: under 4 s.
20. **Pin the root across waves.** First test (free): count production subagent first prompts with cached_tokens = 0
    after a workflow's first wave. Kill: none are evicted between waves.

### 2.3 Ruled out by data

| lever | why | source |
|---|---|---|
| R4 QSA shared by neighbouring tokens | a group of 4 picks 1.85-1.88x one token's cells; no 64-cell chunk is identical; R9 removes the same decode with no extra matrix work | [ovl] |
| R8 overlap independent kernels | bit-identical but 0 ±2%; graph modes 1-2% slower | [graph] |
| R5 less expert padding | decode-bound tiles; mm_gu4 gained 2.6%; at most 0-4 ms a piece | METAL_READ_SPEC.md |
| Attention at 40K+ | flat past 2,051 cells (15.35 / 15.42 ms per layer at 20K / 40K) | [bench], [prof] |
| dq caching | 3.8-5.8 s for 5.8 GB resident, in a wave already bound by the RAM gate | [prof], [sim] |
| Decode windows inside reads | other slots' progress, zero-sum | [prof], [il] |
| Two reads at once | GPU busy for the whole wall | [il] |
| Mixed pieces (decode rows inside a prompt piece) | breaks the rule; at most 7-10.5 s; 10-15 days | [il] |
| Two conversations in one piece | breaks the rule as built; 2-4 s; 5-10 days | [il] |
| Adaptive piece size | breaks the rule; 2,048 is fastest | METAL_READ_SPEC.md lines 126-127 |
| R7 mid-piece decode window | smooths streaming only | METAL_READ_SPEC.md line 194 |
| Tool-result cap 8000 | measured: wave +50%, 1.03M tokens re-read | [cls], BACKLOG |
| Strip line-number prefixes | ~10 s of GPU; agents need the numbers | read2-reads |
| Keep thinking in history | longer prompts; the template drops thinking by design | read2-reads |
| Share tool results across agents | breaks the rule; K/V depends on position and history | read2-reads |
| Bigger cache budget or more slots | the limit is the RAM gate, not the budget | [sim] |

### 2.4 How the seconds add up

- R9, M1 and R3 act on the same attention and merge: add them in that order only. R3 replaces M1's merge kernel.
- R1b, the interleave lens's "R1b live form" and most of "fixed cost per read" are the same first-piece PLE rows.
- Shortest-first and the lower share share one ceiling (the combined replay figure), and reordering wastes R1b's hint.
- The cache levers share w2's 187K re-read tokens: union ceiling 95-107 s of engine time in w2, ~2 s in w1.
- R9's 268 MB scratch competes for the same RAM-gate margin as the cache levers.

## 3. Build steps, in order

Rules for every step:

- Every lever behind an opt-in flag, default off, so the live config behaves exactly as 4059b91 until a flag is set.
- Metal only. Steps 1-3 touch only files under metal/ (kernels, prompt_chain.inc, window.cpp, ple_ahead.h), which
  CUDA/HIP do not build. Any file outside metal/ (step 4: include/strata/core/conversation_cache.hpp,
  src/program/generate.cpp) gets its change inside #if defined(STRATA_GPU_METAL), and passes the byte-identical check
  for CUDA/HIP before it is committed:

  ```sh
  for F in include/strata/core/conversation_cache.hpp src/program/generate.cpp; do
    diff <(git show 67ce601:$F | unifdef -USTRATA_GPU_METAL) <(unifdef -USTRATA_GPU_METAL $F) && echo "$F ok"
  done
  ```
- The production unit goes on a clean branch from 4059b91 (proposed name mb-read2-live) carrying only the flags, the
  kernels and the tests; the study's prototypes (PC_GRAPH, ruled out; the static R9 scratch) stay on mb-read2.
- Every real-weight run through tests/engine-pause.sh --wait-s 7200 (shared lock), at most 10 min per pause, A/B
  alternated A B A B within one pause; test servers stop with SIGINT and a wait; serve/test_server.py with
  -k "not StartCrashReported". Log pmset -g batt before and after each pause.

**Step 0 (free, logs only, no pause; 1 day in all).**
- a. cachesim.py counterfactuals on w2: (i) a root restore leaves the sibling parked, its copy charged to the RAM gate
  (lever #4); (ii) snapshots without periodic checkpoints (#1); (iii) a finished conversation parked at each loss (#3).
  These pick the cache lever for step 4.
- b. Find what removed w2's 54,822 "not seen leaving" tokens (2 events, 26-31 s): look for a batch slot's state
  overwritten without a park. If it is a bug, its fix is bit-identical and joins step 4.
- c. Diff two of the replay's first-request bodies (the 1-token variant).
- d. Closed-loop replay per agent chain for shortest-first and share 0.25 / 0 (#5, #19).
- e. wave_read_acct.py and pmset logging into the night report (agent-sdk-mvp side).

**Step 1: R9 for production (1-1.5 days).** Flag STRATA_METAL_QSA_KVH=1.
- Move the prototype's static kvh_k / kvh_v into PromptBufs, allocated at init when the flag is on and counted in the
  arena budget (arena_budget.h) before the conversation cache is sized, so CC_YIELD sees the 268 MB.
- Keep qsa_kv_h and function constant 9 in qsa_prompt.metal; add qsa_r2_bench's identity check (cells 0, 20K, 40K, 0
  floats differ) to the Metal tests.
- One pause (about 8 min): read_prof deep:44000:smsm with KVH 0 / 1 / 0 / 1; a kprof run
  (STRATA_METAL_KPROF_PROMPT=1) with KVH 0 / 1, comparing qsa_attn against the unchanged kernels of the same piece
  (this removes the heat drift that made the per-read pairs range from +4 to -97 ms per piece); PC_HASH equal at a 6K
  and a 44K read for flag 0 vs 1, and with flag 1 for alone vs beside 7 decoders.
- Commit with the numbers. Kill criteria in 2.2 #2.

**Step 2: M1 (0.5 day).** Flag STRATA_METAL_QSA_MERGE_H=1 (needs KVH or not; independent). Move qsa_merge_g1_1 from
qsa_r2.metal into qsa_prompt.metal and use it in prompt_chain instead of qsa_merge + act16 on the prompt path; the
decode path is untouched. PC_HASH equal on a 6K read; measured in step 1's pause if ready, else the next.

**Step 3: R1b (1-2 days).** Flag STRATA_METAL_PLE_FIRST=1. First the simple form: the first piece's 2,048 rows read
on 8 threads (parallel F_NOCACHE preads) in ple_ahead.h; time it in ple_ahead_test. Only if that is under 2x: the hint
form, where the server's next queued read starts its first-piece rows during the preceding decode windows (needs a
second PLE reader or ordering with the windows). A/B in one pause: a 6K and a 20K read beside 7 decoders, alternated;
compare host rows of piece 1 and the windows' ms per row.

**Night A (needs the user's OK; about 80 min).** w1 + w2 with KVH + MERGE_H + PLE_FIRST vs the live flags, A B A B,
plus the hash checks. Bit-identical levers, so the answers must be byte-equal to the baseline's for the same
conversation states; the night measures wave time and the RAM-gate eviction count. Charge above 50% on AC at the start.

**Step 4: the cache lever chosen by step 0 (1-2 days).**
- If 0a(ii) holds: --prompt-cache-every 0 in the engine config (a flag, no build).
- If 0a(i) holds: flag STRATA_CC_ROOT_COPY=1. In generate.cpp:11154, when the best match is a checkpoint (not the live
  state) of an entry whose live state goes past the prompt, copy that checkpoint's state into the slot and leave the
  entry parked; charge the copy's bytes to the RAM gate. Inside #if defined(STRATA_GPU_METAL); the byte-identical
  check above. conversation_cache.hpp is also being edited by elastic-b (wf_c3e7f52e-979): build this on top of its
  merged state, not beside it. Cheaper first: re-measure mb-start's start store, whose tie rule sends root matches to
  the store (0.5 day).
- A unit test with the stand-in: a root match leaves the sibling parked and the byte count is right.
- Night B (needs OK): w2 pair, flag off / on, counting c-root events, RAM-gate evictions and re-read tokens. Kill: w2
  re-read tokens fall by less than 40K, or evictions rise.

**Step 5: R3 (2-3 days + a canary night).** Flag STRATA_METAL_QSA_TG4=1, on the R9 path only. Simdgroup-structured
tg4 kernel and a fp16 merge over 9 partials. qsa_r2_bench at 20K / 40K; rel L2 against fp32 no worse than today's;
alone vs batched hash equal on the same build (the rule); Night C: quality canaries 12/12 and a wave pair.

**Later, only if step 1-5 results leave room:** HC tile micro-bench (#9), small-piece kprof (#12), R6 prototype in
gdn_prompt_parity (#11). Each is a bench first, a build only if the bench passes its kill line.

## 4. Expected read rate and wave time

Pure read rate = fresh tokens / pure read seconds (the night report's printed rate is about 1/1.40 of it). Wave time
assumes GPU seconds saved are wall seconds saved, which holds while the engine is busy for the whole wall [il]; agents
sending their next request sooner is not modelled.

| after | w1 pure read | w1 rate | w1 wall | w2 pure read | w2 rate | w2 wall |
|---|---|---|---|---|---|---|
| today (4059b91, R1 + R2a live) | 239.6 s | 1,625 | 967 s | 352.1 s | 1,685 | 1,211 s |
| step 1, R9 | 221.6-230.1 s | 1,692-1,757 | 949-958 s | 324.1-337.6 s | 1,757-1,831 | 1,183-1,197 s |
| step 2, + M1 | 220.3-229.0 s | 1,700-1,768 | 948-956 s | 322.1-335.9 s | 1,766-1,842 | 1,181-1,195 s |
| step 3, + R1b | 213.5-225.0 s | 1,731-1,824 | 941-952 s | 312.9-330.9 s | 1,793-1,896 | 1,172-1,190 s |
| step 4, + cache lever (fewer fresh tokens; rate unchanged) | -1 to -2 s | same | 939-951 s | fresh 593K -> ~501K if the takes go | same | 1,120-1,190 s |
| step 4 at the union ceiling (VM off or mmap parking too) | | | 939-951 s | fresh ~406K, ~215-227 s | same | ~1,065-1,095 s |
| step 5, + R3 | -2.5 s | +~1% | 937-949 s | -3.8 s | +~1% | ~1,061-1,186 s |

Steps 1-3, all bit-identical: pure read +6.5-12% (w1) / +6.4-12.5% (w2); wave -1.5 to -2.7% / -1.8 to -3.2%.

**The ceiling of this direction.** Kernel levers at their combined top end (R9, M1, R1b, R3, HC tiles, R6, the
small-piece path, fusion, top-k) are about 80 s in w1 and 120 s in w2, a third of pure read; realistically 25-45 s /
40-70 s. The cache levers add about 2 s in w1 and up to 95-107 s in w2. So a w1-type wave can reach about 920-945 s and
a w2-type wave about 1,030-1,110 s. If reading took no time at all and nothing were re-read, a wave would still take
728 s (w1: 709.7 decode + 14.5 solo + 4.2 cache work) or 860 s (w2), against Anthropic's 228 s for the same wave. The
gap to Anthropic is 739 / 983 s; this direction closes about 3-6% of it on w1 and 10-18% on w2. The rest is decode:
5.75 rows per window at 36 ms (19,700 / 23,198 windows) [il]. The next study after this plan should be the decode window.

## 5. What needs the user's decision

1. **The rule and cache misses.** As worded ("a slot's answer equals the same conversation continued alone from the
   same point"), the rule is already broken today whenever the cache loses a conversation's own snapshot. A re-read
   from the shared root cuts the pieces from a different point, and tokens that came out of decode windows go through
   the prompt kernels, so the later answers differ from the same conversation run alone, where its snapshot would have
   survived. That happened 20 times in w1 + w2 (6 + 14) [cls]. Proposed: the rule covers this too, so a cache miss
   counts as a rule break to drive down, and the cache levers (step 4) are fixes that change answers against today's
   build only for those conversations, toward the alone answer. Yes or no?
2. **No lever in this plan breaks the rule.** The four that would (decode rows inside a prompt piece, two conversations
   in one piece, a piece size that depends on load, sharing tool results between agents) are ruled out on value as
   well. Nothing to approve unless you want one of them anyway.
3. **Power.** On AC the battery fell from 98% to 13% between 14:48 and 16:53 and from 59% to 8% by 19:29 [pm]: the
   adapter does not keep up with sustained engine load. With low charge, reading ran 30-45% slower (1,065-1,105 vs
   1,606-1,685 tok/s pure [il]), more than any lever here, and production fan-outs will hit it too. Please check the
   adapter and cable (a 140 W adapter on the MagSafe port), and say whether the night queue may hold a run when charge
   is under 20% or falling on AC. The baseline w1 itself ran on a draining battery.
4. **The UTM VM during fan-outs.** Stopping the ~17 GB VM would likely have removed all of w2's RAM-gate evictions
   and the cascade they set off (about 50-64 s on that wave). Your choice whether that is acceptable while agents run.
5. **Night runs.** Night A (R9 + M1 + R1b wave pairs, bit-identical), night B (the cache lever), night C (R3 canaries,
   numerics alike) each need your OK, since nights are for Strata and later night runs need one.
6. **Configuration changes to the live engine** (--prompt-cache-every 0, the new flags) go live only after their night
   and your OK, as before.

## 6. Results: steps 1-3 built (mb-read2-live, 2026-10-17)

Sources (agent-sdk-mvp/logs/strata/rounds/):

| key | file |
|---|---|
| [p1] | read2b-p1/: qsa_prompt_parity.txt, ple_first_bench.txt, kprof_cmp.txt (44K read alone, kprof, flags 0 vs 1), hashes.txt |
| [p2] | read2b-p2/abab.txt (44K read alone then beside 7 decoders, A B A B), r1b_smoke.txt |
| [p3] | read2b-p3/: pause3.log, selftest-off.log, selftest-on.log, r1b.txt (R1b A/B beside 7 decoders) |
| [night] | night-20261017.log (the engine test queue's log) |
| [b] | read2b-build/: build logs, ple_ahead_test-hint.txt, the pause scripts and the analysis scripts (kcmp.py, abab.py, r1b.py) |

Every run went through tests/engine-pause.sh (pause 1 00:16:55-00:22:02, pause 2 00:39:31-00:47:08, pause 3
01:05:39-01:15:39), one binary for both arms of an A/B (flags 0 vs 1), on AC before and after each pause: 100% for pauses 1 and 2, 99%
(finishing charge) for pause 3 (pmset_before.txt / pmset_after.txt in each folder; pause 3's after reading is
pmset_after_late.txt, 01:16:29, since its alarm ended the script first).

Pause 3 overran: its 600 s alarm came at 01:15:39 while the last server (the 20K read with R1b, its read done at
01:15:35) was still up; read_prof stopped it at 01:16:01 [p3 pause3.log]. For those ~21 s it shared the machine with
the queue's next round, a canary round (strata-n1-20261017-base-4059b91-r2, tests/strata_canaries.py), whose engine
loaded in 36.5 s against 16.0-16.1 s for every other load that night (01:16:16 [night]). Its canaries began after
that load, so after my server was gone; the load time is the one number the overlap touched.

### 6.1 What is built

Commits on mb-read2-live (from 4059b91), all Metal only; unset (or anything but "1"), each flag leaves 4059b91's path:

- ca5a31d **STRATA_METAL_PC_HASH=1** (tooling): after each prompt chunk, one line of hashes of the rows' final residual
  streams and their norm, the chunk's QSA K/V, scales and indexer keys, and every GDN state.
- b70d629 **R9, STRATA_METAL_QSA_KVH=1**: qsa_kv_h decodes a QSA layer's int8 K/V rows [0, pos0 + nT) to fp16 once a
  piece, qsa_attn_mm reads the halves (function constant 9). The scratch is a PromptBufs member made by the first
  pc_setup, i.e. init_slots' at start, before its memory reading: the prompt buffers line reads 4.30 GB without the flag
  and 4.57 GB with it (2 x 128 MB at 131,200 cells), so CC_YIELD sizes the cache with it counted [p2 engine.log].
  Needs COOP_K4 (M5). **M1, STRATA_METAL_QSA_MERGE_H=1**: on the prompt path qsa_merge_h writes attn_output's fp16
  operand directly instead of qsa_merge's five planes and act_f16; the decode path keeps qsa_merge.
  qsa_prompt_parity gains the identity check (read2_identity).
- 4d7a98b **R1b, STRATA_METAL_PLE_FIRST=1**, the hint form (6.4 says why not the simple form): while slots decode, the
  driver (read_part, generate.cpp, inside #if defined(STRATA_GPU_METAL)) names each part's first piece before it runs;
  the window starts its PLE rows on a helper with its own PleTable (same file, own reader and I/O pool, Direct I/O) and
  the driver runs the slots' windows until the rows are in (at most 400 ms), taking that time from the windows after
  the piece so the slots' share is unchanged. The piece takes the rows only for exactly its own row ids. 21 MB of
  buffer, counted like R9's (4.59 GB with all three flags [p2]). generate.cpp: unifdef -USTRATA_GPU_METAL is
  byte-identical to 67ce601's and 4059b91's. ple_first_bench (host only) measured the simple form.

### 6.2 Identity: the rule holds

- Kernels [p1 qsa_prompt_parity.txt]: at cells 0, 20,480 and 40,960 (T = 256, random int8 K/V), R9's partials against
  today's qsa_attn_mm: 0 of 52,310,016 floats differ; M1's halves against qsa_merge + act_f16: 0 of 1,572,864 differ.
  The file's other parity checks pass too (ALL PASS).
- Engine chunk hashes [p1 hashes.txt], the same prompt (seed 41) read from cell 0:

| read | flags off, alone | R9 + M1, alone | R9 + M1, beside 7 decoders | flags off, beside 7 decoders | R9 + M1 + R1b |
|---|---|---|---|---|---|
| 6,000 tokens (3 chunks) | 321c8cfb | 321c8cfb | | | 321c8cfb beside 7 decoders [p2]; 321c8cfb alone (simple form) |
| 44,000 tokens (22 chunks) | 7a4a4508 | 7a4a4508 | 7a4a4508 | 7a4a4508 | |

  (md5 of each read's 22 or 3 hash lines.) Every chunk's state is byte-equal with the flags off and on, alone and
  beside decoders. R1b A/B beside decoders [p3 r1b.txt]: R9 + M1 (B) and R9 + M1 + R1b (C),
  2 servers each, every read's hashes equal across the 4 runs: 6K seed 41 321c8cfb (the same as the flags off in
  [p1]), 6K seed 42 0046895e, 20K seed 41 69365db2 (B and C, 10 chunks).
- Batch self-test (W1 + W2), the queue's command form with --max-context 65536 [p3]: flags off "batch self-test (W1 + W2):
  PASS (51 checks, 0 failed; lazy fold)"; R9 + M1 + R1b on, the same PASS (51 checks, 0 failed), the three flags'
  start lines in its log.
- ple_ahead_test: 406 checks, 0 failed [b] (the helper's rows byte-equal to gather_batch for 1 to 2,048 tokens while the
  window's table serves a decode window).

### 6.3 Speed: R9 + M1

kprof of a 44K read alone, flags off then on, per piece [p1 kprof_cmp.txt]:

| piece at cell | GPU off -> on (ms) | qsa_attn (+ qsa_kv_h) | of which qsa_kv_h | merge (qsa_merge + 12 act_f16 -> qsa_merge_h) |
|---|---|---|---|---|
| 0 | 920.1 -> 862.8 | 92.3 -> 42.7 | 0.12 | 27.7 -> 21.7 |
| 20,480 | 1,170.2 -> 1,086.6 | 217.7 -> 101.2 | 2.05 | 49.7 -> 42.6 |
| 40,960 | 1,178.5 -> 1,087.6 | 214.2 -> 101.5 | 3.57 | 48.9 -> 42.4 |
| the read (21 pieces) | 24,183.0 -> 22,278.8 (-7.9%) | -111.5 per 2,048 rows | | -7.2 per 2,048 rows |

The read's timing, A B A B in one pause (A = the live flags, B = + KVH + MERGE_H), means of the two runs per arm, per
2,048 tokens of a 44K read [p2 abab.txt]:

| | A: wall | B: wall | A: GPU | B: GPU |
|---|---|---|---|---|
| alone | 1,224.4 ms (1,216.9 / 1,231.9) | 1,136.2 (1,135.9 / 1,136.4), -7.2% | 1,196.6 | 1,107.9, -7.4% |
| beside 7 decoders, pure read | 1,243.6 | 1,146.2, -7.8% | 1,213.7 | 1,116.3, -8.0% |
| beside 7 decoders, with the slots' windows | 1,864.4 (1,844.6 / 1,884.3) | 1,719.5 (1,718.3 / 1,720.8), -7.8% | | |

Beside decoders the whole 44K read took 39,630 / 40,484 ms (A) and 36,916 / 36,970 ms (B); the decoders made
48.2 / 48.7 tok/s during the read (A) and 53.2 / 50.0 (B). The study's prototype measured -8.1% GPU beside decoders
for R9 alone [kvh]; R9 + M1 built for production give -8.0%.

### 6.4 R1b

- The simple form fails its line [p1 ple_first_bench.txt]: a first piece's 32,768 rows of the real table, 5 rounds of
  fresh random rows, cold: one reader 191.5 ms (median), 2 / 4 / 8 readers 164.7 / 157.6 / 170.7 ms (1.16 / 1.22 /
  1.12x). Each SSD read's p50 grows with the readers (1.4 ms on one, 10.5 ms with 8): the SSD's random reads are the
  limit. Under 2x, so the hint form was built and the simple form is not kept.
- The hint form, first run [p2 r1b_smoke.txt]: a 6K read beside 7 decoders: the first piece's host rows 2.1 ms
  (against 110-141 ms without it, [p1] / [p2]), the helper 130.1 ms, the piece waited 0 ms; the 4 windows that ran
  meanwhile 5.50 ms a row against the read's other windows' median 5.90. The decoders' own 700-token reads used it
  too (6 of 6).
- A/B beside 7 decoders, B = R9 + M1, C = B + R1b, alternated B C B C (6K, 2 reads a server), then B C at 20K
  [p3 r1b.txt]:

| | B: R9 + M1 | C: + R1b | C - B |
|---|---|---|---|
| 6K read, wall with the slots' windows (4 reads each) | 4,751 / 4,681 / 4,738 / 4,580 ms, mean 4,687.5 | 4,587 / 4,534 / 4,673 / 4,516, mean 4,577.5 | -110 ms, -2.3% |
| the same per 2,048 tokens | 1,600.0 ms | 1,562.4 ms | -37.6 |
| 6K pure read (wall less the windows), per 2,048 tokens | 1,193.8 ms (mean 3,497.5) | 1,170.9 ms (mean 3,430.5) | -1.9% |
| first piece's host rows | 114.7-128.8 ms | 2.1-6.1 ms (helper 124.7-134.6 ms, the piece waited 0) | |
| 20K read, wall / pure | 16,932 / 11,476 ms | 16,865 / 11,418 ms | -0.4% / -0.5% |
| 20K, first piece's host rows | 129.0 ms | 2.2 ms | |
| decoders during the read, 6K (mean of 4) / 20K | 39.8 / 46.7 tok/s | 41.9 / 50.6 tok/s | |
| windows' ms per row | 5.485 (all of B's) | 5.478 in the 4 windows that ran while the helper read (5 reads); 5.580 in the same reads' other windows | -1.8% against the same reads |

  The first piece's ~125 ms of host rows moves into the slots' windows; the read gains about what it lost there.
  The 4-window samples are small (per read -0.7, -2.2, +4.6, -10.8, +0.7%); their mean shows no rise.

### 6.5 Against the kill lines

- R9: qsa_attn falls 116.5 ms per piece at 20K (line: 40); no hash differs. The night's RAM-gate evictions (the third
  line) need night A.
- M1: no hash differs; kprof gain 7.1 ms a piece at 20K (line: 3).
- R1b: the simple form's 1.22x is under 2x (killed); the hint form does not raise the windows'
  ms per row (-1.8% on the mean, line: more than +1%), so the kill needs both halves and only one holds: R1b's hint
  form is kept. Night A measures it at wave scale.

### 6.6 Next

Night A (section 3; needs the user's OK): w1 + w2 with KVH + MERGE_H + PLE_FIRST against the live flags, which also
gives R9's third kill line (RAM-gate evictions). The flags go live only after it and the user's OK.
A pause script must end its last server well before the alarm (pause 3's did not, see above).
