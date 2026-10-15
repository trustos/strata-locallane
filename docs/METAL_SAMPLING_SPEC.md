# Metal sampling: implementation spec (addendum to METAL_BATCH_SPEC.md)

- **Repo:** /Users/tenev/Projects/Github.Trustos/Strata (fork), branch `metal-batch`.
- **Anchors come first, line numbers second.** Each edit below is anchored on a quoted code string. Line numbers are only hints, because the batch branches keep moving them. The hints were taken at these commits:
  - `src/core/verify.cpp`, Metal branches: at `1f75fbd` (mb-core: V1, C1 and their review fixes). CUDA paths: at `562b2cb`.
  - `metal/src/engine/window.cpp`: at `562b2cb` (batch step S0). Lines 26-2603 are one higher than at `37151c1`, and lines from 2605 on are two higher, because S0 added `#include "window_batch.h"` at :25 and `#include "window_batch.inc"` at :2604.
  - `src/program/generate.cpp`, `src/kernels/`, `include/` and `serve/` are the same at `37151c1` and `562b2cb`. G1 (mb-driver `9710a35`) shifts generate.cpp.
- **When it lands:** after the batch steps V1, G1, W2 and P1 have been integrated (METAL_BATCH_SPEC.md section 6).
- **CUDA and HIP:** these code paths stay byte-identical. Every change sits in `metal/`, or inside `#if defined(STRATA_GPU_METAL)` in a shared file. No shared header changes.
- **Default path:** exactly one deliberate change, and it is on Metal only: the engine reports `logit_bias=0` (D7). This fails closed where today's Metal build silently drops a bias. Everything else sits behind an opt-in switch.

---

## 0. The design in brief

1. **Sampling runs on the host CPU.**
   - The CPU reads the logits rows that the Metal window already leaves in shared memory (`lm_` for solo windows, W2's batch rows for batch windows). It reads them after the GPU argmax has run.
   - Measured cost at a 248,320-token vocabulary: 12-31 µs per row, against a budget of 0.3 ms per row.
   - No new kernel. No change to any dispatch list, cache key or buffer.
2. **The chain and the arithmetic are the CUDA build's.**
   - The order is penalties → top_k → top_p → min_p → temperature → one Philox draw at the absolute position. The tail runs in FP64 on the CPU, as CUDA's does.
   - There is one deliberate deviation. When a row's tempered logits are not finite, it returns the top entry instead of CUDA's NaN-driven fallback (D9).
3. **Temperature 0 or absent: nothing new runs.** The window's GPU argmax stands, so the output is bitwise today's.
4. **MTP keeps exact-match acceptance with the greedy drafter.**
   - For the same seed it produces the same text as plain decode, provided the logits are T-invariant. The tests gate on that identity (8.4).
   - It is distributionally exact either way.
   - The drafter does not change.
5. **Batch slots.**
   - Each row uses its own slot's settings (`slot_sp_`), and its counter is its position.
   - Batch rows get no penalties, which matches CUDA's `sample_rows`. So under `--batch`, a request's penalties (the loop rescue's presence penalty included) reach only its first token (D5).
6. **The switch is `STRATA_METAL_SAMPLING=1`, off by default.**
   - It is an engine environment variable, settable through the run config's `env` block.
   - It is off by default for two reasons. AGENTS.md:30 makes new features opt-in. And the LocalLane gateway sends `temperature 0.6` on every request (agent-sdk-mvp `core/src/gw/handler.rs:779-781`), which becomes T 0.6, top_k 20, top_p 1 at the engine (1.5).
   - So turning it on changes every deployed request. That is the user's decision, made after a night replay (Q1).
7. **logit_bias is not implemented on Metal.** The engine reports `INFO logit_bias=0`, and the server refuses biased requests with its existing message. This is a deliberate fail-closed change to the default path (D7).

---

## 1. Verified facts

### 1.1 How the PC (CUDA) build samples

Everything in this table is in `src/kernels/cuda/sampler.cu` unless another file is named. Each row was checked line by line.

| stage | CUDA behaviour | lines |
|---|---|---|
| logit bias | Added before everything else, through the device pointer `SamplerParams::logit_bias`. | sampler.hpp:15-30 |
| penalties | If count ≤ 0, the logit is unchanged. Otherwise a logit ≤ 0 is multiplied by `penalty_repeat` and a logit > 0 is divided by it. Then `logit -= (float)count*penalty_freq + (count>0 ? 1 : 0)*penalty_present`. | 92-98 |
| penalty window | The window is the tail of `min(penalty_last_n, history_len)` entries of row t's history, `history + t*history_len`. Ids outside [0, n_vocab) never match, and that includes the -1 padding. | 704-709 |
| top_k | `sampled_k`: values 1..64 are used as given; 0 or anything over 64 becomes 64; k is never more than n_vocab. `kSelMax = 64`. | 445, 449-452 |
| order | (v,i) ranks before (v',i') iff v > v', or v == v' and i < i'. NaN and -inf never enter. An empty slot is (-inf, id 0). | 436-447 |
| top_p | Runs only if top_p < 1. Softmax at temperature 1, in double, over the k list. The cut is at the first i where cum ≥ (double)top_p, so cut = i+1; otherwise k. If cut < min_keep, the cut becomes min(min_keep, k). | sampled_tail_warp 482-512 |
| min_p | `thresh = v[0] + logf(min_p)`, untempered, applied to top_p's survivors. n_keep becomes the first i with v[i] < thresh. | 514-518 |
| temperature | `inv_t = T > 0 ? 1/T : 0` (float). `smx` is the fmaxf of `v*inv_t`. `ex = exp((double)(v*inv_t) - (double)smx)`, divided by the sum. | 486, 520-530 |
| pick | `u = philox_uniform(seed, counter + t)`. The pick is the first i with `(double)u < cum`. The fallback is `sel_ids[max(n_keep-1, 0)]`. A Gumbel variant exists (env `STRATA_SPEC_GUMBEL`) and is off by default. | 532-548 |
| Philox | 4x32, 10 rounds. c0/c1 = counter lo/hi and c2/c3 = seed lo/hi. Each round computes `hi0=umulhi(0x9E3779B9,c0)`, `hi1=umulhi(0xBB67AE85,c2)`, `n0=hi1^c1^i`, `n1=0xBB67AE85*c2`, `n2=hi0^c3`, `n3=0x9E3779B9*c0`. Output `u = (c0>>8) / 2^24` (float). This is not standard Philox: it uses the Weyl constants as multipliers and the round index as the key. | round 42-54, `philox_uniform` 56-64 (output at 63) |

- **Host reference.** `src/kernels/sampler_parity.cpp` lines 137-244 are one contiguous block:
  - `PhiloxRound` :137-150;
  - `host_philox_uniform` :152-158;
  - `host_gumbel_exp` :162-170, which `sampled_reference` calls in its Gumbel branch;
  - `sampled_reference` :176-244, which takes `const strata::kernels::SamplerParams&`.

  The file includes `cuda_runtime.h`, so the Metal test copies :137-244 verbatim. `include/strata/kernels/sampler.hpp` includes only `<algorithm>`, `<cstddef>` and `<cstdint>`, so the test can include it by relative path.
- **Limits of the reference:**
  - It counts penalties over its whole `hist` vector, with no `penalty_last_n` window.
  - Its argmax `best < 0 || s > bv` is right for finite logits only. A NaN can win, and -inf entries are taken where the kernel uses its (-inf, 0) sentinel.
  - It is O(k·V·H). Measured: 2.8-52 ms per call at V = 248,320, depending on k and machine load; 6.3 ms at V = 4096 with H = 256 and k = 64.
- **Non-finite rows in the kernel:**
  - A +inf logit enters the list, because only NaN and -inf are excluded. Then mx and smx are +inf, `exp(inf - inf)` is NaN, no `u < cum` test passes, and the pick is the fallback `sel_ids[n_keep-1]`, the least likely kept token.
  - Clients can reach this: `penalty_repeat 0` turns a seen positive logit into +inf, and a temperature such as 1e-38 makes `v*inv_t` overflow.
  - The review reproduced it with a serial transcription of `sampled_tail_warp`: the 20th of 20 candidates was picked on every counter.
- **Rejection sampling.** CUDA has a rejection-sampling path for drafter q lists (`STRATA_SPEC_PROB`, `sample_tokens_spec`, verify.cpp:2447-2465). It is opt-in, and Metal does not port it.

### 1.2 Seed, counter and history

- **Engine defaults** (generate.cpp:10651-10655): T 0, top_p 1, top_k 20, min_p 0, neutral penalties, `penalty_last_n` 0, seed 0.
- **`req_sp`** (generate.cpp:11666-11679):
  - `greedy = temperature <= 0`.
  - `seed` is the request's `seed=` if non-zero, otherwise the steady_clock nanoseconds.
  - `min_p` is clamped to 0..1 and `penalty_last_n` to ≥ 0. Temperature, top_p and `penalty_repeat` are used as sent.
  - `counter = 0`.
- **History:**
  - `hist_n = min(penalty_last_n, 4096)` and `set_history(hist_n > 0 ? d_hist : nullptr, hist_n)` (:11703-11705). So `hist_d_` is null for every request without `penalty_last_n`, which is the normal case.
  - Each window stages rows 0..T-1 at a stride of `hist_n` (`penalty_rows` plus `cudaMemcpy(d_hist, …, T*hist_n)`, :12641-12651). Row t holds the consumed tokens, the fed-back head, then the drafts before row t.
- **Solo CUDA path** (verify.cpp:2435-2475):
  - `sampled = !greedy && temperature > 0`.
  - Sampling runs when `head_sampling_ && (sampled || hist_d_ || logit_bias)`, with `sp.counter = pos0`, so row t draws at `pos0 + t`.
  - The comment at :2435-2438 states the exactness argument used in 6.4.
- **Batch CUDA path** (`sample_rows`, verify.cpp:3169-3182):
  - It runs after the window has recorded its rows.
  - It reads `slot_sp_[last_rows_[t]]` and skips greedy rows and rows with T ≤ 0.
  - It sets `counter = last_pos_b_[t]` and `penalty_last_n = 0`.
- **So every draw is a function of (seed, absolute position).**

### 1.3 Call sites in generate.cpp

- **GEN keys** (:10648-10701): `temperature`, `top_p`, `top_k`, `min_p`, `penalty_last_n`, `penalty_repeat`, `penalty_freq`, `penalty_present`, `seed`, `logit_bias`.
- **logit_bias:** if `ver.set_logit_bias` fails, the engine prints `ERR` and returns 1, which exits it (:11680-11683). So Metal must never fail that call.
- **Penalty history on Metal** goes through the CUDA shim:
  - `d_hist` is a `cudaMalloc` of 4096 × kVerifyMaxT int32 (:7756-7764).
  - `strata::gpu::host_view` (metal/src/gpu/runtime.cpp:317) turns the pointer into a CPU address.
  - A `memcpy_sync` from host memory is a CPU memcpy (runtime.cpp:448).
- **Window sizes:**
  - `S = o.spec` and `S_mtp = min(mtp_max_t, S)` (:9681-9682); `T = use_mtp ? S_mtp : 1` (:12571).
  - Suffix and lookup-chain windows grow T up to S (:12580-12606).
  - Metal's default `--spec` is 2 (:561-565). The local run config (`strata-q2_0.json`) passes `--spec 2 --mtp`, so deployed windows have T ≤ 2. `--spec 8` allows T up to 8 (MAXT).
- **Serve loop:**
  - acceptance: `while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;` (:12683);
  - commit: `if (!ver.commit(a + 1, err))` (:12698);
  - emit: `std::printf("T %d\n", (int) outv[(size_t) i]);` (:12719);
  - draft: `mtp.draft(T, outv.data(), …)` (:12735).
- **Batch:**
  - `set_slot_sampling` is called at admission (:12960) and `run_slot_rows` at :10021.
  - On a failure the engine prints `ERR`, and `batch_step` returns false. That ends the engine (:10324) or marks the batch fatal (:11648).
  - A BGEN request's first token is a solo `GEN 1` (:10355-10369).
- **Drafter sampling:** `mtp.set_draft_sampling` (mtp.cpp:607-612) needs `coupled_ok_`, and the Metal bind returns early. Drafts on Metal are greedy.

### 1.4 Metal today

- **logit_bias is a silent no-op.**
  - Metal `Verifier::init` sets `sampling_.greedy = true` and `temperature = 0` (verify.cpp:575-576 at 562b2cb, :577-578 at 1f75fbd), then returns into `window_init` before `le_` is set (:603).
  - So `le_` stays -1, and `set_logit_bias` returns true at :540 having done nothing.
- **V1 as built (mb-core `1f75fbd`)** is the base for SM3 and SM4:
  - The Metal branch of `Verifier::run` is `const bool ok = strata::metal_engine::window_run(metal_, T, tokens, pos0, head_sampling_, out, err); if (ok) last_batch_ = false; return ok;`. A refused window keeps the batch state, so `commit_slots` can still reach an uncommitted batch window.
  - The Metal branch of `run_slot_rows` is `if (!strata::metal_engine::window_run_batch(metal_, seqs, S, tokens, pos, out, err)) return false; last_batch_ = true; last_t_ = S; nf_mask_ = 0;`, then the record loop `last_rows_[t] = rows[t]; last_pos_b_[t] = pos[t]; last_tokens_[t] = tokens[t];`, then `++windows`.
  - The relevant comments read:
    - in `init_slots`: `// set_slot_sampling indexes it; Metal windows (solo and batch) are greedy`;
    - above `run_slot_rows`: `// advances each row's sequence itself and picks greedily (no CPU pool: every expert is mapped on Metal)`.
  - The once-per-process "batch windows pick greedily" note is already gone (1f75fbd).
  - verify.cpp includes `#include "../../metal/src/engine/window_batch.h"` by relative path. The reason is that `strata_metal_host`'s include directories are `include/`, `src/core` and the ggml directories (metal/CMakeLists.txt).
- **A batch window stays pending.** After `window_run_batch`, the window is pending until `window_commit_batch`, and meanwhile it refuses other windows (window_batch.h:105-138). `commit_slots` needs `last_batch_` ("commit_slots without a batch window").
- **Every solo row is the GPU argmax.** `sampling_` is never read on Metal.
- **window.cpp:**
  - `Window::run` is at :951 and the head gemv at :1071.
  - `argmax_part`/`argmax_final` write `tokout_` (:1072-1086).
  - `finish` sets `last_T_ = Tn` (:1335).
  - `lm_ = A(4 * (size_t) MAXT * n_vocab_)` (:458) is shared storage holding Tn rows. `copy_logits` reads `lm_ + t*n_vocab_` under `t < last_T_` (:1964-1968).
  - The MTP draft head writes `mlm_` (:1547, :1843-1849), not `lm_`, so `lm_` keeps the window's rows until the next target window.
  - `MAXT = 8` and `NVOCAB_MAX = 248320` (:52).
  - The public part of `class Window` runs from :115 to :141.
- **A sampled token reaches the drafter unchanged.** `mtp_draft` (:1907) starts from `tokens[a]` (:1913), which is the host `outv`.
- **The argmax kernel** (`metal/kernels/sample.metal`): the largest logit wins, ties go to the lowest id, and NaN never wins. Its parity test is `metal/tests/sample_parity.cpp` (V = 248320, 120 parts).
- **Tests and build:**
  - Every `metal/tests/*.cpp` links only `mtl_rt`, whose include path is `metal/src` and `third_party/ggml` (metal/CMakeLists.txt:33-47).
  - `token_chain.cpp` drives synthetic activations through the kernels. It times the kernels and never compiles `window.cpp`.
  - The build is C++20 (CMakeLists.txt:20). The engine sources are globbed as `src/engine/*.cpp`, so `.h` and `.inc` files are never compiled on their own.
- **Batch contract** (`window_batch.h`):
  - `window_run_batch` posts the greedy argmax.
  - `window_copy_logits_batch` stays valid until the next window of any kind.
  - `window_batch.inc` still holds the S0 stubs; W2 implements them.
- **Logprobs:** the Metal branch of `window_logprobs` (verify.cpp:2572 ff.) takes explicit target ids, so it needs no change.

### 1.5 Server and gateway

- **INFO merge:** INFO lines merge into `engine.info` key by key, and a later key wins (serve/server.py:839-842).
- **Bias refusal:** `validate_request` (serve/logit_bias.py:44-52) refuses a non-empty bias when `info["logit_bias"] != 1`, and always under `--batch`.
- **Sampling defaults** come from two places: the run config's `sampling` block, then the web app's shared Chat settings (POST /settings). The request's own non-null fields win (server.py:4079-4082). `clean_shared_defaults` (:6395-6432) accepts temperature 0..2, top_p, top_k 1..64 and a positive seed. The config block also accepts a positive `seed` (:6514-6517).
- **`sampling_keys`** (:1132-1167):
  - temperature is sent only if > 0, top_p only if < 1, and min_p only if it lies in (0, 1];
  - top_k is clamped to 1..64;
  - penalties are sent only when non-neutral, and then always with `penalty_last_n` (default 64);
  - seed is sent only if > 0.
- **Request validation checks types only** (:6577-6611). The config block refuses `repetition_penalty ≤ 0` (:6510-6513), but a request's `repetition_penalty 0` or `temperature 1e-38` is forwarded unchanged.
- **Reasoning-loop rescue** (:4345-4354): on a retry it raises temperature to at least 1.0 and presence_penalty to at least 1.5.
- **Engine environment:** the server's environment plus the config's `env` block (:2788-2798).
- **Gateway:** agent-sdk-mvp `core/src/gw/handler.rs:779-781` sends only `temperature: 0.6`. So the deployed sampling, called **P_dep** below, is T 0.6, top_k 20, top_p 1, min_p 0, no penalties and a clock seed. The local run config `strata-q2_0.json` has no `sampling` block.
- **P_agent** below means T 0.6, top_p 0.95, top_k 20: what a coding agent that sends its own top_p gets.

### 1.6 Corrections to the task's maps

- `metal/tests/sample_parity.cpp` exists. It is an argmax-only test of 61 lines.
- window.cpp line offsets are as stated in the header: +1 for lines 26-2603, +2 from 2605 on.
- Metal advertises `logit_bias=1` and silently ignores the bias (1.4).
- `host_view` is declared at window.cpp:2607, after the engine namespace closes, so a `.inc` included at :2603-2604 cannot see it. Declare it again at :47.
- The penalty history already reaches Metal memory, so no new upload is needed.
- Shared sources include Metal headers by relative path (`../../metal/src/engine/...`).

---

## 2. Scope

**In scope:**
- temperature, top_p, top_k and min_p;
- penalties on solo windows;
- seed semantics as on the PC build;
- solo decode, MTP verify windows, and batch rows (without penalties).

**Out of scope (unchanged):**
- `logit_bias`, which is refused (D7);
- the Gumbel pick and `STRATA_SPEC_PROB` (D8);
- sampled or coupled MTP drafts (Q5);
- CLI plain decode with `--spec 0`;
- penalties on greedy rows (D1);
- penalties on batch rows (Q7);
- logprobs;
- server-side input limits (Q6), since `serve/` stays unchanged;
- CUDA, HIP and SYCL.

---

## 3. Semantics (normative)

### 3.1 Which rows sample

- **Solo window** (`Verifier::run`, Metal branch). Sampling happens only after `window_run` has succeeded and `last_batch_` has been cleared.
  - Rows are sampled iff all of these hold: `sampling_on()`, `head_sampling_`, `!sampling_.greedy` and `sampling_.temperature > 0.0f`.
  - Then every row t < T is drawn at `counter = pos0 + t`, with history row t of `hist_d_` (stride `hist_len_`).
  - If the request is sampled but the switch is off, the argmax stands and `sampling_off_note()` runs (D3).
- **Batch window** (`Verifier::run_slot_rows`, Metal branch). Sampling happens after the window is recorded (`last_batch_ = true` through `last_tokens_`).
  - Row t is drawn iff `sampling_on()` holds and `slot_sp_[last_rows_[t]]` is not greedy and has temperature > 0.
  - It uses `counter = last_pos_b_[t]` and no history, exactly as CUDA's `sample_rows` does.
  - If the switch is off, the argmax stands and `sampling_off_note()` runs.
- **Everything else** keeps the GPU argmax.

### 3.2 The per-row draw

```
k = sampled_k(top_k, V)
if h && H > 0 && penalty_last_n > 0 && penalties not neutral:
    n = min(penalty_last_n, H); window = h[H-n .. H)
    count[id] for id in window with 0 <= id < V
    row = copy of l; row[id] = apply_penalty(row[id], count[id]) for each counted id   // CUDA :92-98 exactly
    l = row                                                                            // lm_ is never written
list = select(l, V, k)                        // 3.3, padded to k with (-inf, 0)
return tail(list, params, counter)
```

- "Neutral" means repeat == 1, freq == 0 and present == 0. Skipping the penalty stage for neutral settings gives an identical result.
- `tail` transcribes sampled_tail_warp :482-548 statement for statement, with `kProb = false` and no Gumbel:
  - `mx` with fmaxf;
  - the top_p block, with the min_keep clamp;
  - min_p with `logf`;
  - `inv_t` as float;
  - `smx` with fmaxf;
  - `ex` in double, summed in index order, then `ex[i] /= sum`;
  - cum in index order;
  - `(double)u < cum`;
  - the fallback `id[max(n_keep-1, 0)]`.
- **One addition (D9).** After the temperature-stage sum and before the draw: `if (!std::isfinite(smx) || !std::isfinite(sum) || !(sum > 0.0)) return list.id[0];`, with the `nonfinite` flag set.
- **Nothing kept.** `n_keep == 0` happens only with min_p > 1 (the engine clamps min_p to [0, 1]; hs does not). `tail` then returns `list.id[0]`, the kernel's `sel_ids[0]`, before the D9 check, so D9 does not fire. (`sampled_reference` reads `sel_ids[-1]` there, so it is not the oracle for this case.)
- **Invalid input.** `sample` returns `hs::kInvalid` (-1) for a null row or V ≤ 0, and `tail` for an empty list. It is never a token id, so a caller can tell a missing row from a draw of token 0.

### 3.3 Selection order (host)

- **Order:** (v,i) ranks before (v',i') iff v > v', or v == v' and i < i'. NaN and -inf are never taken.
- **Algorithm:** a linear scan in ascending id. `thr` is the k-th value when the list is full, else -inf.
  - **Each full 16-float block:** compute `bmax = vmaxvq_f32` of `vmaxq_f32`. Both propagate NaN. The block is skipped only when `bmax <= thr`. Otherwise, NaN included, the block is scanned element by element. The test must never be written as `if (bmax > thr) scan`: that skips a block holding a NaN together with its finite values, before the list fills as well as after.
  - **Each element:** NaN and -inf are skipped. When the list is full, an element is inserted only if x > thr. An equal value goes after the existing equals, which keeps ids ascending.
  - **The last `V % 16` elements** are scanned one by one.
  - The list holds at most 64 entries and is kept sorted.
- With fewer than k eligible values, the remaining slots are (-inf, 0).

### 3.4 Philox goldens

These were computed by a verbatim transcription of `host_philox_uniform`, and an independent transcription reproduced all five in review. The PC build should confirm them (Q4).

| seed | counter | c0 | bits24 | u |
|---|---|---|---|---|
| 1 | 0 | 0x57fa1140 | 5765649 | 0.343659461 |
| 1 | 1 | 0xd694f069 | 14062832 | 0.838210106 |
| 42 | 1000 | 0xce63ed34 | 13525997 | 0.806212246 |
| 0x0123456789abcdef | 2^32 + 7 | 0xead0e570 | 15388901 | 0.917249978 |
| 2^64 - 1 | 4096 | 0x31a76c99 | 3254124 | 0.193960905 |

### 3.5 Agreement with the CUDA kernel

- **Same host:** bitwise equal to `sampled_reference` on finite logits whenever every `v*inv_t` is finite.
- **Rows that trip D9** differ from CUDA by design. CUDA's pick on those rows is driven by NaN arithmetic.
- **Against the CUDA kernel**, the results are equal except for last-ulp differences: `exp`, `logf` and fmad contraction differ between libm and the CUDA math library. A difference changes a pick only when u lies within about 1e-16 of a cumulative boundary, or a logit lies within an ulp of the min_p threshold.
- `host_sampler.h` refuses to compile under `__FAST_MATH__` or `__FINITE_MATH_ONLY__`, and, with clang 18+, under `-fno-honor-nans` or `-fno-honor-infinities` (6.1).

---

## 4. Decisions

- **D1. Greedy rows are never touched.** This covers temperature ≤ 0, absent temperature and the greedy flag, whatever penalty or bias keys the request carries. Known difference: CUDA applies a penalized argmax to a greedy request with penalties (verify.cpp:2444). The follow-up is optional (Q2).
- **D2. Sampling runs on the host over the logits rows, not in a GPU kernel.** Section 5 gives the numbers.
- **D3. Opt-in switch.**
  - `STRATA_METAL_SAMPLING=1` turns sampling on. It is read once into a static. Unset or any other value keeps today's behaviour.
  - The Verifier's Metal branches call `sampling_off_note()` when a sampled row meets the switch off. The note prints one stderr line per process: `strata metal: a request asked for temperature > 0, but STRATA_METAL_SAMPLING is not 1: decoded greedily`.
  - stdout does not change.
- **D4. MTP keeps exact match with the greedy drafter.** There is no rejection sampling (6.4). The real-weight gate is pathwise identity (8.4).
- **D5. Batch rows.**
  - Settings come from `slot_sp_[last_rows_[t]]` and the counter is `last_pos_b_[t]`, both read after the window's record.
  - There are no penalties. Greedy rows keep the argmax.
  - A BGEN's first token comes from the solo `GEN 1` window, so it gets the full chain, penalties included.
  - **Consequence:** under `--batch`, a penalized request's text differs from solo after its first token. The loop rescue's presence penalty also reaches only that token; its temperature of at least 1.0 does reach every row. See Risk 4 and Q7.
- **D6. Penalties on solo sampled rows.**
  - The source is the history already staged, resolved with `host_view(hist_d_)`; row t is at `t*hist_len_`.
  - The row is copied into scratch, and `lm_` is never written.
  - **When the note prints:** the request's penalties are non-neutral, `penalty_last_n > 0`, and `hist_dev` is null or `host_view(hist_dev)` returns null. The row is then sampled without penalties, and one stderr note prints per process. A null `hist_d_` on a request without penalties is normal and prints nothing. The engine never exits over this.
- **D7. logit_bias fails closed. This is a deliberate default-path change.**
  - Metal prints `INFO logit_bias=0 metal_sampling=<0|1>` right after the shared INFO line, whatever the switch says. The server then refuses biased requests through its existing check.
  - This is an exception to AGENTS.md:30, which keeps the default path byte-identical. It fixes a silent failure: earlier Metal builds advertised `logit_bias=1` and dropped the bias. The line sits under `#if defined(STRATA_GPU_METAL)`, so the CUDA and HIP INFO bytes are unchanged.
  - `set_logit_bias` is never made to fail, because a failure exits the engine.
  - The gateway never sends logit_bias. Checked in 8.9.
- **D8. Gumbel and `STRATA_SPEC_PROB` are not ported.** If `STRATA_SPEC_GUMBEL` is set, one stderr note says so and the Philox pick is used.
- **D9. Non-finite guard (a deliberate deviation from CUDA).**
  - If `smx` or the temperature-stage sum is not finite, or the sum is not > 0, `tail` returns `list.id[0]`: the first +inf entry, or the argmax when `v*inv_t` overflows.
  - One stderr note prints per process.
  - This changes a pick only where CUDA's pick comes from NaN arithmetic, so parity on finite rows is unchanged.
  - Inputs that reach it: `penalty_repeat ≤ 0` on a seen positive logit, a +inf logit, or a temperature so small that `v*inv_t` overflows (realistic small temperatures such as 1e-4 do not). An all-NaN row returns 0, which is CUDA's sentinel too.
  - It does not fire when nothing is kept (min_p > 1, 3.2): that pick is CUDA's `sel_ids[0]` and involves no NaN.

---

## 5. Host CPU or GPU kernel: the numbers

**Microbenchmark setup:**
- Apple M5 Max at a load average of about 5, with the live engine running.
- `clang++ -O2`, a scratch build.
- V = 248,320 logits drawn from N(0, 2.5), with a peaked head of 30.
- The algorithm of 3.3 plus the FP64 tail, at T = 0.6 and top_p = 0.95.

| case | median µs/row | p90 µs/row |
|---|---|---|
| warm cache, k = 20 | 12.4 | 14.9 |
| warm cache, k = 64 | 22.6 | 27.6 |
| cold (256 MB evicted between runs), k = 20 | 19.2 | 21.3 |
| cold, k = 64 | 30.8 | 35.4 |
| reference: scalar index-tracking argmax over the full row | 457.4 | - |
| copy of one row (memcpy, about 1 MB) | 15.8 | - |

- The cold case is the realistic one, because the GPU writes the rows.
- Penalties add a row copy plus the history count, for about 40-55 µs per row.

| window | budget | host cost (cold, k = 64) | share |
|---|---|---|---|
| solo T=1 | 11.07 ms | 0.019-0.031 ms (≤ 0.055 with penalties) | 0.2-0.5% |
| MTP verify T=2 (default `--spec 2`, as deployed) | about 11-14 ms (estimate: between the T=1 and S=2 windows) | ≤ 0.06 ms (≤ 0.11 with penalties) | ≤ 1% |
| worst case T=8 (`--spec 8`, suffix and lookup-chain windows) | > 11.07 ms | ≤ 0.25 ms (≤ 0.44 with penalties) | ≤ 4% against the T=1 budget, an upper bound; a T=8 window costs more, so the real share is lower |
| batch S=2 | 13.65 ms | 0.06 ms | 0.45% |
| batch S=4 | 20.23 ms | 0.12 ms | 0.6% |
| batch S=8 | 35.28 ms | 0.25 ms | 0.7% |

Per row the host cost stays at or below 55 µs, under the 0.3 ms budget in every case.

**What a GPU top-k would cost instead.** It would save at most about 0.03 ms per row. In exchange, it needs either a second cached dispatch-list variant or extra work in every greedy window. Apple GPUs have no FP64. It would also share `tokout_`/`apv_`/`api_` with the MTP draft head.

**Decision: host sampling.**

---

## 6. Design

### 6.1 `metal/src/engine/host_sampler.h` (new, header-only)

**Constraints:**
- The code is C++17-compatible; the metal build compiles C++20.
- It includes only std headers, plus `<arm_neon.h>` under `__ARM_NEON` with a scalar fallback.
- No Metal and no `strata/` includes.
- `#error` under `__FAST_MATH__` or `__FINITE_MATH_ONLY__` (set by -ffast-math and -ffinite-math-only).
- `-fno-honor-nans` and `-fno-honor-infinities` alone set no macro. With clang 18+ (`__has_warning("-Wnan-infinity-disabled")`), a `static_assert` probe on `__builtin_nanf` / `__builtin_inff`, compiled with that warning as an error, refuses them too.

**Contents** (namespace `strata::metal_engine::hs`):

```cpp
constexpr int kSelMax = 64;
constexpr int32_t kInvalid = -1;   // sample / tail on invalid input (null row, V <= 0, empty list); never a token id
struct Params { int top_k = 20; float top_p = 0.95f, min_p = 0.0f, temperature = 1.0f; int min_keep = 1;
                int penalty_last_n = 0; float penalty_repeat = 1.0f, penalty_freq = 0.0f, penalty_present = 0.0f;
                uint64_t seed = 0; };
uint32_t philox_c0(uint64_t seed, uint64_t counter);
float    philox_uniform(uint64_t seed, uint64_t counter);     // (c0 >> 8) * 2^-24
int      sampled_k(int top_k, int n_vocab);
float    apply_penalty(float logit, int count, const Params& p);
struct List { int n = 0; float v[kSelMax]; int32_t id[kSelMax]; };
void     select(const float* logits, int n_vocab, int k, List& out);        // 3.3: skip a block only if bmax <= thr
// Test-only mutation points (8.1 T10).  Production code instantiates kNone only; each mutation is an
// `if constexpr` branch, so the kNone code is exactly the chain of 3.2.
enum Mut : int { kNone = 0, kTempFirst, kMinPTempered, kMinPFirst, kExclusiveCut, kNoTopK, kNoMinKeep,
                 kCounterShift, kPenaltyTwice };
template <int M = kNone>
int32_t  tail(const List& l, const Params& p, uint64_t counter, bool* nonfinite = nullptr);     // 3.2 + D9
struct Scratch { std::vector<float> row; std::vector<uint16_t> cnt; std::vector<int32_t> touched;
                 void prepare(int n_vocab); };   // sizes row/cnt to V and writes every page once
template <int M = kNone>
int32_t  sample(const float* logits, int n_vocab, const Params& p, uint64_t counter,
                const int32_t* hist, int hist_len, Scratch& s, bool* nonfinite = nullptr);
```

- `sample` returns `kInvalid` for a null row or n_vocab ≤ 0; every other return is an id in [0, n_vocab).
- `cnt` stays all zero between calls; only the touched ids are reset.
- Counts fit in uint16, because the window is at most 4096 entries; it is clamped to 65535 anyway.
- The header does no I/O. `nonfinite` reports D9 to the caller, which prints the note.

### 6.2 The window hook (`metal/src/engine/window_sample.h` and `window_sample.inc`, new)

```cpp
// window_sample.h
#pragma once
#include <cstdint>
#include <string>
namespace strata::kernels { struct SamplerParams; }
namespace strata::metal_engine {
bool sampling_on();                    // STRATA_METAL_SAMPLING=1, read once; off by default
void sampling_off_note();              // D3: one stderr line per process
void window_sample_prepare(void* w);   // allocates and pre-touches the window's Scratch (call when sampling_on())
// Pre: !sp.greedy && sp.temperature > 0; right after a successful solo window_run with head = true;
// 0 <= row < its T (the check copy_logits makes: row < last_T_).  hist_dev: Verifier::hist_d_ (a shim device
// pointer resolved with host_view; row `row` at row*hist_len), nullptr = no history.  Writes the id to *tok.
bool window_sample_row(void* w, int row, const strata::kernels::SamplerParams& sp, uint64_t counter,
                       const int32_t* hist_dev, int hist_len, int32_t* tok, std::string& err);
// Pre as above, right after a successful window_run_batch; the row comes from Window::batch_logits_row, the
// lookup window_copy_logits_batch also uses.  No penalties.  Added by SM4.
bool window_sample_row_batch(void* w, int row, const strata::kernels::SamplerParams& sp, uint64_t counter,
                             int32_t* tok, std::string& err);
}
```

`window_sample.inc` is included by window.cpp right after `#include "window_batch.inc"`, inside `strata::metal_engine`. It holds:
- `sampling_on()`, `sampling_off_note()` and `window_sample_prepare()`, which calls `smp_.prepare(n_vocab_)`.
- The conversion from `SamplerParams` to `hs::Params`. `sp.counter` and `sp.logit_bias` are ignored: the counter is passed explicitly, and a bias is refused (D7).
- `Window::sample_row(int row, bool batch, const hs::Params&, uint64_t counter, const int32_t* hist, int hist_len, int32_t* tok, std::string& err)`:
  - **solo:** `if (row < 0 || row >= last_T_)` fail; otherwise read from `lm_.as<float>() + (size_t) row * n_vocab_`;
  - **batch:** `batch_logits_row(row)`, where nullptr means fail;
  - then `hs::sample` with `smp_`. A negative id (`hs::kInvalid`) fails the row (`err` set, return false), a backstop behind the row checks above.
- The two extern hooks. The solo hook resolves `hist_dev` with `strata::gpu::host_view` and applies D6.
- **Timing:** with `STRATA_METAL_SAMPLE_TIMING=1`, every 256 rows print `strata metal: sampled N rows, mean X us, p99 Y us, max Z us` to stderr. p99 comes from a 1 µs histogram up to 2 ms.
- **Debug dump:** with `STRATA_METAL_SAMPLE_DUMP=<dir>`, each sampled row writes its input logits to `<dir>/<seed>-<counter>.f32` and prints `(seed, counter, id)` to stderr. It is off by default and used to bisect identity failures (8.4).
- The one-time notes for D6, D8 and D9, under the conditions given there.

### 6.3 Solo decode

- `Verifier::init`'s Metal branch calls `window_sample_prepare` after a successful `window_init` when `sampling_on()`. The first sampled row therefore pays no page faults (about 1.5 MB of scratch).
- `Verifier::run` calls `window_run` unchanged. On success it clears `last_batch_`, then overwrites `out[t]` with the host draw under the 3.1 condition (code in 7.7).
- A sampling failure returns false and leaves the batch state alone.
- `Window::run`, `finish`, `encode` and the cache keys are not modified.

### 6.4 MTP speculative decode: why exact match is exact

**Notation:**
- A window starts at position `pos0`. Row 0 is fed the last emitted token, and rows 1..T-1 are fed the drafts `d_1..d_{T-1}`.
- Row t draws `y_t = S(L_t, u_{pos0+t})`.
- The kept prefix is the largest `a` with `d_{i+1} = y_i` for all i < a. The emitted tokens are `y_0..y_a`, and `y_a` is fed back.

**Pathwise exact (the same text as plain decode with the same seed):**
1. For every i ≤ a, row i's input prefix equals the committed text, because the drafts it consumed equal the draws `y_0..y_{i-1}`. Its penalty history is the same prefix (`penalty_rows`, 1.2).
2. Given bitwise T-invariant logits, `L_i` is plain decode's logits at that step (batch spec risk 1).
3. The counter `pos0+i` is plain decode's counter, so `y_i` is the plain-decode token.
4. Rows beyond a are discarded. Philox is stateless, and `a` depends only on `y_0..y_a`. The stop test, `mtp.draft`, `sfx.append` and the lookup chain read only `outv[0..a]` (generate.cpp:12683-12735, window.cpp:1907-1913).
5. The next window redraws position `pos0+a+1` with plain decode's u. That u was used before only by a discarded row, which influenced no kept decision.
6. By induction, the emitted text is the same function of (prompt, seed) as plain decode. The CUDA comment at verify.cpp:2435-2438 makes the same argument.

**Distributionally exact without bitwise invariance.** Each u is consumed by exactly one emitted token. The greedy drafts never depend on future u. So each emitted token is drawn from the target's truncated, tempered distribution given its prefix.

**Why not standard rejection sampling.** With a point-mass drafter, rejection sampling accepts with probability p(d) and uses the same residual distribution, which is exactly what exact match does. Rejection sampling would cost a second uniform per row and would lose same-seed replay across `--mtp` on and off, the very property 8.4 gates on.

**What the tests check.** The identity itself (8.4). A distribution test runs only as a fallback, when T-invariance is broken.

**Cost:** acceptance falls at T = 0.6. It is reported, not gated.

### 6.5 Batch slots

- `run_slot_rows` (Metal) records the window exactly as V1 does. Then each sampled row t is redrawn from that window's row t, with `slot_sp_[last_rows_[t]]` and counter `last_pos_b_[t]`, as CUDA's `sample_rows` does.
- Greedy rows keep the posted argmax.
- On a sampling failure, it returns false and leaves the record alone. The window ran and stays pending until `window_commit_batch`. Clearing `last_batch_` would make `commit_slots` refuse, and the window would then refuse every later window.
- SM4 adds `const float* Window::batch_logits_row(int row) const` (nullptr = no such row) and rewrites W2's `window_copy_logits_batch` as a memcpy from it. The hook and the copy can then never disagree on the row.
- A slot's text equals the solo text for the same seed, given batch-row parity (batch spec risk 1) and no penalties.
- 8 rows cost at most 0.25 ms. A serial loop is enough.

### 6.6 Switch, INFO and logs

- **Switch:** `STRATA_METAL_SAMPLING=1` in the run config's `env` block (server.py:2797-2798).
- **INFO:** one Metal-only line, `INFO logit_bias=0 metal_sampling=<0|1>`, printed inside the block that prints the shared INFO line, right after its printf.
- **stdout:** otherwise unchanged. Every new message goes to stderr and prints once, except the opt-in timing and dump lines.

---

## 7. Changes per file

1. **`metal/src/engine/host_sampler.h`** (new, SM1): as in 6.1.
2. **`metal/tests/host_sampler_test.cpp`** (new, SM1):
   - The existing glob picks it up (metal/CMakeLists.txt:41-47), so there is no CMake edit.
   - Includes: `#include "engine/host_sampler.h"` and `#include "../../include/strata/kernels/sampler.hpp"` (std headers only).
   - Copies `src/kernels/sampler_parity.cpp:137-244` verbatim as one block (`PhiloxRound`, `host_philox_uniform`, `host_gumbel_exp`, `sampled_reference`), with a comment naming the lines and the commit.
   - The test passes the reference only the last `min(penalty_last_n, H)` entries of each history row, because the reference counts over its whole vector.
3. **`metal/src/engine/window_sample.h`** (new, SM2): as in 6.2.
4. **`metal/src/engine/window_sample.inc`** (new):
   - SM2 adds `sampling_on`, `sampling_off_note`, `window_sample_prepare`, the conversion, `Window::sample_row`, the solo hook, the timing, the dump and the notes.
   - SM4 adds `window_sample_row_batch`.
5. **`metal/src/engine/window.cpp`** (SM2). Only these edits:
   - include `window_sample.h`, `host_sampler.h` and `strata/kernels/sampler.hpp`;
   - extend the line `namespace strata::gpu { uint64_t purge_device_allocations(size_t min_bytes); }` (:47) with `void* host_view(const void* device_pointer);`;
   - add `hs::Scratch smp_;` and `bool sample_row(...)` to the public part of `class Window`;
   - add `#include "window_sample.inc"` after `#include "window_batch.inc"`.

   SM4 adds one declaration, `const float* batch_logits_row(int row) const;`, to the public part of `class Window`. Nothing else in window.cpp changes.
6. **`metal/src/engine/window_batch.inc`** (SM4): defines `batch_logits_row` from W2's own row lookup, and writes `window_copy_logits_batch` on top of it.
7. **`src/core/verify.cpp`** (Metal branches only, built on 1f75fbd):
   - **SM3: include.** Add `#include "../../metal/src/engine/window_sample.h"` beside the `window_batch.h` include, inside `#if defined(STRATA_GPU_METAL)`.
   - **SM3: `Verifier::init`.** Anchor: `return strata::metal_engine::window_init(metal_, g, ss, max_t, …`. It becomes:
     ```cpp
     if (!strata::metal_engine::window_init(metal_, g, ss, max_t, ss.qsa_states[ss.qsa_primary()].max_cells, &n_vocab_,
                                            err))
         return false;
     if (strata::metal_engine::sampling_on()) strata::metal_engine::window_sample_prepare(metal_);   // sampling spec 6.3
     return true;
     ```
   - **SM3: `Verifier::run`, Metal branch.** Anchor: `const bool ok = strata::metal_engine::window_run(metal_, T, tokens, pos0, head_sampling_, out, err);`. V1's comment stays above it.
     ```cpp
     if (!strata::metal_engine::window_run(metal_, T, tokens, pos0, head_sampling_, out, err)) return false;
     last_batch_ = false;
     // Metal sampling (METAL_SAMPLING_SPEC.md 3.1): a sampled request's rows are drawn again on the host from this
     // window's logits, row t at Philox(seed, pos0 + t); greedy rows keep the GPU argmax.  A failure returns false
     // and leaves the batch state alone.
     if (head_sampling_ && !sampling_.greedy && sampling_.temperature > 0.0f) {
         if (!strata::metal_engine::sampling_on()) {
             strata::metal_engine::sampling_off_note();
         } else {
             for (int t = 0; t < T; ++t)
                 if (!strata::metal_engine::window_sample_row(metal_, t, sampling_, (uint64_t) pos0 + (uint64_t) t,
                                                              hist_d_, hist_len_, &out[t], err))
                     return false;
         }
     }
     return true;
     ```
   - **SM4: `run_slot_rows`, Metal branch.** Keep V1's record. After the line `for (int t = 0; t < S; ++t) { last_rows_[t] = rows[t]; last_pos_b_[t] = pos[t]; last_tokens_[t] = tokens[t]; }` and before `++windows;`, add:
     ```cpp
     // Metal sampling (METAL_SAMPLING_SPEC.md 6.5), as CUDA's sample_rows: slot_sp_[last_rows_[t]], counter
     // last_pos_b_[t], no penalties.  The record above stays on a failure: the batch window ran and is pending.
     for (int t = 0; t < S; ++t) {
         const strata::kernels::SamplerParams& sp = slot_sp_[(size_t) last_rows_[t]];
         if (sp.greedy || sp.temperature <= 0.0f) continue;
         if (!strata::metal_engine::sampling_on()) { strata::metal_engine::sampling_off_note(); break; }
         if (!strata::metal_engine::window_sample_row_batch(metal_, t, sp, (uint64_t) last_pos_b_[t], &out[t], err))
             return false;
     }
     ```
   - **SM4: comments.** Rewrite the two real comments:
     - in `init_slots`, `// set_slot_sampling indexes it; Metal windows (solo and batch) are greedy` becomes `// set_slot_sampling indexes it; Metal batch rows sample per slot on the host, without penalties (METAL_SAMPLING_SPEC.md)`;
     - above `run_slot_rows`, `picks greedily (no CPU pool: …)` becomes `picks greedily; a sampled slot's row is drawn again on the host below (no CPU pool: …)`.
   - The CUDA paths and `verify.hpp` stay byte-for-byte as they are.
8. **`src/program/generate.cpp`** (SM5):
   - In G1's Metal include block (beside `#include "../../metal/src/engine/window_batch.h"`), add `#include "../../metal/src/engine/window_sample.h"`.
   - Inside the block that prints the shared INFO line, right after `std::printf("INFO logit_bias=1 context=%lld …", …);`, add:
     ```cpp
     #if defined(STRATA_GPU_METAL)
         std::printf("INFO logit_bias=0 metal_sampling=%d\n", strata::metal_engine::sampling_on() ? 1 : 0);   // D7
     #endif
     ```
9. **`metal/tools/sampling_e2e.py`** (new, SM6): section 8.
10. **Docs** (SM7): see step SM7.

---

## 8. Tests

**Statistics everywhere.** Every chi-square tail, in C++ and in Python, uses the regularized upper incomplete gamma Q(df/2, x/2): a series plus a continued fraction, with `lgamma`. Wilson–Hilferty is never used; at df 1-3 it is off by 5-9%. Critical values come from that tail, by bisection.

### 8.1 `host_sampler_test` (CPU only, no weights)

- **Budget:** the default run finishes in under 60 s (estimates: T1 < 1 s, T2 ~1 s, T3 ~15 s, T4 ~4 s, T5-T8 ~4 s, T9 ~15 s, T10 ~8 s).
- `--full` runs the whole T3 grid in about 15 minutes, CPU only, under a 30-minute deadline.

- **T1. Philox.**
  - The five goldens of 3.4.
  - 10^6 random (seed, counter) pairs, including carries across 2^32, match the verbatim `host_philox_uniform`.
  - A serial-pair test: (u_c, u_{c+1}) for c in 0..2^20-1 at two seeds, binned 64×64. Overlapping pairs share a draw, so their plain 64×64 chi-square does not follow χ²(4095). The test uses Good's statistic ψ²₂ − ψ²₁ (circular), which is χ² with 64² − 64 = 4032 df, plus the non-overlapping pairs (u_2j, u_2j+1) as a plain χ² with 4095 df. Both must give p ≥ 1e-4. (Amended in SM1's review.)
- **T2. Selection.** `select` must equal a brute-force sort by (-v, id) over eligible entries, padded with (-inf, 0).
  - 10^4 rows, V in {16, 64, 1000, 4113}, values quantized to {-1, 0, 0.25, 1, 2}.
  - The rows include NaN, -inf, ±0.0 ties, rows with fewer than k eligible entries, and all-(-inf) rows.
  - Planted cases:
    - a NaN in the same 16-float block as the row's maximum, in the first block (list not yet full) and in a late block (list full);
    - a NaN plus a top-k value in the scalar tail at V = 1000 (an 8-element tail).
- **T3. Parity with the verbatim reference.** Finite logits only, and zero mismatches in every mode.
  - **Grid:** top_k {1, 2, 20, 64, 0, 100}; top_p {1, 0.95, 0.5}; min_p {0, 0.05, 0.3}; T {0.3, 0.6, 1, 2.5}; min_keep {1, 3}; counters {0, 999, 0xFFFFFFFE..+3}; seed {1, 2^64-1}.
  - **Logits:** N(0, 2.5) with a peaked head, and the same quantized to 0.25 to force ties.
  - **Penalties:** repeat 1.3, freq 0.4, present 0.7; last_n 64 and 256; histories with repeats and -1 padding.
  - **Default run:**
    - the full grid at V in {64, 1000, 4096} without penalties;
    - 200 fixed-seed grid points per logits kind at V = 248,320 (case i takes kind i % 2, so exactly 200 each);
    - 300 fixed-seed penalty points at V ≤ 4096.
  - **`--full`:** the whole Cartesian grid at every V, penalties included.
- **T4. Goodness of fit against an independent target.**
  - V = 1000, N = 200,000 draws per config, seed fixed, counters 0..N-1.
  - The target is computed in double from the definition: `std::sort` by (-v, id), truncate, softmax. (`long double` is the same type as `double` on arm64 macOS, so it adds nothing.)
  - Bins with expected count under 5 are merged. Pass: p ≥ 1e-4.
  - **Before drawing, the test asserts three things about each fixture:**
    - (i) every stage the config lists binds. Binding is defined per stage: top_k binds when widening the list to 64 changes the kept set (the list is always cut, so only that test means something); top_p and min_p bind when they cut the list at their place in the chain (top_p: fewer than k survive it; min_p: fewer than top_p's survivors survive it). It does not mean that removing the stage changes the result: in C5, min_p alone also keeps 4. (Amended in SM1's review.)
    - (ii) margins: no cumulative sum lies within 1e-9 of top_p, and no logit within 1e-6 of the min_p threshold;
    - (iii) power: for each order mutant (M1 temperature before top_p, M2 min_p on tempered logits, M3 min_p before top_p), λ = N·Σ(p'−p)²/p is at least 10× that config's critical value on at least one config.

  | config | parameters | logits | must bind |
  |---|---|---|---|
  | C1 | T 0.6, top_p 0.95, k 20 | N(0, 2.5), +4 on 30 head ids | top_k, top_p |
  | C2 | T 1, top_p 1, k 64 | N(0, 2.5) | (the draw only) |
  | C3 | T 0.3, top_p 0.5, k 20, min_p 0.05 | N(0, 2.5), +4 on 30 head ids | top_k, top_p |
  | C4 | T 2.5, top_p 0.95, k 64 | N(0, 1) | top_p |
  | C5 | T 0.6, top_p 0.85, k 64, min_p 0.2 | k list = ln p for p = [0.40, 0.20, 0.12, 0.09, 0.07] + 59 entries of 0.12/59; the other 936 ids at ln(0.12/59) − 3 | top_p (64 → 5: cum 0.81, then 0.88) and min_p (5 → 4: threshold ln 0.08). The correct chain keeps 4 ids; M1 and M3 keep 3; M2 keeps 2 |
- **T5. Exact truncation.**
  - Across the T4 draws, zero draws fall outside the kept set.
  - k = 1: every draw is the argmax.
  - top_p 1e-6 with min_keep 1: every draw is the top-1.
  - top_p 1e-6 with min_keep 3: only the top 3 are drawn, and each of them appears.
  - Exact boundary: V = 64, ids 7, 9, 20 and 41 at 0.0, all others at −30, k = 4, top_p 0.5. Probabilities are exactly 0.25 each and cum reaches exactly 0.5, so only ids 7 and 9 are drawn, each about half the time.
- **T6. Seed reproducibility.**
  - The same (seed, counter) gives the same id across calls, `Scratch` instances and shuffled row order.
  - Seeds that differ from a base seed in bit 0, 31, 32 or 63 are compared on a flat 64-token distribution over 1000 counters. They must agree on at most 30 draws (expected 15.6). Concurrent steady_clock seeds differ in their low bits, so bit 0 matters most.
- **T7. Penalty and non-finite edge cases.**
  - Ids at 0 and V-1 are counted; ids ≥ V and negative ids are ignored.
  - `penalty_last_n` > hist_len uses the tail.
  - Neutral settings are bitwise equal to no history.
  - A negative `penalty_repeat` is finite and must equal the reference.
  - D9 cases return `list.id[0]` and set `nonfinite`: a +inf logit; `penalty_repeat 0` on a seen positive logit; T = 1e-38 and 1e-45 on N(0, 2.5) logits.
  - An all-NaN row returns 0.
  - min_p > 1 (1.5, 2, inf) keeps nothing: `list.id[0]` is returned and `nonfinite` stays false.
  - A null row, n_vocab 0 or negative, and an empty list return `kInvalid` (-1).
- **T8. Toy speculative loop.**
  - Setup: a vocabulary of 32, a deterministic logits function of the last 2 tokens, and a deterministic greedy drafter that is right about 60% of the time.
  - Plain decode is compared with T = 3 windows using the acceptance rule copied from generate.cpp:12683.
  - Pass: all 10^4 seeds × 64 tokens are identical, also with an always-wrong drafter.
- **T9. Timing.**
  - V = 248,320, with 256 MB evicted between iterations, 100 iterations per case.
  - Cases: k = 20 and 64; no penalties, and penalties with 64- and 4096-entry histories.
  - Pass: median and p99 < 0.3 ms per row. The numbers are printed.
- **T10. Mutation harness.**
  - hs is instantiated with each mutant: M1 `kTempFirst`, M2 `kMinPTempered`, M3 `kMinPFirst`, M4 `kExclusiveCut` (cum > top_p), M5 `kNoTopK`, M6 `kNoMinKeep`, M7 `kCounterShift` (counter + 1), M8 `kPenaltyTwice`. A ninth mutant, M9, lives in T8's toy loop: every row of a window draws at `pos0`.
  - Each mutant must fail at least one of T3, T4 (on its most sensitive config), T5, T6 or T8. Checks stop early on the first failure, and the test prints which check caught each mutant.
  - A mutant that passes every check fails the test.

### 8.2 Greedy unchanged (real weights; SM3 gate)

Build A is the integrated batch base. Build B is A plus SM1-SM3.

- **Same tokens.** Three prompts × 512 tokens must be token-identical between A and B:
  - for temperature absent, `temperature=0`, and `temperature=0` with top_p/top_k/penalty keys (D1);
  - with the switch off and with it on.
- **Default path:** with the switch off, `temperature=0.6` requests are token-identical to A, and the D3 note prints once on stderr.
- **Speed:** tok/s within ±2% (median of 3 runs, alternating A and B).
- **Argmax test:** `sample_parity` passes.

### 8.3 The host read path (exact, needs no T-invariance)

- With the switch on, T 0.6 and top_k 1, output must be token-identical to greedy over 3 prompts × 512 tokens in:
  - solo T = 1 (server B of 8.4);
  - MTP plus suffix drafts as deployed (server A);
  - 4 batch slots, including a window that mixes greedy and sampled slots (SM4).
- **Why this is exact:** the host's top-1 and the GPU argmax read the same row with the same tie rule (lowest id, NaN skipped). So a wrong row, a wrong stride, a stale buffer or a wrong batch row-to-slot mapping shows up as a token difference.

### 8.4 MTP identity (switch on; the gate)

- **Servers:**
  - A, as deployed: `--mtp`, `--spec 2`, suffix drafts;
  - B: no `--mtp`, `--suffix-draft 0`, `--lookup-chain 0`, so T = 1.
- **Precondition:** greedy A and B are token-identical on the 3 prompts × 512 tokens of 8.2 (T-invariance, batch spec risk 1). If they are not, that is a batch-spec risk-1 bug: report it, skip the identity gate, and run 8.4b.
- **Gate (daytime). Identity is required:**
  - 400/400 seeds × 24 tokens at P_dep, and 100/100 at P_agent;
  - with penalties (presence 1.5, frequency 0.5, repeat 1.1, T 1.0: the rescue's shape), 50/50 seeds × 64 tokens at `penalty_last_n` 64 and 50/50 at 4096. This catches a wrong history row, for example every row reading row 0's history, or an off-by-one in `row*hist_len`.
- **A mismatch is a bug to bisect.** Find the first differing position and rerun that seed on both servers with `STRATA_METAL_SAMPLE_DUMP`:
  - equal input rows mean a sampler, counter or history bug;
  - different rows mean T-invariance broke at that row.
- **Reported, not gated:** acceptance and tok/s at P_dep against T 0.
- **8.4b, the fallback distribution test** (only when the precondition fails):
  - A and B use disjoint seed ranges, so the samples are independent.
  - N comes from a power simulation over the dumped per-position distributions: at least 0.95 power at a stated minimum detectable effect (MDE).
  - Per-position two-sample chi-square, bins with expected count ≥ 5 (the rest merged), Bonferroni α = 0.001 / positions, exact tails.
  - A permutation test with B = 10^4 label swaps, p = (1+b)/(1+B).
  - A negative control whose effect size, computed from the dumped rows, is at least 2× the MDE (for example B at P_dep against B at top_k 2). It must be rejected.
- **Night run** (only with the user's OK): 2000 seeds × 128 tokens of identity.

### 8.5 Batch rows (SM4 gate)

- Four concurrent sampled slots (P_dep, distinct seeds, no penalties). Each slot's tokens must equal the same request sent alone to a `--batch 0` server.
- This is required whenever W2's greedy batch parity holds. A mismatch is bisected as in 8.4.
- Greedy slots stay unchanged against W2's batch_e2e results.
- A window that mixes greedy and sampled slots works (8.3 covers it exactly at top_k 1).

### 8.6 Sampled answers are varied and sane (switch on; at P_agent and at P_dep)

- 16 seeds × 3 prompts: a Python coding task, an arithmetic word problem with a known answer, and a short explanation.
- **Varied:** at least 12 of 16 outputs per prompt are distinct. The same seed gives identical text, and different seeds differ.
- **Sane:**
  - `ast.parse` of the code block succeeds in ≥ 14/16 (parse only, never executed);
  - the correct number appears in ≥ 12/16;
  - no 4-gram is repeated more than 8 times;
  - finish is `stop` in ≥ 12/16.
- **Penalties:** presence_penalty 1.5 raises the mean distinct-token ratio against presence 0 on the same seeds. This is a direction check; T3 covers the arithmetic.

### 8.7 Overhead

- **Measured on identical tokens.** Switch on against switch off at T 0.6, top_k 1 (the same text, 8.3):
  - server B: tok/s within 3%;
  - server A: ms per window within 3%.
- **Per-row host time** from `STRATA_METAL_SAMPLE_TIMING`, at P_dep (k 20), at k 64, and at S = 8: the p99 must be < 0.3 ms per row. The maximum is reported but not gated.
- Scratch is pre-touched at `Verifier::init` (6.3).
- **Reported for Q1:** tok/s and acceptance at P_dep against T 0.

### 8.8 CUDA/HIP unchanged

- For `src/core/verify.cpp` and `src/program/generate.cpp`, `diff <(git show BASE:$f | unifdef -USTRATA_GPU_METAL -U__APPLE__) <(unifdef -USTRATA_GPU_METAL -U__APPLE__ $f)` must print nothing.
- `git diff --stat BASE -- include src/kernels serve` must be empty.
- A PC build of CUDA and HIP is owed before any upstream pull request (Q4).

### 8.9 logit_bias (D7)

- On the Metal server, `engine.info` shows `logit_bias` 0 and `metal_sampling` as set.
- A request with a non-empty `logit_bias` gets the existing refusal (`logit_bias: this engine does not support token biases; …`), and the engine keeps running.
- This is checked in sampling_e2e.py, because `serve/` stays unchanged.

### 8.10 How the runs are made (`metal/tools/sampling_e2e.py`)

- It sits beside `batch_e2e.py` and reuses its server start, free-port pick, memory check and conversation-cache discipline.
- It never touches the live LocalLane ports or the live engine.
- The daytime parts (8.2-8.7, 8.9) run in at most two runs of `--deadline 1800` each.
- Night parts (`--night`) need the user's OK.
- Statistics are pure Python. Results are printed and saved as JSON beside batch_e2e's.

---

## 9. Risks

1. **Bitwise T-invariance** (batch spec risk 1). Identity is the gate, conditional on the greedy precondition. The distribution fallback covers the case where invariance is broken.
2. **Adversarial logits.** Ascending order defeats the block filter, at about 10 ms worst case. The timing log reports p99 and the maximum. Mitigation: seed `thr` with the k-th largest of the block maxima.
3. **Lower MTP acceptance at T > 0** means lower tok/s for sampled traffic. It is reported and feeds Q1.
4. **Deployment change.**
   - With the switch on, every gateway request samples at P_dep. Quality may improve, for example because the loop rescue starts to work, but speed drops.
   - Under `--batch`, only half the rescue works: its presence penalty reaches only the BGEN's first token (D5).
   - The switch stays off until Q1 is decided.
5. **Last-ulp differences from the CUDA kernel** (3.5). Rare boundary picks can differ, which is acceptable.
6. **A Philox transcription error** would show only against the PC build. The goldens are pinned, an independent transcription reproduced them, and T1 adds a serial-pair test (Q4).
7. **Wrong or unreadable history.** The 8.4 penalty identity catches a wrong row. An unreadable one prints the D6 note.
8. **Threads and memory.** One verifier thread per window; scratch of 1 MB plus 0.5 MB, pre-touched.
9. **Visibility of the rows.** The rows are shared storage, read after the window's `waitUntilCompleted`. The draft head writes `mlm_`, so `lm_` survives until the next target window. The batch hook shares `window_copy_logits_batch`'s lookup.
10. **Non-finite inputs** from unvalidated client fields. D9 returns the top entry. Q6 would refuse such inputs at the server.
11. **Fixed seeds.** The counter is the absolute position, so a fixed `sampling.seed` or shared Chat-settings seed makes identical prompts (fan-out, retries) give identical text. Both must stay unset for samples to vary.

---

## 10. Open questions

- **Q1. Turn sampling on for LocalLane traffic?**
  - The gateway's requests become P_dep.
  - Measure a night replay (work and edits scores), tok/s and MTP acceptance at P_dep, with the switch on against off, and with no seed in either the config or the shared Chat settings.
  - Recommendation: off until the replay shows no loss.
  - Under `--batch`, the rescue's penalty applies only to the first token (Q7).
- **Q2. Penalized greedy, as on CUDA (D1)?** It would change temperature 0 output, so it stays out of scope unless asked for.
- **Q3. Host logit_bias.** Adding the bias before `select` is trivial. INFO could then report `logit_bias=1` when not batching.
- **Q4. PC confirmation.** Run the five goldens and a few `sampled_reference` cases on the PC build. Build CUDA and HIP before any upstream pull request.
- **Q5. Sampled or coupled drafts on Metal** (phase 2), to win back acceptance at T > 0.
- **Q6. Server input limits, for both backends** (a separate serve/ change). Refuse a request's `repetition_penalty ≤ 0`, as the config block already does, and consider a temperature floor. This would remove D9's inputs at the source.
- **Q7. Penalties on batch rows, or route rescue retries solo.** Either would make the rescue fully effective under `--batch`, and batch text would equal solo text for penalized requests.

---

## 11. Steps

| id | title | depends on |
|---|---|---|
| SM0 | Commit this spec | - |
| SM1 | host_sampler.h and its CPU test | - (can start now) |
| SM2 | Window hook, switch, prepare, timing, dump | SM1, W2 |
| SM3 | Solo and MTP sampling in Verifier::init/run | SM2, V1 |
| SM4 | Batch-row sampling | SM3, V1, W2 |
| SM5 | INFO logit_bias=0 metal_sampling | SM2, G1 |
| SM6 | sampling_e2e.py and the real-weight runs | SM3, SM4, SM5, P1 |
| SM7 | Docs | SM6 |

- Ids without the SM prefix are steps of METAL_BATCH_SPEC.md section 6.
- V1 means V1 as committed on mb-core (1f75fbd).
- SM2 needs nothing from W2 for the solo hook. It waits only so that W1/W2 own window.cpp first.

---

## 12. Review log

The review raised 26 issues. Each was checked against the code: mb-core `1f75fbd`, S0 `562b2cb`, mb-driver `9710a35`, `serve/`, `metal/CMakeLists.txt` and `src/kernels/`. Every one was valid in substance. None was rejected outright, and four were rejected in part.

| # | issue | verdict | what changed |
|---|---|---|---|
| 1 | SM3 cleared `last_batch_` before window_run | Accepted. 1f75fbd verify.cpp:2244-2246 clears it only when the window ran. | SM3 code (7.7) built on V1 as committed: return false on a failed window, clear `last_batch_` after success, then sample; a sampling failure leaves the batch state alone. |
| 2 | SM4 written against the batch spec, not V1 as built | Accepted except one point. (a) The notice is already gone. (b) The real comment strings are quoted. (c) Sampling now runs after the record and reads `last_rows_`/`last_pos_b_`, as `sample_rows` does. **Rejected: clearing `last_batch_` on a sampling failure.** The batch window ran and stays pending until `window_commit_batch` (window_batch.h:113, :121-122, :130). Clearing the flag would make `commit_slots` refuse, and the window would then refuse every later window. The record stays accurate, and the caller treats any failure as fatal anyway (generate.cpp:10021-10024, :10324, :11648). | 6.5, 7.7 SM4 code, SM4 done_when. |
| 3 | Incomplete verbatim copy list; include path; last_n; finite only | Accepted. `sampled_reference` calls `host_gumbel_exp` (:162-170). Test targets see only metal/src and ggml. `sampler.hpp` pulls only std headers. | Copy :137-244 contiguous; relative include of sampler.hpp (chosen over mirroring the struct); the reference gets the last min(penalty_last_n, H) entries; T3 finite only; NaN/-inf go to T2. |
| 4, 19 | T3 grid over the 60 s budget | Accepted, merged. | Default run: the full grid at V ≤ 4096 without penalties, 200 fixed-seed points per logits kind at V = 248,320, 300 penalty points. `--full` runs the whole grid (~15 min). Zero mismatches in both. Subsampling was chosen over splitting the reference, to keep the reference verbatim. |
| 5 | The D3 note had no trigger | Accepted. | `sampling_off_note()` is called from the Metal branches of `run` and `run_slot_rows` when the switch is off. |
| 6, 25 | The D6 note would fire on normal traffic | Accepted, merged. **#6's premise corrected:** the server sends `penalty_last_n=64` only together with a non-neutral penalty (server.py:1155-1162), and the engine default is 0 (generate.cpp:10655). #25's reading (a null `hist_d_` is the normal case) is the accurate one. | The note prints only for non-neutral penalties with `penalty_last_n > 0` and a null or unresolvable history; once per process, because the cause is a process-level fault. |
| 7 | The cost table's MTP row said T=3 | Accepted. Default `--spec 2` (generate.cpp:561-565), local config `--spec 2`; T ≤ S (:9681, :12580-12606). | MTP row relabelled T=2; T=8 worst-case row added (≤ 0.44 ms with penalties). |
| 8 | Wrong line citations | Accepted. Verified 575-576, 42-64 and 12719; window.cpp is +2 from 2605. | Corrected. Edits are anchored on quoted code strings; numbers are hints at named commits. |
| 9 | token_chain is a vacuous gate | Accepted. It links only mtl_rt and never compiles window.cpp. | Dropped from SM2 and 8.2. SM2 uses a real-weight greedy smoke; SM3 uses 8.2. |
| 10 | SM7's "superseded" list was wrong | Accepted, refined. :640 and :944 stay. :996's stated reason ("because verification is greedy") becomes exact match, citing 6.4. | SM7. |
| 11, 15 | 8.4 can add no evidence; weak negative control | Accepted, merged. | 8.4 rebuilt: identity is the gate under the greedy precondition, and mismatches are bisected with a dump. 8.4b fallback: disjoint seeds, a power simulation, 10^4 permutations with p = (1+b)/(1+B), exact tails, an effect-sized negative control. SM3 now gates 50/50. |
| 12 | Bare include of window_sample.h from verify.cpp | Accepted. strata_metal_host's include dirs exclude metal/src/engine. | Relative include, as for window_batch.h (verify.cpp and generate.cpp). |
| 13 | D7 changes the default path unannounced | Accepted in part. Stated as a deliberate fail-closed exception to AGENTS.md:30, Metal-only. **Not done as written:** a serve/ test. `serve/` stays unchanged (8.8), so the check lives in sampling_e2e.py (8.9). | D7, 0.7, 8.9, SM5. |
| 14, 21 | The NEON block filter loses candidates next to a NaN | Accepted, merged. vmaxq/vmaxvq propagate NaN. | 3.3/6.1 specify the skip test `bmax <= thr`. T2 plants a NaN with the max in one block (list empty and full) and in the V%16 tail. |
| 16 | T4 cannot show it fails | Accepted. | T4 fixtures specified, with C5 designed so that order changes the kept set (checked by hand: correct 4, M1/M3 3, M2 2). Binding, margin and power (λ ≥ 10× critical) assertions. T5 exact-tie boundary for M4. T10 mutation harness (M1-M9). `long double` note. |
| 17 | Two end-to-end paths untested | Accepted. | 8.3: top_k 1 must equal greedy in solo, MTP and batch (exact). 8.4: penalty identity at last_n 64 and 4096. |
| 18 | +inf or tiny T picks the least likely token | Accepted as D9. Point 4 (server refusal) is out of scope here, because `serve/` is unchanged; it moved to Q6. | 3.2, 3.5, D9, T7 cases, Risk 10, Q6. |
| 20 | T6 seed check too weak | Accepted. | Agreement ≤ 30/1000 for seeds differing in bit 0/31/32/63; serial-pair test in T1. |
| 22 | Tests do not use the deployed parameters; fixed seed | Accepted, and extended: the shared Chat settings (POST /settings, server.py:4079) also carry a seed. 1.5's claim that defaults come only from the run config was wrong and is fixed. | P_dep defined; used in 8.4-8.7 and Q1. Seed warning in Risk 11, Q1 and SM7. |
| 23 | Overhead gates compare different texts and gate on the max | Accepted. | 8.7 measures on identical text (top_k 1). Scratch is pre-touched via `window_sample_prepare` in `Verifier::init`. Gate on p99; report the max. |
| 24 | Wilson–Hilferty is inaccurate at low df | Accepted. | The regularized incomplete gamma everywhere (C++ and Python). |
| 26 | Risk 4 overstates the rescue under --batch | Accepted. | Risk 4, D5, Q1, Q7, SM7 docs. |

**Other corrections found while verifying:**
- A batch failure is fatal to the engine (generate.cpp:10324, :11648).
- The draft head writes `mlm_`, not `lm_` (window.cpp:1547, :1843-1849).
- The local run config has no `sampling` block and passes `--spec 2 --mtp`.
- The engine clamps only min_p and penalty_last_n.

### SM1 implementation review

Six issues, each checked against `host_sampler.h` and `host_sampler_test.cpp` on mb-sm1 (ebbce34). All valid; fixed in the SM1 review commit.

| # | issue | verdict | what changed |
|---|---|---|---|
| R1 | T3's V = 248,320 section drew its logits kind at random (224 gauss / 176 quantized), not 200 per kind | Valid. | Case i takes kind i % 2 (exactly 200 each). Every T3 section prints its gauss/quantized split. The 300 penalty points keep a random split (156/144); 8.1 asks for no per-kind count there. |
| R2 | The IEEE guard caught only -ffast-math | Valid. -ffinite-math-only sets `__FINITE_MATH_ONLY__` 1; -fno-honor-nans and -fno-honor-infinities alone set no macro. | `#error` also under `__FINITE_MATH_ONLY__`; a clang 18+ `static_assert` probe with `-Wnan-infinity-disabled` as an error refuses the other two (checked: all four flags fail to compile, the default flags and `-std=c++17 -Wall -Wextra -pedantic` compile cleanly). 6.1, 3.5. |
| R3 | D9 fired falsely for min_p > 1 (n_keep 0, sum 0) | Valid. The pick (`list.id[0]`) already matched the kernel's `sel_ids[0]`; only the flag was wrong. | `tail` returns `list.id[0]` when n_keep == 0, before the D9 check. T7 case for min_p 1.5, 2 and inf. 3.2, D9. |
| R4 | A null row returned token 0, indistinguishable from a draw | Valid. | `hs::kInvalid` (-1) for a null row, n_vocab ≤ 0 and an empty list; `Window::sample_row` fails the row on a negative id (6.2, SM2). T7 case. |
| R5 | Two places where 8.1 was wrong and the test followed the math | Valid. (a) Overlapping pairs: a plain 64×64 chi-square is not χ²(4095). (b) C5 cannot "bind top_p" if binding means that removing the stage changes the result. | 8.1 T1 names Good's statistic (df 4032) plus the non-overlapping χ²(4095); 8.1 T4 defines binding per stage, and the C5 row gives the cuts. |
| R6 | `kGrid`'s comment said 10,368 | Valid. kGrid = 5,184. | Comment: 5,184 grid points, 10,368 cases per V with both kinds. |

## Steps

- **SM0** Commit the revised Metal sampling spec (files: /Users/tenev/Projects/Github.Trustos/Strata/docs/METAL_SAMPLING_SPEC.md; after: -). Done when: docs/METAL_SAMPLING_SPEC.md is committed on metal-batch with this text, Review log included. No other file changes in that commit; the edits to METAL_BATCH_SPEC.md land with SM7.
- **SM1** Host sampler header and its CPU-only test (with mutation harness) (files: /Users/tenev/Projects/Github.Trustos/Strata/metal/src/engine/host_sampler.h, /Users/tenev/Projects/Github.Trustos/Strata/metal/tests/host_sampler_test.cpp; after: -). Done when: host_sampler.h: includes only std headers (plus arm_neon under __ARM_NEON with a scalar fallback); #error under __FAST_MATH__ or __FINITE_MATH_ONLY__, plus the clang -Wnan-infinity-disabled probe; select skips a 16-float block only when bmax <= thr, so NaN blocks are scanned; the D9 guard returns list.id[0] and sets nonfinite; Scratch::prepare exists; the test-only mutation template parameter is present, and production instantiates kNone only. host_sampler_test: builds from the existing tests glob with no CMake edit; includes sampler.hpp by relative path; copies sampler_parity.cpp:137-244 verbatim as one block with a source comment. The default run exits 0 in under 60 s and prints every statistic, with all chi-square tails from the regularized incomplete gamma. T1: 5 goldens, 1e6 pairs, serial-pair p >= 1e-4 (Good's overlapping statistic, df 4032, and a non-overlapping chi2, df 4095). T2: brute-force match, including NaN with the row max in one block (list empty and list full) and NaN in the V%16 tail. T3: zero mismatches (full grid at V<=4096 without penalties, 200 fixed-seed points per logits kind at V=248320, 300 penalty points; the reference gets the last min(penalty_last_n,H) history entries; finite logits only). T4: p >= 1e-4 on C1-C5, after the binding (defined per stage, 8.1 T4), margin and power (lambda >= 10x critical per order mutant) assertions. T5: including the exact 4-way tie boundary (only ids 7 and 9 drawn) and min_keep 3. T6: <= 30/1000 agreements for seeds differing in bit 0/31/32/63. T7: including +inf, repeat 0, negative repeat, T=1e-38 and 1e-45, an all-NaN row, min_p > 1 (list.id[0], no D9), invalid input (kInvalid). T8: identity for 1e4 seeds with the 60% and always-wrong drafters. T9: median and p99 < 0.3 ms/row at V=248320, k=20/64, with no history and with 64/4096-entry histories. T10: mutants M1-M9 each caught, and the catching check printed. host_sampler_test --full (the whole T3 grid) passes once under a 30-minute deadline.
- **SM2** Window hook: window_sample.h/.inc, switch, prepare, timing, dump, window.cpp includes (files: /Users/tenev/Projects/Github.Trustos/Strata/metal/src/engine/window_sample.h, /Users/tenev/Projects/Github.Trustos/Strata/metal/src/engine/window_sample.inc, /Users/tenev/Projects/Github.Trustos/Strata/metal/src/engine/window.cpp; after: SM1, W2). Done when: strata builds on the Mac. The window.cpp diff is limited to: the three includes; host_view added to the strata::gpu declaration line (anchor: purge_device_allocations); hs::Scratch smp_ and bool sample_row(...) in the public part of class Window; #include "window_sample.inc" after #include "window_batch.inc". No change to run/finish/encode/cache keys/buffers. window_sample.h declares sampling_on, sampling_off_note, window_sample_prepare and window_sample_row. window_sample.inc implements them: the solo row check row < last_T_ over lm_; a negative hs::sample id (hs::kInvalid) fails the row; STRATA_METAL_SAMPLE_TIMING (mean, p99, max); STRATA_METAL_SAMPLE_DUMP; the D6/D8/D9 notes under their stated conditions. host_sampler_test and sample_parity pass. Real-weight smoke, on its own free port with the memory check and never on the live LocalLane ports: 3 prompts x 128 tokens at temperature 0 are token-identical to the base build with STRATA_METAL_SAMPLING unset and =1. No token_chain claim.
- **SM3** Solo and MTP sampling in Verifier::init/run (Metal branches, on V1 as built) (files: /Users/tenev/Projects/Github.Trustos/Strata/src/core/verify.cpp; after: SM2, V1). Done when: Built on mb-core 1f75fbd. verify.cpp includes ../../metal/src/engine/window_sample.h inside #if defined(STRATA_GPU_METAL). The Metal branch of Verifier::init calls window_sample_prepare after a successful window_init when sampling_on(). The Metal branch of Verifier::run: returns false on a failed window_run without touching last_batch_; clears last_batch_ only after success; draws every row with window_sample_row (counter pos0+t, hist_d_/hist_len_) when head_sampling_ && !greedy && temperature > 0 && sampling_on(); calls sampling_off_note() when the switch is off; on a sampling failure returns false without touching batch state. Real-weight daytime checks (free port, memory check, --deadline 1800, never the live LocalLane ports): 8.2 greedy unchanged, i.e. 3 prompts x 512 tokens for temperature absent, 0, and 0 with penalty keys, with the switch off and on, tok/s +/-2%; with the switch off, temperature 0.6 is identical to the base and the D3 note prints once. 8.3: top_k=1 at T 0.6 is token-identical to greedy in solo T=1 and in MTP+suffix as deployed. 8.4: the greedy MTP-vs-no-MTP precondition holds, then 50/50 seeds x 24 tokens are identical at P_dep, and 50/50 x 64 tokens with penalties (presence 1.5, frequency 0.5, repeat 1.1, T 1.0) at penalty_last_n 64 and at 4096; any mismatch is bisected with STRATA_METAL_SAMPLE_DUMP. The unifdef -USTRATA_GPU_METAL -U__APPLE__ diff of verify.cpp against the base prints nothing.
- **SM4** Per-slot sampling for Metal batch rows (on V1 as built) (files: /Users/tenev/Projects/Github.Trustos/Strata/metal/src/engine/window_sample.inc, /Users/tenev/Projects/Github.Trustos/Strata/metal/src/engine/window.cpp, /Users/tenev/Projects/Github.Trustos/Strata/metal/src/engine/window_batch.inc, /Users/tenev/Projects/Github.Trustos/Strata/src/core/verify.cpp; after: SM3, V1, W2). Done when: Window::batch_logits_row is declared in class Window and defined in window_batch.inc from W2's row lookup. window_copy_logits_batch is a memcpy from it, and window_sample_row_batch reads through it. In the Metal branch of run_slot_rows, sampling runs after last_batch_/last_t_/nf_mask_/last_rows_/last_pos_b_/last_tokens_ are recorded; it reads slot_sp_[last_rows_[t]] and counter last_pos_b_[t], applies no penalties, and calls sampling_off_note() when the switch is off. On a failure it returns false and leaves the record as it is. No notice-removal step. The real comments are rewritten: init_slots' 'Metal windows (solo and batch) are greedy' and run_slot_rows' 'picks greedily'. Checks: 4 batch slots at T 0.6, top_k 1, including a mixed greedy/sampled window, are token-identical to greedy. 4 concurrent sampled slots (P_dep, distinct seeds, no penalties) each equal the same request alone on a --batch 0 server; this is required when W2's greedy batch parity holds, and a mismatch is bisected. Greedy slots are unchanged against W2's batch_e2e results. Timing log p99 < 0.3 ms/row at S=8, max reported. The unifdef check of verify.cpp prints nothing.
- **SM5** Metal INFO line: logit_bias=0 and metal_sampling state (deliberate default-path fix) (files: /Users/tenev/Projects/Github.Trustos/Strata/src/program/generate.cpp; after: SM2, G1). Done when: G1's Metal include block also includes ../../metal/src/engine/window_sample.h. Inside the block that prints the shared INFO line, right after the printf anchored on std::printf("INFO logit_bias=1 context=%lld ..., the Metal engine prints 'INFO logit_bias=0 metal_sampling=<0|1>' under #if defined(STRATA_GPU_METAL). engine.info on the server shows logit_bias 0 and metal_sampling as set. A request with a non-empty logit_bias gets the existing refusal from serve/logit_bias.py:44-52 and the engine keeps running (checked by sampling_e2e.py, 8.9). The unifdef diff of generate.cpp against the base prints nothing, and git diff --stat BASE -- include src/kernels serve is empty.
- **SM6** sampling_e2e.py and the real-weight checks (files: /Users/tenev/Projects/Github.Trustos/Strata/metal/tools/sampling_e2e.py; after: SM3, SM4, SM5, P1). Done when: sampling_e2e.py reuses batch_e2e.py's server start, free port, memory check and cache discipline, and never touches the live LocalLane ports or engine. The daytime parts pass in at most two runs of --deadline 1800 each. 8.2. 8.3: top_k=1 identity in solo, MTP and batch. 8.4: the precondition, then 400/400 seeds x 24 tokens identical at P_dep and 100/100 at P_agent; penalties 50/50 at last_n 64 and 4096; acceptance and tok/s at P_dep vs T 0 reported; any mismatch bisected with the dump. 8.5. 8.6 at P_agent and P_dep. 8.7: identical-text overhead within 3%; per-row p99 < 0.3 ms at k=20, k=64 and S=8, max reported. 8.9. The 8.4b fallback runs only if the precondition fails, with disjoint seeds, a power simulation, 1e4 permutations and an effect-sized negative control. All chi-square tails come from the regularized upper incomplete gamma (pure Python, no scipy). Results are saved as JSON beside batch_e2e's. Night runs (2000 seeds x 128 tokens) happen only after the user's OK.
- **SM7** Docs: MAC.md sampling section, BATCHING.md Mac section, batch spec edits (files: /Users/tenev/Projects/Github.Trustos/Strata/docs/MAC.md, /Users/tenev/Projects/Github.Trustos/Strata/docs/BATCHING.md, /Users/tenev/Projects/Github.Trustos/Strata/docs/METAL_BATCH_SPEC.md; after: SM6). Done when: docs/MAC.md has a Sampling section covering: STRATA_METAL_SAMPLING via the run-config env block; the supported keys and the deployed parameter set (T 0.6, top_k 20, top_p 1); seeds (sampling.seed and the shared Chat settings seed must stay unset for samples to vary, because a fixed seed gives identical prompts identical text); logit_bias refused (INFO logit_bias=0, a change from earlier Metal builds that accepted and ignored it); greedy rows ignore penalties (unlike CUDA); batch rows take no penalties, so under --batch the loop rescue's presence penalty reaches only the first token; the non-finite guard (D9); MTP exact match with SM6's acceptance numbers; host time per row from SM6. docs/BATCHING.md's Mac section says per-slot sampling without penalties, with the rescue limitation, instead of greedy only. docs/METAL_BATCH_SPEC.md: the init_slots comment quoted at :591 and the 'greedy only' bullet at :857 point to METAL_SAMPLING_SPEC.md; :996's 'because verification is greedy' becomes 'because verification is exact match (METAL_SAMPLING_SPEC.md 6.4)'; :640 and :944 stay unchanged. Edits are anchored on the quoted text. Lands together with or after the batch spec's docs changes (3.14).
