# Metal batch slots in Strata (EN2): implementation spec (revised after review)

Fork: `/Users/tenev/Projects/Github.Trustos/Strata`, branch `metal-batch` at **`17461ae`** (upstream `296b59d` v0.1.44.1 plus #2502, "Metal: the memory guard reads macOS, and session files say 'metal'"). All paths are relative to that root, and all line numbers were read at `17461ae`.

#2502 changed only two files:
- `src/core/conversation_memory.cpp` (+21, guarded by `__APPLE__`).
- `src/program/generate.cpp` (+6 around `:8183-8193`). Every `generate.cpp` line after `:8188` is therefore 6 higher than at `296b59d`.

`window.cpp`, `verify.cpp` and the other files are unchanged by it. A number marked (RM) comes from an earlier reader map and was not re-read; re-check it before editing. Each G-edit is anchored on code text (lambda names, the `why` chain, printf text) as well as the line number.

Rules this spec follows:
- **AGENTS.md:** CUDA and HIP code paths stay byte-identical. Every change under `src/` and `include/` sits inside `#if defined(STRATA_GPU_METAL)`, or the matching `#else` keeps today's text exactly. Everything else goes in `metal/`, `serve/` or `docs/`.
- **Opt-in:** the feature runs only with `--batch N` (server config `"parallel": N`) on a Metal build. Without it, solo decode and prompt reads are bitwise identical to `17461ae` and run at the same speed, with one deliberate exception, the tail repair below.
- **Solo identity, amended for the tail repair (`48858ef`; review finding 1, 2026-10-15).** E1 found a solo-path bug that does not need `--batch`: the QSA indexer's raw-key tail is a ring of 4 (slot = cell % 4), and an MTP verify window that rejected a draft past the next block boundary overwrote the slot of a kept cell, so a later pooled key, and with it a QSA top-k selection, depended on the drafts (agent conversation 7, turn 2: logits parted at 4273). CUDA restores its tail snapshot in verify; Metal did not. `run()` now snapshots the 12 tails (`tsnap_`) before a head window with T > 1, the raw indexer keys get a slice per QSA layer in `ikr_` (`qi * MAXT * 128` floats; `batch_layer` writes the same slices), and `commit()` writes back the kept cells `[e & ~3, e)` of the block being filled (`e = last_pos0_ + n_keep`). The rule is now:
  - `STRATA_METAL_TAIL_REPAIR=0`: the engine without `--batch` is identical to `17461ae` (same tokens; the `ikr_` slices are scratch layout only, no snapshot and no repair run).
  - The repair on (the default): a drafted solo answer equals the undrafted one, as on CUDA: with MTP it equals the answer without MTP (`main-nomtp`). It differs from `17461ae`'s only where `17461ae`'s depended on its drafts (a verify window with T > 1 that kept a prefix). On the parity prompt set `main-mtp` already equals `main-nomtp` (8 of 8), so those goldens hold either way; the drafts conversation (`batch_e2e.py drafts`, conversation 7) is where they part.
  - Speed: the snapshot is 12 host copies of 2 KiB before a verify window and the repair at most 3 cells x 12 layers at commit, inside the 2% solo budget.

Spike numbers this spec builds on:
- Decode window, `token_chain --graph`: 11.07 ms at 1 row, 13.65 at 2, 20.23 at 4, 35.28 at 8.
- Each extra sequence's self-committing GDN step costs 0.77 ms over the 36 GDN layers (`gdn_parity --bench`).

---

## 1. Architecture

### 1.1 Sequences

The Metal engine has one decode `Window` per process: `g_the_window` (`window.cpp:2457`), created by `window_create` (`:2459`). Today it holds one running state, in members declared at `window.cpp:224-225` and `:465`:
- `gst_`, `ghist_[2]`: 36 GDN layers each.
- `kq_`, `vq_`, `ksc_`, `vsc_`, `tail_`, `dead_`, `pooled_`: 12 QSA layers each.
- `pleHist_`, `hp_`.

That state belongs to the main `SessionState` (`ss_`, `:206`).

**Sequence 0 is these members, unchanged.** Every existing path keeps reading and writing them with zero diff:
- the solo window (`run`/`finish`/`commit`/`fold`);
- the prompt paths (`prompt_chunk :2108`, `prompt_chain.inc pc_chunk :105`);
- MTP, `checkpoint_save/restore` and `reset`.

The only additions on these paths are a one-bool guard (1.3) and two pure helper extractions (3.4). This keeps solo and prompt reads bitwise identical, at the same speed, with minimal upstream merge surface.

**Slots are sequences 1..n.** Slot `b`, the driver's `BSlot b` (`generate.cpp:9817`), is sequence `b+1`. Each slot is a heap `Seq`:

```cpp
struct Seq {                                   // window.cpp, inside class Window (private)
    std::vector<mtl::Buffer> gst, ghist[2];    // 36 each, sizes as init :480-482
    std::vector<mtl::Buffer> kq, vq, ksc, vsc, tail, dead, pooled;   // 12 each, sizes as init :484-490
    mtl::Buffer pleHist;                       // 4*9*10240 B, as :465
    int hp = 0;                                // its conv-history parity (ghist[hp] is current)
    strata::core::SessionState* owner = nullptr;   // the slot's SessionState (ple_prev lives there)
};
std::vector<std::unique_ptr<Seq>> seqs_;       // seqs_[q-1] is sequence q; filled once by init_slots, never reallocated
```

A `SeqView` gives uniform access to sequence 0 (member addresses) and to slots:

```cpp
struct SeqView {
    std::vector<mtl::Buffer>* gst; std::vector<mtl::Buffer>* ghist[2];
    std::vector<mtl::Buffer> *kq, *vq, *ksc, *vsc, *tail, *dead, *pooled;
    mtl::Buffer* pleHist; int* hp; strata::core::SessionState* owner;
};
SeqView view(int q);   // q == 0: {&gst_, {&ghist_[0], &ghist_[1]}, &kq_, ..., &pleHist_, &hp_, ss_}; q >= 1: seqs_[q-1]'s
```

**Row binding.** A batch window's cached dispatch list binds per-row state through stable `RowBind` objects. Before each batch window they are refilled by struct copy. `mtl::Buffer` is a POD `{handle, ptr, bytes}` (`mtl_rt.h:17-22`).

This works because `mtl::Arg::B` stores `&buffer` (`mtl_rt.h:41-49`), and `run_graph` re-encodes `[enc setBuffer:B(*a.buf) offset:a.off atIndex:i]` from the `Arg` on every run (`mtl_rt.mm:213-214`). So new contents are seen with no per-pointer patching, and hp parity and sequence choice never enter a cache key.

```cpp
struct RowBind {                               // the buffers batch row s's cached dispatches read
    std::vector<mtl::Buffer> gst, gin, gout;   // 36: gst, ghist[hp], ghist[1-hp] of the row's sequence
    std::vector<mtl::Buffer> kq, vq, ksc, vsc, tail, dead, pooled;   // 12
    mtl::Buffer pleHist;
};
RowBind rb_[MAXT];                             // vectors sized ONCE in init_slots (36/12), never resized afterwards
```

Command buffers are created with `commandBufferWithUnretainedReferences` (`mtl_rt.mm:230`). Slot buffers must therefore live until the window dies; they are never freed while the process runs.

### 1.2 The batch window

A batch window runs S rows, with `1 <= S <= MAXT = 8` (`window.cpp:52`; `kVerifyMaxT = 8`, `include/strata/kernels/verify_kernels.hpp:21`). Row s is one token of sequence `seqs[s]` at its own position `pos[s]`. All `seqs[s]` are distinct.

Each row's arithmetic is the solo one-token window's:
- **Row-independent work** runs once over S rows (ntok = S), so the weights are read once. This covers the embedding, the PLE projection and norms, every gemv, the `gr_*` hyper-connection reads, the whole MoE, `output_hc`, the head and the argmax.
- **Work that touches per-sequence state** runs as per-row dispatches with ntok = 1, reading the row's inputs through buffer offsets: `gdn_step`, `qsa_prep`, `qsa_score`, `qsa_topk2`, `qsa_attn`, `qsa_merge` and `ple_conv_add`.

**Row placement of outputs.** Two kernels write rows of a prepared activation laid out as "4 planes of MAXT rows, then per-16 sums" (`Act`, `window.cpp:85-89`):
- `gdn_step` writes `XY_` when `fuse_`, else `yg_` raw.
- `qsa_merge` writes `XQ_`.

A single buffer offset cannot place both the plane rows (stride n) and the sum rows (stride n/16). So each kernel gets a row-base function constant, used only in its output index:
- `GDN_ROW0`: function constant 25.
- `QSA_ROW0`: function constant 26.

Constants 25 and 26 are unused in every `.metal` file today; the used ones are 0-9, 20, 22, 23 and 24. An undefined constant is 0, which is what every existing pipeline gets:
- Row 0 of a batch uses the existing solo pipelines (`"gdn_step#1"`, `"qsa_merge"`).
- Rows s ≥ 1 use `"gdn_step#1#r<s>"` and `"qsa_merge#r<s>"`.
- The row base has no bound in the kernels: row base + tokens must stay within the MAXT rows of a plane, or the
  dispatch silently writes the next plane or the sums. So W2 builds them only as `Constants().i(2, 1).i(25, s)`
  (key `"gdn_step#1#r<s>"`) and `Constants().i(26, s)` (key `"qsa_merge#r<s>"`, dispatched at grid.y = 1 with
  `am.n_tok = MAXT`), with `assert(s >= 1 && s < MAXT)` where they are created.

The unfused GDN path (`STRATA_METAL_FUSE=0`) also works unchanged: `gdn_step` writes raw rows `t+ROW0` of `yg_`, then the single `xprep` over MAXT rows (`:599-607`) prepares them.

**Per-row scratch offsets in bytes.** Row s of the batch uses exactly the bytes solo row t = s would use.

| buffer | offset for row s | source of the stride |
|---|---|---|
| `qkvL_` | `o_qkv + s*40960` | `o_qkv = gi*MAXT*10240*4`, `:667` |
| `zL_` | `o_z + s*24576` | `:667` |
| `alL_`, `beL_` | `o_ab + s*192` | `:667` |
| `qfull_` | `s*49152` | 12288 floats per token, `:454`; qsa_merge gate `qfull[(t*QH+h)*2*QD+QD+tid]`, `qsa.metal:365` |
| `kcur_`, `vcur_`, `iqr_` | `s*2048` | 512 floats per token, `:454-455` |
| `ikr_` | `s*512` | `:455` |
| `qcur_` | `s*24576` | 24*256 floats per token, `:455` |
| `qidx_` | `s*2048` | 4*128 floats per token, `:455` |
| `scores_` | `s*(max_cells_/4+2)*4` | `max_cells_` is MAXC after init (`:447`); kernel stride `t*(a.max_cells/4+2)` (`qsa.metal:177`, `qsa2.metal:131`) |
| `qids_` | `s*8204` | 2051 ints per token (`:456`, `qsa2.metal:130`) |
| `part_` | `s*817344` | `33*24*258*4`; `pp = part + (t*nchunks*QH + h)*(QD+2)` with nchunks 33 (`qsa.metal:354`) |
| `normW_`, `gated_`, `R_` | `s*40960` | `hcd = HC*N = 10240` floats (`ple.metal:80-90`; `R_` row stride `HC*N`, `:959`) |

**Dispatch plan of one batch layer** (`batch_layer(ds, l, S)`, mirroring `layer()` at `:657-886`):
- `gr_read(ds, b+"hc_attn", l>0 && !(l==1 && ple_on_), XA_, false, S)`, as `:660`.
- **GDN layer** (`l%4 != 3`):
  1. The 4 gemvs with ntok = S, exactly as `:668-674`.
  2. For each s, `gdn_step` with `GdnArgs{16,48,10240, 1u /*self-commit*/, eps_, fuse_ ? MAXT*6144 : 0}`.
     - Args: `rb_[s].gst[gi], rb_[s].gin[gi], qkvL_+o_qkv+s*40960, alL_+o_ab+s*192, beL_+o_ab+s*192, zL_+o_z+s*24576`; the 4 weights as `:681-683`; `fuse_ ? XY_.b : yg_` (no offset); the args; `rb_[s].gout[gi]`.
     - Grid 48, tg 512. Row 0 sits behind a barrier; rows 1.. use `nb_ = true`.
  3. `if (!fuse_) xprep(ds, yg_, XY_, 6144)`.
  4. The `ssm_out` gemv with ntok = S.
- **QSA layer** (`l%4 == 3`):
  1. The 5 gemvs with ntok = S, as `:693-701`.
  2. Stage-major per-row dispatches. Each stage's row 0 sits behind a barrier and rows 1.. sit beside it (`nb_ = true`), so the barrier count equals the solo window's:
     - `qsa_prep`: `P(lqsa_, "qsa_prep", {}, "qsa_prep")`, plain RoPE and never `qsa_c()`, because slots are text-only. Grid (33,1), tg 256. Args: the offsets above, `cs_`, `rb_[s].kq..pooled[qi]`, `QsaArgs{pos[s],0,max_cells_,1,eps_}`, `mrope_` (bound, unused).
     - `qsa_score`: grid `(((pos[s]+1)/4+1+7)/8, 1)`, tg 256. Args: `qidx_+off, rb_[s].pooled[qi], rb_[s].dead[qi], scores_+off`.
     - `qsa_topk2`: grid 1, tg 1024. Args: `scores_+off, qids_+off`.
     - `qsa_attn`: grid (33,2,1), tg 256. Args: `qcur_+off, rb_[s].kq/vq/ksc/vsc[qi], qids_+off, part_+off`.
     - `qsa_merge`: `QSA_ROW0 = s`, `am.n_tok = MAXT`, grid (24,1), tg 256. Args: `part_+off, qfull_+off, XQ_.b` (no offset).
  3. The `attn_output` gemv with ntok = S.
- `moe_half(ds, l, S)`: the MoE half of `layer()` (`:760-885`), unchanged and row-independent. Streaming cuts are recorded by its existing `if (cuts_) cuts_->push_back(...)` at `:862`.

**Score and top-k per window, as solo (W2 review; supersedes "always pushed per row").** The window selects when `!fuse_` or any row has `pos+1 > 2051`; then score and top-k run for every row, and a row with `n_kv <= 2051` gets the identity from `qsa_topk2` (`qsa2.metal:132-133`). Otherwise the window skips both, as the solo fused window does (`sel`, `:724`, `:977`), and its rows read `qids_` identity rows. Both give `qsa_attn` the same ids, so the result is bitwise the same. `qdirty_` follows `run()` (`:979-983`): a selecting window sets it; a window that skips restores the identity first if it is set. Skipping saves 2 x 12 x S dispatches and 24 barrier stages a window, so the barriers equal those of the solo one-token window at the same selection.

**Window-level plan** (`build_batch(BCached& b, S)`):
1. `nb_ = false; cur_inj_ = 0; rec_ = nullptr; cuts_ = stream_ ? &b.c.cuts : nullptr; brec_ = &b;`
2. If `ple_on_`: `xprep(emb_→XE_)`, then the gemvs `pkey_` and `pval_` with ntok = S (`:1023-1028`).
3. `batch_layer(0)`.
4. If `ple_on_`:
   - `gr_norm`, `ple_gnorm` ×2 and `ple_gate_norm` with `Tn = S`, as `:1031-1060`. Copy the block; it must stay in step with `run()`.
   - Then per row s, `ple_conv_add` with args `{rb_[s].pleHist, normW_+s*40960, kw_arg(), gated_+s*40960, R_+s*40960, pa}`, grid `(HC*N/256, 1)`, tg 256.
5. `batch_layer(1..47)`.
6. `gr_read("output_hc", true, XA_, true, S)`, the head gemv over S rows, `argmax_part` grid (120,S) and `argmax_final` grid S (`:1069-1084`).
7. `brec_ = nullptr; cuts_ = nullptr;`

**Batch dispatch cache.** `std::map<int, BCached> bcache_` is keyed by **S and the selection** (`S * 2 + sel`). It wraps the solo `Cached` (`:254-258`), so the existing `run_ds(Cached&)` (`:1096-1099`) runs it, plain or streamed with `at_cut`:

```cpp
struct BCached { Cached c; std::vector<int> qrow; };   // c.qsa = (dispatch, kind) as solo; qrow[k] = the row of c.qsa[k]
```

Everything else the list depends on is a process constant: `fuse_`, `routef_`, `stream_`, `ple_on_`, `hc_q8_`, `m5_layout()`, `ct`. Row identity comes through `rb_`.

Every run, whether a cache hit or a fresh build, patches each recorded `(c.qsa[k], qrow[k])`:
- `QsaArgs{pos[row], 0, max_cells_, kind==1 ? MAXT : 1, eps_}` goes into the dispatch's last inline arg. This is the same lookup as `:994-1001`; `qsa_prep`'s `mrope_` comes after it and has no bytes.
- For kind 2: `grid[0] = ((pos[row]+1)/4+1+7)/8`, which is solo `:1002` with Tn = 1.

Kinds: 0 = prep, topk2 and attn; 1 = merge; 2 = score. The cost is about 97 extra small dispatches per extra row, with no extra barriers.

### 1.3 Commit, PLE, conv-history parity, lazy fold, pending guard

- **GDN and QSA self-commit in the window.** cm = 1 and ntok = 1 per row, as in a solo one-token window (`:665-666`).
  - `gdn_step` writes the state in place and the conv history to `gout`.
  - `qsa_prep` writes K/V cell `pos[s]`, `tail[cell&3]`, `pooled[cell>>2]` when `cell&3==3`, and `dead` at cell 0 (`qsa.metal:103-118, :145-147`).
  - After the run, each row's sequence flips its parity: `*view(seqs[s]).hp ^= 1`. This mirrors `finish()` `:1331` for `Tn == 1`.
- **PLE history and `ple_prev` advance at commit, as solo.** `window_commit_batch` requires `keep[t] == 1` for every row in phase 1. For each row s:
  - If `ple_on_`, it shifts `normW_` row s into that sequence's `pleHist`, using the loop of `commit :1472-1480` with t → s.
  - Then `owner->ple_prev = {ple_prev[1], btok_[s]}`, as `:1481-1482`.
  - The window must advance `ple_prev` itself because `Verifier::commit_slot_prefixes` does it only `if (ple_stage())` (`verify.cpp:3152`). On Metal `le_` stays -1 (init returns at `verify.cpp:577-580`), so `ple_stage()` is false.
- **The batch window's PLE rows** use each row's own `owner->ple_prev`, with the main session's `ss_->ple.consts` and `ss_->ple.table->gather_batch(rows, S, emb_)` (as `:965-975`). Slot sessions have no PLE table of their own.
- **Sequence 0's pending lazy fold.** `pend_fold_` (`:229`, set by `commit :1461`) folds from `qkvL_/alL_/beL_/zL_` rows, which a batch window overwrites.
  - `run_batch` therefore runs `flush_fold()` before it writes any scratch row: the block of `checkpoint_save :1377-1383`, i.e. `fold(ds, pend_fold_, 1-hp_)`, `run_graph`, `pend_fold_ = 0`. It runs after the PLE gather (`gather_batch` into `emb_`), the last step that can refuse, and before the embeddings go into `R_`, so a refused batch window has changed nothing (review finding 4): `emb_` is scratch every window writes before it reads, and nothing after the gather fails. The fold's time is left out of the window's `bms_`.
  - The same flush runs before copying from sequence 0.
  - When copying *into* sequence 0 the pending fold is dropped instead, because the state is replaced (as `checkpoint_restore :1428`).
  - A prompt read never leaves a fold pending: `pc_chunk` flushes at its start (`prompt_chain.inc:134-137`) and ends with `last_T_ = 0`.
- **Bookkeeping after a batch window:**
  - `last_T_ = 0`, so a stray solo `Window::commit` fails with "commit count out of range" (`:1443`). This is required, not only a guard: `commit()`'s tail repair (the solo-identity rule above) reads the last solo verify window's `tsnap_` and `ikr_` slices, and no `commit()` may follow a batch window. `batch_layer` writes its raw indexer keys into the same per-layer `ikr_` slices as `layer()`, so the two windows share one layout either way.
  - `bwin_ = solo_windows()` (the sum of `win_n_[t]`, which `finish()` counts for every solo window): while it holds, `R_` and `lm_` hold the batch window's rows, committed or not. `copy_logits_batch` reads them only then; `mtp_draft` (which always reads `R_`) and `mtp_prefill` with no prompt rows named (`mpsrc_` and `mtp_src_` null) refuse with "R_ holds a batch window's rows" until the next solo window (review finding 4). Without slots `bwin_` stays -1 and the test is never true. The driver's solo decode runs a window and commits it before every draft, so it never meets the refusal.
  - `bpending_ = true`, `brows_ = S`, and `bseq_[s]`, `btok_[s]` record the rows.
  - `mtp_src_` is **not** touched. A prompt chunk's `mtp_src_ = &p.R` (`:2443`) must survive batch windows that run between a prompt's pieces (`generate.cpp:11648`). `run()` clears it (`:951`), but `run_batch` must not.
- **Pending guard, in the Window members (not in a hook).** While `bpending_` is set, these members refuse with `err = "metal window: a batch window is not committed"` and change nothing:
  - `Window::run` (as its first statement, before `mtp_src_ = nullptr` at `:951`), `prompt` (`prompt_chain.inc:394`), `prompt_chunk` (`:2108`), `mtp_prefill` (`:1859`), `mtp_draft` (`:1906`), `checkpoint_save` (`:1375`) and `checkpoint_restore` (`:1421`).
  - `pc_chunk` is reached only through `prompt`.
  - `Window::reset` (`:1401`) has no `err`: it logs `strata metal: reset refused: a batch window is not committed` and returns. The `window_reset` hook reports it (returns `false`), and `session_zero` aborts on it (3.9; review finding 5).
  - `Window::commit` already fails (`last_T_ = 0`).
  - Every `seq_*` member refuses too.
  - This covers `prompt_run_rows` (`:2555-2590`), which calls `g_window->prompt/prompt_chunk/run/commit` directly, and the `window_reset`, `window_checkpoint_*`, `mtp_prefill` and `mtp_draft` hooks.
  - The `window_run` hook (`:2491-2496`) is unchanged.
  - No driver path reaches the guard today: `batch_step` commits right after `run_slot_rows` (`generate.cpp:10021-10048`), and a failed batch window ends the serve loop. The guard keeps the invariant true for later phases.
- **Logits.** Rows stay in `lm_` (`:457`, `4*MAXT*n_vocab`). `window_copy_logits_batch(row)` reads row `row < brows_` while no solo window ran since (`bwin_ == solo_windows()`). The Verifier tries the batch rows first and falls back to the solo rows (3.7).

### 1.4 Mapping onto the driver's existing batch flow (generate.cpp logic unchanged)

| driver event | where (HEAD) | what happens on Metal |
|---|---|---|
| `BGEN <slot>` admission: the prompt is read through the solo path in seq 0 and gives 1 token, then `copy_to_slot(admit_slot, live)` | BGEN parse `:10355-10368`, admission `:12949-12992` (copy `:12954`), `copy_to_slot :9871` | `window_seq_copy(0, b+1, live.size())`; slot `x` = first token, `p = live.size()` |
| Park: the server STOPs a solo request when someone waits, then re-sends it as `BGEN` with prompt plus output | `server.py:1514-1515`, `:1537` | the BGEN prompt read reuses seq 0's live prefix, then copies as above |
| BYIELD: a long prompt read gives way, and the part read so far is copied to a slot | `:11610-11638` | `window_seq_copy(0, ys+1, q)` |
| Batch decode | `batch_step :9957`, `run_slot_rows :10021`, commit `:10048` | `window_run_batch(seqs = rows+1)` + `window_commit_batch` |
| Solo-again: a request alone in its slot returns to solo with MTP drafts | `server.py:1462-1469`, `:1714-1743`; `copy_from_slot :9912`, call `:11035` | `window_seq_copy(b+1, 0, ids.size())`, or with a checkpoint `at`: `conversation_checkpoint_restore(*at, ss)` + `window_seq_copy_kv(b+1, 0, at->ids.size())`. Gated by INFO `solo_again` (3.12) |
| Next turn continues an idle cached slot (`BSlot.cached`) | `slot_source :10937`, `:11035` | same as solo-again |
| BSTOP, BDONE, cancel | `batch_step` | no window call; the slot sequence keeps its state (the slot cache) |

**Prompt read decision.** Prompts are read into sequence 0 and then copied. Reading straight into a slot is not done in phase 1, for three reasons:
- The prompt paths (`prompt_chunk`, `pc_chunk`, the prompt-GEMM caches) bind sequence-0 member buffers.
- The driver relies on sequence 0 keeping `live` as the admitted prompt, for prefix reuse by the next request (`from_live :10926`).
- The copy is small next to the read. It is about 12.4 KiB per cell (12 layers × (512+512+16+16) B) plus 117 MB of GDN, conv and PLE state: about 0.55 GB at 32K cells, roughly 6-12 ms as a threaded memcpy, against seconds of prompt read.

A future O(1) option swaps `mtl::Buffer` contents between sequence 0 and a slot in place. It works with every cached dispatch list for the same reason `RowBind` does. It is a phase-2 optimization only.

### 1.5 Memory

**Bytes per slot sequence** (`window_seq_bytes`), with `MAXC = max(4096, (max_cells+64)/4*4+64)` and `MB = MAXC/4+2` (`:446`):

```
36*(4*128*48*128 + 2*4*10240*3) + 12*(2*MAXC*512 + 2*MAXC*16 + 4*4*128 + 4*128 + 4*MB*128) + 4*9*10240
```

| cells | per slot | 8 slots |
|---|---|---|
| 32,768 | 0.590 GB (562.6 MiB) | 4.7 GB |
| 65,536 | 1.055 GB (1006.6 MiB) | 8.4 GB |
| 131,072 | 1.987 GB (1894.6 MiB) | 15.9 GB |
| 262,144 | 3.849 GB (3670.6 MiB) | 30.8 GB |

**The rule** (`Window::init_slots`; the arithmetic lives in `arena_budget.h` as `slots_fit` and is tested by `arena_budget_test`):

1. **Count the prompt buffers first (wrapped model only).** When `!stream_` and the prompt path is not `STRATA_METAL_PROMPT=window`, call `pc_setup(prompt_chunk_cap())` before measuring.
   - `pc_setup` is lazy (`prompt_chain.inc:49-100`). The first prompt of 32 or more rows (`STRATA_METAL_PROMPT_MIN`) calls it from `Window::prompt` with `min(C, max(n,64))`, and C = 2048 by default (`:396-399`).
   - Its buffers come to about 3.86 GiB (4.15 GB) at 2048 rows and 65,600 cells, from the formulas in `pc_setup`. `part` alone is 2048 × 817,344 B = 1.56 GiB.
   - Making them once at full C puts them in `cx_->allocated()` and in the process footprint before the measurement. It also means no later `prompt()` grows them: `pc_setup` returns at `b.C >= C` (`:51`). A growth would re-allocate without freeing the old handles (`:60`, `b = PromptBufs{...}`).
   - `pc_chunk` does not depend on `b.C` (it uses the chunk's own `nT`), so prompt results are unchanged.
   - When streamed, the prompt-GEMM buffers live in the arena region (`prompt_gemm_init`, `window.cpp:2050-2060`), and the arena is planned after the slots, so there is no term for them.
   - A `pc_setup` refusal is a memory outcome: no slots, return 0, `--batch` off, the server starts (review finding 3). It cannot happen today (`pc_setup` has no failing return: `mtl::Context::alloc` exits the process when Metal has no memory, `mtl_rt.mm:171-176`), but it must not exit the engine at startup if it ever does.
2. **Read memory.** `ArenaMem am = mem_reading()` does the same fill as `stream_arena :1137-1166`: phys, working_set, `allocated = cx_->allocated()`, `proc_footprint` (`proc_mem()`), `filecache_min`, `available` (the `avail_now` reading), `ple_mapped` (`rows*192` when the table is `PleIo::Mmap`, i.e. `--ple-io mmap|ram`), and the `KEEP_FREE_GB`/`ARENA_GB`/`LEAVE_SHARE` env. It does not purge the host weight copies (`:1132-1136`).
3. **Apply the rule.** `SlotFit f = slots_fit(am, stream_, wrapped, per, want)`, with `wrapped = W_.bytes + Wm_.bytes` when the model is wrapped (`:434`, `:1493`; the drafter is loaded by `window_init` before `init_slots`) and 0 when streamed. Here `ple = arena_ple_reserve(am)` (`ple_mapped`, else 0.5 GB) and `margin` = 1 GB (the buffers made later, e.g. `mpemb_` at `:1863-1867`, about 21 MB at 2048 rows, plus drift).
   - **Wrapped:** both
     - resident: `am.allocated + n*per + ple + 1 GB <= resident_cap(am)`, and
     - anonymous: `max(am.proc_footprint, am.allocated - wrapped) + n*per + ple + 1 GB <= footprint_cap(am)`.
   - **Streamed:** `footprint_base(am) + n*per + ple + 2 GB + 1 GB <= footprint_cap(am)`.
   - **Both, the RAM term (review finding 2):** `n*per + ple (+ 2 GB streamed) + 1 GB <= am.available - arena_keep(am)`, the arena's own RAM term (`arena_budget`). The caps are shares of the RAM and never see another program's memory, so without it a wrapped engine beside a co-resident one (a second engine) gets slots macOS can only give by compressing or swapping. `available` is `arena_avail` (free + purgeable + min(inactive + speculative, file cache)); 0 (no reading) skips the term.
   - **Every sum, the conversation cache (3.11):** `host_reserve` (`--conversation-cache-mib`, 0 when the cache is off) is added to the resident, anonymous and RAM sums. In the RAM term it is on the needed side and is not also taken off `available`: `init_slots` reads memory before the cache holds anything, so the reading does not contain it (`arena_budget` counts it the same way).
     - 2 GB is the arena size below which `stream_arena` warns "expect a low hit rate" (`:1170-1175`). `arena_budget`'s own floor is 1 GB (`arena_budget.h:112-118`), but a slot that pushes the arena under 2 GB costs more decode speed than it adds.
     - At `init_slots` time `proc_footprint` still includes the host weight copies that `stream_arena` purges later, so this rule is conservative.
     - The arena itself is planned lazily at the first window (`:1016`), after the slots, and counts them through `am.allocated`.
4. **Fewer than 2 fit:** allocate nothing, leave `seqs_` empty, return 0. The driver turns `--batch` off (V1, G3).
5. **Log every term.** One line: slots fit and asked, GB each at N cells, then the resident and anonymous sums each against its cap, and the RAM term against available - keep (or "RAM: no reading"), with the n-gram reserve and the margin named.
6. **`STRATA_METAL_SLOTS_FORCE=1`** sets `fit = want` and logs "(forced)".

**Expected on the user's Mac** (estimate; W1 logs the real terms): M5 Max, 128 GiB = 137.4 GB, wrapped Q2_0 37.6 GB, 65,536 cells, `--ple-io direct` (the default, `generate.cpp:399`), so the n-gram reserve is 0.5 GB.
- Caps: `keep = 20.6 GB`. `resident_cap = min(ws, 137.4 − 41.2) ≈ 96.2 GB`. `footprint_cap = min(ws, 137.4 − 55.0) ≈ 82.5 GB`.
- `allocated` is about 45 GB (pack, drafter, sequence 0, scratch, prompt buffers).
- Resident: about 45 + 8.4 + 0.5 + 1 ≈ 55 GB.
- Anonymous: about max(proc_footprint, ~7) + 9.9 GB.
- RAM: 8 x 1.055 + 0.5 + 1 = 9.9 GB against available - keep; E1's reading with sf stopped was 51.9 - 20.6 = 31.3 GB. A co-resident engine that leaves 25 GB available gives 2 slots (`arena_budget_test` case e), 22 GB none.
- All 8 slots fit with tens of GB to spare when the engine runs alone.

With `--ple-io ram|mmap` and a 50 GB table, `ple` is 50 GB and the resident rule allows no slots (`arena_budget_test` case b). That is consistent with `stream_arena`'s plan, which reserves the whole mapped table.

### 1.6 Prompt reads beside slots (driver pieces)

With `--batch > 0`, `read_part` (`generate.cpp:11579-11660`) splits every prompt read into pieces of `sp.chunk()`. `batch_read_piece` returns the chunk whenever batch is on and there is no layer split (`batch_read.hpp:22-28`), which on Metal is always, even with no slot active. Between pieces the slots decode for `decode_share` (0.5) of the piece's time.

Today `Prefill::chunk()` (`prefill.cpp:1379`, its only caller is `generate.cpp:11585`) returns `impl_->T = o.prefill_chunk`. With `--prefill auto` that is 8192 on CUDA (`prefill.cpp:1089`; `generate.cpp:541`, `:2041-2049`), but **1024 on Metal**: the Metal expert cache (64 slots) has nothing to lend the prompt path, so `generate.cpp:7512` (`o.prefill_chunk = 1024;   // nothing lendable`) sets it; the engine log says "the prompt path allocates its own buffers (too few cache slots to borrow)". (Corrected after the G1/P1 review: the first version said 8192 for Metal.) That causes two problems:
- **(a) Pieces off the prompt path's own boundaries.** `Window::prompt` reads in 2048-row chunks; 1024-row pieces cut every read at other boundaries, so a read runs a different `pc_chunk` sequence with and without `--batch`.
- **(b) Different kernels for a short tail.** A last piece shorter than 32 rows runs through `prompt_run_rows`' window path (`run()+commit()` in T ≤ 8 windows). With `--batch 0` the same rows run as `pc_chunk` inside one `Window::prompt` call. Outputs can then differ for lengths 1024k+1..31 (8192k+1..31 at CUDA's chunk).

Fix (G1; Metal-only):
- `Prefill::chunk()` returns `window_prompt_chunk()` when it is > 0:
  - non-streamed: 2048, `Window::prompt`'s own chunk;
  - streamed: `pg_->MT`, 4096 on a Mac with 96 GiB or more.
  
  Pieces then start at the same `a0` and fall on the prompt path's own chunk boundaries. Each stall is about 2x longer than with today's 1024-row pieces (the first version said 4x shorter, against 8192 rows that Metal never used); E1 measures the slots' tok/s during a long read.
- `read_part` merges a last piece shorter than `window_prompt_min_rows()` into the previous one. That is 32 non-streamed (`STRATA_METAL_PROMPT_MIN`) and 64 streamed (`STRATA_METAL_PROMPT_GEMM_MIN`).
- With both, a read's `pc_chunk` (or `prompt_chunk`) sequence is identical with and without `--batch`. Example: 8208 tokens are read as pieces 2048, 2048, 2048, 2064, and `prompt()` splits the last into 2048 + 16, exactly as the single `--batch 0` call does.
- A BYIELD stops at a piece boundary `a0 + k*C`, and the resumed read continues from it, so boundaries stay aligned.
- Batch windows between pieces touch no sequence-0 state.
- With `STRATA_METAL_PROMPT=window`, or streamed with `STRATA_METAL_PROMPT_GEMM=0`, both hooks return 0. `Prefill::chunk()` then keeps `impl_->T` (1024 on Metal), a multiple of 8, so the T ≤ 8 windows stay aligned, and no tail rule applies.

### 1.7 Expected speed (acceptance targets, short contexts of 2K or less)

Window time = spike rows + 0.77 ms per extra sequence:

| rows | window | aggregate |
|---|---|---|
| S = 2 | 14.4 ms | 139 tok/s |
| S = 4 | 22.5 ms | 178 tok/s |
| S = 8 | 40.7 ms | 197 tok/s |
| solo T = 1 | 11.07 ms | 90 tok/s (solo with MTP is faster per stream) |

Target: within +10% of these, i.e. 15.9 / 24.8 / 44.7 ms. At long contexts each row's `qsa_score` grows as `pos/32` threadgroups, while `qsa_attn` stays bounded by the 2051-cell budget.

---

## 2. New API (namespace `strata::metal_engine`, header `metal/src/engine/window_batch.h`)

The exact header text is in the `header_cpp` field.
- Callers in `src/` include it inside their existing Metal declaration blocks with `#include "../../metal/src/engine/window_batch.h"`: `verify.cpp:70-80`, `session.cpp:140-146`, `conversation_state.cpp:155-162`, `generate.cpp:108-110` and `prefill.cpp:103-111`. The path resolves relative to the including file, so no include-path change is needed.
- `window.cpp` includes the header too, so the signatures are checked against the definitions.

General contract:
- Main engine thread only.
- The GPU is idle on entry and on return (`run_graph` is synchronous).
- `false` or `-1` with `err` set means nothing changed, unless stated otherwise. `window_init_slots` returns -1 only for a programming error (window not initialized, a second call, a null slot, a slot given twice, the main session as a slot); every memory outcome (the rule, a prompt-buffer refusal, an allocation that falls short) is a count, 0 at worst.
- **Window not up.** The hooks without `w` act on `g_the_window` and first check `g_the_window != nullptr && g_the_window->ready()`, as `window_reset` does (`:2497-2499`). Otherwise they return:
  - `window_slots` → 0;
  - `window_seq_of` → -1, so callers keep today's sequence-0 path; `session_zero` runs at `generate.cpp:4427`, long before `ver.init` creates the window at `:7942`;
  - `window_prompt_chunk` / `window_prompt_min_rows` → 0;
  - the bool hooks → `false` with `"metal window: not up"`.
- **Pending batch.** While a batch window is uncommitted, every state writer refuses, except `window_commit_batch` (1.3).

| function | pre | post / state mutated |
|---|---|---|
| `window_seq_bytes(max_cells)` | none | pure arithmetic (1.5) |
| `window_init_slots(w, slots, err)` | window ready (after `window_init`), no slots yet, every slot non-null, distinct, and not main `ss_` (else -1) | (wrapped) prompt buffers made at full C (a refusal → 0); memory rule (1.5, with the RAM term); fewer than 2 fit → nothing allocated, returns 0; else allocates `fit` zeroed sequences, sets `owner = slots[q-1]`, `owner->ple_prev = {-1,-1}`, `ple_token = -1`, sizes `rb_[*]`, returns `fit`; with `STRATA_METAL_BATCH_SELFTEST=1` and `fit >= 2` runs the self-test (5.2) and `_Exit`s |
| `window_slots()` | none | count, or 0 |
| `window_seq_of(ss)` | none | 0 for main `ss_`, q for slot owners, -1 otherwise or when the window is not up |
| `window_seq_copy(from, to, upto, err)` | `from != to`, both valid, `0 <= upto < max_cells_`, not pending | to ← from: `gst`; `ghist[from.hp] → ghist[to.hp]`; `pleHist`; `tail`; `dead`; K/V `kq/vq [0, upto*512)`, `ksc/vsc [0, upto*16)` (layout `(cell*2+h)*256` B and `(cell*2+h)*4` halfs, `qsa.metal:145-147`); `pooled` rows `[0, min(MB, upto/4+1))*512`; `to.owner->ple_prev = from.owner->ple_prev`, `ple_token = -1`. If from == 0, flush the fold first. If to == 0, drop `pend_fold_` and set `last_T_ = 0`. `to.hp` is unchanged |
| `window_seq_copy_kv(from, to, upto, err)` | as above | only the K/V, scales and pooled rows above. If to == 0 and `pend_fold_ > 0`, flush first |
| `window_seq_reset(q, err)` | valid q, not pending | q == 0: `Window::reset()`; q ≥ 1: zero `gst`, `ghist[0..1]`, `pleHist`, `tail`, `dead`, `hp = 0`. Both set `owner->ple_prev = {-1,-1}`, `ple_token = -1`. K/V is not zeroed (as `reset :1401-1419`) |
| `window_seq_checkpoint_save(q, c, err)` | valid q, not pending | q == 0: `checkpoint_save` (`:1375`); q ≥ 1: the same byte layout from the slot (`c.gdn`, `c.ple`, `c.tails` at 2048 B per layer, `c.dead`, `c.block_pos` cleared) |
| `window_seq_checkpoint_restore(q, c, err)` | sizes as `:1423-1427`, not pending | q == 0: `checkpoint_restore`; q ≥ 1: into the slot's `gst`, `ghist[hp]`, `pleHist`, tails and `dead`. The caller sets `owner->ple_prev` (`conversation_state.cpp:190-191`) |
| `window_run_batch(w, seqs, S, tokens, pos, out, err)` | slots set; `1 <= S <= 8`; distinct `seqs` in `[0, window_slots()]`; `pos[s] + 2 < max_cells_`; no row of seq 0 while `mrope_on()`; not pending | row s = `tokens[s]` of `seqs[s]` at cell `pos[s]`; `out[s]` = greedy argmax; state advanced as in 1.3; logits readable; pending set |
| `window_commit_batch(w, keep, err)` | pending, `keep[t] == 1` for every row t | PLE history and `ple_prev` per row; pending cleared |
| `window_copy_logits_batch(w, row, host)` | `row < brows_`, no window since | `n_vocab` floats of `lm_` row `row` |
| `window_batch_pending(w)` | none | `bpending_` |
| `window_prompt_chunk()` | none | the window's prompt chunk rows (1.6), or 0 |
| `window_prompt_min_rows()` | none | the fewest rows the prompt path takes (1.6), or 0 |

---

## 3. Changes per file

### 3.1 `metal/kernels/gdn.metal`

After `:16` (`constant int GDN_NTOK [[function_constant(2)]];`) add:

```metal
// GDN_ROW0 (function constant 25): the activation row this dispatch's token 0 writes - a batch window's row s runs
// its sequence's own one-token step (window_batch.inc) and writes row s; undefined = 0 (every other window).
// Valid only with GDN_ROW0 + GDN_NTOK <= MAXT (the rows of a plane): nothing checks it here, so a batch row base is
// built only as GDN_NTOK = 1 with 1 <= s < MAXT ("gdn_step#1#r<s>"); past that it silently writes the next plane
constant int GDN_ROW0 [[function_constant(25)]];
constant int gdn_row0 = is_function_constant_defined(GDN_ROW0) ? GDN_ROW0 : 0;
```

In `gdn_step_t`, change only the three output indices. The read of z at `:135` stays `t`, because it is offset by binding:
- `:137` `y[t * hv * S + h * S + j] = yv;` becomes `y[(t + gdn_row0) * hv * S + h * S + j] = yv;`.
- `:142` `device float* raw = y + t * hv * S + h * S + j;` becomes `... y + (t + gdn_row0) * hv * S + ...`.
- `:164` `y[4 * a.plane + t * (hv * S / 16) + (h * S + j) / 16]` becomes `y[4 * a.plane + (t + gdn_row0) * (hv * S / 16) + (h * S + j) / 16]`.

`gdn.metal` is also compiled into the prompt libraries with `gdn_prompt.metal`. The constant is unused there and defaults to 0.

### 3.2 `metal/kernels/qsa.metal`

After `:37` add:

```metal
// QSA_ROW0 (function constant 26): the prepared-activation row qsa_merge's token 0 writes (a batch window's row s);
// undefined = 0.  Valid only with QSA_ROW0 + grid.y <= a.n_tok (the plane stride in rows): nothing checks it here, so
// a batch row base is dispatched only at grid.y = 1 with a.n_tok = MAXT and 1 <= s < MAXT ("qsa_merge#r<s>")
constant int QSA_ROW0 [[function_constant(26)]];
constant uint qsa_row0 = is_function_constant_defined(QSA_ROW0) ? uint(QSA_ROW0) : 0u;
```

In `qsa_merge` (`:346`):
- `:372` becomes `device float* raw = xp + (uint(t) + qsa_row0) * n + d;`.
- `:382` becomes `xp[4 * plane + (uint(t) + qsa_row0) * (n / 16) + d / 16] = s0 + s1;`.

The `n_kv` (`:352`), `pp` (`:354`) and gate (`:365`) indices stay `t`.

Solo parity: undefined constants fold to integer 0 at specialization, and float operations are unchanged under the safe math mode (`mtl_rt.mm` compile; `MTLMathModeSafe` unless `STRATA_METAL_MATH=fast`). The existing parity tests confirm this.

### 3.3 `metal/kernels/qsa2.metal`, `metal/src/engine/msl/ple.metal`

No change. Per-row dispatches at t = 0 with buffer offsets are exact:
- `qsa_topk2` (`:121`) indexes `ids + t*QBUDGET` and `scores + t*(max_cells/4+2)` (`qsa2.metal:130-131`).
- `ple_conv_add` (`ple.metal:75-90`) reads `hist` rows 0, 3 and 6 and `norm_w` row t.

### 3.4 `metal/src/engine/window.cpp` and `prompt_chain.inc` (class body, guards, extractions, hooks)

1. **Includes:** add `#include "window_batch.h"` after `:24`. Add `#include <array>` if needed.
2. **Class `Window` public, after `:140`:**

```cpp
    // ---- batch slots (window_batch.inc): sequences 1..n beside the window's own (sequence 0)
    int init_slots(const std::vector<strata::core::SessionState*>& slots, std::string& err);
    int n_slots() const { return (int) seqs_.size(); }
    int seq_of(const strata::core::SessionState* ss) const;
    bool seq_copy(int from, int to, int64_t upto, bool state, std::string& err);   // state=false: K/V only
    bool seq_reset(int q, std::string& err);
    bool seq_checkpoint_save(int q, strata::core::ConversationCheckpoint& c, std::string& err);
    bool seq_checkpoint_restore(int q, const strata::core::ConversationCheckpoint& c, std::string& err);
    bool run_batch(const int* seqs, int S, const int32_t* tokens, const int64_t* pos, int32_t* out, std::string& err);
    bool commit_batch(const int* keep, std::string& err);
    bool copy_logits_batch(int row, float* host) const;
    bool batch_pending() const { return bpending_; }
    int64_t prompt_piece_rows() const;   // window_prompt_chunk
    int64_t prompt_piece_min() const;    // window_prompt_min_rows
```

3. **Class private, after `rec_` (`:259`):**
   - Types: `Seq`, `SeqView`, `RowBind` and `struct BCached { Cached c; std::vector<int> qrow; };`.
   - Members: `seqs_`, `rb_[MAXT]`, `std::map<int, BCached> bcache_`, `BCached* brec_ = nullptr`, `bool bpending_ = false`, `int brows_ = 0`, `int bseq_[MAXT] = {}`, `int32_t btok_[MAXT] = {}`.
   - Helpers: `SeqView view(int q)`, `void flush_fold()`, `void batch_layer(std::vector<mtl::Dispatch>&, int l, int S)`, `void build_batch(BCached&, int S)`, `void moe_half(std::vector<mtl::Dispatch>&, int l, int ntok)`, `ArenaMem mem_reading()`, `static uint64_t seq_bytes_maxc(int64_t maxc)`.
4. **`layer()`, `:760-885`:** move the MoE half verbatim into `void Window::moe_half(std::vector<mtl::Dispatch>& ds, int l, int ntok)`, recomputing `const std::string b = "blk." + std::to_string(l) + ".";`. Replace it in `layer()` with `moe_half(ds, l, ntok);`. The dispatch sequence is identical. Check with `last_n_disp_` (`:1013`, `:1092`) and `STRATA_METAL_TRACE` dispatch counts before and after.
5. **Pending guard (1.3)**, as the first statement of each member:
   - `Window::run` (`:950`), `Window::checkpoint_save` (`:1375`), `Window::checkpoint_restore` (`:1421`), `Window::mtp_prefill` (`:1859`), `Window::mtp_draft` (`:1906`), `Window::prompt_chunk` (`:2108`) and `Window::prompt` (`prompt_chain.inc:394`): `if (bpending_) { err = "metal window: a batch window is not committed"; return false; }`.
   - `Window::reset` (`:1401`): `if (bpending_) { std::fprintf(stderr, "strata metal: reset refused: a batch window is not committed\n"); return; }`.
   - No hook changes.
6. **Prompt-chunk helpers** (pure extractions, same values):
   - `prompt_chain.inc`: before `Window::prompt`, add `static int prompt_chunk_cap() { const char* e = std::getenv("STRATA_METAL_PROMPT_CHUNK"); return std::max(64, std::min(8192, e ? std::atoi(e) : 2048)); }`. In `prompt()` (`:396-399`) the static becomes `static const int C = prompt_chunk_cap();`.
   - `window.cpp`: before `prompt_gemm_init` (`:2019`), add `static int prompt_gemm_chunk(bool stream)`, holding today's `:2022-2034` expression (env `STRATA_METAL_PROMPT_CHUNK`; `hw.memsize >= 96 GiB ? 4096 : 1024` when streamed, else 2048; `max(64, ·)/64*64`). `prompt_gemm_init` uses `const int C = prompt_gemm_chunk(stream_);`.
   - `prompt_piece_rows()`:
     - 0 when `STRATA_METAL_PROMPT=window`;
     - otherwise `!stream_ ? prompt_chunk_cap()`;
     - streamed: 0 when `STRATA_METAL_PROMPT_GEMM=0`, else `pg_ ? pg_->MT : prompt_gemm_chunk(true)`.
   - `prompt_piece_min()`: 0 whenever `prompt_piece_rows()` is 0; else `!stream_ ? (STRATA_METAL_PROMPT_MIN or 32) : (STRATA_METAL_PROMPT_GEMM_MIN or 64)`. These are the same env and defaults as `prompt_run_rows :2557-2558, :2562-2563`, read the same way. `prompt_run_rows` itself is unchanged.
7. **After `:2602`** (`#include "prompt_chain.inc"`): add `#include "window_batch.inc"`, inside `namespace strata::metal_engine`.

Nothing else in `window.cpp` changes.

### 3.5 `metal/src/engine/window_batch.inc` (new; included by `window.cpp`)

It defines the `Window::` members from 3.4 and the extern hooks of `window_batch.h`. The `.inc` is not globbed by `metal/CMakeLists.txt:105`. Pseudo-code:

```cpp
uint64_t Window::seq_bytes_maxc(int64_t maxc) {
    const uint64_t MB = (uint64_t) maxc / 4 + 2;
    return 36ull * (4ull*128*48*128 + 2ull*4*10240*3) +
           12ull * (2ull*maxc*512 + 2ull*maxc*16 + 4*4*128 + 4*128 + 4*MB*128) + 4ull*9*10240;
}
ArenaMem Window::mem_reading():   // = stream_arena :1137-1166 without the purge (:1132-1136); same env, same avail_now
int Window::init_slots(slots, err):
    if (!ready()) { err = "metal window: init_slots before init"; return -1; }
    if (!seqs_.empty()) { err = "metal window: the batch slots are set already"; return -1; }
    any slot null or == ss_ → err "metal window: a batch slot's session is missing or the main one", -1;
    want = min(slots.size(), MAXT); per = seq_bytes_maxc(max_cells_);
    if (!stream_ && !prompt_windows_only())                       // STRATA_METAL_PROMPT != "window"
        if (!pc_setup(prompt_chunk_cap())) { log "none (the prompt buffers ... were not made); --batch is off"; return 0; }
    ArenaMem am = mem_reading();
    const double wrapped = stream_ ? 0.0 : (double) W_.bytes + (double) Wm_.bytes;
    SlotFit f = slots_fit(am, stream_, wrapped, (double) per, want);           // arena_budget.h (3.6)
    int fit = env STRATA_METAL_SLOTS_FORCE == "1" ? want : f.n;
    log "strata metal: batch slots: %d of %d fit (%.2f GB each at %lld cells)%s; "
        (wrapped) "resident %.1f + %.1f + n-gram %.1f + 1.0 = %.1f <= cap %.1f GB; "
        "anonymous %.1f + %.1f + n-gram %.1f + 1.0%s = %.1f <= cap %.1f GB"      // (streamed: + arena 2.0)
        "; RAM n x per + n-gram + margin = %.1f <= available %.1f - keep %.1f GB"  // (or "RAM: no reading")
    if (fit < 2) return 0;                                                       // nothing allocated
    for q in 1..fit: auto s = make_unique<Seq>(); allocate with cx_->alloc using the sizes of :480-490 and :465
        (zeroed); any null handle: free that Seq's buffers, stop (fit = q-1; if fit < 2: free all, return 0);
        s->owner = slots[q-1]; owner->ple_prev = {-1,-1}; owner->ple_token = -1; seqs_.push_back(move(s));
    for r in rb_: r.gst/gin/gout.resize(36); r.kq..pooled.resize(12);
    if (getenv STRATA_METAL_BATCH_SELFTEST) std::_Exit(selftest());
    return (int) seqs_.size();
int Window::seq_of(ss): ss == ss_ ? 0 : first q with seqs_[q-1]->owner == ss, else -1.
void Window::flush_fold(): if (pend_fold_ > 0) { vector<Dispatch> ds; nb_ = false; fold(ds, pend_fold_, 1 - hp_);
    cx_->run_graph(ds); pend_fold_ = 0; }                                       // = checkpoint_save :1377-1383
bool Window::seq_copy(from, to, upto, state, err):
    checks (valid, from != to, 0 <= upto < max_cells_, !bpending_);
    if (from == 0 || (to == 0 && !state)) flush_fold(); else if (to == 0) pend_fold_ = 0;
    SeqView a = view(from), b = view(to);
    for j < 12: pcopy(b.kq[j].ptr, a.kq[j].ptr, upto*512); vq same; pcopy ksc/vsc upto*16;
                pcopy pooled min(MB, upto/4+1)*512;
    if (state): for i < 36: pcopy gst (4*128*48*128); pcopy (*b.ghist[*b.hp])[i] ← (*a.ghist[*a.hp])[i] (4*10240*3);
                pcopy pleHist (4*9*10240); for j < 12: tail (2048), dead (512);
                b.owner->ple_prev[0..1] = a.owner->ple_prev[0..1]; b.owner->ple_token = -1;
    if (to == 0) last_T_ = 0;
    // pcopy: std::memcpy, split across up to 8 std::threads when n >= 16 MiB (shared storage, GPU idle)
bool Window::seq_reset(q, err): !bpending_; q == 0 ? reset() : zero (gst, ghist[0], ghist[1], pleHist, tail, dead),
    hp = 0; owner->ple_prev = {-1,-1}; owner->ple_token = -1.
seq_checkpoint_save/restore: !bpending_; q == 0 → checkpoint_save/restore; else the loops of :1384-1398 / :1422-1439
    over view(q) (ghist index *v.hp), without pend_fold_ handling.
bool Window::run_batch(seqs, S, tokens, pos, out, err):
    if (seqs_.empty()) error "metal window: no batch slots (window_init_slots)";
    if (bpending_) error "metal window: the last batch window is not committed";
    if (S < 1 || S > MAXT) error; distinct check; each seqs[s] in [0, n_slots()]; pos[s] >= 0 &&
        pos[s] + 2 < max_cells_ (as :953); seqs[s] == 0 && mrope_on() → error "pictures: not batched";
    assert rb_[0].gst.size() == 36 (never resized);
    if (stream_ && !st_->ready() && !stream_arena(err)) return false;          // as :1016
    t0 = now_ms();
    if (ple_on_) { rows[]; for s: SeqView v = view(seqs[s]); int32_t prev[2] = {v.owner->ple_prev[0], v.owner->ple_prev[1]};
                   ngram_rows(&tokens[s], prev, 1, ss_->ple.consts, rows + s*PLE_N_HEADS); }
                 if (!ss_->ple.table->gather_batch(rows, S, emb_.as<float>(), err)) return false; }   // the last refusal
    tf = now_ms(); flush_fold(); fold_ms = now_ms() - tf;                       // nothing below fails
    embeddings: as :956-963 for row s with tokens[s] (no img_row), into R_;
    for s: RowBind& r = rb_[s]; SeqView v = view(seqs[s]); h = *v.hp;
        for i < 36: r.gst[i] = (*v.gst)[i]; r.gin[i] = (*v.ghist[h])[i]; r.gout[i] = (*v.ghist[1-h])[i];
        for j < 12: r.kq[j] = (*v.kq)[j]; ...; r.pooled[j] = (*v.pooled)[j];
        r.pleHist = *v.pleHist;
    qdirty_ = true;
    BCached& b = bcache_[S]; if (b.c.ds.empty()) build_batch(b, S);
    for k < b.c.qsa.size(): auto [i, kind] = b.c.qsa[k]; row = b.qrow[k]; patch QsaArgs / score grid (1.2);
    seg_T_ = S;
    last_gpu_ms_ = 1000.0 * (stream_ ? run_ds(b.c) : cx_->run_graph_split(b.c.ds, split));   // split: below
    STRATA_METAL_KPROF_BATCH=S: the 20th window of S rows is profiled per kernel (bkprof) - test tooling only: it
        reruns the window's dispatches, so the answers after it are WRONG
    for s: *view(seqs[s]).hp ^= 1; out[s] = tokout_.as<int32_t>()[s]; bseq_[s] = seqs[s]; btok_[s] = tokens[s];
    brows_ = S; bpending_ = true;
    last_T_ = 0;                  // required: no solo commit() (and its tail repair) may follow a batch window
    bwin_ = solo_windows();       // R_ and lm_ hold these rows until the next solo window
    bms_ = now_ms() - t0 - fold_ms;
    STRATA_METAL_TRACE: one line per window (S, seqs, pos, ms, GPU ms, dispatches);
        with STRATA_METAL_TRACE_ROWS=1 also every row's pick, runner-up and an FNV-1a hash of its logits row
        (test tooling: a row compared bit for bit with the same position decoded another way; reads n_vocab floats per row)
    return true;
bool Window::commit_batch(keep, err):
    if (!bpending_) error "metal window: commit_batch without a batch window";
    for t < brows_: if (keep[t] != 1) error "metal window: a batch row commits its one token (phase 1)";
    for t < brows_: SeqView v = view(bseq_[t]);
        if (ple_on_) the loop of :1474-1479 with norm = normW_ + t*NG_HC_DIM and col in v.pleHist;
        v.owner->ple_prev[0] = v.owner->ple_prev[1]; v.owner->ple_prev[1] = btok_[t];
    bpending_ = false; return true;
bool Window::copy_logits_batch(row, host): row in [0, brows_) and bwin_ == solo_windows() → memcpy(host, lm_ row, n_vocab_*4).
bool Window::mtp_draft(...): ... if (batch_rows_in_R()) refuse;                // bwin_ >= 0 && bwin_ == solo_windows()
bool Window::mtp_prefill(...): ... if (mpsrc_ == nullptr && mtp_src_ == nullptr && batch_rows_in_R()) refuse;
```

**`STRATA_METAL_BATCH_SPLIT`** (default 8; E1): a plain (not streamed) batch window runs through `mtl::Context::run_graph_split(ds, split)`, in two command buffers: the GPU starts on the first ~1/split of the dispatches while the host encodes the rest. A batch window has 1179-1617 dispatches, whose ~1 ms encode otherwise comes before the GPU's 14-43 ms. 0 or 1 is one buffer, as `run_ds`; streamed windows keep `run_ds` (segmented at the layers' cuts). The solo windows are unchanged.

The hooks are thin wrappers:
- `window_init_slots`, `window_run_batch`, `window_commit_batch`, `window_copy_logits_batch` and `window_batch_pending` cast `w`.
- The rest use `g_the_window` behind the null/ready guard (section 2):

```cpp
int window_seq_of(const strata::core::SessionState* ss) {
    return g_the_window != nullptr && g_the_window->ready() ? g_the_window->seq_of(ss) : -1;
}
int window_slots() { return g_the_window != nullptr && g_the_window->ready() ? g_the_window->n_slots() : 0; }
int64_t window_prompt_chunk() { return g_the_window != nullptr && g_the_window->ready() ? g_the_window->prompt_piece_rows() : 0; }
int64_t window_prompt_min_rows() { return g_the_window != nullptr && g_the_window->ready() ? g_the_window->prompt_piece_min() : 0; }
// window_seq_copy/_kv, window_seq_reset, window_seq_checkpoint_*: the same test, else err = "metal window: not up"; false
```

`selftest()` (5.2) lives in the same file.

### 3.6 `metal/src/engine/arena_budget.h` and `metal/tests/arena_budget_test.cpp`

Add after `resident_fits` (`:137-142`):

```cpp
/// EN2 (Metal batch slots, window_batch.inc): how many of `want` slot sequences of `per` bytes fit beside what the
/// engine holds now.  `wrapped`: the bytes of the mapped packs the window wraps (W_, Wm_; 0 when the model streams).
/// Wrapped: the Metal buffers (pack included) + the slots + the n-gram reserve + 1 GB under resident_cap, AND the
/// anonymous part (the process footprint, or the buffers less the pack when that is more) + the same under
/// footprint_cap.  Streamed: footprint_base + the slots + the n-gram reserve + the least arena worth running (2 GB,
/// where stream_arena warns of a low hit rate) + 1 GB under footprint_cap.
/// And in both, the memory macOS can give now (`available`, arena_avail: another program's memory - a second engine
/// beside this one - is not in it): the slots + the n-gram reserve (+ the 2 GB arena floor streamed) + 1 GB <=
/// available - keep (arena_keep), the arena's own RAM term (arena_budget).  available <= 0 (no reading) skips it.
/// The host reserve (the conversation cache's budget, 3.11) is added to every sum, the RAM term's included.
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
        // the reserve in `add`: each term counts it once (in the RAM term on the needed side: the reading at
        // init_slots is taken before the cache holds anything)
        const double add = n * per + f.ple + f.margin + f.reserve;
        if (f.foot_base + add + f.arena_min <= f.foot_cap && (streamed || f.res_base + add <= f.res_cap) &&
            (f.avail <= 0 || add + f.arena_min <= f.avail - f.keep)) { f.n = n; break; }
    }
    return f;
}
```

New `arena_budget_test` cases, each asserted against the closed form:
- **(a) The user's shape.** phys 128 GiB, ws 0.75·phys, wrapped 37.6 GB, allocated 45 GB, proc_footprint 12 GB, direct PLE, per 1.055 GB, want 8 → 8.
- **(b) A 50 GB mapped n-gram table.** As (a) with `ple_mapped` 50 GB: the resident rule binds → 0.
- **(c) Streamed 32 GiB Mac.** Per 0.59 GB: the footprint rule with the 2 GB arena floor binds. Check that n is the largest n satisfying it.
- **(d) Edge cases.** want 0 → 0; n never exceeds want; n does not grow as `ple_mapped` grows.
- **(e) The caps pass, the RAM term does not (review finding 2).** The user's shape (keep = 15% of 128 GiB = 20.6 GB), the caps allowing all 8: available 25 GB → 2 = floor((25 - 20.6 - 1.5) / 1.055), and 2 fit under available - keep while 3 do not; 22 GB → 0; 51.9 GB (E1's reading) → 8; no reading (0) → 8; for 16..75 GB n is the closed form and never shrinks as available grows. Streamed 32 GiB (keep 7 GB): 14 GB → 5, 11 GB → 0 although the footprint cap alone allows 5. The earlier cases leave `available` at 0, so they are unchanged.
- **(f) The conversation cache's budget (CC review, 3.11).** `host_reserve` 0 gives the plan of before, bit for bit (arena, plan, fill, slots); streamed, the arena gives up the cache's 17.2 GB and the planned total still ends at the cap; the user's shape keeps all 8 slots beside a 16 GiB cache, 3 beside 46 GB; streamed 32 GiB with a 2 GB cache → 2; UD-Q4_K_XL plus 16 GiB streams, Q2_0 plus 16 GiB stays resident.
- **(g) Both (the merge).** The user's shape with available 45 GB: no cache → 8; a 16 GiB cache → 5 = floor((45 - 20.6 - 1.5 - 17.2) / 1.055), while both caps hold 8 (counted twice it would be 0, not counted 8); n follows the closed form and never grows for a 0..30 GB cache. Streamed 32 GiB with a 2 GB cache: available 14 GB → 2, 13 GB → 0.

### 3.7 `src/core/verify.cpp` (Metal branches only; `verify.hpp` unchanged)

The members used all exist:
- `slots_` (`verify.hpp:322`), `slot_sp_` (`:349`), `last_batch_` (`:326`), `last_rows_` (`:331`), `last_pos_b_` (`:355`);
- `last_t_` (`:447`), `last_tokens_` (`:449`), `nf_mask_` (`:474`), `metal_` (`:393`), `windows` (`:313`), `max_t_` (`:444`).

Changes:
1. In the Metal declarations block (`:70-80`), add `#include "../../metal/src/engine/window_batch.h"`.
2. In `Verifier::run`'s Metal branch (`:2237-2241`): `const bool ok = window_run(...); if (ok) last_batch_ = false; return ok;`. Only on success (review finding 7a): a refused window (a batch window still uncommitted) changed nothing, and `commit_slots` must still reach the batch window.
3. In `Verifier::init_slots` (`:2721`), after the compare loop (`:2728-2734`, which passes for the shell slots of G2) and before `const strata::kernels::QsaShapes s = shapes_of(*g_);` (`:2735`):

```cpp
#if defined(STRATA_GPU_METAL)
    {
        const int got = strata::metal_engine::window_init_slots(metal_, slots, err);
        if (got < 0) return false;
        if (got < 2) {   // fewer than two fit: the window allocated nothing (and holds no owner); the driver turns --batch off
            slots_.clear();
            slot_sp_.clear();
            std::fprintf(stderr, "strata verify: Metal batch windows: fewer than 2 slot sequences fit\n");
            return true;
        }
        slots_.assign(slots.begin(), slots.begin() + got);
        slot_sp_.assign(slots_.size(), sampling_);   // set_slot_sampling (verify.hpp:224) indexes it; Metal decodes greedily
        std::fprintf(stderr, "strata verify: Metal batch windows of up to %d sequences\n", got);
        return true;
    }
#endif
```

4. At the top of `Verifier::run_slot_rows` (`:3019`), before `stage_batch`:

```cpp
#if defined(STRATA_GPU_METAL)
    (void) pool; (void) user;
    if (S < 1 || S > max_t_ || S > (int) slots_.size()) { err = "verify: batch window size out of range"; return false; }
    int seqs[8];
    for (int t = 0; t < S; ++t) {
        if (rows[t] < 0 || rows[t] >= (int) slots_.size()) { err = "verify: a batch row's slot is out of range"; return false; }
        seqs[t] = rows[t] + 1;
    }
    // a refused batch window changed nothing (window_batch.h): the last window's rows and last_batch_ stay valid, so an
    // uncommitted batch window can still be committed through commit_slots
    if (!strata::metal_engine::window_run_batch(metal_, seqs, S, tokens, pos, out, err)) return false;
    last_batch_ = true;
    last_t_ = S;
    nf_mask_ = 0;   // (the Metal solo window has no non-finite guard either)
    for (int t = 0; t < S; ++t) { last_rows_[t] = rows[t]; last_pos_b_[t] = pos[t]; last_tokens_[t] = tokens[t]; }
    ++windows;
    progress_at("decode");
    progress_beat();
    return true;
#endif
```

5. In `Verifier::commit_slot_prefixes` (`:3129`), after the `!last_batch_` check (`:3131`):

```cpp
#if defined(STRATA_GPU_METAL)
    {
        int krow[8];
        for (int t = 0; t < last_t_; ++t) krow[t] = keep[last_rows_[t]];   // phase 1: 1 each (commit_slots :3123-3127)
        const Clock::time_point t0 = Clock::now();
        if (!strata::metal_engine::window_commit_batch(metal_, krow, err)) return false;   // ple_prev advanced there
        ms_commit += ms_since(t0);
        return true;
    }
#endif
```

6. In `Verifier::copy_logits`'s Metal branch (`:3334-3336`): `if (last_batch_ && window_copy_logits_batch(metal_, t, host)) return true; return window_copy_logits(metal_, t, host);` (review finding 7b). The batch rows first, then the solo rows: prompt reads and MTP rounds run windows the Verifier does not see, so `last_batch_` can stay true after the batch rows are gone (the window refuses them then, 1.3).

Not changed:
- `sample_rows` is never reached on Metal.
- `wait_commit` already returns true (`:2705-2708`).
- `run_slots` (`:3012`) delegates to `run_slot_rows`.

### 3.8 `src/program/generate.cpp` and `src/prefill/prefill.cpp` (Metal branches only)

- **G0, include.** In the Metal block at `generate.cpp:108-110`, add `#include "../../metal/src/engine/window_batch.h"`.
- **G1, `--batch-mtp` refusal.** In the `why` chain (`:4491-4514`), after `: !o.serve ? "it needs --serve" : nullptr;` (`:4498`), under the guard: `if (why == nullptr) why = "the Metal batch windows run without slot drafts (phase 1)";`. `batch_groups` resolves to 1 already (`stages.empty()`).
- **G2, slot sessions** (`if (o.batch > 0)` block, `:4554-4600`). On Metal, replace the `for (size_t k ...)` loop (`:4558-4589`): no `cudaMalloc`, `session_init` or `session_zero`. The window holds the slots' state, and `session_zero` on a slot would reset sequence 0 (`session.cpp:148-157`) until C1 lands. The loop becomes:

```cpp
#if defined(STRATA_GPU_METAL)
        (void) bytes0;
        for (int b = 0; b < fit; ++b) {   // shells carved like the main session (Verifier::init_slots compares the carve)
            auto u = std::make_unique<strata::core::SessionState>();
            u->max_cells = ss.max_cells; u->k = ss.k; u->layer_lo = ss.layer_lo; u->layer_hi = ss.layer_hi;
            u->qsa_ord0 = ss.qsa_ord0; u->gdn_ord0 = ss.gdn_ord0;   // qsa_alloc/gdn_alloc 0: no buffers
            bslot_ss[0].push_back(std::move(u));
        }
        std::fprintf(stderr, "strata generate: --batch: %d slot sequences asked of the Metal window (%.2f GiB each at %lld cells; "
                             "how many fit is decided when the window is up)\n", fit,
                     (double) strata::metal_engine::window_seq_bytes(ss.qsa_states[ss.qsa_primary()].max_cells) / 1073741824.0,
                     (long long) ss.qsa_states[ss.qsa_primary()].max_cells);
#else
        ... today's loop, unchanged ...
#endif
```

  The CUDA-only "slot sessions take %.2f GiB of VRAM" print (`:4596-4598`) goes under `#if !defined(STRATA_GPU_METAL)`.
- **G3, after the `init_slots` block** (`:7975-7987`), under the guard:

```cpp
        if (o.batch > 0) {   // EN2: as many slot sequences as fit (window_init_slots) - the window's count too
            const int got = std::min(ver.n_slots(), strata::metal_engine::window_slots());
            if (got < o.batch) {
                ... "%d slot sequences fit in memory" (or, when the verifier holds more than the window, "the Metal
                    window holds %d slot sequences (the verifier %d: batch slots not built in this engine)") ...
                o.batch = got < 2 ? 0 : got;
                if (ver.n_slots() <= got) { if (o.batch == 0) bslot_ss.clear(); else bslot_ss[0].resize((size_t) o.batch); }
            }
        }
```

  - `window_slots()` (corrected after the G1/P1 review): before V1, `Verifier::init_slots` takes the CUDA path through the shims on Metal, so `ver.n_slots() == o.batch` while the window has no sequence; the stub `window_seq_copy` then fails every admission and a concurrent request ended at its first token (`BADM 0`). With the window's count, a build without V1 turns `--batch` off instead. With V1 the two counts are equal. A verifier that kept slots the window lacks keeps its shells (no buffers), so its `slots_` never dangles.

  - With fewer than 2, the window allocated nothing and no `Seq` holds an owner, so clearing leaves nothing dangling.
  - With 2 ≤ got < asked, only sessions no `Seq` owns are freed.
  - This runs before `bs` is sized (`:9843`) and before INFO (`:9596`).
- **G4, `copy_to_slot`** (`:9871`). First statement, under the guard: `return strata::metal_engine::window_seq_copy(0, b + 1, (int64_t) ids.size(), e);`. `batch_mtp` is off on Metal.
- **G5, `copy_from_slot`** (`:9912`). After the `upto` line and the `stage_parts` check (`:9913-9914`), under the guard:

```cpp
            if (at != nullptr) {
                if (!strata::core::conversation_checkpoint_restore(*at, ss, g, e)) return false;   // seq 0: GDN, PLE, tails, dead, ple_prev
                return strata::metal_engine::window_seq_copy_kv(b + 1, 0, upto, e);
            }
            return strata::metal_engine::window_seq_copy(b + 1, 0, upto, e);
```

  On Metal today both copies are silently wrong: `conversation_checkpoint_*` save and restore sequence 0, and `conversation_kv_*` move the unused `QsaState` pools.
- **G6, `BGENI` refusal.** In the BGEN parse (`:10355-10368`), right after `const bool bimg = line.rfind("BGENI ", 0) == 0;` (`:10356`), under the guard: `if (bimg) { std::printf("ERR BGENI: the Metal batch slots take text only (a request with pictures runs on the solo path)\n"); std::fflush(stdout); continue; }`.
  - The prefix is `BGENI:`, not `BGEN:`, so the server's #1994 retry (`server.py:1659`, `str(e).startswith("BGEN:")`) does not treat it as a slot conflict.
  - With P1 the server never sends BGENI to this engine.
- **G7, INFO.** Immediately before `std::printf("INFO logit_bias=1 ...` (`:9596`), under the guard:

```cpp
            if (o.batch > 0) {   // EN2: the server merges every "INFO " line before READY (server.py:839-842; digits -> int)
                const char* sa = std::getenv("STRATA_METAL_SOLO_AGAIN");
                std::printf("INFO batch_vision=0 solo_again=%d\n", sa != nullptr && sa[0] != '\0' && std::atoi(sa) == 0 ? 0 : 1);
            }
```

  The shared INFO printf (`:9596-9616`) is not touched, so its CUDA text stays byte-identical. `STRATA_METAL_SOLO_AGAIN` defaults to 1 (unset or empty: 1; only a value that reads as 0 turns it off). E1 measured it (7.7, review finding 7d): the long request's tail at 114.8 tok/s going back to the solo path against 83.5 staying in its slot, so the default stays 1.
- **G8, adaptive tier check.** `batch_step` runs:
  - `apply_pending(false)` (`:9994`);
  - the `--adapt-async` tick `if (ajob && !in_prompt_read)` (`:9999-10004`);
  - `adapt()` when `!drive.d.usage.empty()` (`:10037-10038`).

  `usage` is assigned only `if (o.adapt_every > 0 && o.adapt_swaps > 0 && !all_experts_resident)` (`:8672-8673`), and Metal maps every expert (`o.mmap_experts = true`, `:2769`). G1 logs once whether `drive.d.usage` is empty on Metal. If it is not, guard the `adapt_run.th` start and the tick with `#if !defined(STRATA_GPU_METAL)`.
- **G9, prompt pieces (1.6).** In `read_part`, `:11589`:

```cpp
#if defined(STRATA_GPU_METAL)
                    int64_t r = std::min(b0, q + piece);
                    // EN2: no last piece shorter than the window's prompt path takes (it would run as decode windows:
                    // other kernels than the same rows read in one call without --batch)
                    if (r < b0 && b0 - r < strata::metal_engine::window_prompt_min_rows()) r = b0;
#else
                    const int64_t r = std::min(b0, q + piece);
#endif
```

- **R1, `src/prefill/prefill.cpp`.** Add `#include "../../metal/src/engine/window_batch.h"` in the Metal block (`:103-111`). At `:1379`:

```cpp
#if defined(STRATA_GPU_METAL)
int64_t Prefill::chunk() const {   // EN2: the window's own prompt chunk, so --batch pieces fall on its boundaries
    const int64_t c = strata::metal_engine::window_prompt_chunk();
    return c > 0 ? c : impl_->T;
}
#else
int64_t Prefill::chunk() const { return impl_->T; }
#endif
```

  Its only caller is `generate.cpp:11585`, and it matters only when `batch_read_piece` returns a piece (`--batch > 0`), so solo reads are unchanged. When the hooks return 0 (`STRATA_METAL_PROMPT=window`, streamed with `STRATA_METAL_PROMPT_GEMM=0`, or the S0 stubs) `impl_->T` is 1024 on Metal (1.6), not 8192.

### 3.9 `src/core/session.cpp`

In `session_zero`'s Metal branch (`:148-157`), replace `strata::metal_engine::window_reset();` with:

```cpp
    { const int q = strata::metal_engine::window_seq_of(&s); std::string e;
      if (q > 0) { if (!strata::metal_engine::window_seq_reset(q, e)) { log "slot sequence q reset refused: e"; abort(); } }
      else if (!strata::metal_engine::window_reset()) { log "sequence 0 reset refused: a batch window is not committed"; abort(); } }
```

Keep the `ple_prev` and `ple_token` lines. -1 (unknown, or the window not up yet, as at `generate.cpp:4427`) and 0 keep today's behaviour exactly. Add the include to the Metal declarations block at `:140-146`, and declare `bool window_reset();` there.
- **`window_reset` returns `bool`** (review finding 5): `true` when the window is not up (nothing to reset) or after `reset()`; `false` while a batch window is uncommitted (`reset()` refused). `session_zero` cannot report an error, and going on would reset the session's own half (`ple_prev`, `ple_token`) over the window's old state, so the refusal aborts, as the slot branch already does. No driver path reaches it (1.3's pending guard); self-test M checks that the hook reports the refusal.
- **The `q > 0` branch is dead on Metal** (review finding 7c): G2 gives the slot sessions no `session_zero` (`generate.cpp:4563-4565`: shells carved like the main one, no buffers), and slot resets go through `window_seq_reset` and `window_seq_copy` directly. `window_seq_of(&s)` is therefore 0 or -1 in `session_zero`; the branch stays as a guard so that a later caller resets the right sequence.

### 3.10 `src/core/conversation_state.cpp` (sequence-aware checkpoints)

- In `conversation_checkpoint_save`'s Metal branch (`~:164-169`): `const int q = strata::metal_engine::window_seq_of(&ss); return q > 0 ? window_seq_checkpoint_save(q, c, error) : window_checkpoint_save(c, error);`.
- In `conversation_checkpoint_restore`'s Metal branch (`~:187-194`): the same dispatch, then the existing `ple_prev` lines.
- Add the include in the Metal block at `:155-162`.

Today both branches ignore `ss` and act on sequence 0.

### 3.11 Conversation cache on Metal (separate optional step CC; not needed for batch acceptance)

Metal ships with `conversation_cache_mib = 0` (`generate.cpp:634`), so the host-side conversation cache is off unless
the engine gets `--conversation-cache-mib N` (with `--conversation-cache-slots`, default 4); slots do not use it then.

Two earlier items landed in #2502 (`17461ae`):
- B1, the Mach memory reading in `sample_host_memory` (`conversation_memory.cpp:293`, `#elif defined(__APPLE__)`);
- B5, the "metal" fingerprint (`generate.cpp:8185`).

The other three landed together on `mb-cc` (CC), so the cache can be turned on:
- **B2 (landed).** Every sequence's checkpoint (`Window::checkpoint_save/restore` for sequence 0,
  `seq_checkpoint_save/restore` for slots) now has the portable sizes `conversation_state_sizes` expects: 1536 B of
  tails per QSA layer (the indexer tail's slots 0..2) and 4 B of `block_pos` per layer.  Slot 3 is not kept: `qsa_prep`
  writes it at a block's last cell before it pools the block, the only read, so dropping it is bitwise safe.
  `block_pos` is CUDA's `idx_block_pos`, `(n/4 - 1)*4` for `n = ids.size() >= 4`, else 0; the Metal kernels keep no such
  counter, so it is written for the layout and never read back.  Restore requires those sizes.  The batch self-test
  (5.2) checks the sizes and `block_pos` (step D) and compares tail slots 0..2 after a checkpoint restore (step G).
- **B3 (landed).** `MtpDrafter::load`'s Metal branch makes the drafter's `st_` a descriptor (INT8, unstreamed, the
  main state's cell count) and registers it with `window_mtp_kv_bind`; the snapshot functions map it to the window's
  draft-layer K/V (`mkq_/mvq_/mksc_/mvsc_`).  Nothing else reads `st_` on Metal.
- **B4 (landed; the spec's "(RM)" was wrong).** The window's K/V is already the INT8 snapshot layout byte for byte
  (int8 codes `[cell][kv head][256]`, fp16 scales `[cell][kv head][4]`, pooled indexer keys f32 `[row][128]`), so no
  reformatting is needed, only a mapping: `window_kv_of(state)` (window_batch.h) returns the window buffers behind a
  QSA state the window holds (the main session's, a slot owner's, or the bound draft state), and
  `conversation_snapshot.cpp`'s `layout`, `valid` and `pools` describe such a state as an unrotated INT8 state over
  those buffers (`#if defined(STRATA_GPU_METAL)` only).  Every K/V snapshot function (save with retained reuse,
  validate, restore, source, verify, part sizes) then moves the window's bytes.  The window's pooled buffer has no spare
  row past `MAXC/4 + 2`; the spare row is never read on Metal (`qsa_score` uses the dead key directly).
- **Driver (Metal block of `copy_from_slot`).** A lone slot returning to sequence 0 (or a slot that holds the start of a
  prompt) rewrites sequence 0's cells, so K/V retained from an earlier restore is no longer what it was:
  `conversations.limit_reuse(0)` keeps the next park from reusing it.  (The CUDA path has the same exposure; it is left
  unchanged, the CUDA text must stay byte-identical.)

- **Memory (CC review, below).** The cache's budget is part of the engine's memory plan: `generate.cpp` passes
  `--conversation-cache-mib` to the window (`set_host_reserve`) before the model loads, and `arena_budget.h` counts it
  as if the process held it already (`ArenaMem::host_reserve`): the streaming arena is that much smaller, the batch
  slots' sums (resident, anonymous and the RAM term, 1.5) include it, and the choice between a resident pack and
  streaming adds it to the 12 GiB beside the pack.  The user's shape as estimated in 1.5 (Q2_0 wrapped, 8 slots) still fits with a 16 GiB
  cache: 72.1 GB resident of 96.2, 39.1 GB anonymous of 82.5.  UD-Q4_K_XL with a 16 GiB cache streams (112.6 GB >
  96.2), and the engine says why.  The admission reading on Metal counts only the file cache above the floor macOS
  keeps (`vm.vm_page_filecache_min`).  Memory an eviction frees stays in the process on macOS (the allocator keeps it
  for reuse), so the reading does not rise; the admission credits it to the incoming snapshot, which reuses it.  With
  the cache off, the plan is the same bit for bit (`arena_budget_test` case f).

Check: `metal/tools/batch_e2e.py convcache` with the config LocalLane runs (the stage is described in its docstring).

### 3.12 `serve/server.py` and `metal/setup_mac.py`

**`server.py`**. The INFO-gated parts (`solo_waiting`, the picture wait, `solo_again`) change nothing for CUDA engines, whose INFO has neither key. The streamed busy handling below (`_busy_error`) is not Metal's own (review finding 6): a `GpuBusy` raised after a streamed answer's 200 and SSE headers ends the stream with the error event for every engine, and the #1994 BGEN-refusal path that raises it (`BGEN_REFUSALS_MAX` refusals, then `GpuBusy(retry_after=5)`) runs for any engine with `--batch`. Before, that path wrote a second HTTP response into the stream on CUDA too. `serve/test_parallel.py` checks it for a CUDA-style engine that keeps refusing a streamed request's BGEN (`test_a_cuda_engine_refusing_a_streamed_request_for_good_ends_the_stream_with_the_hint`) as well as for the mocked picture wait.

- In the `slot_cv` init block (`:938-944`): `self.solo_waiting = 0   # EN2: requests with pictures waiting for the slots to drain (batch_vision=0)`.
- New helpers:

```python
    VISION_SOLO_WAIT_S = _seconds_env("STRATA_VISION_SOLO_WAIT_S", 300.0)   # a bad value ("5m"): 300 and one warning; >= 1 s

    def _vision_batched(self) -> bool:
        """EN2: the engine's batch slots take requests with pictures (BGENI).  The Metal engine says batch_vision=0
        on an INFO line of its own (the INFO parser makes digits ints)."""
        return (self.info or {}).get("batch_vision") != 0
```

- **`pick_slot` (`:1807`).** First statement: `if getattr(self, "solo_waiting", 0) > 0: return None`. While a request with pictures waits for the slots to drain, no new slot is claimed: no new admission, no BYIELD reservation, no promotion.
- **`_may_go_solo` (`:1462-1469`).** Also return False when `getattr(self, "solo_waiting", 0) > 0` or `(self.info or {}).get("solo_again") == 0`. The INFO value is an int, so compare with int 0.
- **`generate_batched` (`:1477`).**
  - Locals: `vsolo = bool(embeddings) and not self._vision_batched()` and `vwait = False`.
  - At the top of the outer `while True:`, right after the `if not holding:` re-take of the control lines:

```python
                if vsolo:
                    with self.slot_cv:
                        busy = any(self.slot_busy)
                        if busy and not vwait:
                            vwait = True
                            self.solo_waiting += 1
                    if busy:
                        # the slots take text only here: wait for them to drain WITHOUT the control lines (a read parked
                        # by BYIELD holds a slot and needs them to go on; holding them here would deadlock)
                        self.ctl.release()
                        holding = False
                        since = beat = time.monotonic()
                        while True:
                            with self.slot_cv:
                                if not any(self.slot_busy):
                                    break
                                self.slot_cv.wait(timeout=1.0)
                            if cancel.is_set():
                                return
                            if time.monotonic() - since >= self.VISION_SOLO_WAIT_S:
                                raise GpuBusy("the engine's batch slots take text only and are still busy; a request "
                                              "with pictures runs alone - try again in a moment", retry_after=5)
                            if time.monotonic() - beat >= 10.0:
                                beat = time.monotonic()
                                yield None
                        continue                                # take the control lines again and look again
```

  - The `alone` test (`:1514-1515`) becomes `alone = not any(self.slot_busy) and (vsolo or (self.waiting == 0 and self.solo_waiting == 0))` and `if alone and (left > 1 or vsolo):`.
  - In that branch, before `_send`: `if vwait: with self.slot_cv: vwait = False; self.solo_waiting = max(0, self.solo_waiting - 1); self.slot_cv.notify_all()`.
  - The `_control` call (`:1537`) uses `stop_when=None if vsolo else others`, so a request with pictures is never STOPped and re-sent as BGENI.
  - **Picture waiters** (corrected after the G1/P1 review; the first version exempted only the picture request's own `stop_when`). `vsolo` is computed before the first `_take_control`, which takes `vision=vsolo`: such a request counts in `self.vision_waiting` as well as `self.waiting`, and its prompt length stays out of `wait_lens`. `others()` and the text `alone` test count `self.waiting - self.vision_waiting`, and `_shorter_waiting` never sees it. Otherwise a solo text request that is answering is STOPped and re-sent as BGEN (or its long read BYIELDs) for a request that will not take the slot, which then waits for that whole slot answer, decoded without MTP and with solo-again off. Now the picture's GENI follows the text request's DONE.
  - After its DONE, at the start of the `if slot is None:` block: `if vsolo: return`. It is never promoted to a slot.
  - In the `finally` (`:1746`), beside the `admit_wait` cleanup: `if vwait: with self.slot_cv: self.solo_waiting = max(0, self.solo_waiting - 1); self.slot_cv.notify_all()`.
- **Why this cannot deadlock:**
  - The waiter holds no control lines.
  - Slots drain at BDONE, which needs no control lines (`:1571-1575`).
  - A BYIELD-parked read already holds its slot and only re-takes the free control lines (`:1614-1624`).
  - New admissions only fail to claim a slot and wait without the lines, as today (`:1576-1611`).
  - Solo-again is off while `solo_waiting > 0`, so no slot holder turns into a control-line holder.
- **Why it cannot starve:** no new slot is claimed while it waits, and the wait is bounded by `STRATA_VISION_SOLO_WAIT_S` (default 300 s; a busy slot's answer can run longer than a minute at 8 rows), then `GpuBusy(retry_after=5)`. `GpuBusy` is already raised mid-generator on the BGEN refusal path (`:1664-1665`).
  - Not streamed, that is a 503 with `Retry-After: 5`. Streamed (any engine, see above), the 200 and the SSE headers are already out, so the stream ends with an error event that carries the hint: OpenAI `{"error": {"code": "server_busy", "retry_after": 5, ...}}` then `[DONE]`, Anthropic `event: error` with `overloaded_error` and `retry_after`, Responses `response.failed` saying "retry after 5 s". Before this, a mid-stream `GpuBusy` (the #1994 path too) fell through to the handler's outer 503 branch, which wrote a second HTTP response into the stream.
- **Cost:** while the request with pictures decodes alone (`stop_when=None`), text requests wait for the control lines, for at most its `max_tokens`.
- The server reads `--batch` from the engine args (`:899-902`). Everything else (`BT`, `BDONE`, `BADM`, `YIELDED`, `ERR`, INFO) comes from the shared `generate.cpp`.

**`setup_mac.py`:**
- `ap.add_argument("--parallel", type=int, default=None, help="EN2: up to N requests (2..8) decode together in the engine's batch slots")` in `main` (`:486-498`).
- After `cfg["env"] = ...` (`:674`): `carry_parallel(cfg, a.parallel, cfg_path)`: `--parallel N` (N >= 2) writes N, `--parallel 1` removes the key, and without `--parallel` a full setup (`--setup`, `--update`), which writes the config anew, keeps the earlier config's `"parallel"` and says so. The quick-start path (an installed setup) takes `--parallel N` into its config too (`set_parallel`). `--batch N` is an alias.
- The server's existing `parallel_args` (`server.py:2609-2630`, applied in `engine_args` `:2573` for every backend) turns it into `--batch N`. `engine_args` in setup_mac is unchanged. The default writes nothing, so the feature stays opt-in.

### 3.13 Build files

None:
- `window_batch.inc` and `window_batch.h` are not globbed (`metal/CMakeLists.txt:105` globs `src/engine/*.cpp`).
- `metal/tests/batch_rows_parity.cpp` is picked up by the test glob (`:41-47`, linked to `mtl_rt`).
- `arena_budget_test` exists already.

### 3.14 Docs

- **`docs/BATCHING.md`:** a "Mac (Metal)" section covering:
  - `"parallel": N` / `--batch N` and memory per slot (1.5), with the logged rule;
  - measured ms per window and aggregate tok/s at 1/2/4/8;
  - greedy only, no slot drafts, text-only slots (pictures run alone after the slots drain);
  - solo-again and `STRATA_METAL_SOLO_AGAIN` (default 1), and `STRATA_VISION_SOLO_WAIT_S`;
  - `STRATA_METAL_BATCH_SPLIT` (default 8, 3.5) and `STRATA_METAL_TAIL_REPAIR` (default on; 0 = the `17461ae` solo path);
  - test tooling only: `STRATA_METAL_TRACE` (one line per window), `STRATA_METAL_TRACE_ROWS` (every row's logits hash), `STRATA_METAL_KPROF_BATCH=S` (per-kernel profile of one S-row window; the answers after it are wrong), `STRATA_METAL_BATCH_SELFTEST`, `STRATA_METAL_SLOTS_FORCE`.
- **`docs/MAC.md`:** replace `:177` ("`--parallel` (batch slots) is not ported") with `setup_mac.py --parallel N` and the memory table.

---

## 4. Solo path: bitwise identical, same speed

What changes for solo:
- **Kernel output indices:** `t` becomes `t + 0`, a compile-time integer under specialization. Float operations are untouched.
- **`layer()`** calls `moe_half`, which pushes the same dispatches in the same order.
- **One bool test** (`bpending_`) at the top of `Window::run`, `prompt`, `prompt_chunk`, `mtp_prefill`, `mtp_draft`, `checkpoint_save`, `checkpoint_restore` and `reset`, and in `mtp_draft` / `mtp_prefill` the `R_` test (`batch_rows_in_R()`, never true without slots: `bwin_` stays -1).
- **`window_reset` returns `bool`**; `session_zero` aborts on `false`, which needs an uncommitted batch window (3.9).
- **The tail repair** (`48858ef`): the `tsnap_` copy before a head window with T > 1 and the repair in `commit()`. A deliberate solo-path change (the solo-identity rule at the top); `STRATA_METAL_TAIL_REPAIR=0` turns both off. The `ikr_` slice per QSA layer is layout only.
- **Two helper extractions with the same values:**
  - `prompt()`'s static C becomes `prompt_chunk_cap()`;
  - `prompt_gemm_init`'s C becomes `prompt_gemm_chunk(stream_)`.
- **New members and Metal-only branches** in `src/` that act only with `--batch`:
  - `Prefill::chunk()` is read only by `read_part`'s piece split, which runs only with `--batch`.
  - `session_zero` and `conversation_checkpoint_*` dispatch by `window_seq_of`, and -1/0 is today's path.

Nothing else in `run`, `finish`, `commit`, `fold`, the prompt kernels, MTP or the checkpoint byte layout changes.

Checks:
1. The existing synthetic tests pass unchanged: `gdn_parity`, `qsa_parity`, `gdn_prompt_parity`, `qsa_prompt_parity`, `fuse_parity`, `arena_budget_test` (plus its new cases).
2. `token_chain --graph` gives the same tokens and hashes as at `17461ae`, at 11.07 ms ±2%, with the same dispatch count. `prompt_chain` gives the same output.
3. A real-weight solo decode (`--serve` without `--batch`, greedy, 512 tokens on 3 prompts, one longer than 2048 tokens) is token-identical to a `17461ae` build with `STRATA_METAL_TAIL_REPAIR=0`. With the repair on, the MTP answers equal the no-MTP answers (the parity goldens `main-mtp` and `main-nomtp`, and the drafts conversation, where the `17461ae` MTP answer differs).
4. The CUDA/HIP text is byte-identical. The baseline is `17461ae`; against `296b59d` the check would also need `-U__APPLE__`, because #2502's `conversation_memory.cpp` branch is guarded by `__APPLE__`.

```bash
for f in $(git diff --name-only 17461ae -- src include); do
  diff <(git show 17461ae:$f | unifdef -USTRATA_GPU_METAL) <(unifdef -USTRATA_GPU_METAL $f) >/dev/null || echo "CUDA/HIP text changed: $f"
done   # must print nothing (files: verify.cpp, generate.cpp, prefill.cpp, session.cpp, conversation_state.cpp)
```

---

## 5. Build and test plan

Build from the Strata root:

```bash
PATH="$PWD/.venv/bin:$PATH" .venv/bin/cmake --build build-metal --target strata \
  gdn_parity qsa_parity gdn_prompt_parity qsa_prompt_parity fuse_parity arena_budget_test batch_rows_parity
```

Run each existing test with the arguments its file header documents. Run the server tests with `python -m unittest serve.test_parallel serve.test_slots serve.test_slot_alloc`.

### 5.1 New synthetic test `metal/tests/batch_rows_parity.cpp` (mtl_rt only, random data, under a minute)

It compiles `gdn.metal`, `qsa.metal` + `qsa2.metal`, and `msl/ple.metal` (path from `__FILE__`: `../src/engine/msl/ple.metal`), with the same prefixes as `window.cpp:441-444`.
- **GDN:** S = 8 sequences with random state, history, qkv, alpha, beta and z.
  - Reference: `gdn_step#1` (cm = 1, plane = MAXT*6144) per sequence into row 0 of its own XY buffer.
  - Batch: per-row dispatches with the offsets of 1.2 and `GDN_ROW0 = s` into one XY buffer.
  - XY row s (4 planes + sums), the state and `hist_out` must equal the reference bitwise. Repeat with plane = 0 (unfused).
- **QSA:** per-sequence random caches at positions {0, 3, 700, 2049, 2050, 2051, 2052, 9000}.
  - Reference chain: `prep` (n_tok 1); `score` + `topk2` only when `pos+1 > 2051`, otherwise identity `qids`; `attn`; `merge` with `n_tok` MAXT into row 0.
  - Batch chain: the same per row with offsets, `QSA_ROW0 = s`, and always score + topk2.
  - XQ rows, K/V cells, scales, tail, dead and pooled must be bitwise equal.
- **PLE:** `ple_conv_add` per row with offsets equals a solo t = 0 dispatch.

### 5.2 Engine self-test (real weights): `STRATA_METAL_BATCH_SELFTEST=1`

It runs inside `window_init_slots` (when at least 2 slots fit) and `_Exit`s with 0 for PASS or 3 for FAIL:

```bash
STRATA_METAL_BATCH_SELFTEST=1 timeout 900 build-metal/strata <args of the config> --serve --batch 8
```

It needs no client and takes under 10 minutes. P = slots/2 prompts of deterministic LCG tokens, with lengths {9, 64, 2040, 777}; 2040 crosses the 2051 selection threshold during decode.
1. **Prepare.** For each prompt: reset sequence 0, read the prompt with `run(T<=8, head=false)` + `commit(T)` windows, `seq_copy(0 → i+1)`, then `seq_copy(i+1 → P+i+1)` to make a pristine twin.
2. **Reference.** `seq_copy(i+1 → 0)`, then 56 solo steps of `run(1, head=true)` + `commit(1)`. Record each token and a 64-bit FNV hash of the `lm_` row.
3. **Batch S = P**, rows in order, 48 steps. The token and row hash of every row at every step must equal the reference.
4. **Interleave and lazy fold.** Copy twin P+1 into sequence 0. Run a T = 2 solo window (x0, ref token 0), then `commit(2)`, which leaves `pend_fold_` pending. Run one batch window on the other twins, then sequence 0 `run(1, ref token 1)`. Hashes must equal the reference. This also checks that T = 2 rows match T = 1.
5. **Order and sequence 0.** Batch over the twins in reverse order with sequence 0 as a row. Everything equals the reference.
6. **S = 1** on slot 1 for 8 more steps equals reference steps 48-55 (with 4 prompts; the check is relative to the step slot 1 starts from).
7. **Checkpoint.** `seq_checkpoint_save(q)`, one step, `seq_checkpoint_restore(q)`, and the step again gives the same hash.
8. **Pending guard.** After a `run_batch`, `run`, `prompt`, `checkpoint_save` and `seq_copy` each fail with the pending error, and `reset` logs and leaves state unchanged (hash check). `commit_batch` then clears it. Committed, `R_` still holds the batch rows: `mtp_draft`, and `mtp_prefill` with no prompt rows named, refuse with "R_ holds a batch window's rows" and change nothing (review finding 4). Step M also checks that the `window_reset` hook reports the refusal while pending (finding 5).
8c. **S = 3, 5, 6, 7** (W2 review): 3 windows each over a rotation of every sequence with a reference, equal to the reference; an S larger than that count is logged and not run.
9. **Timings.** Print ms per window at S = 1, 2, 4, 8 and for solo T = 1. Measured, not gated: other load moves them by 10-35%. After the first solo window `copy_logits_batch` is false and `R_` is the draft layer's again.

### 5.3 Real-weight end-to-end (new `metal/tools/batch_e2e.py`)

It starts `serve/server.py --engine strata --config <cfg>` with `"parallel": N` on a free port.
- Never use a live LocalLane port, and never stop the live engine.
- Before starting, check that free memory covers the second model plus the slots; refuse otherwise.
- Use `--deadline`: about 15 minutes by day; the soak runs at night.

Parity prompts share the same chat header and differ from the first content token, and each server first gets one throwaway request. That way every prompt read starts at the same reused prefix on both servers, and the prompt chunk boundaries match.

1. **Parity.** N = 2, 4 and 8 concurrent greedy requests (`temperature 0`, `max_tokens 256`; prompts of 50, 900, 1040 (1024+16), 2100, 8208 (4·2048+16 = 8·1024+16) and 20000 tokens). 1040 and 8208 leave a 16-row tail at both the 1024-row fallback chunk and the 2048-row window chunk, so they show the tail rule (G9) at work. Each output must be token-identical to the same prompt sent alone to a `--batch 0` server. The solo reference uses MTP `--spec 2`, so this also checks that MTP and batch outputs agree.
2. **Paths.** Exercise each of these and check outputs stay identical:
   - Park.
   - BYIELD: a 20K prompt, then a 50-token one arrives.
   - Solo-again.
   - Slot-cache second turn.
   - BSTOP or cancel mid-slot.
   - A request with pictures while slots are busy and a read is BYIELD-parked: it waits, then runs solo with no deadlock and no BGENI, and new text requests queue behind it.
   - A solo text request is answering when a request with pictures arrives: no STOP, no BYIELD, no BGEN; the picture's GENI follows the text request's DONE.
   - `STRATA_VISION_SOLO_WAIT_S=5` with a long slot answer: the client gets the GpuBusy error with retry-after 5 (not streamed: 503 + `Retry-After`; streamed: the error event's `retry_after`, 3.12).
   - Solo speed with `--batch 8` and no slot active against `--batch 0`, several runs each with the same prompts (the G1 runs saw about 79-93 tok/s against 104, already in S0; suspects: `ver.init` with `max_t = max(o.spec, o.batch)`, the 1024-row pieces, `share_pool` false with `--batch`).
3. **Throughput.** 1, 2, 4 and 8 clients with 256-token answers. Report aggregate tok/s and the engine's window ms. Targets are in 1.7.
4. **Solo-again against staying in the slot.** Two requests start together; one ends at 32 tokens and the other runs to 1024. Measure the long one's tail tok/s with `STRATA_METAL_SOLO_AGAIN=1` and `=0` (engine env, through the config's `env`). If solo-again is slower, flip the default in G7 to 0 and say so in the docs.
5. **Memory.** The process footprint after the first 20K-token prompt and at 8 busy slots stays under the cap `init_slots` printed. The log shows the prompt buffers made before the measurement.
6. **Night soak.** 30 minutes at mixed concurrency with no ERR lines and no footprint growth.

---

## 6. Steps and worktrees

`window_batch.h` is the contract. Step S0 lands it with stub hooks:
- `-1` / `false` with "metal window: batch slots not built yet";
- `window_seq_of` → -1, `window_slots` → 0, `window_prompt_chunk` / `window_prompt_min_rows` → 0.

With the stubs, every caller keeps today's behaviour.

After S0, these steps can run in separate git worktrees because they touch disjoint files:

| step | files |
|---|---|
| K1 | `metal/kernels/*` and the new test |
| V1 | `verify.cpp` |
| C1 | `session.cpp`, `conversation_state.cpp` |
| G1 | `generate.cpp`, `prefill.cpp` |
| P1 | `server.py`, `setup_mac.py` |
| W1 then W2 | `window.cpp`, `window_batch.inc`, `prompt_chain.inc`, `arena_budget.h` and its test |

W2 waits for K1 (the constant numbers 25 and 26 are fixed by this spec) and for W1. Every step builds `strata`, and solo stays working at each one, because the new paths act only with `--batch` on Metal. The step list is in the `steps` field.

---

## 7. Risks and handling

1. **Bitwise parity relies on row-independent kernels being invariant to T per row.** That covers gemv (default NR = 1; `:575-583` says the sums run in the same order for any NR), the MoE plan, `moe_gu` and `moe_down`, `gr_*`, and the head and argmax. The solo MTP path already relies on this for T = 2. Self-test steps 3 and 4 check it for S up to 8. If a row hash differs, find the first differing dispatch with per-layer dumps and pin that kernel's per-row order. "Same tokens" is not accepted as the fix.
2. **Deferred GDN fold against shared scratch.** Handled by `flush_fold()` in `run_batch` (after its last refusal, before its first scratch write) and at the start of `seq_copy` from sequence 0. Checked by self-test step 4.
3. **Command-buffer cache keys.** The batch cache is separate from `wcache_` and keyed by S. Row identity goes through `rb_`, whose vectors are never resized after `init_slots` (asserted in `run_batch`). Never key on sequence IDs. Patch positions on every run, including the first build.
4. **Uncommitted batch and other windows.** The `bpending_` guard sits in every Window member that runs a window or writes sequence 0, and in every sequence mutator (1.3); `window_reset` reports its refusal and `session_zero` aborts. `last_T_ = 0` makes a stray solo commit (and its tail repair) fail. `mtp_src_` is preserved for prompt pieces. After the commit, `R_` holds the batch rows until the next solo window, and the draft layer refuses to read them (1.3).
5. **Long contexts.** `pos[s] + 2 < max_cells_` is checked per row. `qsa_score` grows with each row's position, while attention is capped at 2051 cells. Measure S = 8 at 32K and 64K in E1, and add a target only after measuring.
6. **Memory.**
   - Per slot: about 1.06 GB at 64K cells and 1.99 GB at 128K.
   - Slots are allocated only while the rule in 1.5 holds (both caps when wrapped; the prompt buffers counted first; the n-gram reserve and a 1 GB margin). Fewer than 2 means `--batch` is off, and INFO `batch_slots` reports the count.
   - In streaming mode the arena shrinks by what slots hold, down to the 2 GB floor of the rule. Watch the hit rate.
7. **MTP and solo-again.**
   - Slots decode without drafts, so per-stream speed in a slot is below solo with MTP.
   - After solo-again, the drafter's K/V holds whatever sequence 0 read last, and none of the slot's tokens: `copy_from_slot` copies drafter K/V only under `batch_mtp` (`generate.cpp:9940-9951`), and `MtpDrafter::kv_restore` is a no-op unless `kv_mode == 2` (`mtp.cpp:1343-1345`). Acceptance drops; correctness does not, because verification is greedy.
   - E1 step 4 measures this, and the Metal INFO `solo_again` (`STRATA_METAL_SOLO_AGAIN`) switches it off in the server's `_may_go_solo` without touching the shared INFO text.
   - `--batch-mtp` is refused on Metal (G1). Phase 2 adds draft rows per slot, which needs a non-self-committing per-sequence GDN plus a per-row fold.
8. **Pictures.**
   - Slots are text-only in phase 1 (G6 and the server change). `g_mrope_host` and `g_embd_rows` are sequence 0's.
   - A request with pictures waits for the slots to drain, without the control lines, then runs alone. Its wait is bounded; text requests queue behind it.
   - Phase 2 adds a per-sequence M-RoPE table and buffer and a per-row `qsa_prep#mrope`.
9. **Prompt pieces beside slots.** Pieces are the window's own prompt chunk (2048 when wrapped), and a short tail is merged (1.6). A read's prompt kernels are then identical with and without `--batch`, and each stall is about 4x shorter than with 8192-row pieces.
10. **Real-weight tests on the user's Mac.** The live engine (sf) may hold the memory. Check free memory first, run long tests in the night window, and never stop the live engine without the user's OK.
11. **Adaptive tier calls in `batch_step`** (G8): verify they do nothing on Metal; guard them otherwise.

---

## Appendix A: corrections to the earlier design

- The head-row limit is `window.cpp:952` (not 1152) and needs no change: `max_t_ = 8` with `--batch 8` (`generate.cpp:7942-7943`, `std::max(o.spec, o.batch)`).
- `le_` stays -1 on Metal, so the window must advance `ple_prev` itself (1.3).
- Slot sessions have no PLE table; the main `ss_->ple` is used.
- `session_zero` on a slot resets sequence 0 today. It must not be called (G2), and it is made sequence-aware (3.9).
- `copy_to_slot` and `copy_from_slot` are silently wrong on Metal today rather than failing (G4, G5).
- `qsa_prep` in decode has no `QSA_NTOK` constant (`qsa_c()`, `:374`). Per-row dispatches use pipeline `"qsa_prep"`.
- The scores row stride is `MAXC/4+2`, because `max_cells_` is reassigned to MAXC at `:447`.
- `Window::commit` is at `:1442`.

---

## Review log

All 11 issues were checked against the code at `17461ae`. Every one is valid in substance and has been folded in. Where the proposed fix or a sub-claim was wrong, the line says so.

1. **[major] Memory rule leaves memory out — ACCEPTED, with corrections.**
   - Folded in: the rule is now `mem_reading()` + `slots_fit` in `arena_budget.h`, with both `resident_cap` and `footprint_cap` when wrapped, `arena_ple_reserve`, every term logged, and new `arena_budget_test` cases (1.5, 3.6).
   - Corrected: "`resident_cap` is not used anywhere" is inaccurate, since it is used through `resident_fits` (`arena_budget.h:137-142`, `stream.cpp:47`); this is immaterial.
   - The streamed floor is 2 GB, `stream_arena`'s low-hit-rate threshold, not the 1 GB `arena_budget` minimum, plus the 1 GB margin.
2. **[minor] `bpending_` guard is not where the spec says — ACCEPTED.**
   - The guard is now inside `Window::run`, `prompt`, `prompt_chunk`, `mtp_prefill`, `mtp_draft`, `checkpoint_save`, `checkpoint_restore`, and `reset` (log and return), and the `window_run` hook edit is dropped (1.3, 3.4.5).
   - A guard in `pc_chunk` is unneeded, because only `prompt()` calls it.
3. **[minor] `window_seq_of` dereferences null before the window exists — ACCEPTED.** All `g_the_window` hooks are now null/ready-guarded, and `window_seq_of` returns -1, which keeps today's path (section 2, 3.5).
4. **[minor] Wrong base commit — ACCEPTED.**
   - The spec is re-based on `17461ae`, with `generate.cpp` lines past `:8188` re-anchored (+6) and named by code text.
   - The `qsa_merge` gate is cited as `qsa.metal:365`.
   - B1 and B5 are dropped from CC as landed.
5. **[major] Prompt-chain buffers not counted — ACCEPTED for the wrapped model.**
   - `init_slots` calls `pc_setup(prompt_chunk_cap())` before measuring. This also avoids `pc_setup`'s re-allocation on growth.
   - The streamed half is REJECTED: `prompt_gemm_init`'s buffers live in the arena region (`window.cpp:2050-2060`), which is planned after the slots and already counts them.
6. **[major] 8192-row pieces and the short-tail kernel switch under `--batch` — ACCEPTED.**
   - `Prefill::chunk()` returns `window_prompt_chunk()` on Metal, and `read_part` merges a tail below `window_prompt_min_rows()`. That is 32 non-streamed and 64 streamed; the reviewer's 32 covers only the non-streamed path.
   - An 8208-token prompt is added to the E1 parity set (1.6, G9, R1).
7. **[minor] G3 leaks a 1-slot sequence and leaves dangling owners — ACCEPTED.** Fewer than 2 fit now allocates nothing and returns 0, and the Verifier clears `slots_`/`slot_sp_` (3.5, 3.7). The `window_free_slots` alternative is not needed.
8. **[minor] The guard does not cover every writer (duplicate of 2) — ACCEPTED,** with the same fix as issue 2.
9. **[minor] Baseline out of date; the unifdef check fails before any change — ACCEPTED.** The check now runs against `17461ae` with `-USTRATA_GPU_METAL`; against `296b59d` it would also need `-U__APPLE__`. B1/B5 are removed from CC.
10. **[minor] Stale drafter after solo-again — ACCEPTED as a performance risk; mechanism changed.**
    - Fix: a Metal-only INFO line `solo_again` (env `STRATA_METAL_SOLO_AGAIN`) read by `_may_go_solo`, and E1 measures solo-again against staying in the slot.
    - Rejected parts of the proposed fix:
      - setup_mac's `cfg["env"]` reaches the engine process only (`server.py:2797`), not the server's `os.environ`, which is where `STRATA_PARALLEL_SOLO` is read.
      - Reporting `slot_cache=0` would change the shared INFO printf text and the slot-cache semantics.
11. **[minor] Picture requests can starve — ACCEPTED, and a deadlock fixed with it.**
    - The original design waited while holding the control lines, which deadlocks with a BYIELD-parked read: its slot is busy and it needs those lines to go on.
    - The redesign:
      - releases the control lines while waiting;
      - counts the request in `solo_waiting`, which gates `pick_slot`, `_may_go_solo` and the text `alone` test;
      - bounds the wait with `STRATA_VISION_SOLO_WAIT_S`, then raises `GpuBusy(retry_after=5)`.
    - The default is 300 s rather than 60 s, because a busy slot's answer can take longer than a minute at 8 rows.

### G1/P1 implementation review (2026-10-15)

Corrections folded in above:
- 1.6 and R1: on Metal `impl_->T` is 1024 with `--prefill auto` (nothing lendable), not 8192; the tail cases are 1024k+1..31; W1's 2048-row pieces double each stall instead of cutting it by 4. 1040 joins the E1 parity set.
- 3.8 G3: shrink on `min(ver.n_slots(), window_slots())`, so a build without V1 turns `--batch` off instead of ending concurrent requests at their first token.
- 3.12: picture waiters stay out of `wait_lens` and out of `others()` (`vision_waiting`); `STRATA_VISION_SOLO_WAIT_S` is parsed defensively; a mid-stream `GpuBusy` ends the stream with a retry hint; a full setup keeps an earlier `"parallel"`.
- 5.3: the solo speed with `--batch 8` and no slot active is an E1 measurement (not verified in G1).

Also fixed while verifying, not raised by reviewers:
- `setup_mac.py` writes `cfg["parallel"]` and reuses `parallel_args`, instead of appending `--batch` in its own `engine_args`.
- `BCached` wraps the solo `Cached`, so `run_ds` runs it streamed or plain; `rec_ = nullptr` while building.
- The G6 refusal uses the `ERR BGENI:` prefix, so the #1994 slot-conflict retry does not swallow it.
- G7 prints a separate guarded INFO line instead of editing the shared INFO printf, which keeps the CUDA text byte-identical.

### Review of the batch slots and the tail repair (2026-10-15, after `eac9240`)

Seven findings, each checked against the code; six fixed in code or tests, one only partly reachable but hardened, and the spec corrected for all of them:
1. **[major] The tail repair (`48858ef`) changes the solo path — VALID; accepted as a deliberate fix, the rule amended.** The intro now says what is identical to `17461ae` (`STRATA_METAL_TAIL_REPAIR=0`) and what the repair guarantees instead (MTP answers equal no-MTP answers). `batch_layer` writes `ikr_` into the per-layer slices, so the repair no longer depends on a batch window leaving `last_T_ = 0`; the comment at `last_T_ = 0` says why it must anyway (1.3). Proof run: the `17461ae`-era goldens with the repair off, and the drafts conversation A (main) = B (repair off), C (repair on) = D (no MTP).
2. **[minor] `slots_fit` ignores `am.available` — VALID.** The RAM term (1.5, 3.6) and `arena_budget_test` case (e).
3. **[minor] An `init_slots` error exits the engine at startup — PARTLY VALID.** `pc_setup` cannot fail today (`Context::alloc` exits instead), so the path is unreachable; hardened anyway: a refusal returns 0 and `--batch` is off. -1 is for programming errors only (section 2).
4. **[minor] `run_batch` refusals are not side-effect free — VALID.** The PLE gather moved before `flush_fold` and the `R_` writes; `mtp_draft` and `mtp_prefill` (no rows named) refuse while `R_` holds batch rows (1.3, 3.5, self-test 8 and 9).
5. **[minor] `session_zero` half-resets while a batch window is pending — VALID.** `window_reset` returns `bool`; `session_zero` aborts on the refusal (3.9, self-test M).
6. **[minor] The streamed busy handling applies to CUDA engines too — VALID.** The 3.12 header is corrected, and `test_parallel` drives a CUDA-style engine that refuses a streamed request mid-stream.
7. **[minor] The spec is wrong in places — VALID.** (a) `Verifier::run` clears `last_batch_` only on success (3.7 item 2); (b) `copy_logits` tries the batch rows first, then the solo rows (3.7 item 6, 1.3); (c) `session_zero`'s `q > 0` branch is dead on Metal (3.9); (d) `STRATA_METAL_SOLO_AGAIN` defaults to 1, as E1 measured (3.8 G7); (e) `STRATA_METAL_BATCH_SPLIT` / `run_graph_split`, `STRATA_METAL_KPROF_BATCH` and `STRATA_METAL_TRACE_ROWS` are described (3.5, 3.14).

### The seven findings checked again in the code (2026-10-15, `mb-e1fix` at `7bfc43d`)

Each finding above, in order, read in the code rather than the spec. All seven were already handled by `af80c95` to `7bfc43d`, so this round changed no code:
1. Tail repair: `batch_layer` and `layer()` write the raw indexer keys at the same `qi * MAXT * 128` slice of `ikr_` (12 slices are allocated). A batch window still leaves `last_T_ = 0`. With `STRATA_METAL_TAIL_REPAIR=0` the solo path takes no snapshot and does no repair.
2. `slots_fit` has the RAM term (`91b8fa7`). `arena_budget_test`, built with clang++ and run on the CPU, passes every case, (e) included.
3. Every memory outcome in `init_slots` returns a count (`dcb6662`), and -1 is left only for programming errors. Left as is: `mtl::Context::alloc` exits the process (exit 4) when Metal refuses a buffer, so neither the slot loop's null check nor the `pc_setup` refusal can happen today.
4. In `run_batch`, the PLE gather is the last step that can refuse, and it runs before `flush_fold` and the `R_` writes. `fold` reads the GDN inputs and state, not `emb_`, so this order is safe. `mtp_draft` and `mtp_prefill` refuse while `R_` holds batch rows. The driver never meets that refusal, for two reasons. First, both solo loops start with a T=1 window and draft only right after a window and its commit. Second, batch windows run only between prompt pieces, and those pieces name their own drafter rows (`mtp_src_`).
5. `session_zero` aborts when `window_reset` refuses (`6526d41`). Without slots, `window_reset` resets and returns true, as before.
6. The streamed busy handling stays on for every engine. At `17461ae`, a `GpuBusy` raised after the 200 fell through to `_json(503)`, which wrote a second HTTP response into the SSE stream on CUDA too. No answer changes. `serve/test_parallel.py` (fake engine, CPU): 43 tests pass.
7. The spec's (a)-(e) match the code.

`strata` builds (Release, nice 19, `-j 4`). The unifdef check against `17461ae` prints nothing for every changed file under `src/`. The files under `metal/` are not part of the CUDA/HIP build. Still to run on the real weights: the engine self-test (5.2: `7ae1c05` and `6526d41` changed its steps 8, 9 and M), and the `batch_e2e.py` stages parity, paths, soloagain, drafts, agent, solospeed and throughput.

### CC review (2026-10-15)

Two findings on `mb-cc`, both fixed:
1. **[major] The memory plan did not count the conversation cache.** The streaming arena was sized to the footprint cap
   as if the cache took nothing, and the cache's only guard, the 2560 MiB free-memory floor, was read against a macOS
   figure that counted file cache macOS keeps (its floor here is 24.8 GiB, against 9.6 GiB of file-backed pages when
   checked: the old reading said 30.5 GiB available, the new one 20.9).  Fixed in both places (3.11, "Memory"): the
   budget is a host reserve in every rule of `arena_budget.h` and in `ExpertStream::wanted`, and the reading counts
   only the file cache above that floor.
2. **[minor] An eviction did not raise the reading on macOS,** so the admission loop could drop every parked
   conversation and still refuse the park.  Measured on this Mac (CPU only): after freeing 32 segments of 16 MiB the
   process footprint stayed at 514 MiB, `malloc_zone_pressure_relief` gave back 0 bytes, and the next 32 segments reused
   the same memory.  The loop now credits the bytes it freed that the reading did not show (freed less what the
   reading rose by since before `make_room`), and asks macOS only for the rest of the snapshot.  A Metal-only line says
   when that credit decided a park.
`generate.cpp` and `conversation_memory.cpp` pass the unifdef check against `17461ae`; the engine builds;
`arena_budget_test` passes.  Not run on the real weights: before merging, `batch_e2e.py convcache` (no "skip parking"
from the stricter reading), `throughput` (the slot caps and footprints with the cache off), `parity` and `solospeed`.

### Merge of `mb-e1fix` and `mb-cc` (2026-10-15)

`slots_fit` keeps both changes: the RAM term (review finding 2 above) and the cache's host reserve (CC review, finding
1).  The reserve is in `add`, so the resident, anonymous and RAM terms each count it once.  In the RAM term it is on
the needed side (`n*per + ple (+ 2 GB) + 1 GB + reserve <= available - keep`), not also taken off `available`:
`init_slots` reads memory at startup, before the cache holds anything, so the reading does not contain it.  This is
how `arena_budget`'s own RAM term counts it.  The `init_slots` log names the cache in the RAM term too.  The cache's
`arena_budget_test` cases are now (f); the new case (g) checks both together.
