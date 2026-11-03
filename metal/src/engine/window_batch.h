// metal/src/engine/window_batch.h - batch slots in the Metal decode window (EN2): one Window, several sequences.
//
// Sequence 0 is the window's own running state (window.cpp members gst_, ghist_[2], kq_, vq_, ksc_, vsc_, tail_, dead_,
// pooled_, pleHist_, hp_; owned by the main SessionState).  Every solo window, prompt read, MTP round and conversation
// checkpoint keeps working on it exactly as before.  window_init_slots adds sequences 1..n, one per batch slot (the
// driver's slot b is sequence b + 1), each with its own copy of that state.  A batch window runs one token of each of S
// distinct sequences as S rows: the weights are read once, and each row's arithmetic is a solo one-token window's
// (bitwise: same kernels, same per-row order).
//
// Threading: every function runs on the engine's main thread (the one that calls window_run / window_commit); none is
// reentrant.  Each returns with the GPU idle (the window's command buffers are synchronous), so host copies between
// calls are safe.  Errors: false (or -1) with `err` set, and nothing changed, unless a comment says otherwise.
//
// The window not up: the functions without a `w` act on the process's one window (window.cpp g_the_window) and first
// check that it exists and is initialized; before that window_slots returns 0, window_seq_of -1 (so a caller keeps
// today's sequence-0 behaviour - session_zero runs long before the window exists), window_prompt_chunk and
// window_prompt_min_rows 0, and the bool functions false with "metal window: not up".
//
// A batch window not committed yet (window_batch_pending): every Window member that runs a window or writes sequence 0
// refuses with "metal window: a batch window is not committed" (run, prompt, prompt_chunk, mtp_prefill, mtp_draft,
// checkpoint_save, checkpoint_restore; reset logs and does nothing; commit fails as it does after any batch window), and
// so does every function here that changes state, except window_commit_batch.
//
// Included only under STRATA_GPU_METAL (src/ files: #include "../../metal/src/engine/window_batch.h"); the CUDA and HIP
// builds never see it.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::core {
struct SessionState;
struct ConversationCheckpoint;
struct QsaState;
}  // namespace strata::core

namespace strata::metal_engine {

/// The most rows a batch window holds (window.cpp MAXT; equal to strata::kernels::kVerifyMaxT).
inline constexpr int kBatchMaxRows = 8;

/// Bytes one slot sequence holds when the window was given `max_cells` (the session's
/// qsa_states[qsa_primary()].max_cells, the value window_init receives).  Pure arithmetic, no window needed:
/// 36*(4*128*48*128 + 2*4*10240*3) + 12*(2*MAXC*512 + 2*MAXC*16 + 2048 + 512 + 512*(MAXC/4+2)) + 4*9*10240 with
/// MAXC = max(4096, (max_cells+64)/4*4+64): 1,055,459,328 at 65,536 cells.
uint64_t window_seq_bytes(int64_t max_cells);

/// Allocate up to min(slots.size(), kBatchMaxRows) slot sequences (sequence q belongs to slots[q-1]), once, after
/// window_init.  How many: as many as the memory rule allows (arena_budget.h slots_fit; every term is logged):
///  - the model wrapped: the prompt buffers are first made at the full prompt chunk (pc_setup, unless
///    STRATA_METAL_PROMPT=window) so they are counted; then both
///      allocated + n*per + n-gram reserve + 1 GB <= resident_cap, and
///      max(process footprint, allocated - wrapped packs) + n*per + n-gram reserve + 1 GB <= footprint_cap;
///  - the model streamed: footprint_base + n*per + n-gram reserve + 2 GB (the least arena worth running) + 1 GB <=
///    footprint_cap (the prompt buffers live in the arena, which is planned after the slots and counts them);
///  - and in both, what macOS can give now (arena_avail; a co-resident program counted): n*per + n-gram reserve
///    (+ 2 GB streamed) + 1 GB <= available - keep (arena_keep, as the arena's own RAM term); an unknown reading
///    (0) skips this term.
/// The n-gram reserve is arena_ple_reserve: the mapped table's bytes with --ple-io mmap|ram, else 0.5 GB.  The
/// conversation cache's budget (set_host_reserve, --conversation-cache-mib) is added to every sum, the RAM term's too.
/// STRATA_METAL_SLOTS_FORCE=1 skips the rule.  Fewer than 2 fit: nothing is allocated, no owner is kept, and it
/// returns 0 (the driver then turns --batch off).  New sequences are zeroed; each owner's ple_prev = {-1, -1},
/// ple_token = -1.
/// Returns the number allocated (0, or 2..min(slots.size(), 8)), or -1 with err for a programming error only (window
/// not initialized, called a second time, a null slot, a slot given twice or the main session as a slot): every
/// memory outcome (the rule, a prompt-buffer refusal, an allocation that falls short) is a count, 0 at worst.
/// With STRATA_METAL_BATCH_SELFTEST=1 and at least 2 allocated it runs the batch self-test and exits the process
/// (0 PASS, 3 FAIL).  `w`: the Verifier's window handle (window_create()).
int window_init_slots(void* w, const std::vector<strata::core::SessionState*>& slots, std::string& err);

/// A2 (opt-in, STRATA_METAL_CC_YIELD=1 with a conversation cache): at start the cache gives way to the slots.  The rule
/// above runs with the cache's reserve at its floor (STRATA_METAL_CC_FLOOR_MIB, default 2048, at most the budget); the
/// cache then gets what the three terms leave beside the slots made, at least the floor and at most
/// --conversation-cache-mib (arena_budget.h slots_fit_cc; one log line says how many slots, how many MiB and why).
/// window_init_slots sets the host reserve to it (a streamed arena, planned after the slots, counts that).  Returns
/// that budget in MiB, or -1 when window_init_slots did not decide it (the switch off, no cache, not run yet): the
/// driver then keeps the budget asked.
int64_t window_cc_budget_mib();

/// The number of slot sequences (0 when none, or when the window is not up).  With elastic slots: the table's size
/// (the range), present or not (window_slots_present).
int window_slots();

/// The sequence a session's running state lives in: 0 for the main session the window was initialized with, q for
/// the owner of slot sequence q, -1 for any other session or when the window is not up (a caller then keeps today's
/// sequence-0 behaviour).  Elastic slots: the session of a slot that is not present aborts the process (a caller
/// would otherwise run it as sequence 0's; METAL_ELASTIC_B_SPEC.md R12).
int window_seq_of(const strata::core::SessionState* ss);

/// Elastic slots (STRATA_METAL_SLOTS_ELASTIC=1; docs/METAL_ELASTIC_B_SPEC.md; in B1 the self-test alone uses them).
/// Without the switch: window_slots_elastic false, every slot present, window_slot_add / _retire -1, window_slot_room
/// false, each with err set.
struct ElasticIn;     // arena_budget.h
struct ElasticPlan;
bool window_slots_elastic();
bool window_slot_present(int seq);   // 1..window_slots(): its sequence exists now
int window_slots_present();
/// Slot sequence seq made (its buffers from Metal, the K/V not cleared, the state zeroed): 1; 0 when Metal had no
/// memory for it (nothing changed; no add for STRATA_METAL_SLOTS_REFUSAL_BACKOFF_S); -1 an error (no such slot, present
/// already, a batch window pending).  The caller has checked the room (window_slot_room).
int window_slot_add(int seq, std::string& err);
/// Slot sequence seq's buffers given back: 1; -1 an error (absent, no such slot, a batch window pending).
int window_slot_retire(int seq, std::string& err);
/// The run-time reading and the ledger (arena_budget.h elastic_plan): the caller sets in's cache fields, idle and us;
/// the window the rest.
bool window_slot_room(ElasticIn& in, ElasticPlan& plan, std::string& err);
/// B5 (docs/METAL_ELASTIC_B_SPEC.md 6.1, 6.4, R8; elastic slots only): macOS's memory-pressure events, a dispatch source
/// (MEMORYPRESSURE: NORMAL | WARN | CRITICAL) on a private serial queue, registered once.  Its handler stores the level
/// in an atomic and calls `wake` (the driver's input condition variable), nothing else.  window_slot_room's level is
/// then the max of kern.memorystatus_vm_pressure_level, the last event's and the sim file's.  Test only, with
/// STRATA_METAL_SLOTS_SIM: each change of the sim file carrying "event <1|2|4>" calls the same handler with that level.
/// false with err when the slots are not elastic or the source cannot be made.
bool window_pressure_watch(std::function<void()> wake, std::string& err);
int window_pressure_event_level();      // the last event's level (1, 2, 4), 0 before the first or without the source
uint64_t window_pressure_events();      // the events so far (the tick runs at once when this moved)
double window_pressure_event_age_ms();  // ms since the last event; < 0 before the first

/// Sequence `to_seq` becomes a copy of `from_seq` holding cells [0, upto).  Copied:
///  - the GDN states;
///  - the current conv history, from.ghist[from.hp] into to.ghist[to.hp];
///  - the PLE history;
///  - each QSA layer's indexer tail and dead key;
///  - the K/V cells and their scales, cells [0, upto);
///  - the pooled indexer rows [0, min(MAXC/4+2, upto/4+1));
///  - the owner's ple_prev (and the destination owner's ple_token = -1).
/// Pre: the window up, from_seq != to_seq, both valid, 0 <= upto < the window's cell count, no uncommitted batch window.
/// From sequence 0: its pending lazy fold is applied first.  Into sequence 0: the pending fold is dropped (the state is
/// replaced) and its last window is forgotten, so a solo commit before the next window fails.
bool window_seq_copy(int from_seq, int to_seq, int64_t upto, std::string& err);

/// Only the positional part of window_seq_copy: K/V cells and scales [0, upto) and pooled rows
/// [0, min(MAXC/4+2, upto/4+1)).  The GDN, PLE, tail and dead state is not touched, and neither is ple_prev.  Use it
/// after restoring a conversation checkpoint into `to_seq` (e.g. conversation_checkpoint_restore into the main session,
/// then window_seq_copy_kv(slot, 0, checkpoint length)).  A pending fold of sequence 0 is applied first.
bool window_seq_copy_kv(int from_seq, int to_seq, int64_t upto, std::string& err);

/// A new sequence in `seq`.  0: Window::reset() (exactly session_zero's effect today).  q >= 1: that slot's GDN states,
/// both conv histories, PLE history, tails and dead keys are zeroed, hp = 0.  Both: owner ple_prev = {-1, -1},
/// ple_token = -1.  K/V cells are not cleared (they are rewritten before they are read).
bool window_seq_reset(int seq, std::string& err);

/// window_checkpoint_save / _restore for any sequence.  The byte layout is identical for every sequence, so a
/// checkpoint taken in one sequence restores into another, and it is the portable one (conversation_state.cpp
/// conversation_state_sizes, which the conversation snapshots validate against; CC, #2502 B2):
///  - c.gdn: per GDN layer the recurrence, then the current conv history;
///  - c.ple: the PLE history;
///  - c.tails: 1536 B per QSA layer, the indexer tail's slots 0..2 (the raw keys of the cells of the block being
///    filled).  Slot 3 is not kept: the block's last cell writes it before the block is pooled, the only read;
///  - c.dead: 512 B per QSA layer;
///  - c.block_pos: 4 B per QSA layer, CUDA's idx_block_pos (the first cell of the last completed block: (n/4 - 1) * 4
///    for n = c.ids.size() >= 4, else 0).  The Metal kernels keep no such counter: it is written for the layout and
///    never read back.
/// Restore requires those sizes (else "the checkpoint is not this engine's (sizes differ)") and writes slots 0..2 of
/// each tail; slot 3 keeps what it held.  Sequence 0 keeps today's behaviour otherwise: save applies the pending fold
/// first, restore drops it.  Restore does not set the owner's ple_prev (conversation_checkpoint_restore does, from
/// c.ids).
bool window_seq_checkpoint_save(int seq, strata::core::ConversationCheckpoint& c, std::string& err);
bool window_seq_checkpoint_restore(int seq, const strata::core::ConversationCheckpoint& c, std::string& err);

/// CC (the conversation cache on Metal, #2502 B4): the K/V behind a QSA state, which on Metal lives in the window's
/// buffers, not in the state's own pools (the session's are allocated by session_init in the --kv format, fp16 by
/// default, and never written).  Layout of each buffer (shared storage: the pointers are host addresses):
///  - k, v: int8 codes [cell][kv head (2)][256];
///  - k_scale, v_scale: fp16 [cell][kv head][4] (one per 64 values);
///  - pooled: the indexer's pooled keys, f32 [row][128] (row b = cells 4b..4b+3), nullptr for the draft layer.
/// So a snapshot's INT8 layout (conversation_snapshot.cpp) copies a prefix of cells as a prefix of bytes.  With
/// STRATA_METAL_KV4 (window_kv4) a 4-bit side is rotated q4_0 [cell][kv head][8 blocks of 18 B] (kv_q4.hpp), its scale
/// buffer unused: the snapshot's Q4_0 (1) or K8V4 (v) layout.
struct WindowKv {
    void* k = nullptr;
    void* v = nullptr;
    void* k_scale = nullptr;
    void* v_scale = nullptr;
    void* pooled = nullptr;
    int64_t cells = 0;         ///< the cells each K/V buffer holds (the window's cell count)
    int64_t pooled_rows = 0;   ///< the rows `pooled` holds (cells / 4 + 2); 0 for the draft layer
    size_t bytes[5] = {};      ///< the bytes behind k, v, k_scale, v_scale, pooled (a copy must end inside them)
};

/// The window's K/V behind `st`:
///  - one of the QSA states a sequence's owner owns (owner->qsa_states[qsa_ord0, qsa_ord0 + qsa_alloc)): the main
///    session's are sequence 0's buffers, a slot owner's its sequence's (ordinal k = QSA layer k of the window);
///  - the draft layer's state (window_mtp_kv_bind): the draft layer's K/V (no pooled rows).
/// Returns 1 with `out` filled; 0 when `st` is none of them, or the window is not up (the caller then keeps the state's
/// own buffers, as on CUDA); -1 with `err` when a batch window is not committed, or for the draft layer's state when
/// the window has not loaded the draft layer.  Reads nothing on the GPU; the caller copies between window calls.
int window_kv_of(const strata::core::QsaState* st, WindowKv& out, std::string& err);

/// STRATA_METAL_KV4 (opt-in, read once): the QSA layers' K/V format.  0: int8 K and V (unset, the default); 1: K and V
/// as Walsh-Hadamard-rotated q4_0, the CUDA `--kv q4_0` (576 B per cell and layer instead of 1,056); 2 (`v`): K int8,
/// V rotated q4_0, the CUDA `--kv k8v4` (816 B).  qsa.metal QSA_K4 / QSA_V4.
int window_kv4();

/// The draft layer's QSA state (MtpDrafter::kv_state(), src/core/mtp.cpp's Metal branch of load) - only compared by
/// address, never read here, so a drafter gone (nullptr unbinds) leaves nothing to dangle.  May be called before the
/// window exists (the drafter loads first).
void window_mtp_kv_bind(const strata::core::QsaState* st);

/// One batch window.  Row s is token tokens[s] of sequence seqs[s] at cell pos[s] (the caller guarantees that sequence
/// holds cells [0, pos[s])).
/// Pre:
///  - slots initialized (window_slots() >= 2);
///  - 1 <= S <= kBatchMaxRows;
///  - the seqs are distinct and in [0, window_slots()];
///  - pos[s] >= 0 and pos[s] + 2 < the window's cell count;
///  - no row of sequence 0 while pictures' M-RoPE is on;
///  - no uncommitted batch window.
/// Post:
///  - out[s] = the greedy argmax of row s's head logits.
///  - Each listed sequence advanced by its token, as a solo one-token window would: GDN state and conv history
///    (parity flipped), K/V cell pos[s], indexer tail / dead / pooled.  Its PLE history and owner ple_prev wait for
///    window_commit_batch.
///  - Sequence 0's pending lazy fold is applied first.  Sequence 0 is untouched unless listed, and the drafter's
///    prompt source is untouched (a prompt read's pieces may have batch windows between them).
///  - A solo window_commit fails until the next solo window; the members listed at the top refuse until
///    window_commit_batch.
///  - Logits rows are readable with window_copy_logits_batch.
/// A failed precondition changes nothing.  out may be the tokens array: every input is read before out is written.
bool window_run_batch(void* w, const int* seqs, int S, const int32_t* tokens, const int64_t* pos, int32_t* out,
                      std::string& err);

/// S4 (draft rows per slot): one batch window over G sequences, sequence g's ntok[g] >= 1 rows consecutive (rows
/// sum(ntok[0..g)) .. + ntok[g]): its tokens from tokens[that row] on, at cells pos[g] on.  tokens / out by row, seqs /
/// ntok / pos by sequence.  A sequence of 1 row is window_run_batch's row (with every ntok 1, window_run_batch itself);
/// one of more rows runs as its solo verify window of T = ntok[g] (no state committed: its GDN state and history wait
/// for window_commit_batch, which folds the kept prefix).  Pre as window_run_batch's, with pos[g] + ntok[g] + 1 < the
/// cell count, sum(ntok) <= kBatchMaxRows, and no ntok > 1 with STRATA_METAL_PARTIAL=1.
bool window_run_batch_groups(void* w, const int* seqs, const int* ntok, int G, const int32_t* tokens, const int64_t* pos,
                             int32_t* out, std::string& err);

/// Commit the last batch window.  keep[g] is the kept count of the window's sequence g (by row when each sequence has
/// 1 row: by row, not by slot): 1 for a sequence of 1 row, 1..ntok for one of more (S4: its kept prefix folded into its
/// GDN state, its conv history turned, its indexer tail repaired when a draft is rejected).  For each kept row: the
/// sequence's PLE history takes the row's normalized PLE vector, and the owner's ple_prev advances by the row's token.
/// The batch window is then no longer pending.
bool window_commit_batch(void* w, const int* keep, std::string& err);

/// Row `row` (n_vocab floats) of the last batch window's head logits into `host`.  Valid until the next window of any
/// kind; false when there is no such row.
bool window_copy_logits_batch(void* w, int row, float* host);

/// A batch window ran and is not committed yet (the window and prompt members refuse to run then).
bool window_batch_pending(void* w);

/// The rows of one chunk of the window's own prompt path, for the driver's prompt pieces beside batch slots
/// (Prefill::chunk on Metal): pieces of this length, from the read's first row, fall on the prompt path's own chunk
/// boundaries, so a read runs the same prompt kernels with and without --batch.  Not streamed: Window::prompt's chunk
/// (STRATA_METAL_PROMPT_CHUNK, default 2048, clamped to [64, 8192]).  Streamed with the prompt GEMMs: their chunk
/// (the prompt-GEMM buffers' rows, or the value prompt_gemm_init will pick: STRATA_METAL_PROMPT_CHUNK, else 4096 on a
/// Mac with 96 GiB or more and 1024 below, rounded down to a multiple of 64, at least 64).  0 when the window is not
/// up or prompts run as decode windows (STRATA_METAL_PROMPT=window, or streamed with STRATA_METAL_PROMPT_GEMM=0): the
/// caller keeps its own chunk.
int64_t window_prompt_chunk();

/// The fewest rows the window's prompt path takes; fewer run as decode windows of up to 8 rows (other kernels).
/// Not streamed: STRATA_METAL_PROMPT_MIN (default 32).  Streamed with the prompt GEMMs: STRATA_METAL_PROMPT_GEMM_MIN
/// (default 64).  0 whenever window_prompt_chunk() is 0.  The driver never splits off a last piece shorter than this.
int64_t window_prompt_min_rows();

/// R1 (docs/METAL_READ_SPEC.md; STRATA_METAL_PLE_AHEAD=1|check, else this does nothing): the driver's next prompt
/// piece, tokens[0, n) from cell pos0, told before the piece that ends at pos0 runs, so that piece's chunk can read the
/// next piece's PLE rows on a helper thread while the GPU runs it.  A hint only: the next piece uses the rows read ahead
/// only when its own row ids (its tokens and the two before them) are exactly the ones they were read for; anything
/// else between the pieces (a BYIELD, a cancel, another read) just leaves them unused.  The tokens are copied.
void window_prompt_ahead(const int64_t* tokens, int64_t n, int64_t pos0);

/// R1b (docs/METAL_READ2_SPEC.md; STRATA_METAL_PLE_FIRST=1, else only stored): the PLE table's file, told when the
/// table opens in Direct mode, so the window can open a helper reader on it for a read's first piece (whose rows no
/// piece before it hides, R1).  Call before the window is up.
void window_ple_path(const std::string& path);

/// R1b (STRATA_METAL_PLE_FIRST=1, else false and nothing happens): a read's first piece, tokens[0, n) from cell pos0,
/// told by the driver just before it would run, while slots are decoding: its first chunk's PLE rows are started on
/// the helper's own reader, from the window's state now, and true is returned; the driver then runs the slots'
/// windows until window_prompt_first_ready() (the windows keep the window's own table) and runs the piece.  A hint
/// only, like window_prompt_ahead: the chunk at pos0 takes the rows only for exactly its own row ids.
bool window_prompt_first(const int64_t* tokens, int64_t n, int64_t pos0);
/// The rows window_prompt_first started are read (or none were started): the first piece will not wait for them.
bool window_prompt_first_ready();

/// R2a (docs/METAL_READ_SPEC.md; STRATA_METAL_MTP_PREFILL_WINDOW=1, else only stored): the checkpoints a read of a
/// prompt of prompt_len tokens saves at its cuts (the root, message, turn and pin cells; <= 0 for none, up to 4), told
/// before it reads.  The draft layer then keeps the 2,114 rows before each, besides the prompt's last 2,114, so a
/// later request that resumes there drafts from computed cells.  Counts only for that prompt length.
void window_mtp_keep(int64_t prompt_len, const int64_t* cuts, int n);
/// R2a: the read's next periodic checkpoint (saved at the first chunk end >= next_check; INT64_MAX none; 0 every chunk
/// end, for --prompt-cache-tail), told before each chunk's draft rows (it moves after each periodic checkpoint).
/// Counts only for that prompt length.
void window_mtp_next_check(int64_t prompt_len, int64_t next_check);

}  // namespace strata::metal_engine
