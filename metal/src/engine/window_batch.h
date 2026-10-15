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
#include <string>
#include <vector>

namespace strata::core {
struct SessionState;
struct ConversationCheckpoint;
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
/// The n-gram reserve is arena_ple_reserve: the mapped table's bytes with --ple-io mmap|ram, else 0.5 GB.
/// STRATA_METAL_SLOTS_FORCE=1 skips the rule.  Fewer than 2 fit: nothing is allocated, no owner is kept, and it
/// returns 0 (the driver then turns --batch off).  New sequences are zeroed; each owner's ple_prev = {-1, -1},
/// ple_token = -1.
/// Returns the number allocated (0, or 2..min(slots.size(), 8)), or -1 with err for a programming error only (window
/// not initialized, called a second time, a null slot, a slot given twice or the main session as a slot): every
/// memory outcome (the rule, a prompt-buffer refusal, an allocation that falls short) is a count, 0 at worst.
/// With STRATA_METAL_BATCH_SELFTEST=1 and at least 2 allocated it runs the batch self-test and exits the process
/// (0 PASS, 3 FAIL).  `w`: the Verifier's window handle (window_create()).
int window_init_slots(void* w, const std::vector<strata::core::SessionState*>& slots, std::string& err);

/// The number of slot sequences (0 when none, or when the window is not up).
int window_slots();

/// The sequence a session's running state lives in: 0 for the main session the window was initialized with, q for
/// the owner of slot sequence q, -1 for any other session or when the window is not up (a caller then keeps today's
/// sequence-0 behaviour).
int window_seq_of(const strata::core::SessionState* ss);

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

/// window_checkpoint_save / _restore for any sequence.  The byte layout is identical for every sequence (c.gdn, c.ple,
/// c.tails at 2048 B per QSA layer, c.dead, c.block_pos empty), so a checkpoint taken in one sequence restores into
/// another.  Sequence 0 keeps today's behaviour exactly: save applies the pending fold first, restore drops it.
/// Restore does not set the owner's ple_prev (conversation_checkpoint_restore does, from c.ids).
bool window_seq_checkpoint_save(int seq, strata::core::ConversationCheckpoint& c, std::string& err);
bool window_seq_checkpoint_restore(int seq, const strata::core::ConversationCheckpoint& c, std::string& err);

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

/// Commit the last batch window.  keep[t] is the kept count of row t (by row, not by slot); phase 1 requires 1 for
/// every row (no draft rows).  For each row: the sequence's PLE history takes the row's normalized PLE vector, and
/// the owner's ple_prev advances by the row's token.  The batch window is then no longer pending.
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

}  // namespace strata::metal_engine
