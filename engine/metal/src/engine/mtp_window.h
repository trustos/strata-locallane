// metal/src/engine/mtp_window.h - R2a of docs/METAL_READ_SPEC.md: which of a prompt's draft-layer rows the Metal
// drafter must compute (STRATA_METAL_MTP_PREFILL_WINDOW=1).  Host only, so metal/tests/host/mtp_window_test.cpp tests
// it with no GPU.
//
// The draft layer attends to the cells [c - 2050, c] of the cell c it drafts at (mtp_encode's window), and it drafts
// only at cells at or past the prompt's last row.  So a prompt read needs the draft layer's K/V of its last 2,050
// cells, and of the 2,050 cells before every checkpoint the read saves: a later request that resumes there and reads
// fewer than 2,050 more tokens drafts over them.  The rows below are never read and can be skipped.  The margin is
// 64 cells (2,114 in all), as CUDA's MtpDrafter::first_needed, and each bound is rounded down to a multiple of 4
// (the draft layer's pooled blocks).
//
// Identity: the rows that are computed go through the same groups of MAXT rows as today (a group is computed whole
// or skipped whole), so their K/V bytes are unchanged, and a draft never reads a skipped cell: drafts and answers do
// not change.  Only the draft layer's K/V of cells no draft can reach is left as it was (stale).
#pragma once

#include <cstdint>

namespace strata::metal_engine {

constexpr int64_t kMtpBack = 2050;            // a draft at cell c reads the cells [c - 2050, c]
constexpr int64_t kMtpKeep = kMtpBack + 64;   // 2,114: the cells kept before an end (with CUDA's margin)

/// STRATA_METAL_MTP_PREFILL_WINDOW: 1 on ("1"); 0 off (unset, empty or "0"); -1 any other value (off, with a warning).
inline int mtp_window_mode_of(const char* v) {
    if (v == nullptr || *v == 0 || (v[0] == '0' && v[1] == 0)) return 0;
    if (v[0] == '1' && v[1] == 0) return 1;
    return -1;
}

/// The first cell kept before `end` (a prompt's length or a checkpoint's): a multiple of 4, at least 0.
inline int64_t mtp_keep_from(int64_t end) {
    const int64_t f = end - kMtpKeep;
    return f <= 0 ? 0 : f - (f % 4);
}

/// What one read keeps.  prompt_len <= 0: everything (the length is not known).
struct MtpKeep {
    int64_t prompt_len = 0;            // the request's prompt (MtpDrafter::set_prompt_len)
    const int64_t* cuts = nullptr;     // the checkpoints this read saves at a cut (root, message, turn, pin); <= 0 none
    int n_cuts = 0;
    int64_t next_check = INT64_MAX;    // the periodic checkpoint: saved at the first chunk end >= this.  0 (the driver
                                       // with --prompt-cache-tail, whose checkpoint may be any chunk end near the
                                       // prompt's end): every chunk end counts, so a chunk of <= 2,114 rows keeps all
};

/// Whether the drafter rows [g0, g1) of a chunk that ends at `chunk_end` must be computed.
inline bool mtp_rows_needed(int64_t g0, int64_t g1, int64_t chunk_end, const MtpKeep& k) {
    if (k.prompt_len <= 0) return true;
    if (g1 > mtp_keep_from(k.prompt_len)) return true;   // the drafts right after the prompt
    for (int i = 0; i < k.n_cuts; ++i) {                 // a resume at a cut checkpoint
        const int64_t r = k.cuts[i];
        if (r > 0 && g0 < r && g1 > mtp_keep_from(r)) return true;
    }
    // the periodic checkpoint lands at this chunk's end when that reaches next_check, else at a later chunk's end
    // (>= next_check: its rows start at or past mtp_keep_from(next_check))
    if (k.next_check != INT64_MAX && g1 > mtp_keep_from(chunk_end >= k.next_check ? chunk_end : k.next_check))
        return true;
    return false;
}

}  // namespace strata::metal_engine
