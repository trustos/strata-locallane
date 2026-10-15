// metal/src/engine/window_sample.h - sampling on the Metal engine (docs/METAL_SAMPLING_SPEC.md 6.2): a sampled row is
// drawn again on the host CPU from the logits row the decode window leaves in shared memory, with the PC (CUDA)
// build's chain (host_sampler.h).  Off by default: STRATA_METAL_SAMPLING=1 turns it on.
//
// The window's GPU argmax stays the pick of every greedy row (temperature <= 0 or absent, the greedy flag), so with the
// switch off, or on and a greedy request, every token is the one the window posted.  The callers (src/core/verify.cpp,
// Metal branches) decide which rows sample (spec 3.1); these hooks draw one row each.
//
// Threading: the engine's main thread, as window.cpp's other hooks (one Scratch per window).  Every message goes to
// stderr: the one-time notes (D3, D6, D8, D9) and the opt-in timing (STRATA_METAL_SAMPLE_TIMING=1) and dump
// (STRATA_METAL_SAMPLE_DUMP=<dir>) lines.
//
// Included only under STRATA_GPU_METAL (src/ files: #include "../../metal/src/engine/window_sample.h"); the CUDA and HIP
// builds never see it.
#pragma once

#include <cstdint>
#include <string>

namespace strata::kernels {
struct SamplerParams;
}

namespace strata::metal_engine {

/// STRATA_METAL_SAMPLING=1, read once; any other value or unset keeps every row the window's greedy argmax.
bool sampling_on();

/// D3: one stderr line per process, when a request asked for temperature > 0 and the switch is off.
void sampling_off_note();

/// Sizes the window's sampling scratch to its vocabulary and writes every page once, so the first sampled row pays no
/// page faults (about 1.5 MB).  Call after a successful window_init when sampling_on().  `w`: the Verifier's window
/// handle (window_create()); null does nothing.
void window_sample_prepare(void* w);

/// One solo-window row drawn on the host.
/// Pre: !sp.greedy && sp.temperature > 0; right after a successful window_run with head = true; 0 <= row < its T.
/// The row's logits are the window's (the check copy_logits makes, and the window ran its head).  `counter` is the
/// row's absolute position (Philox(sp.seed, counter)); sp.counter and sp.logit_bias are ignored (D7: a bias is
/// refused at the server).  hist_dev: Verifier::hist_d_, the penalty histories (a shim device pointer, resolved with
/// strata::gpu::host_view; row `row` at row * hist_len), nullptr = no history.  Non-neutral penalties with
/// penalty_last_n > 0 and no readable history: sampled without penalties, and the D6 note prints once.
/// Writes the id to *tok and returns true; false with err (and *tok untouched) when the row is not there.
bool window_sample_row(void* w, int row, const strata::kernels::SamplerParams& sp, uint64_t counter,
                       const int32_t* hist_dev, int hist_len, int32_t* tok, std::string& err);

/// One batch-window row drawn on the host, as CUDA's Verifier::sample_rows: no penalties.
/// Pre: !sp.greedy && sp.temperature > 0; right after a successful window_run_batch; 0 <= row < its S.  The row is
/// the one window_copy_logits_batch reads (Window::batch_logits_row).  `counter` is the row's position.
/// Writes the id to *tok and returns true; false with err (and *tok untouched) when the row is not there.
bool window_sample_row_batch(void* w, int row, const strata::kernels::SamplerParams& sp, uint64_t counter,
                             int32_t* tok, std::string& err);

}  // namespace strata::metal_engine
