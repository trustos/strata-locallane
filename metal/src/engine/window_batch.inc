// metal/src/engine/window_batch.inc (included by window.cpp, inside namespace strata::metal_engine, after the hooks) -
// batch slots in the Metal decode window (EN2): the hooks of window_batch.h, the API contract.
//
// Step S0 (docs/METAL_BATCH_SPEC.md section 6): every hook is a stub that keeps today's behaviour.  There are no slot
// sequences, so window_seq_of says -1 (callers stay on sequence 0), window_slots 0, the prompt-piece hooks 0 (the
// driver keeps its own chunk), and the functions that would act fail with "metal window: batch slots not built yet".
// window_seq_bytes is already the real arithmetic.  The steps after S0 replace the stubs with the Window members of
// spec 3.4/3.5.

namespace {

constexpr const char* kBatchNotBuilt = "metal window: batch slots not built yet";

// window_seq_bytes's arithmetic: the state Window::init allocates per sequence (36 GDN layers: gst_, ghist_[0..1];
// 12 QSA layers: kq_, vq_, ksc_, vsc_, tail_, dead_, pooled_; pleHist_), at the cell count init rounds max_cells to
constexpr uint64_t slot_seq_bytes(int64_t max_cells) {
    const uint64_t maxc = (uint64_t) std::max<int64_t>(4096, (max_cells + 64) / 4 * 4 + 64), mb = maxc / 4 + 2;
    return 36ull * (4ull * 128 * 48 * 128 + 2ull * 4 * 10240 * 3) +
           12ull * (2 * maxc * 512 + 2 * maxc * 16 + 4ull * 4 * 128 + 4ull * 128 + 4 * mb * 128) + 4ull * 9 * 10240;
}
static_assert(slot_seq_bytes(65536) == 1055459328ull, "window_batch.h: 1,055,459,328 B per slot at 65,536 cells");
static_assert(kBatchMaxRows == MAXT, "window_batch.h: kBatchMaxRows is the window's MAXT");

}  // namespace

uint64_t window_seq_bytes(int64_t max_cells) { return slot_seq_bytes(max_cells); }

int window_init_slots(void* /*w*/, const std::vector<strata::core::SessionState*>& /*slots*/, std::string& err) {
    err = kBatchNotBuilt;
    return -1;
}

int window_slots() { return 0; }

int window_seq_of(const strata::core::SessionState* /*ss*/) { return -1; }

bool window_seq_copy(int /*from_seq*/, int /*to_seq*/, int64_t /*upto*/, std::string& err) {
    err = kBatchNotBuilt;
    return false;
}

bool window_seq_copy_kv(int /*from_seq*/, int /*to_seq*/, int64_t /*upto*/, std::string& err) {
    err = kBatchNotBuilt;
    return false;
}

bool window_seq_reset(int /*seq*/, std::string& err) {
    err = kBatchNotBuilt;
    return false;
}

bool window_seq_checkpoint_save(int /*seq*/, strata::core::ConversationCheckpoint& /*c*/, std::string& err) {
    err = kBatchNotBuilt;
    return false;
}

bool window_seq_checkpoint_restore(int /*seq*/, const strata::core::ConversationCheckpoint& /*c*/, std::string& err) {
    err = kBatchNotBuilt;
    return false;
}

bool window_run_batch(void* /*w*/, const int* /*seqs*/, int /*S*/, const int32_t* /*tokens*/, const int64_t* /*pos*/,
                      int32_t* /*out*/, std::string& err) {
    err = kBatchNotBuilt;
    return false;
}

bool window_commit_batch(void* /*w*/, const int* /*keep*/, std::string& err) {
    err = kBatchNotBuilt;
    return false;
}

bool window_copy_logits_batch(void* /*w*/, int /*row*/, float* /*host*/) { return false; }

bool window_batch_pending(void* /*w*/) { return false; }

int64_t window_prompt_chunk() { return 0; }

int64_t window_prompt_min_rows() { return 0; }
