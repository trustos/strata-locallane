// metal/src/engine/ple_ahead.h - R1 of docs/METAL_READ_SPEC.md: the next prompt piece's PLE rows, read on a helper
// thread while the GPU runs the current piece (STRATA_METAL_PLE_AHEAD=1, or =check).  Host only (no Metal), so
// metal/tests/host/ple_ahead_test.cpp tests it against a synthetic table.
//
// The rows a piece reads depend only on its token ids and the two tokens before it (ss.ple_prev), so the window can
// gather the next piece's rows while its command buffer for this piece runs (about 1 s on the GPU against about
// 90 ms of rows).  Identity: the next piece computes its row ids the normal way and takes the rows read ahead only
// when those ids are exactly the ones they were gathered for (a BYIELD, a cancel or other tokens just drop them).
// The table is immutable, so equal ids give equal bytes: only the time the rows are fetched moves.
//
// Threading: PleTable is not built for two callers at once.  Between start() and join() the helper thread is the
// table's only user: the caller starts it just before it blocks on the GPU and joins right after, before anything
// else (a decode window, the next piece) touches the table.  The destructor joins too.
#pragma once

#include "strata/kernels/ngram.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace strata::metal_engine {

/// STRATA_METAL_PLE_AHEAD: 0 off (unset, empty or "0"), 1 on ("1"), 2 check ("check": the rows read ahead are also read
/// the normal way and compared byte for byte; the normal ones are used).  Any other value is off, with a warning.
inline int ple_ahead_mode_of(const char* v) {
    if (v == nullptr || *v == 0 || std::strcmp(v, "0") == 0) return 0;
    if (std::strcmp(v, "1") == 0) return 1;
    if (std::strcmp(v, "check") == 0) return 2;
    return -1;
}

/// The PLE row ids of n tokens after `prev` (oldest first, -1 = none), as the prompt chunk computes them (one
/// ngram_rows call a token, the window rolling): rows[t * PLE_N_HEADS + h].  `prev` is advanced past the n tokens
/// (what the chunk's commit leaves in ss.ple_prev).
inline void ple_rows_of(const int64_t* tokens, int n, int32_t prev[2], const strata::kernels::PleConsts& c,
                        uint32_t* rows) {
    for (int t = 0; t < n; ++t) {
        const int32_t tk = (int32_t) tokens[t];
        strata::kernels::ngram_rows(&tk, prev, 1, c, rows + (size_t) t * strata::kernels::PLE_N_HEADS);
        prev[0] = prev[1];
        prev[1] = tk;
    }
}

/// `prev` advanced past n tokens without computing rows (the commit's ple_prev update).
inline void ple_prev_after(const int64_t* tokens, int n, int32_t prev[2]) {
    for (int t = 0; t < n; ++t) {
        prev[0] = prev[1];
        prev[1] = (int32_t) tokens[t];
    }
}

class PleAhead {
public:
    PleAhead() = default;
    PleAhead(const PleAhead&) = delete;
    PleAhead& operator=(const PleAhead&) = delete;
    ~PleAhead() { join(); }

    /// The helper computes the row ids of tokens[0, n) after `prev` and gathers them into `out` (n x 2560 floats,
    /// valid until join).  The tokens and prev are copied.  Drops what was read ahead before.  The caller must not use
    /// `table` until join().
    void start(strata::kernels::PleTable* table, const strata::kernels::PleConsts& consts, const int64_t* tokens, int n,
               const int32_t prev[2], float* out) {
        join();
        drop();
        if (table == nullptr || n <= 0 || out == nullptr) return;
        tok_.assign(tokens, tokens + n);
        rows_.resize((size_t) n * strata::kernels::PLE_N_HEADS);
        n_ = n;
        const int32_t p[2] = {prev[0], prev[1]};
        consts_ = consts;
        th_ = std::thread([this, table, p, out] {
            const auto t0 = std::chrono::steady_clock::now();
            int32_t q[2] = {p[0], p[1]};
            ple_rows_of(tok_.data(), n_, q, consts_, rows_.data());
            ok_ = table->gather_batch(rows_.data(), (size_t) n_, out, err_);
            ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        });
    }

    /// Wait for the helper; returns the ms this call waited (0 when no helper runs).
    double join() {
        if (!th_.joinable()) return 0;
        const auto t0 = std::chrono::steady_clock::now();
        th_.join();
        ready_ = true;
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    /// Rows read ahead (joined) for exactly these n tokens' row ids (rows computed the normal way), and the gather
    /// succeeded.
    bool matches(const uint32_t* rows, int n) const {
        return ready_ && ok_ && n == n_ && n > 0 &&
               std::memcmp(rows, rows_.data(), sizeof(uint32_t) * (size_t) n * strata::kernels::PLE_N_HEADS) == 0;
    }

    /// Something was read ahead and joined (used or not).
    bool ready() const { return ready_; }
    bool ok() const { return ok_; }
    int rows_n() const { return n_; }
    const std::string& error() const { return err_; }
    double gather_ms() const { return ms_; }   // the helper's time: row ids + gather

    /// Forget what was read ahead (joined first).
    void drop() {
        join();
        ready_ = ok_ = false;
        n_ = 0;
        ms_ = 0;
        err_.clear();
    }

private:
    std::thread th_;
    strata::kernels::PleConsts consts_{};
    std::vector<int64_t> tok_;
    std::vector<uint32_t> rows_;
    int n_ = 0;
    bool ready_ = false, ok_ = false;
    double ms_ = 0;
    std::string err_;
};

}  // namespace strata::metal_engine
