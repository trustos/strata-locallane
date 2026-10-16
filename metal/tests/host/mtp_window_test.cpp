// metal/tests/host/mtp_window_test.cpp - R2a of docs/METAL_READ_SPEC.md (metal/src/engine/mtp_window.h), host only:
// the draft layer's prompt rows that STRATA_METAL_MTP_PREFILL_WINDOW=1 skips are never read by a draft, after the read
// itself or after a later request that resumes at one of its checkpoints.  The driver is simulated as generate.cpp
// reads (parts between the cuts, pieces of 2,048 rows, Window::prompt's chunks, groups of MAXT rows from each chunk's
// first cell, periodic checkpoints in on_chunk), and the window side calls mtp_rows_needed as Window::mtp_prefill does.
//
//   mtp_window_test     exit 0 when every check passed
#include "mtp_window.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <vector>

namespace me = strata::metal_engine;

namespace {

int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                    \
    do {                                                                 \
        ++g_checks;                                                      \
        if (!(c)) {                                                      \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);    \
            std::fprintf(stderr, __VA_ARGS__);                           \
            std::fprintf(stderr, "\n");                                  \
            ++g_fail;                                                    \
        }                                                                \
    } while (0)

constexpr int64_t MAXT = 8, C = 2048, MIN_ROWS = 32;

using Rule = std::function<bool(int64_t g0, int64_t g1, int64_t chunk_end, const me::MtpKeep& k)>;
const Rule kReal = [](int64_t g0, int64_t g1, int64_t e, const me::MtpKeep& k) { return me::mtp_rows_needed(g0, g1, e, k); };

// One request: the prompt [0, n), read from `from` (a checkpoint of the conversation it continues), its cuts.
struct Request {
    int64_t n = 0, from = 0;
    int64_t root = -1, message = -1, turn = -1, pin = -1;
    int64_t every = 16384;   // --prompt-cache-every (0: none)
    int64_t yield_at = -1;   // a BYIELD: the read stops at this piece boundary and the request comes again from it
    bool tail = false;       // --prompt-cache-tail: one more checkpoint at a chunk end near the prompt's end
    bool tail_hint = true;   // the driver's hint for it (next_check 0); false: a broken driver, for the_checks_bite
};

struct Result {
    std::vector<int64_t> checkpoints;   // the cells a later request can resume at
    int64_t computed = 0, skipped = 0;
    std::vector<int64_t> group_starts;  // every computed group's first cell
};

// valid[c]: the draft layer's K/V of cell c holds this conversation's row (cells below `from` are the earlier ones')
Result read(const Request& q, std::vector<char>& valid, const Rule& rule, bool on) {
    Result res;
    const int64_t n = q.n;
    for (int64_t c = q.from; c < (int64_t) valid.size(); ++c) valid[(size_t) c] = 0;   // past the resume: not this one's
    // the window's hints (generate.cpp's Metal blocks): the cuts, then the periodic checkpoint before each chunk
    const int64_t cuts_hint[4] = {q.root, q.message, q.turn, q.pin};
    int64_t next_check = q.every > 0 ? q.from + q.every : INT64_MAX;
    bool tail_saved = false;
    auto prefill = [&](int64_t cell0, int64_t T) {   // Window::mtp_prefill
        me::MtpKeep k;
        if (on) { k.prompt_len = n; k.cuts = cuts_hint; k.n_cuts = 4; k.next_check = q.tail && q.tail_hint ? 0 : next_check; }
        for (int64_t c = 0; c < T; c += MAXT) {
            const int64_t g = std::min<int64_t>(MAXT, T - c);
            if (on && !rule(cell0 + c, cell0 + c + g, cell0 + T, k)) { res.skipped += g; continue; }
            res.computed += g;
            res.group_starts.push_back(cell0 + c);
            for (int64_t i = 0; i < g; ++i) valid[(size_t) (cell0 + c + i)] = 1;
        }
    };
    auto on_chunk = [&](int64_t p0, int64_t T) {     // generate.cpp's sp.on_chunk: prefill, then a periodic checkpoint
        prefill(p0, T);
        const int64_t done = p0 + T;
        const bool periodic = q.every > 0 && done >= next_check;
        const bool tail = q.tail && q.every > 0 && !tail_saved && n - done > 64 && n - done <= T;   // short_read 64
        if (periodic || tail) {
            res.checkpoints.push_back(done);
            if (periodic) next_check = done + q.every;
            if (tail) tail_saved = true;
        }
    };
    auto run = [&](int64_t a, int64_t len) {          // sp.run -> Window::prompt: chunks of C
        for (int64_t c = 0; c < len; c += C) on_chunk(a + c, std::min<int64_t>(C, len - c));
    };
    auto read_part = [&](int64_t a0, int64_t b0) -> bool {   // pieces of C, no last piece under MIN_ROWS
        for (int64_t p = a0; p < b0;) {
            int64_t r = std::min(b0, p + C);
            if (r < b0 && b0 - r < MIN_ROWS) r = b0;
            run(p, r - p);
            p = r;
            if (q.yield_at == p && p < b0) return false;
        }
        return true;
    };
    std::vector<int64_t> cuts = {q.root, q.message, q.turn, n - 1};
    if (q.pin >= 0) { cuts.push_back(q.pin); std::sort(cuts.begin(), cuts.end()); }
    int64_t at = q.from;
    for (const int64_t to : cuts) {
        if (to <= at) continue;
        if (!read_part(at, to)) { res.checkpoints.push_back(q.yield_at); return res; }   // the slot holds [0, yield_at)
        at = to;
        if (to == q.root || to == q.message || to == q.turn || to == q.pin) res.checkpoints.push_back(to);
    }
    return res;
}

// After a read of a prompt of n tokens, the draft rounds at cells p >= n - 1 read the cells [p - 2050, p]; the prompt's
// part of them is [max(0, n - 1 - 2050), n - 1): every one must hold this conversation's row.
bool drafts_ok(const std::vector<char>& valid, int64_t n, int64_t* bad = nullptr) {
    for (int64_t c = std::max<int64_t>(0, n - 1 - me::kMtpBack); c < n - 1; ++c)
        if (!valid[(size_t) c]) { if (bad) *bad = c; return false; }
    return true;
}

void modes() {
    CHECK(me::mtp_window_mode_of(nullptr) == 0, "unset");
    CHECK(me::mtp_window_mode_of("") == 0, "empty");
    CHECK(me::mtp_window_mode_of("0") == 0, "0");
    CHECK(me::mtp_window_mode_of("1") == 1, "1");
    CHECK(me::mtp_window_mode_of("2") == -1 && me::mtp_window_mode_of("on") == -1 && me::mtp_window_mode_of("10") == -1,
          "other values");
}

void bounds() {
    CHECK(me::kMtpKeep == 2114, "2,050 + 64");
    for (int64_t e = 0; e <= 40000; ++e) {
        const int64_t f = me::mtp_keep_from(e);
        if (f % 4 != 0 || f < 0 || f > std::max<int64_t>(0, e - me::kMtpKeep) || (e > me::kMtpKeep && f < e - me::kMtpKeep - 3)) {
            CHECK(false, "mtp_keep_from(%lld) = %lld", (long long) e, (long long) f);
            return;
        }
    }
    CHECK(me::mtp_keep_from(2114) == 0 && me::mtp_keep_from(2117) == 0 && me::mtp_keep_from(2118) == 4 &&
          me::mtp_keep_from(20000) == 17884, "examples");
    // the rule itself: no prompt length = everything; a prompt shorter than the window = everything
    me::MtpKeep k;
    CHECK(me::mtp_rows_needed(0, 8, 2048, k), "prompt_len 0 keeps all");
    k.prompt_len = 2114;
    bool all = true;
    for (int64_t g = 0; g < 2114; g += 8) all = all && me::mtp_rows_needed(g, std::min<int64_t>(g + 8, 2114), 2114, k);
    CHECK(all, "a prompt of 2,114 tokens keeps every row");
}

// A read from 0 with no checkpoints: the drafts are served, every cell from mtp_keep_from(n) is computed, and the
// rows below are skipped (in whole groups of today's grouping).
void single_reads() {
    for (const int64_t n : {1, 2, 50, 2000, 2113, 2114, 2115, 2116, 2118, 2119, 2200, 4096, 4097, 4162, 6000, 20000, 65000}) {
        Request q;
        q.n = n;
        q.every = 0;
        std::vector<char> off((size_t) n + 64, 0), on((size_t) n + 64, 0);
        const Result r0 = read(q, off, kReal, false), r1 = read(q, on, kReal, true);
        int64_t bad = -1;
        CHECK(drafts_ok(on, n, &bad), "n %lld: cell %lld read by a draft was skipped", (long long) n, (long long) bad);
        bool from_ok = true;
        for (int64_t c = me::mtp_keep_from(n); c < n - 1; ++c) from_ok = from_ok && on[(size_t) c];
        CHECK(from_ok, "n %lld: a cell at or past mtp_keep_from was skipped", (long long) n);
        CHECK(r0.computed == std::max<int64_t>(0, n - 1) && r0.skipped == 0, "n %lld: off computes every row", (long long) n);
        CHECK(r1.computed + r1.skipped == r0.computed, "n %lld: on computes or skips each row once", (long long) n);
        // the same groups: every group computed with it on is one of today's
        bool same = true;
        for (const int64_t g : r1.group_starts) same = same && std::binary_search(r0.group_starts.begin(), r0.group_starts.end(), g);
        CHECK(same, "n %lld: a group outside today's grouping", (long long) n);
        if (n <= me::kMtpKeep + 3) CHECK(r1.skipped == 0, "n %lld: shorter than the window, nothing skipped", (long long) n);
        if (n == 20000) {
            CHECK(r1.computed <= 2114 + 8 && r1.computed >= 2114 - 4, "20K: about 2,114 rows computed (%lld)",
                  (long long) r1.computed);
            std::printf("  20K read from 0, no checkpoints: %lld of %lld rows computed\n", (long long) r1.computed,
                        (long long) r0.computed);
        }
    }
}

// Reads with cuts (an unaligned root, a turn near the end, a message, a pin) and periodic checkpoints: the drafts
// after the read are served, and a later request that resumes at any checkpoint, with any number of new tokens,
// drafts over computed cells only.
void resumes() {
    struct Case { int64_t n, root, message, turn, pin, every; };
    const Case cases[] = {
        {20000, 7501, -1, 19995, -1, 16384}, {20000, -1, -1, 19997, -1, 16384}, {20000, 7501, 12001, 19990, -1, 16384},
        {9000, 7501, -1, 8995, -1, 16384},   {7600, 7501, -1, 7597, -1, 16384}, {40000, 7501, -1, 39990, 30003, 16384},
        {50000, 3, -1, 49000, -1, 4096},     {20000, 7501, -1, 19995, -1, 0},   {33000, 2115, -1, 32999, -1, 16384}};
    const int64_t ks[] = {1, 2, 3, 7, 64, 100, 2049, 2050, 2051, 2114, 2115, 3000, 9000};
    for (const Case& cs : cases) {
        Request q1;
        q1.n = cs.n; q1.root = cs.root; q1.message = cs.message; q1.turn = cs.turn; q1.pin = cs.pin; q1.every = cs.every;
        std::vector<char> v1((size_t) cs.n + 20000, 0);
        const Result r1 = read(q1, v1, kReal, true);
        int64_t bad = -1;
        CHECK(drafts_ok(v1, cs.n, &bad), "n %lld: after the read, cell %lld", (long long) cs.n, (long long) bad);
        Request full = q1;
        std::vector<char> vf((size_t) cs.n + 20000, 0);
        const Result rf = read(full, vf, kReal, false);
        CHECK(r1.checkpoints == rf.checkpoints, "n %lld: the same checkpoints on and off", (long long) cs.n);
        for (const int64_t R : r1.checkpoints)
            for (const int64_t k : ks) {
                Request q2;
                q2.n = R + k + 1;   // reads [R, n2 - 1): k rows, then decodes
                q2.from = R;
                q2.every = cs.every;
                std::vector<char> v2 = v1;
                read(q2, v2, kReal, true);
                CHECK(drafts_ok(v2, q2.n, &bad), "n %lld: resume at %lld with %lld new rows: cell %lld skipped",
                      (long long) cs.n, (long long) R, (long long) k, (long long) bad);
            }
        if (cs.n == 20000 && cs.root == 7501 && cs.message < 0 && cs.every > 0)
            std::printf("  20K read from 0 (root 7,501, turn 19,995, periodic every 16,384): %lld of %lld rows computed, "
                        "checkpoints at", (long long) r1.computed, (long long) (r1.computed + r1.skipped));
        if (cs.n == 20000 && cs.root == 7501 && cs.message < 0 && cs.every > 0) {
            for (const int64_t R : r1.checkpoints) std::printf(" %lld", (long long) R);
            std::printf("\n");
        }
    }
}

// A BYIELD: the read stops at a piece boundary and comes again from there (the same prompt; its periodic checkpoints
// count from where it comes again, as generate.cpp's pp_next_check): the drafts are served, and with no periodic
// checkpoints it computes the same rows as one read.
void yields() {
    for (const int64_t every : {0, 16384})
        for (const int64_t y : {2048, 4096, 7501 + 2048, 7501 + 4096}) {
            Request q;
            q.n = 20000; q.root = 7501; q.turn = 19995; q.every = every;
            std::vector<char> one((size_t) 40000, 0), two((size_t) 40000, 0);
            read(q, one, kReal, true);
            Request a = q;
            a.yield_at = y;
            const Result ra = read(a, two, kReal, true);
            CHECK(!ra.checkpoints.empty() && ra.checkpoints.back() == y, "yield at %lld: not taken", (long long) y);
            Request b = q;
            b.from = y;
            const Result rb = read(b, two, kReal, true);
            if (every == 0) {
                bool same = true;
                for (int64_t c = 0; c < q.n - 1; ++c) same = same && one[(size_t) c] == two[(size_t) c];
                CHECK(same, "yield at %lld: other rows than one read", (long long) y);
            }
            int64_t bad = -1;
            CHECK(drafts_ok(two, q.n, &bad), "yield at %lld: cell %lld", (long long) y, (long long) bad);
            for (const int64_t R : rb.checkpoints) {
                std::vector<char> v = two;
                Request c2;
                c2.n = R + 5 + 1; c2.from = R; c2.every = every;
                read(c2, v, kReal, true);
                CHECK(drafts_ok(v, c2.n, &bad), "yield at %lld, resume at %lld: cell %lld", (long long) y, (long long) R,
                      (long long) bad);
            }
        }
}

// The checks catch a rule that keeps too little (so a pass above means something).
void the_checks_bite() {
    const Rule short_end = [](int64_t g0, int64_t g1, int64_t e, const me::MtpKeep& k) {
        (void) g0; (void) e;
        return g1 > k.prompt_len - 2000;   // 2,000 < 2,050
    };
    Request q;
    q.n = 20000; q.every = 0;
    std::vector<char> v((size_t) 20064, 0);
    read(q, v, short_end, true);
    CHECK(!drafts_ok(v, q.n), "a 2,000-cell window is caught");
    const Rule no_cuts = [](int64_t g0, int64_t g1, int64_t e, const me::MtpKeep& k) {
        me::MtpKeep k2 = k;
        k2.n_cuts = 0;
        return me::mtp_rows_needed(g0, g1, e, k2);
    };
    Request q1;
    q1.n = 20000; q1.root = 7501; q1.turn = 19995; q1.every = 0;
    std::vector<char> v1((size_t) 40000, 0);
    read(q1, v1, no_cuts, true);
    Request q2;
    q2.n = 7501 + 100 + 1; q2.from = 7501; q2.every = 0;
    read(q2, v1, kReal, true);
    CHECK(!drafts_ok(v1, q2.n), "a rule without the root's rows is caught at a resume there");
    const Rule no_periodic = [](int64_t g0, int64_t g1, int64_t e, const me::MtpKeep& k) {
        me::MtpKeep k2 = k;
        k2.next_check = INT64_MAX;
        return me::mtp_rows_needed(g0, g1, e, k2);
    };
    Request q3;
    q3.n = 20000; q3.turn = 19995;
    std::vector<char> v3((size_t) 40000, 0);
    const Result r3 = read(q3, v3, no_periodic, true);
    bool caught = false;
    for (const int64_t R : r3.checkpoints) {
        if (R >= 19995) continue;
        std::vector<char> v = v3;
        Request q4;
        q4.n = R + 10 + 1; q4.from = R;
        read(q4, v, kReal, true);
        caught = caught || !drafts_ok(v, q4.n);
    }
    CHECK(caught, "a rule without the periodic checkpoint's rows is caught at a resume there");
}

}  // namespace

// --prompt-cache-tail: a checkpoint at the chunk end within one chunk of the prompt's end (generate.cpp's
// tail_checkpoint).  The driver passes next_check 0, so every row is computed and a resume there drafts from computed
// cells; without that hint, a resume at the tail checkpoint is caught.
void tails() {
    const int64_t ns[] = {5000, 20000, 20100, 40000};
    const int64_t ks[] = {1, 7, 64, 1000, 2049, 2050, 2115};
    for (const int64_t n : ns) {
        for (const bool hint : {true, false}) {
            Request q1;
            q1.n = n; q1.turn = n - 5; q1.every = 16384; q1.tail = true; q1.tail_hint = hint;
            std::vector<char> v1((size_t) n + 4000, 0);
            const Result r1 = read(q1, v1, kReal, true);
            int64_t tail_at = -1;
            for (const int64_t R : r1.checkpoints)
                if (R != q1.turn && n - R > 64 && n - R <= C) tail_at = R;
            CHECK(tail_at > 0, "n %lld: a tail checkpoint", (long long) n);
            if (hint) CHECK(r1.skipped == 0, "n %lld: with the tail hint every row is computed (%lld skipped)", (long long) n,
                            (long long) r1.skipped);
            bool all_ok = true;
            for (const int64_t k : ks) {
                Request q2;
                q2.n = tail_at + k + 1; q2.from = tail_at; q2.every = 16384; q2.tail = true; q2.tail_hint = hint;
                std::vector<char> v2 = v1;
                read(q2, v2, kReal, true);
                all_ok = all_ok && drafts_ok(v2, q2.n);
            }
            if (hint) CHECK(all_ok, "n %lld: a resume at the tail checkpoint %lld drafts from computed cells", (long long) n,
                            (long long) tail_at);
            else if (n > 2 * me::kMtpKeep) CHECK(!all_ok, "n %lld: without the tail hint, a resume at %lld is caught",
                                                 (long long) n, (long long) tail_at);
        }
    }
}

int main() {
    modes();
    bounds();
    single_reads();
    resumes();
    yields();
    the_checks_bite();
    tails();
    std::printf("mtp_window_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
