// metal/tests/host/ple_ahead_test.cpp - R1 of docs/METAL_READ_SPEC.md (metal/src/engine/ple_ahead.h), host only: the
// next prompt piece's PLE rows gathered on a helper thread are byte for byte the rows the piece gathers itself, and
// they are taken only for exactly the row ids they were read for.  A synthetic IQ4_NL table in a temp file (small
// row ids: the test's own vocab sizes and offsets), both I/O modes (Direct with and without the row cache, Mmap).
//
//   ple_ahead_test [--dir D]     exit 0 when every check passed
#include "ple_ahead.h"

#include "strata/kernels/ngram.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace k = strata::kernels;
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

constexpr uint32_t kPerHead = 1009;                     // rows a head (a prime: the hash spreads over all of them)
constexpr uint32_t kRows = kPerHead * k::PLE_N_HEADS;   // the table

void row_bytes_of(uint32_t row, uint32_t rb, uint8_t* out) {
    for (uint32_t b = 0; b < rb; ++b) out[b] = (uint8_t) ((row * 2654435761u + b * 97u) >> 7);
    std::memcpy(out, &row, 4);
}

// a PLE-only GGUF (as ple_reader_test's format tables): per_layer_token_embd.weight [160, rows] IQ4_NL
std::string write_table(const std::string& dir) {
    const std::string path = dir + "/ple_ahead_test.gguf";
    std::ofstream out(path, std::ios::binary);
    if (!out) return {};
    const auto le = [](auto value, int bytes) {
        std::string s((size_t) bytes, '\0');
        for (int i = 0; i < bytes; ++i) s[(size_t) i] = (char) ((value >> (8 * i)) & 0xff);
        return s;
    };
    const auto str = [&](const char* s) { return le((uint64_t) std::strlen(s), 8) + std::string(s); };
    std::string head = "GGUF" + le(3u, 4) + le(1ull, 8) + le(1ull, 8);
    head += str("general.architecture") + le(8u, 4) + str("strata-ple");
    head += str("per_layer_token_embd.weight") + le(2u, 4);
    head += le((uint64_t) k::PLE_HEAD_DIM, 8) + le((uint64_t) kRows, 8);
    head += le(20u, 4) + le(0ull, 8);   // 20 = IQ4_NL
    while (head.size() % 32) head += '\0';
    out.write(head.data(), (std::streamsize) head.size());
    std::vector<uint8_t> r(k::PLE_ROW_BYTES);
    for (uint32_t i = 0; i < kRows; ++i) {
        row_bytes_of(i, k::PLE_ROW_BYTES, r.data());
        out.write((const char*) r.data(), (std::streamsize) r.size());
    }
    out.close();
    return out ? path : std::string();
}

// the artifact's multipliers, with vocab sizes and offsets that keep every row id inside the small table
k::PleConsts small_consts() {
    k::PleConsts c = k::ple_artifact_consts();
    for (int h = 0; h < k::PLE_N_HEADS; ++h) {
        c.vocab[h] = kPerHead;
        c.offset[h] = (uint64_t) h * kPerHead;
    }
    return c;
}

// token ids as a prompt has them: mostly ordinary, some EOS (the n-gram cut)
std::vector<int64_t> tokens_of(std::mt19937& rng, int n) {
    std::vector<int64_t> t((size_t) n);
    for (auto& x : t) x = rng() % 64 == 0 ? (int64_t) k::PLE_EOS_TOKEN_ID : (int64_t) (rng() % 248000);
    return t;
}

// the rows the way pc_chunk computed them before R1 (one ngram_rows call a token, the window rolling), kept here as
// the oracle for ple_rows_of
std::vector<uint32_t> rows_oracle(const int64_t* tokens, int n, const int32_t prev0[2], const k::PleConsts& c) {
    std::vector<uint32_t> rows((size_t) n * k::PLE_N_HEADS);
    int32_t prev[2] = {prev0[0], prev0[1]};
    for (int t = 0; t < n; ++t) {
        const int32_t tk = (int32_t) tokens[t];
        k::ngram_rows(&tk, prev, 1, c, rows.data() + (size_t) t * k::PLE_N_HEADS);
        prev[0] = prev[1];
        prev[1] = tk;
    }
    return rows;
}

void rows_and_prev(const k::PleConsts& c) {
    std::mt19937 rng(5);
    for (int rep = 0; rep < 20; ++rep) {
        const int na = 1 + (int) (rng() % 3000), nb = 1 + (int) (rng() % 3000);
        std::vector<int64_t> all = tokens_of(rng, na + nb);
        const int32_t p0[2] = {rep % 3 == 0 ? -1 : (int32_t) (rng() % 248000), rep % 5 == 0 ? -1 : (int32_t) (rng() % 248000)};
        const std::vector<uint32_t> whole = rows_oracle(all.data(), na + nb, p0, c);
        // the piece A, then the piece B after the prev that A's commit leaves
        int32_t pa[2] = {p0[0], p0[1]};
        std::vector<uint32_t> ra((size_t) na * k::PLE_N_HEADS), rb((size_t) nb * k::PLE_N_HEADS);
        me::ple_rows_of(all.data(), na, pa, c, ra.data());
        int32_t pv[2] = {p0[0], p0[1]};
        me::ple_prev_after(all.data(), na, pv);
        CHECK(pv[0] == pa[0] && pv[1] == pa[1], "rep %d: ple_prev_after differs from ple_rows_of's prev", rep);
        me::ple_rows_of(all.data() + na, nb, pv, c, rb.data());
        CHECK(std::memcmp(ra.data(), whole.data(), ra.size() * 4) == 0, "rep %d: piece A's rows differ from the oracle", rep);
        CHECK(std::memcmp(rb.data(), whole.data() + ra.size(), rb.size() * 4) == 0,
              "rep %d: piece B's rows (prev from A) differ from the whole read's", rep);
        for (uint32_t r : whole)
            if (r >= kRows) { CHECK(false, "rep %d: row %u is past the test table", rep, r); break; }
    }
}

void modes() {
    CHECK(me::ple_ahead_mode_of(nullptr) == 0 && me::ple_ahead_mode_of("") == 0 && me::ple_ahead_mode_of("0") == 0, "off");
    CHECK(me::ple_ahead_mode_of("1") == 1, "on");
    CHECK(me::ple_ahead_mode_of("check") == 2, "check");
    CHECK(me::ple_ahead_mode_of("yes") == -1 && me::ple_ahead_mode_of("2") == -1, "other values are refused");
}

// pieces as a read has them: the helper gathers piece i+1 while the "GPU" runs piece i; piece i+1 then computes its
// own rows, and takes the rows read ahead only when they match; between pieces a "decode window" gathers 8 rows of
// its own on the main thread
void pieces(k::PleTable& t, const k::PleConsts& c, const char* what) {
    std::mt19937 rng(17);
    const int C = 2048;
    std::vector<float> out((size_t) C * 2560), ahead((size_t) C * 2560), want((size_t) C * 2560);
    me::PleAhead pa;
    for (int read = 0; read < 6; ++read) {
        const int n = 1 + (int) (rng() % (5 * C));
        const std::vector<int64_t> tok = tokens_of(rng, n);
        int32_t prev[2] = {-1, -1};   // a read from cell 0
        int used = 0, pieces = 0;
        for (int q = 0; q < n; q += C) {
            const int nT = std::min(C, n - q);
            ++pieces;
            // this piece's rows, the normal way
            std::vector<uint32_t> rows((size_t) nT * k::PLE_N_HEADS);
            int32_t p[2] = {prev[0], prev[1]};
            me::ple_rows_of(tok.data() + q, nT, p, c, rows.data());
            std::string err;
            CHECK(t.gather_batch(rows.data(), (size_t) nT, want.data(), err), "%s: gather_batch: %s", what, err.c_str());
            if (pa.ready()) {
                if (pa.matches(rows.data(), nT)) {
                    ++used;
                    CHECK(std::memcmp(ahead.data(), want.data(), (size_t) nT * 2560 * 4) == 0,
                          "%s: read %d piece at %d: the rows read ahead differ from the rows read now", what, read, q);
                } else {
                    CHECK(false, "%s: read %d piece at %d: the rows read ahead were for other ids", what, read, q);
                }
                pa.drop();
            }
            // the next piece's rows on the helper while the "GPU" runs this one
            const int nn = q + C < n ? std::min(C, n - q - C) : 0;
            if (nn > 0) {
                int32_t pv[2] = {prev[0], prev[1]};
                me::ple_prev_after(tok.data() + q, nT, pv);
                pa.start(&t, c, tok.data() + q + C, nn, pv, ahead.data());
                std::this_thread::sleep_for(std::chrono::milliseconds(read % 2 ? 0 : 3));
                pa.join();
                CHECK(pa.ready() && pa.ok() && pa.rows_n() == nn, "%s: the helper's gather failed: %s", what, pa.error().c_str());
            }
            me::ple_prev_after(tok.data() + q, nT, prev);   // the commit
            // a decode window between pieces: 8 rows of its own (other tokens), on the main thread
            const std::vector<int64_t> dt = tokens_of(rng, 8);
            int32_t dp[2] = {(int32_t) (rng() % 248000), (int32_t) (rng() % 248000)};
            std::vector<uint32_t> drows(8 * k::PLE_N_HEADS);
            me::ple_rows_of(dt.data(), 8, dp, c, drows.data());
            CHECK(t.gather_batch(drows.data(), 8, out.data(), err), "%s: the decode window's gather: %s", what, err.c_str());
        }
        CHECK(used == pieces - 1, "%s: read %d of %d tokens: %d of %d later pieces used the rows read ahead", what, read, n,
              used, pieces - 1);
    }
}

// rows read ahead are never taken for other ids: other tokens, another prev, another length, after drop, unjoined
void refusals(k::PleTable& t, const k::PleConsts& c) {
    std::mt19937 rng(23);
    const int n = 777;
    std::vector<float> ahead((size_t) n * 2560);
    const std::vector<int64_t> tok = tokens_of(rng, n);
    const int32_t prev[2] = {11, 12};
    me::PleAhead pa;
    CHECK(!pa.ready(), "nothing read ahead yet");
    pa.start(&t, c, tok.data(), n, prev, ahead.data());
    pa.join();
    std::vector<uint32_t> rows((size_t) n * k::PLE_N_HEADS);
    int32_t p[2] = {prev[0], prev[1]};
    me::ple_rows_of(tok.data(), n, p, c, rows.data());
    CHECK(pa.matches(rows.data(), n), "the same ids match");
    CHECK(!pa.matches(rows.data(), n - 1), "a shorter piece does not match");
    std::vector<int64_t> t2 = tok;
    t2[(size_t) n / 2] = (t2[(size_t) n / 2] + 1) % 248000;
    std::vector<uint32_t> r2(rows.size());
    p[0] = prev[0];
    p[1] = prev[1];
    me::ple_rows_of(t2.data(), n, p, c, r2.data());
    CHECK(!pa.matches(r2.data(), n), "one other token does not match");
    p[0] = prev[0];
    p[1] = prev[1] + 1;
    me::ple_rows_of(tok.data(), n, p, c, r2.data());
    CHECK(!pa.matches(r2.data(), n), "another prev does not match");
    pa.drop();
    CHECK(!pa.ready() && !pa.matches(rows.data(), n), "dropped rows do not match");
    // a start that is never joined by the caller: the destructor joins (no std::terminate)
    {
        me::PleAhead pb;
        pb.start(&t, c, tok.data(), n, prev, ahead.data());
    }
    CHECK(true, "the destructor joined the helper");
}

// R1b (docs/METAL_READ2_SPEC.md, PleFirst, the hint form): a first piece's rows read on the helper's OWN reader of the
// same file are byte for byte the window's own gather_batch, for pieces of 1..2,048 tokens, while the window's table
// serves a decode window's rows on this thread (no table has two callers); other row ids (another prev, another token,
// another length) do not match; a missing file leaves it off (start does nothing, finished() at once)
void first_piece(k::PleTable& t, const k::PleConsts& c, const std::string& path, const char* what) {
    std::mt19937 rng(29);
    me::PleFirst pf;
    std::string err;
    CHECK(pf.open(path, err) && pf.on(), "%s: the helper's reader opens: %s", what, err.c_str());
    CHECK(pf.pos() < 0 && pf.finished(), "%s: nothing started: finished, no cell", what);
    const int C = 2048;
    std::vector<float> got((size_t) C * 2560), want((size_t) C * 2560), dec((size_t) 8 * 2560);
    for (int n : {1, 63, 64, 500, 2047, 2048}) {
        const std::vector<int64_t> tok = tokens_of(rng, n);
        int32_t p[2] = {(int32_t) (rng() % 248000), -1};
        const int32_t p0[2] = {p[0], p[1]};
        std::fill(got.begin(), got.end(), -1.0f);
        pf.start(c, tok.data(), n, p0, 4096 + n, got.data());
        CHECK(pf.pos() == 4096 + n, "%s: %d tokens: started for its cell", what, n);
        {   // a decode window's rows on the window's table meanwhile
            const std::vector<int64_t> dt = tokens_of(rng, 8);
            int32_t dp[2] = {-1, -1};
            std::vector<uint32_t> drows((size_t) 8 * k::PLE_N_HEADS);
            me::ple_rows_of(dt.data(), 8, dp, c, drows.data());
            CHECK(t.gather_batch(drows.data(), 8, dec.data(), err), "%s: the decode window's gather: %s", what, err.c_str());
        }
        std::vector<uint32_t> rows((size_t) n * k::PLE_N_HEADS);
        me::ple_rows_of(tok.data(), n, p, c, rows.data());
        CHECK(t.gather_batch(rows.data(), (size_t) n, want.data(), err), "%s: gather_batch: %s", what, err.c_str());
        pf.join();
        CHECK(pf.finished(), "%s: %d tokens: finished after join", what, n);
        CHECK(pf.ahead().matches(rows.data(), n), "%s: %d tokens: the piece's own row ids match", what, n);
        CHECK(std::memcmp(got.data(), want.data(), (size_t) n * 2560 * 4) == 0, "%s: %d tokens on the helper differ", what, n);
        if (n > 1) {
            std::vector<uint32_t> r2((size_t) n * k::PLE_N_HEADS);
            int32_t q[2] = {(int32_t) ((p0[0] + 1) % 248000), 7};
            me::ple_rows_of(tok.data(), n, q, c, r2.data());
            CHECK(!pf.ahead().matches(r2.data(), n), "%s: %d tokens: another prev does not match", what, n);
            CHECK(!pf.ahead().matches(rows.data(), n - 1), "%s: %d tokens: a shorter piece does not match", what, n);
        }
        pf.drop();
        CHECK(pf.pos() < 0 && pf.finished() && !pf.ahead().ready(), "%s: dropped", what);
    }
    me::PleFirst none;
    CHECK(!none.open(path + ".missing", err) && !none.on(), "%s: a missing file leaves it off", what);
    const std::vector<int64_t> tok = tokens_of(rng, 70);
    const int32_t p[2] = {-1, -1};
    none.start(c, tok.data(), 70, p, 0, got.data());
    CHECK(none.pos() < 0 && none.finished(), "%s: off: start does nothing", what);
}

int run(const std::string& dir) {
    const std::string path = write_table(dir);
    if (path.empty()) { std::fprintf(stderr, "cannot write the table in %s\n", dir.c_str()); return 2; }
    const k::PleConsts c = small_consts();
    modes();
    rows_and_prev(c);
    struct Mode { const char* name; k::PleIo io; uint64_t cache; } ms[] = {
        {"direct", k::PleIo::Direct, 0}, {"direct+cache", k::PleIo::Direct, 4096}, {"mmap", k::PleIo::Mmap, 0}};
    for (const Mode& m : ms) {
        k::PleTable t;
        std::string err;
        k::PleIoOptions io;
        io.mode = m.io;
        io.max_inflight = 64;
        io.cache_rows = m.cache;
        CHECK(t.open(path, err, io), "%s: open: %s", m.name, err.c_str());
        if (g_fail) break;
        pieces(t, c, m.name);
        refusals(t, c);
        first_piece(t, c, path, m.name);
    }
    std::filesystem::remove(path);
    std::printf("ple_ahead_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    std::string dir = std::filesystem::temp_directory_path().string();
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--dir" && i + 1 < argc) dir = argv[++i];
        else { std::fprintf(stderr, "usage: ple_ahead_test [--dir D]\n"); return 2; }
    }
    return run(dir);
}
