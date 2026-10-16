// metal/tests/host/ple_first_bench.cpp - R1b of docs/METAL_READ2_SPEC.md (STRATA_METAL_PLE_FIRST), host only: the first
// prompt piece's PLE rows (2,048 tokens x 16 rows) read from the REAL table on the SSD, the engine's way (one
// gather_batch, the reader's options as strata generate sets them) against the same rows split over K threads (each
// thread its own PleTable: its own reader worker and I/O pool, so nothing is shared).  Every round draws fresh random
// rows (the table is read with F_NOCACHE and the row cache starts empty for them), so each gather is cold, like a
// read's first piece; the same rows gathered again (warm: all row-cache hits, no I/O) show the CPU part.
// Not a ctest (needs the 28.8 GB shard): run it inside tests/engine-pause.sh (the SSD is the live engine's too).
// It decided R1b's form: 2 / 4 / 8 readers gained 1.16 / 1.22 / 1.12x cold (191.5 ms one reader; the SSD's random
// reads are the limit, each read's latency grows with the readers), under the spec's 2x, so the engine reads the
// first piece's rows during the slots' windows instead (PleFirst, ple_ahead.h).
//
//   ple_first_bench PLE_GGUF [--tokens 2048] [--rounds 5] [--threads 2,4,8]
#include "strata/kernels/ngram.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace k = strata::kernels;

namespace {

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}

k::PleIoOptions engine_options() {   // as src/program/generate.cpp sets them (Direct, 256 in flight, 1M rows, keep-alive)
    k::PleIoOptions o;
    o.mode = k::PleIo::Direct;
    o.max_inflight = 256;
    o.cache_rows = 1u << 20;
    o.io_thread = true;
    o.keepalive_ms = 100;
    o.keepalive_window_s = 60;
    return o;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) {
        std::fprintf(stderr, "usage: ple_first_bench PLE_GGUF [--tokens N] [--rounds R] [--threads 2,4,8]\n");
        return 2;
    }
    const std::string path = argv[1];
    int ntok = 2048, rounds = 5;
    std::vector<int> ks = {2, 4, 8};
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--tokens") ntok = std::atoi(argv[i + 1]);
        else if (a == "--rounds") rounds = std::atoi(argv[i + 1]);
        else if (a == "--threads") {
            ks.clear();
            for (const char* p = argv[i + 1]; *p;) {
                ks.push_back(std::atoi(p));
                while (*p && *p != ',') ++p;
                if (*p == ',') ++p;
            }
        }
    }
    const int kmax = *std::max_element(ks.begin(), ks.end());
    std::vector<std::unique_ptr<k::PleTable>> tabs;
    for (int i = 0; i < kmax; ++i) {
        tabs.push_back(std::make_unique<k::PleTable>());
        std::string err;
        if (!tabs.back()->open(path, err, engine_options())) {
            std::fprintf(stderr, "open %s: %s\n", path.c_str(), err.c_str());
            return 1;
        }
    }
    const uint64_t nrows = tabs[0]->rows();
    std::printf("table %s: %llu rows (%s); %d tokens a piece (%d rows), %d rounds, STRATA_IO_THREADS=%s\n", path.c_str(),
                (unsigned long long) nrows, tabs[0]->format(), ntok, ntok * k::PLE_N_HEADS, rounds,
                std::getenv("STRATA_IO_THREADS") ? std::getenv("STRATA_IO_THREADS") : "(default)");
    const size_t nr = (size_t) ntok * k::PLE_N_HEADS;
    std::mt19937_64 rng(20261017);
    std::vector<float> ref((size_t) ntok * 2560), out((size_t) ntok * 2560);
    std::vector<uint32_t> rows(nr);
    // a gather of the piece's rows split into k parts, part i by table i on its own thread (k = 1: the caller's thread)
    auto gather = [&](int kk, float* dst) {
        const auto t0 = std::chrono::steady_clock::now();
        bool ok = true;
        if (kk == 1) {
            std::string err;
            ok = tabs[0]->gather_batch(rows.data(), (size_t) ntok, dst, err);
        } else {
            std::vector<std::thread> th;
            std::vector<char> oks((size_t) kk, 1);
            for (int i = 0; i < kk; ++i) {
                const int a = ntok * i / kk, b = ntok * (i + 1) / kk;
                th.emplace_back([&, i, a, b] {
                    std::string err;
                    oks[(size_t) i] = tabs[(size_t) i]->gather_batch(rows.data() + (size_t) a * k::PLE_N_HEADS, (size_t) (b - a),
                                                                     dst + (size_t) a * 2560, err);
                });
            }
            for (auto& t : th) t.join();
            for (char o : oks) ok = ok && o;
        }
        return ok ? ms_since(t0) : -1.0;
    };
    std::vector<int> cfg = {1};
    cfg.insert(cfg.end(), ks.begin(), ks.end());
    std::vector<std::vector<double>> cold(cfg.size()), warm(cfg.size());
    int bad = 0;
    for (int r = 0; r < rounds; ++r) {
        for (size_t c = 0; c < cfg.size(); ++c) {
            for (auto& x : rows) x = (uint32_t) (rng() % nrows);   // fresh rows: cold for every table
            const double tc = gather(cfg[c], out.data());
            // the same rows warm (table 0..k-1's row caches now hold their parts) and, for the identity, the bytes
            // against one table's normal gather of the same rows
            const double tw = gather(cfg[c], out.data());
            std::string err;
            if (!tabs[0]->gather_batch(rows.data(), (size_t) ntok, ref.data(), err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
            const bool same = std::memcmp(ref.data(), out.data(), ref.size() * sizeof(float)) == 0;
            bad += !same;
            cold[c].push_back(tc);
            warm[c].push_back(tw);
            std::printf("round %d, %d thread%s: cold %.1f ms, warm %.1f ms, rows %s\n", r, cfg[c], cfg[c] > 1 ? "s" : "", tc, tw,
                        same ? "equal" : "DIFFER");
        }
    }
    std::printf("summary (median of %d, %d tokens): ", rounds, ntok);
    for (size_t c = 0; c < cfg.size(); ++c)
        std::printf("%s%d thread%s cold %.1f ms (x%.2f), warm %.1f", c ? "; " : "", cfg[c], cfg[c] > 1 ? "s" : "", median(cold[c]),
                    median(cold[0]) / std::max(1e-9, median(cold[c])), median(warm[c]));
    std::printf("\n");
    for (int i = 0; i < kmax; ++i) std::printf("table %d: %s\n", i, tabs[(size_t) i]->io_report().c_str());
    std::printf("%s\n", bad ? "ROWS DIFFER" : "rows equal in every round");
    return bad ? 1 : 0;
}
