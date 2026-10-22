// include/strata/program/conv_cache.hpp - the conversation cache's retention policy: which checkpoint
// leaves when the cache is over its slot budget.
//
// The cache holds conversation checkpoints: snapshots of the running state (the GDN recurrence, the PLE
// history, the QSA indexer tails - `ConvCheckpoint` in generate.cpp) that a request resumes its prompt
// from instead of reading those tokens again.  The request path keeps only the checkpoints whose tokens
// are a prefix of the current prompt - any other checkpoint's positional cells have been overwritten,
// because the KV cache is one arena that holds one branch of history at a time - so at any moment the
// retained checkpoints are a CHAIN: sorted by length, each a prefix of the next.  That is a radix cache's
// tree collapsed onto the one branch of history the session can hold.
//
// The chain's root is therefore the deepest point every request so far has shared - in practice the end
// of the system prompt, which every new chat of the same client mounts through - and it is exactly the
// node a radix cache keeps alive while its leaves rotate.  First-in-first-out kept it only by accident of
// being first: after `prompt_cache` newer checkpoints it was gone, and the next chat read the whole
// prefix again at prefill speed.  So:
//
//   * the root is PINNED: dropping it frees one slot's ~118 MB and costs every future conversation that
//     shares the prefix a full re-read of it (a 30K system prompt is ~30 s at ~1,000 tok/s);
//   * every other slot rotates by least recent use.  A checkpoint's stamp advances when it is created,
//     when a new checkpoint lands on its length, and when a request mounts through it.
//
// With a budget below two slots there is no room to keep root and leaf apart, so the pin switches off and
// the oldest checkpoint leaves - the previous behaviour, one slot = the newest point only.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::program::conv_cache {

/// The index in `stamps` of the chain item to drop once the chain holds more than `cap` items.  `stamps`
/// are the items' last-use stamps; the caller owns the chain and erases the returned index.  Pure and
/// deterministic so conv_cache_test.cpp can walk the scenarios by hand.
inline size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap) {
    if (cap < 2 || n < 2) return 0;   // no room for root and leaf: the pin is off, the oldest leaves
    size_t v = 1;                     // the root (0) is pinned; least recent use among the rest
    for (size_t i = 2; i < n; ++i)
        if (stamps[i] < stamps[v]) v = i;
    return v;
}

/// --prompt-cache-tail: the extra checkpoint near the prompt's end (`tail[i]`) is the first to go - it serves
/// only a branch of the last request - unless it is the newest item (the one just saved: `n > 1` and the newest
/// stamp).  With no such item this is the plain policy.  Never the root.
inline size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap, const bool* tail) {
    if (tail != nullptr && n >= 2 && cap >= 2) {
        size_t newest = 0;
        for (size_t i = 1; i < n; ++i)
            if (stamps[i] > stamps[newest]) newest = i;
        for (size_t i = 1; i < n; ++i)
            if (tail[i] && i != newest) return i;
    }
    return eviction_victim(stamps, n, cap);
}

/// The pin=N shared prefixes (`pinned[i]`): they are never the victim, whatever their stamp - the queries that branch
/// from one keep coming back to it, and a least-recently-used rule would drop it while they still do.  The root and
/// the tail rule are as above.  When every other item is pinned too, the policy falls back to the oldest pinned one:
/// the cache still keeps to its `cap` (the caller limits how many pins it takes, so this is a backstop).
inline size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap, const bool* tail, const bool* pinned) {
    if (pinned == nullptr) return eviction_victim(stamps, n, cap, tail);
    if (cap < 2 || n < 2) return 0;
    size_t newest = 0;
    for (size_t i = 1; i < n; ++i)
        if (stamps[i] > stamps[newest]) newest = i;
    if (tail != nullptr)
        for (size_t i = 1; i < n; ++i)
            if (tail[i] && !pinned[i] && i != newest) return i;
    size_t v = n;                    // the least recently used among the unpinned non-root items
    for (size_t i = 1; i < n; ++i)
        if (!pinned[i] && (v == n || stamps[i] < stamps[v])) v = i;
    if (v != n) return v;
    v = 1;                           // all pinned: the oldest of them (never the root, index 0)
    for (size_t i = 2; i < n; ++i)
        if (stamps[i] < stamps[v]) v = i;
    return v;
}

/// STRATA_SLOT_CHECKS / STRATA_PARK_CHECKS: of checkpoints sorted by length (`lens` ascending), the one to drop to
/// keep fewer: never the deepest (the point the conversation's next turn continues from); otherwise the one whose
/// removal leaves the smallest gap between its neighbours, token 0 counting as the first one's lower neighbour - so
/// what stays is spread over the conversation, and a later prompt that differs anywhere finds a point not far
/// before the difference.  Ties: the shallower one.  STRATA_CKPT_ANCHORS: an item flagged in `keep` is never the victim
/// (it still counts as a neighbour); with nothing left to drop but the deepest the result is `n`.
inline size_t thin_victim(const int64_t* lens, size_t n, const bool* keep = nullptr) {
    if (n < 2) return keep != nullptr ? n : 0;
    size_t v = keep != nullptr ? n : 0;
    int64_t v_gap = -1;
    for (size_t i = 0; i + 1 < n; ++i) {
        if (keep != nullptr && keep[i]) continue;
        const int64_t gap = lens[i + 1] - (i == 0 ? 0 : lens[i - 1]);
        if (v_gap < 0 || gap < v_gap) {
            v = i;
            v_gap = gap;
        }
    }
    return v;
}

/// STRATA_CKPT_SPREAD=1 (opt-in): the chain keeps its points spread over the conversation instead of the newest
/// ones.  Least recent use keeps the last `cap` turn checkpoints, which after a few turns all sit in the last few
/// thousand tokens: a prompt that differs further back (an agent gateway that clears an old tool output at ~80K of a
/// 92K conversation, 2026-10-22) then finds no checkpoint before the difference and reads everything from token 0.
/// Here the victim is the item whose removal leaves the smallest gap between its neighbours by length (ties: the
/// least recently used), so the chain thins where it is dense - the turn checkpoints near the end - and the
/// periodic ones further back stay.  Never the root (index 0), the deepest item, the newest item or a pinned one;
/// the tail rule is as above.  With nothing left to choose this is the policy above.
inline size_t eviction_victim_spread(const int64_t* lens, const uint64_t* stamps, size_t n, int64_t cap, const bool* tail,
                                     const bool* pinned) {
    if (lens == nullptr || cap < 3 || n < 4) return eviction_victim(stamps, n, cap, tail, pinned);
    size_t newest = 0, deepest = 0;
    for (size_t i = 1; i < n; ++i) {
        if (stamps[i] > stamps[newest]) newest = i;
        if (lens[i] > lens[deepest]) deepest = i;
    }
    if (tail != nullptr)
        for (size_t i = 1; i < n; ++i)
            if (tail[i] && (pinned == nullptr || !pinned[i]) && i != newest) return i;
    size_t v = n;
    int64_t v_gap = 0;
    for (size_t i = 1; i < n; ++i) {
        if (i == newest || i == deepest || (pinned != nullptr && pinned[i])) continue;
        int64_t below = -1, above = -1;   // the neighbours' lengths: the longest shorter item, the shortest longer one
        for (size_t j = 0; j < n; ++j) {
            if (j == i) continue;
            if (lens[j] <= lens[i] && lens[j] > below) below = lens[j];
            if (lens[j] >= lens[i] && (above < 0 || lens[j] < above)) above = lens[j];
        }
        if (below < 0 || above < 0) continue;   // the shortest or the longest: an end of the chain stays
        const int64_t gap = above - below;
        if (v == n || gap < v_gap || (gap == v_gap && stamps[i] < stamps[v])) {
            v = i;
            v_gap = gap;
        }
    }
    return v != n ? v : eviction_victim(stamps, n, cap, tail, pinned);
}

}  // namespace strata::program::conv_cache
