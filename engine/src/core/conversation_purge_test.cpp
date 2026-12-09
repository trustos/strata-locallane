// CCP (STRATA_METAL_CC_PURGE=1, conversation_buffer.hpp / conversation_cache.hpp): the conversation cache on purgeable
// memory.  No model, no GPU.  The switches are read once a process, so the test is run once for each setting (the
// variants in metal/CMakeLists.txt) and checks what that setting must give:
//   (nothing) / STRATA_METAL_CC_MMAP=1 / + STRATA_METAL_CC_FILE=<dir>     the switch off: every block ordinary memory,
//                                                                          nothing is ever found emptied, nothing is said
//   STRATA_METAL_CC_MMAP=1 STRATA_METAL_CC_PURGE=1 [+ STRATA_METAL_CC_FILE] the switch on (it wins over the file)
//   ... + STRATA_METAL_CC_PURGE_AGING=0                                    parked blocks made volatile with
//                                                                          VM_PURGABLE_NO_AGING (no token: emptied only
//                                                                          by a forced purge)
//   ... + STRATA_METAL_CC_PURGE_GROUP=<0..7>                               parked blocks made volatile in that
//                                                                          volatile group (lower emptied first)
//   ... + STRATA_TEST_CC_PURGE_FAIL=1                                      every purgeable allocation refused: the fall
//                                                                          back to anonymous memory, counted and said
//   STRATA_METAL_CC_PURGE=1 alone                                          ignored (it needs STRATA_METAL_CC_MMAP=1)
//   STRATA_METAL_CC_MMAP=1 STRATA_METAL_CC_FILE=<a folder that is not there> the file's fall back, counted and said
// A block is emptied the way macOS does it to a volatile one - VM_PURGABLE_SET_STATE to VM_PURGABLE_EMPTY on ONE block
// of ONE parked entry of this test - never by asking the system to purge (VM_PURGABLE_PURGE_ALL would empty other
// programs' memory).
#include "strata/core/conversation_cache.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#if !defined(STRATA_GPU_METAL)
int main() { std::printf("conversation_purge_test: skipped (the Metal build only)\n"); }
#else
#include <mach/mach.h>
#include <mach/vm_purgable.h>
#include <sys/mman.h>
#include <unistd.h>

using namespace strata::core;

namespace {
int checks = 0;
int saved_stderr = -1;   // while stderr is captured: where a failure is said
void check(bool value, const char* description) {
    ++checks;
    if (value) return;
    if (saved_stderr >= 0) { std::fflush(stderr); ::dup2(saved_stderr, 2); }
    std::fprintf(stderr, "FAIL: %s\n", description);
    std::exit(1);
}
bool env1(const char* name) {
    const char* v = std::getenv(name);
    return v && std::strcmp(v, "1") == 0;
}
// what this process writes to stderr between the making and end()
struct Captured {
    FILE* file = nullptr;
    Captured() {
        std::fflush(stderr);
        file = std::tmpfile();
        check(file != nullptr, "a temporary file for stderr");
        saved_stderr = ::dup(2);
        ::dup2(::fileno(file), 2);
    }
    std::string end() {
        std::fflush(stderr);
        ::dup2(saved_stderr, 2);
        ::close(saved_stderr);
        saved_stderr = -1;
        std::string out;
        std::rewind(file);
        char buf[4096];
        for (size_t n; (n = std::fread(buf, 1, sizeof buf, file)) > 0;) out.append(buf, n);
        std::fclose(file);
        return out;
    }
};
size_t count_of(const std::string& text, const char* what) {
    size_t n = 0;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + 1)) ++n;
    return n;
}

const size_t MiB = size_t(1) << 20;
struct Block {
    const void* p;
    size_t bytes;
};
template<class Image> std::vector<Block> blocks_of(const Image& image) {
    std::vector<Block> out;
    auto fn = [&](const void* p, size_t n) { out.push_back({p, n}); };
    conversation_blocks(image, fn);
    return out;
}
std::vector<Block> blocks_of(const ConversationBuffer& buffer) {
    std::vector<Block> out;
    buffer.each_block([&](const void* p, size_t n) { out.push_back({p, n}); });
    return out;
}
size_t large_count(const std::vector<Block>& blocks) {
    return (size_t) std::count_if(blocks.begin(), blocks.end(), [](const Block& b) { return b.bytes >= MiB; });
}
size_t large_bytes(const std::vector<Block>& blocks) {
    size_t n = 0;
    for (const Block& b : blocks) if (b.bytes >= MiB) n += b.bytes;
    return n;
}
// every block of 1 MiB or more is in this state, and every smaller one is ordinary memory
bool all_are(const std::vector<Block>& blocks, ConversationBlockState want) {
    for (const Block& b : blocks)
        if (conversation_block_state(b.p, b.bytes) != (b.bytes >= MiB ? want : ConversationBlockState::plain)) return false;
    return true;
}
// macOS's own answer for the address, not through the code under test: -1 when it is not a purgeable block
int raw_state(const void* p) {
    int state = 0;
    return ::vm_purgable_control(mach_task_self(), (vm_address_t) p, VM_PURGABLE_GET_STATE, &state) == KERN_SUCCESS
               ? (state & VM_PURGABLE_STATE_MASK) : -1;
}
bool all_raw(const std::vector<Block>& blocks, int want) {
    for (const Block& b : blocks)
        if (b.bytes >= MiB && raw_state(b.p) != want) return false;
    return true;
}
// the state word GET_STATE gives, UNMASKED (the flag bits included): -1 when it is not a purgeable block
int raw_state_word(const void* p) {
    int state = 0;
    return ::vm_purgable_control(mach_task_self(), (vm_address_t) p, VM_PURGABLE_GET_STATE, &state) == KERN_SUCCESS ? state : -1;
}
// every block of 1 MiB or more has this exact raw word (a state plus flag bits); the smaller ones are the heap's
bool all_raw_flags(const std::vector<Block>& blocks, int state, int flags) {
    for (const Block& b : blocks)
        if (b.bytes >= MiB && raw_state_word(b.p) != (state | flags)) return false;
    return true;
}
// what macOS does to a volatile block when it wants the memory; true when the block was volatile, as a parked one is
bool emptied_by_macos(const Block& b) {
    int state = VM_PURGABLE_EMPTY;
    return ::vm_purgable_control(mach_task_self(), (vm_address_t) b.p, VM_PURGABLE_SET_STATE, &state) == KERN_SUCCESS &&
           (state & VM_PURGABLE_STATE_MASK) == VM_PURGABLE_VOLATILE;
}
// the address is not mapped any more
bool unmapped(const void* p) { return ::msync(const_cast<void*>(p), 4096, MS_ASYNC) == -1 && errno == ENOMEM; }
uint64_t footprint() {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (::task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &info, &count) != KERN_SUCCESS) return 0;
    return info.phys_footprint;
}

void fill(ConversationBytes& b, size_t n, uint32_t seed) {
    b.resize(n);
    for (size_t i = 0; i < n; ++i) b[i] = (uint8_t) ((i * 2654435761u + seed) >> 13);
}
void fill(ConversationBuffer& b, size_t n, uint32_t seed) {
    b.resize(n);
    b.visit(0, n, [&](uint8_t* p, size_t count, size_t at) {
        for (size_t i = 0; i < count; ++i) p[i] = (uint8_t) (((at + i) * 2654435761u + seed) >> 13);
        return true;
    });
}
// A conversation with every kind of block the cache parks: the live state, one checkpoint (its ids the conversation
// less its last token), and one K/V layer - K in two segments unless k_bytes says otherwise, V on the heap (512 KiB),
// a scale array at exactly 1 MiB, the indexer keys.  8 blocks of 1 MiB or more.
SavedConversation conversation(std::initializer_list<int32_t> ids, uint32_t seed, size_t k_bytes = 3 * MiB) {
    SavedConversation s;
    s.live.ids = ids;
    fill(s.live.gdn, 3 * MiB, seed + 1);
    fill(s.live.ple, MiB, seed + 2);
    fill(s.live.tails, 4096, seed + 3);
    ConversationCheckpoint c;
    c.ids.assign(ids.begin(), ids.end() - 1);
    fill(c.gdn, 2 * MiB, seed + 4);
    fill(c.dead, MiB + 5, seed + 5);
    fill(c.block_pos, 100, seed + 6);
    s.checkpoints.push_back(std::move(c));
    ConversationKv layer;
    if (k_bytes == 3 * MiB) {   // two blocks: 2 MiB as captured, then a turn's growth
        fill(layer.k, 2 * MiB, seed + 7);
        layer.k.resize(3 * MiB, (uint8_t) seed);
    } else {
        fill(layer.k, k_bytes, seed + 7);
    }
    fill(layer.v, ConversationBuffer::segment_bytes / 32, seed + 8);
    fill(layer.k_scale, MiB, seed + 9);
    fill(layer.v_scale, 1000, seed + 10);
    fill(layer.pooled, 2 * MiB, seed + 11);
    s.kv.push_back(std::move(layer));
    return s;
}
bool same(const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
    if (!(a.ids == b.ids && a.imgs == b.imgs && a.gdn == b.gdn && a.ple == b.ple && a.tails == b.tails && a.dead == b.dead &&
          a.block_pos == b.block_pos && a.pinned == b.pinned && a.stage_parts.size() == b.stage_parts.size())) return false;
    for (size_t i = 0; i < a.stage_parts.size(); ++i)
        if (!same(a.stage_parts[i], b.stage_parts[i])) return false;
    return true;
}
bool same(const ConversationKv& a, const ConversationKv& b) {
    return a.k == b.k && a.v == b.v && a.k_scale == b.k_scale && a.v_scale == b.v_scale && a.pooled == b.pooled;
}
bool same(const SavedConversation& a, const SavedConversation& b) {
    if (!(same(a.live, b.live) && a.cvec == b.cvec && a.checkpoints.size() == b.checkpoints.size() && a.kv.size() == b.kv.size() &&
          a.stage_images.size() == b.stage_images.size())) return false;
    for (size_t i = 0; i < a.checkpoints.size(); ++i)
        if (!same(a.checkpoints[i], b.checkpoints[i])) return false;
    for (size_t i = 0; i < a.kv.size(); ++i)
        if (!same(a.kv[i], b.kv[i])) return false;
    for (size_t i = 0; i < a.stage_images.size(); ++i)
        if (!same(a.stage_images[i], b.stage_images[i])) return false;
    return true;
}
std::vector<int32_t> after(const std::vector<int32_t>& ids) {   // a prompt that goes on from the conversation
    std::vector<int32_t> p = ids;
    p.push_back(999);
    return p;
}

// a copy of the cache would read the parked entries' bytes
static_assert(!std::is_copy_constructible_v<ConversationCache> && !std::is_copy_assignable_v<ConversationCache>);
}

int main() {
    const bool mm = env1("STRATA_METAL_CC_MMAP");
    const bool purge = mm && env1("STRATA_METAL_CC_PURGE");
    const bool refused = purge && env1("STRATA_TEST_CC_PURGE_FAIL");
    const char* dir = std::getenv("STRATA_METAL_CC_FILE");
    const bool file = mm && !purge && dir && dir[0];
    const bool file_missing = file && ::access(dir, W_OK) != 0;
    const bool real = purge && !refused;        // the large blocks really are purgeable memory
    const bool falls = refused || file_missing;  // every large block falls back to anonymous memory
    // how this variant asks parked blocks to be made volatile (they only matter when the blocks are purgeable)
    const char* ag = std::getenv("STRATA_METAL_CC_PURGE_AGING");
    const bool noaging = real && ag && std::strcmp(ag, "0") == 0;
    const char* gp = std::getenv("STRATA_METAL_CC_PURGE_GROUP");
    const int group = real && gp && gp[0] >= '0' && gp[0] <= '7' && gp[1] == 0 ? gp[0] - '0' : -1;
    const ConversationBlockState plain = ConversationBlockState::plain;
    const ConversationBlockState out = real ? ConversationBlockState::nonvolatile : plain;     // outside the cache
    const ConversationBlockState parked = real ? ConversationBlockState::volatile_ : plain;    // in it
    std::printf("conversation_purge_test: %s\n", real ? "the cache on purgeable memory"
                : refused ? "purgeable allocations refused: the fall back"
                : file ? (file_missing ? "the file mapping's fall back" : "the switch off (file mapping)")
                : mm ? "the switch off (anonymous mappings)" : "the switch off (the heap)");

    check(conversation_segments_mmap() == mm, "the mapped segments follow STRATA_METAL_CC_MMAP=1");
    check(conversation_segments_purgeable() == purge, "purgeable memory: STRATA_METAL_CC_PURGE=1 with STRATA_METAL_CC_MMAP=1, and only then");
    check((conversation_segments_file_dir() != nullptr) == file, "the file mapping is used only without the purge switch (it wins)");
    check(conversation_segments_external() == (purge || file), "one answer to 'is the cache outside the footprint': the file or purgeable memory");
    const size_t m0 = conversation_segments_mapped();
    const uint64_t f0 = conversation_segments_fallbacks();
    check(m0 == 0 && f0 == 0, "nothing mapped and nothing fallen back at the start");
    size_t large_made = 0;   // the blocks of 1 MiB or more this test asked for (each one falls back in the fall-back variants)

    {   // 1. the allocator: which blocks are purgeable, what they are when made, and that freeing gives them back
        Captured said;
        ConversationBytes big, small, huge;
        big.reserve(2 * MiB);
        small.reserve(MiB - 1);
        ++large_made;
        check(conversation_block_state(big.data(), big.capacity()) == out, "a block of 1 MiB or more is purgeable and non-volatile when made (with the switch)");
        check(raw_state(big.data()) == (real ? VM_PURGABLE_NONVOLATILE : -1), "and macOS says the same of it");
        check(conversation_block_state(small.data(), small.capacity()) == plain && raw_state(small.data()) == -1,
              "a block under 1 MiB is the heap's, never purgeable");
        check(conversation_segments_mapped() == m0 + (mm ? 2 * MiB : 0), "the mapped-bytes counter counts the large block");
        huge.reserve(256 * MiB);   // one block, no page of it touched
        ++large_made;
        check(conversation_block_state(huge.data(), huge.capacity()) == out, "a 256 MiB block is one purgeable block");
        const void* was = big.data();
        big = ConversationBytes{};
        huge = ConversationBytes{};
        check(conversation_segments_mapped() == m0, "freed: the counter is back");
        if (mm) check(unmapped(was), "freed: the block's address is unmapped (vm_deallocate for a purgeable block and for one that fell back)");
        ConversationBuffer buffer;
        buffer.resize(ConversationBuffer::segment_bytes + ConversationBuffer::segment_bytes / 2, 1);
        large_made += 2;
        const auto segs = blocks_of(buffer);
        check(segs.size() == 2 && segs[0].bytes == ConversationBuffer::segment_bytes && all_are(segs, out),
              "a buffer's segments are each their own block (16 MiB and 8 MiB)");
        const std::string text = said.end();
        if (!falls) check(text.empty(), "the allocator says nothing when no block falls back");
    }
    check(conversation_segments_mapped() == m0, "nothing mapped is left");

    {   // 2. one block's state changes
        ConversationBytes b(2 * MiB, 0x5a);
        ++large_made;
        auto intact = [&] { return std::all_of(b.begin(), b.end(), [](uint8_t v) { return v == 0x5a; }); };
        check(conversation_block_hold(b.data(), b.capacity()), "holding a block that was never released: it is there");
        check(conversation_block_emptied(b.data(), b.capacity()) == false, "and not emptied");
        if (real) {
            check(conversation_block_release(b.data(), b.capacity()) && raw_state(b.data()) == VM_PURGABLE_VOLATILE, "released: volatile");
            check(conversation_block_state(b.data(), b.capacity()) == ConversationBlockState::volatile_, "its state reads volatile");
            check(conversation_block_release(b.data(), b.capacity()), "releasing twice is the same");
            check(conversation_block_hold(b.data(), b.capacity()) && raw_state(b.data()) == VM_PURGABLE_NONVOLATILE && intact(),
                  "held again: non-volatile, and its bytes are as they were (macOS did not need the memory)");
            check(conversation_block_hold(b.data(), b.capacity()), "holding twice is the same");
            check(conversation_block_release(b.data(), b.capacity()) && emptied_by_macos({b.data(), b.capacity()}), "released, then emptied by macOS");
            check(conversation_block_emptied(b.data(), b.capacity()) && conversation_block_state(b.data(), b.capacity()) == ConversationBlockState::emptied,
                  "an emptied block is seen without changing it");
            check(raw_state(b.data()) == VM_PURGABLE_EMPTY, "asking did not change it");
            check(!conversation_block_hold(b.data(), b.capacity()), "holding an emptied block says its bytes are gone");
            check(raw_state(b.data()) == VM_PURGABLE_NONVOLATILE && std::all_of(b.begin(), b.end(), [](uint8_t v) { return v == 0; }),
                  "what is left of it reads as zero: the reason it must never be used");
        } else {
            check(!conversation_block_release(b.data(), b.capacity()) && conversation_block_state(b.data(), b.capacity()) == plain && intact(),
                  "ordinary memory is never made volatile");
            check(conversation_block_hold(b.data(), b.capacity()) && !conversation_block_emptied(b.data(), b.capacity()), "and is always there");
        }
    }

    const size_t one = conversation({1, 2, 3}, 0).bytes();   // every conversation of this test with three ids
    large_made += 8;
    {   // 3. parked: volatile; taken: non-volatile and the same bytes; the K/V retained for the next park: non-volatile
        Captured said;
        ConversationCache cache(size_t(4) << 30, 8);
        SavedConversation a = conversation({1, 2, 3}, 10, ConversationBuffer::segment_bytes + ConversationBuffer::segment_bytes / 2);
        const SavedConversation ref = a;   // a copy of an image outside the cache: its own blocks
        large_made += 16;
        const auto blocks = blocks_of(a);
        const size_t a_bytes = a.bytes();
        check(large_count(blocks) == 8 && blocks.size() == 12, "the conversation's blocks: 8 of 1 MiB or more, 4 small");
        check(cache.volatile_bytes() == 0, "an empty cache holds no volatile bytes");
        check(all_are(blocks, out) && all_are(blocks_of(ref), out), "being built, and a copy: non-volatile");
        check(conversation_segments_mapped() == m0 + (mm ? 2 * large_bytes(blocks) : 0), "both are counted as mapped");
        const uint64_t fp_out = footprint();
        check(cache.put(std::move(a)), "parked");
        check(all_are(blocks, parked), "parked: every block of 1 MiB or more is volatile (with the switch), the small ones are the heap's");
        if (real) check(all_raw(blocks, VM_PURGABLE_VOLATILE), "macOS says volatile of every one");
        if (real) {
            // the ageing/group switches ride in the state word's flag bits (bits 8-10 the group, bit 16 no-aging).
            // First ask, on a scratch block and not through the code under test, whether this macOS's GET_STATE
            // reports those bits at all; if it does, every parked block must carry the ones this variant asked for.
            const int want_flags = (noaging ? VM_PURGABLE_NO_AGING : 0) | (group >= 0 ? (group << VM_VOLATILE_GROUP_SHIFT) : 0);
            if (want_flags != 0) {
                bool reported = false;
                {
                    ConversationBytes scratch(MiB, 0);   // one purgeable block of its own
                    int set = VM_PURGABLE_VOLATILE | want_flags;
                    reported = ::vm_purgable_control(mach_task_self(), (vm_address_t) scratch.data(), VM_PURGABLE_SET_STATE, &set) == KERN_SUCCESS &&
                               (raw_state_word(scratch.data()) & want_flags) == want_flags;
                }
                if (!reported)
                    std::printf("conversation_purge_test: this macOS's GET_STATE does not report the ageing/group bits: "
                                "only the masked state is checked\n");
                else
                    check(all_raw_flags(blocks, VM_PURGABLE_VOLATILE, want_flags),
                          "a parked block's raw state carries the ageing/group bits this variant asked for");
            }
        }
        check(cache.release_refused() == 0, "macOS refused none");
        // the ledger's count: the parked entry's blocks of 1 MiB or more (a block macOS refused to make volatile,
        // as in the fall-back variant, is counted too: it stays in the footprint, so the ledger errs towards less room)
        check(cache.volatile_bytes() == (purge ? large_bytes(blocks) : 0),
              "volatile_bytes: the parked entry's blocks of 1 MiB or more, 0 without the switch");
        check(all_are(blocks_of(ref), out), "the copy outside the cache stays non-volatile");
        const uint64_t fp_parked = footprint();
        if (real) check(fp_out > fp_parked && fp_out - fp_parked >= large_bytes(blocks) / 10 * 9,
                        "parked: the conversation's bytes left the process's footprint");
        check(cache.size() == 1 && cache.bytes() == a_bytes && conversation_segments_mapped() == m0 + (mm ? 2 * large_bytes(blocks) : 0),
              "the entry and byte counts, and the mapped bytes, do not change with the state");
        size_t held_ids = 0;
        cache.each_held([&](const std::vector<int32_t>& ids, bool whole) { held_ids += ids.size() + (whole ? 100 : 0); });
        check(held_ids == 3 + 100 + 2, "each_held hands out the token ids only");
        const auto m = cache.best(after({1, 2, 3}), {}, true);
        check(m.tokens == 3 && m.live, "found by its tokens (they are not in the volatile blocks)");
        std::optional<SavedConversation> back = cache.take_intact(m.index);
        check(back.has_value() && cache.size() == 0 && cache.bytes() == 0, "taken out");
        check(cache.volatile_bytes() == 0, "taken out: nothing volatile is left");
        const auto back_blocks = blocks_of(*back);
        check(back_blocks.size() == blocks.size() && std::equal(blocks.begin(), blocks.end(), back_blocks.begin(),
                  [](const Block& x, const Block& y) { return x.p == y.p && x.bytes == y.bytes; }), "the same blocks (nothing was copied)");
        check(all_are(back_blocks, out), "taken out: every block non-volatile before anything reads it");
        if (real) check(all_raw(back_blocks, VM_PURGABLE_NONVOLATILE), "macOS says non-volatile of every one");
        check(same(*back, ref), "the round trip returns identical bytes");
        if (real) check(footprint() >= fp_parked + large_bytes(blocks) / 10 * 9, "taken out: its bytes are in the footprint again");
        check(cache.purged().entries == 0 && cache.purged().bytes == 0, "nothing was emptied");

        // the restore keeps the K/V for the next park, which WRITES into it
        std::vector<Block> kv_blocks = blocks_of(back->kv[0]);
        cache.retain(std::move(back->kv), 3);
        check(cache.retained_bytes() > 0 && all_are(kv_blocks, out), "the retained K/V is non-volatile");
        check(cache.volatile_bytes() == 0, "the retained K/V is never volatile: volatile_bytes does not count it");
        SavedConversation other = conversation({7, 8, 9}, 20);
        large_made += 8;
        const auto other_blocks = blocks_of(other);
        check(cache.put(std::move(other)) && all_are(other_blocks, parked) && all_are(kv_blocks, out),
              "another conversation parks beside it: that one volatile, the retained K/V still non-volatile");
        ConversationKvReuse reuse = cache.take_reuse();
        check(reuse.kv.size() == 1 && all_are(blocks_of(reuse), out), "handed to the next park: non-volatile");
        fill(reuse.kv[0].k, reuse.kv[0].k.size(), 77);   // the next park writes its K into the retained buffers
        SavedConversation next = conversation({1, 2, 3, 4}, 30);
        large_made += 8;
        next.kv = std::move(reuse.kv);
        const SavedConversation next_ref = next;
        large_made += 8;
        const auto next_blocks = blocks_of(next);
        check(cache.put(std::move(next)) && all_are(next_blocks, parked), "parked with the reused K/V: volatile again");
        const auto m2 = cache.best(after({1, 2, 3, 4}), {}, true);
        std::optional<SavedConversation> back2 = cache.take_intact(m2.index);
        check(m2.tokens == 4 && back2 && same(*back2, next_ref) && all_are(blocks_of(*back2), out), "and it comes back whole");
        SavedConversation plain_take = cache.take(cache.best(after({7, 8, 9}), {}, true).index);
        check(plain_take.live.ids.size() == 3 && all_are(blocks_of(plain_take), out), "take() gives a non-volatile image too");
        check(cache.size() == 0 && cache.bytes() == 0, "the cache is empty");
        const std::string text = said.end();
        if (!falls) check(text.empty(), "parking, taking and retaining say nothing on stderr");
    }
    check(conversation_segments_mapped() == m0, "nothing mapped is left");

    if (real) {
        {   // 4. retain() itself: what it is given becomes non-volatile; a K/V with an emptied block is not retained
            ConversationCache cache(size_t(4) << 30, 8);
            std::vector<ConversationKv> loose(1);
            fill(loose[0].k, 2 * MiB, 1);
            const auto lb = blocks_of(loose[0]);
            check(conversation_block_release(lb[0].p, lb[0].bytes), "a K/V with a volatile block");
            cache.retain(std::move(loose), 10);
            check(cache.retained_bytes() > 0 && raw_state(lb[0].p) == VM_PURGABLE_NONVOLATILE, "retain makes it non-volatile");
            std::vector<ConversationKv> lost(1);
            fill(lost[0].k, 2 * MiB, 1);
            const auto xb = blocks_of(lost[0]);
            check(conversation_block_release(xb[0].p, xb[0].bytes) && emptied_by_macos(xb[0]), "a K/V with an emptied block");
            cache.retain(std::move(lost), 10);
            check(cache.retained_bytes() == 0, "is not retained (and the K/V retained before it is dropped, as retain always does)");
        }
        check(conversation_segments_mapped() == m0, "nothing mapped is left");

        {   // 5. an emptied entry is gone when it is taken: the driver's loop goes on to the next best one
            ConversationCache cache(size_t(4) << 30, 8);
            SavedConversation a = conversation({1, 2, 3}, 40), b = conversation({1, 2, 3, 4, 5}, 50), c = conversation({9, 9, 9}, 60);
            const SavedConversation a_ref = a;
            const size_t a_bytes = a.bytes(), b_bytes = b.bytes(), c_bytes = c.bytes();
            const auto b_k = blocks_of(b.kv[0].k);
            const Block c_live{c.live.gdn.data(), c.live.gdn.capacity()};
            const size_t b_large = large_bytes(blocks_of(b));
            check(b_k.size() == 2, "K in two segments");
            // b before a: parking a conversation drops the parked ones it extends (live_extended_by, upstream #6833), so
            // b parked after a would replace it; parked first, b stays and a (shorter) stays beside it
            check(cache.put(std::move(b)) && cache.put(std::move(a)) && cache.put(std::move(c)) && cache.size() == 3, "three parked");
            const size_t held = cache.bytes(), mapped = conversation_segments_mapped();
            check(held == a_bytes + b_bytes + c_bytes, "their bytes");
            check(emptied_by_macos(b_k[1]), "macOS empties the second K segment of the longest one");
            check(cache.size() == 3 && cache.bytes() == held, "the cache has not looked yet");
            const std::vector<int32_t> prompt{1, 2, 3, 4, 5, 6};
            auto m = cache.best(prompt, {}, true);
            check(m.tokens == 5, "its tokens still match");
            std::optional<SavedConversation> incoming;
            int tries = 0;
            while (m.tokens > 0) {   // generate.cpp's restore
                ++tries;
                incoming = cache.take_intact(m.index);
                if (incoming) break;
                m = cache.best(prompt, {}, true);
            }
            check(tries == 2 && incoming && m.tokens == 3 && m.live, "the emptied one is gone; the next best entry is taken");
            check(same(*incoming, a_ref) && all_are(blocks_of(*incoming), ConversationBlockState::nonvolatile), "whole and non-volatile");
            check(cache.purged().entries == 1 && cache.purged().bytes == b_bytes, "one emptied conversation counted, with its bytes");
            check(cache.size() == 1 && cache.bytes() == c_bytes, "the entry and byte counts are right");
            check(cache.evictions() == 0 && cache.superseded() == 0, "it is neither an eviction nor a superseded copy");
            check(conversation_segments_mapped() == mapped - b_large, "its blocks were freed, whatever state each was in");
            check(cache.best(prompt, {}, true).tokens == 0, "nothing else matches: a fresh read");
            check(emptied_by_macos(c_live), "macOS empties the live state of the last one");
            SavedConversation none = cache.take(0);
            check(none.live.ids.empty() && none.bytes() == 0 && cache.size() == 0 && cache.bytes() == 0, "take() of an emptied entry gives an empty image");
            check(cache.purged().entries == 2 && cache.purged().bytes == b_bytes + c_bytes, "and counts it");
        }
        check(conversation_segments_mapped() == m0, "nothing mapped is left");

        {   // 6. the sweep: drops what macOS emptied, counts it, leaves the others volatile
            ConversationCache cache(size_t(4) << 30, 8);
            SavedConversation d = conversation({20, 21, 22}, 70), e = conversation({30, 31, 32}, 80), f = conversation({40, 41, 42}, 90);
            SavedConversation g = conversation({50, 51, 52}, 100);
            f.checkpoints[0].pinned = true;
            const SavedConversation d_ref = d;
            const auto d_blocks = blocks_of(d), g_blocks = blocks_of(g);
            const auto e_blocks = blocks_of(e), f_blocks = blocks_of(f);
            const Block e_state{e.checkpoints[0].gdn.data(), e.checkpoints[0].gdn.capacity()};   // a checkpoint's state
            const Block f_keys = blocks_of(f.kv[0].pooled)[0];                                     // the indexer keys
            check(cache.put(std::move(d)) && cache.put(std::move(e)) && cache.put(std::move(f)) && cache.put(std::move(g)), "four parked");
            check(cache.pinned_bytes() == one, "one of them holds a pinned prefix");
            check(cache.volatile_bytes() == large_bytes(d_blocks) + large_bytes(e_blocks) + large_bytes(f_blocks) + large_bytes(g_blocks),
                  "volatile_bytes: all four parked entries");
            check(cache.sweep_purged().entries == 0 && cache.size() == 4, "a sweep with nothing emptied drops nothing");
            check(emptied_by_macos(e_state) && emptied_by_macos(f_keys), "macOS empties a checkpoint's state of one and the indexer keys of another");
            const auto gone = cache.sweep_purged();
            check(gone.entries == 2 && gone.bytes == 2 * one, "the sweep drops both and says so");
            check(cache.size() == 2 && cache.bytes() == 2 * one && cache.pinned_bytes() == 0, "the counts are honest (a pinned one that was emptied is gone too)");
            check(cache.volatile_bytes() == large_bytes(d_blocks) + large_bytes(g_blocks),
                  "an emptied entry swept out stops counting in volatile_bytes");
            check(cache.purged().entries == 2 && cache.purged().bytes == 2 * one && cache.evictions() == 0, "the running total; no eviction");
            check(cache.sweep_purged().entries == 0, "a second sweep finds nothing");
            check(all_are(d_blocks, ConversationBlockState::volatile_) && all_are(g_blocks, ConversationBlockState::volatile_),
                  "the sweep only asks: the others stay volatile");
            check(cache.best(after({30, 31, 32}), {}, true).tokens == 0 && cache.best(after({40, 41, 42}), {}, true).tokens == 0,
                  "the emptied ones are not matched any more");
            auto back = cache.take_intact(cache.best(after({20, 21, 22}), {}, true).index);
            check(back && same(*back, d_ref), "an untouched one comes back whole");
        }
        check(conversation_segments_mapped() == m0, "nothing mapped is left");

        {   // 7. room is made after the sweep: an emptied entry holds no slot and no bytes, so no intact one is evicted for it
            ConversationCache slots(size_t(4) << 30, 2);
            SavedConversation g = conversation({1, 2, 3}, 1), h = conversation({4, 5, 6}, 2);
            const Block h_k = blocks_of(h.kv[0].k)[0];
            check(slots.put(std::move(g)) && slots.put(std::move(h)) && slots.size() == 2, "two slots, both taken");
            check(emptied_by_macos(h_k), "macOS empties the newer one");
            check(slots.put(conversation({7, 8, 9}, 3)), "a third parks");
            check(slots.size() == 2 && slots.evictions() == 0 && slots.purged().entries == 1, "in the emptied one's slot: the oldest was not evicted");
            check(slots.best(after({1, 2, 3}), {}, true).tokens == 3 && slots.best(after({7, 8, 9}), {}, true).tokens == 3 &&
                  slots.best(after({4, 5, 6}), {}, true).tokens == 0, "the oldest and the new one are held");
            ConversationCache tight(2 * one + 64, 8);
            SavedConversation j = conversation({1, 2, 3}, 4), k = conversation({4, 5, 6}, 5);
            const Block k_scale = blocks_of(k.kv[0].k_scale)[0];
            check(tight.put(std::move(j)) && tight.put(std::move(k)) && !tight.can_fit(one), "a budget of two, full");
            check(emptied_by_macos(k_scale), "macOS empties the scales of the newer one");
            check(tight.put(conversation({7, 8, 9}, 6)) && tight.size() == 2 && tight.evictions() == 0 && tight.bytes() == 2 * one,
                  "the third takes the emptied one's bytes: no eviction");
            // the budget moves (elastic slots): what macOS emptied is not counted as freed, and no intact entry goes for it
            ConversationCache moved(size_t(4) << 30, 8);
            SavedConversation p = conversation({1, 2, 3}, 7), q = conversation({4, 5, 6}, 8);
            const Block q_state{q.live.ple.data(), q.live.ple.capacity()};
            check(moved.put(std::move(p)) && moved.put(std::move(q)), "two parked");
            check(emptied_by_macos(q_state), "macOS empties the newer one");
            const auto sb = moved.set_budget(one + 64);
            check(sb.freed == 0 && moved.size() == 1 && moved.evictions() == 0 && moved.best(after({1, 2, 3}), {}, true).tokens == 3,
                  "a budget lowered to one: the emptied one went, the intact one stays, nothing counted as freed");
            // evicting and clearing entries in every state
            ConversationCache mixed(size_t(4) << 30, 8);
            SavedConversation x = conversation({1, 2, 3}, 9), y = conversation({4, 5, 6}, 10);
            const Block y_k = blocks_of(y.kv[0].k)[1];
            check(mixed.put(std::move(x)) && mixed.put(std::move(y)) && mixed.put(conversation({7, 8, 9}, 11)), "three parked");
            check(emptied_by_macos(y_k) && mixed.evict_oldest() && mixed.clear() == 2, "a volatile one evicted; an emptied and a volatile one cleared");
        }
        check(conversation_segments_mapped() == m0, "nothing mapped is left");

        {   // 8. a layer split's shape: the stage images and the checkpoints' stage parts are parked blocks too
            ConversationCache cache(size_t(4) << 30, 8);
            auto staged = [](std::initializer_list<int32_t> ids, uint32_t seed) {
                SavedConversation s = conversation(ids, seed);
                s.checkpoints[0].stage_parts.resize(1);
                fill(s.checkpoints[0].stage_parts[0].gdn, 2 * MiB, seed + 20);
                SavedConversation stage;
                stage.live.ids = ids;
                stage.kv.resize(1);
                fill(stage.kv[0].k, 2 * MiB, seed + 21);
                stage.checkpoints.resize(1);
                fill(stage.checkpoints[0].tails, MiB, seed + 22);
                s.stage_images.push_back(std::move(stage));
                return s;
            };
            SavedConversation s = staged({60, 61, 62}, 110);
            const SavedConversation s_ref = s;
            const auto blocks = blocks_of(s);
            check(large_count(blocks) == 11, "8 blocks and 3 of the stage");
            check(cache.put(std::move(s)) && all_raw(blocks, VM_PURGABLE_VOLATILE), "parked: the stage's blocks are volatile too");
            auto back = cache.take_intact(0);
            check(back && same(*back, s_ref) && all_raw(blocks, VM_PURGABLE_NONVOLATILE), "taken: all non-volatile, identical");
            const Block stage_k = blocks_of(back->stage_images[0].kv[0].k)[0];
            check(cache.put(std::move(*back)) && emptied_by_macos(stage_k), "parked again; macOS empties the stage image's K");
            check(!cache.take_intact(0).has_value() && cache.size() == 0, "the whole conversation is gone");
            SavedConversation t = staged({70, 71, 72}, 120);
            const Block part{t.checkpoints[0].stage_parts[0].gdn.data(), t.checkpoints[0].stage_parts[0].gdn.capacity()};
            check(cache.put(std::move(t)) && emptied_by_macos(part), "another; macOS empties a checkpoint's stage part");
            check(cache.sweep_purged().entries == 1 && cache.size() == 0 && cache.bytes() == 0, "the sweep sees it");
        }
        check(conversation_segments_mapped() == m0, "nothing mapped is left");

        {   // 9. what the sweep costs: 16 GiB parked in 16 MiB blocks (1,025 of them; no page is touched, so no memory is used)
            using Clock = std::chrono::steady_clock;
            auto us = [](Clock::time_point from) { return std::chrono::duration<double, std::micro>(Clock::now() - from).count(); };
            ConversationCache cache(size_t(32) << 30, 4);
            SavedConversation big;
            big.live.ids = {100, 101, 102};
            big.checkpoints.resize(205);
            for (auto& c : big.checkpoints)
                for (ConversationBytes* b : {&c.gdn, &c.ple, &c.tails, &c.dead, &c.block_pos}) b->reserve(ConversationBuffer::segment_bytes);
            const auto blocks = blocks_of(big);
            check(large_count(blocks) == 1025 && large_bytes(blocks) == 1025 * ConversationBuffer::segment_bytes, "1,025 blocks of 16 MiB");
            auto t = Clock::now();
            check(cache.put(std::move(big)), "parked");
            const double put_us = us(t);
            check(all_raw(blocks, VM_PURGABLE_VOLATILE), "all volatile");
            double sweep_us = 1e300;
            for (int i = 0; i < 5; ++i) {
                t = Clock::now();
                check(cache.sweep_purged().entries == 0, "the sweep finds nothing emptied");
                sweep_us = std::min(sweep_us, us(t));
            }
            t = Clock::now();
            auto back = cache.take_intact(0);
            const double take_us = us(t);
            check(back && all_raw(blocks, VM_PURGABLE_NONVOLATILE), "taken: all non-volatile");
            std::printf("conversation_purge_test: 16 GiB parked in 1,025 blocks of 16 MiB: the sweep %.0f us (best of 5), parking "
                        "(1,025 made volatile) %.0f us, taking (1,025 made non-volatile and checked) %.0f us\n", sweep_us, put_us, take_us);
            check(sweep_us < 50000.0, "the sweep of 16 GiB takes under 50 ms (measured: about a third of a millisecond)");
        }
        check(conversation_segments_mapped() == m0, "nothing mapped is left");
        check(conversation_segments_fallbacks() == 0, "no block fell back");
    } else {
        // the switch off, or every large block fallen back to ordinary memory: nothing is ever volatile or emptied
        ConversationCache cache(size_t(4) << 30, 2);
        SavedConversation a = conversation({1, 2, 3}, 40), b = conversation({4, 5, 6}, 50);
        large_made += 16;
        const SavedConversation a_ref = a;
        large_made += 8;
        const auto a_blocks = blocks_of(a);
        check(cache.put(std::move(a)) && cache.put(std::move(b)), "two parked");
        check(all_are(a_blocks, plain) && all_raw(a_blocks, -1), "parked blocks are ordinary memory");
        check(cache.sweep_purged().entries == 0 && cache.size() == 2, "the sweep does nothing");
        check(cache.put(conversation({7, 8, 9}, 60)) && cache.size() == 2 && cache.evictions() == 1, "a third evicts the oldest, as ever");
        large_made += 8;
        check(cache.best(after({1, 2, 3}), {}, true).tokens == 0, "the oldest is gone");
        check(cache.put(conversation({1, 2, 3}, 40)) && cache.evictions() == 2, "parked again");
        large_made += 8;
        auto back = cache.take_intact(cache.best(after({1, 2, 3}), {}, true).index);
        check(back && same(*back, a_ref), "take_intact always gives the entry, identical");
        check(cache.purged().entries == 0 && cache.purged().bytes == 0 && cache.release_refused() == 0, "nothing emptied, nothing refused");
    }
    check(conversation_segments_mapped() == m0, "the mapped-bytes counter is back where it started");

    if (falls) {   // the fall back is counted for every block and said at the 1st, 2nd, 4th, 8th, ...
        const uint64_t n0 = conversation_segments_fallbacks();
        check(n0 == large_made, "every block of 1 MiB or more this test made fell back and was counted");
        uint64_t lines = 0;
        for (uint64_t n = n0 + 1; n <= n0 + 40; ++n) lines += (n & (n - 1)) == 0;
        Captured said;
        {
            std::vector<ConversationBytes> more(40);
            for (auto& b : more) b.reserve(MiB);
            check(conversation_segments_mapped() == m0 + 40 * MiB, "the blocks that fell back are counted as mapped");
            check(conversation_block_state(more[0].data(), more[0].capacity()) == plain, "and are ordinary memory");
        }
        const std::string text = said.end();
        check(conversation_segments_fallbacks() == n0 + 40, "40 more counted");
        check(count_of(text, "could not be made") == lines && count_of(text, "\n") == lines, "said at the powers of two only");
        check(lines == 0 || count_of(text, refused ? "a purgeable block of 1048576 bytes" : "a file-backed block of 1048576 bytes") == lines,
              "the line names the kind of block and its size");
        check(conversation_segments_mapped() == m0, "and they are given back");
    } else {
        check(conversation_segments_fallbacks() == 0, "no block fell back");
    }
    std::printf("conversation_purge_test: %d checks passed\n", checks);
}
#endif
