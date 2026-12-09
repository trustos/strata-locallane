#pragma once

#include "strata/core/conversation_segment_pool.hpp"
#include "strata/core/progress.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <new>
#include <utility>
#include <vector>
#if defined(STRATA_GPU_METAL)
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <mach/mach.h>          // CCP: vm_allocate / vm_deallocate / vm_purgable_control (STRATA_METAL_CC_PURGE)
#include <mach/vm_purgable.h>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <string>
#include <cstdlib>
#include <memory>
#include <new>
#endif

namespace strata::core {
#if defined(STRATA_GPU_METAL)

// B4 (docs/METAL_ELASTIC_B_SPEC.md 5.3, 6.2 step 2, 11; STRATA_METAL_CC_MMAP=1): the parked conversations' segments of
// 1 MiB or more come from mmap(MAP_ANON) and go back with munmap, so an eviction gives the memory back to macOS at once
// (freed 16 MiB malloc blocks stay in the process: the CC review, METAL_BATCH_SPEC).  The switch is read once, at the
// first allocation, so every block is freed the way it was made.  Without it: operator new and delete, as
// std::allocator does (the segments behave exactly as std::vector<uint8_t>'s).
inline bool conversation_segments_mmap() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_METAL_CC_MMAP");
        return v && v[0] == '1' && v[1] == 0;
    }();
    return on;
}
// IP9 (STRATA_METAL_CC_FILE=<dir>, with STRATA_METAL_CC_MMAP=1): the mapped segments are backed by an unlinked file
// in <dir> (MAP_SHARED) instead of anonymous memory, so under memory pressure macOS writes a parked conversation to the
// SSD and reads it back on its next turn, where the cache would otherwise drop it and the prompt be read again.  The
// pages are file-backed, not the process's anonymous footprint.  Read once, like the switch above; a file that cannot
// be made falls back to MAP_ANON.  Unset (the default): nothing changes.
// CCP (STRATA_METAL_CC_PURGE=1, with STRATA_METAL_CC_MMAP=1; it wins over STRATA_METAL_CC_FILE): the blocks of 1 MiB or
// more come from vm_allocate(VM_FLAGS_PURGABLE) and go back with vm_deallocate.  A block is made non-volatile, and the
// ConversationCache makes a parked conversation's blocks VOLATILE for as long as it sits in the cache: volatile pages
// are outside the process's footprint, stay resident and are never written to the SSD (the file mapping's dirty pages
// are flushed within about a minute, pressure or not: 0.7 GiB written per GiB parked, 2026-11-12), and macOS may
// empty a volatile block at any time, the whole block at once.  An emptied block reads as zero, so its conversation
// is gone: the cache finds that out (the state the block had comes back when it is made non-volatile) before any
// byte is read, and the conversation counts as never parked.  THE RULE, kept by ConversationCache alone: a block is
// volatile only while it is part of an entry in the cache; everything outside it (a conversation being captured or
// taken out, the live session's checkpoints, the K/V retained for the next park) is non-volatile.
// Read once, like the switches above.  Unset (the default): nothing changes.
inline bool conversation_segments_purgeable() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_METAL_CC_PURGE");
        return v && v[0] == '1' && v[1] == 0 && conversation_segments_mmap();
    }();
    return on;
}
// CCP, read once with STRATA_METAL_CC_PURGE=1: HOW a parked block is made volatile.  Both unset: the state word passed
// to vm_purgable_control is exactly VM_PURGABLE_VOLATILE, as before these switches existed.
// STRATA_METAL_CC_PURGE_AGING: unset or 1 = as today - macOS gives the volatile block a token and empties it when the
// token is ripe, at the start of every pageout scan, before file pages are reclaimed.  0 = VM_PURGABLE_NO_AGING: the
// block gets no token and is emptied only by a forced purge under memory pressure.  Any other value: as today.
inline bool conversation_purge_no_aging() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_METAL_CC_PURGE_AGING");
        return v && v[0] == '0' && v[1] == 0;
    }();
    return on;
}
// STRATA_METAL_CC_PURGE_GROUP: volatile objects sit in one of 8 groups (bits 8-10 of the state word); lower groups
// are emptied first.  Unset = as today (no group bits asked, which is group 0); 0..7 = VM_VOLATILE_GROUP_<n>.  Any
// other value: ignored, with one line on stderr at the start.  -1: as today.
inline int conversation_purge_group() {
    static const int g = [] {
        const char* v = std::getenv("STRATA_METAL_CC_PURGE_GROUP");
        if (!v || !v[0]) return -1;
        if (v[0] >= '0' && v[0] <= '7' && v[1] == 0) return v[0] - '0';
        std::fprintf(stderr, "strata: conversation cache: STRATA_METAL_CC_PURGE_GROUP=%s is not 0..7: ignored "
                             "(the default group)\n", v);
        return -1;
    }();
    return g;
}
/// The state word that makes a parked block volatile: VM_PURGABLE_VOLATILE plus, with the two switches above,
/// VM_PURGABLE_NO_AGING and the group bits.  Read once, like the switches themselves.
inline int conversation_purge_volatile_state() {
    static const int state = [] {
        int s = VM_PURGABLE_VOLATILE;
        if (conversation_purge_no_aging()) s |= VM_PURGABLE_NO_AGING;
        const int g = conversation_purge_group();
        if (g >= 0) s |= VM_VOLATILE_GROUP_0 + (g << VM_VOLATILE_GROUP_SHIFT);
        return s;
    }();
    return state;
}
inline const char* conversation_segments_file_dir() {
    static const std::string dir = [] {
        const char* v = std::getenv("STRATA_METAL_CC_FILE");
        return std::string(v && v[0] && conversation_segments_mmap() && !conversation_segments_purgeable() ? v : "");
    }();
    return dir.empty() ? nullptr : dir.c_str();
}
/// The parked conversations' large blocks are outside the process's anonymous footprint and macOS takes them back by
/// itself (IP9's file mapping: it writes them out; CCP's purgeable memory: it empties them).  The one question the
/// RAM admission at parking and the engine's own pressure eviction ask: both step aside when this is true.
inline bool conversation_segments_external() {
    return conversation_segments_purgeable() || conversation_segments_file_dir() != nullptr;
}
inline std::atomic<size_t>& conversation_segments_mapped_bytes() {
    static std::atomic<size_t> n{0};
    return n;
}
/// The bytes of segments mapped now (0 without the switch).
inline size_t conversation_segments_mapped() { return conversation_segments_mapped_bytes().load(std::memory_order_relaxed); }

/// The large blocks that could not be made the way the switch asks (a file, purgeable memory) and came from
/// mmap(MAP_ANON) instead, since the start.  Each one is counted and said on stderr at the 1st, 2nd, 4th, 8th, ...
inline std::atomic<uint64_t>& conversation_segments_fallback_count() {
    static std::atomic<uint64_t> n{0};
    return n;
}
inline uint64_t conversation_segments_fallbacks() { return conversation_segments_fallback_count().load(std::memory_order_relaxed); }
inline void conversation_segments_fallback(const char* kind, size_t bytes, const char* why, long code) {
    const uint64_t n = conversation_segments_fallback_count().fetch_add(1, std::memory_order_relaxed) + 1;
    if ((n & (n - 1)) == 0)
        std::fprintf(stderr, "strata: conversation cache: %s of %zu bytes could not be made (%s, %ld): anonymous memory "
                             "instead; %llu such block%s so far\n", kind, bytes, why, code, (unsigned long long) n, n == 1 ? "" : "s");
}
/// STRATA_TEST_CC_PURGE_FAIL=1 (tests only, read with STRATA_METAL_CC_PURGE=1 alone): every purgeable allocation fails,
/// as when vm_allocate refuses, so the fall back to anonymous memory can be tested.
inline bool conversation_segments_test_purge_fail() {
    static const bool on = [] { const char* v = std::getenv("STRATA_TEST_CC_PURGE_FAIL"); return v && v[0] == '1' && v[1] == 0; }();
    return on;
}

template<class T> struct ConversationSegmentAlloc {
    using value_type = T;
    using is_always_equal = std::true_type;
    static constexpr size_t mmap_min = size_t(1) << 20;
    ConversationSegmentAlloc() noexcept = default;
    template<class U> ConversationSegmentAlloc(const ConversationSegmentAlloc<U>&) noexcept {}
    T* allocate(size_t n) {
        if (n > SIZE_MAX / sizeof(T)) throw std::bad_array_new_length();
        const size_t bytes = n * sizeof(T);
        if (!conversation_segments_mmap() || bytes < mmap_min) return std::allocator<T>{}.allocate(n);
        void* p = MAP_FAILED;
        if (conversation_segments_purgeable()) {
            // CCP: a purgeable block is its own VM object, non-volatile until the cache parks it
            vm_address_t a = 0;
            const kern_return_t kr = conversation_segments_test_purge_fail() ? KERN_NO_SPACE
                : ::vm_allocate(mach_task_self(), &a, bytes, VM_FLAGS_ANYWHERE | VM_FLAGS_PURGABLE);
            if (kr == KERN_SUCCESS) p = reinterpret_cast<void*>(a);
            else conversation_segments_fallback("a purgeable block", bytes, "vm_allocate", (long) kr);
        } else if (const char* dir = conversation_segments_file_dir()) {
            std::string path = std::string(dir) + "/strata-cc-XXXXXX";
            const int fd = ::mkstemp(path.data());
            int failed = fd >= 0 ? 0 : errno;
            if (fd >= 0) {
                ::unlink(path.c_str());   // gone with the last mapping
                if (::ftruncate(fd, (off_t) bytes) == 0) {
                    p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                    if (p == MAP_FAILED) failed = errno;
                } else {
                    failed = errno;
                }
                ::close(fd);
            }
            if (p == MAP_FAILED) conversation_segments_fallback("a file-backed block", bytes, "errno", (long) failed);
        }
        if (p == MAP_FAILED) p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
        conversation_segments_mapped_bytes().fetch_add(bytes, std::memory_order_relaxed);
        return static_cast<T*>(p);
    }
    void deallocate(T* p, size_t n) noexcept {
        const size_t bytes = n * sizeof(T);
        if (!conversation_segments_mmap() || bytes < mmap_min) return std::allocator<T>{}.deallocate(p, n);
        // CCP: vm_deallocate, whatever state the block is in; it takes a block that fell back to mmap too (the same VM
        // map entries: conversation_purge_test checks it)
        if (conversation_segments_purgeable()) ::vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(p), bytes);
        else ::munmap(p, bytes);
        conversation_segments_mapped_bytes().fetch_sub(bytes, std::memory_order_relaxed);
    }
    template<class U> bool operator==(const ConversationSegmentAlloc<U>&) const noexcept { return true; }
};

// CCP: the purgeable state of one block of the allocator above, by its base and its capacity in bytes.  With the
// switch off, and for a block under 1 MiB (the heap), nothing is asked of macOS: the block is ordinary memory.  A block
// that fell back to anonymous memory is ordinary memory too: vm_purgable_control refuses it (KERN_INVALID_ARGUMENT).
enum class ConversationBlockState { plain, nonvolatile, volatile_, emptied };
inline ConversationBlockState conversation_block_state_of(int state) {
    switch (state & VM_PURGABLE_STATE_MASK) {
        case VM_PURGABLE_NONVOLATILE: return ConversationBlockState::nonvolatile;
        case VM_PURGABLE_VOLATILE: return ConversationBlockState::volatile_;
        case VM_PURGABLE_EMPTY: return ConversationBlockState::emptied;
        default: return ConversationBlockState::plain;   // VM_PURGABLE_DENY: not a purgeable object
    }
}
inline bool conversation_block_purgeable(size_t bytes) {
    return conversation_segments_purgeable() && bytes >= ConversationSegmentAlloc<uint8_t>::mmap_min;
}
/// The state now; nothing changes.
inline ConversationBlockState conversation_block_state(const void* p, size_t bytes) {
    if (!p || !conversation_block_purgeable(bytes)) return ConversationBlockState::plain;
    int state = 0;
    if (::vm_purgable_control(mach_task_self(), reinterpret_cast<vm_address_t>(p), VM_PURGABLE_GET_STATE, &state) != KERN_SUCCESS)
        return ConversationBlockState::plain;
    return conversation_block_state_of(state);
}
/// Makes the block non-volatile.  False: its bytes must not be read - macOS emptied it while it was volatile (the
/// state it had comes back with the call), or its state could not be changed and it is not known to be non-volatile.
inline bool conversation_block_hold(const void* p, size_t bytes) {
    if (!p || !conversation_block_purgeable(bytes)) return true;
    int state = VM_PURGABLE_NONVOLATILE;
    if (::vm_purgable_control(mach_task_self(), reinterpret_cast<vm_address_t>(p), VM_PURGABLE_SET_STATE, &state) == KERN_SUCCESS)
        return conversation_block_state_of(state) != ConversationBlockState::emptied;
    // refused: ordinary memory (a fall back) is always there; anything that still reports a purgeable state is not read
    const ConversationBlockState now = conversation_block_state(p, bytes);
    return now == ConversationBlockState::plain || now == ConversationBlockState::nonvolatile;
}
/// Makes the block volatile: macOS may empty it from now on.  False: it stays as it was (ordinary memory, or macOS
/// refused: it then stays non-volatile, in the footprint, and is never emptied).
inline bool conversation_block_release(const void* p, size_t bytes) {
    if (!p || !conversation_block_purgeable(bytes)) return false;
    int state = conversation_purge_volatile_state();   // the ageing/group switches, if set, ride in these bits
    return ::vm_purgable_control(mach_task_self(), reinterpret_cast<vm_address_t>(p), VM_PURGABLE_SET_STATE, &state) == KERN_SUCCESS;
}
/// macOS has emptied the block (nothing changes; one VM_PURGABLE_GET_STATE: 0.15 to 0.6 us measured on an M5 Max,
/// whether the block's pages are resident or not, so a sweep of 16 GiB parked in 16 MiB segments - 1,024 of them -
/// takes 0.15 to 0.6 ms; making a block volatile or non-volatile costs the same).
inline bool conversation_block_emptied(const void* p, size_t bytes) {
    return conversation_block_state(p, bytes) == ConversationBlockState::emptied;
}
/// A parked conversation's other large parts, a checkpoint's running state (~120 MB a checkpoint at this model's size,
/// most of a short conversation's bytes): the same allocator, so their eviction gives memory back too.
using ConversationBytes = std::vector<uint8_t, ConversationSegmentAlloc<uint8_t>>;
#else
// Other backends: conversations park in plain host memory - no mapped, file-backed or purgeable segments.
inline bool conversation_segments_mmap() { return false; }
inline bool conversation_segments_purgeable() { return false; }
inline bool conversation_segments_external() { return false; }
#endif

namespace conversation_buffer_detail {
// Where a segment's bytes come from: the process-wide segment pool (STRATA_PARK_SEGPOOL_MIB, conversation_segment_pool.hpp)
// when one is installed and has a free run for it, else ::operator new as always.  The pool decides by pointer on the way
// back, so allocate and deallocate always agree.
inline void* segment_alloc(size_t bytes) {
    if (SegmentPool* pool = segment_pool())
        if (void* p = pool->allocate(bytes)) return p;
    return ::operator new(bytes);
}
inline void segment_free(void* p, size_t bytes) noexcept {
    if (SegmentPool* pool = segment_pool())
        if (pool->deallocate(p, bytes)) return;
    ::operator delete(p);
}
}   // namespace conversation_buffer_detail

// Snapshot-owned host storage. Appending never relocates existing payloads;
// only the small segment directory can move. No sharing or copy-on-write is
// needed because a parked image and its retained active buffers have one owner.
class ConversationBuffer {
public:
    static constexpr size_t segment_bytes = 16 * 1024 * 1024;
    ConversationBuffer() = default;
    ConversationBuffer(std::initializer_list<uint8_t> values) {
        resize(values.size());
        visit(0, size(), [&](uint8_t* p, size_t n, size_t at) {
            std::memcpy(p, values.begin() + at, n);
            return true;
        });
    }
    ConversationBuffer(const ConversationBuffer&) = default;
    ConversationBuffer& operator=(const ConversationBuffer&) = default;
    ConversationBuffer(ConversationBuffer&& other) noexcept
        : segments_(std::move(other.segments_)), size_(std::exchange(other.size_, 0)) {}
    ConversationBuffer& operator=(ConversationBuffer&& other) noexcept {
        if (this == &other) return *this;
        segments_ = std::move(other.segments_);
        size_ = std::exchange(other.size_, 0);
        return *this;
    }

    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    size_t segment_count() const { return segments_.size(); }
    size_t bytes() const {
        size_t n = segments_.capacity() * sizeof(Segment);
        for (const auto& segment : segments_) n += segment.capacity();
        return n;
    }
    // Includes the old directory while reserve allocates its replacement.
    // Saturation makes an overflowing estimate fail admission before resize.
    size_t allocation_peak(size_t n) const {
        size_t total = bytes();
        if (n <= size_) return total;
        const size_t spare = segments_.empty() ? 0 : segments_.back().capacity() - segments_.back().size();
        const size_t extra = n - size_ - std::min(n - size_, spare);
        const size_t full = extra / segment_bytes, tail = extra % segment_bytes;
        if (!add(total, full * segment_bytes)) return SIZE_MAX;
        if (tail && !add(total, segment_capacity(tail, full ? segment_bytes :
                segments_.empty() ? 0 : segments_.back().capacity(), size_ != 0, size_))) return SIZE_MAX;
        size_t count = segments_.size();
        if (!add(count, full + (tail != 0))) return SIZE_MAX;
        if (count > segments_.capacity() &&
            (count > SIZE_MAX / sizeof(Segment) || !add(total, count * sizeof(Segment)))) return SIZE_MAX;
        return total;
    }
    void resize(size_t n, uint8_t value = 0) { resize_impl(n, &value); }
    void resize_impl(size_t n, const uint8_t* value) {
        if (n > size_) {
            const size_t held = size_;
            const bool growing = held != 0;
            const size_t spare = segments_.empty() ? 0 : segments_.back().capacity() - segments_.back().size();
            const size_t extend = std::min(n - size_, spare);
            const size_t extra = n - size_ - extend;
            segments_.reserve(segments_.size() + extra / segment_bytes + (extra % segment_bytes != 0));
            if (extend) {
                if (value) segments_.back().resize(segments_.back().size() + extend, *value);
                else segments_.back().resize(segments_.back().size() + extend);
                size_ += extend;
            }
            while (size_ < n) {
                const size_t count = std::min(segment_bytes, n - size_);
                const size_t previous = segments_.empty() ? 0 : segments_.back().capacity();
                Segment segment;
                segment.reserve(segment_capacity(count, previous, growing, held));
                if (value) segment.resize(count, *value);
                else segment.resize(count);
                segments_.push_back(std::move(segment));
                size_ += count;
                progress_beat();   // #2049: zero-filling 16 MiB of fresh pages is slow when the host is paging
            }
        } else {
            while (!segments_.empty() && size_ - segments_.back().size() >= n) {
                size_ -= segments_.back().size();
                segments_.pop_back();
            }
            if (size_ > n) segments_.back().resize(segments_.back().size() - (size_ - n));
            size_ = n;
        }
    }
    void pop_back() { resize(size_ - 1); }
    // resize() without the zero fill of what it adds (the fresh pages are not touched here): only for a caller that
    // writes every added byte before anything reads it (STRATA_PARK_ASYNC's background copy)
    void resize_for_overwrite(size_t n) { resize_impl(n, nullptr); }

    // Allocation ranges include the spare capacity in the final segment.
    template<class Fn> bool visit_allocations(Fn fn) const {
        for (size_t i = 0; i < segments_.size(); ++i)
            if (!fn(segments_[i].data(), segments_[i].capacity(), i)) return false;
        return true;
    }

    // fn(pointer, count, absolute_offset); false aborts a transfer immediately.
    template<class Fn> bool visit(size_t offset, size_t count, Fn fn) {
        return visit_impl(*this, offset, count, fn);
    }
    template<class Fn> bool visit(size_t offset, size_t count, Fn fn) const {
        return visit_impl(*this, offset, count, fn);
    }
    bool read(void* target, size_t offset, size_t count) const {
        return visit(offset, count, [&](const uint8_t* p, size_t n, size_t at) {
            std::memcpy(static_cast<uint8_t*>(target) + (at - offset), p, n);
            return true;
        });
    }
#if defined(STRATA_GPU_METAL)
    // CCP: fn(base, capacity in bytes) for each segment's block (no byte of it is read)
    template<class Fn> void each_block(Fn&& fn) const {
        for (const auto& segment : segments_)
            if (segment.capacity()) fn(static_cast<const void*>(segment.data()), segment.capacity());
    }
#endif
    bool operator==(const ConversationBuffer& other) const {
        if (size_ != other.size_) return false;
        size_t a = 0, b = 0, x = 0, y = 0;
        while (a < segments_.size() && b < other.segments_.size()) {
            const auto& left = segments_[a];
            const auto& right = other.segments_[b];
            const size_t n = std::min(left.size() - x, right.size() - y);
            if (std::memcmp(left.data() + x, right.data() + y, n)) return false;
            x += n; y += n;
            if (x == left.size()) { ++a; x = 0; }
            if (y == right.size()) { ++b; y = 0; }
        }
        return true;
    }

private:
#if defined(STRATA_GPU_METAL)
    using Segment = std::vector<uint8_t, ConversationSegmentAlloc<uint8_t>>;   // B4: the allocator chooses at run time
#else
    // value-initializes only when asked (resize's explicit fill value): resize_for_overwrite leaves the bytes alone
    template<class T> struct DefaultInit : std::allocator<T> {
        template<class U> struct rebind { using other = DefaultInit<U>; };
        DefaultInit() = default;
        template<class U> DefaultInit(const DefaultInit<U>&) noexcept {}
        T* allocate(size_t n) { return static_cast<T*>(conversation_buffer_detail::segment_alloc(n * sizeof(T))); }
        void deallocate(T* p, size_t n) noexcept { conversation_buffer_detail::segment_free(p, n * sizeof(T)); }
        template<class U> void construct(U* p) { ::new ((void*) p) U; }
        template<class U, class... A> void construct(U* p, A&&... a) { ::new ((void*) p) U(std::forward<A>(a)...); }
    };
    using Segment = std::vector<uint8_t, DefaultInit<uint8_t>>;
#endif
    // A fresh capture allocates exactly its payload. Later appends reserve
    // geometrically growing segments, bounded by 16 MiB. Small chat turns then
    // extend the final allocation instead of adding one transfer per turn.
    // The reserve is also bounded by an eighth of what the buffer held before
    // the append (at least 64 KiB): a parked conversation carries it in every
    // K/V buffer, and at up to 16 MiB each it came to 0.4-0.5 GB of a ~1 GB
    // conversation (Qwen3.8-Flash-Next), counted against the cache's budget.
    static size_t segment_capacity(size_t count, size_t previous, bool growing, size_t held) {
        if (!growing) return count;
        const size_t geometric = std::min(segment_bytes, std::max<size_t>(65536, std::min(previous, segment_bytes/2)*2));
        return std::max(count, std::min(geometric, std::max<size_t>(65536, held / 8)));
    }
    static bool add(size_t& n, size_t extra) {
        if (extra > SIZE_MAX - n) return false;
        n += extra;
        return true;
    }
    template<class Self, class Fn> static bool visit_impl(Self& self, size_t offset, size_t count, Fn fn) {
        if (offset > self.size_ || count > self.size_ - offset) return false;
        size_t begin = 0;
        for (auto& segment : self.segments_) {
            if (!count) break;
            const size_t end = begin + segment.size();
            if (offset < end) {
                const size_t n = std::min(count, end - offset);
                if (!fn(segment.data() + (offset - begin), n, offset)) return false;
                offset += n; count -= n;
            }
            begin = end;
        }
        return count == 0;
    }
    std::vector<Segment> segments_;
    size_t size_ = 0;
};

// The caller has validated non-overlapping CPU ranges and grown `parked` to
// max(active_bytes, parked_bytes).  No allocation or address change occurs.
// `written` becomes true before the first destination byte is changed.
inline bool conversation_buffer_exchange(ConversationBuffer& parked, uint8_t* active,
                                         size_t active_bytes, size_t parked_bytes,
                                         uint8_t* scratch, size_t block_bytes, bool& written) {
    if (!scratch || !block_bytes || (!active && (active_bytes || parked_bytes)) ||
        parked.size() < std::max(active_bytes, parked_bytes)) return false;
    auto copy = [](void* dst, const void* src, size_t bytes) {
        constexpr size_t step = size_t(1) << 20;
        auto* d = static_cast<uint8_t*>(dst);
        const auto* s = static_cast<const uint8_t*>(src);
        for (size_t at = 0; at < bytes;) {
            const size_t n = std::min(step, bytes - at);
            std::memcpy(d + at, s + at, n);
            at += n;
            progress_beat();
        }
    };
    const size_t common = std::min(active_bytes, parked_bytes);
    for (size_t at = 0; at < common;) {
        const size_t n = std::min(block_bytes, common - at);
        copy(scratch, active + at, n);
        if (!parked.visit(at, n, [&](uint8_t* p, size_t count, size_t pos) {
                written = true;
                copy(active + pos, p, count);
                copy(p, scratch + (pos - at), count);
                return true;
            })) return false;
        at += n;
    }
    const size_t end = std::max(active_bytes, parked_bytes);
    for (size_t at = common; at < end;) {
        const size_t n = std::min(block_bytes, end - at);
        if (!parked.visit(at, n, [&](uint8_t* p, size_t count, size_t pos) {
                written = true;
                if (active_bytes > parked_bytes) copy(p, active + pos, count);
                else copy(active + pos, p, count);
                return true;
            })) return false;
        at += n;
    }
    return true;
}

} // namespace strata::core
