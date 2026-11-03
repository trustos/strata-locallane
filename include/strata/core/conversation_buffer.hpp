#pragma once

#include "strata/core/progress.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <utility>
#include <vector>
#if defined(STRATA_GPU_METAL)
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <atomic>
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
inline const char* conversation_segments_file_dir() {
    static const std::string dir = [] {
        const char* v = std::getenv("STRATA_METAL_CC_FILE");
        return std::string(v && v[0] && conversation_segments_mmap() ? v : "");
    }();
    return dir.empty() ? nullptr : dir.c_str();
}
inline std::atomic<size_t>& conversation_segments_mapped_bytes() {
    static std::atomic<size_t> n{0};
    return n;
}
/// The bytes of segments mapped now (0 without the switch).
inline size_t conversation_segments_mapped() { return conversation_segments_mapped_bytes().load(std::memory_order_relaxed); }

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
        if (const char* dir = conversation_segments_file_dir()) {
            std::string path = std::string(dir) + "/strata-cc-XXXXXX";
            const int fd = ::mkstemp(path.data());
            if (fd >= 0) {
                ::unlink(path.c_str());   // gone with the last mapping
                if (::ftruncate(fd, (off_t) bytes) == 0)
                    p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                ::close(fd);
            }
        }
        if (p == MAP_FAILED) p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
        conversation_segments_mapped_bytes().fetch_add(bytes, std::memory_order_relaxed);
        return static_cast<T*>(p);
    }
    void deallocate(T* p, size_t n) noexcept {
        const size_t bytes = n * sizeof(T);
        if (!conversation_segments_mmap() || bytes < mmap_min) return std::allocator<T>{}.deallocate(p, n);
        ::munmap(p, bytes);
        conversation_segments_mapped_bytes().fetch_sub(bytes, std::memory_order_relaxed);
    }
    template<class U> bool operator==(const ConversationSegmentAlloc<U>&) const noexcept { return true; }
};
/// A parked conversation's other large parts, a checkpoint's running state (~120 MB a checkpoint at this model's size,
/// most of a short conversation's bytes): the same allocator, so their eviction gives memory back too.
using ConversationBytes = std::vector<uint8_t, ConversationSegmentAlloc<uint8_t>>;
#endif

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
    void resize(size_t n, uint8_t value = 0) {
        if (n > size_) {
            const size_t held = size_;
            const bool growing = held != 0;
            const size_t spare = segments_.empty() ? 0 : segments_.back().capacity() - segments_.back().size();
            const size_t extend = std::min(n - size_, spare);
            const size_t extra = n - size_ - extend;
            segments_.reserve(segments_.size() + extra / segment_bytes + (extra % segment_bytes != 0));
            if (extend) {
                segments_.back().resize(segments_.back().size() + extend, value);
                size_ += extend;
            }
            while (size_ < n) {
                const size_t count = std::min(segment_bytes, n - size_);
                const size_t previous = segments_.empty() ? 0 : segments_.back().capacity();
                Segment segment;
                segment.reserve(segment_capacity(count, previous, growing, held));
                segment.resize(count, value);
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

    // fn(pointer, count, absolute_offset); false aborts a transfer immediately.
    template<class Fn> bool visit(size_t offset, size_t count, Fn fn) {
        return visit_impl(*this, offset, count, fn);
    }
    template<class Fn> bool visit(size_t offset, size_t count, Fn fn) const {
        return visit_impl(*this, offset, count, fn);
    }
    bool read(void* target, size_t offset, size_t count) const {
        return visit(offset, count, [&](const uint8_t* p, size_t n, size_t at) {
            std::memcpy(static_cast<uint8_t*>(target) + at - offset, p, n);
            return true;
        });
    }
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
    using Segment = std::vector<uint8_t>;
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
                if (!fn(segment.data() + offset - begin, n, offset)) return false;
                offset += n; count -= n;
            }
            begin = end;
        }
        return count == 0;
    }
    std::vector<Segment> segments_;
    size_t size_ = 0;
};

} // namespace strata::core
