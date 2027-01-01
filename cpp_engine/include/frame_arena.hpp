#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>

namespace rt {

// Pointers are valid until reset. A slab belongs to exactly one frame owner.
class FrameArenaAllocator {
public:
    static constexpr std::size_t alignment = 64;
    explicit FrameArenaAllocator(std::size_t capacity);
    ~FrameArenaAllocator();
    FrameArenaAllocator(const FrameArenaAllocator&) = delete;
    FrameArenaAllocator& operator=(const FrameArenaAllocator&) = delete;
    void* allocate(std::size_t bytes);
    template<class T> T* take(std::size_t count) {
        static_assert(alignof(T) <= alignment);
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) throw std::bad_array_new_length();
        return static_cast<T*>(allocate(count * sizeof(T)));
    }
    void reset() noexcept;
    std::uint64_t allocations() const noexcept { return allocations_.load(std::memory_order_relaxed); }
    std::size_t used() const noexcept { return cursor_; }
private:
    struct Overflow { Overflow* next; std::byte padding[alignment - sizeof(void*)]{}; };
    static_assert(sizeof(Overflow) == alignment);
    Overflow* overflow_ = nullptr;
    std::byte* slab_;
    std::size_t capacity_, cursor_ = 0;
    std::atomic<std::uint64_t> allocations_{0};
};

} // namespace rt
