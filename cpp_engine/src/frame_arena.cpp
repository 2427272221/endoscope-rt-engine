#include "frame_arena.hpp"

#include <cstring>

namespace rt {
namespace { constexpr std::align_val_t line{FrameArenaAllocator::alignment}; }

FrameArenaAllocator::FrameArenaAllocator(std::size_t capacity)
    : slab_(capacity ? static_cast<std::byte*>(::operator new(capacity, line)) : nullptr), capacity_(capacity) {
    if (capacity) std::memset(slab_, 0, capacity);
}

FrameArenaAllocator::~FrameArenaAllocator() {
    reset();
    ::operator delete(slab_, line);
}

void* FrameArenaAllocator::allocate(std::size_t bytes) {
    if (!bytes) return nullptr;
    const auto pad = (alignment - cursor_ % alignment) % alignment;
    if (pad <= capacity_ - cursor_ && bytes <= capacity_ - cursor_ - pad) {
        auto* result = slab_ + cursor_ + pad;
        cursor_ += pad + bytes;
        return result;
    }
    if (bytes > std::numeric_limits<std::size_t>::max() - sizeof(Overflow)) throw std::bad_alloc();
    void* block = ::operator new(sizeof(Overflow) + bytes, line);
    overflow_ = new (block) Overflow{overflow_};
    allocations_.fetch_add(1, std::memory_order_relaxed);
    return overflow_ + 1;
}

void FrameArenaAllocator::reset() noexcept {
    while (overflow_) {
        auto* previous = overflow_;
        overflow_ = previous->next;
        ::operator delete(previous, line);
    }
    cursor_ = 0;
}
} // namespace rt
