// Compiled only against the pinned P28 header in a temporary directory.
#include <array>
#include <cstdio>
#include <malloc.h>

namespace {
std::size_t calls = 0;
void* counted_aligned_malloc(std::size_t bytes, std::size_t alignment) {
    ++calls;
    return _aligned_malloc(bytes, alignment);
}
}

#define _aligned_malloc counted_aligned_malloc
#include "aligned_arena.hpp"
#undef _aligned_malloc

int main() {
    rt::AlignedArena pool;
    const auto initial = calls;
    std::array<rt::FrameSlot*, rt::kDefaultArenaSlots> slots{};
    std::array<float*, rt::kDefaultArenaSlots> inputs{};
    for (std::size_t i = 0; i < inputs.size(); ++i) inputs[i] = pool.slot(i)->tensor;
    constexpr std::size_t frames = 242;
    for (std::size_t i = 0; i < frames; ++i) {
        const auto index = i % slots.size();
        if (slots[index]) pool.release(slots[index]);
        auto* slot = pool.try_acquire();
        if (!slot || slot != pool.slot(index) || slot->tensor != inputs[index]) return 1;
        slots[index] = slot;
    }
    for (auto* slot : slots) pool.release(slot);
    std::printf("{\"slots\":%zu,\"acquisitions\":%zu,\"startup_allocations\":%zu,"
                "\"steady_allocations\":%zu}\n", slots.size(), frames, initial, calls - initial);
}
