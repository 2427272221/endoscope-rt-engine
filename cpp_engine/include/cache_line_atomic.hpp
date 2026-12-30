#pragma once

#include <atomic>
#include <cstddef>

namespace rt {
// Give the counter an entire line, including its tail, not just an aligned address.
template<class T>
struct alignas(64) CacheLineAtomic {
    std::atomic<T> value{};
    std::byte padding[64 - sizeof(value)];
};
}  // namespace rt
