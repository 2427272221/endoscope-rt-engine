#pragma once
#include "cache_line_atomic.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <optional>
#include <type_traits>

namespace rt {

enum class SlotState : std::uint8_t {
    Empty = 0,
    Writing = 1,
    Ready = 2,
    Reading = 3,
};

template <typename T, std::size_t Capacity = 4>
struct RingAcquireResult {
    std::optional<T> value;
    std::array<T, Capacity> skipped{};
    std::size_t skipped_count = 0;
};

template <typename T, std::size_t Capacity = 4>
class alignas(64) LockFreeSpscRing {
    static_assert(Capacity > 0, "ring capacity must be positive");
    static_assert(std::is_default_constructible_v<T>, "T must be default constructible");

public:
    LockFreeSpscRing() = default;
    LockFreeSpscRing(const LockFreeSpscRing&) = delete;
    LockFreeSpscRing& operator=(const LockFreeSpscRing&) = delete;

    // Returns the displaced item, or the unadmitted input after close.
    std::optional<T> publish(const T& value) {
        for (;;) {
            if (closed_flag_.value.load(std::memory_order_acquire)) return value;
            Slot* target = nullptr;
            bool overwrote_ready = false;
            std::optional<T> overwritten;

            for (auto& slot : slots_) {
                std::uint64_t observed = slot.control.load(std::memory_order_acquire);
                if (state_of(observed) != SlotState::Empty) {
                    continue;
                }
                if (slot.control.compare_exchange_strong(
                        observed, pack(SlotState::Writing, 0),
                        std::memory_order_acq_rel, std::memory_order_acquire)) {
                    target = &slot;
                    break;
                }
            }

            if (target == nullptr) {
                int oldest_index = -1;
                std::uint64_t oldest_sequence = UINT64_MAX;
                std::uint64_t oldest_control = 0;
                for (std::size_t i = 0; i < Capacity; ++i) {
                    const std::uint64_t observed =
                        slots_[i].control.load(std::memory_order_acquire);
                    if (state_of(observed) != SlotState::Ready) {
                        continue;
                    }
                    const std::uint64_t sequence = sequence_of(observed);
                    if (oldest_index < 0 || sequence < oldest_sequence) {
                        oldest_index = static_cast<int>(i);
                        oldest_sequence = sequence;
                        oldest_control = observed;
                    }
                }
                if (oldest_index >= 0) {
                    Slot& candidate = slots_[static_cast<std::size_t>(oldest_index)];
                    std::uint64_t expected = oldest_control;
                    if (candidate.control.compare_exchange_strong(
                            expected, pack(SlotState::Writing, 0),
                            std::memory_order_acq_rel, std::memory_order_acquire)) {
                        target = &candidate;
                        overwritten = candidate.value;
                        overwrote_ready = true;
                    }
                }
            }

            if (target == nullptr) {
                _mm_pause();
                continue;
            }

            const std::uint64_t sequence =
                write_seq_.value.load(std::memory_order_relaxed) + 1;
            target->value = value;
            target->control.store(
                pack(SlotState::Ready, sequence), std::memory_order_release);
            write_seq_.value.store(sequence, std::memory_order_release);
            if (overwrote_ready) {
                overwritten_count_.value.fetch_add(1, std::memory_order_relaxed);
            }
            wake_seq_.value.fetch_add(1, std::memory_order_release);
            wake_seq_.value.notify_one();
            return overwritten;
        }
    }

    RingAcquireResult<T, Capacity> try_acquire_latest() {
        RingAcquireResult<T, Capacity> result;
        for (;;) {
            int best_index = -1;
            std::uint64_t best_sequence = 0;
            std::uint64_t best_control = 0;
            for (std::size_t i = 0; i < Capacity; ++i) {
                const std::uint64_t observed =
                    slots_[i].control.load(std::memory_order_acquire);
                if (state_of(observed) != SlotState::Ready) {
                    continue;
                }
                const std::uint64_t sequence = sequence_of(observed);
                if (best_index < 0 || sequence > best_sequence) {
                    best_index = static_cast<int>(i);
                    best_sequence = sequence;
                    best_control = observed;
                }
            }
            if (best_index < 0) {
                return result;
            }

            Slot& selected = slots_[static_cast<std::size_t>(best_index)];
            std::uint64_t expected = best_control;
            if (!selected.control.compare_exchange_strong(
                    expected, pack(SlotState::Reading, best_sequence),
                    std::memory_order_acq_rel, std::memory_order_acquire)) {
                continue;
            }

            result.value = selected.value;
            result.skipped_count = 0;
            acquired_count_.value.fetch_add(1, std::memory_order_relaxed);

            for (std::size_t i = 0; i < Capacity; ++i) {
                if (i == static_cast<std::size_t>(best_index)) {
                    continue;
                }
                Slot& other = slots_[i];
                for (;;) {
                    std::uint64_t observed =
                        other.control.load(std::memory_order_acquire);
                    if (state_of(observed) != SlotState::Ready) {
                        break;
                    }
                    const std::uint64_t sequence = sequence_of(observed);
                    if (sequence >= best_sequence) {
                        break;
                    }
                    if (!other.control.compare_exchange_strong(
                            observed, pack(SlotState::Reading, sequence),
                            std::memory_order_acq_rel, std::memory_order_acquire)) {
                        continue;
                    }
                    if (result.skipped_count < Capacity) {
                        result.skipped[result.skipped_count] = other.value;
                        ++result.skipped_count;
                    }
                    other.control.store(
                        pack(SlotState::Empty, sequence), std::memory_order_release);
                    skipped_count_.value.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
            }
            return result;
        }
    }

    RingAcquireResult<T, Capacity> wait_acquire_latest() {
        // Observe close before scanning: the producer may publish its last
        // value and close between an empty scan and the next status check.
        for (int spin = 0; spin < 200; ++spin) {
            const bool closing = closed_flag_.value.load(std::memory_order_acquire);
            RingAcquireResult<T, Capacity> result = try_acquire_latest();
            if (result.value.has_value() || closing) {
                return result;
            }
            _mm_pause();
        }

        for (;;) {
            const std::uint64_t observed = wake_seq_.value.load(std::memory_order_acquire);
            const bool closing = closed_flag_.value.load(std::memory_order_acquire);
            RingAcquireResult<T, Capacity> result = try_acquire_latest();
            if (result.value.has_value() || closing) {
                return result;
            }
            wake_seq_.value.wait(observed, std::memory_order_acquire);
        }
    }

    void release() noexcept {
        for (auto& slot : slots_) {
            for (;;) {
                std::uint64_t observed = slot.control.load(std::memory_order_acquire);
                if (state_of(observed) != SlotState::Reading) {
                    break;
                }
                const std::uint64_t sequence = sequence_of(observed);
                if (slot.control.compare_exchange_strong(
                        observed, pack(SlotState::Empty, sequence),
                        std::memory_order_acq_rel, std::memory_order_acquire)) {
                    return;
                }
            }
        }
    }

    void close() noexcept {
        if (!closed_flag_.value.exchange(true, std::memory_order_acq_rel)) {
            wake_seq_.value.fetch_add(1, std::memory_order_release);
            wake_seq_.value.notify_all();
        }
    }

    bool closed() const noexcept {
        return closed_flag_.value.load(std::memory_order_acquire);
    }

    std::uint64_t published_count() const noexcept {
        return write_seq_.value.load(std::memory_order_acquire);
    }

    std::uint64_t acquired_count() const noexcept {
        return acquired_count_.value.load(std::memory_order_acquire);
    }

    std::uint64_t overwritten_count() const noexcept {
        return overwritten_count_.value.load(std::memory_order_acquire);
    }

    std::uint64_t skipped_count() const noexcept {
        return skipped_count_.value.load(std::memory_order_acquire);
    }

    static constexpr std::size_t capacity() noexcept {
        return Capacity;
    }

private:
    static constexpr std::uint64_t kStateMask = 3;

    static constexpr std::uint64_t pack(SlotState state, std::uint64_t sequence) noexcept {
        return (sequence << 2) | static_cast<std::uint64_t>(state);
    }

    static constexpr SlotState state_of(std::uint64_t control) noexcept {
        return static_cast<SlotState>(control & kStateMask);
    }

    static constexpr std::uint64_t sequence_of(std::uint64_t control) noexcept {
        return control >> 2;
    }

    struct alignas(64) Slot {
        std::atomic<std::uint64_t> control{pack(SlotState::Empty, 0)};
        T value{};
    };

    CacheLineAtomic<std::uint64_t> write_seq_;
    CacheLineAtomic<std::uint64_t> acquired_count_;
    CacheLineAtomic<std::uint64_t> overwritten_count_;
    CacheLineAtomic<std::uint64_t> skipped_count_;
    CacheLineAtomic<std::uint64_t> wake_seq_;
    CacheLineAtomic<bool> closed_flag_;
    std::array<Slot, Capacity> slots_{};
};

}  // namespace rt
