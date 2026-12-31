#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace rt {

// One producer per stage (inference or media worker), concurrent snapshot readers.
// Even epochs delimit complete writes; payloads are atomic even on a retried read.
class LatencyMatrix {
    static constexpr std::size_t window = 256;
    static_assert(std::atomic<double>::is_always_lock_free &&
                  std::atomic<std::uint64_t>::is_always_lock_free);
    struct Stage {
        std::atomic<std::uint64_t> epoch{0};
        std::array<std::atomic<double>, window> samples{};
    };
    static constexpr std::size_t queue_index = 7;
    Stage stages_[queue_index + 1];

public:
    void reset() noexcept {
        for (auto& stage : stages_) stage.epoch.store(0, std::memory_order_relaxed);
    }

    void add(std::size_t index, double ms) noexcept {
        if (!std::isfinite(ms) || ms < 0) return;
        auto& stage = stages_[index];
        const auto epoch = stage.epoch.fetch_add(1, std::memory_order_acq_rel);
        stage.samples[(epoch / 2) % window].store(ms, std::memory_order_release);
        stage.epoch.store(epoch + 2, std::memory_order_release);
    }

    void add_queue_wait(double ms) noexcept { add(queue_index, ms); }

    void queue_wait(double& p50, double& p95) const noexcept {
        const auto row = percentiles(stages_[queue_index]);
        p50 = row[0];
        p95 = row[1];
    }

    void snapshot(double (&out)[7][3]) const noexcept {
        for (std::size_t i = 0; i < queue_index; ++i) {
            const auto row = percentiles(stages_[i]);
            std::copy(row.begin(), row.end(), out[i]);
        }
    }

private:
    static std::array<double, 3> percentiles(const Stage& stage) noexcept {
        std::array<double, window> values;
        std::size_t n;
        for (;;) {
            const auto before = stage.epoch.load(std::memory_order_acquire);
            if (before & 1) continue;
            n = std::min<std::size_t>(before / 2, window);
            for (std::size_t j = 0; j < n; ++j)
                values[j] = stage.samples[j].load(std::memory_order_acquire);
            if (stage.epoch.load(std::memory_order_acquire) == before) break;
        }
        if (!n) return {};
        std::sort(values.begin(), values.begin() + n);
        return {values[(n * 50 - 1) / 100], values[(n * 95 - 1) / 100], values[(n * 99 - 1) / 100]};
    }
};

} // namespace rt
