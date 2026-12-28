#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace rt {

class LoadGovernor {
public:
    explicit LoadGovernor(double target_ms = 120.0) : target_(target_ms) {
        if (!std::isfinite(target_) || target_ <= 0) {
            throw std::invalid_argument("latency target must be positive");
        }
    }

    // One sample per published result. Gaps count losses across both rings.
    int observe(double latency_ms, int dropped) {
        auto& slot = window_[next_];
        sum_ms_ += latency_ms - slot.ms;
        losses_ += dropped - slot.dropped;
        slot = {latency_ms, dropped};
        next_ = (next_ + 1) % window_.size();
        count_ = std::min(count_ + 1, window_.size());
        const double ratio = mean_ms() / target_;
        const double error = std::max(ratio - 1.0, drop_rate() - 0.60);
        integral_ = std::clamp(integral_ + error, 0.0, 4.0);
        const double pressure = error + 0.08 * integral_ + 0.2 * (error - previous_);
        previous_ = error;
        if (count_ >= 3 && error > 0 && pressure >= (level_ ? 0.32 : 0.06)) {
            level_ = std::min(2, level_ + 1);
        }
        cool_ = level_ && ratio < 0.8 && error <= 0 ? cool_ + 1 : 0;
        if (cool_ == 6) {
            --level_;
            cool_ = 0;
            integral_ = 0;
        }
        return level_;
    }

    int level() const { return level_; }
    int flow_limit(int full) const { return level_ ? full / 2 : full; }
    double mean_ms() const { return count_ ? sum_ms_ / count_ : 0; }
    double drop_rate() const {
        return count_ ? static_cast<double>(losses_) / (count_ + losses_) : 0;
    }

private:
    struct Sample { double ms; int dropped; };
    std::array<Sample, 12> window_{};
    std::size_t count_ = 0, next_ = 0;
    int losses_ = 0, level_ = 0, cool_ = 0;
    double target_, sum_ms_ = 0, integral_ = 0, previous_ = 0;
};

}  // namespace rt
