#pragma once

#include "rt_c_api.h"

#include <opencv2/core.hpp>

#include <array>
#include <cstddef>
#include <span>

namespace rt {

struct QualityScore;

// Owns its bounded, frame-local rendering state; safe to copy to an output job.
class SpatialHud {
public:
    // Observe once per source frame. Reset before a discontinuity or size change.
    void observe(std::span<const RtTrackInfo> tracks, int primary_id,
                 const QualityScore& quality, bool trail, bool radar);
    int trail_length() const noexcept;
    void draw(cv::Mat& image) const;

private:
    static constexpr int history_capacity = 16;
    struct Trail {
        std::array<cv::Point2f, history_capacity> centers{};
        int id = 0;
        int next = 0;
        int length = 0;
        bool coasting = false;

        void append(const RtTrackInfo& track);
        const cv::Point2f& point(int index) const;
    };

    void draw_radar(cv::Mat& image) const;

    std::array<Trail, RT_MAX_TRACKS> trails_{};
    std::size_t active_ = 0;
    int primary_id_ = 0;
    bool radar_ = false;
    bool rapid_ = false;
    std::array<double, 4> coverage_{};
    double eqi_ = 0;
    double stability_ = 0;
};

} // namespace rt
