#pragma once

#include "optical_flow_tracker.hpp"
#include "quality_scorer.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace rt {

struct EventMetrics {
    std::uint32_t unique_lesion_count = 0;
    std::uint32_t reid_recall_count = 0;
    std::uint32_t unique_lesion_id = 0; // 当前实测主轨迹，0 表示缺测。
    Cleanliness cleanliness{};
};

class PolypMemoryTracker {
public:
    explicit PolypMemoryTracker(bool enabled = true, int lost_frames = 8);
    void reset() noexcept;
    EventMetrics update(const TrackerFrame& frame, const cv::Mat& bgr, std::int64_t pts_us,
                        double diameter_mm = 0, double vdi = -1);
    const RtLesionMemory& memory() const noexcept { return memory_; }

private:
    using Histogram = std::array<float, 48>;
    struct Anchor {
        RtGhostAnchor pose{};
        Histogram color{};
        int frame_index = -1;
        std::int64_t pts_us = -1;
    };
    static Histogram fingerprint(const cv::Mat& bgr, const BBox& box);
    static double distance(const Anchor& ghost, const Anchor& current, double diagonal);
    bool enabled_;
    int lost_frames_;
    int last_frame_ = -1;
    std::int64_t last_pts_ = -1;
    EventMetrics events_;
    RtLesionMemory memory_{};
    std::vector<Anchor> active_, ghosts_;
};

} // namespace rt
