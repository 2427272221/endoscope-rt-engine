#pragma once

#include "instrument_guard.hpp"
#include "quality_scorer.hpp"
#include "workflow_phase.hpp"

#include <array>
#include <cstdint>

namespace rt {

struct ResearchPhenotype {
    std::int32_t paris_class_code = 0;
    std::int32_t nice_class_code = 0;
};

class ResearchPhenotyper {
public:
    ResearchPhenotype grade(const cv::Mat& bgr, const TrackerFrame& frame, const RtRefinement& mask,
                            const VesselnessStats& vessels, const InstrumentStats& tool);
private:
    int track_id_ = 0;
    ResearchPhenotype stable_{};
    cv::Mat polygon_, outer_;
};

struct LumenStats {
    static constexpr int sectors = 36, layers = 24;
    float lumen_coverage_pct = 0;
    std::uint32_t lumen_keyframes_count = 0;
    ResearchPhenotype phenotype{};
    std::array<std::uint64_t, layers> lumen_grid{}; // Clockwise from image right, low bit first.
    std::uint64_t lumen_mosaic_ns = 0;
    bool lumen_mt_enabled = true;
};

// One instance per source. Only the image-plane grid, never the pixels, persists.
class LumenMosaicMapper {
public:
    static constexpr double depth_step = 3.0;
    void reset() noexcept { *this = {}; }
    LumenStats observe(const cv::Mat& bgr, const TrackerFrame& frame, const SweepStats& sweep,
                       const WorkflowStats& workflow, const RtRefinement& mask,
                       const VesselnessStats& vessels, const InstrumentStats& tool,
                       bool bypass = false, bool mt_enabled = true);
private:
    ResearchPhenotyper phenotyper_;
    LumenStats stats_{};
    int last_frame_ = -1, covered_ = 0;
    double last_arc_ = 0, last_depth_ = 0, roll_ = 0;
};

} // namespace rt
