#pragma once

#include "instrument_guard.hpp"

namespace rt {

struct BoundaryStats {
    float boundary_uncertainty_score = -1;
    float contour_uncertainty_mm = -1;
    int size_risk_tier = 0;
    std::uint64_t boundary_estimator_ns = 0;
};

// Research proxy. A pixel score does not imply that a physical scale is available.
class BoundaryUncertaintyEstimator {
public:
    static int tier(double diameter_mm, double half_width_mm) noexcept;
    static BoundaryStats measure(const cv::Mat& bgr, const RtRefinement& mask,
                                 const PhysicalMorphology& morphology);
    BoundaryStats update(const cv::Mat& bgr, const TrackerFrame& frame, const RtRefinement& mask,
                         const PhysicalMorphology& morphology, const InstrumentStats& tool);
    void reset() noexcept { track_id_ = 0; stable_ = {}; }
private:
    int track_id_ = 0;
    BoundaryStats stable_{};
};

} // namespace rt
