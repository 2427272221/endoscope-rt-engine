#pragma once

#include "lumen_optics.hpp"
#include <cstdint>

namespace rt {

struct OdometryStats {
    float odom_lcc_gain = 1;
    float odom_radial_offset_mm = 0;
    std::uint32_t odom_damped_steps = 0;
    float x_mm = 0, y_mm = 0;
    std::uint64_t odom_compute_ns = 0;
};

// Transverse RAS coordinates in a nominal tube, not a calibrated patient pose.
class LumenConstrainedOdometry {
public:
    static constexpr float radius_mm = 12.f;
    static float calibrate(const cv::Mat& previous, const cv::Mat& current,
                           cv::Rect2f fov, cv::Mat& corrected);
    void advance(float dx_mm, float dy_mm, const LumenOptics& optics, bool damping);
    const OdometryStats& stats() const noexcept { return stats_; }
private:
    OdometryStats stats_;
};

} // namespace rt
