#pragma once

#include <opencv2/core.hpp>

namespace rt {

// Position in source pixels, residual velocity in pixels per source frame.
class KalmanFilter2D {
public:
    KalmanFilter2D(double cx, double cy) noexcept;

    // The camera similarity (a + ib, dx + i dy) spans the entire gap.
    void predict(double dt = 1.0, double a = 1.0, double b = 0.0,
                 double dx = 0.0, double dy = 0.0, double velocity_retention = 1.0,
                 double warp_variance = 0.0) noexcept;
    double mahalanobis_squared(double cx, double cy, double variance = 9.0) const noexcept;
    bool update(double cx, double cy, double variance = 9.0) noexcept;

    static double observation_variance(double base, double score) noexcept {
        // Keep the original noise floor for missing or sharp boundaries.
        if (!(score > .20 && score <= 1.)) return base;
        const double relative = (score - .20) / .80;
        return base * (1. + 15. * relative * relative);
    }

    static constexpr double gate_squared = 13.81551;  // 99.9% chi-square, two coordinates.
    const cv::Vec4d& state() const noexcept { return state_; }
    const cv::Matx44d& covariance() const noexcept { return covariance_; }

private:
    cv::Vec4d state_;  // cx, cy, vx, vy
    cv::Matx44d covariance_;
};

}  // namespace rt
