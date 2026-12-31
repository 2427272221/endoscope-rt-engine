#include "tracker.hpp"

#include <cmath>
#include <limits>

namespace rt {
namespace {

// H selects the first two coordinates. Both sensors use isotropic pixel noise.
cv::Matx22d innovation_inverse(const cv::Matx44d& p, double variance) noexcept {
    const double xx = p(0, 0) + variance, yy = p(1, 1) + variance;
    const double xy = p(0, 1);
    return cv::Matx22d(yy, -xy, -xy, xx) * (1.0 / (xx * yy - xy * xy));
}

cv::Matx44d symmetric(const cv::Matx44d& p) noexcept {
    return (p + p.t()) * 0.5;
}

}  // namespace

KalmanFilter2D::KalmanFilter2D(double cx, double cy) noexcept
    : state_(cx, cy, 0, 0), covariance_(cv::Matx44d::diag(cv::Vec4d(9, 9, 64, 64))) {}

void KalmanFilter2D::predict(double dt, double a, double b, double dx, double dy,
                             double velocity_retention, double warp_variance) noexcept {
    const double va = a * velocity_retention, vb = b * velocity_retention;
    const cv::Matx44d f(a, -b, a * dt, -b * dt,
                        b,  a, b * dt,  a * dt,
                        0,  0,     va,     -vb,
                        0,  0,     vb,      va);
    state_ = f * state_ + cv::Vec4d(dx, dy, 0, 0);

    // Integrated white acceleration: the uncertainty of an unseen target grows
    // with elapsed source time, not with the number of processed frames.
    constexpr double noise = 2.25;
    const double vv = noise * dt, pv = vv * dt / 2, pp = vv * dt * dt / 3 + warp_variance;
    const cv::Matx44d q(pp, 0, pv, 0,
                        0, pp, 0, pv,
                        pv, 0, vv, 0,
                        0, pv, 0, vv);
    covariance_ = symmetric(f * covariance_ * f.t() + q);
}

double KalmanFilter2D::mahalanobis_squared(double cx, double cy, double variance) const noexcept {
    if (!(variance > 0) || !std::isfinite(variance)) return std::numeric_limits<double>::infinity();
    const cv::Vec2d residual(cx - state_[0], cy - state_[1]);
    return residual.dot(innovation_inverse(covariance_, variance) * residual);
}

bool KalmanFilter2D::update(double cx, double cy, double variance) noexcept {
    if (!(variance > 0) || !std::isfinite(variance)) return false;
    const cv::Vec2d residual(cx - state_[0], cy - state_[1]);
    const auto inverse = innovation_inverse(covariance_, variance);
    if (!(residual.dot(inverse * residual) <= gate_squared)) return false;

    const auto gain = covariance_.get_minor<4, 2>(0, 0) * inverse;
    state_ += gain * residual;
    // Joseph form keeps the posterior positive semidefinite even after a long gap.
    auto correction = cv::Matx44d::eye();
    for (int i = 0; i < 4; ++i) {
        correction(i, 0) -= gain(i, 0);
        correction(i, 1) -= gain(i, 1);
    }
    covariance_ = symmetric(correction * covariance_ * correction.t() + (gain * variance) * gain.t());
    return true;
}

}  // namespace rt
