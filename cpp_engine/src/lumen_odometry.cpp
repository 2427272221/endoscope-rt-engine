#include "lumen_odometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace rt {

float LumenConstrainedOdometry::calibrate(const cv::Mat& previous, const cv::Mat& current,
                                         cv::Rect2f fov, cv::Mat& corrected) {
    if (previous.empty() || previous.size() != current.size() ||
        previous.type() != CV_8UC1 || current.type() != CV_8UC1) return 1;
    const auto roi = cv::Rect(fov) & cv::Rect({}, current.size());
    const int radius = std::min(roi.width, roi.height) / 2;
    const int cx = roi.x + roi.width / 2, cy = roi.y + roi.height / 2;
    const int step = std::max(1, radius / 40);
    // Median of paired ratios inside the inscribed disk. Reject dark borders and glare.
    std::array<int, 513> histogram{};
    int samples = 0;
    for (int y = -radius; y < radius; y += step) {
        const auto* a = previous.ptr<uchar>(cy + y);
        const auto* b = current.ptr<uchar>(cy + y);
        for (int x = -radius; x < radius; x += step) {
            if (x*x + y*y >= radius*radius) continue;
            const int p = a[cx+x], q = b[cx+x];
            if (std::min(p,q) < 17 || std::max(p,q) >= 240) continue;
            ++histogram[std::clamp((256*p + q/2) / q, 128, 512)];
            ++samples;
        }
    }
    if (samples < 64) return 1;
    int rank = samples / 2;
    int bin = 128;
    while (bin < 512 && rank >= histogram[bin]) rank -= histogram[bin++];
    if (std::abs(bin - 256) <= 4) return 1;
    const float gain = static_cast<float>(bin) / 256;
    current.convertTo(corrected, CV_8U, gain);
    return gain;
}

void LumenConstrainedOdometry::advance(float dx_mm, float dy_mm, const LumenOptics& optics, bool damping) {
    if (!std::isfinite(dx_mm) || !std::isfinite(dy_mm) || (dx_mm == 0 && dy_mm == 0)) return;
    float x = stats_.x_mm + dx_mm, y = stats_.y_mm + dy_mm;
    const float r = std::hypot(x, y);
    if (!std::isfinite(r)) return;
    if (damping && r > 1.f) {
        // P34 image displacement is opposite the camera offset. Bound the attraction
        // point inside the free central region so correction never increases radius.
        float tx = 0, ty = 0;
        if (optics.enabled && optics.lumen_confidence >= LumenOpticsEstimator::confidence_threshold &&
            optics.lumen_center_x >= 0 && optics.lumen_center_x <= 1 &&
            optics.lumen_center_y >= 0 && optics.lumen_center_y <= 1) {
            tx = (.5f - optics.lumen_center_x) * 1.4f;
            ty = (optics.lumen_center_y - .5f) * 1.4f;
        }
        const float k = std::min(.35f, .035f * (r - 1.f));
        x = std::lerp(x, tx, k);
        y = std::lerp(y, ty, k);
        const float scale = radius_mm / std::max(radius_mm, std::hypot(x, y));
        x *= scale;
        y *= scale;
        if (stats_.odom_damped_steps < UINT32_MAX) ++stats_.odom_damped_steps;
    }
    stats_.x_mm = x;
    stats_.y_mm = y;
    stats_.odom_radial_offset_mm = std::hypot(x, y);
}

} // namespace rt
