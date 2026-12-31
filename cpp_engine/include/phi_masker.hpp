#pragma once

#include <opencv2/core.hpp>
#include <algorithm>
#include <cmath>
#include <string_view>

namespace rt {

enum class PhiMode { Auto, Corners, Off };
PhiMode parse_phi_mode(std::string_view mode);

// Exterior run reflected about both axes, excluding the inscribed disc.
inline int phi_corner_span(int w, int h, int row) {
    const double radius = std::min(w, h) * 0.5;
    const double dy = std::max(0.0, (h - 1) / 2 - row - 0.5);
    const double dx = std::sqrt(std::max(0.0, radius * radius - dy * dy));
    return std::clamp(static_cast<int>(std::ceil((w - 1) / 2 - 0.5 - dx)), 0, w / 3);
}

// Modifies BGR in place, once at ingress. Returns the number of treated corners.
int mask_phi(cv::Mat& bgr, PhiMode mode = PhiMode::Auto);

}  // namespace rt
