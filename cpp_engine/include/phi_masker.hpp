#pragma once

#include <opencv2/core.hpp>
#include <string_view>

namespace rt {

enum class PhiMode { Auto, Corners, Off };
PhiMode parse_phi_mode(std::string_view mode);

// Modifies BGR in place, once at ingress. Returns the number of treated corners.
int mask_phi(cv::Mat& bgr, PhiMode mode = PhiMode::Auto);

}  // namespace rt
