#pragma once

#include "rt_c_api.h"

#include <opencv2/core.hpp>
#include <span>

namespace rt {

class OsdCompositor {
public:
    // Returns an independently owned BGR image; the source is never modified.
    // Throws std::invalid_argument unless bgr is a nonempty CV_8UC3 image.
    static cv::Mat compose(const cv::Mat& bgr, const RtTelemetryP10& telemetry,
                           std::span<const RtTrackInfo> tracks);
};

}  // namespace rt
