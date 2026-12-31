#pragma once

#include "rt_c_api.h"

#include <opencv2/core.hpp>
#include <cstdint>
#include <vector>

namespace rt {

class DicomWriter {
public:
    // Research Secondary Capture, not a Structured Report or clinical certification.
    // Metadata contains no patient input. The caller must supply PHI-redacted pixels.
    // Requires nonempty CV_8UC3, rows/columns <= 65535 and explicit-VR-sized pixels.
    // Throws std::invalid_argument for invalid images, std::length_error on overflow.
    static std::vector<std::uint8_t> encode(const cv::Mat& osd_bgr,
                                             const RtTelemetryP10& telemetry);
    static std::vector<std::uint8_t> encode(const cv::Mat& osd_bgr,
                                             const RtTelemetryP19& telemetry);
    static std::vector<std::uint8_t> encode(const cv::Mat& osd_bgr,
                                             const RtTelemetryP20& telemetry);
};

}  // namespace rt
