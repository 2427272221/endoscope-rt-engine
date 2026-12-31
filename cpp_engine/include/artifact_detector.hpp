#pragma once

#include <opencv2/core/mat.hpp>
#include <cstdint>

namespace rt {

struct ArtifactMetrics {
    double glare_ratio = 0;
    double sharpness_score = 0; // Variance of the four-neighbor luma Laplacian.
    bool artifact_flagged = false;
    float confidence_scale = 1;
};

class ArtifactDetector {
public:
    // CV_8UC3, at least 3x3. The optional tracker output is tightly packed
    // (rows * cols bytes); input rows can be padded or unaligned.
    static ArtifactMetrics analyze(const cv::Mat& bgr);
    static ArtifactMetrics analyze(const cv::Mat& bgr, std::uint8_t* gray);
};

}  // namespace rt
