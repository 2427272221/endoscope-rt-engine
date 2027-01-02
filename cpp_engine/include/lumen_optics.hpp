#pragma once

#include <opencv2/core.hpp>

namespace rt {

struct OpticsConfig {
    bool enabled = false;
    float strength = 0.7f;
};

struct LumenOptics {
    float lumen_center_x = 0.5f, lumen_center_y = 0.5f;
    float lumen_confidence = 0, optics_comp_ms = 0;
    bool enabled = false;
    float strength = 0.7f;
};

class LumenOpticsEstimator {
public:
    static constexpr float confidence_threshold = 0.45f;
    // BGR is privacy-masked and owned by the caller. Strength zero measures only.
    LumenOptics process(cv::Mat& bgr, bool enabled, float strength);
    void reset() noexcept;

private:
    void build_gain(cv::Size size, float strength);
    cv::Point2f locate(const cv::Mat& bgr, float& confidence);

    cv::Mat gain_, small_, gray_, mask_, labels_, stats_, centers_, gx_, gy_;
    cv::Point2f anchor_{0.5f, 0.5f};
    float cached_strength_ = -1;
    bool tracking_ = false;
};

} // namespace rt
