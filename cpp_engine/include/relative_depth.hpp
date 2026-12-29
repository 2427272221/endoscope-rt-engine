#pragma once

#include <memory>
#include <string>
#include <opencv2/core.hpp>

namespace rt {

struct DepthEstimate {
    float relative_depth = 1.0f;
    float axial_motion_score = 0.0f;  // Positive for contraction (withdrawal).
};

// One estimator per tracker. Reuse the existing 4-DoF fit, never rerun LK.
class RelativeDepthEstimator {
public:
    explicit RelativeDepthEstimator(const std::string& model_path = {});
    ~RelativeDepthEstimator();
    DepthEstimate update(const cv::Mat& gray, const cv::Mat& bgr, cv::Rect2f fov,
                         float scale, int frame_gap, float fps);

private:
    struct Model;
    std::unique_ptr<Model> model_;
    float smoothed_ = 0;
};

}  // namespace rt
