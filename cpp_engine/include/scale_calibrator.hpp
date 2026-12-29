#pragma once

#include "detection_decoder.hpp"
#include "optical_flow_tracker.hpp"
#include "rt_c_api.h"

namespace rt {

inline const char* seg_backend_name(int backend) {
    if (backend == RT_SEG_ONNX) return "ONNX_SEG";
    if (backend == RT_SEG_DISABLED) return "DISABLED";
    return "HEURISTIC_ROI";
}

// A box localizes the search only. Never treat its width as an open jaw span.
float open_jaw_span_px(const cv::Mat& bgr);

class ScaleCalibrator {
public:
    explicit ScaleCalibrator(float span_mm = 7.0f);
    RtPhysicalSize update(const cv::Mat& bgr, const TrackerFrame& frame,
                          const std::vector<Detection>& forceps, int backend,
                          int mask_pixels, float injected_span_px = 0);

private:
    float span_mm_;
    float scale_ = 0;
    int last_reference_ = -1;
    int track_id_ = 0;
};

}  // namespace rt
