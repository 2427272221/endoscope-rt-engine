#pragma once

#include "rt_c_api.h"

#include <opencv2/core.hpp>

namespace rt {

struct VesselnessStats {
    double vascular_density_index = -1;  // ABI 缺测哨兵，0 表示有效但无强响应。
    double frangi_roi_ms = 0;
    bool valid() const noexcept { return vascular_density_index >= 0 && vascular_density_index <= 1; }
};

// 单处理线程复用工作区。response() 仅在下一次分析前有效。
class VesselnessAnalyzer {
public:
    VesselnessStats analyze(const cv::Mat& bgr, const RtRefinement& contour, bool simd = true);
    VesselnessStats analyze_roi(const cv::Mat& roi, const cv::Mat& mask = {}, bool simd = true);
    const cv::Mat& response() const noexcept { return response_; }
private:
    cv::Mat mask_, green_, xx_, xy_, yy_, shape_, energy_, response_, strong_;
};

}  // namespace rt
