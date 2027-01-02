#pragma once

#include <opencv2/core.hpp>
#include <cstdint>
#include <vector>

namespace rt {

struct SpecularStats {
    bool active = false;
    std::uint32_t pixels = 0;
    double ms = 0;
};

// 每个在途帧独占输出，采集线程复用检测与插值工作区。
struct SpecularFrame {
    SpecularStats stats;
    cv::Mat restored;
    const cv::Mat& view(const cv::Mat& source) const noexcept {
        return stats.pixels ? restored : source;
    }
};

class SpecularRestorer {
public:
    // gray 和 half 是已经用原图计算过质量指标的光流平面，仅更新受影响的像素。
    void apply(const cv::Mat& bgr, SpecularFrame& out, bool enabled = true, bool simd = true,
               std::uint8_t* gray = nullptr, cv::Mat* half = nullptr);
    const cv::Mat& mask() const noexcept { return mask_; }

private:
    cv::Mat mask_;
    std::vector<cv::Range> spans_;
    std::vector<cv::Point> sites_;
    void prepare(cv::Size size);
    bool inside(int x, int y) const noexcept {
        return y >= 0 && y < mask_.rows && x >= spans_[y].start && x < spans_[y].end;
    }
};

}  // namespace rt
