#pragma once

#include "rt_c_api.h"

#include <opencv2/core.hpp>
#include <span>
#include <vector>

namespace rt {

struct OsdPipDiagnostics {
    bool visible = false;
    int track_id = 0;
    cv::Point2d smoothed_center;
    cv::Rect source_roi;
    cv::Rect destination_roi;  // The 144x144 image, excluding its border.
};

class OsdCompositor {
public:
    // Both entry points return an independently owned BGR image, never modifying
    // the source. They reject empty, non-2D or non-CV_8UC3 input.
    static cv::Mat compose(const cv::Mat& bgr, const RtTelemetryP10& telemetry,
                           std::span<const RtTrackInfo> tracks);
    cv::Mat render(const cv::Mat& bgr, const RtTelemetryP10& telemetry,
                   std::span<const RtTrackInfo> tracks, bool hud = true, bool pip = true);
    void reset();

    // Actual crop/filter state from the last render; empty when PiP is hidden.
    const OsdPipDiagnostics& pip_diagnostics() const noexcept { return pip_; }

private:
    struct Span {
        int x, y, length, alpha;
        cv::Vec3b color;
    };
    void cache_layout(cv::Size size);
    void translucent_polygon(cv::Mat& image, const cv::Point* points, int count,
                             const cv::Scalar& color);
    void render_pip(const cv::Mat& source, cv::Mat& output,
                    std::span<const RtTrackInfo> tracks, bool hud);

    cv::Size size_;
    cv::Mat mask_;
    std::vector<Span> static_spans_;
    OsdPipDiagnostics pip_;
};

}  // namespace rt
