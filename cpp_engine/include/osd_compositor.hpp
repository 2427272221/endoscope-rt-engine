#pragma once

#include "rt_c_api.h"

#include <opencv2/core.hpp>
#include <array>
#include <cstdint>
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

struct OsdAuxDiagnostics {
    bool visible = false;
    cv::Size source_size;
    cv::Rect destination_roi;  // Image only; label and border are separate.
    cv::Rect label_roi;
};

class OsdCompositor {
public:
    explicit OsdCompositor(bool simd_enabled = true) noexcept;
    void set_simd_enabled(bool enabled) noexcept;
    bool simd_enabled() const noexcept { return simd_enabled_; }
    bool simd_active() const noexcept { return simd_active_; }
    // Includes the CPU AVX2 bit and the OS's enabled XMM/YMM register state.
    static bool simd_supported() noexcept;
    // Both entry points return an independently owned BGR image, never modifying
    // the source. They reject empty, non-2D or non-CV_8UC3 input.
    static cv::Mat compose(const cv::Mat& bgr, const RtTelemetryP10& telemetry,
                           std::span<const RtTrackInfo> tracks);
    cv::Mat render(const cv::Mat& bgr, const RtTelemetryP10& telemetry,
                   std::span<const RtTrackInfo> tracks, bool hud = true, bool pip = true);
    // Reuses caller-owned storage. After a size/layout warm-up this performs no
    // heap allocation. Source and destination must not share storage.
    void render_into(const cv::Mat& bgr, cv::Mat& output, const RtTelemetryP10& telemetry,
                     std::span<const RtTrackInfo> tracks, bool hud = true, bool pip = true);
    // Copies the latest asynchronous source snapshot; empty clears the feed.
    // Serialized with render/render_into, like all compositor configuration.
    void set_aux_frame(const cv::Mat& bgr);
    const OsdAuxDiagnostics& aux_diagnostics() const noexcept { return aux_; }
    void reset();

    // Actual crop/filter state from the last render; empty when PiP is hidden.
    const OsdPipDiagnostics& pip_diagnostics() const noexcept { return pip_; }

private:
    struct Span {
        int x, y, length, alpha;
        cv::Vec3b color;
    };
    using BlendSpan = void (*)(cv::Vec3b*, int, const cv::Vec3b&, int) noexcept;
    using PipVertical = void (*)(const short*, const short*, unsigned char*, int, int) noexcept;
    struct PipAxis {
        std::array<int, 144> first, second, weight;
    };
    struct PipHorizontalMap : PipAxis {
        std::array<int, 144> first_shift, second_shift;
    };
    void cache_layout(cv::Size size);
    void cache_pip_maps(int extent);
    void translucent_polygon(cv::Mat& image, const cv::Point* points, int count,
                             const cv::Scalar& color);
    void render_pip(const cv::Mat& source, cv::Mat& output,
                    std::span<const RtTrackInfo> tracks, bool hud);
    void render_aux(cv::Mat& output, bool hud);
    void cache_aux_maps(cv::Size destination);
    PipAxis aux_x_, aux_y_;
    cv::Size aux_map_source_, aux_map_destination_;
    struct PolygonEdge {
        int top, bottom;
        std::int64_t x, dx;
    };
    std::array<PolygonEdge, RT_MAX_CONTOUR_POINTS> polygon_edges_;
    std::array<PolygonEdge*, RT_MAX_CONTOUR_POINTS> active_edges_;
    cv::Mat aux_frame_;
    OsdAuxDiagnostics aux_;

    bool simd_enabled_ = true;
    bool simd_active_ = false;
    BlendSpan blend_span_ = nullptr;
    PipVertical pip_vertical_ = nullptr;
    int pip_map_extent_ = 0;
    PipHorizontalMap pip_x_;
    PipAxis pip_y_;
    std::array<std::array<short, 144 * 3>, 2> pip_rows_;
    cv::Size size_;
    cv::Mat mask_;
    std::vector<Span> static_spans_;
    OsdPipDiagnostics pip_;
};

}  // namespace rt
