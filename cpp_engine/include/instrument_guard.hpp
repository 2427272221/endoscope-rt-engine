#pragma once

#include "optical_flow_tracker.hpp"
#include "vesselness_analyzer.hpp"
#include <optional>

namespace rt {

struct CameraIntrinsics {
    double fx = 0;
    double fy = 0;
    double cx = 0;
    double cy = 0;
    double k1 = 0;
    double k2 = 0;
    double nominal_working_distance_mm = 0;

    bool enabled() const noexcept {
        return fx > 0 && fy > 0 && nominal_working_distance_mm > 0;
    }
};

struct PhysicalMorphology {
    double lesion_diameter_mm = 0;
    double lesion_area_mm2 = 0;
    double lesion_irregularity_index = 0;
    bool calibrated = false;
};

// Shared inverse radial projection onto a nominal image-parallel plane.
std::optional<cv::Point2d> project_mm(cv::Point2d pixel, const CameraIntrinsics& camera);

struct InstrumentAxis {
    cv::Point2f entry, tip;  // Source pixels.
    float half_width = 0;
};

// Optional adapter for a caller-owned ONNX instrument head. No model is loaded by default.
class InstrumentHead {
public:
    virtual ~InstrumentHead() = default;
    virtual std::optional<InstrumentAxis> infer(const cv::Mat& bgr, cv::Rect2f fov) = 0;
};

struct InstrumentStats {
    bool tool_present = false;
    bool tool_interaction_active = false;
    float tool_tip_x = -1, tool_tip_y = -1;
    double tool_lesion_distance_mm = -1;
    std::uint64_t instrument_guard_ns = 0;
    double tool_boundary_x = -1, tool_boundary_y = -1; // Reprojected endpoint for the video overlay.
};

class InstrumentGuard {
public:
    explicit InstrumentGuard(InstrumentHead* head = nullptr) : head_(head) {}
    void reset() noexcept;
    // Call before submitting the ROI, then apply after the asynchronous contour lookup.
    InstrumentStats detect(const cv::Mat& bgr, const TrackerFrame& frame);
    void apply(InstrumentStats& tool, const TrackerFrame& frame, const RtRefinement& mask,
               cv::Size size, const CameraIntrinsics& camera, PhysicalMorphology& morphology,
               VesselnessStats& vessels);
private:
    std::optional<InstrumentAxis> locate(const cv::Mat& bgr, cv::Rect2f fov);
    InstrumentHead* head_;
    cv::Mat core_, closed_;
    std::vector<std::vector<cv::Point>> contours_;
    int track_id_ = 0;
    std::optional<BBox> last_clear_box_;
    PhysicalMorphology baseline_{};
    double vdi_ = -1;
};

} // namespace rt
