#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "execution_profiler.hpp"

namespace rt {

struct BBox {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
};

struct TrackDetection {
    BBox box;
    float score = 0.0f;
};

struct TrackerOptions {
    float high_conf = 0.45f;
    float low_conf = 0.15f;
    float min_iou = 0.2f;
    int max_age = 45;  // Missing source frames, not processed frames.
    int min_hits = 3;
    float ema_alpha = 0.3f;
    int trajectory_length = 30;
    float blur_threshold = 80.0f;
    float glare_threshold = 0.30f;
    int max_flow_points = 80;  // Zero disables camera compensation for comparisons.
    float fps = 25.0f;
    float low_conf_r = 4.0f;
    bool similarity_flow = true;
    bool appearance_reid = true;
    std::string depth_model;
    float flow_scale = 0.5f;
    bool reuse_features = true;
    int hsv_stride = 2;
    bool arena_half = false;
    bool kalman_track = true;  // False selects the AV-15 eight-state tracker.
};

enum class TrackState : std::int32_t {
    Tentative = 0,
    Confirmed = 1,
    CoastingPredicted = 2,
};

struct TrackInfo {
    int id = 0;
    TrackState state = TrackState::Tentative;
    BBox box;
    BBox predicted_box;
    float confidence = 0.0f;
    bool observed = false;
    bool low_conf = false;
    int hits = 0;
    int missed = 0;
    int age = 0;
    float duration_sec = 0.0f;
    float norm_area_pct = 0.0f;
    float eq_diameter_pct = 0.0f;
    float aspect_ratio = 0.0f;
    float velocity_px_s = 0.0f;
    std::array<float, 30> trail_x{};
    std::array<float, 30> trail_y{};
    int trail_count = 0;
};

struct FlowVector {
    float x = 0.0f;
    float y = 0.0f;
    float dx = 0.0f;
    float dy = 0.0f;
};

struct MiningEvent {
    enum class Kind { Transient, GalleryRecovery } kind;
    int track_id, frame_index;
    float confidence;
    BBox box;
};

struct PositionCovarianceEllipse {
    double rx = 0.0;  // Major 1-sigma semiaxis in frame pixels.
    double ry = 0.0;
    float angle_rad = 0.0f;
};

inline constexpr float kQuadrantCoverageThreshold = 35.0f; // Percent, shared by radar and session coverage.

struct TrackerFrame {
    std::vector<MiningEvent> mining_events;  // New events only, never inferred from cumulative counts.
    int frame_index = 0;
    int frame_gap = 1;
    int tentative_tracks = 0;
    int active_tracks = 0;
    int confirmed_tracks = 0;
    int coasting_tracks = 0;
    int id_switches = 0;
    int filtered_noise = 0;
    int primary_track_id = 0;
    int primary_missed = 0;
    bool primary_track_measured = false;
    bool primary_low_conf = false;
    PositionCovarianceEllipse primary_prediction_covariance;
    float norm_area_pct = 0.0f;
    float eq_diameter_pct = 0.0f;
    float aspect_ratio = 0.0f;
    float velocity_px_s = 0.0f;
    bool is_degraded = false;
    float blur_score = 0.0f;
    float glare_ratio = 0.0f;
    cv::Rect2f fov_rect;
    float fov_area = 0.0f;
    float fov_diag = 0.0f;
    float cam_dx = 0.0f;
    float cam_dy = 0.0f;
    bool coherent_flow = false; // Background warp passed support and residual gates.
    float cam_dtheta = 0.0f;  // Radians in image coordinates.
    float cam_scale = 1.0f;
    float odom_lcc_gain = 1;
    std::uint64_t odom_lcc_ns = 0;
    float camera_sweep_px_s = 0.0f;
    float relative_depth = 1.0f;
    float calibrated_sweep_speed = 0;
    float axial_motion_score = 0;
    double depth_ms = 0;
    int raw_withdrawal_status = 0;  // Paired pixel-only control, same flow/blur gates.
    int withdrawal_status = 0;  // 0 normal, 1 caution, 2 rapid.
    int reid_recoveries = 0;
    int gallery_recoveries = 0;  // Subset recovered after max_age.
    std::array<float, 4> quadrant_coverage{};  // Superior, inferior, left, right.
    int blind_spot_mask = 0;  // Bit 0..3 follows quadrant_coverage order.
    std::vector<TrackInfo> tracks;
    std::vector<FlowVector> flow_vectors;
    bool features_reused = false;
    bool gray_plane_reused = false;
};

using TrackerTraceCallback =
    std::function<void(const char*, std::uint64_t, std::uint64_t)>;

// None also covers frames without an eligible prediction target.
enum class ExtrapolationRejection {
    None, Motion, Confidence, Support, ForwardBackward, Scale, Drift
};

class OpticalFlowTracker {
public:
    explicit OpticalFlowTracker(int width,
                                int height,
                                const TrackerOptions& options = {});
    ~OpticalFlowTracker();

    OpticalFlowTracker(OpticalFlowTracker&&) noexcept;
    OpticalFlowTracker& operator=(OpticalFlowTracker&&) noexcept;
    OpticalFlowTracker(const OpticalFlowTracker&) = delete;
    OpticalFlowTracker& operator=(const OpticalFlowTracker&) = delete;

    std::uint64_t scratch_allocations() const noexcept;
    void reset_photometry() noexcept;
    void set_lumen_center(bool enabled, float x, float y) noexcept;
    void set_flow_limit(int points);
    void set_boundary_uncertainty(int track_id, float score) noexcept;
    void set_profiler(ExecutionProfiler* profiler) noexcept;
    // Optional pre-inference gate. Pass the same buffers to the matching update.
    bool prepare_flow(const cv::Mat& gray, int frame_index, cv::Mat* gray_half = nullptr);
    ExtrapolationRejection extrapolation_rejection() const noexcept;
    TrackerFrame update(const std::vector<TrackDetection>& detections,
                        int frame_index,
                        const cv::Mat& gray,
                        double blur_score,
                        double glare_ratio,
                        double timestamp_s,
                        const TrackerTraceCallback& trace = {},
                        const cv::Mat& bgr = {},  // Borrowed for Re-ID and depth.
                        bool skipped = false,    // Prediction only, not a missed detection.
                        cv::Mat* gray_half = nullptr);  // Owned half-plane; exchanged on use.

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rt
