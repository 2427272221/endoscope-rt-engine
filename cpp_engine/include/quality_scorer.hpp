#pragma once

#include "rt_c_api.h"
#include <opencv2/core/mat.hpp>
#include <array>
#include <cstdint>
#include <span>
#include <unordered_map>

namespace rt {

struct TrackerFrame;

struct QualityLesionObservation {
    int track_id = 0;
    bool confirmed = false;
    bool observed = false;
    bool paired_measurement = false;
};

struct QualityObservation {
    std::int64_t frame_index = -1;
    std::int64_t pts_us = -1; // Source media time, never the playback/wall clock.
    double frame_seconds = 0; // One source frame; gaps do not earn observation time.
    bool degraded = false;
    bool rapid = false;
    int optical_modality = 0; // 0 WLI, 1 NBI.
    std::array<float, 4> quadrant_coverage{};
    std::span<const QualityLesionObservation> lesions;
    bool artifact_flagged = false;
    bool coherent_flow = false;
    float cam_dx = 0, cam_dy = 0;
    double withdrawal_speed_mm_s = 0;

    bool usable() const noexcept { return !degraded && !artifact_flagged; }
};

struct SweepStats {
    double sweep_depth_mm = 0; // Relative visualization proxy, not measured anatomy.
    double sweep_arc_length_px = 0;
    std::uint32_t uncovered_quadrant_mask = 0x0f;
    float sweep_dx_px = 0, sweep_dy_px = 0; // Accepted step in source image coordinates.
};

struct Cleanliness {
    double bbps_score = -1;
    double mucosa_visible_ratio = -1;
    double obscured_ratio = -1;
    bool low() const noexcept { return bbps_score >= 0 && bbps_score < 1.5; }
};

struct QualityScore {
    double score = 0;
    double stability_score = 0;
    double coverage_score = 0;
    double duration_score = 0;
    double modality_score = 0;
    double measurement_score = 100; // Neutral/not applicable without confirmed lesions.
    double effective_seconds = 0;
    std::uint64_t confirmed_lesions = 0;
    std::uint64_t measured_lesions = 0;
    double clear_frame_ratio = 0;
    std::array<double, 4> quadrant_coverage{}; // Current sweep, not the session maxima.
    bool rapid = false;
    SweepStats sweep;
};

// Heuristic research EQI, NOT a validated clinical index or a diagnosis.
// Stability is the non-RAPID fraction of all accepted unique source frames,
// including degraded RAPID frames. Only usable frames earn observation credit.
// Weighted components: stability 30, coverage 25, duration 25, modality 10,
// measurement 10. Measurement weight is excluded when no lesion is confirmed.
// The total loses up to 10% in proportion to the unusable frame fraction.
// Duration saturates at 360 effective seconds; modality at 5 s WLI + 2 s NBI.
class QualityScorer {
public:
    static Cleanliness cleanliness(const cv::Mat& bgr) noexcept;
    void reset();
    const QualityScore& observe(const QualityObservation& observation);
    const QualityScore& observe_frame(const TrackerFrame& tracked, const RtRefinement& mask,
                                     int optical_modality, std::int64_t pts_us, double fps,
                                     bool artifact_flagged = false);
    const QualityScore& score() const noexcept { return score_; }

private:
    bool accumulate(const QualityObservation& observation);
    void update_sweep(const QualityObservation& observation, double seconds);
    void observe_lesion(const QualityLesionObservation& lesion);
    void update_score();
    QualityScore score_;
    std::int64_t last_frame_ = -1;
    std::int64_t last_pts_us_ = -1;
    bool previous_usable_ = false;
    bool smoothing_sweep_ = false;
    int previous_modality_ = -1;
    std::uint64_t observed_frames_ = 0;
    std::uint64_t clear_frames_ = 0;
    std::uint64_t nonrapid_frames_ = 0;
    double wli_seconds_ = 0;
    double nbi_seconds_ = 0;
    std::array<double, 4> coverage_{};
    std::unordered_map<int, bool> lesions_;
};

void write_quality_score(RtTelemetryP19& telemetry, const QualityScore& score) noexcept;

} // namespace rt
