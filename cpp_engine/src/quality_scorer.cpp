#include "quality_scorer.hpp"
#include "optical_flow_tracker.hpp"

#include <algorithm>
#include <cmath>

namespace rt {
namespace {
double percent(double value) {
    return std::isfinite(value) ? std::clamp(value, 0.0, 100.0) : 0.0;
}
}

void QualityScorer::reset() {
    *this = QualityScorer{};
}

const QualityScore& QualityScorer::observe(const QualityObservation& o) {
    if (accumulate(o)) update_score();
    return score_;
}

bool QualityScorer::accumulate(const QualityObservation& o) {
    // A poll, repeated PTS, backwards seek or duplicate frame is not new evidence.
    if (o.frame_index <= last_frame_ || o.pts_us < 0 || o.pts_us <= last_pts_us_)
        return false;
    const bool usable = o.usable();
    double seconds = 0;
    if (last_pts_us_ >= 0 && usable && previous_usable_ &&
        std::isfinite(o.frame_seconds) && o.frame_seconds > 0) {
        seconds = std::min(static_cast<double>(o.pts_us - last_pts_us_) / 1e6,
                           o.frame_seconds);
    }
    last_frame_ = o.frame_index;
    last_pts_us_ = o.pts_us;
    score_.effective_seconds += seconds;
    ++observed_frames_;
    clear_frames_ += usable;
    nonrapid_frames_ += !o.rapid;
    score_.rapid = o.rapid;
    for (std::size_t i = 0; i < coverage_.size(); ++i)
        score_.quadrant_coverage[i] = percent(o.quadrant_coverage[i]);
    if (o.optical_modality == previous_modality_) {
        if (o.optical_modality == 0) wli_seconds_ += seconds;
        if (o.optical_modality == 1) nbi_seconds_ += seconds;
    }
    previous_usable_ = usable;
    previous_modality_ = o.optical_modality;
    if (usable) {
        for (std::size_t i = 0; i < coverage_.size(); ++i)
            coverage_[i] = std::max(coverage_[i], score_.quadrant_coverage[i]);
        for (const auto& lesion : o.lesions) observe_lesion(lesion);
    }
    return true;
}

void QualityScorer::observe_lesion(const QualityLesionObservation& lesion) {
    if (lesion.track_id <= 0 || !lesion.confirmed || !lesion.observed) return;
    auto [entry, inserted] = lesions_.try_emplace(lesion.track_id, false);
    if (inserted) ++score_.confirmed_lesions;
    if (lesion.paired_measurement && !entry->second) {
        entry->second = true;
        ++score_.measured_lesions;
    }
}

void QualityScorer::update_score() {
    const double effective = score_.effective_seconds;
    const double frames = static_cast<double>(observed_frames_); // Called only after accumulate succeeds.
    score_.stability_score = percent(100.0 * nonrapid_frames_ / frames);
    score_.clear_frame_ratio = static_cast<double>(clear_frames_) / frames;
    score_.coverage_score = (coverage_[0] + coverage_[1] + coverage_[2] + coverage_[3]) / 4;
    score_.duration_score = percent(100 * effective / 360);
    score_.modality_score = 50 * (std::min(wli_seconds_ / 5, 1.0) + std::min(nbi_seconds_ / 2, 1.0));
    score_.measurement_score = score_.confirmed_lesions ?
        percent(100.0 * score_.measured_lesions / score_.confirmed_lesions) : 100;
    const double weighted = 30 * score_.stability_score + 25 * score_.coverage_score +
        25 * score_.duration_score + 10 * score_.modality_score;
    const double base = score_.confirmed_lesions ?
        (weighted + 10 * score_.measurement_score) / 100 : weighted / 90;
    // No observations means no score, even if a first-frame mask exists.
    score_.score = effective > 0 ? percent(base * (0.9 + 0.1 * score_.clear_frame_ratio)) : 0;
}

const QualityScore& QualityScorer::observe_frame(const TrackerFrame& tracked,
    const RtRefinement& mask, int optical_modality, std::int64_t pts_us, double fps,
    bool artifact_flagged) {
    QualityObservation observation;
    observation.frame_index = tracked.frame_index;
    observation.pts_us = pts_us;
    observation.frame_seconds = std::isnormal(fps) && fps > 0 ? 1 / fps : 0;
    observation.degraded = tracked.is_degraded;
    observation.artifact_flagged = artifact_flagged;
    observation.rapid = tracked.withdrawal_status == 2;
    observation.optical_modality = optical_modality;
    observation.quadrant_coverage = tracked.quadrant_coverage;
    if (!accumulate(observation)) return score_;
    if (observation.usable()) {
        // The refiner returns source-paired masks only for its measured primary;
        // stale/future IDs, empty contours and invalid sizes are not measurements.
        bool valid_mask = tracked.primary_track_measured && mask.contour_count >= 3 &&
            mask.contour_count <= RT_MAX_CONTOUR_POINTS && mask.mask_frame_index >= 0 &&
            mask.mask_frame_index <= tracked.frame_index &&
            tracked.frame_index - mask.mask_frame_index <= 12 && // Refiner source-pair expiry.
            mask.mask_track_id == tracked.primary_track_id &&
            std::isfinite(mask.mask_area_pct) && mask.mask_area_pct > 0 && mask.mask_area_pct <= 100 &&
            std::isfinite(mask.mask_eq_diameter_pct) && mask.mask_eq_diameter_pct > 0 && mask.mask_eq_diameter_pct <= 100 &&
            std::isfinite(mask.mask_raw_area_pct) && mask.mask_raw_area_pct > 0 && mask.mask_raw_area_pct <= 100;
        for (int i = 0; valid_mask && i < mask.contour_count; ++i) {
            valid_mask = std::isfinite(mask.contour_x[i]) && mask.contour_x[i] >= 0 && mask.contour_x[i] <= 1 &&
                         std::isfinite(mask.contour_y[i]) && mask.contour_y[i] >= 0 && mask.contour_y[i] <= 1;
        }
        for (const auto& track : tracked.tracks) {
            observe_lesion({track.id, track.state == TrackState::Confirmed,
                            track.observed, valid_mask && track.id == mask.mask_track_id});
        }
    }
    update_score();
    return score_;
}

void write_quality_score(RtTelemetryP19& t, const QualityScore& s) noexcept {
    t.eqi_score = s.score;
    t.eqi_stability_score = s.stability_score;
    t.eqi_coverage_score = s.coverage_score;
    t.eqi_duration_score = s.duration_score;
    t.eqi_modality_score = s.modality_score;
    t.eqi_measurement_score = s.measurement_score;
    t.eqi_effective_seconds = s.effective_seconds;
}

} // namespace rt
