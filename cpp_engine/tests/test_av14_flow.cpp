#include "detection_schedule.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

cv::Mat texture() {
    cv::Mat image(240, 320, CV_8UC1);
    cv::RNG rng(147);
    rng.fill(image, cv::RNG::UNIFORM, 32, 225);
    cv::GaussianBlur(image, image, {7, 7}, 1.6);
    return image;
}

cv::Mat shift(const cv::Mat& image, int dx, int dy) {
    cv::Mat out;
    cv::warpAffine(image, out, cv::Matx23d(1, 0, dx, 0, 1, dy), image.size(),
                   cv::INTER_LINEAR, cv::BORDER_REFLECT);
    return out;
}

rt::TrackDetection target(float x = 0, float y = 0, float score = 0.9f) {
    return {{100 + x, 90 + y, 140 + x, 130 + y}, score};
}

void prediction_and_reference(const cv::Mat& base) {
    rt::TrackerOptions options;
    options.max_age = 0;
    rt::ExecutionProfiler profiler(16);
    rt::OpticalFlowTracker fast(base.cols, base.rows, options);
    fast.set_profiler(&profiler);
    const std::vector<rt::TrackDetection> no_detections;
    options.flow_scale = 1.0f;
    options.reuse_features = false;
    options.hsv_stride = 1;
    rt::OpticalFlowTracker reference(base.cols, base.rows, options);
    int id = 0;
    for (int i = 0; i <= 5; ++i) {
        const auto gray = shift(base, 4 * i, 2 * i);
        const std::vector<rt::TrackDetection> detections{target(4.0f * i, 2.0f * i)};
        const auto full = reference.update(detections, i, gray, 500, 0, i / 25.0);
        const bool skip = fast.prepare_flow(gray, i);
        require(skip == (i == 3 || i == 4), "confirm first, then predict at most two frames");
        require(fast.prepare_flow(gray, i) == skip, "preparation must not advance the scheduler");
        const auto frame = fast.update(skip ? no_detections : detections,
            i, gray, i == 4 ? 10 : 500, 0, i / 25.0, {}, {}, skip);
        require(profiler.event_count() == static_cast<std::size_t>(i + 1),
                "preparation and update should share a single flow pass per source frame");
        require(!full.features_reused && frame.features_reused == (i >= 2),
                "only the cached tracker should carry successful background points forward");
        if (i < 2) continue;
        if (i == 2) id = frame.primary_track_id;
        require(id > 0 && frame.primary_track_id == id && frame.id_switches == 0 &&
                frame.tracks.size() == 1, "scheduled skips must preserve identity even at max_age zero");
        const auto& track = frame.tracks.front();
        const auto& box = track.box;
        const auto& ref = full.tracks.at(0).box;
        require(std::hypot(box.x1 + box.x2 - ref.x1 - ref.x2,
                           box.y1 + box.y2 - ref.y1 - ref.y2) < 2.0f &&
                std::hypot(frame.cam_dx - 4.0f, frame.cam_dy - 2.0f) < 0.75f,
                "half-size LK must restore source pixels and stay within one pixel of full tracking");
        if (skip) {
            require(!frame.primary_track_measured && !track.observed && track.hits == 3 &&
                    track.trail_count == 3 && track.missed == 0 && frame.coasting_tracks == 1 &&
                    track.state == rt::TrackState::CoastingPredicted,
                    "optical predictions are neither measurements nor failed detections");
            require(frame.is_degraded == (i == 4) && frame.camera_sweep_px_s > 0 &&
                    frame.norm_area_pct > 0 && frame.mining_events.empty(),
                    "quality and motion must advance on unmeasured frames");
        } else if (i == 5) {
            require(track.hits == 4 && track.observed && frame.primary_track_measured &&
                    frame.coasting_tracks == 0, "refresh must observe the same predicted track");
        }
    }
}

void motion_and_recovery(const cv::Mat& base) {
    rt::TrackerOptions options;
    options.min_hits = 1;
    rt::OpticalFlowTracker tracker(base.cols, base.rows, options);
    const auto first = tracker.update({target()}, 0, base, 500, 0, 0);
    require(tracker.prepare_flow(base, 1), "a stationary confirmed target should allow prediction");
    tracker.update({}, 1, base, 500, 0, 0.04, {}, {}, true);
    const auto moved = shift(base, 16, 0);
    require(!tracker.prepare_flow(moved, 2), "a jump must cancel skipping on the current frame");
    const auto jump = tracker.update({target(16)}, 2, moved, 500, 0, 0.08);
    require(jump.primary_track_measured && jump.primary_track_id == first.primary_track_id &&
            std::abs(jump.cam_dx - 16) < 2, "refresh must associate across an abrupt translation");
    require(tracker.prepare_flow(moved, 3), "a stationary scene must recover after the jump");
    const auto fresh = tracker.update({target(16)}, 3, moved, 500, 0, 0.12);
    const auto reused = tracker.update({target(16)}, 4, moved, 500, 0, 0.16);
    require(!fresh.features_reused && reused.features_reused,
            "a motion anomaly must invalidate old corners and then reseed the cache");
    const cv::Mat blank(base.size(), CV_8UC1, cv::Scalar(0));
    require(!tracker.prepare_flow(blank, 5), "a scene cut must not be classified as stillness");
    tracker.update({target(16)}, 5, blank, 500, 0, 0.20);
    require(!tracker.prepare_flow(blank, 6), "a featureless scene has no valid flow");
    const auto cut = tracker.update({target(16)}, 6, blank, 500, 0, 0.24);
    require(!cut.features_reused && cut.flow_vectors.empty(), "a cut must clear the feature cache");
}

void gate_and_point_floor(const cv::Mat& base) {
    rt::TrackerOptions options;
    options.min_hits = 2;
    options.high_conf = 0.8f;
    rt::OpticalFlowTracker tracker(base.cols, base.rows, options);
    tracker.update({}, 0, base, 500, 0, 0);
    require(!tracker.prepare_flow(base, 1), "valid background flow alone must not skip detection");
    tracker.update({target()}, 1, base, 500, 0, 0.04);
    require(!tracker.prepare_flow(base, 2), "tentative tracks require confirmation");
    tracker.update({target()}, 2, base, 500, 0, 0.08);
    require(tracker.prepare_flow(base, 3), "a second hit should confirm the track");
    tracker.update({target(0, 0, 0.79f)}, 3, base, 500, 0, 0.12);
    require(!tracker.prepare_flow(base, 4), "a weak association must request a fresh detection");
    tracker.update({target(), target(90)}, 4, base, 500, 0, 0.16);
    require(!tracker.prepare_flow(base, 5), "a new tentative must override an established primary");
    tracker.update({}, 5, base, 500, 0, 0.20);
    require(!tracker.prepare_flow(base, 6), "a real miss must force detection even while coasting");
    tracker.update({target()}, 6, base, 500, 0, 0.24);
    require(!tracker.prepare_flow(base, 8), "a source gap must force detection");
    tracker.update({target()}, 8, base, 500, 0, 0.32);
    tracker.set_flow_limit(23);
    require(!tracker.prepare_flow(base, 9), "fewer than 24 points cannot authorize a skip");
    const auto thin = tracker.update({target()}, 9, base, 500, 0, 0.36);
    require(!thin.features_reused && thin.flow_vectors.size() <= 23,
            "the governor must constrain cached points as well as fresh points");
    tracker.set_flow_limit(24);
    require(tracker.prepare_flow(base, 10), "24 consistent points should authorize a skip");
    const auto seeded = tracker.update({target()}, 10, base, 500, 0, 0.40);
    const auto reused = tracker.update({target()}, 11, base, 500, 0, 0.44);
    require(!seeded.features_reused && reused.features_reused,
            "the point floor must trigger exactly one redetection after a low budget");
    tracker.set_flow_limit(0);
    require(!tracker.prepare_flow(base, 12), "disabled flow must never authorize prediction");
}

void rapid_and_residual(const cv::Mat& base) {
    rt::TrackerOptions options;
    options.min_hits = 1;
    rt::OpticalFlowTracker tracker(base.cols, base.rows, options);
    const auto moved = shift(base, 16, 0);
    rt::TrackerFrame sweep;
    for (int i = 0; i <= 12; ++i) {
        const bool odd = i % 2 != 0;
        sweep = tracker.update({target(odd ? 16.0f : 0.0f)}, i, odd ? moved : base, 10, 0, i / 25.0);
    }
    require(sweep.raw_withdrawal_status == 2 && !tracker.prepare_flow(base, 13),
            "the first still frame during a rapid withdrawal must still run detection");
    tracker.update({target()}, 13, base, 500, 0, 0.52);
    require(tracker.prepare_flow(base, 14), "detection can yield after rapid withdrawal clears");

    options.similarity_flow = false;
    rt::OpticalFlowTracker split(base.cols, base.rows, options);
    split.update({target()}, 0, base, 500, 0, 0);
    split.update({target()}, 1, base, 500, 0, 0.04);
    auto mixed = shift(base, 4, 0);
    const int w = base.cols / 2, h = base.rows / 2;
    const cv::Rect tr(w, 0, w, h), bl(0, h, w, h), br(w, h, w, h);
    shift(base, -4, 0)(tr).copyTo(mixed(tr));
    shift(base, 0, 4)(bl).copyTo(mixed(bl));
    shift(base, 0, -4)(br).copyTo(mixed(br));
    require(!split.prepare_flow(mixed, 2), "opposed small motions must fail the consensus gate");
    split.update({target()}, 2, mixed, 500, 0, 0.08);
    require(!split.update({target()}, 3, mixed, 500, 0, 0.12).features_reused,
            "high residuals must discard even a dense feature cache");
}

void local_occlusion_and_refresh(const cv::Mat& base) {
    rt::TrackerOptions options;
    options.min_hits = 1;
    rt::OpticalFlowTracker tracker(base.cols, base.rows, options);
    rt::ExecutionProfiler profiler(8);
    tracker.set_profiler(&profiler);
    rt::DetectionSchedule schedule;
    const rt::TrackDetection lesion{{80, 70, 160, 150}, 0.9f};
    require(!schedule.skip(0, tracker, base, 0) && !schedule.aborted(), "first frame needs CNN");
    const auto first = tracker.update({lesion}, 0, base, 500, 0, 0);
    require(schedule.skip(0, tracker, base, 1), "stable target should start a prediction run");
    tracker.update({}, 1, base, 500, 0, 0.04, {}, {}, true);

    // Replace only the target texture. Background camera LK still sees a static scene.
    cv::Mat occluded = base.clone();
    const cv::Rect roi(80, 70, 80, 80);
    cv::flip(base(roi), occluded(roi), -1);
    require(!schedule.skip(0, tracker, occluded, 2) && schedule.aborted() &&
            tracker.extrapolation_rejection() == rt::ExtrapolationRejection::ForwardBackward,
            "a non-reciprocal target track must cancel the current auto prediction");
    const auto refresh = tracker.update({lesion}, 2, occluded, 500, 0, 0.08);
    require(profiler.event_count() == 3 && refresh.frame_gap == 1 && refresh.primary_track_measured &&
            refresh.primary_track_id == first.primary_track_id && refresh.tracks.at(0).hits == 2 &&
            refresh.tracks.at(0).trail_count == 2 && refresh.primary_missed == 0,
            "CNN fallback must consume the same prepared frame and record exactly one measurement");
    require(schedule.skip(0, tracker, occluded, 3) && !schedule.aborted(),
            "a refreshed target must be eligible again on the very next stable frame");
}

void local_scale_and_support(const cv::Mat& base) {
    rt::TrackerOptions options;
    options.min_hits = 1;
    options.flow_scale = 1.0f;
    const rt::TrackDetection lesion{{80, 70, 160, 150}, 0.9f};
    cv::Mat flat = base.clone();
    flat(cv::Rect(72, 62, 96, 96)).setTo(60);
    rt::OpticalFlowTracker empty(base.cols, base.rows, options);
    empty.update({lesion}, 0, flat, 500, 0, 0);
    require(!empty.prepare_flow(flat, 1) &&
            empty.extrapolation_rejection() == rt::ExtrapolationRejection::Support,
            "a static textured background cannot stand in for missing target features");

    const auto grid = [&](int spacing, int dx = 0) {
        cv::Mat image = flat.clone();
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                cv::circle(image, {120 + dx + x * spacing, 110 + y * spacing}, 3, 210, -1);
            }
        }
        return image;
    };
    rt::OpticalFlowTracker zoom(base.cols, base.rows, options);
    zoom.update({lesion}, 0, grid(24), 500, 0, 0);
    require(!zoom.prepare_flow(grid(28), 1) &&
            zoom.extrapolation_rejection() == rt::ExtrapolationRejection::Scale,
            "a centered local area jump must veto a stationary camera prediction");
    rt::OpticalFlowTracker slide(base.cols, base.rows, options);
    slide.update({lesion}, 0, grid(24), 500, 0, 0);
    require(!slide.prepare_flow(grid(24, 5), 1) &&
            slide.extrapolation_rejection() == rt::ExtrapolationRejection::Drift,
            "reciprocal target motion must also agree with the projected box");
}

void bounded_prediction(const cv::Mat& base) {
    rt::TrackerOptions options;
    options.min_hits = 1;
    rt::OpticalFlowTracker fading(base.cols, base.rows, options);
    fading.update({target(0, 0, 0.54f)}, 0, base, 500, 0, 0);
    require(fading.prepare_flow(base, 1), "a recent strong-enough score permits one prediction");
    const auto first = fading.update({}, 1, base, 500, 0, 0.04, {}, {}, true);
    require(first.tracks.at(0).confidence == 0.54f && !fading.prepare_flow(base, 2) &&
            fading.extrapolation_rejection() == rt::ExtrapolationRejection::Confidence,
            "decay must shorten the run without changing the measured score");

    rt::OpticalFlowTracker drift(base.cols, base.rows, options);
    drift.update({target()}, 0, base, 500, 0, 0);
    const auto moved = shift(base, 7, 0);
    require(drift.prepare_flow(moved, 1), "a small coherent translation should pass local LK");
    drift.update({}, 1, moved, 500, 0, 0.04, {}, {}, true);
    require(!drift.prepare_flow(shift(base, 14, 0), 2) &&
            drift.extrapolation_rejection() == rt::ExtrapolationRejection::Drift,
            "two safe steps can exceed the displacement bound from the last real box");

    rt::OpticalFlowTracker shrinking(base.cols, base.rows, options);
    int i = 0;
    for (float r : {40.0f, 30.0f, 20.0f, 14.0f}) {
        const rt::TrackDetection box{{120 - r, 110 - r, 120 + r, 110 + r}, 0.9f};
        shrinking.update({box}, i, base, 500, 0, i / 25.0);
        ++i;
    }
    require(!shrinking.prepare_flow(base, i) &&
            shrinking.extrapolation_rejection() == rt::ExtrapolationRejection::Scale,
            "a runaway size rate must not shrink the measured box on a static image");
}

void sampled_reid(const cv::Mat& base) {
    const cv::Scalar red(30, 40, 210);
    const cv::Mat solid(base.size(), CV_8UC3, red);
    cv::Mat mixed(base.size(), CV_8UC3, cv::Scalar(210, 40, 30));
    for (int y = 90; y < 130; y += 2) {
        for (int x = 100; x < 140; x += 2) mixed.at<cv::Vec3b>(y, x) = {30, 40, 210};
    }
    const auto recover = [&](int stride) {
        rt::TrackerOptions options;
        options.hsv_stride = stride;
        options.max_flow_points = 0;
        options.max_age = 0;
        options.min_hits = 1;
        rt::OpticalFlowTracker tracker(base.cols, base.rows, options);
        tracker.update({target()}, 0, base, 500, 0, 0, {}, mixed);
        tracker.update({}, 1, base, 500, 0, 0.04);
        return tracker.update({target()}, 2, base, 500, 0, 0.08, {}, solid).gallery_recoveries;
    };
    require(recover(2) == 1 && recover(1) == 0,
            "stride-two HSV must vote once per 2x2 block, unlike the dense control");
}

}  // namespace

void test_av14_flow() {
    const auto base = texture();
    prediction_and_reference(base);
    motion_and_recovery(base);
    gate_and_point_floor(base);
    rapid_and_residual(base);
    local_occlusion_and_refresh(base);
    local_scale_and_support(base);
    bounded_prediction(base);
    sampled_reid(base);
}
