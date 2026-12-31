#include "optical_flow_tracker.hpp"
#include "tracker.hpp"

#include <cmath>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void velocity_and_gap() {
    rt::KalmanFilter2D filter(50, 80);
    for (int i = 1; i <= 20; ++i) {
        filter.predict();
        require(filter.update(50 + i * 3, 80 - i * 2), "constant motion outside gate");
    }
    const double posterior = filter.covariance()(0, 0);
    filter.predict(3);
    const auto& state = filter.state();
    require(std::hypot(state[0] - 119, state[1] - 34) < 0.02 &&
            std::hypot(state[2] - 3, state[3] + 2) < 0.02,
            "prediction must integrate residual velocity over all source frames");
    const double prior = filter.covariance()(0, 0);
    require(prior > posterior && filter.update(119, 34) && filter.covariance()(0, 0) < prior,
            "missing observations grow uncertainty and a correction contracts it");

    for (int i = 1; i <= 20; ++i) {
        filter.predict();
        require(filter.update(119 - i * 2, 34 + i), "velocity change lost the target");
    }
    require(std::hypot(state[2] + 2, state[3] - 1) < 0.02, "velocity did not adapt to a turn");
    // Advance in the old image, rotate by a quarter turn, then translate once.
    filter.predict(2, 0, 1, 200, 10);
    require(std::hypot(state[0] - 144, state[1] - 85) < 0.03 &&
            std::hypot(state[2] + 1, state[3] + 2) < 0.03,
            "camera motion must transform both position and velocity, without scaling translation by dt");
}

void innovation_gate() {
    rt::KalmanFilter2D filter(100, 80);
    for (int i = 0; i < 12; ++i) {
        filter.predict();
        require(filter.update(100, 80), "stationary measurement rejected");
    }
    filter.predict();
    const auto before = filter.state();
    const auto prior = filter.covariance();
    require(filter.mahalanobis_squared(130, 80) > rt::KalmanFilter2D::gate_squared &&
            !filter.update(130, 80) && cv::norm(filter.state() - before) == 0 &&
            cv::norm(filter.covariance() - prior) == 0,
            "rejecting a jump must not bias the posterior or shrink uncertainty");
    auto sweep = filter;
    filter.predict();
    sweep.predict(1, 1, 0, 0, 0, 1, 100);
    require(sweep.mahalanobis_squared(130, 80) < filter.mahalanobis_squared(130, 80) &&
            sweep.update(130, 80) && !sweep.update(280, 80), "uncertain camera motion must permit bounded reacquisition");
    auto weak = filter;
    require(filter.update(104, 80) && weak.update(104, 80, 36) &&
            weak.state()[0] > 100 && weak.state()[0] < filter.state()[0],
            "a weak reacquisition must have less influence than a strong measurement");
}

void association_and_recovery(bool enabled) {
    rt::TrackerOptions options;
    options.max_flow_points = 0;
    options.kalman_track = enabled;
    const cv::Mat gray(240, 320, CV_8UC1, cv::Scalar(100));
    rt::OpticalFlowTracker tracker(gray.cols, gray.rows, options);
    const rt::TrackDetection target{{80, 80, 160, 160}, 0.9f};
    rt::TrackerFrame locked;
    for (int i = 0; i < 10; ++i) locked = tracker.update({target}, i, gray, 500, 0, i / 25.0);
    // IoU = 50/110, but this displacement is implausible after ten still frames.
    const auto jump = tracker.update({{{110, 80, 190, 160}, 0.95f}}, 10, gray, 500, 0, 0.40);
    if (!enabled) {
        require(jump.primary_track_measured && jump.tracks.at(0).box.x1 > 100 &&
                jump.primary_track_id == locked.primary_track_id, "AV-15 IoU control changed");
        return;
    }
    const auto& coast = jump.tracks.at(0);
    require(!jump.primary_track_measured && coast.missed == 1 && coast.hits == 10 &&
            jump.tentative_tracks == 1 && std::abs(coast.box.x1 - 80) < 0.01f,
            "a single overlapping outlier must not displace the established track");
    const auto recovery = tracker.update({target}, 11, gray, 500, 0, 0.44);
    require(recovery.primary_track_measured && recovery.primary_track_id == locked.primary_track_id &&
            recovery.tracks.at(0).hits == 11 && recovery.primary_missed == 0 &&
            recovery.tentative_tracks == 0 && recovery.id_switches == 0,
            "a valid CNN hit must reacquire the same ID after rejecting a jump");
    const auto speck = tracker.update({{{118, 118, 122, 122}, 0.8f}}, 12, gray, 500, 0, 0.48);
    require(!speck.primary_track_measured, "center agreement cannot bypass the IoU gate");
}

void independent_predictions() {
    rt::TrackerOptions options;
    options.max_flow_points = 0;
    const cv::Mat gray(240, 320, CV_8UC1, cv::Scalar(100));
    rt::OpticalFlowTracker tracker(gray.cols, gray.rows, options);
    for (int i = 0; i < 12; ++i) {
        const float dx = 3.0f * i;
        const rt::TrackDetection left{{40 + dx, 80, 80 + dx, 120}, 0.9f};
        const rt::TrackDetection right{{220 - dx, 80, 260 - dx, 120}, 0.9f};
        if (i % 2) tracker.update({right, left}, i, gray, 500, 0, i / 25.0);
        else tracker.update({left, right}, i, gray, 500, 0, i / 25.0);
    }
    const auto skip = tracker.update({}, 12, gray, 500, 0, 0.48, {}, {}, true);
    require(skip.coasting_tracks == 2 && skip.primary_missed == 0 &&
            std::abs(skip.tracks.at(0).box.x1 - 76) < 0.1f &&
            std::abs(skip.tracks.at(1).box.x1 - 184) < 0.1f,
            "opposing velocities must survive changes in CNN ordering and a skip without flow");
}

void predicted_center_covariance() {
    rt::TrackerOptions options;
    options.max_flow_points = 0;
    options.min_hits = 1;
    options.max_age = 2;
    const cv::Mat gray(240, 320, CV_8UC1, cv::Scalar(100));
    const rt::TrackDetection target{{80, 80, 160, 160}, 0.9f};
    rt::OpticalFlowTracker tracker(gray.cols, gray.rows, options);
    const auto initial = tracker.update({target}, 0, gray, 500, 0, 0);
    require(initial.primary_track_id != 0 && initial.primary_prediction_covariance.rx == 0 &&
            initial.primary_prediction_covariance.ry == 0, "a new track has no predicted center");

    rt::KalmanFilter2D reference(120, 120);
    reference.predict();
    const auto matches_prior = [&](const rt::TrackerFrame& frame) {
        const auto& ellipse = frame.primary_prediction_covariance;
        return std::abs(ellipse.rx * ellipse.rx - reference.covariance()(0, 0)) < 1e-8 &&
               std::abs(ellipse.ry * ellipse.ry - reference.covariance()(1, 1)) < 1e-8 &&
               ellipse.angle_rad == 0;
    };
    const auto measurement = tracker.update({target}, 1, gray, 500, 0, 0.04);
    require(measurement.primary_track_measured && matches_prior(measurement),
            "measured frames must export predicted center uncertainty, not the smaller posterior");
    require(reference.update(120, 120), "reference measurement rejected");
    reference.predict(2);
    const auto coast = tracker.update({}, 3, gray, 500, 0, 0.12, {}, {}, true);
    require(!coast.primary_track_measured && matches_prior(coast),
            "prediction-only frames must report uncertainty propagated across the source gap");
    const auto lost = tracker.update({}, 6, gray, 500, 0, 0.24);
    require(lost.primary_track_id == 0 && lost.primary_prediction_covariance.rx == 0 &&
            lost.primary_prediction_covariance.ry == 0, "lost primaries must not leave stale uncertainty");

    options.kalman_track = false;
    rt::OpticalFlowTracker legacy(gray.cols, gray.rows, options);
    legacy.update({target}, 0, gray, 500, 0, 0);
    const auto legacy_prediction = legacy.update({target}, 1, gray, 500, 0, 0.04);
    const auto& ellipse = legacy_prediction.primary_prediction_covariance;
    require(legacy_prediction.primary_track_measured && std::abs(ellipse.rx - std::sqrt(134.0)) < 1e-8 &&
            ellipse.rx == ellipse.ry, "legacy Kalman must export its own predicted covariance");
}

void target_flow_correction() {
    cv::Mat base(240, 320, CV_8UC1);
    cv::RNG rng(147);
    rng.fill(base, cv::RNG::UNIFORM, 32, 225);
    cv::GaussianBlur(base, base, {7, 7}, 1.6);
    base(cv::Rect(64, 54, 112, 112)).setTo(60);
    const auto grid = [&](int dx) {
        cv::Mat image = base.clone();
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                cv::circle(image, {120 + dx + x * 24, 110 + y * 24}, 4, 210, -1);
            }
        }
        return image;
    };
    rt::TrackerOptions options;
    options.min_hits = 1;
    rt::OpticalFlowTracker tracker(base.cols, base.rows, options);
    const rt::TrackDetection target{{80, 70, 160, 150}, 0.9f};
    tracker.update({target}, 0, grid(0), 500, 0, 0);
    const auto moved = grid(2);
    require(tracker.prepare_flow(moved, 1), "small reciprocal local motion must allow a skip");
    const auto skip = tracker.update({}, 1, moved, 500, 0, 0.04, {}, {}, true);
    const auto& t = skip.tracks.at(0);
    const float correction = t.box.x1 - t.predicted_box.x1;
    // Initial center/velocity variances (9 and 64) are warped into the predicted position.
    const double prior_radius = std::sqrt(73.0) * skip.cam_scale;
    require(skip.primary_prediction_covariance.ry >= prior_radius - 1e-5,
            "target LK must not replace the covariance of the predicted center");
    require(correction > 0.5f && correction < 2.1f && !t.observed && t.hits == 1 &&
            t.missed == 0 && t.trail_count == 1,
            "target LK must correct the camera prior without fabricating a detector observation");
    const auto found = tracker.update({{{82, 70, 162, 150}, 0.9f}}, 2, moved, 500, 0, 0.08);
    require(found.primary_track_measured && found.primary_track_id == t.id &&
            found.tracks.at(0).hits == 2 && std::abs(found.tracks.at(0).box.x1 - 82) < 1,
            "a real measurement must close the loop after local-flow correction");
}

}  // namespace

void test_av16_motion() {
    velocity_and_gap();
    innovation_gate();
    association_and_recovery(false);
    association_and_recovery(true);
    independent_predictions();
    predicted_center_covariance();
    target_flow_correction();
}
