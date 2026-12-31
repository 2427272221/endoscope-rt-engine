#include "artifact_detector.hpp"
#include "detection_schedule.hpp"
#include "quality_scorer.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

rt::ArtifactMetrics compare_scalar(const cv::Mat& frame) {
    std::vector<std::uint8_t> output(frame.total() + 2, 0xA7);
    auto* gray = output.data() + 1;
    const auto measured = rt::ArtifactDetector::analyze(frame, gray);
    require(output.front() == 0xA7 && output.back() == 0xA7, "artifact gray output exceeded bounds");
    int glare = 0;
    for (int y = 0; y < frame.rows; ++y) {
        const auto* row = frame.ptr<cv::Vec3b>(y);
        for (int x = 0; x < frame.cols; ++x) {
            const int b = row[x][0], g = row[x][1], r = row[x][2];
            const int high = std::max({b, g, r});
            glare += high >= 240 && 4 * (high - std::min({b, g, r})) <= high;
            require(gray[y * frame.cols + x] == ((29 * b + 150 * g + 77 * r + 128) >> 8),
                    "artifact luma differs from scalar BGR conversion");
        }
    }
    double sum = 0, squares = 0;
    for (int y = 1; y < frame.rows - 1; ++y) {
        for (int x = 1; x < frame.cols - 1; ++x) {
            const auto* p = gray + y * frame.cols + x;
            const int lap = p[-1] + p[1] + p[-frame.cols] + p[frame.cols] - 4 * p[0];
            sum += lap;
            squares += lap * lap;
        }
    }
    const double n = (frame.rows - 2) * (frame.cols - 2);
    const double mean = sum / n;
    require(std::abs(measured.sharpness_score - (squares / n - mean * mean)) < 1e-8 &&
            std::abs(measured.glare_ratio - glare / static_cast<double>(frame.total())) < 1e-12,
            "artifact metrics differ from scalar glare count or Laplacian variance");
    std::vector<std::uint8_t> fused_output(frame.total() + 2, 0x5C);
    cv::Mat half;
    const auto fused = rt::FrameFrontEndFuser::analyze(frame, fused_output.data() + 1, half);
    require(fused_output.front() == 0x5C && fused_output.back() == 0x5C &&
            std::equal(output.begin() + 1, output.end() - 1, fused_output.begin() + 1),
            "fused gray differs from scalar or exceeded bounds");
    require(fused.sharpness_score == measured.sharpness_score && fused.glare_ratio == measured.glare_ratio &&
            fused.artifact_flagged == measured.artifact_flagged && fused.confidence_scale == measured.confidence_scale &&
            fused.blur_dominant == measured.blur_dominant,
            "fused artifact metrics differ from scalar glare or Laplacian variance");
    const cv::Size half_size(cvRound(frame.cols / 2.0), cvRound(frame.rows / 2.0));
    require(half.size() == half_size, "fused half-plane size differs from the 0.5x tracker domain");
    for (int y = 0; y < half_size.height; ++y) {
        for (int x = 0; x < half_size.width; ++x) {
            const int rows = std::min(2, frame.rows - 2 * y), cols = std::min(2, frame.cols - 2 * x);
            int total = 0;
            for (int i = 0; i < rows; ++i)
                for (int j = 0; j < cols; ++j) total += gray[(2 * y + i) * frame.cols + 2 * x + j];
            const int count = rows * cols;
            const int expected = count == 4 ? (total + 2) / 4 : cvRound(static_cast<double>(total) / count);
            require(half.at<std::uint8_t>(y, x) == expected, "fused 2x2 gray differs from scalar average");
        }
    }
    cv::Mat resized;
    cv::resize(cv::Mat(frame.size(), CV_8UC1, gray), resized, {}, 0.5, 0.5, cv::INTER_AREA);
    require(cv::norm(resized, half, cv::NORM_INF) == 0, "fused half-plane differs from independent tracker resize");
    const auto rolling = rt::ArtifactDetector::analyze(frame);
    require(rolling.sharpness_score == measured.sharpness_score && rolling.glare_ratio == measured.glare_ratio &&
            rolling.artifact_flagged == measured.artifact_flagged && rolling.confidence_scale == measured.confidence_scale,
            "rolling artifact detector disagrees with full tracker output");
    return measured;
}

void test_artifacts(int width, int height) {
    // Offset the ROI by one BGR pixel. The surrounding white pixels must not
    // enter the numerator or influence grayscale at either edge of a row.
    cv::Mat padded(height, width + 6, CV_8UC3, cv::Scalar::all(255));
    auto frame = padded.colRange(1, width + 1);
    cv::RNG random(42);
    random.fill(frame, cv::RNG::UNIFORM, 0, 225);
    frame.at<cv::Vec3b>(0, 0) = {240, 180, 180}; // Brightness and saturation cutoffs, inclusive.
    frame.at<cv::Vec3b>(0, 1) = {240, 179, 180};
    frame.at<cv::Vec3b>(0, 2) = {239, 239, 239};
    frame.at<cv::Vec3b>(height - 1, width - 1) = {255, 192, 192};
    const auto clear = compare_scalar(frame);
    require(!clear.artifact_flagged && clear.confidence_scale == 1 &&
            clear.glare_ratio == 2.0 / static_cast<double>(frame.total()),
            "clear texture or isolated highlights suppressed");

    frame.colRange(0, width / 4).setTo(cv::Scalar::all(255));
    frame.colRange(width / 2, width).setTo(cv::Scalar(0, 0, 255));
    const auto moderate = compare_scalar(frame);
    require(moderate.artifact_flagged && !moderate.blur_dominant && moderate.glare_ratio < 0.26 && moderate.confidence_scale < 1,
            "glare must attenuate confidence without counting saturated red");
    frame.colRange(0, (width + 1) / 2).setTo(cv::Scalar::all(255));
    const auto severe = compare_scalar(frame);
    require(severe.artifact_flagged && severe.confidence_scale > 0 &&
            severe.confidence_scale < moderate.confidence_scale, "stronger glare must attenuate more");

    // Integrate one full stripe period along the simulated direction of motion.
    for (int x = 0; x < width; x += 8)
        frame.colRange(x, std::min(width, x + 8)).setTo(cv::Scalar::all((x & 8) ? 200 : 40));
    const auto stripes = compare_scalar(frame);
    cv::blur(frame, frame, cv::Size(16, 1), cv::Point(-1, -1), cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
    const auto blur = compare_scalar(frame);
    require(!stripes.artifact_flagged && blur.sharpness_score < stripes.sharpness_score &&
            blur.glare_ratio == 0 && blur.artifact_flagged && blur.blur_dominant && blur.confidence_scale < 1,
            "motion-smoothed texture must attenuate confidence independently of glare");
}

void test_reused_tracker() {
    cv::Mat base(241, 321, CV_8UC1);
    cv::RNG random(123);
    random.fill(base, cv::RNG::UNIFORM, 40, 220);
    cv::GaussianBlur(base, base, {7, 7}, 1.6);
    rt::TrackerOptions options;
    options.min_hits = 1;
    rt::OpticalFlowTracker reference(base.cols, base.rows, options), fused(base.cols, base.rows, options);
    rt::DetectionSchedule original_schedule, fused_schedule;
    cv::Mat half, full(base.size(), CV_8UC1);
    const std::uint8_t* previous_plane = nullptr;
    bool saw_skip = false, saw_flow = false;
    for (int i = 0; i < 8; ++i) {
        cv::Mat shifted, bgr;
        cv::warpAffine(base, shifted, cv::Matx23d(1, 0, 3 * i, 0, 1, i), base.size(),
                       cv::INTER_LINEAR, cv::BORDER_REFLECT);
        cv::cvtColor(shifted, bgr, cv::COLOR_GRAY2BGR);
        const auto quality = rt::FrameFrontEndFuser::analyze(bgr, full.data, half);
        const auto* submitted = half.data;
        const bool skip = original_schedule.skip(0, reference, shifted, i);
        require(fused_schedule.skip(0, fused, full, i, &half) == skip &&
                original_schedule.aborted() == fused_schedule.aborted(), "reused plane changed the inference schedule");
        const float dx = 3.0f * i, dy = static_cast<float>(i);
        const auto detections = skip ? std::vector<rt::TrackDetection>{} :
            std::vector<rt::TrackDetection>{{{102 + dx, 83 + dy, 157 + dx, 128 + dy}, 0.92f}};
        const auto a = reference.update(detections, i, shifted, quality.sharpness_score, 0, i / 25.0, {}, bgr, skip);
        const auto b = fused.update(detections, i, full, quality.sharpness_score, 0, i / 25.0, {}, bgr, skip, &half);
        require(b.gray_plane_reused && !a.gray_plane_reused && half.data == previous_plane,
                "tracker must exchange the current plane for the previous allocation");
        require(a.primary_track_id == b.primary_track_id && a.tracks.size() == 1 && b.tracks.size() == 1 &&
                a.cam_dx == b.cam_dx && a.cam_dy == b.cam_dy && a.flow_vectors.size() == b.flow_vectors.size(),
                "reused plane changed camera motion or lost the confirmed target");
        const auto& aa = a.tracks.front();
        const auto& bb = b.tracks.front();
        require(aa.box.x1 == bb.box.x1 && aa.box.y1 == bb.box.y1 && aa.box.x2 == bb.box.x2 &&
                aa.box.y2 == bb.box.y2 && aa.observed == bb.observed, "reused plane changed the track box");
        previous_plane = submitted;
        saw_skip |= skip;
        saw_flow |= !b.flow_vectors.empty();
    }
    require(saw_skip && saw_flow, "tracker control did not exercise optical flow and coasting");
}

void test_clear_frame_eqi() {
    rt::QualityScorer scorer;
    rt::TrackerFrame tracked;
    const RtRefinement mask{};
    scorer.observe_frame(tracked, mask, 0, 0, 1);
    tracked.frame_index = 1;
    const auto clean = scorer.observe_frame(tracked, mask, 0, 1000000, 1);
    tracked.frame_index = 2;
    tracked.quadrant_coverage.fill(100);
    const auto flagged = scorer.observe_frame(tracked, mask, 0, 2000000, 1, true);
    require(clean.clear_frame_ratio == 1 && flagged.clear_frame_ratio == 2.0 / 3 &&
            flagged.score < clean.score && flagged.coverage_score == 0 && flagged.effective_seconds == 1,
            "artifact must lower EQI without earning coverage or time");
    scorer.observe_frame(tracked, mask, 0, 2000000, 1);
    require(scorer.score().clear_frame_ratio == flagged.clear_frame_ratio && scorer.score().coverage_score == 0,
            "duplicate frame cannot repair a flagged observation");
    tracked.frame_index = 3;
    const auto resumed = scorer.observe_frame(tracked, mask, 0, 3000000, 1);
    require(resumed.clear_frame_ratio == 0.75 && resumed.effective_seconds == 1,
            "clear frame after an artifact cannot credit the obscured interval");
    scorer.reset();
    rt::QualityObservation observation;
    observation.frame_index = 0;
    observation.pts_us = 0;
    observation.degraded = true;
    require(scorer.observe(observation).clear_frame_ratio == 0,
            "degraded frame after reset cannot earn clear frame credit");
}
}  // namespace

void test_av16_vision() {
    test_artifacts(560, 480);
    test_artifacts(561, 481);
    const auto flat = compare_scalar(cv::Mat(3, 3, CV_8UC3, cv::Scalar::all(120)));
    require(flat.artifact_flagged && flat.sharpness_score == 0 && .90f * flat.confidence_scale >= .45f &&
            .80f * flat.confidence_scale < .45f, "severe blur must not make strong association impossible");
    test_clear_frame_eqi();
}

void test_av17_frontend() {
    for (const auto size : {cv::Size(3, 3), cv::Size(32, 4), cv::Size(563, 483), cv::Size(8256, 5)}) {
        cv::Mat frame(size, CV_8UC3);
        cv::RNG random(17);
        random.fill(frame, cv::RNG::UNIFORM, 0, 256);
        compare_scalar(frame);
    }
    test_reused_tracker();
}
