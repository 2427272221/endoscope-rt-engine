#include "artifact_detector.hpp"
#include "optical_flow_tracker.hpp"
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
    require(moderate.artifact_flagged && moderate.glare_ratio < 0.26 && moderate.confidence_scale < 1,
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
            blur.glare_ratio == 0 && blur.artifact_flagged && blur.confidence_scale < 1,
            "motion-smoothed texture must attenuate confidence independently of glare");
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
