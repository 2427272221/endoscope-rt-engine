#include "lumen_optics.hpp"
#include "optical_flow_tracker.hpp"
#include "quality_scorer.hpp"

#include <opencv2/imgproc.hpp>
#include <cmath>
#include <stdexcept>

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

cv::Mat offset_lumen(int x, int y) {
    cv::Mat bgr(240, 320, CV_8UC3, cv::Scalar::all(155));
    cv::circle(bgr, {x, y}, 43, cv::Scalar::all(115), 4);
    cv::circle(bgr, {x, y}, 30, cv::Scalar::all(22), -1);
    cv::rectangle(bgr, {0, 0, 20, 240}, cv::Scalar::all(0), -1);
    return bgr;
}
} // namespace

void test_av27_lumen() {
    rt::LumenOpticsEstimator estimator;
    auto image = offset_lumen(222, 86);
    auto s = estimator.process(image, true, 0.7f);
    check(s.lumen_confidence >= estimator.confidence_threshold && s.optics_comp_ms > 0 &&
          std::abs(s.lumen_center_x - 222.0 / 320) < 0.03 &&
          std::abs(s.lumen_center_y - 86.0 / 240) < 0.03, "off-axis dark lumen");
    image = offset_lumen(246, 92);
    const auto moved = estimator.process(image, true, 0.7f);
    check(moved.lumen_center_x > s.lumen_center_x && moved.lumen_center_x < 0.77f, "filtered motion");
    for (int i = 0; i < 16; ++i) {
        image.setTo(cv::Scalar::all(92));
        s = estimator.process(image, true, 0.7f);
        check(s.lumen_confidence < estimator.confidence_threshold, "flat frame confidence");
        if (!i) check(s.lumen_center_x > 0.5f && s.lumen_center_x < moved.lumen_center_x, "smooth fallback");
    }
    check(s.lumen_center_x == 0.5f && s.lumen_center_y == 0.5f, "center fallback");
}

void test_av27_gain() {
    rt::LumenOpticsEstimator estimator;
    cv::Mat padded(242, 330, CV_8UC3, cv::Scalar::all(255));
    cv::Mat image = padded(cv::Rect(2, 1, 320, 240));
    for (int y = 0; y < image.rows; ++y) {
        for (int x = 0; x < image.cols; ++x) {
            const double r2 = ((x - 160) * (x - 160) + (y - 120) * (y - 120)) / 40000.0;
            image.at<cv::Vec3b>(y, x) = cv::Vec3b::all(cv::saturate_cast<uchar>(210 * std::exp(-0.95 * r2)));
        }
    }
    const auto original = image.clone();
    const auto ratio = [&] { return image.at<cv::Vec3b>(0, 0)[0] /
                                   static_cast<double>(image.at<cv::Vec3b>(120, 160)[0]); };
    const auto before = ratio();
    check(estimator.process(image, false, 1).optics_comp_ms == 0 &&
          cv::norm(image, original, cv::NORM_INF) == 0, "disabled identity");
    estimator.process(image, true, 0);
    check(cv::norm(image, original, cv::NORM_INF) == 0, "zero strength identity");
    image.at<cv::Vec3b>(0, 319) = cv::Vec3b::all(250);
    estimator.process(image, true, 1);
    check(ratio() > 0.94 && ratio() > before * 2 && image.at<cv::Vec3b>(120, 160)[0] < 210,
          "radial falloff compensation");
    check(image.at<cv::Vec3b>(0, 319)[0] == 255 && padded.at<cv::Vec3b>(0, 0)[0] == 255,
          "saturated gain and row pitch");
}

void test_av27_mask() {
    rt::LumenOpticsEstimator estimator;
    auto image = offset_lumen(256, 120);
    const auto s = estimator.process(image, true, 0);
    cv::Mat source(240, 320, CV_8UC1, cv::Scalar::all(120));
    auto patch = source(cv::Rect(175, 83, 65, 74));
    cv::RNG rng(478);
    rng.fill(patch, cv::RNG::UNIFORM, 35, 210);
    auto observe = [&](bool enabled) {
        rt::OpticalFlowTracker tracker(320, 240);
        rt::QualityScorer scorer;
        tracker.set_lumen_center(enabled, s.lumen_center_x, s.lumen_center_y);
        for (int i = 0; i < 40; ++i) {
            cv::Mat frame;
            cv::warpAffine(source, frame, cv::Matx23d(1, 0, 4 * (i % 2), 0, 1, 0), source.size());
            const auto tracked = tracker.update({}, i, frame, 500, 0, i / 25.0);
            scorer.observe_frame(tracked, {}, 0, i * 40000, 25, false);
        }
        return scorer.score().sweep.uncovered_quadrant_mask;
    };
    check((observe(false) & 12u) == 4u && (observe(true) & 12u) == 8u,
          "moving patch changes from right to left of the lumen anchor");
}
