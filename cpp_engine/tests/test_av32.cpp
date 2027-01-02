#include "boundary_uncertainty.hpp"
#include "tracker.hpp"

#include <opencv2/imgproc.hpp>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace {
using Estimator = rt::BoundaryUncertaintyEstimator;
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
struct Lesion {
    cv::Mat sharp{180, 220, CV_8UC3, cv::Scalar(58, 65, 82)};
    cv::Mat soft;
    RtRefinement mask{};
    rt::PhysicalMorphology physical{8., 50., .1, true};

    Lesion() {
        cv::circle(sharp, {110, 90}, 40, {98, 142, 201}, -1);
        cv::GaussianBlur(sharp, soft, {}, 5);
        soft.convertTo(soft, -1, .32, 50);
        mask.mask_track_id = 7;
        mask.contour_count = RT_MAX_CONTOUR_POINTS;
        for (int i = 0; i < mask.contour_count; ++i) {
            const double t = 2 * std::numbers::pi * i / mask.contour_count;
            mask.contour_x[i] = static_cast<float>((110 + 40 * std::cos(t)) / sharp.cols);
            mask.contour_y[i] = static_cast<float>((90 + 40 * std::sin(t)) / sharp.rows);
        }
    }
};

double jitter(float score) {
    rt::KalmanFilter2D filter(110, 90);
    double sum = 0, squares = 0;
    for (int i = 0; i < 220; ++i) {
        filter.predict();
        const double x = 110 + (i % 2 ? 3. : -3.) + std::sin(2.3 * i);
        check(filter.update(x, 90, rt::KalmanFilter2D::observation_variance(9, score)), "Kalman correction");
        if (i < 20) continue;
        const double residual = filter.state()[0] - 110;
        sum += residual;
        squares += residual * residual;
    }
    return std::sqrt(squares / 200 - std::pow(sum / 200, 2));
}
} // namespace

void test_av32_bands() {
    Lesion l;
    const auto a = Estimator::measure(l.sharp, l.mask, l.physical);
    const auto b = Estimator::measure(l.soft, l.mask, l.physical);
    check(a.boundary_uncertainty_score >= 0 && a.boundary_uncertainty_score < .2f, "sharp band");
    check(b.boundary_uncertainty_score > a.boundary_uncertainty_score + .45f &&
          b.boundary_uncertainty_score <= 1 && b.contour_uncertainty_mm > 2 * a.contour_uncertainty_mm,
          "blur response");
    cv::circle(l.sharp, {110, 90}, 40, {250, 250, 250}, -1);
    check(Estimator::measure(l.sharp, l.mask, {}).boundary_uncertainty_score > .5f, "residual glare");
    const auto no_scale = Estimator::measure(l.soft, l.mask, {});
    check(no_scale.boundary_uncertainty_score >= 0 && no_scale.contour_uncertainty_mm == -1 &&
          no_scale.size_risk_tier == 0, "scale missing");
    l.mask.contour_x[0] = std::numeric_limits<float>::quiet_NaN();
    check(Estimator::measure(l.sharp, l.mask, {}).boundary_uncertainty_score == -1, "invalid contour");
    l.mask.contour_count = RT_MAX_CONTOUR_POINTS + 1;
    check(Estimator::measure(l.sharp, l.mask, {}).boundary_uncertainty_score == -1, "oversized contour");
}

void test_av32_noise() {
    Lesion l;
    const float u = Estimator::measure(l.soft, l.mask, l.physical).boundary_uncertainty_score;
    check(rt::KalmanFilter2D::observation_variance(9, .1) == 9 &&
          rt::KalmanFilter2D::observation_variance(9, -1) == 9 &&
          rt::KalmanFilter2D::observation_variance(9, 1) == 144, "bounded variance");
    check(jitter(u) < .7 * jitter(-1), "adaptive center deviation");
}

void test_av32_tiers() {
    check(Estimator::tier(0, .1) == 0 && Estimator::tier(6, -1) == 0, "unavailable");
    check(Estimator::tier(4, .1) == 1 && Estimator::tier(4.99, .1) == 1, "diminutive");
    check(Estimator::tier(5, .2) == 2 && Estimator::tier(7, .2) == 2 && Estimator::tier(9.99, .2) == 2, "small");
    check(Estimator::tier(10, .2) == 3 && Estimator::tier(12, .1) == 3, "large");
}

void test_av32_freeze() {
    Lesion l;
    Estimator estimator;
    rt::TrackerFrame frame;
    rt::InstrumentStats tool;
    auto s = estimator.update(l.sharp, frame, l.mask, l.physical, tool);
    check(s.boundary_uncertainty_score == -1 && s.contour_uncertainty_mm == -1 && !s.size_risk_tier, "no target");
    frame.primary_track_id = 7;
    frame.primary_track_measured = true;
    const auto clear = estimator.update(l.sharp, frame, l.mask, l.physical, tool);
    check(clear.size_risk_tier == 2 && clear.contour_uncertainty_mm > 0, "stable baseline");
    frame.primary_low_conf = true;
    l.physical.lesion_diameter_mm = 13;
    estimator.update(l.soft, frame, l.mask, l.physical, tool);
    tool.tool_interaction_active = true;
    frame.primary_track_measured = false;
    s = estimator.update(l.soft, frame, {}, {}, tool);
    check(s.boundary_uncertainty_score == clear.boundary_uncertainty_score &&
          s.contour_uncertainty_mm == clear.contour_uncertainty_mm && s.size_risk_tier == 2, "occlusion freeze");
    frame.primary_track_id = 8;
    check(estimator.update(l.soft, frame, l.mask, l.physical, tool).size_risk_tier == 0, "cross-track leak");
    tool.tool_interaction_active = false;
    frame.primary_track_measured = true;
    check(estimator.update(l.soft, frame, l.mask, l.physical, tool).boundary_uncertainty_score == -1, "unpaired mask");
}
