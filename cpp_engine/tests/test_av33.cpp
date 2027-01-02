#include "lumen_odometry.hpp"
#include "optical_flow_tracker.hpp"
#include <cmath>
#include <stdexcept>

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
}

void test_av33_photometry() {
    cv::Mat dark(160, 160, CV_8U);
    cv::RNG rng(3340);
    rng.fill(dark, cv::RNG::UNIFORM, 26, 111);
    cv::Mat bright, corrected;
    dark.convertTo(bright, CV_8U, 2);
    bright.rowRange(0, 12).setTo(255);
    const cv::Rect2f bounds(0, 0, 160, 160);
    using Odom = rt::LumenConstrainedOdometry;
    check(Odom::calibrate(dark, bright, bounds, corrected) == .5f, "bright step");
    check(Odom::calibrate(bright, dark, bounds, corrected) == 2.f, "dark step");
    check(Odom::calibrate(dark, cv::Mat::zeros(160, 160, CV_8U), bounds, corrected) == 1.f, "dark fallback");
    rt::OpticalFlowTracker tracker(160, 160);
    for (int i = 0; i < 10; ++i) {
        const auto frame = tracker.update({}, i, i % 2 ? bright : dark, 100, 0, i / 25.);
        const float expected = !i ? 1.f : (i % 2 ? .5f : 2.f);
        check(std::abs(frame.odom_lcc_gain - expected) < .04f, "raw history across brightness steps");
        check(std::abs(frame.cam_scale - 1.f) < .02f, "brightness induced zoom");
    }
    check(tracker.update({}, 12, dark, 100, 0, .48).odom_lcc_gain == 1.f, "gap must not calibrate");
}

void test_av33_drift() {
    rt::LumenConstrainedOdometry raw, constrained, mirror;
    rt::LumenOptics optics;
    optics.enabled = true;
    optics.lumen_confidence = .9f;
    for (int i = 0; i < 10000; ++i) {
        optics.lumen_center_x = .75f;
        raw.advance(.2f, .04f, optics, false);
        constrained.advance(.2f, .04f, optics, true);
        optics.lumen_center_x = .25f;
        mirror.advance(.2f, .04f, optics, true);
        check(constrained.stats().odom_radial_offset_mm <= 12.001f, "escaped nominal radius");
    }
    check(raw.stats().odom_radial_offset_mm > 2000 && raw.stats().odom_damped_steps == 0, "raw control");
    check(constrained.stats().odom_radial_offset_mm < raw.stats().odom_radial_offset_mm * .01f &&
          constrained.stats().odom_damped_steps > 9900, "drift suppression");
    check(constrained.stats().x_mm < mirror.stats().x_mm, "P34 center influences spring");
    const auto before = constrained.stats();
    constrained.advance(0, 0, optics, true);
    check(constrained.stats().odom_damped_steps == before.odom_damped_steps, "stationary hold");
    constrained.advance(500, -200, optics, true);
    check(constrained.stats().odom_radial_offset_mm <= 12.001f, "outlier bound");
}
