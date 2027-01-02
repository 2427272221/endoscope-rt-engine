#include "clinical_interop.hpp"
#include "lumen_mosaic.hpp"

#include <opencv2/imgproc.hpp>
#include <bit>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace {
void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

cv::Mat wall() {
    cv::Mat image(180, 240, CV_8UC3);
    cv::RNG rng(30);
    rng.fill(image, cv::RNG::UNIFORM, 68, 172);
    return image;
}

struct Replay {
    rt::LumenMosaicMapper mapper;
    rt::TrackerFrame frame;
    rt::SweepStats sweep;
    rt::WorkflowStats phase;

    rt::LumenStats next(const cv::Mat& bgr, bool mt = true, bool bypass = false) {
        ++frame.frame_index;
        return mapper.observe(bgr, frame, sweep, phase, {}, {}, {}, bypass, mt);
    }
};

RtRefinement square() {
    RtRefinement mask{};
    mask.contour_count = 4;
    mask.mask_track_id = 7;
    for (int i = 0; i < 4; ++i) {
        mask.contour_x[i] = i == 0 || i == 3 ? .25f : .75f;
        mask.contour_y[i] = i < 2 ? .25f : .75f;
    }
    return mask;
}
} // namespace

void test_av30_exposure() {
    Replay r;
    auto image = wall();
    for (const int value : {0, 15, 128, 245, 255})
        check(!r.next(cv::Mat(image.size(), image.type(), cv::Scalar::all(value))).lumen_keyframes_count, "clipped/flat");
    cv::Mat soft;
    cv::GaussianBlur(image, soft, {31, 31}, 8);
    check(!r.next(soft).lumen_keyframes_count, "heavy blur");
    r.phase.phase = rt::WorkflowPhase::MUCOSAL_WASH;
    check(!r.next(image).lumen_keyframes_count, "wash");
    r.phase = {};
    check(!r.next(image, true, true).lumen_keyframes_count, "bypass");
    cv::circle(image, {120, 90}, 94, cv::Scalar::all(255), 6);
    image.colRange(120, 240).setTo(cv::Scalar::all(255));
    const auto initial = r.next(image);
    check(initial.lumen_keyframes_count == 1 && initial.lumen_grid[0] == (((1ULL << 18) - 1) << 9),
          "polar exposure sectors or circular FOV");
    r.sweep.sweep_depth_mm = 3;
    image.setTo(cv::Scalar::all(255));
    const auto filtered = r.next(image);
    check(filtered.lumen_keyframes_count == 1 && filtered.lumen_grid == initial.lumen_grid, "glare changed grid");
    Replay control;
    check(std::popcount(control.next(image, false).lumen_grid[0]) == 36, "Mt control");
}

void test_av30_sparse() {
    Replay r;
    auto image = wall();
    const auto first = r.next(image);
    check(first.lumen_keyframes_count == 1 && std::popcount(first.lumen_grid[0]) == 36, "bootstrap");
    for (int i = 0; i < 50; ++i) check(r.next(image).lumen_keyframes_count == 1, "stationary frame");
    r.sweep.sweep_arc_length_px = 8.9;
    check(r.next(image).lumen_keyframes_count == 1, "substep flow");
    r.sweep.sweep_arc_length_px = 9;
    const auto shifted = r.next(image);
    check(shifted.lumen_keyframes_count == 2 && shifted.lumen_grid == first.lumen_grid, "repeat view counted twice");
    r.sweep.sweep_depth_mm = 3;
    --r.frame.frame_index;
    check(r.next(image).lumen_keyframes_count == 2, "replayed frame");
    check(r.next(image).lumen_keyframes_count == 3, "depth-only step");
    r.mapper.reset();
    r.sweep = {};
    check(r.next(image).lumen_grid == first.lumen_grid, "case reset");
}

void test_av30_roll() {
    Replay r;
    auto image = wall();
    image.rowRange(0, 90).setTo(cv::Scalar::all(0));
    r.frame.coherent_flow = true;
    float previous = 0;
    for (int i = 0; i < 48; ++i) {
        r.frame.cam_dtheta = i ? std::numbers::pi_v<float> : 0;
        r.sweep.sweep_depth_mm = (i / 2) * rt::LumenMosaicMapper::depth_step;
        r.sweep.sweep_arc_length_px = 10. * i;
        const auto s = r.next(image);
        check(s.lumen_coverage_pct > previous && std::abs(s.lumen_coverage_pct - (i + 1) * 100. / 48) < .001,
              "roll registration and cumulative depth coverage");
        previous = s.lumen_coverage_pct;
    }
    r.sweep.sweep_depth_mm = 300;
    check(previous == 100 && r.next(image).lumen_coverage_pct == 100, "bounded coverage");
}

void test_av30_grade() {
    rt::ResearchPhenotyper model;
    rt::TrackerFrame frame;
    frame.primary_track_id = 7;
    frame.primary_track_measured = true;
    cv::Mat image(120, 120, CV_8UC3, cv::Scalar::all(100));
    auto mask = square();
    auto sample = [&](double vdi, bool frozen = false) {
        return model.grade(image, frame, mask, {vdi}, {frozen, frozen});
    };
    const auto flat = sample(.05);
    check(flat.paris_class_code == 2 && flat.nice_class_code == 1, "low contrast");
    image(cv::Rect(30,30,61,61)).setTo(cv::Scalar(140,140,140));
    const auto raised = sample(.25);
    check(raised.paris_class_code == 1 && raised.nice_class_code == 2, "raised contrast");
    image(cv::Rect(30,30,61,61)).setTo(cv::Scalar(65,90,175));
    check(sample(.25,true).nice_class_code == 2 && sample(-1,true).paris_class_code == 1, "interaction freeze");
    check(sample(.25).nice_class_code == 3 && sample(0).nice_class_code == 2, "chroma and VDI");
    mask = {};
    check(!sample(.3).paris_class_code && !sample(.3).nice_class_code, "no contour");
    frame.primary_track_id = 8;
    check(!sample(.3,true).nice_class_code, "stale freeze across track change");
    mask = square();
    check(!sample(.3).paris_class_code, "foreign contour");
    frame.primary_track_id = 7;
    frame.primary_low_conf = true;
    check(!sample(.3).nice_class_code, "weak detection");
    frame.primary_low_conf = false;
    check(!sample(-1).nice_class_code, "absent VDI");
    mask.contour_x[1] = std::numeric_limits<float>::quiet_NaN();
    check(!sample(.3).paris_class_code, "invalid contour");
}

void test_av30_exports() {
    rt::ClinicalReport report;
    report.frame_index = 12;
    report.lumen.emplace();
    auto sr = rt::encode_dicom_sr(report);
    check(std::string(sr.begin(), sr.end()).find("NO-PHENOTYPE") != std::string::npos, "missing SR qualifier");
    report.lumen->phenotype = {2, 3};
    sr = rt::encode_dicom_sr(report);
    const std::string text(sr.begin(), sr.end()), bundle = rt::encode_fhir_bundle(report);
    check(text.find("NO-PHENOTYPE") == std::string::npos, "stale SR qualifier");
    for (const auto key : {"LUMEN-COVERAGE", "LUMEN-KEYFRAMES", "PARIS-CLASS", "NICE-CLASS"})
        check(text.find(key) != std::string::npos && bundle.find(key) != std::string::npos, "P37 measurement");
}
