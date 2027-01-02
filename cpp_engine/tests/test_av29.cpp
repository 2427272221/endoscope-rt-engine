#include "clinical_interop.hpp"
#include "instrument_guard.hpp"

#include <opencv2/imgproc.hpp>
#include <cmath>
#include <stdexcept>

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

rt::TrackerFrame lock_frame() {
    rt::TrackerFrame f;
    f.primary_track_id = 7;
    f.primary_track_measured = true;
    rt::TrackInfo track;
    track.id = 7;
    track.box = {140, 100, 180, 140};
    track.observed = true;
    track.state = rt::TrackState::Confirmed;
    f.tracks.push_back(track);
    return f;
}

RtRefinement contour() {
    RtRefinement m{};
    m.mask_track_id = 7;
    m.contour_count = 4;
    m.contour_x[0] = m.contour_x[3] = 140.f / 320;
    m.contour_x[1] = m.contour_x[2] = 180.f / 320;
    m.contour_y[0] = m.contour_y[1] = 100.f / 240;
    m.contour_y[2] = m.contour_y[3] = 140.f / 240;
    return m;
}
}

void test_av29_highlight() {
    auto f = lock_frame();
    rt::InstrumentGuard guard;
    cv::Mat image(240, 320, CV_8UC3, cv::Scalar(72, 100, 185));
    check(!guard.detect(image, f).tool_present, "plain mucosa");
    const cv::Scalar silver(236, 240, 245);
    cv::circle(image, {70, 175}, 9, silver, -1);
    cv::line(image, {95, 100}, {185, 100}, silver, 3);
    cv::line(image, {0, 10}, {68, 10}, silver, 4);
    check(!guard.detect(image, f).tool_present, "glare, central stripe and outside FOV");
    image.setTo(cv::Scalar(70, 90, 160));
    for (int x = 30; x <= 205; ++x) {
        const float d = (x - 120) / 85.f;
        cv::circle(image, {x, cvRound(95 + 12 * d * d)}, 1, silver, -1);
    }
    check(!guard.detect(image, f).tool_present, "curved highlight band");
    for (const auto start : {cv::Point(0,120), cv::Point(160,239), cv::Point(319,0), cv::Point(0,0)}) {
        image.setTo(cv::Scalar(70, 90, 160));
        cv::line(image, start, {160,120}, {130,140,150}, 12);
        cv::line(image, start, {160,120}, silver, 4);
        const auto t = guard.detect(image, f);
        check(t.tool_present && t.tool_interaction_active && std::hypot(t.tool_tip_x * 320 - 160,
              t.tool_tip_y * 240 - 120) <= 4, "shaft tip and lock");
    }
    image.setTo(cv::Scalar(70, 90, 160));
    cv::line(image, {0,120}, {100,120}, silver, 3);
    const auto far = guard.detect(image, f);
    check(far.tool_present && !far.tool_interaction_active, "distant tool");
    cv::line(image, {100,120}, {210,120}, silver, 3);
    check(guard.detect(image, f).tool_interaction_active, "shaft crosses lesion with tip outside");
    check(!guard.detect(image, {}).tool_interaction_active, "no lock");
}

void test_av29_freeze_phase() {
    rt::InstrumentGuard guard;
    rt::WorkflowPhaseEngine workflow;
    auto f = lock_frame();
    const auto mask = contour();
    cv::Mat image(240, 320, CV_8UC3, cv::Scalar(64, 74, 172));
    rt::PhysicalMorphology m{3, 7, .22, true};
    rt::VesselnessStats v{.31, .7};
    auto tool = guard.detect(image, f);
    guard.apply(tool, f, mask, image.size(), {}, m, v);
    cv::line(image, {0,120}, {139,120}, {244,245,246}, 4);
    rt::WorkflowStats phase;
    for (int i = 0; i < 4; ++i) {
        f.frame_index = i;
        if (i == 2) f.tracks[0].box.y2 = 106;
        tool = guard.detect(image, f);
        m = {5, 1, .97, true};
        v = {.87, .4};
        guard.apply(tool, f, mask, image.size(), {}, m, v);
        check(tool.tool_interaction_active && m.lesion_area_mm2 == 7 && m.lesion_irregularity_index == .22 &&
              v.vascular_density_index == .31, "frozen baseline");
        phase = workflow.observe(f, {}, v.vascular_density_index, tool.tool_present, false, 40000LL*i, 25);
    }
    check(phase.phase == rt::WorkflowPhase::INTERVENTION, "workflow did not follow detected tool");
    rt::InstrumentStats clear;
    m = {2, 4, .09, true};
    v = {.12, .7};
    guard.apply(clear, f, mask, image.size(), {}, m, v);
    guard.apply(tool, f, mask, image.size(), {}, m, v);
    check(m.lesion_area_mm2 == 4 && v.vascular_density_index == .12, "release and re-entry");
    f.tracks[0].box.y2 = 140;
    f.primary_track_id = f.tracks[0].id = 8;
    tool = guard.detect(image, f);
    guard.apply(tool, f, mask, image.size(), {}, m, v);
    check(!m.calibrated && !v.valid(), "new lock inherited baseline");
}

void test_av29_distance() {
    const rt::CameraIntrinsics camera{300, 150, 160, 120, 0, 0, 30};
    rt::InstrumentGuard guard;
    auto f = lock_frame();
    auto mask = contour();
    rt::PhysicalMorphology m;
    rt::VesselnessStats v;
    auto measure = [&](float x, float y, const rt::CameraIntrinsics& k) {
        rt::InstrumentStats tool{true, true, x / 320, y / 240};
        guard.apply(tool, f, mask, {320,240}, k, m, v);
        return tool.tool_lesion_distance_mm;
    };
    check(std::abs(measure(125,120,camera) - 1.5) < 1e-5, "nearest segment on closing edge");
    check(measure(140,120,camera) < 1e-6 && measure(140,120,camera) >= 0, "zero distance is valid");
    check(std::abs(measure(160,120,camera) - 2) < 1e-5, "inside distance, anisotropic intrinsics");
    check(measure(160,120,{}) == -1, "uncalibrated");
    mask.mask_track_id = 9;
    check(measure(160,120,camera) == -1, "foreign contour");
    mask = contour();
    mask.contour_count = 2;
    check(measure(160,120,camera) == -1, "degenerate contour");
}

void test_av29_reports() {
    rt::ClinicalReport r;
    r.frame_index = 42;
    r.instrument = rt::InstrumentStats{true, true, .2f, .4f, 0.};
    auto raw = rt::encode_dicom_sr(r);
    const auto sr = std::string(raw.begin(), raw.end()), bundle = rt::encode_fhir_bundle(r);
    for (const auto code : {"TOOL-PRESENT", "TOOL-DIST", "TOOL-FROZEN", "TOOL-X", "TOOL-Y", "Morphology frozen."})
        check(sr.find(code) != std::string::npos && bundle.find(code) != std::string::npos, "instrument reports");
    r.instrument = rt::InstrumentStats{};
    raw = rt::encode_dicom_sr(r);
    const std::string missing(raw.begin(), raw.end());
    check(missing.find("TOOL-DIST") == std::string::npos && missing.find("Tool absent.") != std::string::npos,
          "missing SR measurement");
}
