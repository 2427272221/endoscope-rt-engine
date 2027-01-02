#include "workflow_phase.hpp"
#include "clinical_interop.hpp"
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <stdexcept>

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
using enum rt::WorkflowPhase;
struct Sequence {
    rt::WorkflowPhaseEngine engine;
    rt::TrackerFrame frame{};
    rt::ArtifactMetrics optical{};
    double vdi = -1;
    bool forceps = false;
    rt::WorkflowStats next(bool bypass = false) {
        const auto pts = frame.frame_index * 40'000LL;
        const auto value = engine.observe(frame, optical, vdi, forceps, bypass, pts, 25);
        ++frame.frame_index;
        return value;
    }
};
}

void test_av28_withdrawal() {
    Sequence s;
    s.frame.coherent_flow = true;
    s.frame.cam_scale = .98f;
    check(s.next().phase == ADVANCEMENT && s.next().phase == ADVANCEMENT, "premature withdrawal");
    for (int i = 1; i <= 10; ++i) {
        const auto result = s.next();
        check(result.phase == WITHDRAWAL_INSPECTION &&
              std::abs(result.effective_withdrawal_sec - i * .04) < 1e-9, "withdrawal clock");
    }
    s.frame.cam_scale = 1.04f;
    check(s.next().phase == WITHDRAWAL_INSPECTION, "direction flicker");
    s.frame.cam_scale = .98f;
    s.frame.camera_sweep_px_s = 400;
    s.next();
    s.frame.camera_sweep_px_s = 30;
    s.optical.artifact_flagged = true;
    s.next();
    s.optical.artifact_flagged = false;
    s.frame.coherent_flow = false;
    s.next();
    s.frame.coherent_flow = true;
    s.next(true);
    s.frame.frame_index += 50;
    check(std::abs(s.next().effective_withdrawal_sec - .44) < 1e-9, "unsafe/gap time counted");
    check(std::abs(s.engine.observe(s.frame, s.optical, -1, false, false,
        (s.frame.frame_index - 1) * 40'000LL, 25).effective_withdrawal_sec - .44) < 1e-9, "duplicate PTS");
    s.frame.cam_scale = 1.02f;
    s.next(); s.next();
    check(s.next().phase == ADVANCEMENT, "advancement");
}

void test_av28_special_phases() {
    Sequence s;
    s.frame.primary_track_measured = true;
    s.frame.norm_area_pct = 8;
    s.vdi = .32;
    s.next(); s.next();
    check(s.next().phase == CLOSEUP_VASCULAR, "closeup");
    s.vdi = -1;
    check(s.next().phase == CLOSEUP_VASCULAR, "missing single ROI");
    s.optical.glare_ratio = .45;
    s.optical.artifact_flagged = true;
    s.next(); s.next();
    check(s.next().phase == MUCOSAL_WASH, "wash");
    s.optical.glare_ratio = .12;
    check(s.next().phase == MUCOSAL_WASH, "glare hysteresis");
    s.forceps = true;
    s.next(); s.next();
    check(s.next().phase == INTERVENTION, "instrument");
    s.forceps = false;
    s.optical = {};
    s.next(); s.next();
    check(s.next().phase == ADVANCEMENT, "return to direction");
    s.engine.reset();
    check(s.next().effective_withdrawal_sec == 0, "reset");
}

void test_av28_replacement() {
    rt::AutoPhotoDocManager manager(160, 120);
    rt::TrackerFrame frame;
    auto& track = frame.tracks.emplace_back();
    track.observed = true;
    track.id = 9;
    track.state = rt::TrackState::Confirmed;
    track.confidence = .9f;
    track.box = {60, 40, 100, 80};
    RtLesionMemory memory{};
    memory.link_count = 1;
    memory.links[0] = {9, 17};
    cv::Mat sharp(120, 160, CV_8UC3);
    cv::randu(sharp, 10, 210);
    cv::Mat blurred;
    cv::GaussianBlur(sharp, blurred, {15, 15}, 5);
    blurred.colRange(0, 48).setTo(cv::Scalar::all(255));
    const auto add = [&](const cv::Mat& image, rt::WorkflowPhase phase) {
        check(manager.submit(image, frame, rt::ArtifactDetector::analyze(image), memory, phase,
                             frame.frame_index * 40'000LL), "lost frame");
        ++frame.frame_index;
        manager.drain();
    };
    add(blurred, ADVANCEMENT);
    const auto before = manager.snapshot();
    add(sharp, ADVANCEMENT);
    add(blurred, ADVANCEMENT);
    const auto after = manager.snapshot();
    check(before.photos.size() == 1 && after.photos.size() == 1 && after.evaluated == 3, "duplicate keys");
    const auto& p = after.photos.front();
    check(p.phase_best && p.lesions.at(0).unique_lesion_id == 17 && p.source.frame_index == 1 &&
          p.quality_score > before.photos.front().quality_score && p.png->starts_with("iVBORw0KGgo"), "PNG replacement");
    for (int i = 0; i < 32; ++i) {
        memory.links[0].unique_lesion_id = static_cast<std::uint32_t>(100 + i);
        add(sharp, static_cast<rt::WorkflowPhase>(i % 5));
    }
    int phases = 0;
    for (const auto& photo : manager.snapshot().photos) phases += photo.phase_best;
    check(manager.count() == 24 && phases == 5, "phase coverage or capacity");
    manager.submit(sharp, frame, {}, memory, INTERVENTION, 0);
    manager.reset();
    manager.drain();
    check(manager.count() == 0 && manager.snapshot().evaluated == 0, "reset must fence queued frames");
}

void test_av28_multiple_targets() {
    rt::AutoPhotoDocManager manager(160, 120);
    rt::TrackerFrame frame;
    RtLesionMemory memory{};
    memory.link_count = 2;
    for (int i = 0; i < 2; ++i) {
        auto& track = frame.tracks.emplace_back();
        track.id = i + 1;
        track.observed = true;
        track.state = rt::TrackState::Confirmed;
        track.box = {60, 40, 100, 80};
        track.confidence = i ? .8f : .7f;
        memory.links[i] = {track.id, static_cast<std::uint32_t>(i + 12)};
    }
    cv::Mat frame_pixels(120, 160, CV_8UC3, cv::Scalar::all(75));
    const auto optical = rt::ArtifactDetector::analyze(frame_pixels);
    manager.submit(frame_pixels, frame, optical, memory, ADVANCEMENT, 0);
    manager.drain();
    auto result = manager.snapshot();
    check(result.photos.size() == 1 && result.photos[0].lesions.size() == 2, "same frame duplicated");
    frame.frame_index = 1;
    frame.tracks[0].confidence = .95f;
    frame.tracks[1].confidence = .2f;
    manager.submit(frame_pixels, frame, optical, memory, ADVANCEMENT, 40'000);
    manager.drain();
    result = manager.snapshot();
    check(result.photos.size() == 2 && !result.photos[0].phase_best && result.photos[1].phase_best &&
          result.photos[0].lesions.at(0).unique_lesion_id == 13 &&
          result.photos[1].lesions.at(0).unique_lesion_id == 12, "per-lesion score attribution");
    manager.reset();
    std::uint64_t accepted = 0;
    for (int i = 0; i < 1000; ++i) {
        frame.frame_index = i;
        accepted += manager.submit(frame_pixels, frame, optical, memory, ADVANCEMENT, i * 40'000LL);
    }
    manager.drain();
    result = manager.snapshot();
    check(result.evaluated == accepted && result.dropped + accepted == 1000 && result.photos.size() == 1,
          "burst queue accounting");
}

void test_av28_reports() {
    rt::ClinicalReport report;
    report.frame_index = 17;
    report.workflow = {WITHDRAWAL_INSPECTION, .48, 2, 0};
    report.timeline = {{ADVANCEMENT, 0, 0}, {WITHDRAWAL_INSPECTION, 6, 240000}};
    const auto bytes = rt::encode_dicom_sr(report);
    const std::string sr(bytes.begin(), bytes.end());
    const auto bundle = rt::encode_fhir_bundle(report);
    for (const auto* code : {"PHASE", "WITHDRAWAL", "AUTODOC", "ADVANCEMENT", "WITHDRAWAL_INSPECTION", "240000"})
        check(sr.find(code) != std::string::npos && bundle.find(code) != std::string::npos, "report timeline");
}
