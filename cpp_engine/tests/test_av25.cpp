#include "clinical_interop.hpp"
#include "polyp_memory_tracker.hpp"
#include "runtime_health.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace {
void check(bool condition, const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}

rt::TrackerFrame sample(int index, int id = 0, float x = 10) {
    rt::TrackerFrame frame;
    frame.frame_index = index;
    frame.primary_track_id = id;
    if (id) {
        rt::TrackInfo track;
        track.id = id;
        track.observed = true;
        track.state = rt::TrackState::Confirmed;
        track.box = {x, 20, x + 20, 40};
        frame.tracks.push_back(track);
    }
    return frame;
}

cv::Mat clear_frame() {
    cv::Mat image(100, 128, CV_8UC3, cv::Scalar(85, 92, 192));
    for (int y = 1; y < image.rows; y += 2) image.row(y).setTo(cv::Scalar(92, 115, 215));
    return image;
}
}

void test_av25_recall() {
    rt::PolypMemoryTracker tracker;
    const auto image = clear_frame();
    const auto first = tracker.update(sample(0, 7), image, 0, 8, 0.17);
    check(first.unique_lesion_id == 1, "first stable lock");
    tracker.update(sample(1, 7, 12), image, 40000);
    for (int i = 2; i <= 31; ++i) {
        auto coast = sample(i, 7);
        coast.tracks[0].observed = false;
        coast.tracks[0].state = rt::TrackState::CoastingPredicted;
        tracker.update(coast, image, i * 40000);
        check(tracker.memory().ghost_count == (i >= 9 ? 1u : 0u), "loss threshold");
    }
    const auto& ghost = tracker.memory().ghosts[0];
    check(ghost.diameter_mm == 8 && ghost.vascular_density_index == 0.17 && ghost.vx == 50 &&
          ghost.x1 == 12 && ghost.seconds_away == 1.2, "last measured pose");
    const auto recalled = tracker.update(sample(32, 88, 14), image, 1280000, 8.3, 0.18);
    check(recalled.unique_lesion_id == first.unique_lesion_id && recalled.unique_lesion_count == 1 &&
          recalled.reid_recall_count == 1 && !tracker.memory().ghost_count, "30-frame return");
    check(tracker.update(sample(33, 88), image, 1320000).reid_recall_count == 1, "no repeat");
}

void test_av25_rejection() {
    const auto image = clear_frame();
    for (int mode = 0; mode < 6; ++mode) {
        rt::PolypMemoryTracker tracker(mode != 5);
        tracker.update(sample(0, 1), image, 0, 8, 0.1);
        tracker.update(sample(30), image, 1200000);
        const cv::Mat other(100, 128, CV_8UC3, cv::Scalar(198, 160, 12));
        const auto events = tracker.update(sample(31, 1, mode == 2 ? 105.0f : 10.0f),
            mode == 0 ? other : image, mode == 3 ? 15000001 : 1240000, mode == 1 ? 15 : 8,
            mode == 4 ? 0.8 : 0.1);
        check(events.unique_lesion_id == 2 && events.reid_recall_count == 0, "false recall");
    }
}

void test_av25_capacity() {
    rt::PolypMemoryTracker tracker(true, 2);
    const auto image = clear_frame();
    auto frame = sample(0);
    for (int id = 1; id <= 17; ++id) frame.tracks.push_back(sample(0, id).tracks.front());
    tracker.update(frame, image, 0);
    tracker.update(sample(2), image, 80000);
    check(tracker.memory().ghost_count == 16 && tracker.memory().ghosts[0].unique_lesion_id == 2, "capacity");
    auto pair = sample(3, 18);
    pair.tracks.push_back(sample(3, 19).tracks.front());
    const auto e = tracker.update(pair, image, 120000);
    check(e.reid_recall_count == 2 && tracker.memory().ghost_count == 14 &&
          tracker.memory().links[0].unique_lesion_id != tracker.memory().links[1].unique_lesion_id, "one to one");
    tracker.reset();
    pair.tracks[0].state = rt::TrackState::Tentative;
    check(tracker.update(pair, image, 120000).unique_lesion_count == 1, "case reset");
    tracker.update(sample(6), image, 15120000);
    check(tracker.memory().ghost_count == 1, "inclusive expiry");
    tracker.update(sample(7), image, 15120001);
    check(tracker.memory().ghost_count == 0, "expiry");
}

void test_av25_cleanliness() {
    const auto image = clear_frame();
    const auto clear = rt::QualityScorer::cleanliness(image);
    cv::Mat blocked(image.size(), CV_8UC3, cv::Scalar(45, 150, 165));
    const auto dirty = rt::QualityScorer::cleanliness(blocked);
    image.colRange(0, 64).copyTo(blocked.colRange(0, 64));
    const auto partial = rt::QualityScorer::cleanliness(blocked);
    check(clear.bbps_score > partial.bbps_score && partial.bbps_score > dirty.bbps_score &&
          clear.bbps_score <= 3 && !clear.low() && dirty.low() && dirty.obscured_ratio == 1 &&
          clear.mucosa_visible_ratio == 1, "image cleanliness");
    check(!rt::Cleanliness{1.5}.low() && rt::Cleanliness{1.499}.low() &&
          !rt::QualityScorer::cleanliness({}).low(), "threshold and missing");
}

void test_av25_exports() {
    rt::ClinicalReport report;
    report.frame_index = 9;
    report.events = rt::EventMetrics{5, 2, 3, {1.25, .4, .6}};
    const auto bytes = rt::encode_dicom_sr(report);
    const std::string sr(bytes.begin(), bytes.end());
    const auto fhir = rt::encode_fhir_bundle(report);
    for (const auto* code : {"UNIQUE", "REID", "BBPS-PROXY", "Low cleanliness."})
        check(sr.find(code) != std::string::npos && fhir.find(code) != std::string::npos, "export field");
    static RtTelemetryP31 prefix;
    const auto json = rt::health_json(rt::with_memory(prefix, *report.events), "running");
    check(json.find(R"("bbps_score":1.25,"low_cleanliness":true)") != std::string::npos &&
          json.find(R"("schema_version":32)") != std::string::npos, "health");
}
