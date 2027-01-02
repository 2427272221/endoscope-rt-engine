#include "quality_scorer.hpp"
#include "dicom_writer.hpp"
#include "optical_flow_tracker.hpp"
#include "runtime_health.hpp"
#include "../src/frame_packet.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
void require_close(double actual, double expected, const char* message) {
    require(std::abs(actual - expected) < 1e-8, message);
}
void finite_score(const rt::QualityScore& score) {
    for (const auto value : {score.score, score.stability_score, score.coverage_score,
             score.duration_score, score.modality_score, score.measurement_score})
        require(std::isfinite(value) && value >= 0 && value <= 100, "EQI must be finite and bounded");
    require(std::isfinite(score.effective_seconds) && score.effective_seconds >= 0,
            "effective time must be finite and nonnegative");
}
rt::QualityObservation observation(int frame, int modality = 0) {
    rt::QualityObservation o;
    o.frame_index = frame;
    o.pts_us = static_cast<std::int64_t>(frame) * 1000000;
    o.frame_seconds = 1;
    o.optical_modality = modality;
    return o;
}
void test_duration_and_no_lesion() {
    rt::QualityScorer scorer;
    finite_score(scorer.score());
    require_close(scorer.score().score, 0, "empty observation cannot earn EQI");
    double prior = 0;
    for (int frame = 0; frame <= 370; ++frame) {
        auto o = observation(frame, frame < 365 ? 0 : 1);
        o.quadrant_coverage = {100, 100, 100, 100};
        const auto& s = scorer.observe(o);
        finite_score(s);
        require(s.score >= prior, "more stable complete observation must not reduce EQI");
        prior = s.score;
    }
    const auto final = scorer.score();
    require_close(final.duration_score, 100, "duration must saturate at its heuristic target");
    require_close(final.modality_score, 100, "WLI and NBI observations must both contribute");
    require_close(final.score, 100, "no-lesion complete observation must not lose measurement points");
    require(final.confirmed_lesions == 0 && final.measured_lesions == 0,
            "no-lesion score must not invent lesion or measurement evidence");
    require_close(final.measurement_score, 100, "no-lesion measurement component must be neutral");
    require_close(final.effective_seconds, 370, "effective duration must follow media PTS");
    scorer.reset();
    require_close(scorer.score().score, 0, "restart must reset EQI");
    require_close(scorer.score().effective_seconds, 0, "restart must reset duration");
    require(scorer.score().confirmed_lesions == 0 && scorer.score().measured_lesions == 0,
            "restart must reset lesion evidence");
    scorer.observe(observation(0));
    scorer.observe(observation(1));
    require_close(scorer.score().effective_seconds, 1, "reset must accept a fresh source timeline");
}
void test_sweep_motion_and_coverage() {
    rt::QualityScorer scorer;
    rt::TrackerFrame frame;
    frame.coherent_flow = true;
    frame.fov_diag = 500;
    frame.calibrated_sweep_speed = 100; // Nominal 10 mm/s.
    frame.cam_dx = 3;
    frame.cam_dy = 4;
    const auto observe = [&](int index, std::int64_t pts, bool artifact = false) {
        frame.frame_index = index;
        return scorer.observe_frame(frame, {}, 0, pts, 25, artifact).sweep;
    };
    const auto origin = observe(0, 0);
    require(origin.sweep_depth_mm == 0 && origin.sweep_arc_length_px == 0 &&
            origin.uncovered_quadrant_mask == 15, "first observation must establish a sweep origin");
    frame.quadrant_coverage = {35, 34, 0, 0};
    const auto first = observe(1, 40000);
    require_close(first.sweep_depth_mm, 0.4, "depth must integrate depth-weighted speed in source time");
    require_close(first.sweep_arc_length_px, 5, "first supported shift must seed the vector filter");
    require(first.sweep_dx_px == 3 && first.sweep_dy_px == 4 && first.uncovered_quadrant_mask == 14,
            "superior coverage must clear bit zero at the radar threshold");
    frame.quadrant_coverage = {0, 45, 0, 0};
    frame.cam_dx = -7;
    frame.calibrated_sweep_speed = 200;
    const auto turn = observe(2, 60000);
    require_close(turn.sweep_depth_mm, 0.8, "a short source interval must not earn a full frame of depth");
    require_close(turn.sweep_arc_length_px, 9, "arc must sum filtered vector lengths, not raw speed or net displacement");
    require(std::abs(turn.sweep_dx_px) < 1e-6f && turn.sweep_dy_px == 4 && turn.uncovered_quadrant_mask == 12,
            "turn smoothing or cumulative inferior coverage lost");
    frame.quadrant_coverage = {0, 0, 90, 90};
    const auto stopped = [&](const rt::SweepStats& sweep) {
        require(sweep.sweep_depth_mm == turn.sweep_depth_mm && sweep.sweep_arc_length_px == turn.sweep_arc_length_px &&
                sweep.sweep_dx_px == 0 && sweep.sweep_dy_px == 0,
                "invalid interval advanced or replayed a trajectory step");
    };
    stopped(observe(2, 60000));
    stopped(observe(3, 100000, true));
    frame.is_degraded = true;
    stopped(observe(4, 140000));
    require(scorer.score().sweep.uncovered_quadrant_mask == 12, "duplicate or unusable coverage cleared a blind bit");
    frame.is_degraded = false;
    frame.quadrant_coverage = {0, 0, 60, 0};
    stopped(observe(5, 180000));
    require(scorer.score().sweep.uncovered_quadrant_mask == 8, "usable left coverage lost on recovery");
    stopped(observe(7, 220000)); // A missing frame even with apparently contiguous PTS.
    stopped(observe(8, 1000000)); // A PTS gap even with contiguous frame indices.
    frame.coherent_flow = false;
    stopped(observe(9, 1040000));
    frame.coherent_flow = true;
    frame.cam_dx = std::numeric_limits<float>::quiet_NaN();
    stopped(observe(10, 1080000));
    frame.cam_dx = -3;
    frame.calibrated_sweep_speed = std::numeric_limits<float>::infinity();
    stopped(observe(11, 1120000));
    frame.calibrated_sweep_speed = 100;
    frame.quadrant_coverage = {0, 0, 0, 50};
    const auto resumed = observe(12, 1160000);
    require_close(resumed.sweep_depth_mm, 1.2, "new segment must resume with just one interval");
    require_close(resumed.sweep_arc_length_px, 14, "invalid flow must break the smoothing history");
    require(resumed.sweep_dx_px == -3 && resumed.sweep_dy_px == 4 && resumed.uncovered_quadrant_mask == 0,
            "right coverage must finish the four-quadrant session");
    scorer.reset();
    const auto reset = scorer.score().sweep;
    require(reset.sweep_depth_mm == 0 && reset.sweep_arc_length_px == 0 && reset.uncovered_quadrant_mask == 15 &&
            reset.sweep_dx_px == 0 && reset.sweep_dy_px == 0, "session reset retained a sweep or its coverage");
    frame.quadrant_coverage = {};
    frame.cam_dx = 3;
    require(observe(0, 0).sweep_depth_mm == 0 && observe(1, 40000).sweep_dx_px == 3,
            "restart must establish a new origin and independent filter");
}

void test_duplicates_gaps_and_quality() {
    rt::QualityScorer scorer;
    scorer.observe(observation(0));
    auto o = observation(1);
    scorer.observe(o);
    const auto first = scorer.score();
    std::array<rt::QualityLesionObservation, 1> evidence{{{9, true, true, true}}};
    o.lesions = evidence;
    o.quadrant_coverage = {100, 100, 100, 100};
    scorer.observe(o);
    o.frame_index = 2; // New frame index alone is not new media evidence.
    scorer.observe(o);
    o.pts_us = 500000;
    scorer.observe(o);
    require_close(scorer.score().score, first.score, "duplicates and backward PTS cannot change score");
    require(scorer.score().confirmed_lesions == 0, "duplicates cannot inject lesion evidence");
    o = observation(100);
    scorer.observe(o);
    require_close(scorer.score().effective_seconds, 2, "large media gaps must not earn unseen observation time");
    o = observation(101);
    o.degraded = true;
    scorer.observe(o);
    scorer.observe(observation(102));
    require_close(scorer.score().effective_seconds, 2, "degraded intervals must not earn effective observation");
    o = observation(103);
    o.rapid = true;
    scorer.observe(o);
    require(scorer.score().stability_score < 100, "RAPID frames must reduce stability");
    const auto before_degraded_rapid = scorer.score();
    o = observation(104);
    o.rapid = true;
    o.degraded = true;
    scorer.observe(o);
    require(scorer.score().stability_score < before_degraded_rapid.stability_score,
            "degraded RAPID frames must still lower the non-RAPID frame fraction");
    require_close(scorer.score().effective_seconds, before_degraded_rapid.effective_seconds,
         "degraded RAPID frames must not earn effective observation time");
    rt::QualityScorer rapid, stable;
    for (int i = 0; i < 20; ++i) {
        auto good = observation(i);
        auto bad = good;
        bad.rapid = true;
        stable.observe(good);
        rapid.observe(bad);
    }
    require_close(stable.score().stability_score, 100, "non-RAPID ratio must reach 100");
    require_close(rapid.score().stability_score, 0, "all-RAPID observation must have zero stability");
    require(stable.score().score > rapid.score().score, "stability must contribute to total EQI");
    rt::QualityScorer malformed;
    o = observation(0);
    o.quadrant_coverage = {-1, 1000, std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN()};
    o.frame_seconds = std::numeric_limits<double>::infinity();
    malformed.observe(o);
    o.frame_index = 1;
    o.pts_us = 1000000;
    malformed.observe(o);
    finite_score(malformed.score());
    require_close(malformed.score().coverage_score, 25, "coverage must clamp invalid values without NaN propagation");
    require_close(malformed.score().effective_seconds, 0, "invalid frame durations cannot earn time");
}
void test_frame_rate_boundaries() {
    rt::QualityScorer scorer;
    rt::TrackerFrame tracked{};
    const RtRefinement mask{};
    scorer.observe_frame(tracked, mask, 0, 0, 1);
    for (const double fps : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(),
             std::numeric_limits<double>::infinity(), std::numeric_limits<double>::denorm_min()}) {
        ++tracked.frame_index;
        const auto& score = scorer.observe_frame(tracked, mask, 0, tracked.frame_index * 1000000, fps);
        finite_score(score);
        require(score.effective_seconds == 0 && score.score == 0, "invalid FPS must not earn time or EQI");
    }
    ++tracked.frame_index;
    const auto& recovered = scorer.observe_frame(tracked, mask, 0, std::numeric_limits<std::int64_t>::max(), 2);
    finite_score(recovered);
    require_close(recovered.effective_seconds, 0.5, "extreme PTS gap must earn only one valid frame interval");
}
void test_coverage_modality_and_pairing() {
    rt::QualityScorer covered, blind, dual, wli;
    for (int i = 0; i < 20; ++i) {
        auto o = observation(i);
        blind.observe(o);
        wli.observe(o);
        o.quadrant_coverage = {100, 80, 60, 40};
        covered.observe(o);
        o.optical_modality = i >= 10;
        dual.observe(o);
    }
    require_close(covered.score().coverage_score, 70, "coverage must use all four quadrants");
    require(covered.score().score > blind.score().score, "coverage must improve EQI");
    auto rapid = observation(20);
    rapid.rapid = true;
    rapid.quadrant_coverage = {17, 19, 20, 22};
    const auto& sweep = covered.observe(rapid);
    require(sweep.rapid && sweep.quadrant_coverage == std::array<double, 4>{17, 19, 20, 22} &&
            sweep.coverage_score == 70, "live radar must decay independently of cumulative EQI coverage");
    require_close(wli.score().modality_score, 50, "WLI alone must not invent NBI observation");
    require_close(dual.score().modality_score, 100, "observed WLI/NBI must improve modality score");
    rt::QualityScorer scorer;
    rt::TrackerFrame tracked;
    tracked.frame_index = 0;
    tracked.primary_track_id = 7;
    tracked.primary_track_measured = true;
    rt::TrackInfo track;
    track.id = 7;
    track.state = rt::TrackState::Confirmed;
    track.observed = true;
    tracked.tracks.push_back(track);
    RtRefinement mask{};
    mask.mask_track_id = 8; // Wrong lesion ID cannot earn paired measurement.
    mask.mask_frame_index = 0;
    mask.contour_count = 3;
    mask.mask_area_pct = mask.mask_raw_area_pct = 2;
    mask.mask_eq_diameter_pct = 3;
    scorer.observe_frame(tracked, mask, 0, 0, 1);
    require(scorer.score().confirmed_lesions == 1 && scorer.score().measured_lesions == 0,
            "confirmation without a matching mask cannot earn measurement evidence");
    require_close(scorer.score().measurement_score, 0, "confirmed unmeasured lesion must be represented");
    tracked.frame_index = 1;
    mask.mask_track_id = 7;
    mask.mask_frame_index = 2; // Future source mask is not paired.
    scorer.observe_frame(tracked, mask, 0, 1000000, 1);
    require(scorer.score().measured_lesions == 0, "future mask cannot be accepted");
    tracked.frame_index = 2;
    mask.mask_frame_index = 1;
    mask.contour_x[0] = std::numeric_limits<float>::quiet_NaN();
    scorer.observe_frame(tracked, mask, 0, 2000000, 1);
    require(scorer.score().measured_lesions == 0, "nonfinite mask geometry cannot be accepted");
    tracked.frame_index = 3;
    mask.contour_x[0] = 0;
    const double unmeasured = scorer.score().score;
    scorer.observe_frame(tracked, mask, 0, 3000000, 1);
    require(scorer.score().measured_lesions == 1 && scorer.score().confirmed_lesions == 1 &&
            scorer.score().score > unmeasured, "valid source-paired measurements must improve EQI");
    require_close(scorer.score().measurement_score, 100, "paired confirmed lesion must earn measurement score");
    tracked.frame_index = 4;
    scorer.observe_frame(tracked, mask, 0, 4000000, 1);
    require(scorer.score().confirmed_lesions == 1 && scorer.score().measured_lesions == 1,
            "repeated masks and track IDs cannot duplicate lesion counts");
    tracked.frame_index = 5;
    tracked.primary_track_id = tracked.tracks[0].id = mask.mask_track_id = 8;
    tracked.tracks[0].state = rt::TrackState::Tentative;
    mask.mask_frame_index = 5;
    scorer.observe_frame(tracked, mask, 1, 5000000, 1);
    require(scorer.score().confirmed_lesions == 1 && scorer.score().measured_lesions == 1,
            "tentative detections cannot invent confirmed lesion evidence");
    tracked.frame_index = 6;
    tracked.tracks[0].state = rt::TrackState::Confirmed;
    tracked.tracks[0].observed = false;
    scorer.observe_frame(tracked, mask, 1, 6000000, 1);
    require(scorer.score().confirmed_lesions == 1 && scorer.score().measured_lesions == 1,
            "unobserved predictions cannot invent confirmed measurement evidence");
    tracked.frame_index = 20;
    tracked.tracks[0].observed = true;
    scorer.observe_frame(tracked, mask, 1, 20000000, 1);
    require(scorer.score().confirmed_lesions == 2 && scorer.score().measured_lesions == 1,
            "expired masks cannot measure a newly confirmed lesion");
    for (const auto diameter : {0.0f, -1.0f, std::numeric_limits<float>::max(),
             std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        mask.mask_frame_index = ++tracked.frame_index;
        mask.mask_eq_diameter_pct = diameter;
        scorer.observe_frame(tracked, mask, 1, tracked.frame_index * 1000000, 1);
        require(scorer.score().measured_lesions == 1, "impossible diameters must not earn measurement evidence");
    }
}
std::string_view dicom_value(const std::vector<std::uint8_t>& data, unsigned group, unsigned element) {
    const auto u16 = [&](std::size_t i) { return unsigned(data.at(i)) | unsigned(data.at(i + 1)) << 8; };
    require(data.size() > 132 && std::memcmp(data.data() + 128, "DICM", 4) == 0,
            "SC must retain a DICOM Part10 preamble");
    for (std::size_t i = 132; i + 8 <= data.size();) {
        const auto g = u16(i), e = u16(i + 2);
        const std::string_view vr(reinterpret_cast<const char*>(data.data() + i + 4), 2);
        std::size_t header = 8, length = u16(i + 6);
        if (vr == "OB" || vr == "UT") {
            header = 12;
            length = u16(i + 8) | std::size_t(u16(i + 10)) << 16;
        }
        require(header <= data.size() - i && length <= data.size() - i - header,
                "DICOM value exceeds Part10 dataset bounds");
        if (g == group && e == element)
            return {reinterpret_cast<const char*>(data.data() + i + header), length};
        i += header + length;
    }
    return {};
}
void test_serialization_and_dicom() {
    RtTelemetryP19 p;
    std::memset(&p, 0, sizeof(p));
    rt::QualityScore score;
    score.score = 72.5;
    score.stability_score = 80;
    score.coverage_score = 75;
    score.duration_score = 50;
    score.modality_score = 100;
    score.measurement_score = 100;
    score.effective_seconds = 180;
    rt::write_quality_score(p, score);
    p.srtcp_protected_packets = (1ull << 40) + 3;
    p.srtcp_auth_failures = 9;
    p.gpu_preprocess_active = 1;
    constexpr char adapter[] = "GPU \"adapter\"\\test";
    static_assert(sizeof(adapter) <= sizeof(p.gpu_adapter_name));
    std::memcpy(p.gpu_adapter_name, adapter, sizeof(adapter));
    const auto health = rt::health_json(p, "paused");
    rt::FramePacket packet;
    packet.pack(p, {}, {}, "CPU", false, 0, {}, 0, 0, "avc1.42c01e", true);
    for (const auto text : {"\"eqi_score\":72.5", "\"eqi_stability_score\":80",
             "\"eqi_coverage_score\":75", "\"eqi_duration_score\":50", "\"eqi_modality_score\":100",
             "\"eqi_measurement_score\":100", "\"eqi_effective_seconds\":180",
             "\"srtcp_protected_packets\":1099511627779", "\"srtcp_auth_failures\":9",
             "\"gpu_preprocess_active\":true", "GPU \\\"adapter\\\"\\\\test",
             "\"heuristic\":true", "\"validated_clinical_index\":false"}) {
        require(health.find(text) != std::string::npos, "health schema19 lost a P19 value");
        require(packet.metadata_json().find(text) != std::string_view::npos, "RTAV metadata lost a P19 value");
    }
    require(health.find("\"schema_version\":19") != std::string::npos, "health must advertise schema19");
    const cv::Mat pixels(1, 2, CV_8UC3, cv::Scalar(11, 22, 33));
    const auto sc = rt::DicomWriter::encode(pixels, p);
    require(dicom_value(sc, 0x0011, 0x0010) == "RT_RESEARCH_EQI ", "private EQI creator must be reserved");
    const auto json = dicom_value(sc, 0x0011, 0x1001);
    require(json.find("\"eqi_score\":72.5") != std::string_view::npos &&
            json.find("\"eqi_effective_seconds\":180") != std::string_view::npos &&
            json.find("\"validated_clinical_index\":false") != std::string_view::npos,
            "SC private UT JSON must preserve actual EQI and its research qualification");
    require(dicom_value(sc, 0x0011, 0x1002).find("not a validated clinical index") != std::string_view::npos,
            "SC must explicitly disavow clinical validation");
    const auto rgb = dicom_value(sc, 0x7fe0, 0x0010);
    require(rgb.size() == 6 && rgb[0] == 33 && rgb[1] == 22 && rgb[2] == 11,
            "P19 metadata must not alter SC pixel rendering");
    const auto legacy = rt::DicomWriter::encode(pixels, p.p18.p17.p16.p15.p14.p13.p12.p11.p10);
    require(dicom_value(legacy, 0x0011, 0x1001).empty(), "old SC overload must not invent EQI metadata");
}
template<class T> struct Guard {
    std::uint64_t before;
    T value;
    std::uint64_t after;
    Guard() {
        std::memset(this, 0, sizeof(*this));
        before = 0x9182736455463728ull;
        after = 0x1029384756abcdefull;
    }
    void check() const {
        require(before == 0x9182736455463728ull && after == 0x1029384756abcdefull,
                "telemetry poll overwrote an ABI canary");
    }
};
void test_poll_canaries_and_restart() {
    std::unique_ptr<void, decltype(&rt_engine_destroy)> engine(
        rt_engine_create_p6("models/polyp_best.onnx", 560, 480, 4, 0, "cpu", 0, 0, 1, ""),
        rt_engine_destroy);
    require(engine != nullptr, "P19 fixture model must be available");
    require(rt_engine_configure_p24(nullptr, 1) == RT_RC_ERR_ARGUMENT &&
            rt_engine_configure_p24(engine.get(), -1) == RT_RC_ERR_ARGUMENT &&
            rt_engine_configure_p24(engine.get(), 2) == RT_RC_ERR_ARGUMENT,
            "P24 must reject null engines and non-boolean modes");
    require(rt_engine_configure_gpu_preprocess(engine.get(), "invalid") == RT_RC_ERR_ARGUMENT &&
            rt_engine_configure_gpu_preprocess(engine.get(), nullptr) == RT_RC_ERR_ARGUMENT &&
            rt_engine_configure_gpu_preprocess(engine.get(), "cpu") == RT_RC_OK,
            "GPU mode must validate stopped-only configuration");
    // ABI 夹具必须完成两次推理。超时旁路另由 test_av22_watchdog 注入验证。
    require(rt_engine_configure_watchdog(engine.get(), 1000, 0) == RT_RC_OK &&
            rt_engine_set_stream_codec(engine.get(), "mjpeg") == RT_RC_OK &&
            rt_engine_configure_audio(engine.get(), "off", 1) == RT_RC_OK &&
            rt_engine_start(engine.get(), "data/test_videos/102.mp4") == RT_RC_OK,
            "P19 engine fixture must start");
    require(rt_engine_configure_gpu_preprocess(engine.get(), "auto") == RT_RC_ERR_STATE,
            "GPU preprocessing cannot be reconfigured while started");
    require(rt_engine_configure_p24(engine.get(), 0) == RT_RC_ERR_STATE,
            "a paused engine must not switch front ends");
    Guard<RtTelemetryP18> old;
    Guard<RtTelemetryP19> latest;
    Guard<RtTelemetryP23> p23;
    Guard<RtTelemetryP24> p24;
    Guard<RtTelemetryP25> p25;
    Guard<RtTelemetryP26> p26;
    Guard<RtTelemetryP27> p27;
    RtFrameView view{};
    Guard<RtTelemetryP28> p28;
    const auto poll_sweep = [&] {
        const auto code = rt_engine_poll_latest_view_p28(engine.get(), &p28.value, nullptr, 0, nullptr,
                                                         nullptr, 0, nullptr, &view);
        p28.check();
        return code;
    };
    const auto poll_prediction = [&] {
        const auto code = rt_engine_poll_latest_view_p27(engine.get(), &p27.value, nullptr, 0, nullptr,
                                                         nullptr, 0, nullptr, &view);
        p27.check();
        return code;
    };
    const auto poll_frontend = [&] {
        const auto code = rt_engine_poll_latest_view_p24(engine.get(), &p24.value, nullptr, 0, nullptr,
                                                         nullptr, 0, nullptr, &view);
        p24.check();
        return code;
    };
    require(rt_engine_step(engine.get()) == RT_RC_OK, "first P19 fixture step failed");
    require(rt_engine_poll_latest_view_p18(engine.get(), &old.value, nullptr, 0, nullptr,
                nullptr, 0, nullptr, &view) == RT_RC_NEW_FRAME, "P18 poll must retain its ABI");
    old.check();
    require(rt_engine_poll_latest_view_p19(engine.get(), &latest.value, nullptr, 0, nullptr,
                nullptr, 0, nullptr, &view) == RT_RC_OK, "P19 must share the BGR cursor");
    latest.check();
    require_close(latest.value.eqi_effective_seconds, 0, "first frame has no observed media interval");
    require(latest.value.gpu_preprocess_active == 0 && std::string(latest.value.gpu_adapter_name) == "cpu",
            "CPU preprocessing telemetry must reflect actual execution");
    require(rt_engine_step(engine.get()) == RT_RC_OK, "second P19 fixture step failed");
    require(rt_engine_poll_latest_view_p19(engine.get(), &latest.value, nullptr, 0, nullptr,
                nullptr, 0, nullptr, &view) == RT_RC_NEW_FRAME, "P19 poll must return real publication");
    latest.check();
    require(std::isfinite(latest.value.eqi_score) && latest.value.eqi_score >= 0 && latest.value.eqi_score <= 100,
            "engine EQI must remain bounded");
    const auto prior_time = latest.value.eqi_effective_seconds;
    require(rt_engine_poll_latest_view_p19(engine.get(), &latest.value, nullptr, 0, nullptr,
                nullptr, 0, nullptr, &view) == RT_RC_OK, "repeat poll must not publish a duplicate");
    require_close(latest.value.eqi_effective_seconds, prior_time, "polling cannot advance observation duration");
    require(rt_engine_poll_latest_view_p23(engine.get(), &p23.value, nullptr, 0, nullptr,
                nullptr, 0, nullptr, &view) == RT_RC_OK, "P23 must share the BGR cursor");
    p23.check();
    require(poll_frontend() == RT_RC_OK && p24.value.fused_frontend_active == 1 &&
            p24.value.gray_plane_reused_frames == 2 && p24.value.p23.glare_ratio == p23.value.glare_ratio &&
            p24.value.blur_suppressed_frames <= p23.value.artifact_suppressed_frames,
            "P24 must count two reused planes, not polls, and preserve P23 artifact metrics");
    RtPacketView packet{};
    require(rt_engine_poll_latest_packet(engine.get(), &packet) == RT_RC_NEW_FRAME && packet.data &&
            packet.header_bytes > 0 && packet.size_bytes >= 8 + packet.header_bytes,
            "polling P24 must not consume the encoded packet");
    const std::string_view metadata(reinterpret_cast<const char*>(packet.data + 8),
                                    static_cast<std::size_t>(packet.header_bytes));
    const std::string_view health = rt_engine_get_health_json(engine.get());
    require(poll_sweep() == RT_RC_OK && p28.value.p27.p26.p25.p24.gray_plane_reused_frames == 2,
            "P28 must share the P19 cursor and preserve the P24 prefix");
    std::string sweep_fields;
    rt::append_p28_json(std::back_inserter(sweep_fields), p28.value);
    require(metadata.find(sweep_fields) != std::string_view::npos && health.find(sweep_fields) != std::string_view::npos,
            "health, encoded packet and ABI poll must carry the same frame's sweep");
    for (const auto field : {R"("schema_version":34)", R"("fused_frontend_active":true)",
                             R"("hotpath_alloc_count":0)", R"("watchdog_trip_count":0)", R"("bypass_active":false)",
                             R"("kalman_cov_rx":)", R"("kalman_cov_ry":)", R"("kalman_cov_angle_rad":)",
                             R"("last_frame_infer_ms":)", R"("last_frame_track_ms":)", R"("frame_infer_skipped":false)",
                             R"("hud_trail_active":1)", R"("hud_radar_active":1)", R"("active_track_trail_len":)",
                             R"("privacy_mask_mode":0)", R"("hud_style_mode":0)", R"("privacy_masked_ratio":0.)",
                             R"("gray_plane_reused_frames":2)", R"("blur_suppressed_frames":)"})
        require(metadata.find(field) != std::string_view::npos && health.find(field) != std::string_view::npos,
                "P24 health and packet metadata must reflect the same published frames");
    const auto poll_visuals = [&] {
        const auto rc = rt_engine_poll_latest_view_p25(engine.get(), &p25.value, nullptr, 0, nullptr,
                                                        nullptr, 0, nullptr, &view);
        p25.check();
        return rc;
    };
    require(poll_visuals() == RT_RC_OK && p25.value.p24.gray_plane_reused_frames == 2 &&
            p25.value.privacy_masked_ratio > 0 && p25.value.privacy_masked_ratio < 1,
            "P25 must preserve the P24 publication and report the optical footprint");
    require(rt_engine_configure_p25(engine.get(), RT_PRIVACY_OFF, 2) == RT_RC_ERR_ARGUMENT &&
            rt_engine_configure_p25(engine.get(), -2, RT_HUD_CLASSIC) == RT_RC_ERR_ARGUMENT &&
            rt_engine_configure_p25(engine.get(), 4, -1) == RT_RC_ERR_ARGUMENT &&
            rt_engine_configure_p25(nullptr, 0, 0) == RT_RC_ERR_ARGUMENT,
            "invalid visual modes accepted");
    require(rt_engine_set_detect_interval(engine.get(), 2) == RT_RC_OK, "P27 fixture must switch to fixed cadence");
    require(rt_engine_configure_p25(engine.get(), RT_PRIVACY_OFF, RT_HUD_CLASSIC) == RT_RC_OK &&
            poll_visuals() == RT_RC_OK && p25.value.privacy_mask_mode == RT_PRIVACY_VIGNETTE &&
            rt_engine_step(engine.get()) == RT_RC_OK && poll_visuals() == RT_RC_NEW_FRAME &&
            p25.value.privacy_mask_mode == RT_PRIVACY_OFF && p25.value.hud_style_mode == RT_HUD_CLASSIC &&
            p25.value.privacy_masked_ratio == 0, "P25 change must take effect at the next publication");
    const auto poll_layers = [&] {
        const auto rc = rt_engine_poll_latest_view_p26(engine.get(), &p26.value, nullptr, 0, nullptr,
                                                       nullptr, 0, nullptr, &view);
        p26.check();
        return rc;
    };
    require(rt_engine_configure_p26(engine.get(), 0, 2) == RT_RC_ERR_ARGUMENT &&
            rt_engine_configure_p26(engine.get(), -2, 0) == RT_RC_ERR_ARGUMENT &&
            rt_engine_configure_p26(nullptr, 0, 0) == RT_RC_ERR_ARGUMENT,
            "P26 accepted invalid layer configuration");
    require(rt_engine_configure_p26(engine.get(), 0, -1) == RT_RC_OK && poll_layers() == RT_RC_OK &&
            p26.value.hud_trail_active == 1 && p26.value.p25.privacy_mask_mode == RT_PRIVACY_OFF &&
            rt_engine_step(engine.get()) == RT_RC_OK && poll_layers() == RT_RC_NEW_FRAME &&
            p26.value.hud_trail_active == 0 && p26.value.hud_radar_active == 1 &&
            p26.value.active_track_trail_len == 0 && poll_visuals() == RT_RC_OK,
            "P26 layer patch changed the previous frame, unrelated layer or P25 cursor");
    require(poll_prediction() == RT_RC_OK && p27.value.p26.hud_trail_active == 0 &&
            p27.value.frame_infer_skipped == 1 && p27.value.last_frame_infer_ms == 0 &&
            p27.value.last_frame_track_ms > 0,
            "P27 must share the P26 cursor and report the actual fixed-cadence skip");
    require(rt_engine_poll_latest_packet(engine.get(), &packet) == RT_RC_NEW_FRAME && packet.data &&
            packet.header_bytes > 0 && packet.size_bytes >= 8 + packet.header_bytes,
            "P27 view must not consume the skipped frame's encoded packet");
    const std::string_view skip_metadata(reinterpret_cast<const char*>(packet.data + 8),
                                         static_cast<std::size_t>(packet.header_bytes));
    require(skip_metadata.find(R"("frame_infer_skipped":true)") != std::string_view::npos &&
            std::string_view(rt_engine_get_health_json(engine.get())).find(R"("frame_infer_skipped":true)")
                != std::string_view::npos,
            "packet and health must agree with the live skipped frame");
    require(rt_engine_step(engine.get()) == RT_RC_OK && poll_prediction() == RT_RC_NEW_FRAME &&
            view.data && p27.value.frame_infer_skipped == 0 && p27.value.last_frame_infer_ms > 0 &&
            p27.value.last_frame_track_ms > 0 && poll_layers() == RT_RC_OK,
            "P27 must publish the following detection with raw frame timings and a shared cursor");
    require(rt_engine_step(engine.get()) == RT_RC_OK && poll_sweep() == RT_RC_NEW_FRAME && view.data &&
            poll_prediction() == RT_RC_OK && p28.value.p27.last_frame_track_ms == p27.value.last_frame_track_ms &&
            p28.value.p27.frame_infer_skipped == p27.value.frame_infer_skipped,
            "P28 did not publish the new BGR view and corresponding P27 prediction");
    const auto depth = p28.value.sweep_depth_mm;
    const auto arc = p28.value.sweep_arc_length_px;
    require(poll_sweep() == RT_RC_OK && p28.value.sweep_depth_mm == depth && p28.value.sweep_arc_length_px == arc,
            "polling must not integrate a step twice");
    require(rt_engine_stop(engine.get()) == RT_RC_OK &&
            rt_engine_configure_p24(engine.get(), 0) == RT_RC_OK &&
            rt_engine_start(engine.get(), "data/test_videos/102.mp4") == RT_RC_OK,
            "P19 engine fixture must restart");
    require(rt_engine_poll_latest_view_p19(engine.get(), &latest.value, nullptr, 0, nullptr,
                nullptr, 0, nullptr, &view) == RT_RC_OK, "restart must not retain a stale frame");
    latest.check();
    require_close(latest.value.eqi_score, 0, "engine restart must clear EQI");
    require_close(latest.value.eqi_effective_seconds, 0, "engine restart must clear observation time");
    require(poll_frontend() == RT_RC_OK && p24.value.fused_frontend_active == 0 &&
            p24.value.gray_plane_reused_frames == 0 && p24.value.blur_suppressed_frames == 0,
            "restart must clear P24 session counters before a new frame");
    require(poll_prediction() == RT_RC_OK && p27.value.kalman_cov_rx == 0 && p27.value.kalman_cov_ry == 0 &&
            p27.value.kalman_cov_angle_rad == 0 && p27.value.frame_infer_skipped == 0 &&
            p27.value.last_frame_infer_ms == 0 && p27.value.last_frame_track_ms == 0,
            "restart must clear P27 prediction and timing before a new frame");
    require(poll_sweep() == RT_RC_OK && p28.value.sweep_depth_mm == 0 && p28.value.sweep_arc_length_px == 0 &&
            p28.value.uncovered_quadrant_mask == 15 && p28.value.sweep_dx_px == 0 && p28.value.sweep_dy_px == 0,
            "restart must clear the P28 trajectory before the first frame");
    require(rt_engine_step(engine.get()) == RT_RC_OK && poll_frontend() == RT_RC_NEW_FRAME &&
            p24.value.fused_frontend_active == 0 && p24.value.gray_plane_reused_frames == 0,
            "legacy processing must never claim fused gray-plane reuse");
    require(rt_engine_stop(engine.get()) == RT_RC_OK, "P19 engine fixture must stop");
}
void test_p28_packet_paths() {
    auto telemetry = rt::empty_p20();
    auto& p12 = telemetry.p19.p18.p17.p16.p15.p14.p13.p12;
    auto& base = p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base;
    base.last_decode_ms = 1.25;
    base.last_quality_ms = 2.25;
    base.last_preprocess_ms = 3.25;
    base.last_postprocess_ms = 5.25;
    base.last_tracker_ms = 6.12567;
    p12.stream_encode_ms = 9.0;  // An older media snapshot must not override this frame's encode time.
    rt::AccelerationStats stats;
    stats.frame_prediction = {8.5, 4.25, -0.5f, false};
    stats.sweep = {12.75, 180.625, 6, -1.5f, 3.125f};
    stats.safety = {3, 155.25, 1, 2, 8, true};
    rt::FramePacket packet;
    for (const bool h264 : {false, true}) {
        stats.frame_prediction.frame_infer_skipped = h264;
        base.last_infer_ms = h264 ? 0.0 : 0.000125;
        packet.pack(telemetry, {}, {}, "CPU", false, 0, {}, 7.12567, 0,
                    h264 ? "avc1.42c01e" : "", h264, {}, {}, &stats);
        const auto json = packet.metadata_json();
        for (const auto* field : {R"("schema_version":34)", R"("kalman_cov_rx":8.5)", R"("kalman_cov_ry":4.25)",
                                  R"("hotpath_alloc_count":3)", R"("peak_working_set_mb":155.25)",
                                  R"("watchdog_state":1)", R"("watchdog_trip_count":2)",
                                  R"("bypass_frames":8)", R"("bypass_active":true)",
                                  R"("sweep_depth_mm":12.75)", R"("sweep_arc_length_px":180.625)",
                                  R"("uncovered_quadrant_mask":6)", R"("sweep_dx_px":-1.5)", R"("sweep_dy_px":3.125)",
                                  R"("kalman_cov_angle_rad":-0.5)", R"("last_frame_track_ms":6.12567)",
                                  R"("decode_ms":1.25,)", R"("quality_ms":2.25,)", R"("preprocess_ms":3.25,)",
                                  R"("postprocess_ms":5.25,)", R"("tracker_ms":6.12567,)", R"("stream_encode_ms":7.12567,)"})
            require(json.find(field) != std::string_view::npos, "frame packet lost native P30 values or stage timings");
        require(json.find(R"("stream_encode_ms":)") == json.rfind(R"("stream_encode_ms":)") &&
                json.find(h264 ? R"("last_frame_infer_ms":0,)" : R"("last_frame_infer_ms":0.000125,)") != std::string_view::npos &&
                json.find(h264 ? R"("infer_ms":0,)" : R"("infer_ms":0.000125,)") != std::string_view::npos &&
                json.find(h264 ? R"("frame_infer_skipped":true)" : R"("frame_infer_skipped":false)") != std::string_view::npos,
                "frame packet must preserve raw inference time, actual skip, and a single current encode sample");
    }
}

} // namespace

void test_av12_eqi() {
    static_assert(sizeof(RtTelemetryP17) == 1800 && sizeof(RtTelemetryP18) == 1824 && sizeof(RtTelemetryP19) == 2032);
    static_assert(offsetof(RtTelemetryP19, p18) == 0 && offsetof(RtTelemetryP19, srtcp_protected_packets) == 1824 &&
                  offsetof(RtTelemetryP19, srtcp_auth_failures) == 1832 && offsetof(RtTelemetryP19, gpu_preprocess_active) == 1840 &&
                  offsetof(RtTelemetryP19, gpu_adapter_name) == 1844 && offsetof(RtTelemetryP19, eqi_score) == 1976 &&
                  offsetof(RtTelemetryP19, eqi_stability_score) == 1984 && offsetof(RtTelemetryP19, eqi_coverage_score) == 1992 &&
                  offsetof(RtTelemetryP19, eqi_duration_score) == 2000 && offsetof(RtTelemetryP19, eqi_modality_score) == 2008 &&
                  offsetof(RtTelemetryP19, eqi_measurement_score) == 2016 && offsetof(RtTelemetryP19, eqi_effective_seconds) == 2024);
    test_duration_and_no_lesion();
    test_sweep_motion_and_coverage();
    test_duplicates_gaps_and_quality();
    test_frame_rate_boundaries();
    test_coverage_modality_and_pairing();
    test_serialization_and_dicom();
    test_p28_packet_paths();
    test_poll_canaries_and_restart();
    RtTelemetryP19 telemetry;
    RtFrameView view{};
    require(rt_engine_poll_latest_view_p19(nullptr, &telemetry, nullptr, 0, nullptr, nullptr, 0, nullptr, &view)
                == RT_RC_ERR_ARGUMENT && rt_engine_configure_gpu_preprocess(nullptr, "cpu") == RT_RC_ERR_ARGUMENT,
            "P19 API must reject null handles");
    RtTelemetryP27 prediction;
    require(rt_engine_poll_latest_view_p27(nullptr, &prediction, nullptr, 0, nullptr, nullptr, 0, nullptr, &view)
                == RT_RC_ERR_ARGUMENT,
            "P27 API must reject null handles");
    RtTelemetryP28 sweep;
    require(rt_engine_poll_latest_view_p28(nullptr, &sweep, nullptr, 0, nullptr, nullptr, 0, nullptr, &view)
                == RT_RC_ERR_ARGUMENT,
            "P28 API must reject null handles");
}
