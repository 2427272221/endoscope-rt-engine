#include "aligned_arena.hpp"
#include "clinical_audio.hpp"
#include "h264_sei_codec.hpp"
#include "rtp_h264_packetizer.hpp"
#include "phi_masker.hpp"
#include "hard_example_miner.hpp"
#include "async_roi_refiner.hpp"
#include "scale_calibrator.hpp"
#include "execution_profiler.hpp"
#include "embedded_ws_server.hpp"
#include "flight_recorder.hpp"
#include "../src/frame_packet.hpp"
#include "jpeg_encoder.hpp"
#include "load_governor.hpp"
#include "latency_matrix.hpp"
#include <chrono>
#include "lockfree_ring.hpp"
#include "optical_flow_tracker.hpp"
#include "optical_modality.hpp"
#include "pipeline_engine.hpp"
#include "preprocessor.hpp"
#include "rt_c_api.h"
#include "native_fault_guard.hpp"
#include "relative_depth.hpp"
#include "../src/ort_session.hpp"

#include <onnxruntime_cxx_api.h>
#include <cpu_provider_factory.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

void run_av3_audio_tests();

namespace {

static_assert(std::is_same_v<decltype(RtFrameView::data), const std::uint8_t*>,
              "borrowed pixels must be read-only");
static_assert(std::is_trivial_v<RtTelemetry> && std::is_standard_layout_v<RtTelemetry>);
static_assert(std::is_trivial_v<RtTrackInfo> && std::is_standard_layout_v<RtTrackInfo>);
static_assert(std::is_trivial_v<RtFlowVec> && std::is_standard_layout_v<RtFlowVec>);

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

template <typename Fn>
void expect_throws(const std::string& message, Fn&& fn) {
    try {
        fn();
    } catch (...) {
        return;
    }
    ++failures;
    std::cerr << "FAIL: expected exception: " << message << '\n';
}

double max_abs_diff(const std::vector<float>& left, const std::vector<float>& right) {
    if (left.size() != right.size()) {
        return std::numeric_limits<double>::infinity();
    }
    double maximum = 0.0;
    for (std::size_t i = 0; i < left.size(); ++i) {
        maximum = std::max(maximum,
                           static_cast<double>(std::fabs(left[i] - right[i])));
        if (left[i] == right[i]) {
            continue;
        }
        if (!std::isfinite(left[i]) || !std::isfinite(right[i])) {
            return std::numeric_limits<double>::infinity();
        }
    }
    return maximum;
}

std::vector<std::uint8_t> make_pattern(std::size_t count, std::uint32_t seed) {
    std::vector<std::uint8_t> data(count);
    for (std::size_t i = 0; i < count; ++i) {
        data[i] = static_cast<std::uint8_t>((i * 37u + seed * 13u) & 0xFFu);
    }
    return data;
}

void test_phi_corners() {
    cv::Mat image(480, 560, CV_8UC3, cv::Scalar::all(0));
    for (int y : {24, 472}) for (int x : {4, 482}) {
        cv::putText(image, "TEST", {x, y}, cv::FONT_HERSHEY_SIMPLEX, .7, cv::Scalar::all(255), 2);
    }
    check(rt::mask_phi(image) == 4, "four text regions");
    for (int y : {0, 450}) for (int x : {0, 480}) {
        const auto corner = image(cv::Rect(x, y, 80, 30));
        check(cv::norm(corner, cv::NORM_INF) < 128 &&
              cv::norm(corner, cv::Mat(corner.size(), corner.type(), cv::Scalar::all(corner.at<cv::Vec3b>(0,0)[0])), cv::NORM_INF) == 0,
              "no retained glyph edges");
    }
    check(rt::mask_phi(image) == 0, "uniform corners do not trigger");
    image.setTo(cv::Scalar::all(0));
    cv::putText(image, "TEST", {4,24}, cv::FONT_HERSHEY_SIMPLEX, .7, cv::Scalar::all(255), 2);
    check(rt::mask_phi(image) == 1, "auto only treats the corner containing text");
    check(rt::mask_phi(image) == 0, "already sanitized text is not counted twice");
    image.setTo(cv::Scalar::all(55));
    check(rt::mask_phi(image, rt::PhiMode::Auto) == 0, "uniform nonblack corners do not trigger");
    check(rt::mask_phi(image, rt::PhiMode::Corners) == 4,
          "corners mode treats uniform exterior without requiring a gradient");
    check(rt::mask_phi(image) == 0, "forced mosaic does not create false gradients");
}

void test_phi_center_and_stride() {
    for (cv::Size size : {cv::Size(560,480), cv::Size(417,417), cv::Size(320,480),
                          cv::Size(480,320), cv::Size(418,417), cv::Size(417,418)}) {
        cv::Mat padded(size.height + 2, size.width + 7, CV_8UC3);
        cv::randu(padded, 0, 256);
        auto frame = padded(cv::Rect({2,1}, size));
        const auto original = frame.clone();
        const auto original_padding = padded.clone();
        cv::Mat guard(padded.size(), CV_8U, cv::Scalar(255));
        guard(cv::Rect({2,1}, size)).setTo(0);
        cv::Mat disc(size, CV_8U, cv::Scalar(0));
        cv::circle(disc, {size.width / 2, size.height / 2}, std::min(size.width,size.height)/2, 255, -1);
        const double radius = std::min(size.width, size.height) * .5;
        for (int y = 0; y < size.height; ++y) for (int x = 0; x < size.width; ++x) {
            const double dx = x - (size.width - 1) * .5, dy = y - (size.height - 1) * .5;
            if (dx * dx + dy * dy <= radius * radius) disc.at<uchar>(y,x) = 255;
        }
        check(rt::mask_phi(frame, rt::PhiMode::Off) == 0 && cv::norm(padded, original_padding) == 0,
              "off is pixel exact including strided padding");
        for (auto mode : {rt::PhiMode::Auto, rt::PhiMode::Corners}) {
            original.copyTo(frame);
            check(rt::mask_phi(frame, mode) == 4 && cv::norm(frame, original, cv::NORM_INF, disc) == 0,
                  "pixel-exact protected disc including its boundary on non-contiguous input");
            check(cv::norm(padded, original_padding, cv::NORM_INF, guard) == 0,
                  "masking never writes outside the borrowed image");
        }
        frame.setTo(cv::Scalar::all(0));
        frame.setTo(cv::Scalar::all(255), disc);
        const auto rim_only = frame.clone();
        check(rt::mask_phi(frame) == 0 && cv::norm(frame, rim_only) == 0,
              "bright circular FOV boundary alone is not PHI");
    }
    for (cv::Size size : {cv::Size(1,1), cv::Size(2,2), cv::Size(3,3), cv::Size(2,80), cv::Size(80,2)}) {
        cv::Mat tiny(size, CV_8UC3, cv::Scalar::all(255));
        const auto original = tiny.clone();
        check(rt::mask_phi(tiny) == 0 && cv::norm(tiny, original) == 0,
              "sub-corner images have no text evidence");
        check(rt::mask_phi(tiny, rt::PhiMode::Corners) == 0 && cv::norm(tiny, original) == 0,
              "sub-corner images cannot overwrite the protected FOV");
    }
    check(rt::parse_phi_mode("auto") == rt::PhiMode::Auto &&
          rt::parse_phi_mode("corners") == rt::PhiMode::Corners &&
          rt::parse_phi_mode("off") == rt::PhiMode::Off, "all privacy modes parse exactly");
    cv::Mat empty, gray(4,4,CV_8U);
    check(rt::mask_phi(empty, rt::PhiMode::Off) == 0, "off does not access absent pixels");
    expect_throws("empty privacy input", [&]{ rt::mask_phi(empty); });
    expect_throws("non-BGR privacy input", [&]{ rt::mask_phi(gray); });
    expect_throws("unknown privacy setting", []{ rt::parse_phi_mode("invalid"); });
}

void test_mining_gate() {
    const auto probe = [](float score, int gap, int brightness) {
        rt::OpticalFlowTracker tracker(120, 100);
        cv::Mat image(100, 120, CV_8UC3, cv::Scalar::all(brightness));
        cv::Mat gray(100, 120, CV_8UC1, cv::Scalar(120));
        tracker.update({{{35, 35, 60, 60}, score}}, 0, gray, 500, 0, 0, {}, image);
        return tracker.update({}, gap, gray, 500, 0, gap / 25., {}, image);
    };
    const auto hit = probe(.95f, 1, 255);
    check(hit.filtered_noise == 1 && hit.mining_events.size() == 1 &&
          hit.mining_events[0].frame_index == 0, "mine the observed frame, not the rejection frame");
    check(probe(.55f,1,255).mining_events.empty() && probe(.95f,1,120).mining_events.empty() &&
          probe(.95f,2,255).mining_events.empty() && probe(.95f,50,255).mining_events.empty(),
          "weak, dark and skipped samples excluded");
}

void test_mining_writer() {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / ("rt-miner-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!fs::create_directory(root)) throw std::runtime_error("temp directory collision");
    struct Cleanup { fs::path p; ~Cleanup(){ std::error_code ec; fs::remove_all(p, ec); } } cleanup{root};
    cv::Mat frame(64, 80, CV_8UC3);
    rt::TrackerFrame t;
    rt::HardExampleMiner off;
    off.observe({}, t, 0);
    off.finish();
    check(fs::is_empty(root) && off.stats().mined == 0 && off.stats().dropped == 0 && off.stats().errors == 0,
          "default-disabled miner neither accesses pixels nor creates output");
    rt::HardExampleMiner miner((root / "cases").string());
    for (int i = 0; i < 3; ++i) {
        t.frame_index = i;
        frame.setTo(cv::Scalar::all(20 + i));
        if (i == 2) t.mining_events.push_back({rt::MiningEvent::Kind::Transient, 3, 1, .95f, {}});
        off.observe(frame, t, 0);
        miner.observe(frame, t, 0);
    }
    frame.setTo(cv::Scalar::all(99));
    miner.finish(); miner.finish();
    check(off.stats().mined == 0 && miner.stats().mined == 1 &&
          miner.stats().dropped == 0 && miner.stats().errors == 0, "opt-in and drain exactly once");
    if (!miner.stats().mined) return;
    const auto path = fs::directory_iterator(root / "cases")->path();
    int pixel = 20;
    for (const auto* name : {"before.png", "current.png", "after.png"}) {
        const auto sample = cv::imread((path / name).string());
        check(!sample.empty() && cv::norm(sample, cv::Mat(frame.size(), frame.type(), cv::Scalar::all(pixel)),
                                         cv::NORM_INF) == 0, "writer owns all pixels in all three frames");
        ++pixel;
    }
    rt::HardExampleMiner broken((path / "metadata.json").string());
    t.mining_events = {{rt::MiningEvent::Kind::GalleryRecovery, 3, 2, .95f, {}}};
    broken.observe(frame, t, 0);
    broken.finish();
    check(broken.stats().errors == 1 && !broken.stats().mined, "failed final write is not a saved case");

    const auto read_metadata = [](const fs::path& directory) {
        std::ifstream stream(directory / "metadata.json");
        return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
    };
    const auto saved_metadata = read_metadata(path);
    check(saved_metadata.find("\"before\":{\"frame_index\":0,") != std::string::npos &&
          saved_metadata.find("\"current\":{\"frame_index\":1,") != std::string::npos &&
          saved_metadata.find("\"after\":{\"frame_index\":2,") != std::string::npos,
          "transient metadata names the observed frame and its actual neighbors");

    const auto recoveries = root / "recoveries";
    rt::HardExampleMiner recovery(recoveries.string());
    t = {};
    for (int i = 0; i < 2; ++i) {
        t.frame_index = 10 + i;
        t.mining_events = {{rt::MiningEvent::Kind::GalleryRecovery, i, t.frame_index, .95f, {}}};
        frame.setTo(cv::Scalar::all(30 + i));
        recovery.observe(frame, t, i + 1);
    }
    frame.setTo(cv::Scalar::all(99));
    recovery.finish();
    recovery.observe(frame, t, 0);
    recovery.finish();
    check(recovery.stats().mined == 2 && recovery.stats().errors == 0 && recovery.stats().dropped == 0,
          "finish flushes EOF recovery once and ignores subsequent observations");
    int recovery_cases = 0;
    for (const auto& entry : fs::directory_iterator(recoveries)) {
        const auto metadata = read_metadata(entry.path());
        const bool first = metadata.find("\"current\":{\"frame_index\":10,\"phi_masked_regions\":1,") != std::string::npos;
        check(metadata.find("\"event\":\"hsv_gallery_recovery\"") != std::string::npos,
              "recovery event type is persisted");
        check(first ? metadata.find("\"before\":null") != std::string::npos &&
                      metadata.find("\"after\":{\"frame_index\":11,") != std::string::npos &&
                      !fs::exists(entry.path() / "before.png") :
                      metadata.find("\"current\":{\"frame_index\":11,\"phi_masked_regions\":2,") != std::string::npos &&
                      metadata.find("\"before\":{\"frame_index\":10,") != std::string::npos &&
                      metadata.find("\"after\":null") != std::string::npos &&
                      !fs::exists(entry.path() / "after.png"),
              "stream endpoints explicitly omit unavailable neighboring frames");
        for (const auto* name : {"before.png", "current.png", "after.png"}) {
            const auto file = entry.path() / name;
            if (!fs::exists(file)) continue;
            const int expected = std::string_view(name) == "current.png" ? (first ? 30 : 31) : (first ? 31 : 30);
            const auto sample = cv::imread(file.string());
            check(!sample.empty() && cv::norm(sample, cv::Mat(frame.size(), frame.type(), cv::Scalar::all(expected)),
                                             cv::NORM_INF) == 0,
                  "pending recovery and EOF drain retain independent pixel ownership");
        }
        ++recovery_cases;
    }
    check(recovery_cases == 2, "both recovery directories are complete");

    const auto stale_root = root / "stale-event";
    rt::HardExampleMiner stale(stale_root.string());
    t = {};
    t.frame_index = 4;
    stale.observe(frame, t, 0);
    t.frame_index = 9;
    t.mining_events = {{rt::MiningEvent::Kind::Transient, 1, 5, .95f, {}}};
    stale.observe(frame, t, 0);
    stale.finish();
    check(stale.stats().dropped == 1 && stale.stats().mined == 0 && stale.stats().errors == 0 &&
          !fs::exists(stale_root), "missing transient source is dropped instead of substituting a different frame");

    const auto pressure_root = root / "pressure";
    rt::HardExampleMiner pressure(pressure_root.string());
    t = {};
    constexpr int batches = 4, events_per_batch = 12, accepted_per_batch = 8;
    for (int batch = 0; batch < batches; ++batch) {
        t.frame_index = batch;
        t.mining_events.clear();
        for (int event = 0; event < events_per_batch; ++event)
            t.mining_events.push_back({rt::MiningEvent::Kind::GalleryRecovery,
                                      batch * events_per_batch + event, batch, .95f, {}});
        pressure.observe(frame, t, 0);
    }
    const auto before_finish = pressure.stats();
    pressure.finish();
    const auto drained = pressure.stats();
    check(before_finish.dropped >= batches * (events_per_batch - accepted_per_batch),
          "pending recovery capacity is bounded even when one frame emits many events");
    check(drained.errors == 0 && drained.dropped == before_finish.dropped &&
          drained.mined + drained.dropped == batches * events_per_batch,
          "finish drains all accepted queue and pending work without further drops");
    int complete_cases = 0;
    for (const auto& entry : fs::directory_iterator(pressure_root)) {
        check(entry.path().extension() != ".part" && fs::exists(entry.path() / "metadata.json") &&
              fs::exists(entry.path() / "current.png"), "drained cases are atomically complete");
        ++complete_cases;
    }
    check(complete_cases == drained.mined, "drained stats match completed directories");

    const auto cleanup_root = root / "partial-failure";
    rt::HardExampleMiner partial(cleanup_root.string());
    t = {};
    partial.observe(frame, t, 0);
    ++t.frame_index;
    t.mining_events = {{rt::MiningEvent::Kind::GalleryRecovery, 1, 1, .95f, {}}};
    cv::Mat unsupported(frame.size(), CV_8UC2, cv::Scalar::all(7));
    partial.observe(unsupported, t, 0);
    partial.finish();
    check(partial.stats().errors == 1 && partial.stats().mined == 0 && fs::is_empty(cleanup_root),
          "encoding failure removes metadata and the entire partial case directory");
}

void test_fast_jpeg_encoder() {
    constexpr int width = 64;
    constexpr int height = 48;
    cv::Mat image(height, width, CV_8UC3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            image.at<cv::Vec3b>(y, x) = cv::Vec3b(
                static_cast<std::uint8_t>((x * 3 + y) & 0xff),
                static_cast<std::uint8_t>((x + y * 5) & 0xff),
                static_cast<std::uint8_t>((x * 7 + y * 11) & 0xff));
        }
    }

    rt::FastJpegEncoder encoder(75);
    std::vector<std::uint8_t> encoded;
    check(encoder.encode(image, encoded), "FastJpegEncoder must encode a BGR image");
    check(encoded.size() >= 4 && encoded[0] == 0xff && encoded[1] == 0xd8 &&
              encoded[encoded.size() - 2] == 0xff && encoded.back() == 0xd9,
          "JPEG output must have SOI and EOI markers");
    const cv::Mat decoded = cv::imdecode(encoded, cv::IMREAD_COLOR);
    check(!decoded.empty() && decoded.cols == width && decoded.rows == height,
          "JPEG output must decode to the source dimensions");

    const std::size_t stride = static_cast<std::size_t>(width * 3 + 16);
    std::vector<std::uint8_t> strided(static_cast<std::size_t>(height) * stride, 0);
    for (int y = 0; y < height; ++y) {
        std::memcpy(strided.data() + static_cast<std::size_t>(y) * stride,
                    image.ptr(y), static_cast<std::size_t>(width) * 3);
    }
    std::vector<std::uint8_t> strided_encoded;
    check(encoder.encode_bgr(strided.data(), width, height, stride, strided_encoded),
          "FastJpegEncoder must accept a strided BGR view");
    check(!strided_encoded.empty(), "strided JPEG output must not be empty");
    check(!encoder.encode(cv::Mat(), encoded), "empty images must be rejected by JPEG encoder");
    check(!encoder.encode_bgr(nullptr, width, height, stride, encoded),
          "null BGR data must be rejected by JPEG encoder");
}

void test_execution_profiler_perfetto_export() {
    rt::ExecutionProfiler profiler(2);
    profiler.record("first", "pipeline", 100, 125, 1);
    profiler.record("quote\"line", "quality", 200, 220, 2);
    profiler.record("last", "pipeline", 300, 315, 3);
    check(profiler.event_count() == 2, "profiler must retain only the fixed-capacity tail");
    const std::string json = profiler.export_chrome_trace_json();
    check(json.find("\"traceEvents\":[") != std::string::npos &&
              json.find("\"name\":\"quote\\\"line\"") != std::string::npos &&
              json.find("\"name\":\"last\"") != std::string::npos &&
              json.find("\"name\":\"first\"") == std::string::npos &&
              json.find("\"ph\":\"X\"") != std::string::npos &&
              json.find("\"dur\":20") != std::string::npos,
          "profiler must export escaped Chrome Trace / Perfetto events");

    const auto path = std::filesystem::temp_directory_path() /
                      "endoscope_rt_engine_perfetto_test.json";
    profiler.export_chrome_trace_json(path.string());
    std::ifstream input(path, std::ios::binary);
    const std::string file_json((std::istreambuf_iterator<char>(input)),
                                std::istreambuf_iterator<char>());
    check(input.good() || input.eof(), "profiler trace file must be readable");
    check(file_json == json, "file and in-memory trace exports must match");
    input.close();
    std::filesystem::remove(path);
    profiler.reset();
    check(profiler.event_count() == 0 &&
              profiler.export_chrome_trace_json().find("\"traceEvents\":[]") != std::string::npos,
          "profiler reset must clear the trace ring");
}

void test_frame_packet_p3_metadata() {
    rt::FramePacket packet;
    RtTelemetryP8 p8{};
    std::copy_n("FFmpeg-CPU", 10, p8.demuxer_backend);
    std::copy_n("libx264", 7, p8.video_encoder_backend);
    p8.pts_us = 280000;
    p8.demux_ms = 0.125;
    p8.media_decode_ms = 0.5;
    p8.sws_ms = 0.25;
    auto& snapshot = p8.p7.p6;
    auto& telemetry = snapshot.p5.p4.p2.qc;
    telemetry.base.frame_index = 7;
    telemetry.base.frame_gap = 1;
    telemetry.base.last_total_ms = 42.5;
    telemetry.base.last_decode_ms = 1.0;
    telemetry.base.last_quality_ms = 2.0;
    telemetry.base.last_preprocess_ms = 3.0;
    telemetry.base.last_infer_ms = 30.0;
    telemetry.base.last_postprocess_ms = 4.0;
    telemetry.base.last_tracker_ms = 1.5;
    telemetry.optical_modality = 1;
    telemetry.nice_type = 2;
    telemetry.nice_confidence = 0.875f;
    telemetry.jpeg_encode_ms = 1.25;
    auto& refinement = snapshot.p5.p4.p2.refinement;
    refinement.governor_level = 1;
    refinement.stage2_runs = 4;
    const std::vector<RtTrackInfo> tracks;
    const std::vector<RtFlowVec> flows;
    const std::vector<std::uint8_t> jpeg{0xff, 0xd8, 0xff, 0xd9};
    packet.pack(p8, tracks, flows, "CPUExecutionProvider", true,
                2, jpeg, 1.25);
    const RtPacketView view = packet.view();
    const std::string header(reinterpret_cast<const char*>(view.data + 8),
                             static_cast<std::size_t>(view.header_bytes));
    check(view.size_bytes == 8 + view.header_bytes + view.jpeg_bytes &&
              view.jpeg_bytes == static_cast<int32_t>(jpeg.size()),
          "RTFR packet view must report header and JPEG sizes");
    check(header.find("\"jpeg_encode_ms\":1.250000") != std::string::npos &&
              header.find("\"optical_modality\":1") != std::string::npos &&
              header.find("\"nice_type\":2") != std::string::npos &&
              header.find("\"nice_confidence\":0.875") != std::string::npos,
          "RTFR header must carry JPEG, modality and NICE metadata");
    check(header.find("\"demuxer_backend\":\"FFmpeg-CPU\"") != std::string::npos &&
              header.find("\"hw_decode_active\":false") != std::string::npos &&
              header.find("\"video_encoder_backend\":\"libx264\"") != std::string::npos &&
              header.find("\"pts_us\":280000") != std::string::npos &&
              header.find("\"demux_ms\":0.125") != std::string::npos &&
              header.find("\"media_decode_ms\":0.5") != std::string::npos &&
              header.find("\"sws_ms\":0.25") != std::string::npos,
          "RTFR header must carry actual media backends and presentation timing");
}

void test_optical_modality_and_nice() {
    const cv::Mat wli(64, 64, CV_8UC3, cv::Scalar(30, 40, 150));
    const cv::Mat nbi(64, 64, CV_8UC3, cv::Scalar(180, 180, 30));
    rt::OpticalModalityDetector detector;
    check(detector.observe(wli).modality == 0, "red-dominant WLI sample must classify as WLI");
    check(detector.observe(nbi).modality == 1, "blue-green NBI sample must classify as NBI");
    for (int i = 0; i < 4; ++i) {
        check(detector.update(nbi) == 0, "auto modality must hold until hysteresis is met");
    }
    check(detector.update(nbi) == 1 && detector.stable_modality() == 1,
          "auto modality must switch to NBI after stable observations");
    detector.set_mode(rt::OpticalModalityMode::Wli);
    check(detector.update(nbi) == 0, "forced WLI mode must override image routing");
    detector.set_mode(rt::OpticalModalityMode::Nbi);
    check(detector.update(wli) == 1, "forced NBI mode must override image routing");
    check(std::string(rt::optical_modality_name(detector.stable_modality())) == "NBI",
          "NBI modality name must be stable");

    const cv::Mat type1(64, 64, CV_8UC3, cv::Scalar(80, 70, 70));
    cv::Mat type2(64, 64, CV_8UC3);
    for (int y = 0; y < type2.rows; ++y) {
        for (int x = 0; x < type2.cols; ++x) {
            type2.at<cv::Vec3b>(y, x) = ((x + y) & 1)
                ? cv::Vec3b(10, 20, 190) : cv::Vec3b(90, 100, 255);
        }
    }
    const auto nice1 = rt::classify_nbi_nice(type1, {0, 0, type1.cols, type1.rows});
    const auto nice2 = rt::classify_nbi_nice(type2, {0, 0, type2.cols, type2.rows});
    check(nice1.type == static_cast<int>(rt::NiceType::Type1) && nice1.confidence > 0.0f,
          "low-contrast NBI sample must classify as NICE Type 1");
    check(nice2.type == static_cast<int>(rt::NiceType::Type2) &&
              nice2.confidence >= 0.50f && nice2.confidence <= 0.99f,
          "textured brown NBI sample must classify as NICE Type 2");
}

void test_ring_basic_overwrite() {
    rt::LockFreeSpscRing<int, 4> ring;
    for (int value = 10; value <= 40; value += 10) {
        const auto overwritten = ring.publish(value);
        check(!overwritten.has_value(), "fresh ring slot must not overwrite");
    }
    const auto overwritten = ring.publish(50);
    check(overwritten.has_value() && overwritten.value() == 10,
          "full ring must overwrite the oldest ready slot");
    check(ring.overwritten_count() == 1, "overwrite counter must equal one");
    check(ring.published_count() == 5, "published counter must equal five");

    const auto acquired = ring.try_acquire_latest();
    check(acquired.value.has_value() && acquired.value.value() == 50,
          "consumer must acquire the newest frame");
    check(acquired.skipped_count == 3, "consumer must skip three stale frames");
    check(ring.skipped_count() == 3, "skipped counter must equal three");
    std::vector<int> skipped(acquired.skipped.begin(),
                             acquired.skipped.begin() +
                                 static_cast<std::ptrdiff_t>(acquired.skipped_count));
    std::sort(skipped.begin(), skipped.end());
    check((skipped == std::vector<int>{20, 30, 40}),
          "skipped slots must contain stale frames in age order");
    ring.release();

    const auto empty = ring.try_acquire_latest();
    check(!empty.value.has_value(), "released ring must have no ready frame");
}

void test_ring_wait_wakes_producer() {
    rt::LockFreeSpscRing<int, 4> ring;
    std::thread producer([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        ring.publish(77);
    });
    const auto acquired = ring.wait_acquire_latest();
    check(acquired.value.has_value() && acquired.value.value() == 77,
          "parked consumer must wake on publish");
    ring.release();
    producer.join();
}

void test_ring_concurrent_accounting() {
    constexpr int kItems = 120000;
    rt::LockFreeSpscRing<int, 4> ring;
    std::atomic<int> producer_error{0};
    std::thread producer([&] {
        try {
            for (int value = 1; value <= kItems; ++value) {
                (void)ring.publish(value);
            }
        } catch (...) {
            producer_error.store(1, std::memory_order_release);
        }
        ring.close();
    });

    std::uint64_t consumed = 0;
    std::uint64_t skipped = 0;
    std::uint64_t last = 0;
    bool ordered = true;
    try {
        for (;;) {
            const auto acquired = ring.wait_acquire_latest();
            if (!acquired.value.has_value()) {
                if (ring.closed()) {
                    break;
                }
                continue;
            }
            std::vector<int> stale(acquired.skipped.begin(),
                                   acquired.skipped.begin() +
                                       static_cast<std::ptrdiff_t>(acquired.skipped_count));
            std::sort(stale.begin(), stale.end());
            for (const int value : stale) {
                if (value <= static_cast<int>(last) || value > kItems) {
                    ordered = false;
                }
                last = static_cast<std::uint64_t>(value);
                ++skipped;
            }
            const int value = acquired.value.value();
            if (value <= static_cast<int>(last) || value > kItems) {
                ordered = false;
            }
            last = static_cast<std::uint64_t>(value);
            ++consumed;
            ring.release();
            if (value == kItems) {
                break;
            }
        }
    } catch (...) {
        check(false, "consumer raised an unexpected exception");
    }
    producer.join();

    check(producer_error.load(std::memory_order_acquire) == 0,
          "producer raised an unexpected exception");
    check(ordered, "consumed frame sequence must be strictly increasing");
    check(consumed > 0 && consumed <= static_cast<std::uint64_t>(kItems),
          "consumer count must be within published range");
    check(last == static_cast<std::uint64_t>(kItems),
          "consumer must finish on the newest frame");
    check(ring.published_count() == static_cast<std::uint64_t>(kItems),
          "concurrent published count must equal produced items");
    check(consumed + skipped + ring.overwritten_count() ==
              static_cast<std::uint64_t>(kItems),
          "consumed plus skipped plus overwritten must equal produced items");
    check(ring.skipped_count() == skipped,
          "consumer skipped counter must match observed skipped frames");
}

void test_aligned_arena() {
    rt::AlignedArena arena(3, rt::kOutputElements);
    check(arena.slot_count() == 3, "arena slot count must be preserved");
    std::vector<rt::FrameSlot*> slots;
    for (int i = 0; i < 3; ++i) {
        rt::FrameSlot* slot = arena.try_acquire();
        check(slot != nullptr, "arena must provide configured slot count");
        if (slot == nullptr) {
            return;
        }
        slots.push_back(slot);
        check((reinterpret_cast<std::uintptr_t>(slot->bgr) % 64) == 0,
              "BGR buffer must be 64-byte aligned");
        check((reinterpret_cast<std::uintptr_t>(slot->gray) % 64) == 0,
              "gray buffer must be 64-byte aligned");
        check((reinterpret_cast<std::uintptr_t>(slot->tensor) % 64) == 0,
              "tensor buffer must be 64-byte aligned");
    }
    check(arena.try_acquire() == nullptr, "arena must report exhaustion");
    for (rt::FrameSlot* slot : slots) {
        arena.release(slot);
    }
    check(arena.try_acquire() != nullptr, "released arena slot must be reusable");
}

void test_fused_preprocess_alignment() {
    for (const int image_size : {416, 13}) {
        const std::size_t pixels =
            static_cast<std::size_t>(image_size) * image_size;
        const auto resized = make_pattern(pixels * 3, 7u);
        std::vector<float> avx_output(pixels * 3, 0.0f);
        std::vector<float> ref_output(pixels * 3, 0.0f);
        rt::fused_preprocess_avx2(resized.data(), image_size, avx_output.data());
        rt::fused_preprocess_reference(resized.data(), image_size, ref_output.data());
        const double diff = max_abs_diff(avx_output, ref_output);
        check(diff < 1e-5,
              "AVX2 fused preprocess must match scalar reference for size " +
                  std::to_string(image_size));
        if (diff >= 1e-5) {
            std::cerr << "max_abs_diff=" << diff << '\n';
        }
    }

    const auto bgr = make_pattern(rt::kRgbBytes, 19u);
    std::vector<std::uint8_t> avx_scratch(rt::kResizedRgbBytes, 0);
    std::vector<std::uint8_t> ref_scratch(rt::kResizedRgbBytes, 0);
    std::vector<float> avx_output(rt::kTensorElements, 0.0f);
    std::vector<float> ref_output(rt::kTensorElements, 0.0f);
    rt::fused_preprocess_avx2(bgr.data(), rt::kFrameWidth, rt::kFrameHeight,
                               rt::kImageSize, avx_scratch.data(), avx_output.data());
    rt::fused_preprocess_reference(bgr.data(), rt::kFrameWidth, rt::kFrameHeight,
                                   rt::kImageSize, ref_scratch.data(),
                                   ref_output.data());
    check(max_abs_diff(avx_output, ref_output) < 1e-5,
          "AVX2 resized preprocess must match scalar reference");
}

void test_frame_quality() {
    const auto bgr = make_pattern(rt::kRgbBytes, 3u);
    std::vector<std::uint8_t> gray(rt::kGrayBytes, 0);
    const rt::FrameQuality quality =
        rt::eval_frame_quality(bgr.data(), rt::kFrameWidth, rt::kFrameHeight, gray.data());
    check(std::isfinite(quality.blur_score) && quality.blur_score >= 0.0,
          "blur score must be finite and non-negative");
    check(quality.glare_ratio >= 0.0 && quality.glare_ratio <= 1.0,
          "glare ratio must be in [0, 1]");

    std::vector<std::uint8_t> reference_gray(rt::kGrayBytes, 0);
    std::uint64_t glare_pixels = 0;
    for (std::size_t i = 0; i < rt::kGrayBytes; ++i) {
        const int b = bgr[i * 3];
        const int g = bgr[i * 3 + 1];
        const int r = bgr[i * 3 + 2];
        reference_gray[i] =
            static_cast<std::uint8_t>((77 * r + 150 * g + 29 * b + 128) >> 8);
        const int high = std::max({r, g, b});
        const int low = std::min({r, g, b});
        if (high >= 240 && (high - low) * 4 <= high) {
            ++glare_pixels;
        }
    }
    check(gray == reference_gray, "AVX2 gray buffer must match scalar reference");

    std::int64_t laplacian_sum = 0;
    std::uint64_t laplacian_sum_sq = 0;
    std::uint64_t laplacian_count = 0;
    for (int y = 1; y < rt::kFrameHeight - 1; ++y) {
        for (int x = 1; x < rt::kFrameWidth - 1; ++x) {
            const int value =
                4 * static_cast<int>(reference_gray[static_cast<std::size_t>(y) * rt::kFrameWidth + x]) -
                static_cast<int>(reference_gray[static_cast<std::size_t>(y) * rt::kFrameWidth + x - 1]) -
                static_cast<int>(reference_gray[static_cast<std::size_t>(y) * rt::kFrameWidth + x + 1]) -
                static_cast<int>(reference_gray[static_cast<std::size_t>(y - 1) * rt::kFrameWidth + x]) -
                static_cast<int>(reference_gray[static_cast<std::size_t>(y + 1) * rt::kFrameWidth + x]);
            laplacian_sum += value;
            laplacian_sum_sq += static_cast<std::uint64_t>(value * value);
            ++laplacian_count;
        }
    }
    const double mean = static_cast<double>(laplacian_sum) /
                        static_cast<double>(laplacian_count);
    const double reference_variance =
        static_cast<double>(laplacian_sum_sq) / static_cast<double>(laplacian_count) -
        mean * mean;
    check(std::fabs(quality.blur_score - reference_variance) < 1e-6,
          "AVX2 blur score must match scalar reference");
    check(std::fabs(quality.glare_ratio -
                    static_cast<double>(glare_pixels) /
                        static_cast<double>(rt::kGrayBytes)) < 1e-12,
          "AVX2 glare ratio must match scalar reference");
}

void test_bad_inputs() {
    std::vector<float> tensor(rt::kTensorElements, 0.0f);
    expect_throws("null resized input",
                  [&] { rt::fused_preprocess_avx2(nullptr, rt::kImageSize, tensor.data()); });
    expect_throws("null tensor",
                  [&] { rt::fused_preprocess_avx2(nullptr, rt::kImageSize, nullptr); });
}

void test_execution_provider_fallback_order() {
    check(rt::parse_execution_provider_preference("AUTO") ==
              rt::ExecutionProviderPreference::Auto,
          "EP parser must accept case-insensitive auto");
    check(rt::parse_execution_provider_preference("openvino") ==
              rt::ExecutionProviderPreference::OpenVINO,
          "EP parser must select OpenVINO");
    check(rt::parse_execution_provider_preference("dml") ==
              rt::ExecutionProviderPreference::Dml,
          "EP parser must select DirectML");
    expect_throws("unknown execution provider", [] {
        (void)rt::parse_execution_provider_preference("unknown");
    });

    const std::vector<std::string> providers{
        "CPUExecutionProvider", "DmlExecutionProvider",
        "OpenVINOExecutionProvider"};
    const auto automatic = rt::execution_provider_candidates(
        rt::ExecutionProviderPreference::Auto, providers);
    check(automatic.size() == 3 &&
              automatic[0] == rt::ExecutionProviderPreference::Dml &&
              automatic[1] == rt::ExecutionProviderPreference::OpenVINO &&
              automatic[2] == rt::ExecutionProviderPreference::Cpu,
          "auto EP order must be Dml, OpenVINO, CPU");

    const auto unavailable = rt::execution_provider_candidates(
        rt::ExecutionProviderPreference::OpenVINO,
        {"CPUExecutionProvider"});
    check(unavailable.size() == 1 &&
              unavailable.front() == rt::ExecutionProviderPreference::Cpu,
          "unavailable explicit EP must fall back to CPU");
}

void test_h264_sei_zero_sequences() {
    std::string metadata = "{\"frame_index\":7,\"text\":\"\xe6\x81\xaf\xe8\x82\x89\"}";
    for (int count = 2; count <= 12; ++count) {
        for (int suffix = 0; suffix <= 3; ++suffix) {
            metadata.append(count, '\0');
            metadata.push_back(static_cast<char>(suffix));
        }
    }
    metadata.append(800, 'x');
    const auto encoded = rt::H264SeiCodec::encode(metadata);
    check(encoded.size() > metadata.size() && encoded[4] == 6,
          "SEI must use an Annex-B type 6 NAL");
    check(rt::H264SeiCodec::extract_sei_from_annexb(encoded) == std::vector<std::string>{metadata},
          "SEI must preserve UTF-8 and every zero/EPB byte across extended payload sizes");
    for (std::size_t i = 5; i + 2 < encoded.size(); ++i) {
        check(!(encoded[i] == 0 && encoded[i + 1] == 0 && encoded[i + 2] <= 2),
              "SEI EBSP must escape start-code emulation");
    }
    check(rt::H264SeiCodec::uuid.size() == 16, "user-data UUID must be exactly 16 bytes");
}

void test_h264_sei_mixed_and_avcc() {
    const std::string first = R"({"frame_index":1,"tracks":[{"box":[0.1,0.2,0.3,0.4]}]})";
    const std::string second = R"({"frame_index":2,"physical_diameter_mm":null})";
    std::vector<std::uint8_t> mixed{0, 0, 1, 0x67, 0x64, 0x20, 0x1f, 0x80,
                                    0, 0, 0, 1, 0x68, 0x80};
    const auto a = rt::H264SeiCodec::encode(first), b = rt::H264SeiCodec::encode(second);
    mixed.insert(mixed.end(), a.begin(), a.end());
    mixed.insert(mixed.end(), {0, 0, 1, 0x65, 0x88, 0x80});
    mixed.insert(mixed.end(), b.begin(), b.end());
    mixed.insert(mixed.end(), {0, 0, 0, 1, 0x41, 0x88, 0x80});
    const std::vector<std::string> expected{first, second};
    check(rt::H264SeiCodec::extract_sei_from_annexb(mixed) == expected,
          "mixed SPS/PPS/IDR/P stream must preserve project SEI order");
    for (unsigned width : {1u, 2u, 4u}) {
        std::vector<std::uint8_t> avcc;
        for (const auto nal : rt::split_h264_annexb(mixed)) {
            for (unsigned n = width; n > 0; --n)
                avcc.push_back(static_cast<std::uint8_t>(nal.size() >> ((n - 1) * 8)));
            avcc.insert(avcc.end(), nal.begin(), nal.end());
        }
        check(rt::H264SeiCodec::extract_sei_from_avcc(avcc, width) == expected,
              "fMP4 length-prefixed NALs must restore the same metadata");
        avcc.pop_back();
        expect_throws("truncated AVCC NAL", [&] {
            (void)rt::H264SeiCodec::extract_sei_from_avcc(avcc, width);
        });
    }
    auto unrelated = a;
    unrelated[7] ^= 1;
    check(rt::H264SeiCodec::extract_sei_from_annexb(unrelated).empty(),
          "unregistered data from another UUID must not become project metadata");
    auto truncated = a;
    truncated.resize(9);
    expect_throws("truncated project SEI", [&] {
        (void)rt::H264SeiCodec::extract_sei_from_annexb(truncated);
    });
}

void test_rtp_h264_single_and_fu_a() {
    for (const std::size_t nal_size : {2u, 1188u, 1189u, 6001u}) {
        std::vector<std::uint8_t> au{0, 0, 0, 1, 0x65};
        au.resize(4 + nal_size, 0x55);
        rt::RtpH264Packetizer packetizer({1200, 96, 0x12345678, 65535});
        const auto packets = packetizer.packetize(au, 90000);
        rt::RtpH264Reassembler reassembler;
        std::vector<std::uint8_t> decoded;
        for (std::size_t i = 0; i < packets.size(); ++i) {
            const auto& packet = packets[i];
            check(packet.size() <= 1200 && packet[0] == 0x80 && (packet[1] & 0x7f) == 96,
                  "RTP header and full-datagram MTU");
            check(bool(packet[1] & 0x80) == (i + 1 == packets.size()),
                  "RTP marker must identify the final AU fragment only");
            const auto sequence = static_cast<std::uint16_t>(packet[2] * 256u + packet[3]);
            check(sequence == static_cast<std::uint16_t>(65535u + i), "sequence wrap at uint16 boundary");
            check(reassembler.push(packet, decoded) == (i + 1 == packets.size()),
                  "reassembler must publish only completed access units");
        }
        check(decoded == au, "Single-NAL and multi-MTU FU-A loopback must preserve exact NAL bytes");
        if (nal_size <= 1188) check(packets.size() == 1 && (packets.front()[12] & 31) == 5,
                                    "fitting NAL must not be fragmented");
        else check((packets.front()[12] & 31) == 28 && (packets.front()[13] & 0x80) &&
                   (packets.back()[13] & 0x40), "FU-A start/end and IDR type");
    }
    const auto sei = rt::H264SeiCodec::encode(R"({"frame_index":8})");
    auto au = sei;
    au.insert(au.end(), {0, 0, 0, 1, 0x65, 0x88, 0x80});
    rt::RtpH264Packetizer packetizer;
    rt::RtpH264Reassembler reassembler;
    const auto packets = packetizer.packetize(au, 3600);
    std::vector<std::uint8_t> decoded;
    for (const auto& packet : packets) reassembler.push(packet, decoded);
    check(decoded == au, "SEI and VCL NALs must remain in one marked access unit");
}

void test_rtp_h264_rejects_loss() {
    std::vector<std::uint8_t> au{0, 0, 0, 1, 0x61};
    au.resize(7000, 0x55);
    rt::RtpH264Packetizer packetizer;
    const auto packets = packetizer.packetize(au, 9000);
    rt::RtpH264Reassembler reassembler;
    std::vector<std::uint8_t> decoded;
    reassembler.push(packets[0], decoded);
    expect_throws("missing FU-A sequence", [&] { reassembler.push(packets[2], decoded); });
    check(decoded.empty(), "lost access unit must not leak partial pixels");
    for (const auto& packet : packets) reassembler.push(packet, decoded);
    check(decoded == au, "a valid complete AU must recover after rejected fragment loss");
    auto wrong_version = packets.front();
    wrong_version[0] = 0x40;
    expect_throws("RTP wrong version", [&] { reassembler.push(wrong_version, decoded); });
    auto wrong_timestamp = packets[1];
    wrong_timestamp[7] ^= 1;
    reassembler.push(packets.front(), decoded);
    expect_throws("RTP timestamp changes within FU-A", [&] { reassembler.push(wrong_timestamp, decoded); });
    expect_throws("RTP MTU too small", [] { rt::RtpH264Packetizer invalid({14}); });
}

void test_packet_view() {
    static_assert(std::is_same_v<decltype(RtPacketView::data), const uint8_t*>);
    constexpr auto model = "models/polyp_best.onnx";
    constexpr auto video = "data/test_videos/102.mp4";
    if (!std::filesystem::is_regular_file(model) || !std::filesystem::is_regular_file(video)) {
        std::cout << "[SKIP] packet_view (local model or video not found)\n";
        return;
    }
    std::unique_ptr<void, decltype(&rt_engine_destroy)> owner(
        rt_engine_create(model, 560, 480, 4, 0), rt_engine_destroy);
    void* engine = owner.get();
    if (!engine || rt_engine_set_stream_codec(engine, "mjpeg") != RT_RC_OK ||
        rt_engine_start(engine, video) != RT_RC_OK) {
        throw std::runtime_error(rt_engine_last_error(engine));
    }
    RtPacketView packet{};
    check(rt_engine_poll_latest_packet(engine, nullptr) == RT_RC_ERR_ARGUMENT, "null packet");
    check(rt_engine_poll_latest_packet(engine, &packet) == RT_RC_OK, "no packet before step");
    check(rt_engine_set_jpeg_quality(engine, 101) == RT_RC_ERR_ARGUMENT, "quality range");
    std::set<const uint8_t*> addresses;
    std::vector<uint8_t> saved;
    for (int i = 0; i < 8; ++i) {
        if (rt_engine_step(engine) != RT_RC_OK) {
            throw std::runtime_error(rt_engine_last_error(engine));
        }
        if (!saved.empty()) {
            check(std::equal(saved.begin(), saved.end(), packet.data), "borrow survives publish");
        }
        if (i == 1 || i == 2) continue;
        if (rt_engine_poll_latest_packet(engine, &packet) != RT_RC_NEW_FRAME ||
            !packet.data || packet.header_bytes < 2 || packet.jpeg_bytes < 4 ||
            packet.size_bytes != 8 + packet.header_bytes + packet.jpeg_bytes) {
            throw std::runtime_error("unexpected packet layout");
        }
        const auto* data = packet.data;
        check(std::equal(data, data + 4, "RTFR"), "RTFR magic");
        uint32_t length = 0;
        for (int n = 0; n < 4; ++n) length |= static_cast<uint32_t>(data[4 + n]) << (8 * n);
        check(length == static_cast<uint32_t>(packet.header_bytes), "little endian header length");
        const std::string json(data + 8, data + 8 + packet.header_bytes);
        check(json.front() == '{' && json.back() == '}' &&
              json.find("\"frame_index\":" + std::to_string(i) + ",") != std::string::npos &&
              json.find("\"payload_bytes\":" + std::to_string(packet.jpeg_bytes)) != std::string::npos,
              "frame and payload metadata");
        const auto* jpeg = data + 8 + packet.header_bytes;
        check(jpeg[0] == 0xff && jpeg[1] == 0xd8 && data[packet.size_bytes - 2] == 0xff &&
              data[packet.size_bytes - 1] == 0xd9, "JPEG SOI and EOI");
        addresses.insert(data);
        saved.assign(data, data + packet.size_bytes);
        check(rt_engine_poll_latest_packet(engine, &packet) == RT_RC_OK, "no duplicate packet");
        RtFrameView frame{};
        RtTelemetry t{};
        check(rt_engine_poll_latest_view(engine, &t, nullptr, 0, nullptr, nullptr, 0, nullptr,
                                         &frame) == RT_RC_NEW_FRAME && t.frame_index == i,
              "BGR cursor is independent");
    }
    check(addresses.size() <= 3, "packet buffers are reused");
}

void test_ort_io_binding_cpu() {
    const std::filesystem::path model_path =
        std::filesystem::path("models") / "polyp_best.onnx";
    if (!std::filesystem::is_regular_file(model_path)) {
        std::cout << "[SKIP] ort_io_binding_cpu (model not found)\n";
        return;
    }

    Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "test_cpp_core");
    Ort::SessionOptions options;
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    options.SetIntraOpNumThreads(1);
    options.SetInterOpNumThreads(1);
    options.AppendExecutionProvider_CPU(1);
    Ort::Session session(environment, model_path.c_str(), options);
    Ort::AllocatorWithDefaultOptions allocator;
    const auto input_name = session.GetInputNameAllocated(0, allocator);
    const auto output_name = session.GetOutputNameAllocated(0, allocator);
    const auto input_shape =
        session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    const auto output_shape =
        session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    check(input_shape == std::vector<int64_t>{1, 3, 416, 416},
          "IoBinding test model input shape must be static");
    check(output_shape == std::vector<int64_t>{1, 5, 3549},
          "IoBinding test model output shape must be static");
    if (input_shape != std::vector<int64_t>{1, 3, 416, 416} ||
        output_shape != std::vector<int64_t>{1, 5, 3549}) {
        return;
    }

    constexpr std::size_t input_elements = 3u * 416u * 416u;
    constexpr std::size_t output_elements = 5u * 3549u;
    std::vector<float> input_data(input_elements, 0.0f);
    std::vector<float> output_data(output_elements, 0.0f);
    const auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input = Ort::Value::CreateTensor<float>(
        memory_info, input_data.data(), input_data.size(), input_shape.data(),
        input_shape.size());
    Ort::Value output = Ort::Value::CreateTensor<float>(
        memory_info, output_data.data(), output_data.size(), output_shape.data(),
        output_shape.size());
    Ort::IoBinding binding(session);
    binding.BindInput(input_name.get(), input);
    binding.BindOutput(output_name.get(), output);
    binding.SynchronizeInputs();
    session.Run(Ort::RunOptions{nullptr}, binding);
    binding.SynchronizeOutputs();

    bool finite = true;
    for (const float value : output_data) {
        finite = finite && std::isfinite(value);
    }
    check(finite, "IoBinding output must contain finite values");
    check(std::any_of(output_data.begin(), output_data.end(),
                      [](float value) { return value != 0.0f; }),
          "IoBinding must write to the preallocated output buffer");
}

cv::Mat make_tracker_texture(int width, int height, int shift_x, int shift_y) {
    cv::Mat base(height, width, CV_8UC1);
    cv::RNG rng(static_cast<std::uint64_t>(width) * 9973ULL +
                static_cast<std::uint64_t>(height) * 131ULL + 17ULL);
    rng.fill(base, cv::RNG::UNIFORM, 0, 256);
    cv::GaussianBlur(base, base, cv::Size(9, 9), 2.5);
    const cv::Mat transform = (cv::Mat_<double>(2, 3) << 1.0, 0.0,
                               static_cast<double>(shift_x), 0.0, 1.0,
                               static_cast<double>(shift_y));
    cv::Mat frame;
    cv::warpAffine(base, frame, transform, cv::Size(width, height),
                   cv::INTER_LINEAR, cv::BORDER_REFLECT);
    return frame;
}

void test_optical_flow_tracker_basic() {
    rt::OpticalFlowTracker tracker(rt::kFrameWidth, rt::kFrameHeight);
    const cv::Mat frame = make_tracker_texture(rt::kFrameWidth, rt::kFrameHeight, 0, 0);
    const rt::TrackerFrame tracked = tracker.update(
        {}, 0, frame, 500.0, 0.01, 0.0);
    check(tracked.fov_area > 0.0f, "FOV area must be positive");
    check(tracked.fov_rect.width == static_cast<float>(rt::kFrameWidth) &&
              tracked.fov_rect.height == static_cast<float>(rt::kFrameHeight),
          "full bright frame must map to full FOV");
    check(tracked.confirmed_tracks == 0, "empty detection frame must confirm no tracks");
    check(tracked.filtered_noise == 0, "empty detection frame must filter no noise");
    check(tracked.id_switches == 0, "empty detection frame must not switch ids");
}

void test_optical_flow_tracker_translation_keeps_id() {
    rt::OpticalFlowTracker tracker(rt::kFrameWidth, rt::kFrameHeight);
    constexpr int kStepX = 28;
    constexpr int kStepY = 14;
    constexpr float kBoxX1 = 220.0f;
    constexpr float kBoxY1 = 180.0f;
    constexpr float kBoxWidth = 44.0f;
    constexpr float kBoxHeight = 36.0f;

    int first_id = 0;
    for (int frame_index = 0; frame_index < 6; ++frame_index) {
        const int shift_x = frame_index * kStepX;
        const int shift_y = frame_index * kStepY;
        const cv::Mat frame =
            make_tracker_texture(rt::kFrameWidth, rt::kFrameHeight, shift_x, shift_y);
        rt::TrackDetection detection;
        detection.box = {kBoxX1 + shift_x, kBoxY1 + shift_y,
                         kBoxX1 + shift_x + kBoxWidth,
                         kBoxY1 + shift_y + kBoxHeight};
        detection.score = 0.92f;
        const rt::TrackerFrame tracked = tracker.update(
            {detection}, frame_index, frame, 500.0, 0.01,
            static_cast<double>(frame_index) / 25.0);
        if (frame_index >= 1) {
            check(!tracked.flow_vectors.empty(), "textured translation must produce flow vectors");
            check(std::fabs(tracked.cam_dx - static_cast<float>(kStepX)) <= 3.0f,
                  "optical flow must recover camera x translation");
            check(std::fabs(tracked.cam_dy - static_cast<float>(kStepY)) <= 3.0f,
                  "optical flow must recover camera y translation");
        }
        if (frame_index == 2) {
            first_id = tracked.primary_track_id;
            check(tracked.confirmed_tracks == 1 && first_id > 0,
                  "three consistent hits must confirm one track");
        }
        if (frame_index >= 2) {
            check(tracked.primary_track_id == first_id,
                  "camera translation must preserve the confirmed track id");
            check(tracked.id_switches == 0,
                  "camera translation must not cause id switches");
            check(tracked.coasting_tracks == 0,
                  "observed translated target must not coast");
        }
    }
}

void test_similarity_zoom() {
    const auto base = make_tracker_texture(320, 240, 0, 0);
    rt::OpticalFlowTracker tracker(320, 240);
    const rt::TrackDetection target{{195, 90, 245, 130}, 0.9f};
    for (int i = 0; i < 3; ++i) tracker.update({target}, i, base, 500, 0, i / 25.0);
    cv::Mat zoom;
    cv::warpAffine(base, zoom, cv::getRotationMatrix2D({160, 120}, 2, 1.10), base.size());
    const auto gap = tracker.update({}, 5, zoom, 500, 0, 0.2);
    check(std::abs(gap.cam_scale - 1.10f) < 0.02f && std::abs(gap.cam_dtheta + 0.035f) < 0.01f,
          "recover zoom and rotation from background matches");
    const auto box = gap.tracks.at(0).predicted_box;
    check(std::abs(box.x2 - box.x1 - 55) < 1 && std::abs(box.y2 - box.y1 - 44) < 1 &&
              std::abs((box.x1 + box.x2) / 2 - 225.6f) < 1,
          "off-axis prior must scale once across the entire source gap");
    const auto found = tracker.update({{{198, 85, 253, 129}, 0.88f}}, 6, zoom, 500, 0, 0.24);
    check(found.primary_track_measured && found.primary_track_id == gap.primary_track_id &&
              found.id_switches == 0, "zoom must retain the original ID");
    rt::TrackerOptions few;
    few.max_flow_points = 5;
    rt::OpticalFlowTracker fallback(320, 240, few);
    fallback.update({}, 0, base, 500, 0, 0);
    auto shift = fallback.update({}, 1, make_tracker_texture(320, 240, 4, 0), 500, 0, 0.04);
    check(shift.cam_scale == 1 && shift.cam_dtheta == 0 && std::abs(shift.cam_dx - 4) < 1,
          "fewer than six points use median translation");
}

void test_appearance_reid() {
    const cv::Mat gray(160, 240, CV_8UC1, cv::Scalar(100));
    const cv::Mat red(gray.size(), CV_8UC3, cv::Scalar(40, 50, 190));
    const cv::Mat blue(gray.size(), CV_8UC3, cv::Scalar(190, 60, 40));
    const rt::TrackDetection target{{40, 40, 80, 80}, 0.9f};
    const auto replay = [&](int start, const cv::Mat& color, rt::TrackDetection candidate,
                            bool skip, double blur) {
        rt::TrackerOptions options;
        options.max_flow_points = 0;
        rt::OpticalFlowTracker tracker(240, 160, options);
        for (int i = 0; i < 4; ++i) {
            tracker.update({target}, i, gray, 500, 0, i / 25.0, {}, red);
        }
        for (int i = 4; i < 8; ++i) {
            tracker.update({target}, i, gray, 10, 0, i / 25.0, {}, blue);
        }
        if (!skip) {
            for (int i = 8; i < start; ++i) {
                auto f = tracker.update({}, i, gray, 20, 0, i / 25.0, {}, blue);
                if (i >= 53) check(f.tracks.empty(), "expired tracks must not be visible");
            }
        }
        rt::TrackerFrame result;
        for (int i = start; i < start + 3; ++i) {
            result = tracker.update({candidate}, i, gray, blur, 0, i / 25.0, {}, color);
            if (i < start + 2) check(!result.reid_recoveries, "wait for confirmation");
        }
        return result;
    };
    const auto restored = replay(60, red, target, false, 500);
    check(restored.primary_track_id == 1 && restored.reid_recoveries == 1 &&
              restored.gallery_recoveries == 1 && restored.id_switches == 0 &&
              restored.confirmed_tracks == 1,
          "HSV must recover a confirmed ID after washing without counting a new identity");
    check(restored.mining_events.size() == 1 && restored.mining_events.front().kind ==
          rt::MiningEvent::Kind::GalleryRecovery, "gallery emits one recovery event");
    const auto early = replay(20, red, {{84, 40, 124, 80}, 0.9f}, false, 500);
    check(early.primary_track_id == 1 && early.primary_track_measured &&
              early.reid_recoveries == 1 && early.gallery_recoveries == 0 &&
              early.tracks.size() == 1, "consume the unobserved prior before publishing a recovered ID");
    check(replay(60, blue, target, true, 500).primary_track_id == 2 &&
              replay(60, red, {{180, 40, 220, 80}, 0.9f}, true, 500).primary_track_id == 2 &&
              replay(60, red, target, true, 10).primary_track_id == 2,
          "reject color, position or quality mismatches");
    check(replay(126, red, target, true, 500).reid_recoveries == 1 &&
              replay(127, red, target, true, 500).reid_recoveries == 0,
          "gallery must expire after 75 source frames even on skipped inputs");
}

void test_av15_scheduling() {
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "av15_spin");
    for (const bool spin : {false, true}) {
        auto options = rt::detector_options(2, spin);
        check(options.GetConfigEntry("session.intra_op.allow_spinning") == (spin ? "1" : "0"),
              "wrong ORT intra-op spin policy");
        auto cpu = rt::create_session_bundle(env, "models/polyp_best.onnx", 2,
                                             rt::ExecutionProviderPreference::Cpu, 0, spin);
        check(cpu.session->GetInputCount() == 1 && cpu.host_binding, "CPU session did not initialize");
    }
    rt::LatencyMatrix latency;
    for (int i = 300; i > 0; --i) {
        latency.add_queue_wait(i * 0.25);
        latency.add(2, 4.5);
    }
    double p50, p95;
    latency.queue_wait(p50, p95);
    double matrix[7][3];
    latency.snapshot(matrix);
    check(p50 == 32 && p95 == 61 && matrix[2][1] == 4.5 && matrix[6][1] == 0,
          "queue ranks must wrap independently of operators and E2E");
    latency.reset();
    latency.queue_wait(p50, p95);
    check(p50 == 0 && p95 == 0, "queue samples leaked across sessions");
}

void test_ep_device_selection() {
    using EP = rt::ExecutionProviderPreference;
    const auto explicit_dml = rt::execution_provider_candidates(EP::Dml,
        {"OpenVINOExecutionProvider", "DmlExecutionProvider"});
    check(explicit_dml == std::vector<EP>{EP::Dml, EP::Cpu}, "explicit DML never selects OpenVINO");
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "test_ep_selection");
    expect_throws("negative GPU id", [&] {
        (void)rt::create_session_bundle(env, "unused", 1, EP::Dml, -1);
    });
    const auto path = std::filesystem::path("models/polyp_best.onnx");
    if (std::filesystem::is_regular_file(path)) {
        auto cpu = rt::create_session_bundle(env, path, 1, EP::Cpu);
        check(cpu.host_binding && !cpu.fallback && cpu.device_label.starts_with("CPU:"),
              "CPU session must identify actual host and allow host binding");
    }
}

void test_depth_limits_and_occlusion() {
    rt::RelativeDepthEstimator depth;
    const cv::Rect2f roi(0, 0, 64, 64);
    cv::Mat frame(64, 64, CV_8UC1, cv::Scalar(12));
    check(depth.update(frame, {}, roi, 1, 1, 25).relative_depth == 2.2f, "cap far depth");
    frame.setTo(255);
    check(depth.update(frame, {}, roi, 1, 1, 25).relative_depth == 1, "ignore saturated glare");
    frame.setTo(215);
    frame(cv::Rect(0, 0, 32, 64)).setTo(0);
    const auto near_wall = depth.update(frame, {}, roi, 1, 1, 25);
    check(near_wall.relative_depth >= .45f && near_wall.relative_depth < .8f,
          "ignore dark border and detect wall");
}

void test_axial_motion() {
    const cv::Mat frame(64, 64, CV_8UC1, cv::Scalar(110));
    const auto sample = [&](float scale, int gap) {
        return rt::RelativeDepthEstimator().update(frame, {}, {0, 0, 64, 64}, scale, gap, 25);
    };
    const auto withdrawal = sample(.98f, 1);
    const auto approach = sample(1.02f, 1);
    check(withdrawal.axial_motion_score > 0 && approach.axial_motion_score < 0 &&
          withdrawal.relative_depth > approach.relative_depth, "zoom direction must influence depth");
    check(std::abs(withdrawal.axial_motion_score - sample(.98f * .98f, 2).axial_motion_score) < 1e-4f,
          "normalize divergence by source frame gap");
}

rt::TrackerFrame replay_sweep(int luma, int pixels) {
    rt::OpticalFlowTracker tracker(320, 240);
    rt::TrackerFrame result;
    for (int i = 0; i < 15; ++i) {
        auto frame = make_tracker_texture(320, 240, (i % 2) * pixels, 0);
        frame.convertTo(frame, CV_8U, 1, luma - 128);
        result = tracker.update({}, i, frame, 10, 0, i / 25.0);
    }
    return result;
}

void test_near_wall_jitter() {
    const auto result = replay_sweep(205, 15);
    check(result.raw_withdrawal_status == 2 && result.camera_sweep_px_s > 300 &&
          result.calibrated_sweep_speed < 300 && result.withdrawal_status != 2 &&
          !result.blind_spot_mask, "near-wall jitter must suppress false rapid and radar alerts");
}

void test_far_sweep() {
    const auto result = replay_sweep(40, 9);
    check(result.raw_withdrawal_status != 2 && result.camera_sweep_px_s < 300 &&
          result.calibrated_sweep_speed > 300 && result.withdrawal_status == 2 &&
          result.blind_spot_mask, "far movement must reach rapid and update radar");
}

void test_rapid_sweep() {
    rt::OpticalFlowTracker tracker(320, 240);
    rt::TrackerFrame result;
    for (int i = 0; i < 13; ++i) {
        const auto gray = make_tracker_texture(320, 240, i * 18, 0);
        cv::Mat bgr, measured(gray.size(), CV_8UC1);
        cv::cvtColor(gray, bgr, cv::COLOR_GRAY2BGR);
        const auto q = rt::eval_frame_quality(bgr.data, gray.cols, gray.rows, measured.data);
        result = tracker.update({}, i, measured, i < 4 ? 150 : q.blur_score, q.glare_ratio, i / 25.0);
        if (i < 6) check(result.withdrawal_status != 2, "require sustained blur and speed");
        if (i == 3) check(result.withdrawal_status == 1, "sharp sweep is caution only");
    }
    check(result.withdrawal_status == 2 && std::abs(result.camera_sweep_px_s - 450) < 45,
          "sustained fast blurred motion should trigger rapid");
    const auto still = make_tracker_texture(320, 240, 12 * 18, 0);
    for (int i = 13; i < 21; ++i) result = tracker.update({}, i, still, 500, 0, i / 25.0);
    check(result.withdrawal_status == 0, "clear rapid after stopping");
}

void test_optical_flow_tracker_filters_transient_noise() {
    rt::OpticalFlowTracker tracker(rt::kFrameWidth, rt::kFrameHeight);
    const cv::Mat frame = make_tracker_texture(rt::kFrameWidth, rt::kFrameHeight, 0, 0);
    for (int frame_index = 0; frame_index < 2; ++frame_index) {
        rt::TrackDetection noise;
        noise.box = {150.0f, 150.0f, 180.0f, 180.0f};
        noise.score = 0.85f;
        const rt::TrackerFrame tracked = tracker.update(
            {noise}, frame_index, frame, 500.0, 0.01,
            static_cast<double>(frame_index) / 25.0);
        check(tracked.confirmed_tracks == 0,
              "sub-min-hits detection must not be confirmed");
        check(tracked.tentative_tracks == 1,
              "sub-min-hits detection must stay tentative");
        check(tracked.tracks.empty(),
              "tentative noise must not be exposed in confirmed output");
    }
    const rt::TrackerFrame after_noise = tracker.update(
        {}, 2, frame, 500.0, 0.01, 2.0 / 25.0);
    check(after_noise.confirmed_tracks == 0,
          "dropped transient noise must not leave confirmed tracks");
    check(after_noise.active_tracks == 0, "dropped noise must leave no active output");
    check(after_noise.filtered_noise == 1,
          "dropped transient noise must increment filtered_noise");

    int confirmed_id = 0;
    for (int frame_index = 3; frame_index < 6; ++frame_index) {
        rt::TrackDetection target;
        target.box = {300.0f, 280.0f, 344.0f, 316.0f};
        target.score = 0.91f;
        const rt::TrackerFrame tracked = tracker.update(
            {target}, frame_index, frame, 500.0, 0.01,
            static_cast<double>(frame_index) / 25.0);
        if (frame_index == 5) {
            confirmed_id = tracked.primary_track_id;
            check(tracked.confirmed_tracks == 1 && confirmed_id > 1,
                  "three hit target must confirm with a new id");
            check(tracked.filtered_noise == 1,
                  "confirmed target must not increment filtered noise");
        }
    }
}

void test_optical_flow_tracker_fov_and_morphology() {
    rt::OpticalFlowTracker tracker(rt::kFrameWidth, rt::kFrameHeight);
    cv::Mat frame(rt::kFrameHeight, rt::kFrameWidth, CV_8UC1, cv::Scalar(0));
    const cv::Rect fov_truth(40, 30, 480, 420);
    const cv::Mat texture =
        make_tracker_texture(rt::kFrameWidth, rt::kFrameHeight, 0, 0);
    texture(fov_truth).copyTo(frame(fov_truth));

    rt::TrackDetection detection;
    detection.box = {240.0f, 200.0f, 304.0f, 248.0f};
    detection.score = 0.93f;
    rt::TrackerFrame tracked;
    for (int frame_index = 0; frame_index < 3; ++frame_index) {
        tracked = tracker.update({detection}, frame_index, frame, 500.0, 0.01,
                                 static_cast<double>(frame_index) / 25.0);
    }

    check(std::fabs(tracked.fov_rect.x - 40.0f) <= 1.0f &&
              std::fabs(tracked.fov_rect.y - 30.0f) <= 1.0f &&
              std::fabs(tracked.fov_rect.width - 480.0f) <= 1.0f &&
              std::fabs(tracked.fov_rect.height - 420.0f) <= 1.0f,
          "FOV calibration must ignore black borders");
    check(tracked.confirmed_tracks == 1 && tracked.primary_track_id > 0 &&
              tracked.primary_track_measured,
          "morphology test requires one confirmed measured track");

    const double fov_area = static_cast<double>(tracked.fov_rect.width) *
                            tracked.fov_rect.height;
    const double fov_diag = std::sqrt(
        static_cast<double>(tracked.fov_rect.width) * tracked.fov_rect.width +
        static_cast<double>(tracked.fov_rect.height) * tracked.fov_rect.height);
    const double box_area = 64.0 * 48.0;
    const double expected_norm = box_area / fov_area * 100.0;
    const double expected_diameter =
        std::sqrt(4.0 * box_area / 3.14159265358979323846) / fov_diag * 100.0;
    check(std::fabs(tracked.norm_area_pct - expected_norm) < 1e-3,
          "norm_area_pct must use the calibrated FOV area");
    check(std::fabs(tracked.eq_diameter_pct - expected_diameter) < 1e-3,
          "eq_diameter_pct must use the calibrated FOV diagonal");
    check(std::fabs(tracked.aspect_ratio - (64.0f / 48.0f)) < 1e-3,
          "aspect_ratio must equal width over height");
    check(std::fabs(tracked.fov_area - static_cast<float>(480.0 * 420.0)) <= 250.0f,
          "fov_area must match calibrated bright region");
}

void test_source_frame_age_and_recall() {
    const cv::Mat gray(160, 240, CV_8UC1, cv::Scalar(100));
    const rt::TrackDetection target{{60, 45, 120, 95}, 0.45f};
    rt::TrackerOptions options;
    options.max_age = 15;
    rt::OpticalFlowTracker tracker(gray.cols, gray.rows, options);
    auto update = [&](int index, std::vector<rt::TrackDetection> detections) {
        return tracker.update(detections, index, gray, 500.0, 0.01, index / 25.0);
    };
    const rt::TrackDetection weak{target.box, 0.15f};
    check(update(0, {weak}).tentative_tracks == 0, "weak hits must not start tracks");
    update(1, {target});
    update(2, {target});
    const auto locked = update(3, {target});
    const auto coast = update(18, {});
    check(coast.frame_gap == 15 && coast.coasting_tracks == 1 &&
              !coast.primary_track_measured && coast.tracks.size() == 1 &&
              coast.tracks[0].missed == 15 && coast.tracks[0].age == 17,
          "a gap of 15 source frames must still coast with correct age");
    const auto recalled = update(19, {weak});
    check(recalled.primary_track_measured && recalled.primary_low_conf &&
              recalled.primary_track_id == locked.primary_track_id &&
              recalled.tracks[0].missed == 0 && recalled.id_switches == 0,
          "a low confidence hit after 15 misses must recover the same id");
    update(26, {});
    check(update(35, {}).tracks.empty(), "16 source-frame misses must expire the track");
    update(36, {target});
    update(37, {target});
    const auto next = update(38, {target});
    check(next.id_switches == 1 && next.primary_track_id != locked.primary_track_id,
          "a new confirmation after expiry must count as a switch");
    const auto stale = update(55, {target});
    check(stale.tracks.empty() && stale.tentative_tracks == 1,
          "a single jump over 16 intervening frames must not revive an expired id");
}

void test_coasting_scale_and_distractor() {
    const cv::Mat gray(240, 320, CV_8UC1, cv::Scalar(100));
    rt::OpticalFlowTracker tracker(gray.cols, gray.rows);
    auto observe = [&](int index, float half, float score) {
        return tracker.update({{{140 - half, 120 - half, 140 + half, 120 + half}, score}},
                              index, gray, 500.0, 0.01, index / 25.0);
    };
    observe(0, 48, 0.9f);
    observe(1, 38, 0.9f);
    const auto locked = observe(2, 28, 0.9f);
    observe(3, 21, 0.9f);
    const auto blurred = tracker.update({}, 5, gray, 5.0, 0.0, 5.0 / 25.0);
    check(blurred.is_degraded && blurred.coasting_tracks == 1,
          "motion blur must mark predicted frames degraded");
    const auto coast = tracker.update({{{248, 20, 283, 55}, 0.24f}}, 8, gray,
                                      500.0, 0.5, 8.0 / 25.0);
    check(coast.is_degraded && !coast.primary_track_measured && coast.tracks.size() == 1 &&
              coast.tracks[0].box.x2 - coast.tracks[0].box.x1 >= 20.0f,
          "coasting after a zoom must neither collapse the box nor accept a distractor");
    const auto found = observe(9, 24, 0.32f);
    check(found.primary_track_measured && found.primary_low_conf &&
              found.primary_track_id == locked.primary_track_id,
          "weak detection after a zoom and dropout must recover the original id");
}

void test_clipped_zoom_recovery() {
    const cv::Mat gray(480, 560, CV_8UC1, cv::Scalar(100));
    const rt::TrackDetection large{{210, 340, 414, 480}, 0.9f};
    auto recover = [&](rt::TrackDetection candidate) {
        rt::OpticalFlowTracker tracker(gray.cols, gray.rows);
        for (int i = 0; i < 3; ++i) {
            tracker.update({large}, i, gray, 500, 0, i / 25.0);
        }
        tracker.update({}, 12, gray, 500, 0, 12.0 / 25.0);
        return tracker.update({candidate}, 18, gray, 500, 0, 18.0 / 25.0);
    };
    const rt::BBox small{201, 374, 245, 428};
    const auto found = recover({small, 0.65f});
    check(found.primary_track_id == 1 && found.primary_track_measured &&
              found.tentative_tracks == 0 && found.id_switches == 0,
          "a mostly contained, smaller observation must recover a clipped prediction");
    check(!recover({small, 0.3f}).primary_track_measured,
          "a weak hit must not use the contained zoom gate");
    check(!recover({{216, 383, 224, 390}, 0.9f}).primary_track_measured,
          "a tiny speck inside a large prediction must not recover it");
    check(!recover({{175, 374, 219, 428}, 0.9f}).primary_track_measured,
          "a distractor outside the prediction must not recover it");
}

void test_morphology_ema_and_relative_speed() {
    const cv::Mat gray(160, 240, CV_8UC1, cv::Scalar(100));
    rt::OpticalFlowTracker tracker(gray.cols, gray.rows);
    for (int i = 0; i < 3; ++i) {
        tracker.update({{{70, 50, 110, 90}, 0.9f}}, i, gray, 500, 0, i / 25.0);
    }
    tracker.update({}, 4, gray, 500, 0, 4.0 / 25.0);
    const auto result = tracker.update({{{70, 50, 130, 90}, 0.9f}}, 7, gray,
                                       500, 0, 7.0 / 25.0);
    const double area = (0.7 * 1600 + 0.3 * 2400) * 100.0 / gray.total();
    check(std::fabs(result.norm_area_pct - area) < 1e-4 &&
              std::fabs(result.aspect_ratio - 1.15) < 1e-4,
          "EMA must smooth measured area and aspect ratio, not predictions");
    check(std::fabs(result.velocity_px_s - 15.0) < 0.01,
          "speed must use the 10 px displacement over all five source frames and alpha 0.3");
}

void test_detector_classes() {
    const auto shape = rt::detection_shape({1, 7, 3});
    check(shape.elements() == 21, "detector buffer follows C and N");
    rt::DetectionScratch scratch;
    const float out[] = {100,100,200, 100,100,200, 40,40,30, 30,30,20,
                         .95f,.5f,.4f, .25f,.9f,.3f, .1f,.2f,.99f};
    rt::decode_detections(out, 7, 3, 416, 416, 416, scratch);
    check(scratch.kept.size() == 1 && scratch.forceps.size() == 1 &&
          scratch.forceps.front().score == .9f, "independent NMS, ignore unknown winning classes");
    check(scratch.attenuate_polyps(.5f, .5f) && scratch.kept.empty() && scratch.forceps.front().score == .9f,
          "artifact penalty must reapply the lesion threshold without suppressing forceps");
    rt::decode_detections(out, 5, 3, 416, 416, 416, scratch);
    check(scratch.kept.size() == 2 && scratch.forceps.empty(), "single-class compatibility");
    rt::decode_detections(out, 5, 3, 416, 416, 416, scratch, .96f);
    check(scratch.kept.empty(), "runtime threshold can suppress previously admitted detections");
    rt::decode_detections(out, 5, 3, 416, 416, 416, scratch, .4f);
    check(scratch.kept.size() == 2, "runtime threshold decrease restores detections at inclusive boundary");
    check(scratch.attenuate_polyps(.5f, .2f) && scratch.kept.size() == 2 && scratch.kept.back().score == .2f,
          "scaled lesion at threshold remains with its reduced confidence");
    const float weak[] = {100,100,40,30,.1f};
    rt::decode_detections(weak, 5, 1, 416, 416, 416, scratch, .05f);
    check(scratch.kept.size() == 1, "runtime threshold may decrease below legacy .15 floor");
    bool rejected = false;
    try { rt::detection_shape({1, 4, -1}); } catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "reject invalid static detector shape");
}

void test_scale_calibration() {
    rt::TrackerFrame frame;
    frame.primary_track_id = 4;
    frame.primary_track_measured = true;
    rt::ScaleCalibrator cal;
    auto sample = [&](int index, float px, int area = 1000) {
        frame.frame_index = index;
        return cal.update({}, frame, {}, RT_SEG_ONNX, area, px);
    };
    check(!sample(0, 5).scale_calibrated && !sample(1, 500).scale_calibrated, "reject implausible scales");
    const auto first = sample(2, 70);
    check(first.scale_calibrated && std::abs(first.physical_area_mm2 - 10) < 1e-5 &&
          std::abs(first.physical_diameter_mm - 3.568248) < 1e-5, "calibrated area and equivalent diameter");
    check(std::abs(sample(3, 35).scale_mm_per_px - .125) < 1e-6, "smooth reference fluctuations");
    check(sample(78, 0, 0).scale_calibrated && !sample(78, 0, 0).physical_area_mm2, "hold but no invented mask");
    check(!sample(79, 0).scale_calibrated, "expire after 75 source frames, including skipped frames");
    sample(80, 70);
    frame.primary_track_id = 5;
    check(!sample(81, 0).scale_calibrated, "never transfer scale across lesion IDs");
}

void test_open_forceps() {
    cv::Mat bgr(160, 180, CV_8UC3, cv::Scalar(45,70,130));
    const cv::Scalar metal(205,207,210);
    cv::line(bgr, {40,80}, {110,45}, metal, 4);
    check(!rt::open_jaw_span_px(bgr), "closed jaws are not a reference");
    cv::line(bgr, {40,80}, {110,115}, metal, 4);
    check(std::abs(rt::open_jaw_span_px(bgr) - 70) < 4, "measure tips rather than detector box width");
    bgr.setTo(cv::Scalar(10,10,10));
    cv::circle(bgr, {100,80}, 12, cv::Scalar(255,255,255), -1);
    check(!rt::open_jaw_span_px(bgr), "specular spot is not a reference");
}

void test_segmentation_backend() {
    static_assert(offsetof(RtTelemetryP5, physical) == sizeof(RtTelemetryP4));
    check(rt::AsyncRoiRefiner().backend() == RT_SEG_HEURISTIC_ROI, "default heuristic backend");
    check(rt::AsyncRoiRefiner("", false).backend() == RT_SEG_DISABLED, "explicitly disabled stage");
    const cv::Rect box(20,20,100,100);
    check(rt::padded_roi(box, {0,0,140,140}, RT_SEG_ONNX) == cv::Rect(8,8,124,124), "12 percent padding");
    const std::string path = "models/polyp_seg_lite.onnx";
    if (std::filesystem::exists(path)) {
        rt::RoiSegmenter model(path);
        cv::Mat bgr(140,140,CV_8UC3,cv::Scalar(65,80,150)), component;
        cv::circle(bgr, {70,70}, 49, cv::Scalar(40,50,210), -1);
        const auto mask = model.segment(bgr, box, static_cast<double>(bgr.total()), 198, &component);
        check(model.backend() == RT_SEG_ONNX && mask.pixels == cv::countNonZero(component) &&
              mask.pixels > 0 && mask.contour_count <= 24, "ONNX pixel component and contour");
    }
}

void test_async_roi_mailbox() {
    rt::OverwriteMailbox<int> slot;
    slot.post(std::make_unique<int>(1));
    slot.post(std::make_unique<int>(2));
    check(*slot.wait() == 2 && !slot.take(), "only the latest unconsumed request survives");

    rt::AsyncRoiRefiner worker;
    cv::Mat bgr(160, 200, CV_8UC3, cv::Scalar(60, 80, 140));
    cv::ellipse(bgr, {100, 80}, {44, 30}, 0, 0, 360, {50, 65, 225}, -1);
    cv::circle(bgr, {100, 80}, 4, {255, 255, 255}, -1);
    rt::TrackerFrame frame;
    frame.fov_rect = {0, 0, 200, 160};
    frame.fov_area = 32000;
    frame.fov_diag = std::hypot(200.0f, 160.0f);
    frame.primary_track_id = 7;
    frame.primary_track_measured = true;
    auto& track = frame.tracks.emplace_back();
    track.id = 7;
    track.observed = true;
    track.box = {50, 45, 150, 115};
    worker.update(bgr, frame, 0);  // Tentative: should not occupy the slot.
    track.state = rt::TrackState::Confirmed;
    worker.update(bgr, frame, 0);
    bgr.setTo(cv::Scalar(0));
    auto wait_for_run = [&](int n) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        RtRefinement r{};
        do {
            r = worker.update(bgr, frame, 0);
            if (r.stage2_runs >= n) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } while (std::chrono::steady_clock::now() < deadline);
        return r;
    };
    const auto m = wait_for_run(1);
    check(m.stage2_runs == 1 && m.mask_track_id == 7 && m.contour_count == 24 &&
          std::abs(m.mask_area_pct - 13.0) < 1, "worker must own its crop and publish a complete snapshot");
    for (int i = 0; i < m.contour_count; ++i) {
        check(m.contour_x[i] >= 0.25f && m.contour_x[i] <= 0.75f &&
              m.contour_y[i] >= 0.28f && m.contour_y[i] <= 0.72f, "normalized contour outside box");
    }
    frame.primary_track_id = track.id = 8;
    check(!worker.update(bgr, frame, 0).contour_count, "must not transfer masks between IDs");
    frame.primary_track_id = track.id = 7;
    frame.frame_index = 3;
    check(!worker.update(bgr, frame, 2).contour_count, "degraded mode must suppress masks");
    bgr.setTo(cv::Scalar(60, 80, 140));
    cv::circle(bgr, {100, 80}, 18, {50, 65, 225}, -1);
    const auto next = wait_for_run(2);
    check(next.stage2_runs == 2 && next.mask_frame_index == 3 && next.mask_raw_area_pct > 0 &&
          std::abs(next.mask_area_pct - 0.7 * m.mask_area_pct - 0.3 * next.mask_raw_area_pct) < 1e-4,
          "smooth once per completed mask, not once per poll");
}

void test_pixel_morphology() {
    cv::Mat mask = cv::Mat::zeros(150, 210, CV_8U);
    cv::ellipse(mask, {105, 75}, {90, 60}, 0, 0, 360, 255, -1);
    const double area = cv::countNonZero(mask);
    cv::circle(mask, {5, 5}, 3, 255, -1);
    const auto ellipse = rt::measure_mask(mask, 120000, 500);
    check(std::abs(ellipse.mask_area_pct - area / 1200) < 1e-4 &&
          std::abs(ellipse.mask_eq_diameter_pct - 100 * std::sqrt(4 * area / 3.14159265) / 500) < 1e-4,
          "only pixels in the largest component count");
    check(std::abs(ellipse.bbox_overestimation_pct - (1 - area / mask.total()) * 100) < 1e-4 &&
          ellipse.circularity > 0.80 && ellipse.circularity < 0.92, "ellipse metrics");
    mask.setTo(0);
    for (int x : {45, 105, 165}) cv::circle(mask, {x, 75}, 35, 255, -1);
    const auto lobed = rt::measure_mask(mask, 120000, 500);
    check(lobed.circularity > 0 && lobed.circularity < ellipse.circularity - 0.2 &&
          std::abs(lobed.bbox_overestimation_pct - (1.0 - double(cv::countNonZero(mask)) / mask.total()) * 100) < 1e-4,
          "lobes should lower circularity at the measured foreground area");
    mask.setTo(0);
    check(rt::measure_mask(mask, 120000, 500).contour_count == 0, "empty mask is not a measurement");
}

void test_load_governor() {
    rt::LoadGovernor pid;
    for (int i = 0; i < 12; ++i) pid.observe(40, 0);
    check(pid.level() == 0 && pid.flow_limit(80) == 80, "full precision at low latency");
    bool balanced = false;
    for (int i = 0; i < 15; ++i) {
        if (pid.observe(240, 0) == 1) balanced = pid.flow_limit(80) == 40;
    }
    check(balanced && pid.level() == 2 && pid.mean_ms() == 240, "sustained delay must shed work in steps");
    for (int i = 0; i < 15; ++i) pid.observe(100, 0);
    check(pid.level() == 2, "do not recover above 80 percent");
    for (int i = 0; i < 6; ++i) pid.observe(40, 0);
    check(pid.level() == 1, "recover one level at a time");
    for (int i = 0; i < 6; ++i) pid.observe(40, 0);
    check(pid.level() == 0 && pid.flow_limit(80) == 80, "restore full flow budget");
    for (int i = 0; i < 12; ++i) pid.observe(40, 3);
    check(pid.drop_rate() == 0.75 && pid.level() > 0 && pid.flow_limit(0) == 0,
          "source gaps must trigger load shedding without enabling disabled flow");
}

void test_websocket_handshake_and_frames() {
    check(rt::websocket_accept_key("dGhlIHNhbXBsZSBub25jZQ==") ==
              "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=",
          "RFC 6455 handshake must use SHA-1 and Base64");
    const std::vector<std::uint8_t> payload{'o', 'k'};
    const auto server_frame = rt::encode_server_websocket_frame(0x2, payload.data(), payload.size());
    check(server_frame.size() == 4 && server_frame[0] == 0x82 && server_frame[1] == 2,
          "server binary frame must be FIN and unmasked");

    const std::array<std::uint8_t, 4> mask{1, 2, 3, 4};
    const std::string message = "start";
    std::vector<std::uint8_t> client_frame{0x81, static_cast<std::uint8_t>(0x80 | message.size()),
                                           mask[0], mask[1], mask[2], mask[3]};
    for (std::size_t index = 0; index < message.size(); ++index) {
        client_frame.push_back(static_cast<std::uint8_t>(message[index]) ^ mask[index % 4]);
    }
    rt::WebSocketFrame decoded;
    std::size_t consumed = 0;
    std::string error;
    check(rt::decode_client_websocket_frame(client_frame.data(), client_frame.size(), decoded,
                                            consumed, &error) == rt::WebSocketFrameDecodeResult::Complete &&
              consumed == client_frame.size() && decoded.opcode == 1 && decoded.fin &&
              std::string(decoded.payload.begin(), decoded.payload.end()) == message,
          "masked client text frame must decode exactly once");
    const std::array<std::uint8_t, 2> unmasked{0x81, 0};
    check(rt::decode_client_websocket_frame(unmasked.data(), unmasked.size(), decoded,
                                            consumed, &error) == rt::WebSocketFrameDecodeResult::Invalid,
          "unmasked client frame must be rejected");
}

void test_websocket_frame_lengths() {
    for (const std::size_t length : {0, 125, 126, 65535, 65536}) {
        const auto bytes = make_pattern(length, 3);
        auto wire = rt::encode_server_websocket_frame(2, bytes.data(), bytes.size());
        const std::size_t header = length < 126 ? 2 : length <= 65535 ? 4 : 10;
        check(wire.size() == header + length, "use minimal RFC 6455 length encoding");
        wire[1] |= 0x80;
        wire.insert(wire.begin() + header, 4, 0);
        rt::WebSocketFrame decoded;
        std::size_t consumed = 0;
        check(rt::decode_client_websocket_frame(wire.data(), wire.size() - 1, decoded, consumed) ==
                  rt::WebSocketFrameDecodeResult::Incomplete && !consumed,
              "partial WebSocket frame must wait for the remainder");
        check(rt::decode_client_websocket_frame(wire.data(), wire.size(), decoded, consumed) ==
                  rt::WebSocketFrameDecodeResult::Complete && consumed == wire.size() && decoded.payload == bytes,
              "masked frame must preserve extended lengths");
    }
}

void test_flight_recorder_round_trip() {
    const auto path = std::filesystem::temp_directory_path() / "endoscope_rt_engine_test.rtrec";
    const std::vector<std::uint8_t> first = make_pattern(8 * 8 * 3, 11);
    const std::vector<std::uint8_t> second = make_pattern(8 * 8 * 3, 19);
    {
        rt::FlightRecorder recorder;
        recorder.open(path.string(), 8, 8, 25.0);
        check(recorder.append(1000, first.data(), first.size()), "recorder must enqueue first frame");
        check(recorder.append(1040, second.data(), second.size()), "recorder must enqueue second frame");
        recorder.close();
        check(recorder.frame_count() == 2 && recorder.error().empty(),
              "recorder must drain the asynchronous writer");
    }
    {
        rt::FlightReplay replay;
        replay.open(path.string());
        check(replay.width() == 8 && replay.height() == 8 && std::abs(replay.fps() - 25.0) < 1e-6 &&
                  replay.frame_count() == 2, "replay header must retain source metadata");
        rt::FlightFrame frame;
        check(replay.next(frame) && frame.capture_ts_us == 1000 && frame.payload == first,
              "replay must reproduce the first payload bit-for-bit");
        check(replay.next(frame) && frame.capture_ts_us == 1040 && frame.payload == second,
              "replay must reproduce the second payload bit-for-bit");
        check(!replay.next(frame), "replay must stop at the recorded frame count");
        replay.reset();
        check(replay.next(frame) && frame.payload == first,
              "replay reset must rewind to frame zero");
    }
    {
        std::fstream stream(path, std::ios::in | std::ios::out | std::ios::binary);
        stream.seekp(-1, std::ios::end);
        stream.put(static_cast<char>(second.back() ^ 1));
    }
    {
        rt::FlightReplay replay;
        replay.open(path.string());
        rt::FlightFrame frame;
        check(replay.next(frame), "first frame should still be intact");
        bool rejected = false;
        try {
            replay.next(frame);
        } catch (const std::runtime_error& e) {
            rejected = std::string(e.what()).find("CRC") != std::string::npos;
        }
        check(rejected, "corrupted payload must fail CRC verification");
    }
    std::filesystem::remove(path);
}

void test_clinical_audio_frame_events() {
    rt::ClinicalAudio audio;
    for (double fps : {0.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
        bool rejected = false;
        try { audio.start("synthetic", false, fps); }
        catch (const std::invalid_argument&) { rejected = true; }
        check(rejected, "clinical audio must reject invalid frame duration before startup");
    }
    audio.start("synthetic", false, 25);
    rt::TrackerFrame tracked;
    rt::TrackInfo lesion;
    lesion.id = 7;
    lesion.state = rt::TrackState::Confirmed;
    tracked.tracks.push_back(lesion);
    audio.process(tracked, 0);
    RtTelemetryP10 state{};
    audio.fill(state);
    check(state.acoustic_alerts_played == 1, "first confirmed lesion starts one acoustic cue");
    check(audio.pcm().size() == 1920 && state.av_sync_state == 1,
          "source video interval produces aligned mono48k PCM");
    audio.process(tracked, 40000);
    audio.fill(state);
    check(state.acoustic_alerts_played == 1, "persistent confirmation must not retrigger");
    audio.process(tracked, 240000);
    audio.fill(state);
    check(state.audio_pts_us == 240000 && state.av_sync_offset_ms == 0,
          "source frame gaps advance replay samples without independent timestamp retiming");
    tracked.withdrawal_status = 2;
    tracked.calibrated_sweep_speed = 450;
    audio.process(tracked, 280000);
    audio.fill(state);
    check(state.acoustic_alerts_played == 2, "rapid transition starts pulse cue");
    audio.set_muted(true);
    audio.process(tracked, 320000);
    audio.fill(state);
    check(state.audio_muted == 1 && state.audio_sample_rate == 48000,
          "mute does not disable sampling");
    tracked.withdrawal_status = 1;
    tracked.calibrated_sweep_speed = std::numeric_limits<float>::quiet_NaN();
    audio.process(tracked, INT64_MAX - 50000);
    check(audio.pcm().size() == 1920 && std::all_of(audio.pcm().begin(), audio.pcm().end(),
          [](float sample) { return std::isfinite(sample); }), "extreme pulse time must retain finite PCM");
    audio.stop();
    audio.start("off", false, 25);
    audio.process(tracked, 0);
    audio.fill(state);
    check(state.av_sync_state == 0 && state.audio_sample_rate == 0 && audio.pcm().empty(),
          "off preserves video-only telemetry and no PCM");
}

void test_mucosal_coverage_radar() {
    rt::OpticalFlowTracker tracker(320, 240);
    rt::TrackerFrame result;
    for (int index = 0; index < 5; ++index) {
        const cv::Mat frame = make_tracker_texture(320, 240, index * 18, 0);
        result = tracker.update({}, index, frame, 500.0, 0.01, index / 25.0);
    }
    float total = 0.0f;
    for (const float value : result.quadrant_coverage) {
        check(std::isfinite(value) && value >= 0.0f && value <= 100.0f,
              "mucosal quadrant coverage must remain in [0, 100]");
        total += value;
    }
    check(total > 0.0f, "background optical flow must accumulate radar coverage");
    check(!result.blind_spot_mask, "sharp sweep alone must not raise a blind spot");
    rt::OpticalFlowTracker rapid(320, 240);
    for (int i = 0; i < 13; ++i) {
        const auto frame = make_tracker_texture(320, 240, i * 18, 0);
        result = rapid.update({}, i, frame, 10, 0, i / 25.0);
    }
    check(result.withdrawal_status == 2 && result.blind_spot_mask == 15,
          "fast blurred sweep must flag each under-covered quadrant");
}

}  // namespace

void run_av4_core_tests();
void run_av4_imaging_tests();
void run_av4_network_tests();
void run_av5_osd_tests();
void run_av5_rtp_tests();
void run_av5_audio_tests();
void run_av5_health_tests();
void test_av6_osd();
void run_av6_rtcp_tests();
void test_av6_media_worker();
void test_av7_rtsp();
void test_av7_imaging();
void test_av7_aux_video();
void test_av7_diag();
void test_av8_rtsp();
void test_av8_aac();
void test_av8_clip();
void test_av8_control();
void test_av9_codec_abi();
void test_av9_rtsp();
void test_av9_shm();
void test_av10_hls();
void test_av10_enhancer();
void test_av10_http();
void test_av11_srtp();
void test_av11_hls_variants();
void test_av11_hls_validation();
void test_av11_hls_audio();
void test_av11_http();
void test_av11_p18();
void test_av12_srtcp();
void test_av12_gpu();
void test_av12_eqi();
void test_av13_gpu();
void test_av13_cases();
void test_av13_p20();
void test_av14_yuv();
void test_av14_flow();
void test_av14_schedule();
void test_av16_motion();
void test_av16_vision();
void test_av17_frontend();
void test_av18_osd();
void test_av19_hud();
void test_av22_arena();
void test_av22_watchdog();
void test_av22_blackbox();
void test_av23_sha256();
void test_av23_audit();
void test_av23_camera();
void test_av23_interlock();
void test_av24_tubes();
void test_av24_simd();
void test_av24_roi();
void test_av24_export();
void test_av25_recall();
void test_av25_rejection();
void test_av25_capacity();
void test_av25_cleanliness();
void test_av25_exports();
void test_av26_crc();
void test_av26_wire();
void test_av26_lifecycle();
void test_av27_lumen();
void test_av27_gain();
void test_av27_mask();
void test_av28_withdrawal();
void test_av28_special_phases();
void test_av28_replacement();
void test_av28_multiple_targets();
void test_av28_reports();
void test_av30_exposure();
void test_av30_sparse();
void test_av30_roll();
void test_av30_grade();
void test_av30_exports();
void test_av31_texture();
void test_av31_mask();
void test_av31_simd_flow();
void test_av31_exports();
void test_av32_bands();
void test_av32_noise();
void test_av32_tiers();
void test_av32_freeze();
void test_av33_photometry();
void test_av33_drift();
void test_av34_sequence();
void test_av34_thresholds();
void test_av34_capacity();
void test_av34_competition();
void test_av29_highlight();
void test_av29_freeze_phase();
void test_av29_distance();
void test_av29_reports();
void test_av16_network();
int run_av9_shm_reader(const char* name);

int main(int argc, char** argv) {
    if (argc == 3 && std::string_view(argv[1]) == "--av9-shm-reader")
        return run_av9_shm_reader(argv[2]);
    if (argc == 2 && std::string_view(argv[1]) == "--av5-native-fault") {
        SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
        rt::guard_native_faults([] { RaiseException(EXCEPTION_ACCESS_VIOLATION, 0, 0, nullptr); });
        return 7;
    }
    const std::vector<std::pair<std::string, void (*)()>> tests = {
        {"av3_audio_and_clock", run_av3_audio_tests},
        {"av4_clock_and_transport", run_av4_core_tests},
        {"av4_osd_and_dicom", run_av4_imaging_tests},
        {"av4_network_timeouts", run_av4_network_tests},
        {"av5_fixed_point_osd_and_pip", run_av5_osd_tests},
        {"av5_udp_rtp_and_sdp", run_av5_rtp_tests},
        {"av5_bandpass_zcr_vad", run_av5_audio_tests},
        {"av5_health_abi_and_fault_boundary", run_av5_health_tests},
        {"av6_simd_osd", test_av6_osd},
        {"av6_rtcp_abr", run_av6_rtcp_tests},
        {"av6_async_media_worker", test_av6_media_worker},
        {"av7_rtsp_sessions_and_rtp", test_av7_rtsp},
        {"av7_zero_heap_osd_yuv_and_aux", test_av7_imaging},
        {"av7_auxiliary_pts_and_eof_loop", test_av7_aux_video},
        {"av7_ring_logger_minidump_and_abi", test_av7_diag},
        {"av8_tcp_udp_fanout_auth_and_dual_track", test_av8_rtsp},
        {"av8_aac_rfc3640_packetization", test_av8_aac},
        {"av8_compressed_gop_pretrigger_dvr", test_av8_clip},
        {"av8_p15_runtime_config_and_control", test_av8_control},
        {"av9_sps_parameter_sets_and_p16_abi", test_av9_codec_abi},
        {"av9_rtsp_watchdog_and_nack", test_av9_rtsp},
        {"av9_shared_memory_video", test_av9_shm},
        {"av10_memory_hls_and_cold_output", test_av10_hls},
        {"av10_vascular_output_and_p17_abi", test_av10_enhancer},
        {"av10_http_ranges_and_clip_metadata", test_av10_http},
        {"av11_srtp_vectors_auth_replay", test_av11_srtp},
        {"test_av11_hls_variants", test_av11_hls_variants},
        {"test_av11_hls_validation", test_av11_hls_validation},
        {"test_av11_hls_audio", test_av11_hls_audio},
        {"av11_sei_http_timeline", test_av11_http},
        {"av11_p18_abi", test_av11_p18},
        {"av12_srtcp_control_auth_and_replay", test_av12_srtcp},
        {"av12_gpu_preprocess_parity_and_fallback", test_av12_gpu},
        {"av12_eqi_bounds_and_p19_abi", test_av12_eqi},
        {"av13_planar_gpu_and_ping_pong", test_av13_gpu},
        {"av13_case_catalog_recovery", test_av13_cases},
        {"av13_rolling_latency_and_p20_abi", test_av13_p20},
        {"av14_yuv_tensor", test_av14_yuv},
        {"av14_flow", test_av14_flow},
        {"av14_schedule_and_p21", test_av14_schedule},
        {"av15_spin_and_queue_wait", test_av15_scheduling},
        {"av16_kalman", test_av16_motion},
        {"av16_artifacts_eqi", test_av16_vision},
        {"av17_fused_frontend", test_av17_frontend},
        {"av18_optical_privacy_and_hud", test_av18_osd},
        {"av19_spatial_hud", test_av19_hud},
        {"av22_arena", test_av22_arena},
        {"av22_watchdog", test_av22_watchdog},
        {"av22_blackbox", test_av22_blackbox},
        {"av23_sha256", test_av23_sha256},
        {"av23_audit", test_av23_audit},
        {"av23_camera", test_av23_camera},
        {"av23_interlock", test_av23_interlock},
        {"av24_tubes", test_av24_tubes},
        {"av24_simd", test_av24_simd},
        {"av24_roi", test_av24_roi},
        {"av24_export", test_av24_export},
        {"av25_recall", test_av25_recall},
        {"av25_rejection", test_av25_rejection},
        {"av25_capacity", test_av25_capacity},
        {"av25_cleanliness", test_av25_cleanliness},
        {"av25_exports", test_av25_exports},
        {"av26_crc", test_av26_crc},
        {"av26_wire", test_av26_wire},
        {"av26_lifecycle", test_av26_lifecycle},
        {"av27_lumen", test_av27_lumen},
        {"av27_gain", test_av27_gain},
        {"av27_mask", test_av27_mask},
        {"av28_withdrawal", test_av28_withdrawal},
        {"av28_special_phases", test_av28_special_phases},
        {"av28_replacement", test_av28_replacement},
        {"av28_multiple_targets", test_av28_multiple_targets},
        {"av28_reports", test_av28_reports},
        {"av30_exposure", test_av30_exposure},
        {"av30_sparse", test_av30_sparse},
        {"av30_roll", test_av30_roll},
        {"av30_grade", test_av30_grade},
        {"av30_exports", test_av30_exports},
        {"av31_texture", test_av31_texture},
        {"av31_mask", test_av31_mask},
        {"av31_simd_flow", test_av31_simd_flow},
        {"av31_exports", test_av31_exports},
        {"av32_bands", test_av32_bands},
        {"av32_noise", test_av32_noise},
        {"av32_tiers", test_av32_tiers},
        {"av32_freeze", test_av32_freeze},
        {"av33_photometry", test_av33_photometry},
        {"av33_drift", test_av33_drift},
        {"av34_sequence", test_av34_sequence},
        {"av34_thresholds", test_av34_thresholds},
        {"av34_capacity", test_av34_capacity},
        {"av34_competition", test_av34_competition},
        {"av29_highlight", test_av29_highlight},
        {"av29_freeze_phase", test_av29_freeze_phase},
        {"av29_distance", test_av29_distance},
        {"av29_reports", test_av29_reports},
        {"av16_fec_abr", test_av16_network},
        {"clinical_audio_frame_events", test_clinical_audio_frame_events},
        {"h264_sei_zero_sequences", test_h264_sei_zero_sequences},
        {"h264_sei_mixed_and_avcc", test_h264_sei_mixed_and_avcc},
        {"rtp_h264_single_and_fu_a", test_rtp_h264_single_and_fu_a},
        {"rtp_h264_rejects_loss", test_rtp_h264_rejects_loss},
        {"phi_corners", test_phi_corners},
        {"phi_center_and_stride", test_phi_center_and_stride},
        {"mining_gate", test_mining_gate},
        {"mining_writer", test_mining_writer},
        {"fast_jpeg_encoder", test_fast_jpeg_encoder},
        {"execution_profiler_perfetto_export", test_execution_profiler_perfetto_export},
        {"frame_packet_p3_metadata", test_frame_packet_p3_metadata},
        {"optical_modality_and_nice", test_optical_modality_and_nice},
        {"detector_classes", test_detector_classes},
        {"scale_calibration", test_scale_calibration},
        {"open_forceps", test_open_forceps},
        {"segmentation_backend", test_segmentation_backend},
        {"async_roi_mailbox", test_async_roi_mailbox},
        {"pixel_morphology", test_pixel_morphology},
        {"load_governor", test_load_governor},
        {"ring_basic_overwrite", test_ring_basic_overwrite},
        {"ring_wait_wakes_producer", test_ring_wait_wakes_producer},
        {"ring_concurrent_accounting", test_ring_concurrent_accounting},
        {"aligned_arena", test_aligned_arena},
        {"fused_preprocess_alignment", test_fused_preprocess_alignment},
        {"frame_quality", test_frame_quality},
        {"bad_inputs", test_bad_inputs},
        {"execution_provider_fallback_order", test_execution_provider_fallback_order},
        {"ort_io_binding_cpu", test_ort_io_binding_cpu},
        {"packet_view", test_packet_view},
        {"optical_flow_tracker_basic", test_optical_flow_tracker_basic},
        {"optical_flow_translation_keeps_id", test_optical_flow_tracker_translation_keeps_id},
        {"similarity_zoom", test_similarity_zoom},
        {"appearance_reid", test_appearance_reid},
        {"ep_device_selection", test_ep_device_selection},
        {"depth_limits_and_occlusion", test_depth_limits_and_occlusion},
        {"axial_motion", test_axial_motion},
        {"near_wall_jitter", test_near_wall_jitter},
        {"far_sweep", test_far_sweep},
        {"rapid_sweep", test_rapid_sweep},
        {"optical_flow_transient_noise_filter", test_optical_flow_tracker_filters_transient_noise},
        {"optical_flow_fov_morphology", test_optical_flow_tracker_fov_and_morphology},
        {"source_frame_age_and_recall", test_source_frame_age_and_recall},
        {"coasting_scale_and_distractor", test_coasting_scale_and_distractor},
        {"clipped_zoom_recovery", test_clipped_zoom_recovery},
        {"morphology_ema_relative_speed", test_morphology_ema_and_relative_speed},
        {"websocket_handshake_and_frames", test_websocket_handshake_and_frames},
        {"websocket_frame_lengths", test_websocket_frame_lengths},
        {"flight_recorder_round_trip", test_flight_recorder_round_trip},
        {"mucosal_coverage_radar", test_mucosal_coverage_radar},
    };

    std::cout << std::unitbuf;
    for (const auto& entry : tests) {
        try {
            const int before = failures;
            entry.second();
            std::cout << (before == failures ? "[PASS] " : "[FAIL] ") << entry.first << '\n';
        } catch (const std::exception& error) {
            ++failures;
            std::cerr << "[FAIL] " << entry.first << ": " << error.what() << '\n';
        } catch (...) {
            ++failures;
            std::cerr << "[FAIL] " << entry.first << ": unknown exception\n";
        }
    }

    if (failures != 0) {
        std::cerr << "test_cpp_core: " << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "test_cpp_core: all " << tests.size() << " tests passed\n";
    return 0;
}
