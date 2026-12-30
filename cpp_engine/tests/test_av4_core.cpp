#include "audio_engine.hpp"
#include "av_sync_controller.hpp"
#include "clinical_audio.hpp"
#include "../src/frame_packet.hpp"
#include "osd_compositor.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
void require_av4(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

std::int64_t json_integer(std::string_view json, std::string_view key) {
    const auto token = "\"" + std::string(key) + "\":";
    const auto at = json.find(token);
    require_av4(at != std::string_view::npos, "RTAV is missing an integer field");
    return std::stoll(std::string(json.substr(at + token.size())));
}

void test_file_pts_242_frames() {
    for (const double fps : {25.0, 30000.0 / 1001.0}) {
        rt::ClinicalAudio audio;
        audio.start("auto", false, fps, rt::ClockDomain::FILE_PTS);
        rt::TrackerFrame tracked{};
        std::size_t samples = 0;
        constexpr std::int64_t origin = 17'123'457;
        for (int frame = 0; frame < 242; ++frame) {
            const auto pts = origin + static_cast<std::int64_t>(std::llround(frame * 1e6 / fps));
            const auto schedule = audio.schedule(pts);
            require_av4(schedule.pts_us == pts && !schedule.drop && schedule.wait_us == 0,
                "FILE_PTS is paced or rebased against a wall clock");
            audio.process(tracked, schedule.pts_us);
            RtTelemetryP10 telemetry{};
            audio.fill(telemetry);
            require_av4(std::string_view(telemetry.audio_backend_label) == "synthetic",
                "FILE_PTS auto selected a wall-clock capture device");
            require_av4(telemetry.av_sync_state == 1 && std::abs(telemetry.av_sync_offset_ms) <= 20,
                "242-frame file replay exceeds the 20 ms AV bound");
            require_av4(std::llabs(telemetry.audio_pts_us - pts) <= 21,
                "file audio sample boundary does not follow absolute source PTS");
            const auto first = std::llround(static_cast<long double>(pts - origin) * 48000 / 1e6L);
            const auto end = std::llround((static_cast<long double>(pts - origin) / 1e6L + 1.0L / fps) * 48000);
            require_av4(audio.pcm().size() == static_cast<std::size_t>(end - first),
                "fractional FPS uses accumulated rounded frame sample sizes");
            require_av4(audio.cue_pcm().size() == audio.pcm().size(), "cue bus lost a frame interval");
            samples += audio.pcm().size();
        }
        require_av4(std::llabs(static_cast<std::int64_t>(samples) - std::llround(242 * 48000.0 / fps)) <= 1,
            "fractional FPS PCM accumulated sample drift");
        // A dropped interval must be an O(1) timeline jump, not hours of
        // synthesized microphone samples or a stale audio epoch.
        const std::int64_t jumped = origin + 3'600'000'000LL;
        audio.process(tracked, jumped);
        RtTelemetryP10 telemetry{};
        audio.fill(telemetry);
        require_av4(std::llabs(telemetry.audio_pts_us - jumped) <= 21 &&
                    telemetry.av_sync_state == 1, "dropped source frames leave the audio clock behind");
    }
}

void test_live_schedule_and_rebase() {
    require_av4(rt::AvSyncController::resolve("auto", false) == rt::ClockDomain::FILE_PTS &&
                rt::AvSyncController::resolve("auto", true) == rt::ClockDomain::LIVE_MASTER,
                "automatic clock selection is not source dependent");
    require_av4(rt::AvSyncController::is_live_input("rtsp://camera.local/video") &&
                rt::AvSyncController::is_live_input("udp://127.0.0.1:10000") &&
                !rt::AvSyncController::is_live_input("clip.mp4"), "live source classification is incorrect");
    rt::AvSyncController file;
    require_av4(file.schedule(0, 9'000'000, 40'000).pts_us == 0 &&
                file.schedule(40'000, 9'000'000, 40'000).pts_us == 40'000 &&
                file.schedule(0, 9'000'000, 40'000, true).pts_us == 80'000,
        "explicit FILE_PTS live-loop lost its continuous sample timeline");
    rt::AvSyncController sync;
    sync.reset(rt::ClockDomain::LIVE_MASTER);
    auto scheduled = sync.schedule(5'000'000, 1'000'000, 40'000);
    require_av4(scheduled.pts_us == 1'000'000 && !scheduled.drop, "live source epoch was not translated");
    scheduled = sync.schedule(5'040'000, 1'010'000, 40'000);
    require_av4(scheduled.pts_us == 1'040'000 && scheduled.wait_us == 30'000 && !scheduled.drop,
        "early live video is not paced to the audio master");
    scheduled = sync.schedule(5'080'000, 1'130'000, 40'000);
    require_av4(scheduled.drop && scheduled.wait_us == 0, "late live video is not dropped");
    scheduled = sync.schedule(0, 1'140'000, 40'000, true);
    require_av4(!scheduled.drop && scheduled.pts_us == 1'140'000 && scheduled.wait_us == 0,
        "live-loop discontinuity did not rebase to the current master");
    scheduled = sync.schedule(40'000, 1'150'000, 40'000);
    require_av4(scheduled.pts_us == 1'180'000 && scheduled.wait_us == 30'000,
        "live-loop rebase did not retain the new source cadence");
    scheduled = sync.schedule(20'000, 1'190'000, 40'000);
    require_av4(!scheduled.drop && scheduled.pts_us == 1'190'000,
        "backward sender discontinuity inside a stream was not rebased");
}

void test_timestamp_boundaries() {
    constexpr auto first = std::numeric_limits<std::int64_t>::min();
    constexpr auto last = std::numeric_limits<std::int64_t>::max();
    rt::AvSyncController sync;
    require_av4(sync.schedule(first, 0, 0).pts_us == first &&
                sync.schedule(-1, 0, 0).pts_us == -1 &&
                sync.schedule(first, 0, 0).pts_us == 0 &&
                sync.schedule(first + 40, 0, 0).pts_us == 40,
        "negative file timestamps must not mask a loop or overflow the rebased epoch");
    require_av4(sync.schedule(last, 0, 1).pts_us == last &&
                sync.schedule(0, 0, last, true).pts_us == last,
        "terminal file timestamps must saturate instead of wrapping backwards");
    sync.reset(rt::ClockDomain::LIVE_MASTER);
    sync.schedule(first, 0, 40'000);
    auto frame = sync.schedule(first + 40'000, 10'000, 40'000);
    require_av4(frame.pts_us == 40'000 && frame.wait_us == 30'000 && !frame.drop,
        "negative live source epochs must preserve cadence");
    frame = sync.schedule(last, 50'000, 40'000);
    require_av4(frame.pts_us == 50'000 && frame.wait_us == 0 && !frame.drop,
        "full-width source jump must rebase rather than wrap");
    sync.reset(rt::ClockDomain::LIVE_MASTER);
    sync.schedule(0, 0, 0);
    frame = sync.schedule(last - 1, last, 0);
    require_av4(frame.pts_us == last - 1 && frame.wait_us == 0 && !frame.drop,
        "near-terminal master must not spuriously rebase a synchronized source");
    frame = sync.schedule(0, last, 0, true);
    require_av4(frame.pts_us == last && !frame.drop, "live rebase lost the terminal timestamp");
    frame = sync.schedule(0, first, 0, true);
    require_av4(frame.pts_us == last && frame.wait_us >= 0 && frame.wait_us <= 2'000'000 && !frame.drop,
        "backwards master jump must not wrap the target or produce an unbounded wait");
    for (const auto delta : {-20'001, -20'000, 20'000, 20'001}) {
        sync.reset();
        sync.observe_video(last - 30'000 + delta, 0);
        sync.observe_audio(last - 30'000, 0);
        const auto state = sync.snapshot();
        require_av4(state.av_sync_offset_ms == delta / 1000.0 &&
                    state.av_sync_state == (delta > 20'000 ? 3 : delta < -20'000 ? 2 : 1),
            "large PTS epochs lost microsecond precision at the AV sync threshold");
    }
}

void test_rtav_cue_pcm_roundtrip() {
    rt::AudioEngine engine;
    engine.start("synthetic");
    constexpr std::int64_t origin = 9'000'000;
    std::array<float, 1920> local{};
    std::array<std::int16_t, 1920> cues{};
    engine.render(local, origin, cues, true);
    require_av4(std::any_of(local.begin(), local.end(), [](float v) { return v != 0; }) &&
                std::all_of(cues.begin(), cues.end(), [](auto v) { return v == 0; }),
        "microphone fixture leaked into the network cue bus");
    require_av4(engine.enqueue_cue(rt::AudioCue::Confirmed, origin + 40'000), "cue enqueue failed");
    engine.render(local, origin + 40'000, cues, true);
    require_av4(std::any_of(cues.begin(), cues.end(), [](auto v) { return v > 0; }) &&
                std::any_of(cues.begin(), cues.end(), [](auto v) { return v < 0; }),
        "network cue PCM has no signed waveform");

    RtTelemetryP11 p11{};
    p11.p10.p9.p8.pts_us = origin + 40'000;
    p11.p10.audio_sample_rate = 48000;
    p11.p10.audio_pts_us = origin + 40'000;
    p11.osd_enabled = 1;
    p11.osd_compose_ms = 0.125;
    const std::array<std::uint8_t, 7> h264{0, 0, 0, 1, 0x65, 0x88, 0x80};
    rt::FramePacket packet;
    packet.pack(p11, {}, {}, "CPU", false, 0, h264, 0, 0, "avc1.42C01E", true, {}, cues);
    const auto view = packet.view();
    const auto json = packet.metadata_json();
    require_av4(std::memcmp(view.data, "RTAV", 4) == 0, "H264 PCM envelope lost RTAV magic");
    const auto header_size = static_cast<std::uint32_t>(view.data[4]) |
        (static_cast<std::uint32_t>(view.data[5]) << 8) |
        (static_cast<std::uint32_t>(view.data[6]) << 16) |
        (static_cast<std::uint32_t>(view.data[7]) << 24);
    require_av4(std::cmp_equal(header_size, view.header_bytes) && std::cmp_equal(json_integer(json, "video_bytes"), h264.size()) &&
                std::cmp_equal(json_integer(json, "audio_bytes"), cues.size() * 2) &&
                json_integer(json, "audio_sample_rate") == 48000 &&
                json_integer(json, "audio_pts_us") == origin + 40'000,
        "RTAV explicit video/audio boundaries are incorrect");
    require_av4(std::cmp_equal(json_integer(json, "payload_bytes"), h264.size() + cues.size() * 2) &&
                view.size_bytes == 8 + view.header_bytes + json_integer(json, "payload_bytes") &&
                view.jpeg_bytes == json_integer(json, "payload_bytes"),
        "legacy payload_bytes no longer covers the entire video-plus-audio payload");
    require_av4(json.find("\"clock_domain\":\"FILE_PTS\"") != std::string_view::npos &&
                json.find("\"osd_enabled\":true") != std::string_view::npos,
        "P11 clock/OSD telemetry is absent from RTAV JSON");
    const auto* payload = view.data + 8 + view.header_bytes;
    require_av4(std::equal(h264.begin(), h264.end(), payload), "cue packing corrupts the H264 access unit");
    const auto* pcm = payload + h264.size();
    for (std::size_t i = 0; i < cues.size(); ++i) {
        const auto bits = static_cast<std::uint16_t>(pcm[2 * i] | (std::uint16_t{pcm[2 * i + 1]} << 8));
        require_av4(std::bit_cast<std::int16_t>(bits) == cues[i], "PCM16LE roundtrip changes a signed cue sample");
    }
    engine.set_muted(true);
    engine.render(local, origin + 80'000, cues, true);
    require_av4(std::all_of(cues.begin(), cues.end(), [](auto v) { return v == 0; }) &&
                std::any_of(local.begin(), local.end(), [](float v) { return v != 0; }),
        "mute either leaks cues or suppresses native microphone input");
}

void test_render_copy_source_isolation() {
    cv::Mat source(240, 320, CV_8UC3);
    for (int y = 0; y < source.rows; ++y)
        for (int x = 0; x < source.cols; ++x)
            source.at<cv::Vec3b>(y, x) = cv::Vec3b((x * 7 + y) % 256, (y * 3 + x) % 256, (x + y * 5) % 256);
    const auto before = source.clone();
    cv::Mat gray_before, gray_after;
    cv::cvtColor(source, gray_before, cv::COLOR_BGR2GRAY);
    RtTelemetryP10 telemetry{};
    auto& t = telemetry.p9.p8.p7.p6.p5.p4.p2.qc.base;
    t.frame_width = source.cols;
    t.frame_height = source.rows;
    t.has_frame = 1;
    t.primary_track_id = 7;
    RtTrackInfo track{};
    track.id = 7;
    track.x1 = 80; track.y1 = 70; track.x2 = 160; track.y2 = 150;
    track.observed = 1;
    const std::array<RtTrackInfo, 1> tracks{track};
    auto output = rt::OsdCompositor::compose(source, telemetry, tracks);
    cv::cvtColor(source, gray_after, cv::COLOR_BGR2GRAY);
    require_av4(output.data != source.data && cv::norm(output, source, cv::NORM_INF) > 0,
        "burned OSD does not own an annotated output image");
    require_av4(cv::norm(source, before, cv::NORM_INF) == 0 &&
                cv::norm(gray_before, gray_after, cv::NORM_INF) == 0,
        "OSD changes source pixels consumed by inference, optical flow or mining");
    output.setTo(cv::Scalar());
    require_av4(cv::norm(source, before, cv::NORM_INF) == 0,
        "mutating the encoded render copy changes the source image");
}
} // namespace

void run_av4_core_tests() {
    static_assert(sizeof(RtTelemetryP10) == 936 && sizeof(RtTelemetryP11) == 952);
    static_assert(offsetof(RtTelemetryP11, clock_domain) == sizeof(RtTelemetryP10));
    test_file_pts_242_frames();
    test_live_schedule_and_rebase();
    test_timestamp_boundaries();
    test_rtav_cue_pcm_roundtrip();
    test_render_copy_source_isolation();
}
