#include "h264_sei_codec.hpp"
#include "runtime_health.hpp"
#include "../src/frame_packet.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <stdexcept>

namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
}

void test_av9_codec_abi() {
    static_assert(sizeof(RtTelemetryP15) == 1720 && sizeof(RtTelemetryP16) == 1768);
    static_assert(offsetof(RtTelemetryP16, avc_codec_string) == sizeof(RtTelemetryP15));
    static_assert(offsetof(RtTelemetryP16, rtsp_sessions_reaped) == 1736);
    static_assert(offsetof(RtTelemetryP16, shm_frames_published) == 1760);
    const std::array<std::uint8_t, 5> baseline{0x67, 0x42, 0xc0, 0x1f, 0x80};
    const std::array<std::uint8_t, 5> high{0x67, 0x64, 0x00, 0x28, 0x80};
    require(rt::avc_codec_string_from_sps(baseline) == "avc1.42c01f" &&
        rt::avc_codec_string_from_sps(high) == "avc1.640028", "RFC6381 must reflect actual SPS bytes");
    for (const auto nal : {std::vector<std::uint8_t>{}, {0x67, 0x42}, {0x68, 0x42, 0, 31},
             {0xe7, 0x42, 0, 31}, {0x67, 0x42, 1, 31}}) {
        bool rejected = false;
        try { (void)rt::avc_codec_string_from_sps(nal); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "bad SPS must reject rather than guess codec");
    }
    rt::H264ParameterSets parameters;
    std::vector<std::uint8_t> first{0,0,1,0x67,0x42,0xc0,0x1f,0x80, 0,0,1,0x68,0x80, 0,0,1,0x65,0x88};
    parameters.prepare(first);
    std::vector<std::uint8_t> idr{0,0,1,0x09,0xf0, 0,0,1,0x65,0x99};
    parameters.prepare(idr);
    const auto nals = rt::split_h264_annexb(idr);
    require(nals.size() == 3 && (nals[0][0] & 31) == 7 && (nals[1][0] & 31) == 8 &&
        (nals[2][0] & 31) == 5 && nals[2][1] == 0x99, "every IDR must have cached SPS/PPS before intact VCL");
    auto delta = std::vector<std::uint8_t>{0,0,1,0x41,0x88};
    const auto original = delta;
    parameters.prepare(delta);
    require(delta == original, "inter frame payload must remain unchanged");
    auto missing = std::vector<std::uint8_t>{0,0,1,0x65,0x88};
    bool rejected = false;
    try { rt::H264ParameterSets{}.prepare(missing); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "uncached IDR must not be offered as decodable");

    RtTelemetryP16 p16;
    std::memset(&p16, 0, sizeof(p16));
    std::strcpy(p16.avc_codec_string, "avc1.42c01f");
    p16.rtsp_sessions_reaped = 7;
    p16.rtcp_nack_received = 9;
    p16.rtp_retransmitted_packets = 4294967301ULL;
    p16.shm_frames_published = 4294967302ULL;
    p16.p15.p14.p13.p12.p11.p10.p9.stream_keyframe = 1;
    const auto health = rt::health_json(p16, "paused");
    require(health.find("\"schema_version\":16") != std::string::npos &&
        health.find("\"rtp_retransmitted_packets\":4294967301") != std::string::npos,
        "P16 health must preserve full-width network counters");
    rt::FramePacket packet;
    packet.pack(p16, {}, {}, "CPU", false, 0, idr, 0, 0, p16.avc_codec_string, true);
    const auto json = packet.metadata_json();
    require(json.find("\"avc_codec_string\":\"avc1.42c01f\"") != std::string_view::npos &&
        json.find("\"is_keyframe\":true") != std::string_view::npos &&
        json.find("\"shm_frames_published\":4294967302") != std::string_view::npos,
        "RTAV must expose exact codec, keyframe flag and full-width shared bus counter");
    RtFrameView view{};
    require(rt_engine_poll_latest_view_p16(nullptr, &p16, nullptr, 0, nullptr, nullptr, 0, nullptr, &view) == RT_RC_ERR_ARGUMENT &&
        rt_engine_configure_p16(nullptr, 15, "") == RT_RC_ERR_ARGUMENT, "P16 API must reject null handles");
}
