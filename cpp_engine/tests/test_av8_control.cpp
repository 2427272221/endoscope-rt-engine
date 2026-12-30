#include "rt_c_api.h"
#include "runtime_config.hpp"
#include "runtime_health.hpp"
#include "../src/frame_packet.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
void test_transactions() {
    RtRuntimeConfig current{31u, 0.15f, 450, 1200, 0, -1};
    auto patch = rt::parse_runtime_config_json(R"({"conf_threshold":0.9,"abr_min_kbps":2000,"burn_osd":true})");
    require(!rt::merge_runtime_config(current, patch), "partial ABR update must validate against retained maximum");
    require(current.conf_threshold == 0.15f && current.abr_min_kbps == 450 && current.burn_osd == 0,
        "invalid mixed patch must not commit confidence or flags");
    require(rt::merge_runtime_config(current, rt::parse_runtime_config_json(R"({"abr_max_kbps":3000})")) &&
        rt::merge_runtime_config(current, patch), "compatible sequential ABR updates must commit");
    require(current.abr_min_kbps == 2000 && current.abr_max_kbps == 3000 && current.conf_threshold == 0.9f &&
        rt::runtime_pip_enabled(current), "accepted patch must preserve omitted fields and inherited PiP");
    require(rt::merge_runtime_config(current, rt::parse_runtime_config_json(R"({"pip_enabled":false,"burn_osd":false})")) &&
        !rt::runtime_pip_enabled(current), "explicit PiP and OSD updates must override inherited state");
    patch = {RT_CONFIG_CONF_THRESHOLD | RT_CONFIG_BURN_OSD,
        std::numeric_limits<float>::quiet_NaN(), 0, 0, 1, 0};
    require(!rt::merge_runtime_config(current, patch) && current.burn_osd == 0 && current.conf_threshold == 0.9f,
        "NaN confidence must reject the entire patch");
    patch.conf_threshold = std::numeric_limits<float>::infinity();
    require(!rt::merge_runtime_config(current, patch), "infinite confidence is invalid");
    for (const auto json : {R"({"conf_threshold":-0.1})", R"({"conf_threshold":1.1})",
        R"({"abr_min_kbps":63})", R"({"abr_max_kbps":100001})", R"({"abr_max_kbps":1999})",
        R"({"burn_osd":2})", R"({"pip_enabled":-1})"}) {
        require(!rt::merge_runtime_config(current, rt::parse_runtime_config_json(json)),
            "out-of-contract values must not commit");
    }
    patch = {};
    patch.mask = 32u;
    require(!rt::merge_runtime_config(current, patch), "unknown mask bits must not be silently accepted");
    for (const auto json : {R"({"conf_threshold":0})", R"({"conf_threshold":1})"})
        require(rt::merge_runtime_config(current, rt::parse_runtime_config_json(json)), "inclusive confidence endpoints must work");
}
void test_json_boundary() {
    for (const std::string_view json : {"", "[]", "null", "{}junk", "{,}", "{\"burn_osd\":}",
        "{\"burn_osd\":true,}", "{\"unknown\":1}", "{\"burn_osd\":true,\"burn_osd\":false}",
        "{\"conf_threshold\":NaN}", "{\"conf_threshold\":Infinity}", "{\"conf_threshold\":.5}",
        "{\"conf_threshold\":01}", "{\"conf_threshold\":1.}", "{\"conf_threshold\":1e}",
        "{\"abr_min_kbps\":450.5}", "{\"abr_min_kbps\":2147483648}", "{\"burn_osd\":\"true\"}"}) {
        bool rejected = false;
        try { (void)rt::parse_runtime_config_json(json); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "HTTP runtime parser must reject malformed, duplicate or unknown fields");
    }
    const auto patch = rt::parse_runtime_config_json(" { \"conf_threshold\" : 5e-1, \"burn_osd\" : true, \"pip_enabled\":false } \n");
    require(patch.mask == (RT_CONFIG_CONF_THRESHOLD | RT_CONFIG_BURN_OSD | RT_CONFIG_PIP_ENABLED) &&
        patch.conf_threshold == 0.5f && patch.burn_osd == 1 && patch.pip_enabled == 0,
        "HTTP runtime parser must retain selected values without inventing omitted fields");
}
void test_telemetry_serialization() {
    RtTelemetryP15 telemetry{};
    telemetry.rtsp_tcp_sessions = 2;
    telemetry.rtsp_udp_sessions = 3;
    telemetry.rtsp_audio_packets_sent = 4294967301ULL;
    telemetry.clips_saved_count = 7;
    telemetry.active_conf_threshold = 0.5f;
    const std::string path = "clips\\procedure\"one\n.mp4";
    std::copy(path.begin(), path.end(), telemetry.latest_clip_path);
    const auto health = rt::health_json(telemetry, "ended");
    require(health.find("\"schema_version\":15") != std::string::npos &&
        health.find("\"clips_saved_count\":7") != std::string::npos &&
        health.find("\"rtsp_audio_packets_sent\":4294967301") != std::string::npos &&
        health.find("clips\\\\procedure\\\"one\\u000a.mp4") != std::string::npos,
        "final health must retain 64-bit counters and JSON-escape clip paths");
    rt::FramePacket packet;
    const std::array<std::uint8_t, 4> payload{0x11, 0x22, 0x33, 0x44};
    for (const bool h264 : {false, true}) {
        packet.pack(telemetry, {}, {}, "CPUExecutionProvider", false, 0, payload, 0, 0, {}, h264);
        const auto json = packet.metadata_json();
        require(json.find("\"rtsp_tcp_sessions\":2") != std::string_view::npos &&
            json.find("\"rtsp_udp_sessions\":3") != std::string_view::npos &&
            json.find("\"rtsp_audio_packets_sent\":4294967301") != std::string_view::npos &&
            json.find("\"clips_saved_count\":7") != std::string_view::npos &&
            json.find("\"active_conf_threshold\":0.5") != std::string_view::npos &&
            json.find("clips\\\\procedure\\\"one\\u000a.mp4") != std::string_view::npos,
            "RTAV and RTFR metadata must carry escaped P15 observations");
        require(packet.view().size_bytes == 8 + packet.header_bytes + payload.size() &&
            std::equal(payload.begin(), payload.end(), packet.data.end() - payload.size()),
            "P15 metadata must not change encoded payload bytes or envelope accounting");
    }
}
}

void test_av8_control() {
    static_assert(sizeof(RtTelemetryP14) == 1176 && sizeof(RtTelemetryP15) == 1720);
    static_assert(offsetof(RtTelemetryP15, rtsp_tcp_sessions) == sizeof(RtTelemetryP14));
    static_assert(offsetof(RtTelemetryP15, rtsp_audio_packets_sent) == 1184);
    static_assert(offsetof(RtTelemetryP15, clips_saved_count) == 1192);
    static_assert(offsetof(RtTelemetryP15, active_conf_threshold) == 1200);
    static_assert(offsetof(RtTelemetryP15, latest_clip_path) == 1204);
    static_assert(sizeof(RtRuntimeConfig) == 24 && offsetof(RtRuntimeConfig, conf_threshold) == 4 &&
        offsetof(RtRuntimeConfig, abr_min_kbps) == 8 && offsetof(RtRuntimeConfig, pip_enabled) == 20);
    test_transactions();
    test_json_boundary();
    test_telemetry_serialization();
    require(rt_engine_update_runtime_config(nullptr, nullptr) == RT_RC_ERR_ARGUMENT &&
        rt_engine_configure_p15(nullptr, "", "") == RT_RC_ERR_ARGUMENT &&
        rt_engine_trigger_event_clip(nullptr) == RT_RC_ERR_ARGUMENT,
        "P15 controls must reject null handles before accessing state");
    RtTelemetryP15 telemetry{};
    RtFrameView view{};
    require(rt_engine_poll_latest_view_p15(nullptr, &telemetry, nullptr, 0, nullptr, nullptr, 0, nullptr, &view) == RT_RC_ERR_ARGUMENT,
        "P15 poll must reject a null handle");
}
