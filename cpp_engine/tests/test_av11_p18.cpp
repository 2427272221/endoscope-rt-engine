#include "rt_c_api.h"
#include "runtime_health.hpp"
#include "../src/frame_packet.hpp"
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>

void test_av11_p18() {
    static_assert(sizeof(RtTelemetryP17) == 1800 && sizeof(RtTelemetryP18) == 1824);
    static_assert(offsetof(RtTelemetryP18, srtp_active) == 1800 &&
                  offsetof(RtTelemetryP18, hls_variant_count) == 1804 &&
                  offsetof(RtTelemetryP18, srtp_protected_packets) == 1808 &&
                  offsetof(RtTelemetryP18, srtp_auth_failures) == 1816);
    RtTelemetryP18 telemetry;
    std::memset(&telemetry, 0, sizeof(telemetry));
    telemetry.srtp_active = 1;
    telemetry.hls_variant_count = 2;
    telemetry.srtp_protected_packets = (1ull << 40) + 7;
    telemetry.srtp_auth_failures = 3;
    const auto health = rt::health_json(telemetry, "paused");
    for (const auto field : {"\"schema_version\":18", "\"srtp_active\":true",
             "\"hls_variant_count\":2", "\"srtp_protected_packets\":1099511627783",
             "\"srtp_auth_failures\":3"})
        if (health.find(field) == std::string::npos) throw std::runtime_error("P18 health lost field width/value");
    rt::FramePacket packet;
    packet.pack(telemetry, {}, {}, "CPU", false, 0, {}, 0, 0, "avc1.42c01e", true);
    const auto json = packet.metadata_json();
    for (const auto field : {"\"srtp_active\":true", "\"hls_variant_count\":2",
             "\"srtp_protected_packets\":1099511627783", "\"srtp_auth_failures\":3"})
        if (json.find(field) == std::string_view::npos) throw std::runtime_error("P18 SEI/RTAV missing transport counters");
    RtFrameView view{};
    if (rt_engine_poll_latest_view_p18(nullptr, &telemetry, nullptr, 0, nullptr, nullptr, 0, nullptr, &view)
            != RT_RC_ERR_ARGUMENT || rt_engine_configure_srtp(nullptr, "") != RT_RC_ERR_ARGUMENT)
        throw std::runtime_error("P18 null engine accepted");
}
