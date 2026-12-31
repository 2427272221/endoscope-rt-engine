#include "latency_matrix.hpp"
#include "runtime_health.hpp"
#include "../src/frame_packet.hpp"

#include <limits>
#include <stdexcept>
#include <string>

void test_av13_p20() {
    static_assert(sizeof(RtTelemetryP8) == 768 && sizeof(RtTelemetryP9) == 832 &&
                  sizeof(RtTelemetryP10) == 936 && sizeof(RtTelemetryP11) == 952 &&
                  sizeof(RtTelemetryP12) == 1080 && sizeof(RtTelemetryP13) == 1136 &&
                  sizeof(RtTelemetryP14) == 1176 && sizeof(RtTelemetryP15) == 1720 &&
                  sizeof(RtTelemetryP16) == 1768 && sizeof(RtTelemetryP17) == 1800 &&
                  sizeof(RtTelemetryP18) == 1824 && sizeof(RtTelemetryP19) == 2032 &&
                  sizeof(RtTelemetryP20) == 2272);
    rt::LatencyMatrix matrix;
    auto p = rt::idle_p20("CASE-20261231-0001", 2);
    for (std::size_t stage = 0; stage < 7; ++stage) {
        for (int i = 300; i > 0; --i) matrix.add(stage, stage * 1000.0 + i);
        matrix.add(stage, -1);
        matrix.add(stage, std::numeric_limits<double>::infinity());
    }
    matrix.snapshot(p.latency_ms);
    for (std::size_t i = 0; i < 7; ++i) {
        const auto& row = p.latency_ms[i];
        const double offset = 1000.0 * i;
        if (row[0] != offset + 128 || row[1] != offset + 244 || row[2] != offset + 254)
            throw std::runtime_error("P20 nearest ranks must discard old samples after wrap");
    }
    const auto health = rt::health_json(p, "paused");
    rt::FramePacket packet;
    packet.pack(p, {}, {}, "CPU", false, 0, {}, 0);
    if (health.find("\"schema_version\":20") == std::string::npos) throw std::runtime_error("missing P20 health schema");
    for (const auto text : {R"("e2e":{"p50":6128,"p95":6244,"p99":6254})",
                            R"("active_case_id":"CASE-20261231-0001")", R"("total_cases_count":2)",
                            R"("gpu_transfer_mode":"CPU-AVX2")", R"("eqi_measurement_score":100)"}) {
        if (health.find(text) == std::string::npos || packet.metadata_json().find(text) == std::string_view::npos)
            throw std::runtime_error("P20 frame and health snapshots must retain both P19 and P20 fields");
    }
    matrix.reset();
    matrix.add(0, 0.25);
    matrix.snapshot(p.latency_ms);
    if (p.latency_ms[0][2] != 0.25 || p.latency_ms[6][0] != 0)
        throw std::runtime_error("P20 restart leaked samples");
}
