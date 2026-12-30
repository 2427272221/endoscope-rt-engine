#include "runtime_diag.hpp"
#include "runtime_health.hpp"
#include "rt_c_api.h"

#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
struct Files {
    std::filesystem::path log, dump;
    Files() {
        const auto id = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        log = std::filesystem::temp_directory_path() / ("rt-av7-" + id + ".log");
        dump = std::filesystem::temp_directory_path() / ("rt-av7-" + id + ".dmp");
    }
    ~Files() { std::error_code ec; std::filesystem::remove(log, ec); std::filesystem::remove(dump, ec); }
};
}
void test_av7_diag() {
    static_assert(sizeof(RtTelemetryP13) == 1136);
    static_assert(sizeof(RtTelemetryP14) == 1176);
    static_assert(offsetof(RtTelemetryP14, rtsp_active_sessions) == sizeof(RtTelemetryP13));
    Files files;
    rt::AsyncRingLogger logger(files.log.string());
    std::atomic<unsigned> accepted{0};
    std::vector<std::thread> producers;
    for (int i = 0; i < 4; ++i) producers.emplace_back([&] {
        for (int j = 0; j < 4096; ++j)
            if (logger.log("info", "parallel_frame", "quote\" line\n slash\\")) ++accepted;
    });
    for (auto& thread : producers) thread.join();
    logger.close();
    const auto stats = logger.stats();
    require(stats.queue_depth == 0 && stats.queue_high_water <= 1024, "logger must drain bounded ring");
    require(stats.dropped_entries + accepted.load() == 4 * 4096, "ring admission/drop accounting must be exact");
    std::ifstream input(files.log);
    std::string line;
    unsigned lines = 0;
    while (std::getline(input, line)) {
        require(line.starts_with("{\"time_us\":") && line.ends_with("}"), "JSONL must not contain partial records");
        require(line.find("quote\\\" line\\u000a slash\\\\") != std::string::npos,
                "JSONL must escape quotes, backslashes and control characters");
        ++lines;
    }
    require(lines == accepted && lines > 0, "every admitted concurrent message must be persisted once");
    require(!logger.log("info", "closed"), "closed logger must not admit unwritable data");
    {
        Files text;
        rt::AsyncRingLogger messages(text.log.string());
        const std::string label = "\xe6\xb5\x8b\xe8\xaf\x95";
        require(messages.log("info", label, std::string_view("a\0b", 3)) &&
                messages.log("info", "cut", std::string(382, 'x') + label), "text log admission failed");
        messages.close();
        std::ifstream records(text.log);
        require(std::getline(records, line) && line.find(label) != std::string::npos &&
                line.find("a\\u0000b") != std::string::npos, "logger must preserve UTF-8 and embedded NULs");
        require(std::getline(records, line) && line.ends_with(std::string(382, 'x') + "\"}"),
                "bounded logging must not emit a partial UTF-8 character");
    }
#ifdef __linux__
    if (std::filesystem::exists("/dev/full")) {
        rt::AsyncRingLogger full("/dev/full");
        require(full.log("error", "write"), "flush fixture did not admit an entry");
        full.close();
        require(full.stats().dropped_entries == 1, "failed buffered flush must count its lost record");
    }
#endif
#ifdef _WIN32
    require(rt::write_diagnostic_minidump(files.dump.string()), "on-demand MiniDump must succeed without a crash");
    std::ifstream dump(files.dump, std::ios::binary);
    std::array<char, 4> magic{};
    dump.read(magic.data(), magic.size());
    require(std::string(magic.data(), magic.size()) == "MDMP" && std::filesystem::file_size(files.dump) > 32,
            "MiniDump must have actual MDMP header and stream data");
    require(!rt::write_diagnostic_minidump(files.dump.string()), "diagnostic dump must not overwrite an existing file");
#endif
    RtTelemetryP14 telemetry{};
    telemetry.rtsp_port = 8554;
    telemetry.rtsp_active_sessions = 2;
    telemetry.aux_stream_active = 1;
    telemetry.yuv_simd_active = 1;
    telemetry.log_queue_high_water = stats.queue_high_water;
    const auto health = rt::health_json(telemetry, "running");
    require(health.find("\"schema_version\":14") != std::string::npos &&
            health.find("\"rtsp_port\":8554") != std::string::npos &&
            health.find("\"aux_stream_active\":true") != std::string::npos,
            "P14 health must serialize actual server and auxiliary state");
    require(rt_engine_configure_p14(nullptr, 0, 1, "", "") == RT_RC_ERR_ARGUMENT,
            "P14 config must reject a null handle");
    RtFrameView view{};
    require(rt_engine_poll_latest_view_p14(nullptr, &telemetry, nullptr, 0, nullptr, nullptr, 0, nullptr, &view)
                == RT_RC_ERR_ARGUMENT, "P14 poll must reject a null handle");
}
