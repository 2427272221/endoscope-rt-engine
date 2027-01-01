#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

namespace rt {

enum class Stage : unsigned { Decode, Preprocess, Infer, Track, OSD, Encode, Open, Probe, Closed, Bypass, Count };

class FlightBlackbox {
public:
    static constexpr unsigned capacity = 512;
    FlightBlackbox();
    ~FlightBlackbox();
    void reset();
    void record(std::uint64_t frame, Stage stage, std::uint64_t begin_ns, std::uint64_t end_ns) noexcept;
    std::string chrome_json() const;
    std::uint64_t overhead_ns() const noexcept { return overhead_.load(); }
    static void crash_snapshot(const wchar_t* dump_path) noexcept;
private:
    struct Event { std::uint64_t start_us, duration_us; unsigned long tid; };
    struct Frame {
        std::uint64_t index = UINT64_MAX;
        std::array<Event, static_cast<unsigned>(Stage::Count)> events{};
    };
    struct Slot { std::atomic_flag busy{}; Frame frame; };
    std::unique_ptr<Slot[]> slots_;
    std::atomic<std::uint64_t> overhead_{0};
    std::atomic<std::uint64_t> latest_{0};
    FlightBlackbox* next_ = nullptr;
};
} // namespace rt
