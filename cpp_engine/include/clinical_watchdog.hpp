#pragma once

#include "flight_blackbox.hpp"
#include <condition_variable>
#include <functional>
#include <thread>

namespace rt {

enum class WatchdogState : int { CLOSED, OPEN_BYPASS, HALF_OPEN };

class CircuitBreaker {
public:
    explicit CircuitBreaker(std::uint64_t cooldown_ns = 500000000) : cooldown_(cooldown_ns) {}
    bool admit(std::uint64_t now, bool busy) noexcept;
    void complete(std::uint64_t now, bool timeout, bool fault = false) noexcept;
    WatchdogState state() const noexcept { return state_; }
    std::uint64_t trips() const noexcept { return trips_; }
private:
    WatchdogState state_ = WatchdogState::CLOSED;
    unsigned strikes_ = 0;
    std::uint64_t cooldown_, retry_at_ = 0, trips_ = 0;
};

struct SafetyStats {
    std::uint64_t hotpath_alloc_count = 0;
    double peak_working_set_mb = 0;
    int watchdog_state = 0;
    std::uint64_t watchdog_trip_count = 0, bypass_frames = 0;
    bool bypass_active = false;
};

// One persistent inference worker. On a deadline miss the caller retains the
// video path; the worker owns its bindings until it signals completion.
class ClinicalWatchdog {
public:
    using Task = std::function<void(void*, bool)>;
    ClinicalWatchdog(FlightBlackbox& box, int timeout_ms, int stall_frames, Task task);
    ~ClinicalWatchdog();
    bool begin(std::uint64_t frame, std::uint64_t capture_ns);
    bool infer(void* context, bool direct);
    void observe_pipeline(std::uint64_t duration_ns) noexcept;
    SafetyStats stats() const noexcept;
    void drain();
private:
    void transition(WatchdogState before, std::uint64_t now);
    void bypass(std::uint64_t now);
    void worker();
    FlightBlackbox& box_;
    CircuitBreaker breaker_;
    std::uint64_t timeout_ns_, frame_ = 0, capture_ = 0, bypassed_ = 0;
    int stall_frames_;
    Task task_;
    bool bypass_active_ = false;
    std::atomic<unsigned> pipeline_strikes_{0};
    std::mutex mutex_;
    std::condition_variable wake_;
    void* context_ = nullptr;
    bool direct_ = false, pending_ = false, stopping_ = false, failed_ = false;
    std::uint64_t job_frame_ = 0, done_ns_ = 0;
    std::thread thread_;
};
} // namespace rt
