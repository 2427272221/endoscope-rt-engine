#include "clinical_watchdog.hpp"
#include "native_fault_guard.hpp"
#include <chrono>
#include <stdexcept>

namespace rt {
namespace {
using Clock = std::chrono::steady_clock;
std::uint64_t now_ns() {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
}
}

bool CircuitBreaker::admit(std::uint64_t now, bool busy) noexcept {
    if (state_ == WatchdogState::OPEN_BYPASS) {
        if (busy || now < retry_at_) return false;
        state_ = WatchdogState::HALF_OPEN;
    }
    if (busy) complete(now, true);
    return !busy;
}
void CircuitBreaker::complete(std::uint64_t now, bool timeout, bool fault) noexcept {
    if (state_ == WatchdogState::OPEN_BYPASS) return;
    if (!timeout && !fault) {
        strikes_ = 0;
        state_ = WatchdogState::CLOSED;
    } else if (fault || state_ == WatchdogState::HALF_OPEN || ++strikes_ >= 3) {
        ++trips_;
        retry_at_ = now + cooldown_;
        state_ = WatchdogState::OPEN_BYPASS;
    }
}

ClinicalWatchdog::ClinicalWatchdog(FlightBlackbox& box, int timeout_ms, int stall_frames, Task task)
    : box_(box), timeout_ns_(static_cast<std::uint64_t>(timeout_ms) * 1000000),
      stall_frames_(stall_frames), task_(std::move(task)) {
    if (timeout_ms < 1 || stall_frames < 0) throw std::invalid_argument("invalid watchdog parameters");
    thread_ = std::thread([this] { guard_native_faults([this] { worker(); }); });
}
ClinicalWatchdog::~ClinicalWatchdog() {
    { std::lock_guard lock(mutex_); stopping_ = true; }
    wake_.notify_all();
    thread_.join();
}
void ClinicalWatchdog::drain() {
    std::unique_lock lock(mutex_);
    wake_.wait(lock, [this] { return !pending_; });
}
void ClinicalWatchdog::transition(WatchdogState before, std::uint64_t now) {
    const auto state = breaker_.state();
    if (state != before) {
        const auto stage = state == WatchdogState::CLOSED ? Stage::Closed :
            state == WatchdogState::HALF_OPEN ? Stage::Probe : Stage::Open;
        box_.record(frame_, stage, now, now);
    }
}
void ClinicalWatchdog::bypass(std::uint64_t now) {
    bypass_active_ = true;
    ++bypassed_;
    box_.record(frame_, Stage::Bypass, now, now);
}
bool ClinicalWatchdog::begin(std::uint64_t frame, std::uint64_t capture_ns) {
    frame_ = frame;
    capture_ = capture_ns;
    bypass_active_ = false;
    const auto before = breaker_.state();
    const auto now = now_ns();
    std::lock_guard lock(mutex_);
    if (pipeline_strikes_.load() >= 3) {
        pipeline_strikes_ = 0;
        breaker_.complete(now, true, true);
    }
    const bool allowed = breaker_.admit(now, pending_);
    transition(before, now);
    if (!allowed) bypass(now);
    return allowed;
}
bool ClinicalWatchdog::infer(void* context, bool direct) {
    std::unique_lock lock(mutex_);
    context_ = context;
    direct_ = direct;
    job_frame_ = frame_;
    pending_ = true;
    wake_.notify_one();
    const auto deadline = Clock::now() + std::chrono::nanoseconds(timeout_ns_);
    const bool ready = wake_.wait_until(lock, deadline, [this] { return !pending_; });
    const auto now = now_ns();
    const bool late = !ready || (done_ns_ > capture_ && done_ns_ - capture_ > timeout_ns_);
    const bool fault = ready && failed_;
    const auto before = breaker_.state();
    breaker_.complete(now, late, fault);
    transition(before, now);
    if (late || fault) bypass(now);
    return !bypass_active_;
}
void ClinicalWatchdog::observe_pipeline(std::uint64_t duration_ns) noexcept {
    if (duration_ns > timeout_ns_) ++pipeline_strikes_;
    else pipeline_strikes_ = 0;
}
SafetyStats ClinicalWatchdog::stats() const noexcept {
    return {0, 0, static_cast<int>(breaker_.state()), breaker_.trips(), bypassed_, bypass_active_};
}
void ClinicalWatchdog::worker() {
    std::unique_lock lock(mutex_);
    for (;;) {
        wake_.wait(lock, [this] { return stopping_ || pending_; });
        if (!pending_) return;
        lock.unlock();
        const auto start = now_ns();
        bool failed = false;
        try {
            if (job_frame_ >= 4 && job_frame_ - 4 < static_cast<unsigned>(stall_frames_))
                std::this_thread::sleep_for(std::chrono::nanoseconds(timeout_ns_ * 4));
            task_(context_, direct_);
        } catch (...) { failed = true; }
        const auto end = now_ns();
        box_.record(job_frame_, Stage::Infer, start, end);
        lock.lock();
        failed_ = failed;
        done_ns_ = end;
        pending_ = false;
        wake_.notify_all();
    }
}
} // namespace rt
