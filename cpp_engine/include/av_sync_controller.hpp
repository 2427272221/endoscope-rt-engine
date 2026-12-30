#pragma once

#include <chrono>
#include <cstdint>

namespace rt {

struct AvSyncSnapshot {
    std::int64_t video_pts_us = 0;
    std::int64_t audio_pts_us = 0;
    double av_sync_offset_ms = 0;
    int av_sync_state = 0; // 0 VIDEO_ONLY, 1 IN_SYNC, 2 AUDIO_LEAD, 3 AUDIO_LAG
    std::uint64_t sync_corrections = 0;
};

// Single inspection-thread clock. File replay uses source-media PTS, not elapsed
// wall time; monotonic corrections measure timestamp validity, not device drift.
class AvSyncController {
public:
    using Clock = std::chrono::steady_clock;
    AvSyncController() noexcept { reset(); }
    void reset() noexcept;
    std::int64_t now_us() const noexcept;
    Clock::time_point time_origin() const noexcept { return t0_; }
    void set_audio_enabled(bool enabled) noexcept;
    // Throws overflow_error if strict ordering has no representable successor.
    std::int64_t observe_video(std::int64_t pts_us, std::int64_t dts_us);
    std::int64_t observe_audio(std::int64_t pts_us, std::int64_t dts_us);
    AvSyncSnapshot snapshot() const noexcept;

private:
    struct Track { std::int64_t pts = 0, dts = 0; bool seen = false; };
    std::int64_t observe(Track&, std::int64_t, std::int64_t);
    Clock::time_point t0_;
    Track video_, audio_;
    bool audio_enabled_ = true;
    std::uint64_t corrections_ = 0;
};

} // namespace rt
