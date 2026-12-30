#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <string_view>

namespace rt {

enum class ClockDomain { FILE_PTS, LIVE_MASTER };

struct VideoSchedule {
    std::int64_t pts_us;
    std::int64_t wait_us;
    bool drop;
};

struct AvSyncSnapshot {
    std::int64_t video_pts_us = 0;
    std::int64_t audio_pts_us = 0;
    double av_sync_offset_ms = 0;
    int av_sync_state = 0; // 0 VIDEO_ONLY, 1 IN_SYNC, 2 AUDIO_LEAD, 3 AUDIO_LAG
    std::uint64_t sync_corrections = 0;
};

// Schedule on the capture thread; observe both tracks on the inspection thread.
class AvSyncController {
public:
    using Clock = std::chrono::steady_clock;
    AvSyncController() noexcept { reset(); }
    static ClockDomain resolve(std::string_view mode, bool live_input);
    static bool is_live_input(std::string_view path) noexcept {
        return path.starts_with("rtsp://") || path.starts_with("rtsps://") ||
               path.starts_with("udp://") || path.starts_with("rtp://") ||
               path.starts_with("srt://");
    }
    void reset(ClockDomain domain = ClockDomain::FILE_PTS) noexcept;
    ClockDomain domain() const noexcept { return domain_; }
    VideoSchedule schedule(std::int64_t source_us, std::int64_t master_us,
                           std::int64_t period_us, bool rebase = false) noexcept;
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
    ClockDomain domain_ = ClockDomain::FILE_PTS;
    std::int64_t source_origin_ = 0, master_origin_ = 0, last_target_ = 0;
    std::optional<std::int64_t> last_source_;
    Track video_, audio_;
    bool audio_enabled_ = true;
    std::uint64_t corrections_ = 0;
};

} // namespace rt
