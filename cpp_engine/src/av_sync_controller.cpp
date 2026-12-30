#include "av_sync_controller.hpp"

#include <limits>
#include <stdexcept>

namespace rt {

void AvSyncController::reset() noexcept {
    t0_ = Clock::now();
    video_ = {};
    audio_ = {};
    audio_enabled_ = true;
    corrections_ = 0;
}

std::int64_t AvSyncController::now_us() const noexcept {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0_).count();
}

void AvSyncController::set_audio_enabled(bool enabled) noexcept {
    audio_enabled_ = enabled;
    if (!enabled) audio_ = {};
}

std::int64_t AvSyncController::observe(Track& track, std::int64_t pts, std::int64_t dts) {
    if (track.seen && ((pts <= track.pts && track.pts == std::numeric_limits<std::int64_t>::max()) ||
                      (dts <= track.dts && track.dts == std::numeric_limits<std::int64_t>::max())))
        throw std::overflow_error("AV timestamp has no strictly monotonic successor");
    // Timestamp domains are not compared with wall time. Count each independently
    // corrected PTS or DTS; reordered/duplicate timestamps advance by one us.
    const auto correct = [this](std::int64_t value, std::int64_t previous) {
        if (value > previous) return value;
        ++corrections_;
        return previous + 1;
    };
    if (track.seen) {
        pts = correct(pts, track.pts);
        dts = correct(dts, track.dts);
    }
    track = {pts, dts, true};
    return pts;
}

std::int64_t AvSyncController::observe_video(std::int64_t pts, std::int64_t dts) {
    return observe(video_, pts, dts);
}
std::int64_t AvSyncController::observe_audio(std::int64_t pts, std::int64_t dts) {
    return audio_enabled_ ? observe(audio_, pts, dts) : pts;
}

AvSyncSnapshot AvSyncController::snapshot() const noexcept {
    AvSyncSnapshot result;
    result.video_pts_us = video_.pts;
    result.audio_pts_us = audio_.pts;
    result.sync_corrections = corrections_;
    if (audio_enabled_ && video_.seen && audio_.seen) {
        result.av_sync_offset_ms = static_cast<double>(
            (static_cast<long double>(video_.pts) - audio_.pts) / 1000.0L);
        result.av_sync_state = result.av_sync_offset_ms > 20 ? 3 :
            result.av_sync_offset_ms < -20 ? 2 : 1;
    }
    return result;
}

} // namespace rt
