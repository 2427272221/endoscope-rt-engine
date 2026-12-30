#include "av_sync_controller.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace rt {

ClockDomain AvSyncController::resolve(std::string_view mode, bool live_input) {
    if (mode == "auto") return live_input ? ClockDomain::LIVE_MASTER : ClockDomain::FILE_PTS;
    if (mode == "file") return ClockDomain::FILE_PTS;
    if (mode == "live") return ClockDomain::LIVE_MASTER;
    throw std::invalid_argument("clock domain must be auto, file or live");
}

VideoSchedule AvSyncController::schedule(std::int64_t source, std::int64_t master,
                                         std::int64_t period, bool rebase) noexcept {
    if (domain_ == ClockDomain::FILE_PTS) {
        // A deliberately looped file retains a sample-clock timeline even when
        // FILE_PTS is explicitly requested. Ordinary file PTS pass unchanged.
        if (last_source_ >= 0 && (rebase || source < last_source_))
            master_origin_ = last_target_ + std::max<std::int64_t>(1, period) - source;
        last_source_ = source;
        last_target_ = source + master_origin_;
        return {last_target_, 0, false};
    }
    // Translate the source epoch once. A paused inspection or a sender timebase
    // discontinuity must not lead to a long sleep or unbounded catch-up loop.
    if (source_origin_ < 0 || rebase || source < last_source_ ||
        source - source_origin_ > master - master_origin_ + 2'000'000) {
        source_origin_ = source;
        master_origin_ = std::max(master, last_target_ + 1);
    }
    last_source_ = source;
    const auto target = master_origin_ + (source - source_origin_);
    const bool late = master - target > std::max<std::int64_t>(20'000, period / 2);
    if (!late) last_target_ = target;
    return {target, std::max<std::int64_t>(0, target - master), late};
}

void AvSyncController::reset(ClockDomain domain) noexcept {
    domain_ = domain;
    source_origin_ = last_target_ = last_source_ = -1;
    master_origin_ = 0;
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
