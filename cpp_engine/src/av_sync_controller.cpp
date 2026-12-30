#include "av_sync_controller.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace rt {
namespace {
// Ordered timestamps can span the full unsigned range, even across zero.
std::uint64_t elapsed_us(std::int64_t later, std::int64_t earlier) noexcept {
    return static_cast<std::uint64_t>(later) - static_cast<std::uint64_t>(earlier);
}

std::int64_t advance_us(std::int64_t base, std::uint64_t step) noexcept {
    constexpr auto last = std::numeric_limits<std::int64_t>::max();
    if (step > elapsed_us(last, base)) return last;
    return static_cast<std::int64_t>(static_cast<std::uint64_t>(base) + step);
}
} // namespace

ClockDomain AvSyncController::resolve(std::string_view mode, bool live_input) {
    if (mode == "auto") return live_input ? ClockDomain::LIVE_MASTER : ClockDomain::FILE_PTS;
    if (mode == "file") return ClockDomain::FILE_PTS;
    if (mode == "live") return ClockDomain::LIVE_MASTER;
    throw std::invalid_argument("clock domain must be auto, file or live");
}

VideoSchedule AvSyncController::schedule(std::int64_t source, std::int64_t master,
                                         std::int64_t period, bool rebase) noexcept {
    constexpr std::uint64_t max_lead = 2'000'000;
    const bool file = domain_ == ClockDomain::FILE_PTS;
    rebase = rebase || !last_source_ || source < *last_source_;
    auto target = rebase ? source : advance_us(master_origin_, elapsed_us(source, source_origin_));
    if (rebase || (!file && target > master && elapsed_us(target, master) > max_lead)) {
        // File loops advance by one frame; live discontinuities follow the master.
        if (!last_source_) target = file ? source : master;
        else if (file) target = advance_us(last_target_, static_cast<std::uint64_t>(std::max<std::int64_t>(1, period)));
        else target = std::max(master, advance_us(last_target_, 1));
        source_origin_ = source;
        master_origin_ = target;
    }
    last_source_ = source;
    const bool late = !file && master > target && elapsed_us(master, target) >
        static_cast<std::uint64_t>(std::max<std::int64_t>(20'000, period / 2));
    if (!late) last_target_ = target;
    // A backwards master jump must not produce an unbounded sleep.
    const auto wait = !file && target > master ? std::min(max_lead, elapsed_us(target, master)) : 0;
    return {target, static_cast<std::int64_t>(wait), late};
}

void AvSyncController::reset(ClockDomain domain) noexcept {
    domain_ = domain;
    last_source_.reset();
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
        // Subtract before converting: MSVC long double has only 53 bits of precision.
        result.av_sync_offset_ms = video_.pts >= audio_.pts ?
            static_cast<double>(elapsed_us(video_.pts, audio_.pts)) / 1000.0 :
            -static_cast<double>(elapsed_us(audio_.pts, video_.pts)) / 1000.0;
        result.av_sync_state = result.av_sync_offset_ms > 20 ? 3 :
            result.av_sync_offset_ms < -20 ? 2 : 1;
    }
    return result;
}

} // namespace rt
