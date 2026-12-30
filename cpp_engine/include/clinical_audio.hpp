#pragma once

#include "audio_engine.hpp"
#include "av_sync_controller.hpp"
#include "optical_flow_tracker.hpp"
#include "rt_c_api.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace rt {

// File replay uses source presentation time, not inference wall time. Native
// capture retains its own steady-clock stamps inside AudioEngine. This adapter
// never asserts that media-clock alignment measures speaker/capture latency.
class ClinicalAudio {
public:
    void start(const std::string& source, bool muted, double fps,
               ClockDomain domain = ClockDomain::FILE_PTS) {
        if (!std::isfinite(fps) || fps < 1.0)
            throw std::invalid_argument("audio requires a finite frame rate of at least 1 fps");
        sync_.reset(domain);
        audio_.set_time_origin(sync_.time_origin());
        // Local replay must never inherit WASAPI's wall-clock epoch in auto.
        audio_.start(source == "auto" && domain == ClockDomain::FILE_PTS ? "synthetic" : source, muted);
        sync_.set_audio_enabled(audio_.enabled());
        muted_.store(muted);
        fps_ = fps;
        pcm_.reserve(static_cast<std::size_t>(std::ceil(48000.0 / fps)) + 1);
        cue_pcm_.reserve(pcm_.capacity());
        pcm_.clear();
        cue_pcm_.clear();
        seen_.clear();
        markers_.clear();
        markers_.reserve(32);
        origin_us_ = -1;
        previous_withdrawal_ = 0;
        next_pulse_us_ = 0;
    }

    void stop() noexcept { audio_.stop(); }
    bool enabled() const { return audio_.enabled(); }
    void set_muted(bool muted) noexcept {
        muted_.store(muted, std::memory_order_relaxed);
        audio_.set_muted(muted);
    }

    ClockDomain domain() const noexcept { return sync_.domain(); }
    VideoSchedule schedule(std::int64_t source_us, bool rebase = false) noexcept {
        const auto capture = audio_.capture_head_us();
        const auto master = capture >= 0 ? capture : sync_.now_us();
        return sync_.schedule(source_us, master,
            static_cast<std::int64_t>(std::llround(1e6 / fps_)), rebase);
    }

    void process(const TrackerFrame& tracked, std::int64_t pts_us) {
        sync_.observe_video(pts_us, pts_us);
        sync_.set_audio_enabled(enabled());
        markers_.clear();
        if (!enabled()) { pcm_.clear(); cue_pcm_.clear(); return; }
        if (origin_us_ < 0) origin_us_ = pts_us;
        // Round absolute sample boundaries independently; do not round a frame
        // size and accumulate its error (e.g. 29.97 FPS over 242 frames).
        // Whole seconds contribute an integral sample count and cancel out.
        const auto phase_us = (pts_us % 1000000 - origin_us_ % 1000000 + 1000000) % 1000000;
        const auto first = std::llround(phase_us * 48000 / 1e6L);
        const auto end = std::llround((phase_us / 1e6L + 1.0L / fps_) * 48000);
        for (const auto& track : tracked.tracks) {
            if (track.state == TrackState::Confirmed && seen_.insert(track.id).second) {
                audio_.enqueue_cue(AudioCue::Confirmed, pts_us);
            }
        }
        if (tracked.withdrawal_status && (tracked.withdrawal_status != previous_withdrawal_ ||
                                          pts_us >= next_pulse_us_)) {
            const auto speed = std::isfinite(tracked.calibrated_sweep_speed)
                ? std::clamp(tracked.calibrated_sweep_speed, 0.0f, 1000.0f) : 0.0f;
            audio_.enqueue_cue(tracked.withdrawal_status == 2 ? AudioCue::Rapid : AudioCue::Caution,
                               pts_us, speed / 1000.0f);
            const auto interval = static_cast<std::int64_t>(800000.0 - 550.0 * speed);
            next_pulse_us_ = pts_us > INT64_MAX - interval ? INT64_MAX : pts_us + interval;
        }
        previous_withdrawal_ = tracked.withdrawal_status;
        pcm_.resize(static_cast<std::size_t>(std::max<std::int64_t>(1, end - first)));
        cue_pcm_.resize(pcm_.size());
        audio_.render(pcm_, pts_us, cue_pcm_, true);
        const auto state = audio_.stats();
        sync_.observe_audio(state.audio_pts_us, state.audio_pts_us);
        std::int64_t marker;
        while (audio_.pop_voice_marker(marker)) markers_.push_back(marker);
    }

    AudioStats stats() const noexcept { return audio_.stats(); }

    std::span<const float> pcm() const { return pcm_; }
    std::span<const std::int16_t> cue_pcm() const { return cue_pcm_; }
    std::span<const std::int64_t> markers() const { return markers_; }

    void fill(RtTelemetryP10& telemetry) const {
        const auto backend = audio_.backend();
        std::fill_n(telemetry.audio_backend_label, sizeof(telemetry.audio_backend_label), '\0');
        std::copy_n(backend.c_str(), std::min(backend.size(), sizeof(telemetry.audio_backend_label) - 1),
                    telemetry.audio_backend_label);
        const auto state = audio_.stats();
        const auto sync = sync_.snapshot();
        telemetry.audio_sample_rate = enabled() ? state.audio_sample_rate : 0;
        telemetry.audio_pts_us = state.audio_pts_us;
        telemetry.av_sync_offset_ms = sync.av_sync_offset_ms;
        telemetry.av_sync_state = sync.av_sync_state;
        telemetry.av_sync_corrections = sync.sync_corrections;
        telemetry.audio_rms_dbfs = state.audio_rms_dbfs;
        telemetry.voice_activity_active = state.voice_activity_active;
        telemetry.audio_muted = muted_.load(std::memory_order_relaxed);
        telemetry.acoustic_alerts_played = state.acoustic_alerts_played;
        telemetry.voice_markers_count = state.voice_markers_count;
        telemetry.cue_response_latency_ms = state.cue_response_latency_ms;
    }

private:
    AudioEngine audio_;
    AvSyncController sync_;
    std::atomic<bool> muted_{false};
    double fps_ = 25;
    std::int64_t origin_us_ = -1, next_pulse_us_ = 0;
    int previous_withdrawal_ = 0;
    std::set<int> seen_;
    std::vector<float> pcm_;
    std::vector<std::int16_t> cue_pcm_;
    std::vector<std::int64_t> markers_;
};

}  // namespace rt
