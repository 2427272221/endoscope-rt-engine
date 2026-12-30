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
#include <string>
#include <vector>

namespace rt {

// File replay uses source presentation time, not inference wall time. Native
// capture retains its own steady-clock stamps inside AudioEngine. This adapter
// never asserts that media-clock alignment measures speaker/capture latency.
class ClinicalAudio {
public:
    void start(const std::string& source, bool muted, double fps) {
        sync_.reset();
        audio_.set_time_origin(sync_.time_origin());
        audio_.start(source, muted);
        sync_.set_audio_enabled(audio_.enabled());
        muted_.store(muted);
        fps_ = fps;
        pcm_.resize(static_cast<std::size_t>(std::ceil(48000.0 / fps)) + 1);
        seen_.clear();
        markers_.clear();
        markers_.reserve(32);
        origin_us_ = -1;
        rendered_samples_ = 0;
        previous_withdrawal_ = 0;
        next_pulse_us_ = 0;
    }

    void stop() noexcept { audio_.stop(); }
    bool enabled() const { return audio_.enabled(); }
    void set_muted(bool muted) noexcept {
        muted_.store(muted, std::memory_order_relaxed);
        audio_.set_muted(muted);
    }

    void process(const TrackerFrame& tracked, std::int64_t pts_us) {
        sync_.observe_video(pts_us, pts_us);
        sync_.set_audio_enabled(enabled());
        markers_.clear();
        if (!enabled()) { pcm_.clear(); return; }
        if (origin_us_ < 0) origin_us_ = pts_us;
        const auto first = std::llround((pts_us - origin_us_) * 48000.0 / 1e6);
        const auto end = std::llround(((pts_us - origin_us_) / 1e6 + 1.0 / fps_) * 48000.0);
        // Source-frame drops advance the replay sample clock as well. Real
        // capture continues independently in its bounded native PCM queue.
        while (rendered_samples_ < first) {
            const auto n = static_cast<std::size_t>(std::min<std::int64_t>(
                first - rendered_samples_, static_cast<std::int64_t>(pcm_.size())));
            audio_.render(std::span<float>(pcm_.data(), n),
                origin_us_ + std::llround(rendered_samples_ * 1e6 / 48000.0));
            rendered_samples_ += static_cast<std::int64_t>(n);
        }
        for (const auto& track : tracked.tracks) {
            if (track.state == TrackState::Confirmed && seen_.insert(track.id).second) {
                audio_.enqueue_cue(AudioCue::Confirmed, pts_us);
            }
        }
        if (tracked.withdrawal_status && (tracked.withdrawal_status != previous_withdrawal_ ||
                                          pts_us >= next_pulse_us_)) {
            audio_.enqueue_cue(tracked.withdrawal_status == 2 ? AudioCue::Rapid : AudioCue::Caution,
                               pts_us, std::clamp(tracked.calibrated_sweep_speed / 1000.0f, 0.0f, 1.0f));
            const double speed = std::clamp(static_cast<double>(tracked.calibrated_sweep_speed), 0.0, 1000.0);
            next_pulse_us_ = pts_us + static_cast<std::int64_t>(800000.0 - 550.0 * speed);
        }
        previous_withdrawal_ = tracked.withdrawal_status;
        pcm_.resize(static_cast<std::size_t>(std::max<std::int64_t>(1, end - first)));
        audio_.render(pcm_, pts_us);
        rendered_samples_ += static_cast<std::int64_t>(pcm_.size());
        const auto state = audio_.stats();
        sync_.observe_audio(state.audio_pts_us, state.audio_pts_us);
        std::int64_t marker;
        while (audio_.pop_voice_marker(marker)) markers_.push_back(marker);
    }

    std::span<const float> pcm() const { return pcm_; }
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
    std::int64_t origin_us_ = -1, rendered_samples_ = 0, next_pulse_us_ = 0;
    int previous_withdrawal_ = 0;
    std::set<int> seen_;
    std::vector<float> pcm_;
    std::vector<std::int64_t> markers_;
};

}  // namespace rt
