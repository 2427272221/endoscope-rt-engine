#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <type_traits>

namespace rt {

// Bounded SPSC FIFO: producer never overwrites unread data; consumer never
// publishes a slot until its copy is complete. No allocation after construction.
template<class T, std::size_t Capacity>
class AudioSpscRing {
    static_assert(Capacity > 0 && std::is_trivially_copyable_v<T>);
public:
    bool push(const T& value) noexcept {
        const auto w = write_.load(std::memory_order_relaxed);
        if (w - read_.load(std::memory_order_acquire) == Capacity) return false;
        data_[w % Capacity] = value;
        write_.store(w + 1, std::memory_order_release);
        return true;
    }
    bool pop(T& value) noexcept {
        const auto r = read_.load(std::memory_order_relaxed);
        if (r == write_.load(std::memory_order_acquire)) return false;
        value = data_[r % Capacity];
        read_.store(r + 1, std::memory_order_release);
        return true;
    }
    void clear() noexcept { // Only while both endpoints are stopped.
        read_.store(0, std::memory_order_relaxed);
        write_.store(0, std::memory_order_relaxed);
    }
private:
    std::array<T, Capacity> data_{};
    alignas(64) std::atomic<std::uint64_t> write_{0};
    alignas(64) std::atomic<std::uint64_t> read_{0};
};

enum class AudioCue { Confirmed, Caution, Rapid };

struct AudioStats {
    std::int64_t audio_pts_us = 0;
    float audio_rms_dbfs = -120;
    bool voice_activity_active = false;
    std::uint64_t acoustic_alerts_played = 0;
    std::uint64_t voice_markers_count = 0;
    int audio_sample_rate = 48000;
    // Replay: scheduled source-PTS delay. WASAPI: enqueue-to-native-buffer
    // scheduled onset, including current device padding (not acoustic latency).
    double cue_response_latency_ms = 0;
};

// Control/start/stop are serialized with render; render has one caller, cue
// enqueue and marker pop each have one caller. stats/mute are thread safe.
// Output is mono 48 kHz capture + cues. Mute affects cues only, never capture/VAD.
// Synthetic replay anchors its sample counter once to the first render PTS.
// WASAPI capture anchors to the first captured sample on the inspection's
// steady-clock epoch, NOT to video PTS. Missing capture pads PCM with silence
// without inventing captured samples; stats retain the last capture observation.
// Device/overflow gaps retain actual captured indices rather than retiming.
class AudioEngine {
public:
    using Clock = std::chrono::steady_clock;
    AudioEngine();
    ~AudioEngine();
    AudioEngine(const AudioEngine&) = delete;
    AudioEngine& operator=(const AudioEngine&) = delete;
    void set_time_origin(Clock::time_point origin) noexcept; // Before start.
    void start(const std::string& source = "auto", bool muted = false);
    void stop() noexcept;
    void set_muted(bool muted) noexcept;
    std::string backend() const;
    bool enabled() const noexcept;
    // Rapid sweep_speed is normalized [0,1], mapped to 4..16 Hz pulse cadence.
    bool enqueue_cue(AudioCue cue, std::int64_t pts_us, float sweep_speed = 0) noexcept;
    // Only cue samples are eligible for network output. Native capture remains local.
    // align_to_pts jumps to absolute source sample boundaries after frame drops;
    // false preserves the continuous render counter for audio-only consumers.
    void render(std::span<float> mono, std::int64_t pts_us,
                std::span<std::int16_t> cues = {}, bool align_to_pts = false) noexcept;
    std::int64_t capture_head_us() const noexcept;
    AudioStats stats() const noexcept;
    bool pop_voice_marker(std::int64_t& pts_us) noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace rt
