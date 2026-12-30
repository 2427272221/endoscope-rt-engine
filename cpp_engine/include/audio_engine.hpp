#pragma once
#include "cache_line_atomic.hpp"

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
        const auto w = write_.value.load(std::memory_order_relaxed);
        const auto used = w - read_.value.load(std::memory_order_acquire);
        if (used == Capacity) return false;
        data_[w % Capacity] = value;
        // The producer alone raises this counter, before publishing its slot.
        if (used + 1 > high_watermark_.load(std::memory_order_relaxed))
            high_watermark_.store(used + 1, std::memory_order_release);
        write_.value.store(w + 1, std::memory_order_release);
        return true;
    }
    bool pop(T& value) noexcept {
        const auto r = read_.value.load(std::memory_order_relaxed);
        if (r == write_.value.load(std::memory_order_acquire)) return false;
        value = data_[r % Capacity];
        read_.value.store(r + 1, std::memory_order_release);
        return true;
    }
    // Retry if the consumer advances across the snapshot. Reading write then
    // read can underflow; clamping an inconsistent pair can fabricate a full
    // queue that never existed. A stable reader brackets a real occupancy.
    std::size_t size() const noexcept {
        for (;;) {
            const auto r = read_.value.load(std::memory_order_acquire);
            const auto w = write_.value.load(std::memory_order_acquire);
            if (w - r <= Capacity && r == read_.value.load(std::memory_order_acquire))
                return static_cast<std::size_t>(w - r);
        }
    }
    std::size_t high_watermark() const noexcept {
        return static_cast<std::size_t>(high_watermark_.load(std::memory_order_acquire));
    }
    void clear() noexcept { // Only while both endpoints are stopped.
        read_.value.store(0, std::memory_order_relaxed);
        write_.value.store(0, std::memory_order_relaxed);
        high_watermark_.store(0, std::memory_order_relaxed);
    }
private:
    CacheLineAtomic<std::uint64_t> write_;
    CacheLineAtomic<std::uint64_t> read_;
    std::atomic<std::uint64_t> high_watermark_{0};
    std::array<T, Capacity> data_{};
};

struct AudioVadStats {
    float raw_rms_dbfs = -120;
    float bandpass_rms_dbfs = -120;
    float zero_crossing_rate = 0;
    bool voice_activity_active = false;
    std::uint64_t voice_markers_count = 0;
    // Nonoverlapping 20 ms windows whose raw energy passed but joint VAD
    // failed. This counts rejected windows, NOT rejected/delivered markers.
    std::uint64_t vad_noise_suppressed = 0;
};

// Stateful mono float PCM at 48 kHz; nonfinite input is silence. Two biquads (300 Hz
// highpass then 3400 Hz lowpass), exponential energy and rolling 20 ms ZCR.
// No allocation in process; chunking does not change decisions or sample PTS.
class AudioVadDetector {
public:
    void reset() noexcept;
    // Reset signal/filter/debounce state after a gap; retain session counters.
    void discontinuity() noexcept;
    // Returns the number of newly confirmed markers in this span. A marker's
    // onset is its raw-energy rise, confirmed by joint VAD for 960 samples.
    std::uint64_t process(std::span<const float> samples) noexcept;
    AudioVadStats stats() const noexcept;
    // Relative to the first sample after reset/discontinuity; read on an event.
    std::uint64_t last_marker_sample() const noexcept { return last_marker_sample_; }
private:
    static constexpr std::size_t window_samples = 960;
    std::array<std::uint8_t, window_samples> crossings_{};
    std::size_t window_position_ = 0, window_filled_ = 0;
    std::uint32_t crossing_count_ = 0, rise_samples_ = 0, quiet_samples_ = 0;
    double high_z1_ = 0, high_z2_ = 0, low_z1_ = 0, low_z2_ = 0;
    double raw_power_ = 0, band_power_ = 0, noise_power_ = 0.000004, previous_band_ = 0;
    bool active_ = false, raw_above_ = false;
    std::uint64_t sample_count_ = 0, raw_onset_ = 0, rise_sample_ = 0;
    std::uint64_t marker_count_ = 0, suppressed_ = 0, last_marker_sample_ = 0;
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
    // Microphone-only diagnostics; legacy audio_rms_dbfs measures emitted PCM
    // (capture plus cues), unchanged by this detector extension.
    float bandpass_rms_dbfs = -120;
    float zero_crossing_rate = 0;
    // Rejected raw-energy-positive 20 ms windows, not marker events.
    std::uint64_t vad_noise_suppressed = 0;
    std::uint64_t capture_queue_size = 0, capture_queue_high_watermark = 0;
    std::uint64_t cue_queue_size = 0, cue_queue_high_watermark = 0;
    std::uint64_t marker_queue_size = 0, marker_queue_high_watermark = 0;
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
