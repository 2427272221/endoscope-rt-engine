#include "audio_engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
constexpr std::size_t rate = 48000;
constexpr double tau = 6.2831853071795864769;
void require_av5_audio(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// The previous detector, with the same adaptive floor and 20/100 ms debounce.
// Feed precisely the same PCM to this and the reusable production detector.
struct RawEnergyVad {
    double power = 0, noise_power = 0.000004;
    std::uint32_t rise = 0, quiet = 0;
    std::uint64_t markers = 0;
    bool active = false;
    void process(std::span<const float> samples) {
        for (const float sample : samples) {
            power += 0.002 * (static_cast<double>(sample) * sample - power);
            if (power > std::max(0.000144, noise_power * 16)) {
                quiet = 0;
                if (!active && ++rise == 960) { active = true; ++markers; }
            } else {
                rise = 0;
                if (active && ++quiet >= 4800) active = false;
                if (!active) noise_power += 0.00004 * (power - noise_power);
            }
        }
    }
};

std::vector<float> tone(std::size_t count, double hz, double amplitude, double phase = 0) {
    std::vector<float> samples(count);
    for (std::size_t i = 0; i < count; ++i)
        samples[i] = static_cast<float>(amplitude * std::sin(tau * hz * i / rate + phase));
    return samples;
}
std::vector<float> voice_fixture() {
    std::vector<float> samples(rate * 2, 0);
    for (std::size_t onset : {rate / 4, rate + rate / 4}) {
        for (std::size_t i = 0; i < rate / 3; ++i) {
            const double envelope = 0.16 * (1 + 0.6 * std::sin(tau * 5 * i / rate));
            samples[onset + i] = static_cast<float>(envelope * std::sin(tau * 1000 * i / rate));
        }
    }
    return samples;
}

void test_av5_audio_noise_rejection() {
    // Also start at a crest to exercise the largest highpass startup transient.
    for (const double phase : {0.0, tau / 4, tau / 2, 3 * tau / 4}) {
        const auto noise = tone(rate, 60, 0.95, phase);
        rt::AudioVadDetector detector;
        RawEnergyVad old;
        for (std::size_t offset = 0; offset < noise.size(); offset += 137) {
            const auto block = std::span<const float>(noise).subspan(offset, std::min<std::size_t>(137, noise.size() - offset));
            old.process(block);
            require_av5_audio(detector.process(block) == 0 && !detector.stats().voice_activity_active,
                "strong 60 Hz mechanical noise generated a startup or sustained voice marker");
        }
        const auto stats = detector.stats();
        require_av5_audio(old.markers == 1 && stats.voice_markers_count == 0,
            "matched raw-energy comparison did not expose the mechanical false positive");
        require_av5_audio(stats.raw_rms_dbfs > -5 && stats.bandpass_rms_dbfs < stats.raw_rms_dbfs - 25 &&
            stats.zero_crossing_rate < 0.04f && stats.vad_noise_suppressed > 0,
            "bandpass/ZCR diagnostics do not show rejected mechanical noise");
    }
    // Distinct noise bursts must stay suppressed after quiet releases as well.
    std::vector<float> bursts(rate * 2, 0);
    const auto burst = tone(rate / 4, 60, 0.9, tau / 4);
    for (std::size_t offset = 0; offset < bursts.size(); offset += rate / 2)
        std::copy(burst.begin(), burst.end(), bursts.begin() + offset);
    rt::AudioVadDetector detector;
    RawEnergyVad old;
    old.process(bursts);
    require_av5_audio(detector.process(bursts) == 0 && old.markers == 4,
        "repeated mechanical bursts were not reduced against the old raw-energy detector");
    auto noise_then_voice = tone(rate / 2, 60, 0.9);
    const auto speech = tone(rate / 3, 1000, 0.2);
    noise_then_voice.insert(noise_then_voice.end(), speech.begin(), speech.end());
    detector.reset();
    require_av5_audio(detector.process(noise_then_voice) == 1 && detector.last_marker_sample() >= rate / 2,
        "speech after mechanical noise inherited the rejected noise's stale marker onset");
    detector.reset();
    const auto ultrasonic = tone(rate / 2, 14000, 0.8);
    require_av5_audio(detector.process(ultrasonic) == 0 && detector.stats().zero_crossing_rate > 0.35f,
        "out-of-band high-ZCR noise triggered voice activity");
}

void test_av5_audio_voice_and_chunk_boundaries() {
    const auto samples = voice_fixture();
    rt::AudioVadDetector whole;
    require_av5_audio(whole.process(samples) == 2, "modulated 1 kHz speech-band bursts failed joint VAD");
    const auto expected = whole.stats();
    const auto last_marker = whole.last_marker_sample();
    require_av5_audio(!expected.voice_activity_active && expected.voice_markers_count == 2,
        "voice debounce repeated a marker or failed the 100 ms hangover release");
    for (const std::size_t block_size : {std::size_t{1}, std::size_t{137}, std::size_t{960}, std::size_t{1021}}) {
        rt::AudioVadDetector split;
        std::uint64_t markers = 0;
        for (std::size_t offset = 0; offset < samples.size(); offset += block_size)
            markers += split.process(std::span<const float>(samples).subspan(offset, std::min(block_size, samples.size() - offset)));
        const auto actual = split.stats();
        require_av5_audio(markers == 2 && actual.voice_markers_count == expected.voice_markers_count &&
            actual.voice_activity_active == expected.voice_activity_active &&
            actual.raw_rms_dbfs == expected.raw_rms_dbfs && actual.bandpass_rms_dbfs == expected.bandpass_rms_dbfs &&
            actual.zero_crossing_rate == expected.zero_crossing_rate &&
            actual.vad_noise_suppressed == expected.vad_noise_suppressed && split.last_marker_sample() == last_marker,
            "VAD filters, marker PTS or rejection counters depend on process chunk boundaries");
    }
    rt::AudioVadDetector sustained;
    const auto voice = tone(rate / 3, 1000, 0.2);
    require_av5_audio(sustained.process(voice) == 1 && sustained.stats().voice_activity_active &&
        sustained.stats().zero_crossing_rate >= 0.04f && sustained.stats().zero_crossing_rate <= 0.35f,
        "sustained speech-band energy and short-window ZCR did not jointly activate VAD");
    require_av5_audio(sustained.process({}) == 0 && sustained.stats().voice_markers_count == 1,
        "empty detector input changed markers");
}

void test_av5_audio_dc_silence_and_reset() {
    rt::AudioVadDetector detector;
    std::array<float, 9600> silence{};
    require_av5_audio(detector.process(silence) == 0 && detector.stats().raw_rms_dbfs == -120 &&
        detector.stats().bandpass_rms_dbfs == -120 && detector.stats().zero_crossing_rate == 0 &&
        detector.stats().vad_noise_suppressed == 0, "silence produced activity or suppression events");
    std::array<float, rate / 2> dc;
    dc.fill(0.9f);
    detector.reset();
    require_av5_audio(detector.process(dc) == 0 && detector.stats().bandpass_rms_dbfs < -100 &&
        detector.stats().raw_rms_dbfs > -2 && detector.stats().vad_noise_suppressed > 0,
        "DC offset or its startup transient bypassed the highpass/ZCR detector");
    const auto voice = tone(rate / 4, 1000, 0.2);
    detector.reset();
    require_av5_audio(detector.process(voice) == 1 && detector.stats().voice_activity_active,
        "reset fixture failed to activate VAD");
    const auto count = detector.stats().voice_markers_count;
    detector.discontinuity();
    const auto restarted = detector.stats();
    require_av5_audio(!restarted.voice_activity_active && restarted.bandpass_rms_dbfs == -120 &&
        restarted.raw_rms_dbfs == -120 && restarted.zero_crossing_rate == 0 && restarted.voice_markers_count == count,
        "capture discontinuity retained filter/debounce state or lost session marker counts");
    require_av5_audio(detector.process(dc) == 0 && detector.stats().voice_markers_count == count,
        "post-discontinuity DC inherited a stale voice onset");
    const auto suppressed = detector.stats().vad_noise_suppressed;
    detector.discontinuity();
    require_av5_audio(detector.stats().vad_noise_suppressed == suppressed && suppressed > 0,
        "capture discontinuity cleared session rejected-window counts");
    require_av5_audio(detector.process(voice) == 1 && detector.last_marker_sample() < 960,
        "post-discontinuity marker onset did not use the new signal origin");
    detector.reset();
    require_av5_audio(detector.stats().voice_markers_count == 0 && detector.stats().vad_noise_suppressed == 0,
        "new-session reset retained old marker or suppression totals");
}

void test_av5_audio_numeric_edges() {
    rt::AudioVadDetector detector;
    const std::array<float, 3> damaged{std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
    detector.process(damaged);
    require_av5_audio(detector.stats().raw_rms_dbfs == -120 && detector.stats().bandpass_rms_dbfs == -120,
        "nonfinite PCM must not poison the detector energy or filter state");
    const auto speech = tone(rate / 4, 1000, 0.2);
    require_av5_audio(detector.process(speech) == 1 && detector.stats().voice_activity_active,
        "valid speech must recover after nonfinite capture samples");

    constexpr auto first = std::numeric_limits<std::int64_t>::min() + 1;
    constexpr auto last = std::numeric_limits<std::int64_t>::max();
    std::array<float, 8> samples{};
    rt::AudioEngine engine;
    engine.start("synthetic");
    engine.render(samples, first, {}, true);
    require_av5_audio(engine.enqueue_cue(rt::AudioCue::Confirmed, first), "late cue admission failed");
    engine.render(samples, last, {}, true);
    const auto stats = engine.stats();
    require_av5_audio(stats.audio_pts_us >= last - 21 && stats.cue_response_latency_ms > 1.8e16,
        "wide source-clock jump wrapped the sample index or cue delay");
    engine.render(samples, 0);
    require_av5_audio(engine.stats().audio_pts_us == last, "sample clock wrapped past the final representable PTS");
}

void test_av5_audio_cues_and_shared_detector() {
    rt::AudioEngine mic, audible;
    mic.start("synthetic", true);
    audible.start("synthetic");
    std::array<float, 480> clean{}, mixed{};
    std::array<std::int16_t, 480> cues{};
    rt::AudioVadDetector reference;
    constexpr std::int64_t origin = 4'000'000;
    bool heard_cue = false;
    std::uint64_t reference_markers = 0;
    std::vector<std::int64_t> expected_markers;
    for (std::size_t offset = 0; offset < rate * 2; offset += clean.size()) {
        if (offset < rate / 2 && offset % 4800 == 0)
            require_av5_audio(audible.enqueue_cue(rt::AudioCue::Confirmed, origin), "cue-only test could not enqueue cue");
        mic.render(clean, offset ? 0 : origin);
        audible.render(mixed, offset ? 0 : origin, cues);
        heard_cue |= std::any_of(cues.begin(), cues.end(), [](auto sample) { return sample != 0; });
        for (const float sample : clean) {
            if (reference.process(std::span<const float>(&sample, 1))) {
                ++reference_markers;
                expected_markers.push_back(origin + static_cast<std::int64_t>(reference.last_marker_sample()) * 1000000 / rate);
            }
        }
        const auto a = mic.stats(), b = audible.stats();
        const auto expected = reference.stats();
        require_av5_audio(a.bandpass_rms_dbfs == expected.bandpass_rms_dbfs && b.bandpass_rms_dbfs == a.bandpass_rms_dbfs &&
            a.zero_crossing_rate == expected.zero_crossing_rate && b.zero_crossing_rate == a.zero_crossing_rate &&
            a.vad_noise_suppressed == expected.vad_noise_suppressed && b.vad_noise_suppressed == a.vad_noise_suppressed &&
            a.voice_activity_active == expected.voice_activity_active && b.voice_activity_active == a.voice_activity_active &&
            a.voice_markers_count == reference_markers && b.voice_markers_count == reference_markers,
            "AudioEngine diverged from the reusable detector or fed cue output into VAD");
        if (offset < rate - clean.size())
            require_av5_audio(b.voice_markers_count == 0, "cue-only activity self-triggered a microphone marker");
    }
    require_av5_audio(heard_cue && reference_markers == 1, "cue-only fixture or genuine synthetic voice detection is missing");
    for (const auto expected : expected_markers) {
        std::int64_t a = 0, b = 0;
        require_av5_audio(mic.pop_voice_marker(a) && audible.pop_voice_marker(b) && a == expected && b == expected,
            "engine voice marker is not the reusable detector's genuine source-sample onset");
    }
    // A source-PTS discontinuity resets DSP state, even when jumping directly
    // into a speech-band burst. Compare to fresh processing of the actual PCM.
    audible.start("synthetic", true);
    audible.render(mixed, origin, {}, true);
    audible.render(mixed, origin + 1'100'000, {}, true);
    reference.reset();
    reference.process(mixed);
    require_av5_audio(audible.stats().bandpass_rms_dbfs == reference.stats().bandpass_rms_dbfs &&
        audible.stats().zero_crossing_rate == reference.stats().zero_crossing_rate && !audible.stats().voice_activity_active,
        "source discontinuity retained stale bandpass/ZCR or skipped startup debounce");
    audible.start("synthetic", true);
    require_av5_audio(audible.stats().bandpass_rms_dbfs == -120 && audible.stats().vad_noise_suppressed == 0,
        "AudioEngine start retained detector diagnostics");
}

void test_av5_audio_real_queue_watermarks() {
    rt::AudioEngine engine;
    engine.start("synthetic");
    for (int i = 0; i < 64; ++i)
        require_av5_audio(engine.enqueue_cue(rt::AudioCue::Confirmed, 100'000'000 + i), "cue watermark fixture lost capacity");
    auto stats = engine.stats();
    require_av5_audio(stats.cue_queue_size == 64 && stats.cue_queue_high_watermark == 64 &&
        stats.capture_queue_size == 0 && stats.capture_queue_high_watermark == 0,
        "queue diagnostics are not actual bounded SPSC occupancy");
    std::array<float, 1920> pcm{};
    engine.render(pcm, 0);
    stats = engine.stats();
    require_av5_audio(stats.cue_queue_size == 63 && stats.cue_queue_high_watermark == 64,
        "pending cue did not leave the real queue or erased its watermark");
    engine.start("synthetic", true);
    for (int i = 0; i < 90; ++i) engine.render(pcm, 0);
    stats = engine.stats();
    require_av5_audio(stats.marker_queue_size == 2 && stats.marker_queue_high_watermark == 2 && stats.voice_markers_count == 2 &&
        stats.cue_queue_size == 0 && stats.cue_queue_high_watermark == 0,
        "voice-marker queue diagnostics do not follow actual delivered markers or restart");
    std::int64_t pts = 0;
    require_av5_audio(engine.pop_voice_marker(pts) && engine.stats().marker_queue_size == 1 &&
        engine.stats().marker_queue_high_watermark == 2,
        "marker consumption did not reduce occupancy while preserving its watermark");
}

void test_av5_audio_ring_observer() {
    rt::AudioSpscRing<std::uint64_t, 31> ring;
    constexpr std::uint64_t count = 20000;
    std::atomic<bool> done{false}, bad{false};
    // Start full so the peak is deterministic; then exercise three independent
    // threads (producer, consumer and stats observer), not an endpoint reading
    // its own cached cursor.
    for (std::uint64_t i = 0; i < 31; ++i) ring.push(i);
    std::thread producer([&] {
        for (std::uint64_t i = 31; i < count; ++i)
            while (!ring.push(i)) std::this_thread::yield();
    });
    std::thread consumer([&] {
        for (std::uint64_t expected = 0; expected < count; ++expected) {
            std::uint64_t value = 0;
            while (!ring.pop(value)) std::this_thread::yield();
            if (value != expected) bad.store(true, std::memory_order_relaxed);
        }
        done.store(true, std::memory_order_release);
    });
    std::thread observer([&] {
        do {
            if (ring.size() > 31 || ring.high_watermark() != 31) bad.store(true, std::memory_order_relaxed);
        } while (!done.load(std::memory_order_acquire));
    });
    producer.join(); consumer.join(); observer.join();
    require_av5_audio(!bad.load() && ring.size() == 0 && ring.high_watermark() == 31,
        "third-party SPSC stats underflowed, exceeded capacity or corrupted FIFO order");
    ring.clear();
    require_av5_audio(ring.size() == 0 && ring.high_watermark() == 0 && ring.push(7) &&
        ring.size() == 1 && ring.high_watermark() == 1,
        "stopped SPSC reset retained occupancy or high watermark");

    rt::AudioSpscRing<std::uint64_t, 31> sparse;
    std::atomic<std::uint64_t> consumed{0};
    done.store(false);
    bad.store(false);
    std::thread sparse_producer([&] {
        for (std::uint64_t i = 0; i < count; ++i) {
            while (consumed.load(std::memory_order_acquire) != i) std::this_thread::yield();
            if (!sparse.push(i)) bad.store(true);
        }
    });
    std::thread sparse_consumer([&] {
        for (std::uint64_t i = 0; i < count; ++i) {
            std::uint64_t value = 0;
            while (!sparse.pop(value)) std::this_thread::yield();
            if (value != i) bad.store(true);
            consumed.store(i + 1, std::memory_order_release);
        }
        done.store(true, std::memory_order_release);
    });
    std::thread sparse_observer([&] {
        do {
            if (sparse.size() > 1) bad.store(true);
        } while (!done.load(std::memory_order_acquire));
    });
    sparse_producer.join(); sparse_consumer.join(); sparse_observer.join();
    require_av5_audio(!bad.load() && sparse.size() == 0 && sparse.high_watermark() == 1,
        "observer fabricated a full queue from cursors belonging to different instants");
}
} // namespace

void run_av5_audio_tests() {
    test_av5_audio_noise_rejection();
    test_av5_audio_voice_and_chunk_boundaries();
    test_av5_audio_dc_silence_and_reset();
    test_av5_audio_numeric_edges();
    test_av5_audio_cues_and_shared_detector();
    test_av5_audio_real_queue_watermarks();
    test_av5_audio_ring_observer();
}
