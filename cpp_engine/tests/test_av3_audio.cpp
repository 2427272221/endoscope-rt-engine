#include "audio_engine.hpp"
#include "av_sync_controller.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
void require_audio(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
constexpr double pi2 = 6.2831853071795864769;
constexpr int sample_rate = 48000;
std::int64_t pts_at(std::int64_t origin, std::size_t sample) {
    return origin + static_cast<std::int64_t>(sample / sample_rate) * 1000000 +
        static_cast<std::int64_t>(sample % sample_rate) * 1000000 / sample_rate;
}

void test_audio_ring() {
    rt::AudioSpscRing<int, 7> ring;
    int value = -1;
    require_audio(!ring.pop(value) && value == -1, "empty PCM FIFO modifies destination");
    for (int cycle = 0; cycle != 100; ++cycle) {
        for (int i = 0; i != 7; ++i) require_audio(ring.push(cycle * 7 + i), "PCM FIFO loses free slot");
        require_audio(!ring.push(-100), "full PCM FIFO overwrites unread sample");
        for (int i = 0; i != 7; ++i) {
            require_audio(ring.pop(value) && value == cycle * 7 + i, "PCM FIFO wrap changes ordering");
        }
    }
    rt::AudioSpscRing<std::uint64_t, 31> concurrent;
    std::atomic<bool> bad{false};
    constexpr std::uint64_t count = 20000;
    std::thread producer([&] {
        for (std::uint64_t i = 0; i != count; ++i)
            while (!concurrent.push(i)) std::this_thread::yield();
    });
    std::thread consumer([&] {
        for (std::uint64_t i = 0; i != count; ++i) {
            std::uint64_t got;
            while (!concurrent.pop(got)) std::this_thread::yield();
            if (got != i) bad.store(true);
        }
    });
    producer.join(); consumer.join();
    require_audio(!bad.load(), "concurrent PCM FIFO publication corrupts sample");
    ring.clear();
    require_audio(ring.push(42) && ring.pop(value) && value == 42, "PCM FIFO cannot restart");
}

void test_audio_sync() {
    rt::AvSyncController sync;
    const auto earlier = sync.now_us();
    require_audio(sync.now_us() >= earlier && earlier >= 0, "inspection clock is not monotonic");
    require_audio(sync.snapshot().av_sync_state == 0, "unobserved audio is not VIDEO_ONLY");
    require_audio(sync.observe_video(5000000, 4999000) == 5000000, "first video PTS changed");
    sync.observe_audio(5000000, 4999000);
    require_audio(sync.snapshot().av_sync_state == 1, "equal clocks are not synchronized");
    sync.observe_video(5020000, 5019000);
    require_audio(sync.snapshot().av_sync_state == 1, "+20 ms must be synchronized");
    sync.observe_video(5020001, 5019001);
    require_audio(sync.snapshot().av_sync_state == 3 && sync.snapshot().av_sync_offset_ms > 20,
        "video ahead must report AUDIO_LAG");
    sync.observe_audio(5040001, 5039001);
    require_audio(sync.snapshot().av_sync_state == 1, "-20 ms must be synchronized");
    sync.observe_audio(5040002, 5039002);
    require_audio(sync.snapshot().av_sync_state == 2, "audio ahead must report AUDIO_LEAD");
    require_audio(sync.observe_video(5020001, 5019000) == 5020002, "duplicate PTS was not corrected");
    require_audio(sync.snapshot().sync_corrections == 2, "PTS/DTS corrections counted incorrectly");
    require_audio(sync.observe_audio(5040001, 5038000) == 5040003, "regressing audio PTS was not corrected");
    require_audio(sync.snapshot().sync_corrections == 4, "audio DTS regression not counted");
    sync.observe_video(5060000, 5050000); // Ordinary positive jitter is valid.
    sync.observe_audio(5079000, 5060000);
    require_audio(sync.snapshot().sync_corrections == 4, "normal timestamp jitter counted as correction");
    sync.set_audio_enabled(false);
    sync.observe_audio(1, 1);
    require_audio(sync.snapshot().av_sync_state == 0 && sync.snapshot().audio_pts_us == 0,
        "disabled audio retained stale sync state");
    sync.set_audio_enabled(true);
    require_audio(sync.snapshot().av_sync_state == 0, "reenabling audio reused old observation");
    sync.reset();
    require_audio(sync.snapshot().sync_corrections == 0 && sync.snapshot().video_pts_us == 0,
        "inspection reset retained previous timestamps");
    const auto last = std::numeric_limits<std::int64_t>::max();
    sync.observe_video(last, last);
    bool rejected = false;
    try { sync.observe_video(last, last); } catch (const std::overflow_error&) { rejected = true; }
    require_audio(rejected, "terminal PTS silently violated strict ordering");
}

std::vector<float> render_fixture(std::size_t count, std::size_t block, bool mute,
                                 bool cues, std::int64_t origin = 0) {
    rt::AudioEngine engine;
    engine.start("synthetic", mute);
    if (cues) {
        require_audio(engine.enqueue_cue(rt::AudioCue::Confirmed, origin), "confirmed cue rejected");
        require_audio(engine.enqueue_cue(rt::AudioCue::Caution, origin + 200000), "caution cue rejected");
        require_audio(engine.enqueue_cue(rt::AudioCue::Rapid, origin + 500000, 0.8f), "rapid cue rejected");
    }
    std::vector<float> output(count);
    for (std::size_t start = 0; start < count; start += block) {
        const auto n = std::min(block, count - start);
        // Intentionally incorrect following video PTS cannot steer the PCM clock.
        engine.render(std::span<float>(output).subspan(start, n), start ? origin + 99999999 : origin);
        require_audio(engine.stats().audio_pts_us == pts_at(origin, start), "PCM clock copied video timestamp");
    }
    return output;
}

double spectral_power(std::span<const float> samples, double hz) {
    double real = 0, imag = 0;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        real += samples[i] * std::cos(pi2 * hz * i / sample_rate);
        imag += samples[i] * std::sin(pi2 * hz * i / sample_rate);
    }
    return real * real + imag * imag;
}

void test_audio_pcm_and_cues() {
    const auto output = render_fixture(40000, 1920, false, true, 7000000);
    const auto repeated = render_fixture(40000, 137, false, true, 7000000);
    require_audio(output == repeated, "PCM or cue scheduling depends on video chunk size");
    const auto mic = render_fixture(40000, 997, true, true, 7000000);
    require_audio(mic == render_fixture(40000, 256, false, false, 7000000),
        "mute changed environmental capture or left audible cues");
    std::vector<float> cue(output.size());
    for (std::size_t i = 0; i < output.size(); ++i) cue[i] = output[i] - mic[i];
    require_audio(std::abs(cue.front()) < 1e-7f && std::abs(cue[4319]) < 1e-7f && std::abs(cue[4320]) < 1e-7f,
        "confirmed cue envelope has a discontinuous edge or wrong 90 ms duration");
    float peak = 0;
    for (std::size_t i = 0; i != 4320; ++i) peak = std::max(peak, std::abs(cue[i]));
    require_audio(peak > 0.20f && peak <= 0.221f, "confirmed cue level is outside its envelope");
    const auto first = std::span<const float>(cue).subspan(400, 1500);
    const auto second = std::span<const float>(cue).subspan(2500, 1500);
    require_audio(spectral_power(first, 880) > 100 * spectral_power(first, 1174.66),
        "confirmed first tone is not 880 Hz");
    require_audio(spectral_power(second, 1174.66) > 100 * spectral_power(second, 880),
        "confirmed second tone is not 1174.66 Hz");
    require_audio(std::abs(cue[9599]) < 1e-7f && std::abs(cue[9600]) < 1e-7f,
        "future caution cue started early or has an abrupt attack");

    rt::AudioEngine slow, fast;
    slow.start("synthetic"); fast.start("synthetic");
    slow.enqueue_cue(rt::AudioCue::Rapid, 0, 0);
    fast.enqueue_cue(rt::AudioCue::Rapid, 0, 1);
    std::array<float, 11520> slow_pcm{}, fast_pcm{};
    slow.render(slow_pcm, 0); fast.render(fast_pcm, 0);
    const auto room = render_fixture(slow_pcm.size(), 11520, false, false);
    const auto count_pulses = [&](const auto& samples) {
        int pulses = 0;
        bool sounding = false;
        for (std::size_t i = 0; i < samples.size(); i += 240) {
            float level = 0;
            for (std::size_t j = i; j < std::min(i + 240, samples.size()); ++j)
                level = std::max(level, std::abs(samples[j] - room[j]));
            const bool current = level > 0.01f;
            if (current && !sounding) ++pulses;
            sounding = current;
        }
        return pulses;
    };
    require_audio(count_pulses(slow_pcm) == 1 && count_pulses(fast_pcm) == 4,
        "rapid pulse cadence does not follow normalized sweep speed");

    rt::AudioEngine engine;
    engine.start("synthetic");
    std::array<float, 137> odd{};
    engine.render(odd, 1234567);
    require_audio(engine.stats().audio_pts_us == 1234567, "nonzero source origin was not preserved");
    engine.render(odd, -100);
    require_audio(engine.stats().audio_pts_us == 1234567 + 2854, "fractional PCM clock did not advance by sample count");
    engine.render({}, 0);
    require_audio(engine.stats().audio_pts_us == 1237421, "empty render advanced PCM clock");
    engine.stop();
    require_audio(!engine.enabled() && engine.backend() == "off", "audio did not stop");
    engine.start("synthetic");
    require_audio(engine.backend() == "synthetic" && engine.stats().audio_sample_rate == 48000,
        "synthetic backend format is incorrect");
    for (int i = 0; i != 64; ++i)
        require_audio(engine.enqueue_cue(rt::AudioCue::Confirmed, 10000000 + i), "cue FIFO lost available capacity");
    require_audio(!engine.enqueue_cue(rt::AudioCue::Confirmed, 0), "full cue FIFO overwrote queued event");
    engine.start("synthetic", true);
    engine.enqueue_cue(rt::AudioCue::Confirmed, 0);
    std::array<float, 4800> short_output{};
    engine.render(short_output, 0);
    require_audio(engine.stats().acoustic_alerts_played == 0, "muted cue counted as audible alert");
    engine.set_muted(false);
    engine.enqueue_cue(rt::AudioCue::Confirmed, 0);
    engine.render(short_output, 0);
    require_audio(engine.stats().acoustic_alerts_played == 1 &&
        std::abs(engine.stats().cue_response_latency_ms - 100.0) < 0.001,
        "cue response latency is not based on actual PCM onset");
    double mean_square = 0;
    for (float sample : short_output) mean_square += static_cast<double>(sample) * sample;
    const auto db = 10 * std::log10(mean_square / short_output.size());
    require_audio(std::abs(engine.stats().audio_rms_dbfs - db) < 0.0001, "PCM RMS does not measure emitted samples");
    engine.start("off");
    std::fill(short_output.begin(), short_output.end(), 1.0f);
    engine.render(short_output, 555);
    require_audio(!engine.enabled() && !engine.enqueue_cue(rt::AudioCue::Caution, 0) &&
        std::all_of(short_output.begin(), short_output.end(), [](float v) { return v == 0; }) &&
        engine.stats().audio_pts_us == 0, "off backend generated PCM or retained clock state");
    bool rejected = false;
    try { engine.start("not-a-device"); } catch (const std::invalid_argument&) { rejected = true; }
    require_audio(rejected, "invalid audio source silently selected synthetic");
#ifndef _WIN32
    rejected = false;
    try { engine.start("wasapi"); } catch (const std::runtime_error&) { rejected = true; }
    require_audio(rejected && !engine.enabled(), "explicit unavailable WASAPI silently fell back");
    engine.start("auto");
    require_audio(engine.backend() == "synthetic", "non-Windows auto does not select synthetic");
#endif
}

void test_audio_voice_markers() {
    constexpr std::int64_t origin = 9000000;
    rt::AudioEngine mic, with_cues;
    mic.start("synthetic", true);
    with_cues.start("synthetic");
    with_cues.enqueue_cue(rt::AudioCue::Confirmed, origin);
    std::array<float, 137> a{}, b{};
    double envelope_power = 0;
    std::size_t first_rise = 0;
    bool found_rise = false, active_during_burst = false;
    for (std::size_t start = 0; start < 120000; start += a.size()) {
        mic.render(a, start ? 0 : origin);
        with_cues.render(b, start ? 0 : origin);
        if (start > 51000 && start < 60000) active_during_burst |= mic.stats().voice_activity_active;
        for (std::size_t i = 0; i < a.size(); ++i) {
            envelope_power += 0.002 * (static_cast<double>(a[i]) * a[i] - envelope_power);
            if (!found_rise && envelope_power > 0.000144) {
                first_rise = start + i;
                found_rise = true;
            }
        }
        if (start < 48000 - a.size())
            require_audio(!with_cues.stats().voice_activity_active && with_cues.stats().voice_markers_count == 0,
                "cue output self-triggered VAD");
    }
    require_audio(found_rise && active_during_burst && !mic.stats().voice_activity_active,
        "VAD failed sustained onset or hangover release");
    std::int64_t marker = -1, cue_marker = -1;
    require_audio(mic.pop_voice_marker(marker) && marker == pts_at(origin, first_rise),
        "voice marker is not the exact rising-edge sample PTS");
    require_audio(with_cues.pop_voice_marker(cue_marker) && cue_marker == marker,
        "cue output shifted microphone voice marker");
    require_audio(!mic.pop_voice_marker(marker) && mic.stats().voice_markers_count == 1 &&
        with_cues.stats().voice_markers_count == 1, "one voice burst produced repeated markers");

    // Fixture replay verifies sample accounting, not physical device drift.
    // Native device startup/latency/clock drift require actual WASAPI endpoints.
}
} // namespace

void run_av3_audio_tests() {
    test_audio_ring();
    test_audio_sync();
    test_audio_pcm_and_cues();
    test_audio_voice_markers();
}
