#include "audio_engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <span>

namespace {
// Exercise exactly the detector instantiated by AudioEngine, without WASAPI,
// synthetic render cues, wall-clock pacing or a second Python VAD algorithm.
// AV-4 detect_voice energy floor and 20/100 ms debounce, fed the same PCM.
struct LegacyEnergyVad {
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

void run_case(const char* name, bool speech, double phase) {
    constexpr int sample_rate = 48000;
    constexpr int chunk_samples = 960;
    constexpr int chunks = 180; // 3.6 s: four complete bursts and a final 200 ms burst.
    rt::AudioVadDetector detector;
    LegacyEnergyVad legacy;
    detector.reset();
    std::array<float, chunk_samples> pcm{};
    double raw_sum = 0, band_sum = 0, zcr_sum = 0;
    int signal_windows = 0, raw_energy_positive_windows = 0;
    std::uint64_t markers = 0;
    std::cout << "{\"name\":\"" << name << "\",\"sample_rate\":" << sample_rate
              << ",\"samples\":" << chunks * chunk_samples
              << ",\"raw_energy_diagnostic_threshold_dbfs\":-35,\"windows\":[";
    for (int chunk = 0; chunk < chunks; ++chunk) {
        for (int i = 0; i < chunk_samples; ++i) {
            const int sample = chunk * chunk_samples + i;
            const double t = double(sample) / sample_rate;
            const double in_cycle = std::fmod(t, 0.8);
            // Common 200 ms quiet lead-in; voiced/noise portion 400 ms.
            const bool signal = in_cycle >= 0.2 && in_cycle < 0.6;
            const double amplitude = speech ? 0.16 * (1 + 0.6 * std::sin(2 * std::numbers::pi * 5 * t)) : 0.95;
            pcm[static_cast<std::size_t>(i)] = signal ? static_cast<float>(
                amplitude * std::sin(2 * std::numbers::pi * (speech ? 1000 : 60) * t + phase)) : 0;
        }
        markers += detector.process(std::span<const float>(pcm));
        legacy.process(pcm);
        const auto s = detector.stats();
        const double midpoint = (chunk + 0.5) * chunk_samples / sample_rate;
        const double in_cycle = std::fmod(midpoint, 0.8);
        if (in_cycle >= 0.2 && in_cycle < 0.6) {
            ++signal_windows;
            raw_sum += s.raw_rms_dbfs;
            band_sum += s.bandpass_rms_dbfs;
            zcr_sum += s.zero_crossing_rate;
        }
        if (s.raw_rms_dbfs > -35) ++raw_energy_positive_windows;
        if (chunk) std::cout << ',';
        std::cout << "{\"end_sample\":" << (chunk + 1) * chunk_samples
                  << ",\"raw_rms_dbfs\":" << s.raw_rms_dbfs
                  << ",\"bandpass_rms_dbfs\":" << s.bandpass_rms_dbfs
                  << ",\"zero_crossing_rate\":" << s.zero_crossing_rate
                  << ",\"active\":" << (s.voice_activity_active ? "true" : "false") << '}';
    }
    const auto stats = detector.stats();
    std::cout << "],\"markers\":" << markers
              << ",\"legacy_energy_markers\":" << legacy.markers
              << ",\"voice_markers_count\":" << stats.voice_markers_count
              << ",\"noise_suppressed_windows\":" << stats.vad_noise_suppressed
              << ",\"raw_energy_positive_windows\":" << raw_energy_positive_windows
              << ",\"signal_raw_mean_dbfs\":" << raw_sum / signal_windows
              << ",\"signal_bandpass_mean_dbfs\":" << band_sum / signal_windows
              << ",\"signal_zcr_mean\":" << zcr_sum / signal_windows << '}';
}
} // namespace

int main() {
    std::cout << std::setprecision(12)
              << "{\"detector\":\"rt::AudioVadDetector (production)\",\"cases\":[";
    run_case("strong_60hz_phase0", false, 0);
    std::cout << ',';
    run_case("strong_60hz_phase90", false, std::numbers::pi / 2);
    std::cout << ',';
    run_case("am_1khz_5hz_envelope", true, 0);
    std::cout << "]}\n";
    return 0;
}
