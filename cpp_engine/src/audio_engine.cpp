#include "audio_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <future>
#include <limits>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <audioclient.h>
#include <mmdeviceapi.h>
#include <mmreg.h>
#include <ks.h>
#include <ksmedia.h>
#endif

namespace rt {
namespace {
constexpr int rate = 48000;
constexpr double tau = 6.2831853071795864769;
constexpr auto no_pts = std::numeric_limits<std::int64_t>::min();
std::int64_t sample_time(std::int64_t origin, std::uint64_t samples) noexcept {
    constexpr auto limit = std::numeric_limits<std::int64_t>::max();
    const auto available = static_cast<std::uint64_t>(limit) - static_cast<std::uint64_t>(origin);
    const auto seconds = samples / rate;
    const auto fraction = (samples % rate) * 1000000 / rate;
    if (seconds > available / 1000000 || fraction > available - seconds * 1000000) return limit;
    return static_cast<std::int64_t>(static_cast<std::uint64_t>(origin) + seconds * 1000000 + fraction);
}
struct CueRequest { AudioCue cue; std::int64_t pts; float speed; std::int64_t enqueued_us; };
struct PlaybackSample { float value = 0; std::int64_t enqueued_us = no_pts; };
struct CaptureSample { float value = 0; bool discontinuity = false; std::uint64_t index = 0; };
struct BiquadCoefficients { double b0, b1, b2, a1, a2; };
BiquadCoefficients butterworth(double hz, bool highpass) noexcept {
    const double omega = tau * hz / rate;
    const double cosine = std::cos(omega), alpha = std::sin(omega) / std::sqrt(2.0);
    const double denominator = 1 + alpha;
    const double b0 = (1 + (highpass ? cosine : -cosine)) / (2 * denominator);
    return {b0, (highpass ? -2 : 2) * b0, b0,
        -2 * cosine / denominator, (1 - alpha) / denominator};
}
const auto highpass = butterworth(300, true);
const auto lowpass = butterworth(3400, false);
double filter(double input, const BiquadCoefficients& c, double& z1, double& z2) noexcept {
    const double output = c.b0 * input + z1;
    z1 = c.b1 * input - c.a1 * output + z2;
    z2 = c.b2 * input - c.a2 * output;
    return output;
}
float power_dbfs(double power) noexcept {
    return static_cast<float>(10 * std::log10(std::max(power, 1e-12)));
}
static_assert(std::atomic<std::int64_t>::is_always_lock_free &&
              std::atomic<double>::is_always_lock_free &&
              std::atomic<float>::is_always_lock_free,
              "The real-time audio path requires lock-free scalar atomics");
#ifdef _WIN32
template<class T> struct ComPtr {
    T* p = nullptr;
    ~ComPtr() { if (p) p->Release(); }
    T* operator->() const noexcept { return p; }
    T** put() noexcept { return &p; }
};
struct MixFormat {
    WAVEFORMATEX* p = nullptr;
    ~MixFormat() { CoTaskMemFree(p); }
};
class WasapiError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};
void check(HRESULT hr, const char* what) {
    if (FAILED(hr)) throw WasapiError(std::string("WASAPI ") + what +
        " failed (HRESULT " + std::to_string(static_cast<unsigned long>(hr)) + ")");
}
struct NativeFormat {
    unsigned channels = 0, hz = 0, bytes = 0, stride = 0;
    bool floating = false;
    explicit NativeFormat(const WAVEFORMATEX* f) {
        channels = f->nChannels; hz = f->nSamplesPerSec;
        bytes = f->wBitsPerSample / 8; stride = f->nBlockAlign;
        WORD tag = f->wFormatTag;
        if (tag == WAVE_FORMAT_EXTENSIBLE && f->cbSize >= 22) {
            const auto* ext = reinterpret_cast<const WAVEFORMATEXTENSIBLE*>(f);
            if (IsEqualGUID(ext->SubFormat, KSDATAFORMAT_SUBTYPE_IEEE_FLOAT)) tag = WAVE_FORMAT_IEEE_FLOAT;
            else if (IsEqualGUID(ext->SubFormat, KSDATAFORMAT_SUBTYPE_PCM)) tag = WAVE_FORMAT_PCM;
        }
        floating = tag == WAVE_FORMAT_IEEE_FLOAT;
        if (!channels || !hz || stride != channels * bytes ||
            (floating ? (bytes != 4 && bytes != 8) :
             (tag != WAVE_FORMAT_PCM || bytes < 1 || bytes > 4)))
            throw WasapiError("WASAPI unsupported native mix format");
    }
    float read(const BYTE* p) const noexcept {
        if (floating) {
            if (bytes == 4) {
                float v; std::memcpy(&v, p, 4);
                return std::isfinite(v) ? std::clamp(v, -1.0f, 1.0f) : 0;
            }
            double v; std::memcpy(&v, p, 8);
            return std::isfinite(v) ? static_cast<float>(std::clamp(v, -1.0, 1.0)) : 0;
        }
        if (bytes == 1) return (static_cast<int>(*p) - 128) / 128.0f;
        std::uint32_t bits = 0;
        for (unsigned b = 0; b < bytes; ++b) bits |= static_cast<std::uint32_t>(p[b]) << (8 * b);
        if (bytes < 4 && (bits & (1u << (bytes * 8 - 1)))) bits |= ~((1u << (bytes * 8)) - 1);
        std::int32_t value; std::memcpy(&value, &bits, 4);
        return static_cast<float>(value / std::ldexp(1.0, bytes * 8 - 1));
    }
    void write(BYTE* p, float value) const noexcept {
        value = std::clamp(value, -1.0f, 1.0f);
        if (floating) {
            if (bytes == 4) std::memcpy(p, &value, 4);
            else { const double v = value; std::memcpy(p, &v, 8); }
        } else if (bytes == 1) *p = static_cast<BYTE>(std::clamp(std::lround(value * 127 + 128), 0L, 255L));
        else {
            const auto top = (std::uint64_t{1} << (bytes * 8 - 1)) - 1;
            const auto v = static_cast<std::int32_t>(std::llround(value * static_cast<double>(top)));
            const auto bits = static_cast<std::uint32_t>(v);
            for (unsigned b = 0; b < bytes; ++b) p[b] = static_cast<BYTE>(bits >> (8 * b));
        }
    }
};
#endif
} // namespace

void AudioVadDetector::reset() noexcept { *this = AudioVadDetector{}; }
void AudioVadDetector::discontinuity() noexcept {
    const auto markers = marker_count_, suppressed = suppressed_;
    reset();
    marker_count_ = markers;
    suppressed_ = suppressed;
}
std::uint64_t AudioVadDetector::process(std::span<const float> samples) noexcept {
    const auto before = marker_count_;
    for (float sample : samples) {
        if (!std::isfinite(sample)) sample = 0;
        const double band = filter(filter(sample, highpass, high_z1_, high_z2_), lowpass, low_z1_, low_z2_);
        raw_power_ += 0.002 * (static_cast<double>(sample) * sample - raw_power_);
        band_power_ += 0.002 * (band * band - band_power_);
        const double threshold = std::max(0.000144, noise_power_ * 16);
        const bool raw = raw_power_ > threshold;
        if (raw && !raw_above_) raw_onset_ = sample_count_;
        raw_above_ = raw;

        crossing_count_ -= crossings_[window_position_];
        const auto crossed = static_cast<std::uint8_t>(sample_count_ && ((band < 0) != (previous_band_ < 0)));
        crossings_[window_position_] = crossed;
        crossing_count_ += crossed;
        previous_band_ = band;
        if (++window_position_ == window_samples) window_position_ = 0;
        if (window_filled_ < window_samples) ++window_filled_;
        // Require a full short window: startup filter transients alone must
        // never satisfy the onset debounce (including loud 60 Hz and DC).
        const bool joint = window_filled_ == window_samples && band_power_ > threshold &&
            crossing_count_ >= 0.04 * window_samples && crossing_count_ <= 0.35 * window_samples;
        if (joint) {
            quiet_samples_ = 0;
            if (!active_) {
                // Retain an immediately preceding raw onset, not a stale
                // mechanical-noise rise from before speech entered the band.
                if (!rise_samples_) rise_sample_ = raw && sample_count_ - raw_onset_ < window_samples ?
                    raw_onset_ : sample_count_;
                if (++rise_samples_ == 960) {
                    active_ = true;
                    last_marker_sample_ = rise_sample_;
                    ++marker_count_;
                }
            }
        } else {
            rise_samples_ = 0;
            if (active_ && ++quiet_samples_ >= 4800) active_ = false;
        }
        // Keep the legacy raw-energy onset/noise estimator, but never let it
        // bypass the bandpass/ZCR confirmation or marker debounce above.
        if (!raw && !active_) noise_power_ += 0.00004 * (raw_power_ - noise_power_);
        if (!window_position_ && raw && !joint) ++suppressed_;
        ++sample_count_;
    }
    return marker_count_ - before;
}
AudioVadStats AudioVadDetector::stats() const noexcept {
    return {power_dbfs(raw_power_), power_dbfs(band_power_),
        window_filled_ ? static_cast<float>(crossing_count_) / window_filled_ : 0,
        active_, marker_count_, suppressed_};
}

struct AudioEngine::Impl {
    AudioSpscRing<CueRequest, 64> cues;
    AudioSpscRing<std::int64_t, 128> markers;
    AudioSpscRing<CaptureSample, 96000> capture;
    AudioSpscRing<PlaybackSample, 96000> playback;
    std::atomic<bool> on{false}, muted{false}, quit{false};
    std::atomic<std::int64_t> capture_origin{no_pts}, capture_head{no_pts}, published_pts{0};
    std::atomic<float> rms{-120}, band_rms{-120}, zcr{0};
    std::atomic<bool> voice{false};
    std::atomic<std::uint64_t> alerts{0}, marker_count{0}, suppressed{0};
    std::atomic<double> latency{0};
    std::string backend = "off";
    Clock::time_point t0 = Clock::now();
    bool supplied_origin = false;
    std::thread worker;
    std::uint64_t sample_count = 0;
    std::int64_t origin = no_pts;
    CueRequest pending{}, active{};
    bool has_pending = false, has_active = false;
    std::uint32_t cue_sample = 0;
    double cue_phase = 0;
    AudioVadDetector detector;
    std::uint64_t detector_origin_index = 0;
    std::int64_t cue_onset_enqueued_us = no_pts;

    void reset() noexcept {
        cues.clear(); markers.clear(); capture.clear(); playback.clear();
        capture_origin.store(no_pts); capture_head.store(no_pts); published_pts.store(0); rms.store(-120);
        voice.store(false); alerts.store(0); marker_count.store(0); latency.store(0);
        band_rms.store(-120); zcr.store(0); suppressed.store(0);
        sample_count = 0; origin = no_pts; has_pending = has_active = false;
        cue_sample = 0; cue_phase = 0;
        detector.reset(); detector_origin_index = 0;
        cue_onset_enqueued_us = no_pts;
    }

    float microphone(std::uint64_t index) noexcept {
        // Deterministic fixture input, never derived from cues: quiet room tone
        // followed by a 300 ms speech-like harmonic burst each two seconds.
        const auto local = index % (2 * rate);
        const double t = static_cast<double>(index) / rate;
        float v = static_cast<float>(0.002 * std::sin(tau * 173 * t));
        if (local >= rate && local < rate + 14400) {
            const double x = static_cast<double>(local - rate);
            const double envelope = std::min({1.0, x / 240.0, (14400.0 - x) / 240.0});
            v += static_cast<float>(envelope * (0.13 * std::sin(tau * 1200 * t) +
                0.05 * std::sin(tau * 2400 * t)));
        }
        return v;
    }

    void detect_voice(float mic) noexcept {
        if (detector.process(std::span<const float>(&mic, 1))) {
            const auto onset = sample_time(origin, detector_origin_index + detector.last_marker_sample());
            // Count only delivered markers; overflow drops newest.
            if (markers.push(onset)) marker_count.fetch_add(1, std::memory_order_relaxed);
        }
    }

    float cue(std::int64_t pts) noexcept {
        if (!has_pending) has_pending = cues.pop(pending);
        if (!has_active && has_pending && pending.pts <= pts) {
            active = pending; has_pending = false;
            cue_sample = 0; cue_phase = 0;
            // Muted requests are consumed, not held for an unexpected later beep.
            has_active = !muted.load(std::memory_order_relaxed);
            if (has_active) {
                if (backend == "wasapi") cue_onset_enqueued_us = active.enqueued_us;
                else {
                    alerts.fetch_add(1, std::memory_order_relaxed);
                    const auto delay = static_cast<std::uint64_t>(pts) - static_cast<std::uint64_t>(active.pts);
                    latency.store(static_cast<double>(delay) / 1000, std::memory_order_relaxed);
                }
            }
        }
        if (!has_active) return 0;
        const bool confirmed = active.cue == AudioCue::Confirmed;
        const std::uint32_t duration = confirmed ? 4320u : active.cue == AudioCue::Caution ? 9600u : 11520u;
        const double frequency = confirmed ? (cue_sample < 2160 ? 880 : 1174.66) :
            (active.cue == AudioCue::Caution ? 330.0 : 220.0);
        double envelope = std::min({1.0, cue_sample / 240.0, (duration - cue_sample - 1) / 240.0});
        if (!confirmed) {
            const double pulse_hz = active.cue == AudioCue::Caution ? 5.0 :
                4.0 + std::clamp(static_cast<double>(active.speed), 0.0, 1.0) * 12.0;
            const double pulse = std::fmod(cue_sample * pulse_hz / rate, 1.0);
            envelope *= pulse < 0.45 ? std::sin(3.141592653589793 * pulse / 0.45) : 0;
        }
        const float output = muted.load(std::memory_order_relaxed) ? 0 :
            static_cast<float>(0.22 * envelope * std::sin(cue_phase));
        cue_phase = std::fmod(cue_phase + tau * frequency / rate, tau);
        if (++cue_sample >= duration) has_active = false;
        return output;
    }

#ifdef _WIN32
    void native_worker(std::promise<bool> startup, bool allow_missing) noexcept {
        bool announced = false;
        const HRESULT initialized = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        try {
            check(initialized, "COM initialization");
            {
                ComPtr<IMMDeviceEnumerator> devices;
                check(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                    __uuidof(IMMDeviceEnumerator), reinterpret_cast<void**>(devices.put())), "enumeration");
                ComPtr<IMMDevice> input, output;
                const HRESULT in_hr = devices->GetDefaultAudioEndpoint(eCapture, eConsole, input.put());
                const HRESULT out_hr = devices->GetDefaultAudioEndpoint(eRender, eConsole, output.put());
                if (allow_missing && (in_hr == E_NOTFOUND || out_hr == E_NOTFOUND)) {
                    startup.set_value(false); announced = true;
                } else {
                    check(in_hr, "default capture endpoint"); check(out_hr, "default render endpoint");
                    ComPtr<IAudioClient> in_client, out_client;
                    check(input->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr,
                        reinterpret_cast<void**>(in_client.put())), "capture activation");
                    check(output->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr,
                        reinterpret_cast<void**>(out_client.put())), "render activation");
                    MixFormat in_mix, out_mix;
                    check(in_client->GetMixFormat(&in_mix.p), "capture mix format");
                    check(out_client->GetMixFormat(&out_mix.p), "render mix format");
                    const NativeFormat in_format(in_mix.p), out_format(out_mix.p);
                    constexpr REFERENCE_TIME buffer_time = 200000; // 20 ms, bounded shared-mode buffers.
                    check(in_client->Initialize(AUDCLNT_SHAREMODE_SHARED, 0, buffer_time, 0, in_mix.p, nullptr), "capture initialize");
                    check(out_client->Initialize(AUDCLNT_SHAREMODE_SHARED, 0, buffer_time, 0, out_mix.p, nullptr), "render initialize");
                    ComPtr<IAudioCaptureClient> recorder;
                    ComPtr<IAudioRenderClient> player;
                    check(in_client->GetService(__uuidof(IAudioCaptureClient), reinterpret_cast<void**>(recorder.put())), "capture service");
                    check(out_client->GetService(__uuidof(IAudioRenderClient), reinterpret_cast<void**>(player.put())), "render service");
                    UINT32 output_capacity = 0;
                    check(out_client->GetBufferSize(&output_capacity), "render capacity");
                    check(in_client->Start(), "capture start");
                    check(out_client->Start(), "render start");
                    on.store(true, std::memory_order_release);
                    startup.set_value(true); announced = true;
                    double input_position = 0, next_input = 0;
                    std::uint64_t captured_samples = 0, first_device_position = 0;
                    bool first_capture_packet = true;
                    float previous_input = 0;
                    double output_phase = 0;
                    PlaybackSample output_a{}, output_b{};
                    bool output_initialized = false;
                    LARGE_INTEGER qpc_frequency;
                    QueryPerformanceFrequency(&qpc_frequency);
                    while (!quit.load(std::memory_order_acquire) && on.load(std::memory_order_acquire)) {
                        UINT32 packet = 0;
                        if (FAILED(recorder->GetNextPacketSize(&packet))) break;
                        while (packet && !quit.load(std::memory_order_acquire)) {
                            BYTE* data = nullptr; UINT32 frames = 0; DWORD flags = 0;
                            UINT64 position = 0, qpc = 0;
                            if (FAILED(recorder->GetBuffer(&data, &frames, &flags, &position, &qpc))) {
                                on.store(false, std::memory_order_release);
                                break;
                            }
                            if (first_capture_packet) {
                                first_device_position = position;
                                first_capture_packet = false;
                            } else if (!(flags & AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR) && position >= first_device_position) {
                                const double packet_position = static_cast<double>(position - first_device_position);
                                if (packet_position > input_position) {
                                    // A device discontinuity is elapsed sample time, not
                                    // permission to collapse a hole in the capture clock.
                                    input_position = packet_position;
                                    captured_samples = static_cast<std::uint64_t>(std::ceil(packet_position * rate / in_format.hz));
                                    next_input = static_cast<double>(captured_samples) * in_format.hz / rate;
                                    previous_input = 0;
                                }
                            }
                            if (capture_origin.load(std::memory_order_relaxed) == no_pts) {
                                const auto now = Clock::now();
                                LARGE_INTEGER current; QueryPerformanceCounter(&current);
                                const long double now_100ns = static_cast<long double>(current.QuadPart) * 10000000 / qpc_frequency.QuadPart;
                                const auto age_us = flags & AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR ?
                                    static_cast<std::int64_t>(frames) * 1000000 / in_format.hz :
                                    static_cast<std::int64_t>((now_100ns - qpc) / 10);
                                capture_origin.store(std::chrono::duration_cast<std::chrono::microseconds>(now - t0).count() - age_us,
                                    std::memory_order_release);
                            }
                            bool discontinuity = (flags & AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY) != 0;
                            for (UINT32 f = 0; f < frames; ++f) {
                                float mono = 0;
                                if (!(flags & AUDCLNT_BUFFERFLAGS_SILENT)) {
                                    for (unsigned c = 0; c < in_format.channels; ++c)
                                        mono += in_format.read(data + f * in_format.stride + c * in_format.bytes);
                                    mono /= in_format.channels;
                                }
                                // Streaming linear resampler: position is in native input frames.
                                while (next_input <= input_position) {
                                    const double fraction = input_position ? next_input - (input_position - 1) : 1;
                                    const float value = static_cast<float>(previous_input + (mono - previous_input) * fraction);
                                    // Preserve the hardware-derived counter even on overflow.
                                    // A later reader sees the gap instead of compressed time.
                                    capture.push({value, discontinuity, captured_samples++});
                                    discontinuity = false;
                                    next_input += static_cast<double>(in_format.hz) / rate;
                                }
                                previous_input = mono; ++input_position;
                            }
                            capture_head.store(sample_time(capture_origin.load(std::memory_order_relaxed), captured_samples),
                                               std::memory_order_release);
                            if (FAILED(recorder->ReleaseBuffer(frames)) || FAILED(recorder->GetNextPacketSize(&packet))) {
                                on.store(false, std::memory_order_release);
                                break;
                            }
                        }
                        if (quit.load(std::memory_order_acquire) || !on.load(std::memory_order_acquire)) break;
                        UINT32 padding = 0;
                        if (FAILED(out_client->GetCurrentPadding(&padding))) break;
                        const UINT32 available = output_capacity - padding;
                        if (available) {
                            BYTE* data = nullptr;
                            if (FAILED(player->GetBuffer(available, &data))) break;
                            for (UINT32 f = 0; f < available; ++f) {
                                if (!output_initialized) {
                                    playback.pop(output_a);
                                    playback.pop(output_b);
                                    output_initialized = true;
                                }
                                const bool is_muted = muted.load(std::memory_order_relaxed);
                                if (output_a.enqueued_us != no_pts) {
                                    if (!is_muted) {
                                        const auto scheduled_us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count() +
                                            static_cast<std::int64_t>(padding + f) * 1000000 / out_format.hz;
                                        latency.store(std::max(0.0, static_cast<double>(scheduled_us - output_a.enqueued_us) / 1000),
                                            std::memory_order_relaxed);
                                        alerts.fetch_add(1, std::memory_order_relaxed);
                                    }
                                    output_a.enqueued_us = no_pts;
                                }
                                const float sample = is_muted ? 0 :
                                    static_cast<float>(output_a.value + (output_b.value - output_a.value) * output_phase);
                                for (unsigned c = 0; c < out_format.channels; ++c)
                                    out_format.write(data + f * out_format.stride + c * out_format.bytes, sample);
                                output_phase += static_cast<double>(rate) / out_format.hz;
                                while (output_phase >= 1) {
                                    output_phase -= 1; output_a = output_b;
                                    if (!playback.pop(output_b)) output_b = {};
                                }
                            }
                            if (FAILED(player->ReleaseBuffer(available, 0))) break;
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    }
                    in_client->Stop(); out_client->Stop();
                    if (!quit.load(std::memory_order_acquire)) on.store(false, std::memory_order_release);
                }
            }
        } catch (...) {
            if (!announced) startup.set_exception(std::current_exception());
            else on.store(false, std::memory_order_release);
        }
        if (SUCCEEDED(initialized)) CoUninitialize();
    }
#endif
};

AudioEngine::AudioEngine() : impl_(std::make_unique<Impl>()) {}
AudioEngine::~AudioEngine() { stop(); }
void AudioEngine::set_time_origin(Clock::time_point origin) noexcept {
    impl_->t0 = origin;
    impl_->supplied_origin = true;
}
void AudioEngine::start(const std::string& source, bool mute) {
    stop();
    auto& s = *impl_;
    if (source != "auto" && source != "wasapi" && source != "synthetic" && source != "off")
        throw std::invalid_argument("audio source must be auto, wasapi, synthetic, or off");
    s.reset(); s.muted.store(mute); s.quit.store(false);
    if (!s.supplied_origin) s.t0 = Clock::now();
    if (source == "off") return;
    if (source == "auto" || source == "wasapi") {
#ifdef _WIN32
        std::promise<bool> startup;
        auto result = startup.get_future();
        s.worker = std::thread([&s, allow_missing = source == "auto", p = std::move(startup)]() mutable {
            s.native_worker(std::move(p), allow_missing);
        });
        try {
            if (result.get()) { s.backend = "wasapi"; return; }
            s.worker.join();
        } catch (const WasapiError&) {
            s.quit.store(true);
            s.worker.join();
            if (source == "wasapi") throw;
            // Auto only: native setup is fully torn down before using the
            // deterministic fixture. Allocation and programming errors escape.
            s.reset(); s.quit.store(false);
        } catch (...) { s.quit.store(true); s.worker.join(); throw; }
#else
        if (source == "wasapi") throw std::runtime_error("WASAPI is available only on Windows");
#endif
    }
    s.backend = "synthetic"; s.on.store(true);
}
void AudioEngine::stop() noexcept {
    impl_->quit.store(true, std::memory_order_release);
    if (impl_->worker.joinable()) impl_->worker.join();
    impl_->on.store(false, std::memory_order_release);
    impl_->backend = "off";
}
void AudioEngine::set_muted(bool value) noexcept { impl_->muted.store(value, std::memory_order_relaxed); }
std::string AudioEngine::backend() const { return enabled() ? impl_->backend : "off"; }
bool AudioEngine::enabled() const noexcept { return impl_->on.load(std::memory_order_acquire); }
bool AudioEngine::enqueue_cue(AudioCue cue, std::int64_t pts, float speed) noexcept {
    if (!enabled() || !std::isfinite(speed)) return false;
    if (cue != AudioCue::Confirmed && cue != AudioCue::Caution && cue != AudioCue::Rapid) return false;
    const auto enqueued_us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - impl_->t0).count();
    return impl_->cues.push({cue, pts, speed, enqueued_us});
}
std::int64_t AudioEngine::capture_head_us() const noexcept {
    return impl_->capture_head.load(std::memory_order_acquire);
}
void AudioEngine::render(std::span<float> mono, std::int64_t pts,
                         std::span<std::int16_t> cues, bool align_to_pts) noexcept {
    auto& s = *impl_;
    if (!cues.empty()) std::fill(cues.begin(), cues.end(), std::int16_t{0});
    if (!enabled()) { std::fill(mono.begin(), mono.end(), 0.0f); return; }
    if (mono.empty()) return;
    const bool native = s.backend == "wasapi";
    if (s.origin == no_pts) {
        s.origin = native ? s.capture_origin.load(std::memory_order_acquire) : pts;
        if (!native && s.origin == no_pts) { std::fill(mono.begin(), mono.end(), 0.0f); return; }
    }
    if (!native) {
        if (align_to_pts) {
            // Index into the media timeline, not the number of rendered video
            // frames. Round absolute boundaries so fractional FPS cannot drift.
            const auto elapsed = pts > s.origin ?
                static_cast<std::uint64_t>(pts) - static_cast<std::uint64_t>(s.origin) : 0;
            const auto index = elapsed / 1000000 * rate + (elapsed % 1000000 * rate + 500000) / 1000000;
            if (index != s.sample_count) {
                s.detector.discontinuity();
                s.detector_origin_index = index;
            }
            if (index > s.sample_count) {
                // Advance an active envelope through dropped video, not the entire gap.
                while (s.has_active && s.sample_count < index)
                    s.cue(sample_time(s.origin, s.sample_count++));
            }
            s.sample_count = index;
        }
        s.published_pts.store(sample_time(s.origin, s.sample_count), std::memory_order_release);
    }
    const auto render_pts = native ? std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - s.t0).count() : 0;
    bool observed_capture = false;
    std::uint64_t output_index = 0;
    double energy = 0;
    for (float& sample : mono) {
        float mic = 0;
        const auto sample_pts = native ? sample_time(render_pts, output_index) : sample_time(s.origin, s.sample_count);
        if (native) {
            CaptureSample captured;
            while (s.origin != no_pts && s.capture.pop(captured)) {
                if (align_to_pts && !observed_capture && sample_time(s.origin, captured.index) < pts) continue;
                if (captured.discontinuity || captured.index != s.sample_count) {
                    s.detector.discontinuity();
                    s.detector_origin_index = captured.index;
                }
                s.sample_count = captured.index + 1;
                if (!observed_capture) {
                    s.published_pts.store(sample_time(s.origin, captured.index), std::memory_order_release);
                    observed_capture = true;
                }
                mic = captured.value;
                s.detect_voice(mic);
                break;
            }
        } else {
            mic = s.microphone(s.sample_count++);
            s.detect_voice(mic);
        }
        // Device underflow is silence, not fabricated capture progress. Cue
        // playback still follows its own actual wall-clock render scheduling.
        const float cue = s.cue(sample_pts);
        sample = std::clamp(mic + cue, -1.0f, 1.0f);
        if (output_index < cues.size()) cues[output_index] = static_cast<std::int16_t>(std::lround(cue * 32767));
        if (native) {
            s.playback.push({cue, s.cue_onset_enqueued_us});
            s.cue_onset_enqueued_us = no_pts;
        }
        energy += static_cast<double>(sample) * sample;
        ++output_index;
    }
    s.rms.store(power_dbfs(energy / mono.size()), std::memory_order_relaxed);
    const auto vad = s.detector.stats();
    s.voice.store(vad.voice_activity_active, std::memory_order_relaxed);
    s.band_rms.store(vad.bandpass_rms_dbfs, std::memory_order_relaxed);
    s.zcr.store(vad.zero_crossing_rate, std::memory_order_relaxed);
    s.suppressed.store(vad.vad_noise_suppressed, std::memory_order_relaxed);
}
AudioStats AudioEngine::stats() const noexcept {
    const auto& s = *impl_;
    return {s.published_pts.load(std::memory_order_acquire), s.rms.load(std::memory_order_relaxed),
        s.voice.load(std::memory_order_relaxed), s.alerts.load(std::memory_order_relaxed),
        s.marker_count.load(std::memory_order_relaxed), rate, s.latency.load(std::memory_order_relaxed),
        s.band_rms.load(std::memory_order_relaxed), s.zcr.load(std::memory_order_relaxed),
        s.suppressed.load(std::memory_order_relaxed),
        s.capture.size(), s.capture.high_watermark(), s.cues.size(), s.cues.high_watermark(),
        s.markers.size(), s.markers.high_watermark()};
}
bool AudioEngine::pop_voice_marker(std::int64_t& pts) noexcept { return impl_->markers.pop(pts); }

} // namespace rt
