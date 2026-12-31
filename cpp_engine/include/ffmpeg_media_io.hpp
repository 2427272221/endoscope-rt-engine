#pragma once

#include "yuv420_view.hpp"

#include <opencv2/core.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rt {

struct MediaFrame {
    cv::Mat bgr;
    std::int64_t pts_us = 0;
    double demux_ms = 0;
    double decode_ms = 0;
    double sws_ms = 0;
    bool hw_decode_active = false;
    bool yuv_simd_active = false;
    Yuv420View yuv;
};

enum class MediaInputErrorKind { Timeout, Disconnected, Cancelled, Other };

class MediaInputError : public std::runtime_error {
public:
    MediaInputError(MediaInputErrorKind kind, const std::string& message)
        : std::runtime_error(message), kind_(kind) {}
    MediaInputErrorKind kind() const noexcept { return kind_; }
private:
    MediaInputErrorKind kind_;
};

// One bounded producer performs demux/decode off the caller thread. Backpressure
// never drops video frames. close/request_interrupt may run concurrently with
// open/read; all other operations require external serialization. Destruction
// requires callers to have returned. Local EOF is false; live EOF is Disconnected.
class FFmpegVideoReader {
public:
    FFmpegVideoReader();
    ~FFmpegVideoReader();
    FFmpegVideoReader(const FFmpegVideoReader&) = delete;
    FFmpegVideoReader& operator=(const FFmpegVideoReader&) = delete;

    // Each open/probe/demux operation has its own deadline (1..60000 ms).
    // A caller rewinding in a worker can also cancel before the new session is published.
    void open(const std::string& path, bool prefer_hardware = true, int timeout_ms = 2000,
              std::stop_token cancel_open = {});
    // Configure before open(); preserved across close/open and reconnects.
    void set_yuv_simd_enabled(bool enabled) noexcept { yuv_simd_enabled_ = enabled; }
    // Retain compatible decoder planes alongside BGR, without copying pixels.
    void set_retain_yuv(bool enabled) noexcept { retain_yuv_ = enabled; }
    bool read(MediaFrame& frame);
    // Look ahead only when a frame is buffered. read() reports EOF/errors.
    bool try_read(MediaFrame& frame);
    // Permanently cancel this session without joining; read then returns false.
    // Resume/reconnect requires open(), never clearing an interrupted demuxer.
    void request_interrupt() noexcept;
    void close() noexcept;
    int width() const;
    int height() const;
    double fps() const;

private:
    struct Impl;
    std::atomic<std::shared_ptr<Impl>> impl_;
    bool yuv_simd_enabled_ = true;
    bool retain_yuv_ = false;
};

struct EncodedAccessUnit {
    std::vector<std::uint8_t> annexb;
    std::int64_t pts_us = 0;
    bool keyframe = false;
};

// Synchronous, reusable, zero-B-frame H.264 encoder. Tries libx264 before QSV;
// encode throws if an encoder delays or misidentifies output.
// Every keyframe carries SPS/PPS and each result is an Annex-B access unit.
class H264StreamEncoder {
public:
    H264StreamEncoder();
    ~H264StreamEncoder();
    H264StreamEncoder(const H264StreamEncoder&) = delete;
    H264StreamEncoder& operator=(const H264StreamEncoder&) = delete;

    void open(int width, int height, double fps);
    EncodedAccessUnit encode(const cv::Mat& bgr, std::int64_t pts_us);
    // Request an IDR without reopening. keyframe reports the actual NAL type;
    // callers can reopen if a backend does not honor the request.
    void request_keyframe() noexcept;
    // Serialized with encode. Change the open codec's live ABR/VBV rates.
    // Manual switches still request an IDR; gradual feedback must pass false.
    void set_bitrate_kbps(int bitrate_kbps, bool request_idr = true);
    struct RateControl {
        std::int64_t bit_rate, rc_max_rate, frame_num;
    };
    RateControl rate_control() const;
    std::string backend() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct EncodedAudioPacket {
    std::vector<std::uint8_t> data;  // Raw AAC access unit, without ADTS.
    std::int64_t pts_us = 0;
    int duration_samples = 0;
};

// Serialized, reusable mono 48 kHz AAC encoder. Source PTS are preserved;
// discontinuities insert silence and overlapping samples are trimmed. AAC
// priming retains its real (possibly negative) PTS, never shifted onto video.
class AACStreamEncoder {
public:
    AACStreamEncoder();
    ~AACStreamEncoder();
    AACStreamEncoder(const AACStreamEncoder&) = delete;
    AACStreamEncoder& operator=(const AACStreamEncoder&) = delete;
    void open();
    std::vector<EncodedAudioPacket> encode(std::span<const float> pcm, std::int64_t pts_us);
    std::vector<EncodedAudioPacket> flush();
    std::string config_hex() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Synchronous encoded-packet counterpart of FMP4VideoRecorder, for callers
// already owning a file-I/O worker. No encoder is opened. Video starts at an
// SPS/PPS-bearing IDR; packet PTS are rebased against that IDR, not wall time.
// finish reports trailer/close failures; destruction only releases resources.
class FMP4EncodedMuxer {
public:
    FMP4EncodedMuxer();
    ~FMP4EncodedMuxer();
    FMP4EncodedMuxer(const FMP4EncodedMuxer&) = delete;
    FMP4EncodedMuxer& operator=(const FMP4EncodedMuxer&) = delete;
    void open(const std::string& path, int width, int height, double fps,
              const EncodedAccessUnit& first_video, bool audio_enabled = true,
              std::string_view audio_config = "1188");
    void append_video(const EncodedAccessUnit& packet);
    void append_audio(const EncodedAudioPacket& packet);
    void finish();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// append never waits for queue space and owns frame/metadata/PCM after admission.
// PCM is mono 48 kHz float on the video's source-media timeline (not wall time).
// Empty PCM supplies one nominal video interval of silence for legacy callers;
// enabled live/replay engines must provide their actual captured/generated PCM.
// Rejected admission drops the whole interval; later PTS gaps become silence.
// pcm_pts_us >= 0 places captured PCM on its own source clock, relative to the
// first admitted video's origin. -1 uses video PTS for compatibility. Overlapping
// PCM is trimmed, never retimestamped; leading/discontinuity gaps become silence.
// Metadata is matched to encoder PTS, including delayed/flush output, then
// inserted as our UUID SEI before the first VCL NAL. Empty metadata adds no SEI.
// close drains admitted frames and flushes codec/muxer; it is not an fsync.
// AAC uses delayed moov initialization so edit lists retain video PTS zero and
// remove audio priming; init bytes need not be readable before the first fragment.
class FMP4VideoRecorder {
public:
    FMP4VideoRecorder();
    ~FMP4VideoRecorder();
    FMP4VideoRecorder(const FMP4VideoRecorder&) = delete;
    FMP4VideoRecorder& operator=(const FMP4VideoRecorder&) = delete;

    // Configure before open. Called on the worker at packet completion with
    // the caller's capture timestamp and BGR/audio-to-encoded wall time.
    void set_on_encoded(std::function<void(std::uint64_t, double)> callback) {
        on_encoded_ = std::move(callback);
    }
    void open(const std::string& path, int width, int height, double fps,
              std::size_t capacity = 8, bool audio_enabled = true);
    bool append(const cv::Mat& bgr, std::int64_t pts_us,
                std::string_view metadata_json = {}, std::span<const float> pcm = {},
                std::int64_t pcm_pts_us = -1, std::uint64_t capture_ns = 0);
    void close() noexcept;
    std::string backend() const;
    std::string error() const;
    std::uint64_t dropped() const;
    std::uint64_t encoded() const;
    // Cumulative wall time in avcodec_send_frame/receive_packet, including flush;
    // excludes BGR conversion, queue waiting, and mux/file I/O.
    double encode_ms() const;
    std::string audio_backend() const;
    double audio_encode_ms() const;
    // Timeline samples include discontinuity silence, but exclude AAC tail padding.
    std::uint64_t audio_samples() const;
    std::uint64_t audio_padding_samples() const;
    std::uint64_t audio_gap_samples() const;
    std::uint64_t audio_overlap_samples() const;

private:
    std::function<void(std::uint64_t, double)> on_encoded_;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rt
