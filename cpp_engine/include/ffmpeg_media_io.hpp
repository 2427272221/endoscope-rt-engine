#pragma once

#include <opencv2/core.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace rt {

struct MediaFrame {
    cv::Mat bgr;
    std::int64_t pts_us = 0;
    double demux_ms = 0;
    double decode_ms = 0;
    double sws_ms = 0;
    bool hw_decode_active = false;
};

// One bounded producer performs demux/decode off the caller thread. Backpressure
// never drops video frames; close interrupts demux and unblocks queue operations.
class FFmpegVideoReader {
public:
    FFmpegVideoReader();
    ~FFmpegVideoReader();
    FFmpegVideoReader(const FFmpegVideoReader&) = delete;
    FFmpegVideoReader& operator=(const FFmpegVideoReader&) = delete;

    void open(const std::string& path, bool prefer_hardware = true);
    bool read(MediaFrame& frame);
    void close() noexcept;
    int width() const;
    int height() const;
    double fps() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// append never waits for queue space and owns a copy only after admission.
// close drains admitted frames and flushes codec/muxer; it is not an fsync.
class FMP4VideoRecorder {
public:
    FMP4VideoRecorder();
    ~FMP4VideoRecorder();
    FMP4VideoRecorder(const FMP4VideoRecorder&) = delete;
    FMP4VideoRecorder& operator=(const FMP4VideoRecorder&) = delete;

    void open(const std::string& path, int width, int height, double fps,
              std::size_t capacity = 8);
    bool append(const cv::Mat& bgr, std::int64_t pts_us);
    void close() noexcept;
    std::string backend() const;
    std::string error() const;
    std::uint64_t dropped() const;
    std::uint64_t encoded() const;
    // Cumulative wall time in avcodec_send_frame/receive_packet, including flush;
    // excludes BGR conversion, queue waiting, and mux/file I/O.
    double encode_ms() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rt
