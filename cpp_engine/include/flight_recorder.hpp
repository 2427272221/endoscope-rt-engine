#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace rt {

enum class FlightPayloadEncoding : std::uint16_t {
    Bgr = 1,
    Jpeg = 2,
};

struct FlightFrame {
    std::uint64_t capture_ts_us = 0;
    std::vector<std::uint8_t> payload;
};

std::uint32_t flight_crc32(const std::uint8_t* data, std::size_t size) noexcept;

class FlightRecorder {
public:
    FlightRecorder() = default;
    ~FlightRecorder();

    FlightRecorder(const FlightRecorder&) = delete;
    FlightRecorder& operator=(const FlightRecorder&) = delete;

    void open(const std::string& path, std::uint32_t width, std::uint32_t height,
              double fps, FlightPayloadEncoding encoding = FlightPayloadEncoding::Bgr);
    bool append(std::uint64_t capture_ts_us, const std::uint8_t* data,
                std::size_t size);
    void close() noexcept;
    bool is_open() const noexcept;
    bool good() const noexcept;
    std::string error() const;
    std::uint64_t frame_count() const noexcept;

private:
    struct PendingFrame {
        std::uint64_t capture_ts_us = 0;
        std::vector<std::uint8_t> payload;
    };

    void writer_loop() noexcept;
    void set_error(std::string message) noexcept;

    mutable std::mutex mutex_;
    std::condition_variable condition_;
    std::ofstream output_;
    std::thread writer_;
    std::deque<PendingFrame> queue_;
    std::string error_;
    std::uint32_t width_ = 0;
    std::uint32_t height_ = 0;
    std::uint32_t fps_milli_ = 0;
    FlightPayloadEncoding encoding_ = FlightPayloadEncoding::Bgr;
    std::uint64_t frame_count_ = 0;
    bool closing_ = false;
    bool open_ = false;
};

class FlightReplay {
public:
    FlightReplay() = default;

    FlightReplay(const FlightReplay&) = delete;
    FlightReplay& operator=(const FlightReplay&) = delete;

    void open(const std::string& path);
    bool next(FlightFrame& frame);
    void reset();

    std::uint32_t width() const noexcept { return width_; }
    std::uint32_t height() const noexcept { return height_; }
    double fps() const noexcept { return static_cast<double>(fps_milli_) / 1000.0; }
    std::uint64_t frame_count() const noexcept { return frame_count_; }
    FlightPayloadEncoding encoding() const noexcept { return encoding_; }
    bool is_open() const noexcept { return input_.is_open(); }

private:
    std::ifstream input_;
    std::uint32_t width_ = 0;
    std::uint32_t height_ = 0;
    std::uint32_t fps_milli_ = 0;
    std::uint64_t frame_count_ = 0;
    FlightPayloadEncoding encoding_ = FlightPayloadEncoding::Bgr;
    std::uint64_t frames_read_ = 0;
    std::uint64_t last_timestamp_ = 0;
};

}  // namespace rt
