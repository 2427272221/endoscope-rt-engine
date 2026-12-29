#include "flight_recorder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <utility>

namespace rt {
namespace {

constexpr std::array<char, 4> kMagic{'R', 'T', 'R', 'C'};
constexpr std::uint16_t kVersion = 1;
constexpr std::uint16_t kHeaderBytes = 40;
constexpr std::size_t kQueueLimit = 16;
constexpr std::uint64_t kFrameCountOffset = 20;

void write_u16(std::ostream& output, std::uint16_t value) {
    const char bytes[2] = {static_cast<char>(value & 0xff),
                           static_cast<char>((value >> 8) & 0xff)};
    output.write(bytes, sizeof(bytes));
}

void write_u32(std::ostream& output, std::uint32_t value) {
    const char bytes[4] = {
        static_cast<char>(value & 0xff), static_cast<char>((value >> 8) & 0xff),
        static_cast<char>((value >> 16) & 0xff), static_cast<char>((value >> 24) & 0xff)};
    output.write(bytes, sizeof(bytes));
}

void write_u64(std::ostream& output, std::uint64_t value) {
    const char bytes[8] = {
        static_cast<char>(value & 0xff), static_cast<char>((value >> 8) & 0xff),
        static_cast<char>((value >> 16) & 0xff), static_cast<char>((value >> 24) & 0xff),
        static_cast<char>((value >> 32) & 0xff), static_cast<char>((value >> 40) & 0xff),
        static_cast<char>((value >> 48) & 0xff), static_cast<char>((value >> 56) & 0xff)};
    output.write(bytes, sizeof(bytes));
}

std::uint16_t read_u16(std::istream& input) {
    unsigned char bytes[2]{};
    input.read(reinterpret_cast<char*>(bytes), sizeof(bytes));
    if (!input) throw std::runtime_error("truncated .rtrec u16");
    return static_cast<std::uint16_t>(bytes[0]) |
           (static_cast<std::uint16_t>(bytes[1]) << 8);
}

std::uint32_t read_u32(std::istream& input) {
    unsigned char bytes[4]{};
    input.read(reinterpret_cast<char*>(bytes), sizeof(bytes));
    if (!input) throw std::runtime_error("truncated .rtrec u32");
    return static_cast<std::uint32_t>(bytes[0]) |
           (static_cast<std::uint32_t>(bytes[1]) << 8) |
           (static_cast<std::uint32_t>(bytes[2]) << 16) |
           (static_cast<std::uint32_t>(bytes[3]) << 24);
}

std::uint64_t read_u64(std::istream& input) {
    unsigned char bytes[8]{};
    input.read(reinterpret_cast<char*>(bytes), sizeof(bytes));
    if (!input) throw std::runtime_error("truncated .rtrec u64");
    std::uint64_t value = 0;
    for (int index = 0; index < 8; ++index) {
        value |= static_cast<std::uint64_t>(bytes[index]) << (index * 8);
    }
    return value;
}

void write_header(std::ostream& output, std::uint32_t width, std::uint32_t height,
                  std::uint32_t fps_milli, FlightPayloadEncoding encoding) {
    output.write(kMagic.data(), static_cast<std::streamsize>(kMagic.size()));
    write_u16(output, kVersion);
    write_u16(output, static_cast<std::uint16_t>(encoding));
    write_u32(output, width);
    write_u32(output, height);
    write_u32(output, fps_milli);
    write_u64(output, 0);
    write_u64(output, 0);
    write_u32(output, 0);
    if (!output) throw std::runtime_error("unable to write .rtrec header");
}

void validate_header(std::istream& input, std::uint32_t& width, std::uint32_t& height,
                     std::uint32_t& fps_milli, std::uint64_t& frame_count,
                     FlightPayloadEncoding& encoding) {
    std::array<char, 4> magic{};
    input.read(magic.data(), static_cast<std::streamsize>(magic.size()));
    if (!input || magic != kMagic) throw std::runtime_error("invalid .rtrec magic");
    if (read_u16(input) != kVersion) throw std::runtime_error("unsupported .rtrec version");
    const auto raw_encoding = read_u16(input);
    if (raw_encoding != static_cast<std::uint16_t>(FlightPayloadEncoding::Bgr) &&
        raw_encoding != static_cast<std::uint16_t>(FlightPayloadEncoding::Jpeg)) {
        throw std::runtime_error("unsupported .rtrec payload encoding");
    }
    encoding = static_cast<FlightPayloadEncoding>(raw_encoding);
    width = read_u32(input);
    height = read_u32(input);
    fps_milli = read_u32(input);
    frame_count = read_u64(input);
    (void)read_u64(input);
    (void)read_u32(input);
    if (width == 0 || height == 0 || fps_milli == 0) {
        throw std::runtime_error("invalid .rtrec dimensions or FPS");
    }
}

}  // namespace

std::uint32_t flight_crc32(const std::uint8_t* data, std::size_t size) noexcept {
    static constexpr auto table = [] {
        std::array<std::uint32_t, 256> values{};
        for (std::uint32_t i = 0; i < values.size(); ++i) {
            auto v = i;
            for (int bit = 0; bit < 8; ++bit) v = (v >> 1) ^ ((v & 1) ? 0xedb88320u : 0u);
            values[i] = v;
        }
        return values;
    }();
    if (!data && size) return 0;
    std::uint32_t crc = 0xffffffffu;
    for (std::size_t i = 0; i < size; ++i) crc = table[(crc ^ data[i]) & 255] ^ (crc >> 8);
    return ~crc;
}

FlightRecorder::~FlightRecorder() { close(); }

void FlightRecorder::open(const std::string& path, std::uint32_t width,
                          std::uint32_t height, double fps,
                          FlightPayloadEncoding encoding) {
    close();
    if (path.empty() || width == 0 || height == 0 || !std::isfinite(fps) || fps <= 0.0) {
        throw std::invalid_argument("invalid .rtrec recording configuration");
    }
    const double scaled_fps = std::round(fps * 1000.0);
    if (scaled_fps < 1 || scaled_fps > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument(".rtrec FPS is out of range");
    }
    const std::filesystem::path output_path(path);
    if (output_path.has_parent_path()) {
        std::filesystem::create_directories(output_path.parent_path());
    }
    output_.open(output_path, std::ios::binary | std::ios::trunc);
    if (!output_) throw std::runtime_error("unable to open .rtrec output: " + path);
    width_ = width;
    height_ = height;
    fps_milli_ = static_cast<std::uint32_t>(scaled_fps);
    encoding_ = encoding;
    frame_count_ = 0;
    error_.clear();
    closing_ = false;
    open_ = true;
    try {
        write_header(output_, width_, height_, fps_milli_, encoding_);
        writer_ = std::thread(&FlightRecorder::writer_loop, this);
    } catch (...) {
        output_.close();
        open_ = false;
        throw;
    }
}

bool FlightRecorder::append(std::uint64_t capture_ts_us, const std::uint8_t* data,
                            std::size_t size) {
    if (data == nullptr || size == 0) {
        set_error(".rtrec frame payload is empty");
        return false;
    }
    if (size > std::numeric_limits<std::uint32_t>::max()) {
        set_error(".rtrec frame payload is too large");
        return false;
    }
    if (encoding_ == FlightPayloadEncoding::Bgr &&
        (size % 3 || static_cast<std::uint64_t>(width_) * height_ != size / 3)) {
        set_error("invalid .rtrec BGR payload size");
        return false;
    }
    PendingFrame pending;
    pending.capture_ts_us = capture_ts_us;
    pending.payload.assign(data, data + size);
    {
        std::unique_lock<std::mutex> lock(mutex_);
        condition_.wait(lock, [this] { return closing_ || queue_.size() < kQueueLimit; });
        if (!open_ || closing_ || !error_.empty()) return false;
        queue_.push_back(std::move(pending));
    }
    condition_.notify_one();
    return true;
}

void FlightRecorder::close() noexcept {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!open_ && !writer_.joinable()) {
            if (output_.is_open()) output_.close();
            return;
        }
        closing_ = true;
    }
    condition_.notify_all();
    if (writer_.joinable()) writer_.join();
    if (output_.is_open()) {
        try {
            output_.seekp(static_cast<std::streamoff>(kFrameCountOffset), std::ios::beg);
            write_u64(output_, frame_count_);
            output_.flush();
        } catch (...) {
            set_error("unable to finalize .rtrec frame count");
        }
        output_.close();
        if (!output_) set_error("unable to finalize .rtrec file");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    open_ = false;
}

bool FlightRecorder::is_open() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return open_;
}

bool FlightRecorder::good() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return open_ && error_.empty();
}

std::string FlightRecorder::error() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return error_;
}

std::uint64_t FlightRecorder::frame_count() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return frame_count_;
}

void FlightRecorder::set_error(std::string message) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    if (error_.empty()) error_ = std::move(message);
}

void FlightRecorder::writer_loop() noexcept {
    for (;;) {
        PendingFrame pending;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            condition_.wait(lock, [this] { return closing_ || !queue_.empty(); });
            if (queue_.empty() && closing_) break;
            pending = std::move(queue_.front());
            queue_.pop_front();
        }
        condition_.notify_all();
        try {
            write_u64(output_, pending.capture_ts_us);
            write_u32(output_, static_cast<std::uint32_t>(pending.payload.size()));
            write_u32(output_, flight_crc32(pending.payload.data(), pending.payload.size()));
            output_.write(reinterpret_cast<const char*>(pending.payload.data()),
                          static_cast<std::streamsize>(pending.payload.size()));
            if (!output_) throw std::runtime_error(".rtrec write failed");
            std::lock_guard<std::mutex> lock(mutex_);
            ++frame_count_;
        } catch (const std::exception& error) {
            set_error(error.what());
            std::lock_guard<std::mutex> lock(mutex_);
            queue_.clear();
            closing_ = true;
            condition_.notify_all();
        }
    }
}

void FlightReplay::open(const std::string& path) {
    input_.close();
    input_.open(std::filesystem::path(path), std::ios::binary);
    if (!input_) throw std::runtime_error("unable to open .rtrec input: " + path);
    validate_header(input_, width_, height_, fps_milli_, frame_count_, encoding_);
    frames_read_ = 0;
}

bool FlightReplay::next(FlightFrame& frame) {
    if (!input_.is_open()) throw std::logic_error(".rtrec replay is not open");
    if (frame_count_ != 0 && frames_read_ >= frame_count_) return false;
    unsigned char first = 0;
    input_.read(reinterpret_cast<char*>(&first), 1);
    if (input_.eof() && input_.gcount() == 0) {
        if (frame_count_ != 0 && frames_read_ != frame_count_) {
            throw std::runtime_error("truncated .rtrec frame stream");
        }
        return false;
    }
    if (!input_) throw std::runtime_error("truncated .rtrec frame header");
    input_.putback(static_cast<char>(first));
    const std::uint64_t timestamp = read_u64(input_);
    const std::uint32_t size = read_u32(input_);
    const std::uint32_t expected_crc = read_u32(input_);
    if (size == 0 || size > (1u << 31)) throw std::runtime_error("invalid .rtrec frame size");
    if (encoding_ == FlightPayloadEncoding::Bgr &&
        (size % 3 || static_cast<std::uint64_t>(width_) * height_ != size / 3)) {
        throw std::runtime_error("invalid .rtrec BGR payload size");
    }
    if (frames_read_ && timestamp < last_timestamp_) throw std::runtime_error("decreasing .rtrec timestamp");
    frame.payload.resize(size);
    input_.read(reinterpret_cast<char*>(frame.payload.data()), size);
    if (!input_) throw std::runtime_error("truncated .rtrec frame payload");
    if (flight_crc32(frame.payload.data(), frame.payload.size()) != expected_crc) {
        throw std::runtime_error(".rtrec frame CRC mismatch");
    }
    last_timestamp_ = timestamp;
    frame.capture_ts_us = timestamp;
    ++frames_read_;
    return true;
}

void FlightReplay::reset() {
    if (!input_.is_open()) throw std::logic_error(".rtrec replay is not open");
    input_.clear();
    input_.seekg(kHeaderBytes, std::ios::beg);
    if (!input_) throw std::runtime_error("unable to reset .rtrec replay");
    frames_read_ = 0;
}

}  // namespace rt
