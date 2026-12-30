#include "shm_video_sink.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#include <opencv2/videoio.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
std::uint64_t load_sequence(std::uint64_t* word) {
    return static_cast<std::uint64_t>(InterlockedCompareExchange64(
        reinterpret_cast<volatile LONG64*>(word), 0, 0));
}
struct Mapping {
    HANDLE handle = nullptr;
    rt::ShmVideoHeader* header = nullptr;
    ~Mapping() { if (header) UnmapViewOfFile(header); if (handle) CloseHandle(handle); }
};
int read_mapping(const std::string& name) {
    _setmode(_fileno(stdin), _O_BINARY);
    Mapping mapping;
    mapping.handle = OpenFileMappingA(FILE_MAP_READ | FILE_MAP_WRITE, FALSE, name.c_str());
    if (!mapping.handle) throw std::runtime_error("independent reader cannot open existing mapping");
    mapping.header = static_cast<rt::ShmVideoHeader*>(MapViewOfFile(
        mapping.handle, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, 0));
    if (!mapping.header) throw std::runtime_error("independent reader cannot map view");
    auto& h = *mapping.header;
    if (!load_sequence(&h.latest_sequence) || std::memcmp(h.magic, rt::kShmVideoMagic, 8) ||
        h.version != 1 || h.header_bytes != 128 || h.pixel_format != 1 || !h.width || !h.height ||
        h.stride != static_cast<std::uint64_t>(h.width) * 3 ||
        h.frame_bytes != static_cast<std::uint64_t>(h.stride) * h.height ||
        h.slot_bytes != ((h.frame_bytes + 63) & ~std::uint64_t(63)) ||
        h.mapping_bytes != 128 + 2 * h.slot_bytes)
        throw std::runtime_error("invalid shared-memory ABI");
    std::vector<char> expected(static_cast<std::size_t>(h.frame_bytes)), actual(expected.size());
    std::cout << "{\"ready\":true,\"width\":" << h.width << ",\"height\":" << h.height
              << ",\"frame_bytes\":" << h.frame_bytes << "}" << std::endl;
    std::uint64_t last = 0;
    for (;;) {
        std::uint64_t frame_id;
        std::int64_t pts;
        if (!std::cin.read(reinterpret_cast<char*>(&frame_id), sizeof(frame_id))) {
            if (std::cin.eof() && std::cin.gcount() == 0) break;
            throw std::runtime_error("truncated reader frame id");
        }
        if (!std::cin.read(reinterpret_cast<char*>(&pts), sizeof(pts)) ||
            !std::cin.read(expected.data(), static_cast<std::streamsize>(expected.size())))
            throw std::runtime_error("truncated reader expected frame");
        const auto snapshot_started = Clock::now();
        const auto deadline = snapshot_started + std::chrono::seconds(2);
        std::uint64_t sequence = 0, observed_id = 0, retries = 0;
        std::int64_t observed_pts = 0;
        for (;;) {
            if (Clock::now() >= deadline) throw std::runtime_error("stable reader snapshot deadline exceeded");
            sequence = load_sequence(&h.latest_sequence);
            if (!sequence || sequence & 1) { ++retries; std::this_thread::yield(); continue; }
            const auto index = ((sequence / 2) - 1) & 1;
            auto& slot = h.slots[index];
            if (load_sequence(&slot.sequence) != sequence) { ++retries; continue; }
            observed_pts = slot.pts_us;
            observed_id = slot.frame_id;
            const auto* pixels = reinterpret_cast<const char*>(&h) + h.header_bytes + index * h.slot_bytes;
            std::memcpy(actual.data(), pixels, actual.size());
            MemoryBarrier();
            if (load_sequence(&slot.sequence) == sequence) break;
            ++retries;
        }
        const auto snapshot_us = std::chrono::duration<double, std::micro>(Clock::now() - snapshot_started).count();
        const bool exact = sequence > last && observed_id == frame_id && observed_pts == pts && actual == expected;
        last = sequence;
        std::cout << "{\"exact\":" << (exact ? "true" : "false") << ",\"sequence\":" << sequence
                  << ",\"frame_id\":" << observed_id << ",\"pts_us\":" << observed_pts
                  << ",\"retries\":" << retries << ",\"snapshot_us\":" << snapshot_us << "}" << std::endl;
        if (!exact) throw std::runtime_error("independent shared-memory bytes or metadata mismatch");
    }
    return 0;
}
double percentile(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const double position = (values.size() - 1) * .95;
    const auto lo = static_cast<std::size_t>(position), hi = static_cast<std::size_t>(std::ceil(position));
    return values[lo] + (values[hi] - values[lo]) * (position - lo);
}
}
int main(int argc, char** argv) try {
    if (argc == 3 && std::string(argv[1]) == "--read") return read_mapping(argv[2]);
    std::string video;
    int frames = 242;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (++i == argc) throw std::invalid_argument("missing probe argument");
        if (key == "--video") video = argv[i];
        else if (key == "--frames") frames = std::stoi(argv[i]);
        else throw std::invalid_argument("unknown probe argument");
    }
    if (video.empty() || frames < 1 || frames > 242)
        throw std::invalid_argument("av9_probe --video PATH --frames 1..242 | --read NAME");
    cv::setNumThreads(1);
    cv::VideoCapture capture(video);
    cv::Mat image;
    if (!capture.isOpened() || !capture.read(image)) throw std::runtime_error("cannot decode probe source");
    const double fps = capture.get(cv::CAP_PROP_FPS);
    if (!std::isfinite(fps) || fps <= 0) throw std::runtime_error("invalid source FPS");
    const auto name = "Local\\endoscope-av9-probe-" + std::to_string(GetCurrentProcessId()) + "-" +
        std::to_string(Clock::now().time_since_epoch().count());
    rt::SharedMemoryVideoSink sink(name, image.cols, image.rows);
    // Commit/page-touch both buffers before timing, reusing this actual source frame.
    if (!sink.publish(image, 0, 0) || !sink.publish(image, 0, 0)) throw std::runtime_error("probe warmup failed");
    std::vector<double> microseconds;
    microseconds.reserve(frames);
    for (int i = 0; i < frames; ++i) {
        if (i && !capture.read(image)) throw std::runtime_error("probe source ended early");
        const auto pts = static_cast<std::int64_t>(std::llround(i * 1000000. / fps));
        const auto tick = Clock::now();
        if (!sink.publish(image, pts, static_cast<std::uint64_t>(i))) throw std::runtime_error("probe publish failed");
        microseconds.push_back(std::chrono::duration<double, std::micro>(Clock::now() - tick).count());
    }
    const double total = std::accumulate(microseconds.begin(), microseconds.end(), 0.);
    const auto bytes = image.total() * image.elemSize();
    std::cout << std::setprecision(12) << "{\"frames\":" << frames << ",\"frame_bytes\":" << bytes
              << ",\"width\":" << image.cols << ",\"height\":" << image.rows
              << ",\"publish_mean_us\":" << total / frames << ",\"publish_p95_us\":" << percentile(microseconds)
              << ",\"publish_max_us\":" << *std::max_element(microseconds.begin(), microseconds.end())
              << ",\"publish_payload_mib_per_second\":" << bytes * static_cast<double>(frames) / (total * 1e-6) / 1048576.
              << ",\"timed_publish_calls\":" << frames << ",\"warmup_publish_calls\":2}" << std::endl;
    return 0;
} catch (const std::exception& error) {
    std::cerr << "av9_probe: " << error.what() << '\n';
    return 1;
}
