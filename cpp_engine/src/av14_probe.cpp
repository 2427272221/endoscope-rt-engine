#include "ffmpeg_media_io.hpp"
#include "simd_color.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("Usage: av14_probe VIDEO");
        if (!rt::yuv_simd_supported()) throw std::runtime_error("AVX2 unavailable");
        constexpr int side = 416;
        constexpr std::size_t elements = 3 * side * side;
        std::vector<float> reference(elements), output(elements);
        rt::FFmpegVideoReader reader;
        reader.set_retain_yuv(true);
        reader.open(argv[1], false);
        rt::MediaFrame frame;
        std::size_t frames = 0;
        std::chrono::duration<double, std::milli> elapsed{};
        float max_error = 0;
        using Clock = std::chrono::steady_clock;
        while (reader.read(frame)) {
            if (!frame.yuv || frame.yuv.nv12)
                throw std::runtime_error("Expected limited-range BT.601 YUV420P decoder output");
            const auto start = Clock::now();
            const bool active = rt::preprocess_yuv420p(frame.yuv, side, output.data());
            elapsed += Clock::now() - start;
            if (!active) throw std::runtime_error("AVX2 kernel did not run");
            rt::preprocess_yuv420p(frame.yuv, side, reference.data(), false);
            for (std::size_t i = 0; i < elements; ++i) {
                const float error = std::abs(output[i] - reference[i]);
                if (!std::isfinite(error)) throw std::runtime_error("Nonfinite tensor result");
                max_error = std::max(max_error, error);
            }
            ++frames;
        }
        if (!frames) throw std::runtime_error("No input frames");
        std::cout << std::format(R"({{"frames":{},"avx2":true,"mean_ms":{},"max_error":{}}})",
            frames, elapsed.count() / static_cast<double>(frames), max_error) << '\n';
        return max_error < 1e-6f ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
