#include "d3d11_preprocessor.hpp"
#include "ffmpeg_media_io.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <format>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr int side = 416;
constexpr std::size_t elements = 3 * side * side;
constexpr std::size_t batch = 16;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("Usage: av13_probe VIDEO");
        rt::FFmpegVideoReader reader;
        reader.set_retain_yuv(true);
        reader.open(argv[1], false);
        rt::D3d11Preprocessor gpu("d3d11"), cpu("cpu");
        require(gpu.active(), "No hardware D3D11 compute adapter; not a GPU measurement");
        std::array<rt::MediaFrame, batch> frames;
        std::vector<float> reference(elements), output(elements * batch);
        std::size_t total = 0;
        double sync_ms = 0, async_ms = 0, error = 0;
        bool async_first = false;
        for (;;) {
            // Keep decoder waits and CPU validation entirely outside both
            // intervals, including the time between submit and final drain.
            std::size_t n = 0;
            while (n < batch && reader.read(frames[n])) {
                require(frames[n].yuv && !frames[n].yuv.nv12, "Expected BT.601 limited YUV420P input");
                require(frames[n].bgr.isContinuous() && frames[n].bgr.type() == CV_8UC3,
                        "Expected packed BGR24");
                ++n;
            }
            if (!n) break;
            const auto sync = [&](const rt::MediaFrame& frame) {
                gpu.process(frame.bgr.data, frame.bgr.cols, frame.bgr.rows, side, reference.data());
            };
            if (!total) {
                // Exclude shader compilation and first allocation of both slots.
                sync(frames[0]);
                gpu.submit_yuv(frames[0].yuv, side);
                gpu.submit_yuv(frames[0].yuv, side);
                gpu.receive(output.data());
                gpu.receive(output.data() + elements);
                require(gpu.active(), "D3D11 initialization failed during warmup");
            }
            const auto measure_sync = [&] {
                const auto start = Clock::now();
                for (std::size_t i = 0; i < n; ++i) sync(frames[i]);
                sync_ms += elapsed(start);
            };
            const auto measure_async = [&] {
                const auto start = Clock::now();
                gpu.submit_yuv(frames[0].yuv, side);
                for (std::size_t i = 1; i < n; ++i) {
                    gpu.submit_yuv(frames[i].yuv, side);
                    gpu.receive(output.data() + (i - 1) * elements);
                }
                gpu.receive(output.data() + (n - 1) * elements);
                async_ms += elapsed(start);
            };
            if (async_first) { measure_async(); measure_sync(); }
            else { measure_sync(); measure_async(); }
            async_first = !async_first;
            require(gpu.active(), "D3D11 device fell back during measurement");
            for (std::size_t i = 0; i < n; ++i) {
                cpu.process_yuv(frames[i].yuv, side, reference.data());
                const auto* actual = output.data() + i * elements;
                for (std::size_t j = 0; j < elements; ++j) {
                    const double delta = std::abs(static_cast<double>(reference[j]) - actual[j]);
                    require(std::isfinite(delta), "Nonfinite preprocessing result");
                    error = std::max(error, delta);
                }
            }
            total += n;
            if (n < batch) break;
        }
        require(total != 0, "No input frames");
        const auto count = static_cast<double>(total);
        std::cout << std::format(
            R"({{"frames":{},"sync_ms":{},"async_ms":{},"max_abs_error":{},)"
            R"("gpu_transfer_mode":"D3D11-AsyncPingPong","adapter":)",
            total, sync_ms / count, async_ms / count, error)
            << std::quoted(gpu.adapter_name()) << "}\n";
        return error < 1e-3 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
