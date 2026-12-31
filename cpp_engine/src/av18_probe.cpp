#include "ffmpeg_media_io.hpp"
#include "osd_compositor.hpp"

#include <opencv2/imgproc.hpp>

#include <array>
#include <chrono>
#include <cstdint>
#include <format>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
using Clock = std::chrono::steady_clock;
struct Mode { const char* name; int id; };
constexpr std::array<Mode, 4> modes{{{"off", RT_PRIVACY_OFF}, {"solid", RT_PRIVACY_SOLID},
                                    {"vignette", RT_PRIVACY_VIGNETTE}, {"frosted", RT_PRIVACY_FROSTED}}};
using Corners = std::array<cv::Rect, 4>;

// Squared first differences inside each ROI, with no samples from the mask boundary outside it.
void write_energy(const cv::Mat& image, const Corners& corners) {
    std::cout << '[';
    for (std::size_t i = 0; i < corners.size(); ++i) {
        const auto tile = image(corners[i]);
        const double dx = cv::norm(tile.colRange(1, tile.cols), tile.colRange(0, tile.cols - 1), cv::NORM_L2SQR);
        const double dy = cv::norm(tile.rowRange(1, tile.rows), tile.rowRange(0, tile.rows - 1), cv::NORM_L2SQR);
        std::cout << (i ? "," : "") << static_cast<std::uint64_t>(dx + dy);
    }
    std::cout << ']';
}

void measure(const char* path) {
    rt::FFmpegVideoReader reader;
    reader.open(path, false);
    const int w = reader.width(), h = reader.height();
    if (w != 560 || h != 480) throw std::runtime_error("AV18 expects 560x480 source frames");
    const int cw = w / 5, ch = h / 10;
    const Corners corners{{{0, 0, cw, ch}, {w - cw, 0, cw, ch}, {0, h - ch, cw, ch}, {w - cw, h - ch, cw, ch}}};
    const cv::Rect center(w / 4, h / 4, w / 2, h / 2);
    const RtTelemetryP10 telemetry{};
    std::array<rt::OsdCompositor, modes.size()> compositors;
    for (std::size_t i = 0; i < modes.size(); ++i) compositors[i].set_visual_modes(modes[i].id, RT_HUD_PRECISION);
    std::cout << std::setprecision(15) << R"({"media_format":[)" << w << ',' << h << ',' << reader.fps()
              << R"(],"corner_size":[)" << cw << ',' << ch << R"(],"center_size":[)" << center.width << ','
              << center.height << R"(],"frames":[)";
    rt::MediaFrame frame;
    cv::Mat output;
    output.create(h, w, CV_8UC3);
    std::size_t index = 0;
    while (reader.read(frame)) {
        if (frame.bgr.size() != cv::Size(w, h)) throw std::runtime_error("AV18 source changed size");
        for (std::size_t i = 0; i < corners.size(); ++i) {
            auto tile = frame.bgr(corners[i]);
            tile.setTo(cv::Scalar::all(0));
            cv::putText(tile, std::format("{}{:03}", "ABXY"[i], index), {5, 34}, cv::FONT_HERSHEY_SIMPLEX,
                        1.2, cv::Scalar::all(255), 2, cv::LINE_AA);
        }
        std::cout << (index ? "," : "") << R"({"frame_index":)" << index << R"(,"input_energy":)";
        write_energy(frame.bgr, corners);
        // Rotate first position on every source frame. Keep one independent LUT/cache per mode.
        for (std::size_t j = 0; j < modes.size(); ++j) {
            const auto i = (index + j) % modes.size();
            auto& compositor = compositors[i];
            const auto start = Clock::now();
            compositor.render_into(frame.bgr, output, telemetry, {}, false, false);
            const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            if (modes[i].id == RT_PRIVACY_OFF && cv::norm(frame.bgr, output, cv::NORM_INF) != 0)
                throw std::runtime_error("AV18 off is not an exact copy");
            std::cout << ",\"" << modes[i].name << R"(":{"privacy_ms":)" << ms
                      << R"(,"masked_ratio":)" << compositor.privacy_masked_ratio()
                      << R"(,"center_max_error":)" << cv::norm(frame.bgr(center), output(center), cv::NORM_INF)
                      << R"(,"energy":)";
            write_energy(output, corners);
            std::cout << '}';
        }
        std::cout << '}';
        ++index;
    }
    std::cout << "]}\n";
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("Usage: av18_probe VIDEO");
        measure(argv[1]);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
