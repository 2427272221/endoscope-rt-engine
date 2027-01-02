#include "artifact_detector.hpp"
#include "specular_restorer.hpp"
#include "vesselness_analyzer.hpp"

#include <opencv2/imgproc.hpp>
#include <cstdio>
#include <exception>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {
constexpr int width = 560, height = 480;

bool send(const cv::Mat& image) {
    return image.isContinuous() && std::fwrite(image.data, image.elemSize(), image.total(), stdout) == image.total();
}
}  // namespace

// 输入为一个返回图像的标记字节和一帧原始 BGR。两支共用同一解码帧和固定圆形 ROI。
int main() try {
#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) == -1 || _setmode(_fileno(stdout), _O_BINARY) == -1) return 2;
#endif
    cv::setNumThreads(1);
    cv::Mat bgr(height, width, CV_8UC3), gray(height, width, CV_8U), half;
    cv::Mat fov(height, width, CV_8U), before, after;
    for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
        const int dx = 2 * x + 1 - width, dy = 2 * y + 1 - height;
        fov.at<std::uint8_t>(y, x) = dx * dx + dy * dy <= height * height ? 255 : 0;
    }
    rt::SpecularRestorer restorer;
    rt::SpecularFrame frame;
    rt::VesselnessAnalyzer vessels;
    for (;;) {
        const int images = std::fgetc(stdin);
        if (images == EOF) return std::feof(stdin) ? 0 : 2;
        if (images > 1 || std::fread(bgr.data, 3, bgr.total(), stdin) != bgr.total()) return 2;
        rt::FrameFrontEndFuser::analyze(bgr, gray.data, half);
        restorer.apply(bgr, frame, false);
        if (frame.stats.active || frame.stats.pixels || frame.stats.ms || frame.view(bgr).data != bgr.data) return 3;
        const auto off = vessels.analyze_roi(frame.view(bgr), fov);
        if (images) cv::compare(vessels.response(), 0.20f, before, cv::CMP_GE);
        restorer.apply(bgr, frame, true, true, gray.data, &half);
        const auto on = vessels.analyze_roi(frame.view(bgr), fov);
        if (!off.valid() || !on.valid() || !frame.stats.active) return 3;
        std::printf("%u %.9f %.12f %.12f %d\n", frame.stats.pixels, frame.stats.ms,
                    off.vascular_density_index, on.vascular_density_index, cv::checkHardwareSupport(CV_CPU_AVX2) ? 1 : 0);
        if (images) {
            cv::compare(vessels.response(), 0.20f, after, cv::CMP_GE);
            if (!send(before) || !send(after) || !send(frame.view(bgr))) return 4;
        }
        if (std::fflush(stdout) != 0) return 4;
    }
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
