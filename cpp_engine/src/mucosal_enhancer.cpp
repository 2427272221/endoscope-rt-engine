#include "mucosal_enhancer.hpp"

#include <opencv2/imgproc.hpp>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace rt {
VascularEnhancementMode parse_vascular_enhancement_mode(const char* mode) {
    if (mode && std::strcmp(mode, "auto") == 0) return VascularEnhancementMode::Auto;
    if (mode && std::strcmp(mode, "on") == 0) return VascularEnhancementMode::On;
    if (mode && std::strcmp(mode, "off") == 0) return VascularEnhancementMode::Off;
    throw std::invalid_argument("enhance_vascular must be auto, on or off");
}
bool vascular_enhancement_active(VascularEnhancementMode mode, int optical_modality) noexcept {
    return mode == VascularEnhancementMode::On ||
        (mode == VascularEnhancementMode::Auto && optical_modality == 1);
}
cv::Mat MucosalEnhancer::apply(const cv::Mat& source, int optical_modality,
                             VascularEnhancementMode mode) {
    if (source.empty() || !vascular_enhancement_active(mode, optical_modality)) return source;
    if (source.dims != 2 || source.type() != CV_8UC3)
        throw std::invalid_argument("mucosal enhancement requires a 2D CV_8UC3 BGR image");
    blue_green_.create(source.size(), CV_8UC2);
    constexpr int channels[] = {0, 0, 1, 1};
    cv::mixChannels(&source, 1, &blue_green_, 1, channels, 2);
    const cv::Matx13f kernel(0.25f, 0.5f, 0.25f);
    cv::sepFilter2D(blue_green_, blurred_, CV_32F, kernel, kernel,
                    cv::Point(-1, -1), 0, cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
    cv::Mat output = source.clone();
    for (int y = 0; y < source.rows; ++y) {
        const auto* input = source.ptr<cv::Vec3b>(y);
        const auto* low = blurred_.ptr<cv::Vec2f>(y);
        auto* out = output.ptr<cv::Vec3b>(y);
        for (int x = 0; x < source.cols; ++x) {
            for (int c = 0; c < 2; ++c) {
                const float value = input[x][c];
                const float mean = low[x][c];
                // Modest shadow-weighted unsharp masking with bounded, light
                // midtone contrast. Black FOV and saturated glare stay bounded.
                const float detail_gain = 0.8f + 0.3f * (1.0f - mean / 255.0f);
                const float midtone = 1.0f - std::abs(value - 127.5f) / 127.5f;
                out[x][c] = cv::saturate_cast<unsigned char>(value +
                    detail_gain * (value - mean) + 0.06f * midtone * (value - 127.5f));
            }
        }
    }
    return output;
}
} // namespace rt
