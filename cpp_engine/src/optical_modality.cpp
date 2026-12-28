#include "optical_modality.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cctype>
#include <stdexcept>
#include <string>

namespace rt {
namespace {

constexpr int kHysteresisFrames = 5;

float clamp01(float value) noexcept { return std::clamp(value, 0.0f, 1.0f); }

}  // namespace

const char* optical_modality_mode_name(OpticalModalityMode mode) noexcept {
    switch (mode) {
        case OpticalModalityMode::Wli: return "wli";
        case OpticalModalityMode::Nbi: return "nbi";
        case OpticalModalityMode::Auto: return "auto";
    }
    return "auto";
}

OpticalModalityMode parse_optical_modality_mode(const char* value) {
    if (value == nullptr) throw std::invalid_argument("optical modality is null");
    std::string normalized(value);
    std::transform(normalized.begin(), normalized.end(), normalized.begin(),
                   [](unsigned char character) {
                       return static_cast<char>(std::tolower(character));
                   });
    if (normalized == "auto") return OpticalModalityMode::Auto;
    if (normalized == "wli") return OpticalModalityMode::Wli;
    if (normalized == "nbi") return OpticalModalityMode::Nbi;
    throw std::invalid_argument("optical modality must be auto, wli or nbi");
}

const char* optical_modality_name(int modality) noexcept {
    return modality == static_cast<int>(OpticalModalityMode::Nbi) ? "NBI" : "WLI";
}

OpticalModalityDetector::OpticalModalityDetector() noexcept = default;

void OpticalModalityDetector::reset() noexcept {
    stable_modality_ = 0;
    candidate_modality_ = 0;
    candidate_streak_ = 0;
}

void OpticalModalityDetector::set_mode(OpticalModalityMode mode) noexcept {
    if (mode_ == mode) return;
    mode_ = mode;
    reset();
    if (mode_ == OpticalModalityMode::Wli) stable_modality_ = 0;
    if (mode_ == OpticalModalityMode::Nbi) stable_modality_ = 1;
}

ModalityObservation OpticalModalityDetector::observe(
    const cv::Mat& bgr, const cv::Rect2f& fov_rect) const noexcept {
    ModalityObservation result;
    if (bgr.empty() || bgr.type() != CV_8UC3) return result;
    cv::Rect bounds(0, 0, bgr.cols, bgr.rows);
    cv::Rect roi = bounds;
    if (fov_rect.width > 1.0f && fov_rect.height > 1.0f) {
        roi = cv::Rect(cvFloor(fov_rect.x), cvFloor(fov_rect.y),
                       cvCeil(fov_rect.width), cvCeil(fov_rect.height)) & bounds;
    }
    if (roi.empty()) return result;

    double blue = 0.0;
    double green = 0.0;
    double red = 0.0;
    std::uint64_t valid = 0;
    // Sampling every second pixel keeps this quality-control classifier below the
    // sub-millisecond budget while retaining enough pixels for a stable ratio.
    for (int y = roi.y; y < roi.y + roi.height; y += 2) {
        const auto* row = bgr.ptr<cv::Vec3b>(y);
        for (int x = roi.x; x < roi.x + roi.width; x += 2) {
            const cv::Vec3b pixel = row[x];
            const int brightness = pixel[0] + pixel[1] + pixel[2];
            if (brightness <= 24) continue;
            blue += pixel[0];
            green += pixel[1];
            red += pixel[2];
            ++valid;
        }
    }
    if (valid == 0) return result;
    const float mean_blue = static_cast<float>(blue / valid);
    const float mean_green = static_cast<float>(green / valid);
    const float mean_red = static_cast<float>(red / valid);
    result.blue_green_ratio = (mean_blue + mean_green) / (mean_red + 1e-4f);
    result.red_suppression = 1.0f - mean_red /
        (std::max(mean_blue, mean_green) + 1e-4f);
    result.modality = result.blue_green_ratio > 3.2f && result.red_suppression > 0.20f
        ? 1 : 0;
    return result;
}

int OpticalModalityDetector::update(const cv::Mat& bgr,
                                    const cv::Rect2f& fov_rect) noexcept {
    if (mode_ == OpticalModalityMode::Wli) return stable_modality_ = 0;
    if (mode_ == OpticalModalityMode::Nbi) return stable_modality_ = 1;
    const int observed = observe(bgr, fov_rect).modality;
    if (observed == stable_modality_) {
        candidate_modality_ = stable_modality_;
        candidate_streak_ = 0;
        return stable_modality_;
    }
    if (observed != candidate_modality_) {
        candidate_modality_ = observed;
        candidate_streak_ = 1;
    } else {
        ++candidate_streak_;
    }
    if (candidate_streak_ >= kHysteresisFrames) {
        stable_modality_ = candidate_modality_;
        candidate_streak_ = 0;
    }
    return stable_modality_;
}

NiceClassification classify_nbi_nice(const cv::Mat& bgr, const cv::Rect& box) noexcept {
    NiceClassification result;
    if (bgr.empty() || bgr.type() != CV_8UC3) return result;
    const cv::Rect roi = box & cv::Rect(0, 0, bgr.cols, bgr.rows);
    if (roi.width < 4 || roi.height < 4) return result;

    cv::Mat gray;
    cv::cvtColor(bgr(roi), gray, cv::COLOR_BGR2GRAY);
    cv::Mat fine_blur, coarse_blur, fine_high, coarse_high;
    cv::GaussianBlur(gray, fine_blur, {3, 3}, 0.8);
    cv::GaussianBlur(gray, coarse_blur, {9, 9}, 0.0);
    cv::absdiff(gray, fine_blur, fine_high);
    cv::absdiff(gray, coarse_blur, coarse_high);
    const double fine = cv::mean(fine_high)[0];
    const double coarse = cv::mean(coarse_high)[0];
    const cv::Scalar mean, stddev;
    cv::meanStdDev(gray, mean, stddev);

    const cv::Scalar channels = cv::mean(bgr(roi));
    const float channel_sum = static_cast<float>(channels[0] + channels[1] + channels[2] + 1e-4);
    const float brown = clamp01(static_cast<float>(
        (channels[2] - channels[0] - 0.20 * channels[1]) / 100.0));
    const float cyan = clamp01(static_cast<float>(
        (channels[0] + channels[1] - 2.0 * channels[2]) / 150.0));
    const float chroma = std::abs(brown - cyan);
    const float texture = clamp01(static_cast<float>((0.65 * fine + 0.35 * coarse) / 38.0));
    const float local_variation = clamp01(static_cast<float>(stddev[0] / 64.0));
    result.vascular_contrast = clamp01(0.65f * texture + 0.35f * local_variation);
    result.color_contrast = clamp01(0.65f * brown + 0.35f * chroma);
    const float type2_score = clamp01(0.60f * result.vascular_contrast +
                                      0.40f * result.color_contrast);
    result.type = type2_score >= 0.45f
        ? static_cast<int>(NiceType::Type2)
        : static_cast<int>(NiceType::Type1);
    result.confidence = 0.50f + std::min(0.49f, std::abs(type2_score - 0.45f) * 1.5f);
    (void)channel_sum;
    return result;
}

const char* nice_type_name(int type) noexcept {
    switch (type) {
        case static_cast<int>(NiceType::Type1): return "NICE Type 1";
        case static_cast<int>(NiceType::Type2): return "NICE Type 2";
        default: return "N/A";
    }
}

}  // namespace rt
