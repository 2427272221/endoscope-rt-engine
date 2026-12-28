#pragma once

#include <cstdint>

#include <opencv2/core.hpp>

namespace rt {

enum class OpticalModalityMode : std::int32_t {
    Auto = -1,
    Wli = 0,
    Nbi = 1,
};

const char* optical_modality_mode_name(OpticalModalityMode mode) noexcept;
OpticalModalityMode parse_optical_modality_mode(const char* value);
const char* optical_modality_name(int modality) noexcept;

struct ModalityObservation {
    int modality = 0;
    float blue_green_ratio = 0.0f;
    float red_suppression = 0.0f;
};

class OpticalModalityDetector {
public:
    OpticalModalityDetector() noexcept;

    void reset() noexcept;
    void set_mode(OpticalModalityMode mode) noexcept;
    OpticalModalityMode mode() const noexcept { return mode_; }
    int stable_modality() const noexcept { return stable_modality_; }

    ModalityObservation observe(const cv::Mat& bgr,
                                const cv::Rect2f& fov_rect = {}) const noexcept;
    int update(const cv::Mat& bgr, const cv::Rect2f& fov_rect = {}) noexcept;

private:
    OpticalModalityMode mode_ = OpticalModalityMode::Auto;
    int stable_modality_ = 0;
    int candidate_modality_ = 0;
    int candidate_streak_ = 0;
};

enum class NiceType : std::int32_t {
    NotAvailable = 0,
    Type1 = 1,
    Type2 = 2,
};

struct NiceClassification {
    int type = static_cast<int>(NiceType::NotAvailable);
    float confidence = 0.0f;
    float vascular_contrast = 0.0f;
    float color_contrast = 0.0f;
};

NiceClassification classify_nbi_nice(const cv::Mat& bgr, const cv::Rect& box) noexcept;
const char* nice_type_name(int type) noexcept;

}  // namespace rt
