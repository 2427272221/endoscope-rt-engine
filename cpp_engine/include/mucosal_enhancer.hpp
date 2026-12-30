#pragma once

#include <opencv2/core.hpp>

namespace rt {
enum class VascularEnhancementMode { Auto = 0, On = 1, Off = 2 };
VascularEnhancementMode parse_vascular_enhancement_mode(const char* mode);
bool vascular_enhancement_active(VascularEnhancementMode mode, int optical_modality) noexcept;

// Output-only processing. Disabled/WLI-auto returns the original Mat header,
// without allocating or copying pixels. Active output owns separate pixels;
// the diagnostic/inference source and its red channel are never modified.
// Scratch storage is reused; serialize calls on each instance.
class MucosalEnhancer {
public:
    cv::Mat apply(const cv::Mat& source, int optical_modality,
                  VascularEnhancementMode mode = VascularEnhancementMode::Auto);
private:
    cv::Mat blue_green_, blurred_;
};
} // namespace rt
