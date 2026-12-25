#pragma once

#include <cstdint>

namespace rt {

struct FrameQuality {
    double blur_score = 0.0;
    double glare_ratio = 0.0;
};

void fused_preprocess_avx2(const std::uint8_t* resized_bgr_uint8,
                           int image_size,
                           float* tensor_chw);

void fused_preprocess_avx2(const std::uint8_t* bgr,
                           int width,
                           int height,
                           int image_size,
                           std::uint8_t* resize_scratch,
                           float* tensor_chw);

void fused_preprocess_reference(const std::uint8_t* resized_bgr_uint8,
                                int image_size,
                                float* tensor_chw);

void fused_preprocess_reference(const std::uint8_t* bgr,
                                int width,
                                int height,
                                int image_size,
                                std::uint8_t* resize_scratch,
                                float* tensor_chw);

FrameQuality eval_frame_quality(const std::uint8_t* bgr,
                                int width,
                                int height,
                                std::uint8_t* gray);

}  // namespace rt
