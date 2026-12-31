#pragma once

#include "yuv420_view.hpp"

#include <cstddef>
#include <cstdint>

namespace rt {

// Includes the operating system's XMM/YMM context-state support.
bool yuv_simd_supported() noexcept;

// BT.601 limited-range YUV420P -> BGR24. Chroma dimensions are rounded up.
// Strides are signed bytes and may include padding or address rows bottom-up.
// Buffers must not overlap. Throws invalid_argument for invalid dimensions,
// null buffers, or strides shorter than their visible row. Returns true only
// when at least one 16-pixel AVX2 block actually ran.
bool convert_yuv420p_to_bgr24(const std::uint8_t* y, const std::uint8_t* u,
    const std::uint8_t* v, std::ptrdiff_t y_stride, std::ptrdiff_t u_stride,
    std::ptrdiff_t v_stride, std::uint8_t* dst, std::ptrdiff_t dst_stride,
    int width, int height, bool simd = true);

// Direct BT.601 limited-range YUV420P -> square RGB NCHW FP32. Matches the
// detector's byte-clipped color conversion and INTER_LINEAR resize. Output
// must hold 3 * image_size * image_size floats and not overlap the input.
// Throws invalid_argument on invalid layout, dimensions or normalization.
// Returns true only if AVX2 ran; simd=false selects the scalar reference.
bool preprocess_yuv420p(const Yuv420View& frame, int image_size, float* tensor,
                        bool simd = true, const RgbNormalization& normalization = {});
}  // namespace rt
