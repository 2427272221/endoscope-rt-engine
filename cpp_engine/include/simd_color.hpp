#pragma once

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

}  // namespace rt
