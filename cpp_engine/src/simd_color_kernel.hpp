#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace rt::detail {

struct ResizeTap {
    int first, second;
    int left, right;  // 11-bit fixed point
};

// A block covers eight output pixels. A negative offset means the contributing
// samples don't fit in one safe 16-byte load from this plane.
struct SampleWindow {
    int offset;
    std::uint8_t indices[16];
};

struct ResizeBlock {
    SampleWindow y, uv;
    std::int16_t weights[16];
};

struct YuvRow {
    const std::uint8_t *y, *u, *v;
};

struct TensorRow {
    YuvRow top, bottom;
    ResizeTap vertical;
    float* output;
    std::size_t plane;
};

struct RgbScale {
    std::array<float, 3> mean, inverse_stddev;
};

void yuv420p_tensor_avx2_row(const TensorRow& row, const RgbScale& scale,
    const ResizeTap* taps, const ResizeBlock* blocks, int count) noexcept;

}  // namespace rt::detail
