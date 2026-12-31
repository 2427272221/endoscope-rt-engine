#pragma once

#include <array>
#include <cstdint>
#include <memory>

namespace rt {

// RGB plane order: (byte / 255 - mean) / stddev. Defaults match the detector.
struct RgbNormalization {
    std::array<float, 3> mean{};
    std::array<float, 3> stddev{1, 1, 1};
};

// BT.601 limited range. Pointers address the first visible row, even for
// negative byte strides. Chroma dimensions round up. For NV12, u and v point
// at the first two bytes of the interleaved UV plane (horizontal step 2).
struct Yuv420View {
    const std::uint8_t* y = nullptr;
    const std::uint8_t* u = nullptr;
    const std::uint8_t* v = nullptr;
    int width = 0, height = 0;
    int y_stride = 0, u_stride = 0, v_stride = 0;
    std::shared_ptr<const void> owner;
    bool nv12 = false;

    explicit operator bool() const noexcept {
        return y && u && v && width > 0 && height > 0;
    }
};

} // namespace rt
