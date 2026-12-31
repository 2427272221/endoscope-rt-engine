#pragma once

#include <cstdint>
#include <memory>

namespace rt {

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
