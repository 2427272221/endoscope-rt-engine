#include "simd_color.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

namespace rt {
namespace detail {
void yuv420p_bgr24_avx2_row(const std::uint8_t*, const std::uint8_t*,
                          const std::uint8_t*, std::uint8_t*, int) noexcept;
}
namespace {
bool avx2_available() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int registers[4];
    __cpuid(registers, 0);
    if (registers[0] < 7) return false;
    __cpuidex(registers, 1, 0);
    constexpr int required = (1 << 26) | (1 << 27) | (1 << 28);
    if ((registers[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(registers, 7, 0);
    return (registers[1] & (1 << 5)) != 0;
#elif defined(__x86_64__) || defined(__i386__)
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    unsigned int a, b, c, d;
    __cpuid_count(1, 0, a, b, c, d);
    constexpr unsigned int required = (1u << 26) | (1u << 27) | (1u << 28);
    if ((c & required) != required) return false;
    unsigned int low, high;
    __asm__ volatile("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
    if ((low & 6) != 6) return false;
    __cpuid_count(7, 0, a, b, c, d);
    return (b & (1u << 5)) != 0;
#else
    return false;
#endif
}

std::uint8_t channel(int value) noexcept {
    return static_cast<std::uint8_t>(std::clamp(value >> 8, 0, 255));
}
}

bool yuv_simd_supported() noexcept {
    static const bool supported = avx2_available();
    return supported;
}

bool convert_yuv420p_to_bgr24(const std::uint8_t* y, const std::uint8_t* u,
    const std::uint8_t* v, std::ptrdiff_t y_stride, std::ptrdiff_t u_stride,
    std::ptrdiff_t v_stride, std::uint8_t* dst, std::ptrdiff_t dst_stride,
    int width, int height, bool simd) {
    const auto fits = [](std::ptrdiff_t stride, std::ptrdiff_t row, int rows) {
        if (stride == std::numeric_limits<std::ptrdiff_t>::min()) return false;
        const auto magnitude = stride < 0 ? -stride : stride;
        return magnitude >= row && (rows <= 1 ||
            magnitude <= (std::numeric_limits<std::ptrdiff_t>::max() - row) / (rows - 1));
    };
    if (width <= 0 || height <= 0 || !y || !u || !v || !dst ||
        width > std::numeric_limits<std::ptrdiff_t>::max() / 3)
        throw std::invalid_argument("invalid YUV420P conversion buffers or dimensions");
    const auto chroma_width = width / 2 + width % 2;
    const auto chroma_height = height / 2 + height % 2;
    if (!fits(y_stride, width, height) || !fits(u_stride, chroma_width, chroma_height) ||
        !fits(v_stride, chroma_width, chroma_height) ||
        !fits(dst_stride, std::ptrdiff_t(width) * 3, height))
        throw std::invalid_argument("YUV420P conversion stride is too short or overflows");
    const bool active = simd && width >= 16 && yuv_simd_supported();
    const int vector_width = active ? width - width % 16 : 0;
    for (int row = 0; row < height; ++row) {
        const auto* yp = y + std::ptrdiff_t(row) * y_stride;
        const auto* up = u + std::ptrdiff_t(row / 2) * u_stride;
        const auto* vp = v + std::ptrdiff_t(row / 2) * v_stride;
        auto* output = dst + std::ptrdiff_t(row) * dst_stride;
        if (active) detail::yuv420p_bgr24_avx2_row(yp, up, vp, output, vector_width);
        for (int x = vector_width; x < width; ++x) {
            const int luma = 298 * (int(yp[x]) - 16) + 128;
            const int blue = int(up[x / 2]) - 128;
            const int red = int(vp[x / 2]) - 128;
            auto* pixel = output + std::ptrdiff_t(x) * 3;
            pixel[0] = channel(luma + 516 * blue);
            pixel[1] = channel(luma - 100 * blue - 208 * red);
            pixel[2] = channel(luma + 409 * red);
        }
    }
    return active;
}

}  // namespace rt
