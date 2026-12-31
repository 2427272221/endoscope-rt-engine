#include "simd_color.hpp"
#include "simd_color_kernel.hpp"

#include <algorithm>
#include <cmath>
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

bool fits(std::ptrdiff_t stride, std::ptrdiff_t row, int rows) noexcept {
    if (stride == std::numeric_limits<std::ptrdiff_t>::min()) return false;
    const auto magnitude = stride < 0 ? -stride : stride;
    return magnitude >= row && (rows <= 1 ||
        magnitude <= (std::numeric_limits<std::ptrdiff_t>::max() - row) / (rows - 1));
}

std::uint8_t channel(int value) noexcept {
    return static_cast<std::uint8_t>(std::clamp(value >> 8, 0, 255));
}

// Match INTER_LINEAR's half-pixel coordinates and 11-bit coefficients. At
// the vertical border OpenCV clamps the row pointers, not the weights.
detail::ResizeTap tap(int index, int extent, double step, bool horizontal) noexcept {
    const float position = static_cast<float>((index + 0.5) * step - 0.5);
    const float base = std::floor(position);
    const int last = extent - 1;
    const int first = static_cast<int>(std::min<double>(base, last));
    const float fraction = horizontal && (first < 0 || first == last) ? 0.0f : position - base;
    return {std::max(first, 0), std::min(first + 1, last),
            static_cast<int>(std::nearbyint((1.0f - fraction) * 2048.0f)),
            static_cast<int>(std::nearbyint(fraction * 2048.0f))};
}

void plan_window(detail::SampleWindow& window, const detail::ResizeTap* taps,
                 int width, int shift) noexcept {
    const int offset = std::min(taps[0].first >> shift, width - 16);
    if (offset < 0 || (taps[7].second >> shift) - offset >= 16) {
        window.offset = -1;
        return;
    }
    window.offset = offset;
    for (int i = 0; i < 8; ++i) {
        window.indices[2 * i] = static_cast<std::uint8_t>((taps[i].first >> shift) - offset);
        window.indices[2 * i + 1] = static_cast<std::uint8_t>((taps[i].second >> shift) - offset);
    }
}

detail::YuvRow source_row(const Yuv420View& frame, int index) noexcept {
    const auto chroma = std::ptrdiff_t(index / 2);
    return {frame.y + std::ptrdiff_t(index) * frame.y_stride,
            frame.u + chroma * frame.u_stride, frame.v + chroma * frame.v_stride};
}

std::array<int, 3> rgb(const detail::YuvRow& row, int x) noexcept {
    const int luma = 298 * (int(row.y[x]) - 16) + 128;
    const int u = int(row.u[x / 2]) - 128;
    const int v = int(row.v[x / 2]) - 128;
    return {channel(luma + 409 * v), channel(luma - 100 * u - 208 * v), channel(luma + 516 * u)};
}

void scalar_pixel(const detail::TensorRow& row, const detail::RgbScale& scale,
                  const detail::ResizeTap& x, int column) noexcept {
    const auto a = rgb(row.top, x.first), b = rgb(row.top, x.second);
    const auto c = rgb(row.bottom, x.first), d = rgb(row.bottom, x.second);
    for (std::size_t k = 0; k < 3; ++k) {
        const int top = (a[k] * x.left + b[k] * x.right) >> 4;
        const int bottom = (c[k] * x.left + d[k] * x.right) >> 4;
        const int value = (((top * row.vertical.left) >> 16) +
                           ((bottom * row.vertical.right) >> 16) + 2) >> 2;
        row.output[k * row.plane + column] =
            (static_cast<float>(value) / 255.0f - scale.mean[k]) * scale.inverse_stddev[k];
    }
}
}  // namespace

bool yuv_simd_supported() noexcept {
    static const bool supported = avx2_available();
    return supported;
}

bool convert_yuv420p_to_bgr24(const std::uint8_t* y, const std::uint8_t* u,
    const std::uint8_t* v, std::ptrdiff_t y_stride, std::ptrdiff_t u_stride,
    std::ptrdiff_t v_stride, std::uint8_t* dst, std::ptrdiff_t dst_stride,
    int width, int height, bool simd) {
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

bool preprocess_yuv420p(const Yuv420View& frame, int image_size, float* tensor,
                        bool simd, const RgbNormalization& normalization) {
    if (!frame || frame.nv12 || !tensor || image_size <= 0 ||
        static_cast<std::size_t>(image_size) >
            std::numeric_limits<std::size_t>::max() / (3 * sizeof(float)) / image_size)
        throw std::invalid_argument("invalid YUV420P tensor input, output or dimensions");
    const int cw = frame.width / 2 + frame.width % 2;
    const int ch = frame.height / 2 + frame.height % 2;
    if (!fits(frame.y_stride, frame.width, frame.height) || !fits(frame.u_stride, cw, ch) ||
        !fits(frame.v_stride, cw, ch))
        throw std::invalid_argument("invalid YUV420P tensor plane stride");
    detail::RgbScale scale{normalization.mean, {}};
    for (std::size_t k = 0; k < 3; ++k) {
        const float deviation = normalization.stddev[k];
        if (!std::isfinite(scale.mean[k]) || !std::isfinite(deviation) || deviation <= 0 ||
            !std::isfinite(1.0f / deviation))
            throw std::invalid_argument("invalid RGB mean or standard deviation");
        scale.inverse_stddev[k] = 1.0f / deviation;
    }

    const bool active = simd && image_size >= 8 && yuv_simd_supported();
    const auto plane = static_cast<std::size_t>(image_size) * image_size;
    const double dx = 1.0 / (static_cast<double>(image_size) / frame.width);
    const double dy = 1.0 / (static_cast<double>(image_size) / frame.height);
    // Only coordinate metadata, bounded independently of frame and tensor size.
    constexpr int stripe = 512;
    detail::ResizeTap taps[stripe];
    detail::ResizeBlock blocks[stripe / 8];
    for (int start = 0; start < image_size; start += stripe) {
        const int count = std::min(stripe, image_size - start);
        const int vectors = active ? count / 8 : 0;
        for (int x = 0; x < count; ++x) taps[x] = tap(start + x, frame.width, dx, true);
        for (int i = 0; i < vectors; ++i) {
            auto& block = blocks[i];
            const auto* group = taps + i * 8;
            plan_window(block.y, group, frame.width, 0);
            plan_window(block.uv, group, cw, 1);
            for (int j = 0; j < 8; ++j) {
                block.weights[j * 2] = static_cast<std::int16_t>(group[j].left);
                block.weights[j * 2 + 1] = static_cast<std::int16_t>(group[j].right);
            }
        }
        for (int y = 0; y < image_size; ++y) {
            const auto vertical = tap(y, frame.height, dy, false);
            const detail::TensorRow row{source_row(frame, vertical.first), source_row(frame, vertical.second),
                vertical, tensor + std::ptrdiff_t(y) * image_size + start, plane};
            if (vectors) detail::yuv420p_tensor_avx2_row(row, scale, taps, blocks, vectors);
            for (int x = vectors * 8; x < count; ++x) scalar_pixel(row, scale, taps[x], x);
        }
    }
    return active;
}

}  // namespace rt
