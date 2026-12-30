#include "preprocessor.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>

namespace rt {
namespace {

constexpr float kDiv255 = 255.0f;

inline unsigned int popcount8(unsigned int value) noexcept {
    value = value - ((value >> 1) & 0x55u);
    value = (value & 0x33u) + ((value >> 2) & 0x33u);
    return (value + (value >> 4)) & 0x0Fu;
}

__m128i load_twelve_bytes(const std::uint8_t* source) noexcept {
    std::uint32_t a = 0;
    std::uint32_t b = 0;
    std::uint32_t c = 0;
    std::memcpy(&a, source, sizeof(a));
    std::memcpy(&b, source + 4, sizeof(b));
    std::memcpy(&c, source + 8, sizeof(c));
    return _mm_set_epi32(0, static_cast<int>(c), static_cast<int>(b), static_cast<int>(a));
}

void resize_bgr(const std::uint8_t* bgr,
                int width,
                int height,
                int image_size,
                std::uint8_t* resize_scratch) {
    cv::Mat source(height, width, CV_8UC3, const_cast<std::uint8_t*>(bgr));
    cv::Mat destination(image_size, image_size, CV_8UC3, resize_scratch);
    cv::resize(source, destination, destination.size(), 0.0, 0.0, cv::INTER_LINEAR);
}

}  // namespace

void fused_preprocess_reference(const std::uint8_t* resized_bgr_uint8,
                                int image_size,
                                float* tensor_chw) {
    if (resized_bgr_uint8 == nullptr || tensor_chw == nullptr || image_size <= 0) {
        throw std::invalid_argument("invalid preprocess buffers");
    }
    const std::size_t pixels = static_cast<std::size_t>(image_size) * image_size;
    for (std::size_t i = 0; i < pixels; ++i) {
        const std::uint8_t* pixel = resized_bgr_uint8 + i * 3;
        tensor_chw[i] = static_cast<float>(pixel[2]) / kDiv255;
        tensor_chw[pixels + i] = static_cast<float>(pixel[1]) / kDiv255;
        tensor_chw[2 * pixels + i] = static_cast<float>(pixel[0]) / kDiv255;
    }
}

void fused_preprocess_reference(const std::uint8_t* bgr,
                                int width,
                                int height,
                                int image_size,
                                std::uint8_t* resize_scratch,
                                float* tensor_chw) {
    if (bgr == nullptr || resize_scratch == nullptr || tensor_chw == nullptr ||
        width <= 0 || height <= 0 || image_size <= 0) {
        throw std::invalid_argument("invalid preprocess buffers");
    }
    resize_bgr(bgr, width, height, image_size, resize_scratch);
    fused_preprocess_reference(resize_scratch, image_size, tensor_chw);
}

void fused_preprocess_avx2(const std::uint8_t* resized_bgr_uint8,
                           int image_size,
                           float* tensor_chw) {
    if (resized_bgr_uint8 == nullptr || tensor_chw == nullptr || image_size <= 0) {
        throw std::invalid_argument("invalid preprocess buffers");
    }

    alignas(16) static constexpr std::uint8_t kRedMaskBytes[16] = {
        2, 5, 8, 11, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80
    };
    alignas(16) static constexpr std::uint8_t kGreenMaskBytes[16] = {
        1, 4, 7, 10, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80
    };
    alignas(16) static constexpr std::uint8_t kBlueMaskBytes[16] = {
        0, 3, 6, 9, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80
    };
    const __m128i red_mask = _mm_load_si128(
        reinterpret_cast<const __m128i*>(kRedMaskBytes));
    const __m128i green_mask = _mm_load_si128(
        reinterpret_cast<const __m128i*>(kGreenMaskBytes));
    const __m128i blue_mask = _mm_load_si128(
        reinterpret_cast<const __m128i*>(kBlueMaskBytes));
    const __m256 divisor = _mm256_set1_ps(kDiv255);
    const std::size_t pixels = static_cast<std::size_t>(image_size) * image_size;

    std::size_t i = 0;
    for (; i + 8 <= pixels; i += 8) {
        const std::uint8_t* source = resized_bgr_uint8 + i * 3;
        const __m128i first = load_twelve_bytes(source);
        const __m128i second = load_twelve_bytes(source + 12);

        const __m128i red = _mm_unpacklo_epi32(
            _mm_shuffle_epi8(first, red_mask),
            _mm_shuffle_epi8(second, red_mask));
        const __m128i green = _mm_unpacklo_epi32(
            _mm_shuffle_epi8(first, green_mask),
            _mm_shuffle_epi8(second, green_mask));
        const __m128i blue = _mm_unpacklo_epi32(
            _mm_shuffle_epi8(first, blue_mask),
            _mm_shuffle_epi8(second, blue_mask));

        const __m256 r = _mm256_div_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(red)), divisor);
        const __m256 g = _mm256_div_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(green)), divisor);
        const __m256 b = _mm256_div_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(blue)), divisor);

        _mm256_storeu_ps(tensor_chw + i, r);
        _mm256_storeu_ps(tensor_chw + pixels + i, g);
        _mm256_storeu_ps(tensor_chw + 2 * pixels + i, b);
    }

    for (; i < pixels; ++i) {
        const std::uint8_t* pixel = resized_bgr_uint8 + i * 3;
        tensor_chw[i] = static_cast<float>(pixel[2]) / kDiv255;
        tensor_chw[pixels + i] = static_cast<float>(pixel[1]) / kDiv255;
        tensor_chw[2 * pixels + i] = static_cast<float>(pixel[0]) / kDiv255;
    }
    _mm256_zeroupper();
}

void fused_preprocess_avx2(const std::uint8_t* bgr,
                           int width,
                           int height,
                           int image_size,
                           std::uint8_t* resize_scratch,
                           float* tensor_chw) {
    if (bgr == nullptr || resize_scratch == nullptr || tensor_chw == nullptr ||
        width <= 0 || height <= 0 || image_size <= 0) {
        throw std::invalid_argument("invalid preprocess buffers");
    }
    resize_bgr(bgr, width, height, image_size, resize_scratch);
    fused_preprocess_avx2(resize_scratch, image_size, tensor_chw);
}

FrameQuality eval_frame_quality(const std::uint8_t* bgr,
                                int width,
                                int height,
                                std::uint8_t* gray) {
    if (bgr == nullptr || gray == nullptr || width <= 2 || height <= 2) {
        throw std::invalid_argument("invalid quality evaluation buffers");
    }
    const std::size_t pixel_count = static_cast<std::size_t>(width) * height;
    std::uint64_t glare_pixels = 0;

    alignas(16) static constexpr std::uint8_t kBlueMaskBytes[16] = {
        0, 3, 6, 9, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80
    };
    alignas(16) static constexpr std::uint8_t kGreenMaskBytes[16] = {
        1, 4, 7, 10, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80
    };
    alignas(16) static constexpr std::uint8_t kRedMaskBytes[16] = {
        2, 5, 8, 11, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80
    };
    const __m128i blue_mask = _mm_load_si128(
        reinterpret_cast<const __m128i*>(kBlueMaskBytes));
    const __m128i green_mask = _mm_load_si128(
        reinterpret_cast<const __m128i*>(kGreenMaskBytes));
    const __m128i red_mask = _mm_load_si128(
        reinterpret_cast<const __m128i*>(kRedMaskBytes));
    const __m256i white_level = _mm256_set1_epi32(239);
    const __m256i negative_one = _mm256_set1_epi32(-1);

    std::size_t i = 0;
    for (; i + 10 <= pixel_count; i += 8) {
        const std::uint8_t* source = bgr + i * 3;
        const __m128i first = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(source));
        const __m128i second = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(source + 12));

        const __m128i blue8 = _mm_unpacklo_epi32(
            _mm_shuffle_epi8(first, blue_mask),
            _mm_shuffle_epi8(second, blue_mask));
        const __m128i green8 = _mm_unpacklo_epi32(
            _mm_shuffle_epi8(first, green_mask),
            _mm_shuffle_epi8(second, green_mask));
        const __m128i red8 = _mm_unpacklo_epi32(
            _mm_shuffle_epi8(first, red_mask),
            _mm_shuffle_epi8(second, red_mask));

        const __m256i b = _mm256_cvtepu8_epi32(blue8);
        const __m256i g = _mm256_cvtepu8_epi32(green8);
        const __m256i r = _mm256_cvtepu8_epi32(red8);

        const __m256i luminance = _mm256_srli_epi32(
            _mm256_add_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(r, _mm256_set1_epi32(77)),
                                 _mm256_mullo_epi32(g, _mm256_set1_epi32(150))),
                _mm256_add_epi32(_mm256_mullo_epi32(b, _mm256_set1_epi32(29)),
                                 _mm256_set1_epi32(128))),
            8);
        const __m128i low = _mm_packus_epi32(
            _mm256_castsi256_si128(luminance),
            _mm256_extracti128_si256(luminance, 1));
        const __m128i gray8 = _mm_packus_epi16(low, _mm_setzero_si128());
        _mm_storel_epi64(reinterpret_cast<__m128i*>(gray + i), gray8);

        const __m256i high = _mm256_max_epi32(r, _mm256_max_epi32(g, b));
        const __m256i low_channel = _mm256_min_epi32(r, _mm256_min_epi32(g, b));
        const __m256i saturation = _mm256_sub_epi32(high, low_channel);
        const __m256i bright = _mm256_cmpgt_epi32(high, white_level);
        const __m256i low_saturation = _mm256_cmpgt_epi32(
            _mm256_sub_epi32(high, _mm256_slli_epi32(saturation, 2)),
            negative_one);
        const __m256i glare = _mm256_and_si256(bright, low_saturation);
        glare_pixels += static_cast<std::uint64_t>(
            popcount8(static_cast<unsigned int>(
                _mm256_movemask_ps(_mm256_castsi256_ps(glare))) & 0xFFu));
    }

    for (; i < pixel_count; ++i) {
        const std::uint8_t* pixel = bgr + i * 3;
        const int b = pixel[0];
        const int g = pixel[1];
        const int r = pixel[2];
        gray[i] = static_cast<std::uint8_t>((77 * r + 150 * g + 29 * b + 128) >> 8);

        const int high = std::max({r, g, b});
        const int low = std::min({r, g, b});
        const int saturation = high - low;
        if (high >= 240 && saturation * 4 <= high) {
            ++glare_pixels;
        }
    }

    std::int64_t laplacian_sum = 0;
    std::uint64_t laplacian_sum_sq = 0;
    std::uint64_t laplacian_count = 0;
    for (int y = 1; y < height - 1; ++y) {
        const std::uint8_t* prev = gray + static_cast<std::size_t>(y - 1) * width;
        const std::uint8_t* cur = gray + static_cast<std::size_t>(y) * width;
        const std::uint8_t* next = gray + static_cast<std::size_t>(y + 1) * width;

        int x = 1;
        while (width - 1 - x >= 16) {
            // Each madd lane adds at most 2 * 1020^2 per vector. Reduce
            // after 1024 vectors while the signed 32-bit sum still fits.
            const int end = x + 16 * std::min(1024, (width - 1 - x) / 16);
            __m256i sum_row = _mm256_setzero_si256();
            __m256i sum_sq_row = _mm256_setzero_si256();
            for (; x < end; x += 16) {
                const __m256i left = _mm256_cvtepu8_epi16(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(cur + x - 1)));
                const __m256i center = _mm256_cvtepu8_epi16(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(cur + x)));
                const __m256i right = _mm256_cvtepu8_epi16(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(cur + x + 1)));
                const __m256i up = _mm256_cvtepu8_epi16(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(prev + x)));
                const __m256i down = _mm256_cvtepu8_epi16(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(next + x)));

                const __m256i laplacian = _mm256_sub_epi16(
                    _mm256_sub_epi16(
                        _mm256_sub_epi16(_mm256_slli_epi16(center, 2), left),
                        right),
                    _mm256_add_epi16(up, down));
                sum_row = _mm256_add_epi32(
                    sum_row, _mm256_madd_epi16(laplacian, _mm256_set1_epi16(1)));
                sum_sq_row = _mm256_add_epi32(
                    sum_sq_row, _mm256_madd_epi16(laplacian, laplacian));
            }

            alignas(32) std::int32_t sum_lanes[8];
            alignas(32) std::int32_t sum_sq_lanes[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(sum_lanes), sum_row);
            _mm256_store_si256(reinterpret_cast<__m256i*>(sum_sq_lanes), sum_sq_row);
            for (int lane = 0; lane < 8; ++lane) {
                laplacian_sum += sum_lanes[lane];
                laplacian_sum_sq += static_cast<std::uint64_t>(sum_sq_lanes[lane]);
            }
        }

        for (; x < width - 1; ++x) {
            const int value = 4 * static_cast<int>(cur[x]) -
                              static_cast<int>(cur[x - 1]) -
                              static_cast<int>(cur[x + 1]) -
                              static_cast<int>(prev[x]) -
                              static_cast<int>(next[x]);
            laplacian_sum += value;
            laplacian_sum_sq += static_cast<std::uint64_t>(value * value);
        }
        laplacian_count += static_cast<std::uint64_t>(width - 2);
    }

    double variance = 0.0;
    if (laplacian_count > 0) {
        const double mean = static_cast<double>(laplacian_sum) /
                            static_cast<double>(laplacian_count);
        variance = static_cast<double>(laplacian_sum_sq) /
                       static_cast<double>(laplacian_count) -
                   mean * mean;
        if (variance < 0.0) {
            variance = 0.0;
        }
    }

    FrameQuality quality;
    quality.blur_score = variance;
    quality.glare_ratio = static_cast<double>(glare_pixels) /
                          static_cast<double>(pixel_count);
    _mm256_zeroupper();
    return quality;
}

}  // namespace rt
