#include "preprocessor.hpp"

#include <opencv2/imgproc.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>

namespace rt {
namespace {

constexpr float kDiv255 = 255.0f;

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

}  // namespace rt
