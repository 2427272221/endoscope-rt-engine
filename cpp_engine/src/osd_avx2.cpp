#include <opencv2/core.hpp>

#include <immintrin.h>

#include <algorithm>
#include <cstdint>

#if defined(_MSC_VER)
#define RT_OSD_NOINLINE __declspec(noinline)
#else
#define RT_OSD_NOINLINE __attribute__((noinline))
#endif

namespace rt::detail {

// Keep the AVX2 boundary intact under link-time optimization. The baseline
// compositor enters these functions only after checking CPUID and XCR0.
RT_OSD_NOINLINE void osd_vignette_avx2(unsigned char* pixels, const std::uint16_t* weights,
                                       int channels) noexcept {
    const auto rounding = _mm256_set1_epi16(128);
    for (int c = 0; c < channels; c += 16) {
        const auto src = _mm256_cvtepu8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(pixels + c)));
        const auto gain = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(weights + c));
        const auto value = _mm256_srli_epi16(_mm256_add_epi16(
            _mm256_mullo_epi16(src, gain), rounding), 8);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(pixels + c), _mm_packus_epi16(
            _mm256_castsi256_si128(value), _mm256_extracti128_si256(value, 1)));
    }
}

RT_OSD_NOINLINE void osd_blend_avx2(cv::Vec3b* pixels, int count,
                                     const cv::Vec3b& color, int alpha) noexcept {
    if (alpha == 256) {
        std::fill_n(pixels, count, color);
        return;
    }
    const auto inverse = _mm256_set1_epi16(static_cast<short>(256 - alpha));
    const auto alpha_vector = _mm256_set1_epi16(static_cast<short>(alpha));
    const auto rounding = _mm256_set1_epi16(128);
    const short b = color[0], g = color[1], r = color[2];
    const auto foreground16 = _mm256_add_epi16(rounding, _mm256_mullo_epi16(alpha_vector,
        _mm256_setr_epi16(b, g, r, b, g, r, b, g, r, b, g, r, b, g, r, b)));
    const auto foreground8 = _mm_add_epi16(_mm_set1_epi16(128), _mm_mullo_epi16(
        _mm_set1_epi16(static_cast<short>(alpha)), _mm_setr_epi16(g, r, b, g, r, b, g, r)));
    auto* bytes = reinterpret_cast<unsigned char*>(pixels);
    int x = 0;
    for (; x + 8 <= count; x += 8, bytes += 24) {
        // Eight BGR pixels occupy 24 bytes, not 32. Both loads and both stores
        // are exact-width, including at a row end immediately before a guard page.
        const auto first16 = _mm256_cvtepu8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(bytes)));
        const auto last8 = _mm_cvtepu8_epi16(
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bytes + 16)));
        const auto result16 = _mm256_srli_epi16(_mm256_add_epi16(
            _mm256_mullo_epi16(first16, inverse), foreground16), 8);
        const auto result8 = _mm_srli_epi16(_mm_add_epi16(_mm_mullo_epi16(last8,
            _mm256_castsi256_si128(inverse)), foreground8), 8);
        const auto packed16 = _mm256_packus_epi16(result16, _mm256_setzero_si256());
        _mm_storeu_si128(reinterpret_cast<__m128i*>(bytes), _mm_unpacklo_epi64(
            _mm256_castsi256_si128(packed16), _mm256_extracti128_si256(packed16, 1)));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(bytes + 16),
                        _mm_packus_epi16(result8, _mm_setzero_si128()));
    }
    for (; x < count; ++x)
        for (int c = 0; c < 3; ++c)
            pixels[x][c] = static_cast<unsigned char>((pixels[x][c] * (256 - alpha) +
                                                     color[c] * alpha + 128) >> 8);
}

RT_OSD_NOINLINE void osd_pip_horizontal_avx2(const unsigned char* source, short* destination,
    const int* first_offsets, const int* second_offsets, const int* first_shifts,
    const int* second_shifts, const int* weights, int count) noexcept {
    const auto byte_mask = _mm256_set1_epi32(255);
    int x = 0;
    for (; x + 8 <= count; x += 8) {
        const auto first = _mm256_srlv_epi32(_mm256_i32gather_epi32(
            reinterpret_cast<const int*>(source),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(first_offsets + x)), 1),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(first_shifts + x)));
        const auto second = _mm256_srlv_epi32(_mm256_i32gather_epi32(
            reinterpret_cast<const int*>(source),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(second_offsets + x)), 1),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(second_shifts + x)));
        const auto weight = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(weights + x));
        const auto interpolate = [&](const __m256i a, const __m256i b) {
            const auto value = _mm256_srli_epi32(_mm256_add_epi32(_mm256_slli_epi32(a, 11),
                _mm256_mullo_epi32(_mm256_sub_epi32(b, a), weight)), 4);
            return _mm_packs_epi32(_mm256_castsi256_si128(value), _mm256_extracti128_si256(value, 1));
        };
        const auto b = interpolate(_mm256_and_si256(first, byte_mask), _mm256_and_si256(second, byte_mask));
        const auto g = interpolate(_mm256_and_si256(_mm256_srli_epi32(first, 8), byte_mask),
                                   _mm256_and_si256(_mm256_srli_epi32(second, 8), byte_mask));
        const auto r = interpolate(_mm256_and_si256(_mm256_srli_epi32(first, 16), byte_mask),
                                   _mm256_and_si256(_mm256_srli_epi32(second, 16), byte_mask));
        // Interleave the three eight-short planes into exactly 48 BGR bytes.
        const auto first8 = _mm_or_si128(_mm_or_si128(
            _mm_shuffle_epi8(b, _mm_setr_epi8(0,1,-1,-1,-1,-1,2,3,-1,-1,-1,-1,4,5,-1,-1)),
            _mm_shuffle_epi8(g, _mm_setr_epi8(-1,-1,0,1,-1,-1,-1,-1,2,3,-1,-1,-1,-1,4,5))),
            _mm_shuffle_epi8(r, _mm_setr_epi8(-1,-1,-1,-1,0,1,-1,-1,-1,-1,2,3,-1,-1,-1,-1)));
        const auto middle8 = _mm_or_si128(_mm_or_si128(
            _mm_shuffle_epi8(b, _mm_setr_epi8(-1,-1,6,7,-1,-1,-1,-1,8,9,-1,-1,-1,-1,10,11)),
            _mm_shuffle_epi8(g, _mm_setr_epi8(-1,-1,-1,-1,6,7,-1,-1,-1,-1,8,9,-1,-1,-1,-1))),
            _mm_shuffle_epi8(r, _mm_setr_epi8(4,5,-1,-1,-1,-1,6,7,-1,-1,-1,-1,8,9,-1,-1)));
        const auto last8 = _mm_or_si128(_mm_or_si128(
            _mm_shuffle_epi8(b, _mm_setr_epi8(-1,-1,-1,-1,12,13,-1,-1,-1,-1,14,15,-1,-1,-1,-1)),
            _mm_shuffle_epi8(g, _mm_setr_epi8(10,11,-1,-1,-1,-1,12,13,-1,-1,-1,-1,14,15,-1,-1))),
            _mm_shuffle_epi8(r, _mm_setr_epi8(-1,-1,10,11,-1,-1,-1,-1,12,13,-1,-1,-1,-1,14,15)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(destination + x * 3), first8);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(destination + x * 3 + 8), middle8);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(destination + x * 3 + 16), last8);
    }
    for (; x < count; ++x) {
        const auto* first = source + first_offsets[x] + first_shifts[x] / 8;
        const auto* second = source + second_offsets[x] + second_shifts[x] / 8;
        for (int c = 0; c < 3; ++c)
            destination[x * 3 + c] = static_cast<short>((first[c] * 2048 +
                (int(second[c]) - first[c]) * weights[x]) >> 4);
    }
}

RT_OSD_NOINLINE void osd_pip_vertical_avx2(const short* upper, const short* lower,
                                          unsigned char* destination, int count,
                                          int weight) noexcept {
    const auto first_weight = _mm256_set1_epi32(2048 - weight);
    const auto second_weight = _mm256_set1_epi32(weight);
    const auto rounding = _mm256_set1_epi32(2);
    int c = 0;
    for (; c + 8 <= count; c += 8) {
        const auto first = _mm256_cvtepi16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(upper + c)));
        const auto second = _mm256_cvtepi16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(lower + c)));
        const auto value = _mm256_srli_epi32(_mm256_add_epi32(rounding, _mm256_add_epi32(
            _mm256_srli_epi32(_mm256_mullo_epi32(first, first_weight), 16),
            _mm256_srli_epi32(_mm256_mullo_epi32(second, second_weight), 16))), 2);
        const auto shorts = _mm_packus_epi32(_mm256_castsi256_si128(value),
                                           _mm256_extracti128_si256(value, 1));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(destination + c),
                        _mm_packus_epi16(shorts, _mm_setzero_si128()));
    }
    for (; c < count; ++c)
        destination[c] = static_cast<unsigned char>((((2048 - weight) * upper[c] >> 16) +
                                                     (weight * lower[c] >> 16) + 2) >> 2);
}

}  // namespace rt::detail
