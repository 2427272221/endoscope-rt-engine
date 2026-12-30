#include <cstddef>
#include <cstdint>
#include <immintrin.h>

#if defined(_MSC_VER)
#define RT_COLOR_AVX2 __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define RT_COLOR_AVX2 __attribute__((noinline, target("avx2")))
#endif

namespace rt::detail {

// Isolated from the baseline dispatcher, including under link-time optimization.
// Every iteration loads exactly 16 Y / 8 U / 8 V bytes and stores 48 BGR bytes.
RT_COLOR_AVX2 void yuv420p_bgr24_avx2_row(const std::uint8_t* y,
    const std::uint8_t* u, const std::uint8_t* v, std::uint8_t* dst, int width) noexcept {
    const auto zero = _mm_setzero_si128();
    const auto offset_y = _mm256_set1_epi32(16);
    const auto offset_uv = _mm256_set1_epi32(128);
    const auto rounding = _mm256_set1_epi32(128);
    for (int x = 0; x < width; x += 16) {
        const auto yy = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + x));
        const auto uu = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(u + x / 2));
        const auto vv = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(v + x / 2));
        const auto ud = _mm_unpacklo_epi8(uu, uu);
        const auto vd = _mm_unpacklo_epi8(vv, vv);
        __m128i planes[2][3];
        for (int half = 0; half < 2; ++half) {
            const auto y8 = half ? _mm_srli_si128(yy, 8) : yy;
            const auto u8 = half ? _mm_srli_si128(ud, 8) : ud;
            const auto v8 = half ? _mm_srli_si128(vd, 8) : vd;
            const auto luma = _mm256_add_epi32(rounding, _mm256_mullo_epi32(
                _mm256_sub_epi32(_mm256_cvtepu8_epi32(y8), offset_y), _mm256_set1_epi32(298)));
            const auto blue = _mm256_sub_epi32(_mm256_cvtepu8_epi32(u8), offset_uv);
            const auto red = _mm256_sub_epi32(_mm256_cvtepu8_epi32(v8), offset_uv);
            const __m256i values[3]{
                _mm256_add_epi32(luma, _mm256_mullo_epi32(blue, _mm256_set1_epi32(516))),
                _mm256_sub_epi32(_mm256_sub_epi32(luma,
                    _mm256_mullo_epi32(blue, _mm256_set1_epi32(100))),
                    _mm256_mullo_epi32(red, _mm256_set1_epi32(208))),
                _mm256_add_epi32(luma, _mm256_mullo_epi32(red, _mm256_set1_epi32(409)))};
            for (int c = 0; c < 3; ++c) {
                const auto shifted = _mm256_srai_epi32(values[c], 8);
                const auto shorts = _mm_packs_epi32(_mm256_castsi256_si128(shifted),
                                                    _mm256_extracti128_si256(shifted, 1));
                planes[half][c] = _mm_packus_epi16(shorts, zero);
            }
        }
        const auto b = _mm_unpacklo_epi64(planes[0][0], planes[1][0]);
        const auto g = _mm_unpacklo_epi64(planes[0][1], planes[1][1]);
        const auto r = _mm_unpacklo_epi64(planes[0][2], planes[1][2]);
        const auto first = _mm_or_si128(_mm_or_si128(
            _mm_shuffle_epi8(b, _mm_setr_epi8(0,-1,-1,1,-1,-1,2,-1,-1,3,-1,-1,4,-1,-1,5)),
            _mm_shuffle_epi8(g, _mm_setr_epi8(-1,0,-1,-1,1,-1,-1,2,-1,-1,3,-1,-1,4,-1,-1))),
            _mm_shuffle_epi8(r, _mm_setr_epi8(-1,-1,0,-1,-1,1,-1,-1,2,-1,-1,3,-1,-1,4,-1)));
        const auto middle = _mm_or_si128(_mm_or_si128(
            _mm_shuffle_epi8(b, _mm_setr_epi8(-1,-1,6,-1,-1,7,-1,-1,8,-1,-1,9,-1,-1,10,-1)),
            _mm_shuffle_epi8(g, _mm_setr_epi8(5,-1,-1,6,-1,-1,7,-1,-1,8,-1,-1,9,-1,-1,10))),
            _mm_shuffle_epi8(r, _mm_setr_epi8(-1,5,-1,-1,6,-1,-1,7,-1,-1,8,-1,-1,9,-1,-1)));
        const auto last = _mm_or_si128(_mm_or_si128(
            _mm_shuffle_epi8(b, _mm_setr_epi8(-1,11,-1,-1,12,-1,-1,13,-1,-1,14,-1,-1,15,-1,-1)),
            _mm_shuffle_epi8(g, _mm_setr_epi8(-1,-1,11,-1,-1,12,-1,-1,13,-1,-1,14,-1,-1,15,-1))),
            _mm_shuffle_epi8(r, _mm_setr_epi8(10,-1,-1,11,-1,-1,12,-1,-1,13,-1,-1,14,-1,-1,15)));
        auto* output = dst + std::ptrdiff_t(x) * 3;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(output), first);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(output + 16), middle);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(output + 32), last);
    }
}

}  // namespace rt::detail
