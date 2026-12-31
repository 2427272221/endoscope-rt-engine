#include "simd_color_kernel.hpp"

#include <cstddef>
#include <cstdint>
#include <immintrin.h>

#if defined(_MSC_VER)
#define RT_COLOR_AVX2 __declspec(noinline)
#define RT_COLOR_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define RT_COLOR_AVX2 __attribute__((noinline, target("avx2")))
#define RT_COLOR_INLINE inline __attribute__((always_inline, target("avx2")))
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

namespace {
// Eight adjacent-pixel pairs. Most resizes need just a load and a byte
// shuffle; for narrow rows or large downscales read only the selected bytes.
template<int Shift>
RT_COLOR_INLINE __m256i sample(const std::uint8_t* plane, const SampleWindow& window,
                              const ResizeTap* taps) noexcept {
    if (window.offset >= 0) {
        const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(plane + window.offset));
        const auto mask = _mm_loadu_si128(reinterpret_cast<const __m128i*>(window.indices));
        return _mm256_cvtepu8_epi16(_mm_shuffle_epi8(bytes, mask));
    }
    const auto pair = [plane](const ResizeTap& x) {
        return static_cast<short>(plane[x.first >> Shift] | (plane[x.second >> Shift] << 8));
    };
    return _mm256_cvtepu8_epi16(_mm_setr_epi16(
        pair(taps[0]), pair(taps[1]), pair(taps[2]), pair(taps[3]),
        pair(taps[4]), pair(taps[5]), pair(taps[6]), pair(taps[7])));
}

struct RgbPairs {
    __m256i red, green, blue;
};

RT_COLOR_INLINE __m256i clip(__m256i value) noexcept {
    return _mm256_min_epi16(_mm256_set1_epi16(255), _mm256_max_epi16(value, _mm256_setzero_si256()));
}

RT_COLOR_INLINE RgbPairs convert_pairs(const YuvRow& row, const ResizeBlock& block,
                                      const ResizeTap* taps) noexcept {
    const auto y = _mm256_sub_epi16(sample<0>(row.y, block.y, taps), _mm256_set1_epi16(16));
    const auto u = _mm256_sub_epi16(sample<1>(row.u, block.uv, taps), _mm256_set1_epi16(128));
    const auto v = _mm256_sub_epi16(sample<1>(row.v, block.uv, taps), _mm256_set1_epi16(128));
    // Split the integer matrix into multiples of 256 and small residuals:
    // 298=256+42, 409=512-103, -208=-256+48, 516=512+4. All intermediates
    // then fit signed 16-bit lanes, including out-of-range luma and chroma.
    const auto luma = _mm256_add_epi16(_mm256_mullo_epi16(y, _mm256_set1_epi16(42)),
                                        _mm256_set1_epi16(128));
    const auto r = _mm256_sub_epi16(luma, _mm256_mullo_epi16(v, _mm256_set1_epi16(103)));
    const auto g = _mm256_add_epi16(_mm256_sub_epi16(luma, _mm256_mullo_epi16(u, _mm256_set1_epi16(100))),
                                     _mm256_mullo_epi16(v, _mm256_set1_epi16(48)));
    const auto b = _mm256_add_epi16(luma, _mm256_slli_epi16(u, 2));
    return {
        clip(_mm256_add_epi16(_mm256_add_epi16(y, _mm256_slli_epi16(v, 1)), _mm256_srai_epi16(r, 8))),
        clip(_mm256_add_epi16(_mm256_sub_epi16(y, v), _mm256_srai_epi16(g, 8))),
        clip(_mm256_add_epi16(_mm256_add_epi16(y, _mm256_slli_epi16(u, 1)), _mm256_srai_epi16(b, 8)))
    };
}

RT_COLOR_INLINE __m256i interpolate(__m256i pairs, __m256i horizontal, __m256i vertical) noexcept {
    // After the first shift each 32-bit lane is in [0, 32640]. A high-half
    // multiply implements the second truncation without a separate shift.
    return _mm256_mulhi_epu16(_mm256_srli_epi32(_mm256_madd_epi16(pairs, horizontal), 4), vertical);
}

RT_COLOR_INLINE void store_channel(float* dst, __m256i top, __m256i bottom, __m256i horizontal,
                                   __m256i upper, __m256i lower, float mean, float inverse) noexcept {
    const auto sum = _mm256_add_epi32(interpolate(top, horizontal, upper),
                                      interpolate(bottom, horizontal, lower));
    const auto bytes = _mm256_srli_epi32(_mm256_add_epi32(sum, _mm256_set1_epi32(2)), 2);
    const auto unit = _mm256_div_ps(_mm256_cvtepi32_ps(bytes), _mm256_set1_ps(255.0f));
    _mm256_storeu_ps(dst, _mm256_mul_ps(_mm256_sub_ps(unit, _mm256_set1_ps(mean)), _mm256_set1_ps(inverse)));
}
}  // namespace

RT_COLOR_AVX2 void yuv420p_tensor_avx2_row(const TensorRow& row, const RgbScale& scale,
    const ResizeTap* taps, const ResizeBlock* blocks, int count) noexcept {
    const auto upper = _mm256_set1_epi16(static_cast<short>(row.vertical.left));
    const auto lower = _mm256_set1_epi16(static_cast<short>(row.vertical.right));
    for (int i = 0; i < count; ++i) {
        const auto& block = blocks[i];
        const auto top = convert_pairs(row.top, block, taps + i * 8);
        const auto bottom = convert_pairs(row.bottom, block, taps + i * 8);
        const auto weights = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block.weights));
        auto* out = row.output + i * 8;
        store_channel(out, top.red, bottom.red, weights, upper, lower, scale.mean[0], scale.inverse_stddev[0]);
        store_channel(out + row.plane, top.green, bottom.green, weights, upper, lower,
                      scale.mean[1], scale.inverse_stddev[1]);
        store_channel(out + 2 * row.plane, top.blue, bottom.blue, weights, upper, lower,
                      scale.mean[2], scale.inverse_stddev[2]);
    }
}

}  // namespace rt::detail
