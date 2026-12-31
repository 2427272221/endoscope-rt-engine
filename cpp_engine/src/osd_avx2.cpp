#include <opencv2/core.hpp>

#include <immintrin.h>

#include <algorithm>
#include <array>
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

// Each lane reduces one four-pixel BGR group. The loads overlap by eight
// bytes so even the very last pair reads exactly within the source row.
RT_OSD_NOINLINE void osd_frost_downsample_avx2(const unsigned char* src, std::size_t stride,
                                               std::uint64_t* dst, int pairs) noexcept {
    const auto order = _mm256_setr_epi8(
        0,3,1,4,2,5,-1,-1,6,9,7,10,8,11,-1,-1,
        4,7,5,8,6,9,-1,-1,10,13,11,14,12,15,-1,-1);
    const auto ones = _mm256_set1_epi8(1);
    for (int i = 0; i < pairs; ++i, src += 24, dst += 2) {
        const auto row = [&](const unsigned char* p) {
            const auto lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
            const auto hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 8));
            const auto pixels = _mm256_set_m128i(hi, lo);
            return _mm256_maddubs_epi16(_mm256_shuffle_epi8(pixels, order), ones);
        };
        const auto top = _mm256_add_epi16(row(src), row(src + stride));
        const auto bottom = _mm256_add_epi16(row(src + 2 * stride), row(src + 3 * stride));
        const auto sums = _mm256_add_epi16(top, bottom);
        const auto full = _mm256_add_epi16(sums, _mm256_srli_si256(sums, 8));
        const auto mean = _mm256_srli_epi16(_mm256_add_epi16(full, _mm256_set1_epi16(8)), 4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm_unpacklo_epi64(
            _mm256_castsi256_si128(mean), _mm256_extracti128_si256(mean, 1)));
    }
}

// Filter four columns together, transposing each 4x4 block on write. The
// next axis then uses the same contiguous loads without a gather.
RT_OSD_NOINLINE void osd_frost_box_avx2(const std::uint64_t* src, std::uint64_t* dst,
                                        int width, int height, int left) noexcept {
    const int right = 31 - left;
    for (int x = 0; x + 4 <= width; x += 4) {
        const auto load = [&](int y) {
            return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + y * width + x));
        };
        auto sum = _mm256_add_epi16(_mm256_mullo_epi16(load(0), _mm256_set1_epi16(static_cast<short>(left))),
                                    _mm256_set1_epi16(16));
        for (int y = 0; y < right; ++y) sum = _mm256_add_epi16(sum, load(std::min(y, height - 1)));
        const auto next = [&](int y) {
            sum = _mm256_add_epi16(sum, load(std::min(y + right, height - 1)));
            const auto mean = _mm256_srli_epi16(sum, 5);
            sum = _mm256_sub_epi16(sum, load(std::max(0, y - left)));
            return mean;
        };
        int y = 0;
        for (; y + 4 <= height; y += 4) {
            const auto a = next(y), b = next(y + 1), c = next(y + 2), d = next(y + 3);
            const auto ab0 = _mm256_unpacklo_epi64(a, b), ab1 = _mm256_unpackhi_epi64(a, b);
            const auto cd0 = _mm256_unpacklo_epi64(c, d), cd1 = _mm256_unpackhi_epi64(c, d);
            const auto store = [&](int column, __m256i pixels) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + column * height + y), pixels);
            };
            store(x, _mm256_permute2x128_si256(ab0, cd0, 0x20));
            store(x + 1, _mm256_permute2x128_si256(ab1, cd1, 0x20));
            store(x + 2, _mm256_permute2x128_si256(ab0, cd0, 0x31));
            store(x + 3, _mm256_permute2x128_si256(ab1, cd1, 0x31));
        }
        for (; y < height; ++y) {
            const auto pixels = next(y);
            dst[x * height + y] = _mm256_extract_epi64(pixels, 0);
            dst[(x + 1) * height + y] = _mm256_extract_epi64(pixels, 1);
            dst[(x + 2) * height + y] = _mm256_extract_epi64(pixels, 2);
            dst[(x + 3) * height + y] = _mm256_extract_epi64(pixels, 3);
        }
    }
}

// Sixteen output pixels span five source pixels. Gather adjacent BGR channel
// pairs within each 128-bit lane, then dot with the four repeating 4x phases.
RT_OSD_NOINLINE void osd_frost_horizontal_avx2(const unsigned char* src, short* dst,
                                               int blocks) noexcept {
    struct Pairs {
        std::array<unsigned char, 32> index, weight;
    };
    static constexpr auto pairs = [] {
        std::array<Pairs, 3> result{};
        for (int i = 0; i < 48; ++i) {
            auto& group = result[i / 16];
            const int j = (i % 16) * 2, x = i / 3;
            const int left = (x / 4) * 3 + i % 3, t = (x % 4) * 2 + 1;
            group.index[j] = static_cast<unsigned char>(left);
            group.index[j + 1] = static_cast<unsigned char>(left + 3);
            group.weight[j] = static_cast<unsigned char>(8 - t);
            group.weight[j + 1] = static_cast<unsigned char>(t);
        }
        return result;
    }();
    for (int i = 0; i < blocks; ++i, src += 12, dst += 48) {
        const auto samples = _mm256_broadcastsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
        for (int j = 0; j < 3; ++j) {
            const auto index = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pairs[j].index.data()));
            const auto weights = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pairs[j].weight.data()));
            const auto value = _mm256_maddubs_epi16(_mm256_shuffle_epi8(samples, index), weights);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + j * 16), value);
        }
    }
}

RT_OSD_NOINLINE void osd_frost_vertical_avx2(const short* upper, const short* lower,
                                             const unsigned char* tint, unsigned char* dst,
                                             int channels, int weight) noexcept {
    const auto t = _mm256_set1_epi16(static_cast<short>(weight));
    const auto rounding = _mm256_set1_epi16(128);
    const auto block = [&](int i) {
        const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(upper + i));
        const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lower + i));
        const auto sum = _mm256_add_epi16(_mm256_slli_epi16(a, 3),
            _mm256_mullo_epi16(_mm256_sub_epi16(b, a), t));
        const auto value = _mm256_srli_epi16(_mm256_add_epi16(sum, rounding), 8);
        const auto pixels = _mm_packus_epi16(_mm256_castsi256_si128(value), _mm256_extracti128_si256(value, 1));
        const auto base = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tint + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_add_epi8(pixels, base));
    };
    // Input is independent of output; overlap the final block, never the guard.
    for (int i = 0; i < channels - 16; i += 16) block(i);
    block(channels - 16);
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
