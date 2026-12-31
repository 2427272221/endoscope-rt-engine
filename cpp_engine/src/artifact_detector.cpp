#include "artifact_detector.hpp"
#include "preprocessor.hpp"

#include <opencv2/core/utility.hpp>
#include <algorithm>
#include <bit>
#include <array>
#include <execution>
#include <cstddef>
#include <immintrin.h>
#include <stdexcept>

#if defined(_MSC_VER)
#define RT_FRONTEND_INLINE __forceinline
#else
#define RT_FRONTEND_INLINE inline __attribute__((always_inline))
#endif

namespace rt {
namespace {

// Two independent 16-pixel groups. Each occupies three 128-bit lanes;
// consecutive lanes begin with B, G and R respectively.
inline void load_bgr32(const std::uint8_t* src, __m256i& blue, __m256i& green, __m256i& red) noexcept {
    const auto p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
    const auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32));
    const auto r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 64));
    const auto a = _mm256_permute2x128_si256(p, q, 0x30);
    const auto b = _mm256_permute2x128_si256(p, r, 0x21);
    const auto c = _mm256_permute2x128_si256(q, r, 0x30);
    const auto phase0 = _mm256_broadcastsi128_si256(_mm_setr_epi8(-1,0,0,-1,0,0,-1,0,0,-1,0,0,-1,0,0,-1));
    const auto phase1 = _mm256_slli_si256(phase0, 1);
    const auto phase2 = _mm256_slli_si256(phase0, 2);
    blue = _mm256_shuffle_epi8(_mm256_blendv_epi8(_mm256_blendv_epi8(a, b, phase2), c, phase1),
        _mm256_broadcastsi128_si256(_mm_setr_epi8(0,3,6,9,12,15,2,5,8,11,14,1,4,7,10,13)));
    green = _mm256_shuffle_epi8(_mm256_blendv_epi8(_mm256_blendv_epi8(a, b, phase0), c, phase2),
        _mm256_broadcastsi128_si256(_mm_setr_epi8(1,4,7,10,13,0,3,6,9,12,15,2,5,8,11,14)));
    red = _mm256_shuffle_epi8(_mm256_blendv_epi8(_mm256_blendv_epi8(a, b, phase1), c, phase0),
        _mm256_broadcastsi128_si256(_mm_setr_epi8(2,5,8,11,14,1,4,7,10,13,0,3,6,9,12,15)));
}

inline __m256i luma16(__m256i br, __m256i green) noexcept {
    // 29B + 77R fits signed 16 bits; the rounded total fits unsigned 16 bits.
    const auto br_sum = _mm256_maddubs_epi16(br, _mm256_set1_epi16(29 + 77 * 256));
    const auto g_sum = _mm256_mullo_epi16(green, _mm256_set1_epi16(150));
    return _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(br_sum, g_sum), _mm256_set1_epi16(128)), 8);
}

inline __m256i load_bytes(const std::uint8_t* src) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
}

inline __m256i convert_block(const std::uint8_t* src, int& glare) noexcept {
    const auto zero = _mm256_setzero_si256();
    __m256i b, g, r;
    load_bgr32(src, b, g, r);
    const auto lo = luma16(_mm256_unpacklo_epi8(b, r), _mm256_unpacklo_epi8(g, zero));
    const auto hi = luma16(_mm256_unpackhi_epi8(b, r), _mm256_unpackhi_epi8(g, zero));
    const auto high = _mm256_max_epu8(b, _mm256_max_epu8(g, r));
    const auto low = _mm256_min_epu8(b, _mm256_min_epu8(g, r));
    const auto limit = _mm256_and_si256(_mm256_srli_epi16(high, 2), _mm256_set1_epi8(63));
    const auto too_dark = _mm256_subs_epu8(_mm256_set1_epi8(-16), high); // unsigned 240
    const auto too_saturated = _mm256_subs_epu8(_mm256_sub_epi8(high, low), limit);
    const auto specular = _mm256_cmpeq_epi8(_mm256_or_si256(too_dark, too_saturated), zero);
    glare += std::popcount(static_cast<unsigned>(_mm256_movemask_epi8(specular)));
    return _mm256_packus_epi16(lo, hi);
}

inline void convert_pixel(const std::uint8_t* src, std::uint8_t& gray, int& glare) noexcept {
    const int b = src[0], g = src[1], r = src[2];
    gray = static_cast<std::uint8_t>((29 * b + 150 * g + 77 * r + 128) >> 8);
    const int high = std::max({b, g, r});
    const int low = std::min({b, g, r});
    glare += high >= 240 && (high - low) * 4 <= high;
}

int convert_row(const std::uint8_t* src, std::uint8_t* gray, int width) noexcept {
    int glare = 0;
    for (; width >= 32; width -= 32, src += 96, gray += 32)
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(gray), convert_block(src, glare));
    for (; width > 0; --width, src += 3, ++gray) convert_pixel(src, *gray, glare);
    return glare;
}

inline __m256i widen(const std::uint8_t* src) noexcept {
    return _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
}

struct Laplacian {
    std::int64_t sum = 0;
    std::int64_t squares = 0;

    void add_row(const std::uint8_t* above, const std::uint8_t* row,
                 const std::uint8_t* below, int width) noexcept {
        int x = 1;
        while (width - 1 - x >= 16) {
            // At most 1024 * 2 * 1020^2 per signed 32-bit accumulator.
            const int end = x + 16 * std::min(1024, (width - 1 - x) / 16);
            auto total = _mm256_setzero_si256();
            auto energy = _mm256_setzero_si256();
            for (; x < end; x += 16) {
                const auto horizontal = _mm256_add_epi16(widen(row + x - 1), widen(row + x + 1));
                const auto vertical = _mm256_add_epi16(widen(above + x), widen(below + x));
                const auto lap = _mm256_sub_epi16(_mm256_slli_epi16(widen(row + x), 2),
                                                  _mm256_add_epi16(horizontal, vertical));
                total = _mm256_add_epi32(total, _mm256_madd_epi16(lap, _mm256_set1_epi16(1)));
                energy = _mm256_add_epi32(energy, _mm256_madd_epi16(lap, lap));
            }
            alignas(32) std::int32_t totals[8], energies[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(totals), total);
            _mm256_store_si256(reinterpret_cast<__m256i*>(energies), energy);
            for (int i = 0; i < 8; ++i) {
                sum += totals[i];
                squares += energies[i];
            }
        }
        for (; x < width - 1; ++x) {
            const int lap = 4 * row[x] - row[x - 1] - row[x + 1] - above[x] - below[x];
            sum += lap;
            squares += lap * lap;
        }
    }
};

ArtifactMetrics measure(std::int64_t glare, const Laplacian& lap, int width, int height) noexcept {
    const double interior = static_cast<double>(width - 2) * (height - 2);
    const double mean = static_cast<double>(lap.sum) / interior;
    ArtifactMetrics result;
    result.glare_ratio = static_cast<double>(glare) / (static_cast<double>(width) * height);
    result.sharpness_score = std::max(0.0, static_cast<double>(lap.squares) / interior - mean * mean);

    // A single penalty, with a 50% cap: scores >= 0.90 can still reach 0.45.
    const double glare_severity = (result.glare_ratio - 0.15) / 0.35;
    const double blur_severity = 1 - result.sharpness_score / 40;
    const double severity = std::clamp(std::max(glare_severity, blur_severity), 0.0, 1.0);
    result.artifact_flagged = severity > 0;
    result.confidence_scale = static_cast<float>(1 - 0.5 * severity);
    result.blur_dominant = result.artifact_flagged && blur_severity >= glare_severity;
    return result;
}

ArtifactMetrics scan(const std::uint8_t* bgr, std::size_t stride, int width, int height,
                     std::uint8_t* gray, bool rolling) noexcept {
    std::int64_t glare = 0;
    Laplacian lap;
    // Each stripe owns its gray rows. Finish the two seam stencils only
    // after the join, so every BGR pixel is read once, without shared writes.
    struct Stripe {
        Laplacian lap;
        std::int64_t glare = 0;
    };
    std::array<Stripe, 4> stripes{};
    const int count = !rolling && width >= 128 && height >= 128 ? 4 : 1;
    const auto boundary = [=](int i) { return (height / count) * i; };
    const auto process = [&](Stripe& output) {
        Stripe stripe;
        const int index = static_cast<int>(&output - stripes.data());
        const int start = boundary(index);
        const int end = index + 1 == count ? height : boundary(index + 1);
        const auto row = [&](int y) { return gray + static_cast<std::size_t>(rolling ? y % 3 : y) * width; };
        for (int y = start; y < end;) {
            // Adjacent tight rows share one vector tail (560 + 560 is a multiple of 32).
            const int rows = !rolling && stride == 3ULL * width && y + 1 < end && width <= 32768 ? 2 : 1;
            stripe.glare += convert_row(bgr + stride * y, row(y), width * rows);
            for (int j = 0; j < rows; ++j, ++y) {
                if (y >= start + 2) stripe.lap.add_row(row(y - 2), row(y - 1), row(y), width);
            }
        }
        output = stripe;
    };
    if (count == 1) process(stripes.front());
    else std::for_each(std::execution::par, stripes.begin(), stripes.end(), process);
    for (int i = 0; i < count; ++i) {
        glare += stripes[i].glare;
        lap.sum += stripes[i].lap.sum;
        lap.squares += stripes[i].lap.squares;
        if (!i) continue;
        const auto* seam = gray + static_cast<std::size_t>(boundary(i)) * width;
        lap.add_row(seam - width - width, seam - width, seam, width);
        lap.add_row(seam - width, seam, seam + width, width);
    }
    _mm256_zeroupper();
    return measure(glare, lap, width, height);
}

RT_FRONTEND_INLINE void downsample(__m256i below, __m256i above, std::uint8_t* dst, bool last_row) noexcept {
    const auto ones = _mm256_set1_epi8(1);
    auto pairs = _mm256_maddubs_epi16(below, ones);
    if (last_row) {
        // OpenCV's partial 2x2 blocks use round-to-even, not the fast path's +2.
        const auto parity = _mm256_and_si256(_mm256_srli_epi16(pairs, 1), _mm256_set1_epi16(1));
        pairs = _mm256_srli_epi16(_mm256_add_epi16(pairs, parity), 1);
    } else {
        pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(above, ones));
        pairs = _mm256_srli_epi16(_mm256_add_epi16(pairs, _mm256_set1_epi16(2)), 2);
    }
    const auto packed = _mm_packus_epi16(_mm256_castsi256_si128(pairs), _mm256_extracti128_si256(pairs, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), packed);
}

struct StencilBlock {
    __m256i total = _mm256_setzero_si256();
    __m256i energy = _mm256_setzero_si256();

    RT_FRONTEND_INLINE void add(const std::uint8_t* above, const std::uint8_t* mid, __m256i below,
                                bool first, bool last) noexcept {
        const auto left = load_bytes(mid - 1), right = load_bytes(mid + 1);
        const auto top = load_bytes(above), center = load_bytes(mid);
        const auto zero = _mm256_setzero_si256();
        auto lo = _mm256_sub_epi16(_mm256_slli_epi16(_mm256_unpacklo_epi8(center, zero), 2),
            _mm256_add_epi16(_mm256_add_epi16(_mm256_unpacklo_epi8(left, zero), _mm256_unpacklo_epi8(right, zero)),
                             _mm256_add_epi16(_mm256_unpacklo_epi8(top, zero), _mm256_unpacklo_epi8(below, zero))));
        auto hi = _mm256_sub_epi16(_mm256_slli_epi16(_mm256_unpackhi_epi8(center, zero), 2),
            _mm256_add_epi16(_mm256_add_epi16(_mm256_unpackhi_epi8(left, zero), _mm256_unpackhi_epi8(right, zero)),
                             _mm256_add_epi16(_mm256_unpackhi_epi8(top, zero), _mm256_unpackhi_epi8(below, zero))));
        if (first) lo = _mm256_blend_epi32(lo, _mm256_and_si256(lo, _mm256_set1_epi32(-65536)), 0x01);
        if (last) hi = _mm256_blend_epi32(hi, _mm256_and_si256(hi, _mm256_set1_epi32(65535)), 0x80);
        const auto ones = _mm256_set1_epi16(1);
        total = _mm256_add_epi32(total, _mm256_madd_epi16(_mm256_add_epi16(lo, hi), ones));
        energy = _mm256_add_epi32(energy, _mm256_add_epi32(_mm256_madd_epi16(lo, lo), _mm256_madd_epi16(hi, hi)));
    }

    RT_FRONTEND_INLINE void flush(Laplacian& lap) noexcept {
        alignas(32) std::int32_t totals[8], energies[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(totals), total);
        _mm256_store_si256(reinterpret_cast<__m256i*>(energies), energy);
        for (int i = 0; i < 8; ++i) {
            lap.sum += totals[i];
            lap.squares += energies[i];
        }
    }
};

struct FrontEndStripe {
    int begin = 0, end = 0;
    std::int64_t glare = 0;
    Laplacian lap;
};

void fuse_stripe(const cv::Mat& bgr, std::uint8_t* full, cv::Mat& half, FrontEndStripe& stripe) noexcept {
    const int width = bgr.cols, height = bgr.rows;
    Laplacian lap;
    std::int64_t glare = 0;
    for (int y = stripe.begin; y < stripe.end; ++y) {
        const auto* src = bgr.ptr<std::uint8_t>(y);
        auto* row = full + static_cast<std::size_t>(y) * width;
        const auto* mid = y > 0 ? row - width : nullptr;
        const auto* above = y >= stripe.begin + 2 ? mid - width : nullptr;
        const bool last_row = y == height - 1 && !(y & 1);
        auto* small = ((y & 1) || last_row) && y / 2 < half.rows ? half.ptr<std::uint8_t>(y / 2) : nullptr;
        int x = 0, row_glare = 0;
        while (width - x >= 32) {
            // Flush before 256 * 4 * 1020^2 per signed accumulator can overflow.
            const int end = x + 32 * std::min(256, (width - x) / 32);
            StencilBlock block;
            for (; x < end; x += 32, src += 96) {
                const auto luma = convert_block(src, row_glare);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(row + x), luma);
                if (small) downsample(luma, last_row ? luma : load_bytes(mid + x), small + x / 2, last_row);
                // Mid has adjacent allocated rows; mask both horizontal borders.
                if (above) block.add(above + x, mid + x, luma, x == 0, x + 32 == width);
            }
            if (above) block.flush(lap);
        }
        for (; x < width; ++x, src += 3) {
            convert_pixel(src, row[x], row_glare);
            if (small && (x & 1)) {
                const int sum = row[x - 1] + row[x];
                small[x / 2] = static_cast<std::uint8_t>(last_row ? cvRound(sum * 0.5) :
                    (sum + mid[x - 1] + mid[x] + 2) >> 2);
            }
            if (above && x > 0 && x < width - 1) {
                const int value = 4 * mid[x] - mid[x - 1] - mid[x + 1] - above[x] - row[x];
                lap.sum += value;
                lap.squares += value * value;
            }
        }
        if (small && (width & 1) && width / 2 < half.cols) {
            small[width / 2] = last_row ? row[width - 1] :
                static_cast<std::uint8_t>(cvRound((row[width - 1] + mid[width - 1]) * 0.5));
        }
        glare += row_glare;
    }
    stripe.glare = glare;
    stripe.lap = lap;
    _mm256_zeroupper();
}

void require_bgr(const cv::Mat& bgr) {
    if (bgr.empty() || bgr.type() != CV_8UC3 || bgr.cols < 3 || bgr.rows < 3)
        throw std::invalid_argument("artifact detector requires a BGR8 frame of at least 3x3");
}

}  // namespace

ArtifactMetrics ArtifactDetector::analyze(const cv::Mat& bgr) {
    return analyze(bgr, nullptr);
}

ArtifactMetrics ArtifactDetector::analyze(const cv::Mat& bgr, std::uint8_t* gray) {
    require_bgr(bgr);
    if (gray) return scan(bgr.data, bgr.step[0], bgr.cols, bgr.rows, gray, false);
    cv::AutoBuffer<std::uint8_t, 3 * 1024> rows(3 * static_cast<std::size_t>(bgr.cols));
    return scan(bgr.data, bgr.step[0], bgr.cols, bgr.rows, rows.data(), true);
}

ArtifactMetrics FrameFrontEndFuser::analyze(const cv::Mat& bgr, std::uint8_t* gray_full, cv::Mat& gray_half) {
    require_bgr(bgr);
    if (!gray_full) throw std::invalid_argument("missing full-resolution luma buffer");
    gray_half.create(cvRound(bgr.rows * 0.5), cvRound(bgr.cols * 0.5), CV_8UC1);
    const int width = bgr.cols, height = bgr.rows;
    const int count = width >= 256 && height >= 128 ? 4 : 1;
    const int rows = (height / (2 * count)) * 2;
    std::array<FrontEndStripe, 4> stripes{};
    for (int i = 0; i < count; ++i) {
        stripes[i].begin = i * rows;
        stripes[i].end = i + 1 == count ? height : (i + 1) * rows;
    }
    const auto fuse = [&](FrontEndStripe& stripe) { fuse_stripe(bgr, gray_full, gray_half, stripe); };
    if (count == 1) fuse(stripes.front());
    else std::for_each(std::execution::par, stripes.begin(), stripes.end(), fuse);

    Laplacian lap;
    std::int64_t glare = 0;
    for (int i = 0; i < count; ++i) {
        const auto& stripe = stripes[i];
        glare += stripe.glare;
        lap.sum += stripe.lap.sum;
        lap.squares += stripe.lap.squares;
        if (!i) continue;
        // Pair-aligned stripes never share half rows. Join the two gray stencils at each seam.
        const auto* seam = gray_full + static_cast<std::size_t>(stripe.begin) * width;
        lap.add_row(seam - width - width, seam - width, seam, width);
        lap.add_row(seam - width, seam, seam + width, width);
    }
    _mm256_zeroupper();
    return measure(glare, lap, width, height);
}

FrameQuality eval_frame_quality(const std::uint8_t* bgr, int width, int height, std::uint8_t* gray) {
    if (!bgr || !gray || width < 3 || height < 3)
        throw std::invalid_argument("invalid quality evaluation buffers");
    const auto metrics = scan(bgr, 3 * static_cast<std::size_t>(width), width, height, gray, false);
    return {metrics.sharpness_score, metrics.glare_ratio};
}

}  // namespace rt
