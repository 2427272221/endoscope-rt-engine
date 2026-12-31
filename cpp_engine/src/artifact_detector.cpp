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

int convert_row(const std::uint8_t* src, std::uint8_t* gray, int width) noexcept {
    int glare = 0;
    const auto zero = _mm256_setzero_si256();
    const auto white = _mm256_set1_epi8(-16); // unsigned 240
    for (; width >= 32; width -= 32, src += 96, gray += 32) {
        __m256i b, g, r;
        load_bgr32(src, b, g, r);
        const auto lo = luma16(_mm256_unpacklo_epi8(b, r), _mm256_unpacklo_epi8(g, zero));
        const auto hi = luma16(_mm256_unpackhi_epi8(b, r), _mm256_unpackhi_epi8(g, zero));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(gray), _mm256_packus_epi16(lo, hi));

        const auto high = _mm256_max_epu8(b, _mm256_max_epu8(g, r));
        const auto low = _mm256_min_epu8(b, _mm256_min_epu8(g, r));
        const auto limit = _mm256_and_si256(_mm256_srli_epi16(high, 2), _mm256_set1_epi8(63));
        const auto too_dark = _mm256_subs_epu8(white, high);
        const auto too_saturated = _mm256_subs_epu8(_mm256_sub_epi8(high, low), limit);
        const auto specular = _mm256_cmpeq_epi8(_mm256_or_si256(too_dark, too_saturated), zero);
        glare += std::popcount(static_cast<unsigned>(_mm256_movemask_epi8(specular)));
    }
    for (; width > 0; --width, src += 3, ++gray) {
        const int b = src[0], g = src[1], r = src[2];
        *gray = static_cast<std::uint8_t>((29 * b + 150 * g + 77 * r + 128) >> 8);
        const int high = std::max({b, g, r});
        const int low = std::min({b, g, r});
        glare += high >= 240 && (high - low) * 4 <= high;
    }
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
    const double interior = static_cast<double>(width - 2) * (height - 2);
    const double mean = static_cast<double>(lap.sum) / interior;
    ArtifactMetrics result;
    result.glare_ratio = static_cast<double>(glare) / (static_cast<double>(width) * height);
    result.sharpness_score = std::max(0.0, static_cast<double>(lap.squares) / interior - mean * mean);

    // Cap the penalty at 50% so scores >= 0.90 can still meet the 0.45
    // track-initiation gate. Use the worse signal, not a double penalty.
    const double glare_severity = (result.glare_ratio - 0.15) / 0.35;
    const double blur_severity = 1 - result.sharpness_score / 40;
    const double severity = std::clamp(std::max(glare_severity, blur_severity), 0.0, 1.0);
    result.artifact_flagged = severity > 0;
    result.confidence_scale = static_cast<float>(1 - 0.5 * severity);
    return result;
}

}  // namespace

ArtifactMetrics ArtifactDetector::analyze(const cv::Mat& bgr) {
    return analyze(bgr, nullptr);
}

ArtifactMetrics ArtifactDetector::analyze(const cv::Mat& bgr, std::uint8_t* gray) {
    if (bgr.empty() || bgr.type() != CV_8UC3 || bgr.cols < 3 || bgr.rows < 3)
        throw std::invalid_argument("artifact detector requires a BGR8 frame of at least 3x3");
    if (gray) return scan(bgr.data, bgr.step[0], bgr.cols, bgr.rows, gray, false);
    cv::AutoBuffer<std::uint8_t, 3 * 1024> rows(3 * static_cast<std::size_t>(bgr.cols));
    return scan(bgr.data, bgr.step[0], bgr.cols, bgr.rows, rows.data(), true);
}

FrameQuality eval_frame_quality(const std::uint8_t* bgr, int width, int height, std::uint8_t* gray) {
    if (!bgr || !gray || width < 3 || height < 3)
        throw std::invalid_argument("invalid quality evaluation buffers");
    const auto metrics = scan(bgr, 3 * static_cast<std::size_t>(width), width, height, gray, false);
    return {metrics.sharpness_score, metrics.glare_ratio};
}

}  // namespace rt
