#include "phi_masker.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>

namespace rt {

PhiMode parse_phi_mode(std::string_view value) {
    if (value == "auto") return PhiMode::Auto;
    if (value == "corners") return PhiMode::Corners;
    if (value == "off") return PhiMode::Off;
    throw std::invalid_argument("--phi-mask must be auto, corners or off");
}

namespace {
// Count strong channel transitions, saturating early. Compare within each
// exterior span only: the bright circular rim must not trigger the detector.
int edges(const uchar* a, const uchar* b, int bytes) {
    int hits = 0;
    const auto threshold = _mm256_set1_epi8(63);
    for (; bytes >= 32; bytes -= 32, a += 32, b += 32) {
        const auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
        const auto y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
        const auto diff = _mm256_sub_epi8(_mm256_max_epu8(x, y), _mm256_min_epu8(x, y));
        const auto weak = _mm256_cmpeq_epi8(_mm256_min_epu8(diff, threshold), diff);
        hits += 32 - _mm_popcnt_u32(_mm256_movemask_epi8(weak));
        if (hits >= 6) return hits;
    }
    for (int i = 0; i < bytes; ++i) hits += std::abs(a[i] - b[i]) >= 64;
    return hits;
}
}  // namespace

int mask_phi(cv::Mat& bgr, PhiMode mode) {
    if (mode == PhiMode::Off) return 0;
    if (bgr.empty() || bgr.type() != CV_8UC3) throw std::invalid_argument("expected BGR8");
    const int w = bgr.cols, h = bgr.rows;
    const double radius = std::min(w, h) * 0.5;
    int count = 0;
    // Reflect a single span about both axes. Protect the inscribed disc,
    // including its boundary for either integer or half-pixel centre.
    const auto span = [&](int row) {
        const double dy = std::max(0.0, (h - 1) / 2 - row - 0.5);
        const double dx = std::sqrt(std::max(0.0, radius * radius - dy * dy));
        return std::clamp(static_cast<int>(std::ceil((w - 1) / 2 - 0.5 - dx)), 0, w / 3);
    };
    for (int corner = 0; corner < 4; ++corner) {
        const auto start = [&](int row, int n) {
            return bgr.ptr((corner & 2) ? h - 1 - row : row) + ((corner & 1) ? (w - n) * 3 : 0);
        };
        int hits = 0, samples = 0, sum = 0;
        for (int y = 0; y < h / 3; ++y) {
            const int n = span(y);
            if (!n) break;
            const auto* p = start(y, n);
            if (mode == PhiMode::Auto && hits < 6) {
                hits += edges(p, p + 3, 3 * (n - 1));
                if (y && hits < 6) hits += edges(p, start(y - 1, n), 3 * n);
            }
            if (y % 8 == 0) {
                for (int x = 0; x < n; x += 8) {
                    sum += p[x * 3 + 1];
                    ++samples;
                }
            }
        }
        if (!samples || (mode == PhiMode::Auto && hits < 6)) continue;
        // Single coarsely quantized mosaic cell: no residual glyph strokes.
        const int level = (sum / samples) & 0xe0;
        for (int y = 0; y < h / 3; ++y) {
            const int n = span(y);
            if (!n) break;
            std::memset(start(y, n), level, 3 * n);
        }
        ++count;
    }
    return count;
}

}  // namespace rt
