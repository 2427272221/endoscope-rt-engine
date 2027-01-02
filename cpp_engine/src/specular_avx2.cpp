#include "bgr_avx2.hpp"

namespace rt {
// 每块读取 96 字节，圆形视野边界及非整块尾部由标量路径处理。
int specular_core_avx2(const std::uint8_t* src, std::uint8_t* mask, int n) noexcept {
    const auto zero = _mm256_setzero_si256();
    int x = 0;
    for (; x + 32 <= n; x += 32) {
        __m256i b, g, r;
        load_bgr32(src + 3 * x, b, g, r);
        const auto hi = _mm256_max_epu8(b, _mm256_max_epu8(g, r));
        const auto lo = _mm256_min_epu8(b, _mm256_min_epu8(g, r));
        const auto dark = _mm256_subs_epu8(_mm256_set1_epi8(-20), hi); // 236
        const auto chroma = _mm256_subs_epu8(_mm256_sub_epi8(hi, lo), _mm256_set1_epi8(32));
        const auto core = _mm256_cmpeq_epi8(_mm256_or_si256(dark, chroma), zero);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(mask + x), core);
    }
    return x;
}
}  // namespace rt
