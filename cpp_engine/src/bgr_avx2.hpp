#pragma once

#include <cstdint>
#include <immintrin.h>

namespace rt {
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

}  // namespace rt
