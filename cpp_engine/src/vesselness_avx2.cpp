#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>

namespace rt {
// 只处理完整的八像素块。剩余像素由同一行的标量路径完成。
int frangi_avx2(const float* xx, const float* xy, const float* yy, float* shape, float* energy, int n) {
    const auto half = _mm256_set1_ps(.5f);
    int x = 0;
    for (; x + 8 <= n; x += 8) {
        const auto a = _mm256_loadu_ps(xx + x);
        const auto b = _mm256_loadu_ps(xy + x);
        const auto d = _mm256_loadu_ps(yy + x);
        const auto t = _mm256_mul_ps(_mm256_add_ps(a, d), half);
        const auto h = _mm256_mul_ps(_mm256_sub_ps(a, d), half);
        const auto r = _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(h, h), _mm256_mul_ps(b, b)));
        const auto small = _mm256_sub_ps(t, r);
        const auto large = _mm256_add_ps(t, r);
        const auto ratio = _mm256_div_ps(small, _mm256_max_ps(large, _mm256_set1_ps(1.e-6f)));
        const auto norm = _mm256_add_ps(_mm256_mul_ps(small, small), _mm256_mul_ps(large, large));
        const auto dark = _mm256_cmp_ps(t, _mm256_setzero_ps(), _CMP_GT_OQ);
        _mm256_storeu_ps(shape + x, _mm256_and_ps(dark, _mm256_mul_ps(_mm256_set1_ps(-2.f),
                                                                      _mm256_mul_ps(ratio, ratio))));
        _mm256_storeu_ps(energy + x, _mm256_and_ps(dark, _mm256_mul_ps(_mm256_set1_ps(-1.f/128.f), norm)));
    }
    return x;
}
}  // namespace rt
#endif
