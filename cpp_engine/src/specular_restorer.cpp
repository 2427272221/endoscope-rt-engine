#include "specular_restorer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace rt {
int specular_core_avx2(const std::uint8_t*, std::uint8_t*, int) noexcept;

namespace {
using Clock = std::chrono::steady_clock;

bool bright(const cv::Vec3b& p, int minimum, int spread) noexcept {
    const int hi = std::max({p[0], p[1], p[2]});
    return hi >= minimum && hi - std::min({p[0], p[1], p[2]}) <= spread;
}

void patch_luma(std::uint8_t* gray, cv::Mat* half, cv::Size size, cv::Point p, const cv::Vec3b& value) {
    gray[p.y * size.width + p.x] = static_cast<std::uint8_t>(
        (29 * value[0] + 150 * value[1] + 77 * value[2] + 128) >> 8);
    if (!half || p.y / 2 >= half->rows || p.x / 2 >= half->cols) return;
    // 同一 2x2 块最后一次更新时已包含该块的全部修复值。
    const int x = p.x & ~1, y = p.y & ~1;
    const auto* row = gray + y * size.width + x;
    const auto* next = y + 1 < size.height ? row + size.width : row;
    const int dx = x + 1 < size.width ? 1 : 0;
    const int sum = row[0] + row[dx] + next[0] + next[dx];
    half->ptr<std::uint8_t>(p.y / 2)[p.x / 2] = static_cast<std::uint8_t>(
        dx && row != next ? (sum + 2) >> 2 : cvRound(sum * 0.25));
}
}  // namespace

void SpecularRestorer::prepare(cv::Size size) {
    sites_.clear();
    if (mask_.size() != size) {
        mask_.create(size, CV_8U);
        spans_.resize(size.height);
        const double radius = 0.5 * std::min(size.width, size.height);
        const double cx = 0.5 * (size.width - 1);
        for (int y = 0; y < size.height; ++y) {
            const double dy = y - 0.5 * (size.height - 1);
            const double square = radius * radius - dy * dy;
            if (square < 0) { spans_[y] = {0, 0}; continue; }
            const double extent = std::sqrt(square);
            spans_[y] = {cvCeil(cx - extent), cvFloor(cx + extent) + 1};
        }
    }
    mask_.setTo(0);
}

void SpecularRestorer::apply(const cv::Mat& bgr, SpecularFrame& out, bool enabled, bool simd,
                             std::uint8_t* gray, cv::Mat* half) {
    out.stats = {};
    if (!enabled) return;
    const auto start = Clock::now();
    if (bgr.empty() || bgr.type() != CV_8UC3 || bgr.data == out.restored.data)
        throw std::invalid_argument("specular restoration requires an independent BGR8 input");
    prepare(bgr.size());
    const bool vectorize = simd && cv::checkHardwareSupport(CV_CPU_AVX2);
    for (int y = 0; y < bgr.rows; ++y) {
        const auto span = spans_[y];
        const auto* row = bgr.ptr<cv::Vec3b>(y);
        auto* mask = mask_.ptr<std::uint8_t>(y);
        int x = span.start;
        if (vectorize) x += specular_core_avx2(bgr.ptr(y) + 3 * x, mask + x, span.size());
        for (; x < span.end; ++x) mask[x] = bright(row[x], 236, 32) ? 255 : 0;
        for (x = span.start; x < span.end; ++x)
            if (mask[x]) sites_.emplace_back(x, y);
    }
    const std::size_t cores = sites_.size();
    // 过大连片白场缺少可靠参照，避免对整帧插值。只向高亮、低色差的晕圈羽化。
    if (cores > bgr.total() / 3) sites_.clear();
    else for (std::size_t i = 0; i < cores; ++i) {
        const auto p = sites_[i];
        for (int dy = -2; dy <= 2; ++dy) for (int dx = -2; dx <= 2; ++dx) {
            const int d2 = dx * dx + dy * dy;
            if (!d2 || d2 > 4 || !inside(p.x + dx, p.y + dy)) continue;
            const cv::Point q{p.x + dx, p.y + dy};
            auto& m = mask_.at<std::uint8_t>(q);
            const std::uint8_t alpha = d2 == 1 ? 170 : d2 == 2 ? 128 : 85;
            if (m >= alpha || !bright(bgr.at<cv::Vec3b>(q), 198, 70)) continue;
            if (!m) sites_.push_back(q);
            m = alpha;
        }
    }

    static const std::array<cv::Point, 8> rays{{
        {1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {-1, -1}, {1, -1}, {-1, 1}}};
    for (const auto p : sites_) {
        float ysum = 0, cb = 0, cr = 0, weights = 0, chroma_weights = 0;
        int donors = 0;
        for (const auto ray : rays) {
            auto q = p;
            for (int step = 1; step <= 32; ++step) {
                q += ray;
                if (!inside(q.x, q.y)) break;
                if (mask_.at<std::uint8_t>(q)) continue;
                const auto v = bgr.at<cv::Vec3b>(q);
                if (std::max({v[0], v[1], v[2]}) < 24) break;
                if (bright(v, 198, 70)) continue;
                const float w = (ray.x && ray.y ? 0.70710678f : 1.f) / static_cast<float>(step);
                const float luma = (29 * v[0] + 150 * v[1] + 77 * v[2]) / 256.f;
                ysum += w * luma;
                weights += w;
                // 色差采用更局部的权重。所有样本取自原图，避免遍历次序影响结果。
                cb += w * w * (v[0] - luma);
                cr += w * w * (v[2] - luma);
                chroma_weights += w * w;
                ++donors;
                break;
            }
        }
        if (donors < 3) continue;
        const float y = ysum / weights;
        cb /= chroma_weights;
        cr /= chroma_weights;
        const float alpha = mask_.at<std::uint8_t>(p) / 255.f;
        const cv::Vec3f estimate(y + cb, y - (29 * cb + 77 * cr) / 150.f, y + cr);
        const auto original = bgr.at<cv::Vec3b>(p);
        cv::Vec3b result;
        for (int c = 0; c < 3; ++c)
            result[c] = cv::saturate_cast<std::uint8_t>(original[c] + alpha * (estimate[c] - original[c]));
        if (result == original) continue;
        if (out.stats.pixels == 0) bgr.copyTo(out.restored);
        out.restored.at<cv::Vec3b>(p) = result;
        ++out.stats.pixels;
        if (gray) patch_luma(gray, half, bgr.size(), p, result);
    }
    out.stats.active = true;
    out.stats.ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
}  // namespace rt
