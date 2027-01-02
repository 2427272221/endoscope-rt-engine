#include "lumen_optics.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>

namespace rt {

void LumenOpticsEstimator::reset() noexcept {
    anchor_ = {0.5f, 0.5f};
    tracking_ = false;
}

void LumenOpticsEstimator::build_gain(cv::Size size, float strength) {
    gain_.create(size, CV_16UC1);
    cached_strength_ = strength;
    const double cx = 0.5 * (size.width - 1), cy = 0.5 * (size.height - 1);
    const double scale = 1.0 / std::max(1.0, cx * cx + cy * cy);
    for (int y = 0; y < size.height; ++y) {
        auto* row = gain_.ptr<std::uint16_t>(y);
        for (int x = 0; x < size.width; ++x) {
            const double r2 = ((x - cx) * (x - cx) + (y - cy) * (y - cy)) * scale;
            // Bounded inverse falloff in Q8. Leave headroom near the light.
            const double gain = 1 + strength * (0.84 * std::exp(0.95 * r2) - 1);
            row[x] = static_cast<std::uint16_t>(std::lround(256 * gain));
        }
    }
}

cv::Point2f LumenOpticsEstimator::locate(const cv::Mat& bgr, float& confidence) {
    const cv::Point2f middle{0.5f, 0.5f};
    const double scale = std::min(1.0, 144.0 / std::max(bgr.cols, bgr.rows));
    const cv::Size size(cvRound(bgr.cols * scale), cvRound(bgr.rows * scale));
    if (std::min(size.width, size.height) < 16) return middle;
    cv::resize(bgr, small_, size, 0, 0, cv::INTER_LINEAR);
    cv::cvtColor(small_, gray_, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray_, gray_, {5, 5}, 1.2);
    cv::Scalar mean, deviation;
    cv::meanStdDev(gray_, mean, deviation);
    if (deviation[0] < 5) return middle;
    const double cut = std::clamp(mean[0] - 0.85 * deviation[0], 8.0, 105.0);
    cv::threshold(gray_, mask_, cut, 255, cv::THRESH_BINARY_INV);
    const int count = cv::connectedComponentsWithStats(mask_, labels_, stats_, centers_, 8);
    const int w = size.width, h = size.height;
    int best = 0;
    double best_score = 0;
    for (int i = 1; i < count; ++i) {
        const int* s = stats_.ptr<int>(i);
        const double fraction = static_cast<double>(s[cv::CC_STAT_AREA]) / size.area();
        // Exclude the black endoscope border, narrow creases and isolated noise.
        if (s[0] <= 1 || s[1] <= 1 || s[0] + s[2] >= w - 1 || s[1] + s[3] >= h - 1 ||
            fraction < 0.004 || fraction > 0.4) continue;
        const double compact = static_cast<double>(s[4]) / (s[2] * s[3]);
        const double aspect = static_cast<double>(std::min(s[2], s[3])) / std::max(s[2], s[3]);
        const double score = std::sqrt(fraction) * compact * aspect;
        if (score > best_score) {
            best = i;
            best_score = score;
        }
    }
    if (!best) return middle;

    const double x0 = centers_.at<double>(best, 0), y0 = centers_.at<double>(best, 1);
    const double radius = std::sqrt(stats_.at<int>(best, cv::CC_STAT_AREA) / CV_PI);
    cv::Sobel(gray_, gx_, CV_32F, 1, 0);
    cv::Sobel(gray_, gy_, CV_32F, 0, 1);
    // Fit the intersection of fold normals near the candidate by weighted least squares.
    double xx = 0, xy = 0, yy = 0, bx = 0, by = 0, weight = 0, radial = 0;
    double dark = 0;
    for (int y = 1; y < h - 1; ++y) {
        const auto* dx = gx_.ptr<float>(y);
        const auto* dy = gy_.ptr<float>(y);
        const auto* row = labels_.ptr<int>(y);
        for (int x = 1; x < w - 1; ++x) {
            if (row[x] == best) dark += gray_.at<std::uint8_t>(y, x);
            const double u = x - x0, v = y - y0, d2 = u * u + v * v;
            if (d2 < 0.25 * radius * radius || d2 > 6.25 * radius * radius) continue;
            const double norm = std::sqrt(dx[x] * dx[x] + dy[x] * dy[x]);
            if (norm < 16) continue;
            const double nx = -dy[x] / norm, ny = dx[x] / norm;
            const double miss = nx * u + ny * v;
            const double a = std::min(norm, 200.0);
            weight += a;
            radial += a * (1 - miss * miss / d2);
            xx += a * nx * nx;
            xy += a * nx * ny;
            yy += a * ny * ny;
            bx += a * nx * miss;
            by += a * ny * miss;
        }
    }
    const double det = xx * yy - xy * xy;
    if (weight < 300 || det <= 0.05 * weight * weight) return middle;
    const double ux = (yy * bx - xy * by) / det, uy = (xx * by - xy * bx) / det;
    const double contrast = mean[0] - dark / stats_.at<int>(best, cv::CC_STAT_AREA);
    const double agreement = std::clamp((radial / weight - 0.5) * 2, 0.0, 1.0);
    confidence = static_cast<float>(std::clamp(contrast / 50, 0.0, 1.0) *
        std::min(best_score / 0.08, 1.0) * (0.35 + 0.65 * agreement) *
        std::clamp(1.2 - std::hypot(ux, uy) / radius, 0.0, 1.0));
    return {static_cast<float>(std::clamp((x0 + 0.35 * ux + 0.5) / w, 0.0, 1.0)),
            static_cast<float>(std::clamp((y0 + 0.35 * uy + 0.5) / h, 0.0, 1.0))};
}

LumenOptics LumenOpticsEstimator::process(cv::Mat& bgr, bool enabled, float strength) {
    using Clock = std::chrono::steady_clock;
    LumenOptics result;
    result.strength = std::isfinite(strength) ? std::clamp(strength, 0.0f, 1.0f) : 0;
    if (!enabled || bgr.empty() || bgr.type() != CV_8UC3) {
        reset();
        return result;
    }
    const auto begin = Clock::now();
    result.enabled = true;
    if (gain_.size() != bgr.size()) reset();
    if (gain_.size() != bgr.size() || cached_strength_ != result.strength)
        build_gain(bgr.size(), result.strength);
    // An inverse gain can itself create a dark disc on a flat input.
    cv::resize(bgr, small_, {32, 24}, 0, 0, cv::INTER_LINEAR);
    cv::cvtColor(small_, gray_, cv::COLOR_BGR2GRAY);
    cv::Scalar mean, deviation;
    cv::meanStdDev(gray_, mean, deviation);
    if (result.strength > 0) {
        for (int y = 0; y < bgr.rows; ++y) {
            auto* p = bgr.ptr<std::uint8_t>(y);
            const auto* lut = gain_.ptr<std::uint16_t>(y);
            for (int x = 0; x < bgr.cols; ++x, p += 3) {
                for (int c = 0; c < 3; ++c)
                    p[c] = static_cast<std::uint8_t>(std::min(255, (p[c] * lut[x] + 128) >> 8));
            }
        }
    }
    const auto candidate = deviation[0] >= 5 ? locate(bgr, result.lumen_confidence) : cv::Point2f{};
    if (result.lumen_confidence >= confidence_threshold) {
        anchor_ += (candidate - anchor_) * (tracking_ ? 0.4f : 1.0f);
        tracking_ = true;
    } else {
        const cv::Point2f middle{0.5f, 0.5f};
        anchor_ += (middle - anchor_) * 0.35f;
        if (cv::norm(anchor_ - middle) < 0.002) reset();
    }
    result.lumen_center_x = anchor_.x;
    result.lumen_center_y = anchor_.y;
    result.optics_comp_ms = std::chrono::duration<float, std::milli>(Clock::now() - begin).count();
    return result;
}

} // namespace rt
