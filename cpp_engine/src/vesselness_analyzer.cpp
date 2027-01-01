#include "vesselness_analyzer.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>

namespace rt {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
int frangi_avx2(const float* xx, const float* xy, const float* yy, float* shape, float* energy, int n);
#endif

namespace {
using Clock = std::chrono::steady_clock;
constexpr float kThreshold = 0.20f;

struct Derivatives {
    cv::Mat g, d, dd;
    explicit Derivatives(int sigma) {
        const int r = 3 * sigma;
        g = cv::getGaussianKernel(2 * r + 1, sigma, CV_32F);
        d.create(g.size(), CV_32F);
        dd.create(g.size(), CV_32F);
        for (int i = 0; i < g.rows; ++i) {
            const float x = static_cast<float>(i - r) / static_cast<float>(sigma);
            // 每阶乘以 sigma，避免细尺度因导数绝对值偏大而主导响应。
            d.at<float>(i) = -x * g.at<float>(i);
            dd.at<float>(i) = (x * x - 1.f) * g.at<float>(i);
        }
        dd -= cv::sum(dd)[0] * g;  // 截断核的直流响应归零。
    }
};

void exponents(const cv::Mat& xx, const cv::Mat& xy, const cv::Mat& yy,
               cv::Mat& shape, cv::Mat& energy, bool simd) {
    shape.create(xx.size(), CV_32F);
    energy.create(xx.size(), CV_32F);
    for (int y = 0; y < xx.rows; ++y) {
        const auto* a = xx.ptr<float>(y);
        const auto* b = xy.ptr<float>(y);
        const auto* d = yy.ptr<float>(y);
        auto* s = shape.ptr<float>(y);
        auto* e = energy.ptr<float>(y);
        int x = 0;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        if (simd) x = frangi_avx2(a, b, d, s, e, xx.cols);
#else
        (void)simd;
#endif
        for (; x < xx.cols; ++x) {
            const float t = (a[x] + d[x]) * .5f, h = (a[x] - d[x]) * .5f;
            const float r = std::sqrt(h * h + b[x] * b[x]);
            // 暗脊要求绝对值较大的特征值为正，故仅保留正迹。
            const float small = t - r, large = t + r;
            const float ratio = small / std::max(large, 1.e-6f);
            s[x] = t > 0 ? -2.f * ratio * ratio : 0.f;
            e[x] = t > 0 ? -(small * small + large * large) / 128.f : 0.f;
        }
    }
}
}  // namespace

VesselnessStats VesselnessAnalyzer::analyze_roi(const cv::Mat& roi, const cv::Mat& mask, bool simd) {
    const auto begin = Clock::now();
    if (roi.empty() || (roi.type() != CV_8UC3 && roi.type() != CV_8UC1) ||
        (!mask.empty() && (mask.type() != CV_8U || mask.size() != roi.size()))) {
        response_.release();
        return {};
    }
    const int pixels = mask.empty() ? roi.rows * roi.cols : cv::countNonZero(mask);
    if (!pixels) {
        response_.release();
        return {};
    }
    cv::extractChannel(roi, green_, roi.channels() == 3 ? 1 : 0);
    response_.create(roi.size(), CV_32F);
    response_.setTo(0);
    static const std::array kernels{Derivatives(1), Derivatives(2), Derivatives(3)};
    const bool vectorize = simd && cv::checkHardwareSupport(CV_CPU_AVX2);
    for (const auto& k : kernels) {
        const auto filter = [&](cv::Mat& out, const cv::Mat& x, const cv::Mat& y) {
            cv::sepFilter2D(green_, out, CV_32F, x, y, {-1, -1}, 0, cv::BORDER_REFLECT_101 | cv::BORDER_ISOLATED);
        };
        filter(xx_, k.dd, k.g);
        filter(xy_, k.d, k.d);
        filter(yy_, k.g, k.dd);
        exponents(xx_, xy_, yy_, shape_, energy_, vectorize);
        // Frangi: beta=0.5，c=8 个灰度级。先滤波再套掩膜，避免引入虚假的轮廓边。
        cv::exp(shape_, shape_);
        cv::exp(energy_, energy_);
        cv::subtract(cv::Scalar::all(1), energy_, energy_);
        cv::multiply(shape_, energy_, shape_);
        cv::max(response_, shape_, response_);
    }
    if (!mask.empty()) response_.setTo(0, mask == 0);
    cv::compare(response_, kThreshold, strong_, cv::CMP_GE);
    const double vdi = static_cast<double>(cv::countNonZero(strong_)) / pixels;
    return {vdi, std::chrono::duration<double, std::milli>(Clock::now() - begin).count()};
}

VesselnessStats VesselnessAnalyzer::analyze(const cv::Mat& bgr, const RtRefinement& contour, bool simd) {
    const auto begin = Clock::now();
    const int n = contour.contour_count;
    if (bgr.empty() || n < 3 || n > RT_MAX_CONTOUR_POINTS) return analyze_roi({});
    std::array<cv::Point, RT_MAX_CONTOUR_POINTS> points{};
    for (int i = 0; i < n; ++i) {
        const double x = contour.contour_x[i], y = contour.contour_y[i];
        if (!(x >= 0 && x <= 1 && y >= 0 && y <= 1)) return analyze_roi({});
        points[i] = {std::min(cvRound(x * bgr.cols), bgr.cols - 1),
                     std::min(cvRound(y * bgr.rows), bgr.rows - 1)};
    }
    const cv::Mat polygon(n, 1, CV_32SC2, points.data());
    if (cv::contourArea(polygon) < 1) return analyze_roi({});
    const cv::Rect box = cv::boundingRect(polygon);
    // 留出最宽卷积核的半径，画幅边缘由反射边界补齐。
    const cv::Rect crop = (box + cv::Size(18, 18) - cv::Point(9, 9)) & cv::Rect({}, bgr.size());
    mask_.create(crop.size(), CV_8U);
    mask_.setTo(0);
    const auto* pts = points.data();
    cv::fillPoly(mask_, &pts, &n, 1, cv::Scalar::all(255), cv::LINE_8, 0, -crop.tl());
    auto result = analyze_roi(bgr(crop), mask_, simd);
    if (result.valid()) result.frangi_roi_ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    return result;
}
}  // namespace rt
