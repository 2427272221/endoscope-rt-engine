#include "boundary_uncertainty.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <numbers>

namespace rt {
namespace {
using Point = cv::Point2d;
using Color = cv::Vec3d;

Color sample(const cv::Mat& image, Point p) {
    const int x = static_cast<int>(p.x), y = static_cast<int>(p.y);
    const double a = p.x - x, b = p.y - y;
    const auto* row = image.ptr<cv::Vec3b>(y) + x;
    const auto* next = image.ptr<cv::Vec3b>(y + 1) + x;
    return (Color(row[0]) * (1 - a) + Color(row[1]) * a) * (1 - b)
         + (Color(next[0]) * (1 - a) + Color(next[1]) * a) * b;
}

double contrast(Color d) {
    const double y = d.dot(Color(.114, .587, .299));
    return std::abs(y) + .35 * (std::abs(d[0] - y) + std::abs(d[2] - y));
}

double glare(Color c) {
    const auto [lo, hi] = std::minmax({c[0], c[1], c[2]});
    return std::clamp((hi - 202.) / 40., 0., 1.) * std::clamp(1. - (hi - lo) / 55., 0., 1.);
}
} // namespace

int BoundaryUncertaintyEstimator::tier(double d, double u) noexcept {
    if (!std::isfinite(d) || !std::isfinite(u) || d <= 0 || u < 0) return 0;
    // Intervals entirely in one bin are unambiguous. At a crossing, classify the
    // central estimate and expose both endpoints to the reader via d +/- u.
    if (d + u < 5) return 1;
    if (d - u >= 10) return 3;
    if (d - u >= 5 && d + u < 10) return 2;
    return d < 5 ? 1 : d < 10 ? 2 : 3;
}

BoundaryStats BoundaryUncertaintyEstimator::measure(const cv::Mat& bgr, const RtRefinement& mask,
                                                      const PhysicalMorphology& morphology) {
    const int n = mask.contour_count;
    if (bgr.empty() || bgr.type() != CV_8UC3 || n < 3 || n > RT_MAX_CONTOUR_POINTS) return {};
    std::array<Point, RT_MAX_CONTOUR_POINTS> points{};
    for (int i = 0; i < n; ++i) {
        const double x = mask.contour_x[i], y = mask.contour_y[i];
        if (!(x >= 0 && x <= 1 && y >= 0 && y <= 1)) return {};
        points[i] = {x * bgr.cols, y * bgr.rows};
    }
    double twice_area = 0, length = 0, valid = 0, total = 0;
    for (int i = 0; i < n; ++i) {
        const Point p = points[i], q = points[(i + 1) % n];
        twice_area += p.cross(q);
        const Point edge = q - p;
        const double span = std::hypot(edge.x, edge.y);
        if (span < .5) continue;
        length += span;
        const Point normal(-edge.y / span, edge.x / span);
        const int steps = std::clamp(cvCeil(span / 5), 1, 8);
        for (int j = 0; j < steps; ++j) {
            const Point mid = p + edge * ((j + .5) / steps);
            if (mid.x < 4 || mid.y < 4 || mid.x >= bgr.cols - 5 || mid.y >= bgr.rows - 5) continue;
            const auto a = sample(bgr, mid - normal), b = sample(bgr, mid + normal);
            const auto c = sample(bgr, mid - normal * 4.), d = sample(bgr, mid + normal * 4.);
            const double near_edge = contrast(b - a), far_edge = contrast(d - c);
            // A blurred transition spreads the same color change across a wider band.
            const double strength = std::min(1., far_edge / 52.);
            const double focus = std::min(1., near_edge / std::max(12., far_edge));
            const double residual = std::max({glare(a), glare(b), glare(c), glare(d)});
            const double confidence = (.55 * strength + .45 * focus) * (1. - .85 * residual);
            total += (1. - confidence) * (span / steps);
            valid += span / steps;
        }
    }
    if (std::abs(twice_area) < 8 || valid < 6 || valid < length * .5) return {};
    BoundaryStats s;
    s.boundary_uncertainty_score = static_cast<float>(std::clamp(total / valid, 0., 1.));
    const double diameter = morphology.lesion_diameter_mm;
    if (morphology.calibrated && diameter > 0 && std::isfinite(diameter)) {
        const double pixels = std::sqrt(2 * std::abs(twice_area) / std::numbers::pi);
        const double half = (.5 + 3.5 * s.boundary_uncertainty_score) * diameter / pixels;
        if (half > 0 && half <= std::numeric_limits<float>::max()) {
            s.contour_uncertainty_mm = static_cast<float>(half);
            s.size_risk_tier = tier(diameter, half);
        }
    }
    return s;
}

BoundaryStats BoundaryUncertaintyEstimator::update(const cv::Mat& bgr, const TrackerFrame& frame,
        const RtRefinement& mask, const PhysicalMorphology& morphology, const InstrumentStats& tool) {
    using Clock = std::chrono::steady_clock;
    const auto begin = Clock::now();
    if (track_id_ != frame.primary_track_id || frame.primary_track_id <= 0) {
        reset();
        track_id_ = frame.primary_track_id;
    }
    BoundaryStats result;
    if (track_id_ > 0 && tool.tool_interaction_active) {
        result = stable_;
    } else if (track_id_ > 0 && frame.primary_track_measured && mask.mask_track_id == track_id_) {
        result = measure(bgr, mask, morphology);
        if (!frame.primary_low_conf && result.boundary_uncertainty_score >= 0) stable_ = result;
    }
    result.boundary_estimator_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
    return result;
}

} // namespace rt
