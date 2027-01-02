#include "instrument_guard.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace rt {

std::optional<cv::Point2d> project_mm(cv::Point2d pixel, const CameraIntrinsics& camera) {
    if (!camera.enabled()) return {};
    const double dx = (pixel.x - camera.cx) / camera.fx;
    const double dy = (pixel.y - camera.cy) / camera.fy;
    const double rd = std::hypot(dx, dy);
    double r = rd;
    for (int iteration = 0; iteration < 12; ++iteration) {
        const double r2 = r * r;
        const double derivative = 1 + r2 * (3 * camera.k1 + 5 * camera.k2 * r2);
        if (!(derivative > 0)) return {};
        const double error = r * (1 + r2 * (camera.k1 + camera.k2 * r2)) - rd;
        if (std::abs(error) < 1e-10) break;
        if (iteration == 11) return {};
        r -= error / derivative;
        if (!(r >= 0)) return {};
    }
    const double scale = camera.nominal_working_distance_mm * (rd > 0 ? r / rd : 1);
    if (!std::isfinite(dx * scale) || !std::isfinite(dy * scale)) return {};
    return cv::Point2d(dx * scale, dy * scale);
}

namespace {
using Clock = std::chrono::steady_clock;
std::uint64_t elapsed(Clock::time_point start) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
}

double nearest_boundary(InstrumentStats& tool, const RtRefinement& mask, cv::Size size,
                        const CameraIntrinsics& camera) {
    const int n = mask.contour_count;
    if (n < 3 || n > RT_MAX_CONTOUR_POINTS) return -1;
    const auto project = [&](double x, double y) {
        return project_mm({x * size.width, y * size.height}, camera);
    };
    const auto tip = project(tool.tool_tip_x, tool.tool_tip_y);
    if (!tip) return -1;
    cv::Point2d first, prev, closest;
    double best = std::numeric_limits<double>::infinity(), twice_area = 0;
    // Include the closing edge. A point inside still has a distance to the boundary.
    for (int i = 0; i <= n; ++i) {
        cv::Point2d p = first;
        if (i < n) {
            const double x = mask.contour_x[i], y = mask.contour_y[i];
            if (!(x >= 0 && x <= 1 && y >= 0 && y <= 1)) return -1;
            const auto point = project(x, y);
            if (!point) return -1;
            p = *point;
        }
        if (!i) first = p;
        else {
            const auto edge = p - prev;
            const double len2 = edge.dot(edge);
            twice_area += prev.cross(p);
            if (len2 > 0) {
                const auto offset = *tip - prev;
                const auto delta = offset - edge * std::clamp(offset.dot(edge) / len2, 0., 1.);
                if (delta.dot(delta) < best) {
                    best = delta.dot(delta);
                    closest = *tip - delta;
                }
            }
        }
        prev = p;
    }
    if (!(std::abs(twice_area) > 1e-10 && std::isfinite(best))) return -1;
    const auto ray = closest * (1. / camera.nominal_working_distance_mm);
    const double r2 = ray.dot(ray), radial = 1 + r2 * (camera.k1 + camera.k2 * r2);
    tool.tool_boundary_x = (camera.cx + ray.x * radial * camera.fx) / size.width;
    tool.tool_boundary_y = (camera.cy + ray.y * radial * camera.fy) / size.height;
    return std::sqrt(best);
}

bool intersects(const InstrumentAxis& axis, const BBox& b) {
    const float w = b.x2 - b.x1, h = b.y2 - b.y1;
    if (!(w > 0 && h > 0)) return false;
    const float pad = std::max(2.f, axis.half_width);
    const float dx = std::max({0.f, b.x1 - axis.tip.x, axis.tip.x - b.x2});
    const float dy = std::max({0.f, b.y1 - axis.tip.y, axis.tip.y - b.y2});
    // Test the actual shaft, not the empty corners of its axis-aligned box.
    cv::Point a = axis.entry, z = axis.tip;
    return std::hypot(dx, dy) <= pad + .1f * std::min(w, h) ||
        cv::clipLine(cv::Rect(cv::Point(cvFloor(b.x1 - pad), cvFloor(b.y1 - pad)),
                              cv::Point(cvCeil(b.x2 + pad) + 1, cvCeil(b.y2 + pad) + 1)), a, z);
}
} // namespace

void InstrumentGuard::reset() noexcept {
    track_id_ = 0;
    last_clear_box_.reset();
    baseline_ = {};
    vdi_ = -1;
}

std::optional<InstrumentAxis> InstrumentGuard::locate(const cv::Mat& bgr, cv::Rect2f fov) {
    if (head_) return head_->infer(bgr, fov);
    const cv::Point2f center(fov.x + .5f * fov.width, fov.y + .5f * fov.height);
    const float radius = .5f * std::min(fov.width, fov.height);
    if (radius < 16) return {};
    core_.create(bgr.size(), CV_8U);
    // Scan only chords of the optical field. Exclude coloured tissue and the black rim.
    for (int y = 0; y < bgr.rows; ++y) {
        const auto* src = bgr.ptr<cv::Vec3b>(y);
        auto* dst = core_.ptr<uchar>(y);
        std::fill_n(dst, bgr.cols, uchar{0});
        const float dy = y - center.y, span2 = radius * radius - dy * dy;
        if (span2 <= 0) continue;
        const float span = std::sqrt(span2);
        const int end = std::min(bgr.cols, cvFloor(center.x + span) + 1);
        for (int x = std::max(0, cvCeil(center.x - span)); x < end; ++x) {
            const auto& p = src[x];
            if (p[0] < 178 || p[1] < 178 || p[2] < 178) continue;
            const int lo = std::min(p[0], std::min(p[1], p[2]));
            if (std::max(p[0], std::max(p[1], p[2])) - lo <= 32) dst[x] = 255;
        }
    }
    cv::morphologyEx(core_, closed_, cv::MORPH_CLOSE, {});
    cv::findContours(closed_, contours_, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    std::optional<InstrumentAxis> best;
    float longest = std::max(14.f, .19f * radius);
    for (const auto& points : contours_) {
        const auto box = cv::boundingRect(points);
        if (box.width + box.height < longest) continue;
        const auto rect = cv::minAreaRect(points);
        const float length = std::max(rect.size.width, rect.size.height);
        const float width = std::min(rect.size.width, rect.size.height) + 1;
        if (length < longest || width > radius * .13f || length < 5.f * width) continue;
        // A thin curved mucosal reflection can span the rim yet leave most of its
        // oriented rectangle empty. Allow rasterized one-pixel lines with zero area.
        if (width > 4 && cv::contourArea(points) < .35 * length * (width - 1)) continue;
        cv::Point2f corners[4];
        rect.points(corners);
        const auto half = .5f * (rect.size.height > rect.size.width ?
            corners[1] - corners[0] : corners[2] - corners[1]);
        auto root = rect.center + half, tip = rect.center - half;
        if (cv::norm(root - center) < cv::norm(tip - center)) std::swap(root, tip);
        if (cv::norm(root - center) < radius * .92 || cv::norm(tip - center) > radius * .83) continue;
        // The original highlight must follow the same axis over most of its length.
        const auto normal = cv::Point2f(-half.y, half.x) * (2.f / length);
        int lit = 0, bright = 0;
        for (int i = 0; i < 24; ++i) {
            const auto p = root + (tip - root) * ((i + .5f) / 24);
            int peak = 0;
            for (int j = -cvCeil(width * .35f); j <= cvCeil(width * .35f); ++j) {
                const cv::Point q = p + normal * static_cast<float>(j);
                if (static_cast<unsigned>(q.x) < static_cast<unsigned>(bgr.cols) &&
                    static_cast<unsigned>(q.y) < static_cast<unsigned>(bgr.rows) && core_.at<uchar>(q))
                    peak = std::max(peak, static_cast<int>(bgr.at<cv::Vec3b>(q)[1]));
            }
            lit += peak > 0;
            bright += peak >= 207;
        }
        if (lit < 21 || bright < 15) continue;
        best = InstrumentAxis{root, tip, .5f * width};
        longest = length;
    }
    return best;
}

InstrumentStats InstrumentGuard::detect(const cv::Mat& bgr, const TrackerFrame& frame) {
    const auto start = Clock::now();
    InstrumentStats tool;
    if (frame.primary_track_id != track_id_) {
        reset();
        track_id_ = frame.primary_track_id;
    }
    if (bgr.empty() || bgr.type() != CV_8UC3) return tool;
    const cv::Rect2f bounds(0, 0, static_cast<float>(bgr.cols), static_cast<float>(bgr.rows));
    const auto fov = frame.fov_rect.empty() ? bounds : frame.fov_rect & bounds;
    const auto axis = locate(bgr, fov);
    if (axis && bounds.contains(axis->tip) && std::isfinite(axis->half_width) && axis->half_width >= 0) {
        tool.tool_present = true;
        tool.tool_tip_x = axis->tip.x / bgr.cols;
        tool.tool_tip_y = axis->tip.y / bgr.rows;
    }
    for (const auto& t : frame.tracks) {
        if (track_id_ <= 0 || t.id != track_id_ || t.state == TrackState::Tentative) continue;
        const auto& b = t.box;
        if (tool.tool_present) {
            tool.tool_interaction_active = intersects(*axis, b);
            // A cut through the lesion can shrink the measured box to one side of the shaft.
            if (!tool.tool_interaction_active && last_clear_box_) {
                const auto& prev = *last_clear_box_;
                if (b.x1 < prev.x2 && b.x2 > prev.x1 && b.y1 < prev.y2 && b.y2 > prev.y1)
                    tool.tool_interaction_active = intersects(*axis, prev);
            }
        }
        if (!tool.tool_interaction_active && t.observed) last_clear_box_ = b;
        break;
    }
    tool.instrument_guard_ns = elapsed(start);
    return tool;
}

void InstrumentGuard::apply(InstrumentStats& tool, const TrackerFrame& frame, const RtRefinement& mask,
                            cv::Size size, const CameraIntrinsics& camera,
                            PhysicalMorphology& morphology, VesselnessStats& vessels) {
    const auto start = Clock::now();
    if (track_id_ != frame.primary_track_id || track_id_ <= 0) {
        reset();
        track_id_ = frame.primary_track_id;
    }
    tool.tool_lesion_distance_mm = tool.tool_boundary_x = tool.tool_boundary_y = -1;
    const bool paired = track_id_ > 0 && frame.primary_track_measured && mask.mask_track_id == track_id_;
    if (paired && tool.tool_present && camera.enabled())
        tool.tool_lesion_distance_mm = nearest_boundary(tool, mask, size, camera);
    if (tool.tool_interaction_active) {
        morphology = baseline_;
        vessels.vascular_density_index = vdi_;
    } else if (paired && !frame.primary_low_conf) {
        if (morphology.calibrated) baseline_ = morphology;
        if (vessels.valid()) vdi_ = vessels.vascular_density_index;
    }
    tool.instrument_guard_ns += elapsed(start);
}

} // namespace rt
