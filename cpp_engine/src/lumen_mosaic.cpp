#include "lumen_mosaic.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <numbers>

namespace rt {
namespace {
constexpr int sectors = LumenStats::sectors;
constexpr double sector_angle = 2 * std::numbers::pi / sectors;
constexpr auto full_ring = (std::uint64_t{1} << sectors) - 1;

int luma(const cv::Vec3b& p) noexcept {
    return (29 * p[0] + 150 * p[1] + 77 * p[2]) >> 8;
}

bool exposed(const cv::Vec3b& p, int y) noexcept {
    return y >= 28 && y < 232 && std::min({p[0], p[1], p[2]}) < 215;
}

// Mt is evaluated on the circular wall samples only. Reject a sector if its
// support comes from clipped pixels or just a single edge against black padding.
std::uint64_t exposure_mask(const cv::Mat& bgr, cv::Rect2f fov) {
    constexpr int rays = 6, radii = 12;
    static const auto directions = [] {
        std::array<cv::Point2d, sectors * rays> values{};
        for (int i = 0; i < sectors * rays; ++i) {
            const double a = (i + .5) * sector_angle / rays;
            values[i] = {std::cos(a), std::sin(a)};
        }
        return values;
    }();
    const double radius = .5 * std::min(fov.width, fov.height);
    if (!(radius >= 8)) return 0;
    const cv::Point2d center(fov.x + .5 * fov.width, fov.y + .5 * fov.height);
    std::uint64_t ring = 0;
    for (int s = 0; s < sectors; ++s) {
        int valid = 0, textured = 0;
        for (int j = 0; j < rays; ++j) {
            const auto& dir = directions[s * rays + j];
            for (int r = 0; r < radii; ++r) {
                const auto p = center + dir * (radius * (.34 + .055 * r));
                const int x = cvFloor(p.x), y = cvFloor(p.y);
                if (x < 1 || x >= bgr.cols - 1 || y < 1 || y >= bgr.rows - 1) continue;
                const auto* row = bgr.ptr<cv::Vec3b>(y);
                const int v = luma(row[x]);
                if (!exposed(row[x], v)) continue;
                ++valid;
                const int lap = 4 * v - luma(row[x - 1]) - luma(row[x + 1])
                                  - luma(bgr.ptr<cv::Vec3b>(y - 1)[x]) - luma(bgr.ptr<cv::Vec3b>(y + 1)[x]);
                textured += std::abs(lap) >= 6;
            }
        }
        if (valid * 5 >= rays * radii * 4 && textured * 8 >= valid) ring |= std::uint64_t{1} << s;
    }
    return ring;
}

struct Region {
    int n = 0;
    double brightness = 0, red = 0, blue = 0;
    void add(const cv::Vec3b& p, int y) {
        ++n;
        brightness += y;
        const double total = p[0] + p[1] + p[2];
        red += p[2] / total;
        blue += p[0] / total;
    }
};
} // namespace

ResearchPhenotype ResearchPhenotyper::grade(const cv::Mat& bgr, const TrackerFrame& frame,
                                            const RtRefinement& mask, const VesselnessStats& vessels,
                                            const InstrumentStats& tool) {
    if (track_id_ != frame.primary_track_id) {
        track_id_ = frame.primary_track_id;
        stable_ = {};
    }
    if (track_id_ <= 0) return {};
    if (tool.tool_interaction_active) return stable_;
    const int n = mask.contour_count;
    if (!frame.primary_track_measured || frame.primary_low_conf || mask.mask_track_id != track_id_ ||
        n < 3 || n > RT_MAX_CONTOUR_POINTS || bgr.empty() || bgr.type() != CV_8UC3 || !vessels.valid()) return {};
    std::array<cv::Point, RT_MAX_CONTOUR_POINTS> points{};
    for (int i = 0; i < n; ++i) {
        const double x = mask.contour_x[i], y = mask.contour_y[i];
        if (!(x >= 0 && x <= 1 && y >= 0 && y <= 1)) return {};
        points[i] = {std::min(cvRound(x * bgr.cols), bgr.cols - 1),
                     std::min(cvRound(y * bgr.rows), bgr.rows - 1)};
    }
    const cv::Mat contour(n, 1, CV_32SC2, points.data());
    if (cv::contourArea(contour) < 16) return {};
    const auto box = cv::boundingRect(contour);
    const int pad = std::clamp(std::min(box.width, box.height) / 8, 2, 10);
    const cv::Rect crop = (box + cv::Size(2 * pad, 2 * pad) - cv::Point(pad, pad)) & cv::Rect({}, bgr.size());
    polygon_.create(crop.size(), CV_8U);
    polygon_.setTo(0);
    const auto* pts = points.data();
    cv::fillPoly(polygon_, &pts, &n, 1, cv::Scalar(255), cv::LINE_8, 0, -crop.tl());
    cv::dilate(polygon_, outer_, {}, {-1, -1}, pad);
    Region lesion, rim;
    int inside = 0, outside = 0, gradients = 0;
    double gradient_sum = 0;
    for (int y = 0; y < crop.height; ++y) {
        const auto* row = bgr.ptr<cv::Vec3b>(crop.y + y) + crop.x;
        const auto* inner = polygon_.ptr<uchar>(y);
        const auto* outer = outer_.ptr<uchar>(y);
        for (int x = 0; x < crop.width; ++x) {
            if (!outer[x]) continue;
            ++(inner[x] ? inside : outside);
            const int v = luma(row[x]);
            if (!exposed(row[x], v)) continue;
            (inner[x] ? lesion : rim).add(row[x], v);
            if (inner[x] && x && y && x + 1 < crop.width && y + 1 < crop.height) {
                const int dx = luma(row[x + 1]) - luma(row[x - 1]);
                const int dy = luma(bgr.ptr<cv::Vec3b>(crop.y + y + 1)[crop.x + x])
                             - luma(bgr.ptr<cv::Vec3b>(crop.y + y - 1)[crop.x + x]);
                gradient_sum += std::min(64, std::abs(dx) + std::abs(dy));
                ++gradients;
            }
        }
    }
    if (std::min(lesion.n, rim.n) < 12 || lesion.n * 2 < inside || rim.n * 2 < outside) return {};
    // Across-contour luma step and normalized chromaticity difference. Research
    // proxies only: no metric height, histology or diagnostic interpretation.
    const double contrast = std::abs(lesion.brightness / lesion.n - rim.brightness / rim.n)
                          + .5 * gradient_sum / std::max(1, gradients);
    const double chroma = std::hypot(lesion.red / lesion.n - rim.red / rim.n,
                                     lesion.blue / lesion.n - rim.blue / rim.n);
    const double score = vessels.vascular_density_index + std::min(.30, 2 * chroma);
    stable_ = {contrast >= 24 ? 1 : 2, score < .15 ? 1 : score < .45 ? 2 : 3};
    return stable_;
}

LumenStats LumenMosaicMapper::observe(const cv::Mat& bgr, const TrackerFrame& frame, const SweepStats& sweep,
                                      const WorkflowStats& workflow, const RtRefinement& mask,
                                      const VesselnessStats& vessels, const InstrumentStats& tool,
                                      bool bypass, bool mt_enabled) {
    if (frame.frame_index <= last_frame_) return stats_;
    last_frame_ = frame.frame_index;
    using Clock = std::chrono::steady_clock;
    const auto begin = Clock::now();
    stats_.lumen_mt_enabled = mt_enabled;
    const double z = sweep.sweep_depth_mm, arc = sweep.sweep_arc_length_px;
    if (!bypass && !bgr.empty() && bgr.type() == CV_8UC3 &&
        std::isfinite(z) && z >= 0 && std::isfinite(arc) && arc >= 0) {
        if (frame.coherent_flow && std::isfinite(frame.cam_dtheta))
            roll_ = std::remainder(roll_ + frame.cam_dtheta, 2 * std::numbers::pi);
        const cv::Rect2f bounds(0, 0, static_cast<float>(bgr.cols), static_cast<float>(bgr.rows));
        const auto fov = frame.fov_rect.empty() ? bounds : frame.fov_rect & bounds;
        const bool wash = workflow.phase == WorkflowPhase::MUCOSAL_WASH || frame.glare_ratio >= .18f;
        const auto ring = !mt_enabled ? full_ring : wash ? 0 : exposure_mask(bgr, fov);
        const double step = .05 * std::min(fov.width, fov.height);
        if (step > 0 && std::popcount(ring) >= 4 && (!stats_.lumen_keyframes_count ||
            arc - last_arc_ >= step || std::abs(z - last_depth_) >= depth_step)) {
            // Undo camera roll. The terminal layer contains the far tail.
            const int shift = (sectors - cvRound(roll_ / sector_angle)) % sectors;
            const auto world = ((ring << shift) | (ring >> (sectors - shift))) & full_ring;
            auto& layer = stats_.lumen_grid[static_cast<int>(std::min(z / depth_step, LumenStats::layers - 1.0))];
            covered_ += std::popcount(world & ~layer);
            layer |= world;
            stats_.lumen_coverage_pct = 100.f * covered_ / (sectors * LumenStats::layers);
            ++stats_.lumen_keyframes_count;
            last_arc_ = arc;
            last_depth_ = z;
        }
    }
    stats_.lumen_mosaic_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count());
    if (bypass) phenotyper_ = {};
    stats_.phenotype = bypass ? ResearchPhenotype{} : phenotyper_.grade(bgr, frame, mask, vessels, tool);
    return stats_;
}

} // namespace rt
