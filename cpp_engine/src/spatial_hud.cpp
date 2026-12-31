#include "spatial_hud.hpp"

#include "optical_flow_tracker.hpp"
#include "quality_scorer.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numbers>
#include <numeric>

namespace rt {
namespace {

bool is_coasting(const RtTrackInfo& track) {
    return track.state == static_cast<int>(TrackState::CoastingPredicted);
}

bool active_track(const RtTrackInfo& track) {
    return track.id > 0 && (track.state == static_cast<int>(TrackState::Confirmed) || is_coasting(track)) &&
           std::isfinite(track.x1) && std::isfinite(track.y1) &&
           std::isfinite(track.x2) && std::isfinite(track.y2) &&
           track.x1 <= track.x2 && track.y1 <= track.y2;
}

double fraction(double percent) {
    return std::isfinite(percent) ? std::clamp(percent * 0.01, 0.0, 1.0) : 0.0;
}

void blend(cv::Vec3b& pixel, const cv::Vec3b& color, int alpha) {
    for (int c = 0; c < 3; ++c)
        pixel[c] = static_cast<unsigned char>((pixel[c] * (255 - alpha) + color[c] * alpha + 127) / 255);
}

// Clip before rasterizing, then share the stroke opacity between neighbouring
// pixels along its minor axis. Aging thus fades into the source, not to black.
void stroke(cv::Mat& image, cv::Point2d start, cv::Point2d end, const cv::Vec3b& color, double opacity) {
    constexpr int unit = 256;
    const auto fixed = [](double x) {
        constexpr double limit = 0x1p48;
        return static_cast<std::int64_t>(std::llround(std::clamp(x * unit, -limit, limit)));
    };
    cv::Point2l a(fixed(start.x), fixed(start.y)), b(fixed(end.x), fixed(end.y));
    const cv::Size2l bounds(std::int64_t(image.cols - 1) * unit + 1,
                            std::int64_t(image.rows - 1) * unit + 1);
    if (!cv::clipLine(bounds, a, b)) return;
    const bool steep = std::abs(b.y - a.y) > std::abs(b.x - a.x);
    if (steep) {
        std::swap(a.x, a.y);
        std::swap(b.x, b.y);
    }
    if (a.x > b.x) std::swap(a, b);
    if (a.x == b.x) return;
    const double first = static_cast<double>(a.x) / unit, last = static_cast<double>(b.x) / unit;
    const double slope = static_cast<double>(b.y - a.y) / static_cast<double>(b.x - a.x);
    const double base = static_cast<double>(a.y) / unit;
    const int minor_extent = steep ? image.cols : image.rows;
    for (int x = cvRound(first), finish = cvRound(last); x <= finish; ++x) {
        const double span = std::min(last, x + 0.5) - std::max(first, x - 0.5);
        const double y = std::clamp(base + (x - first) * slope, 0.0, double(minor_extent - 1));
        const int row = static_cast<int>(y);
        const double mix = y - row;
        const double alpha = 255 * opacity * span;
        auto& pixel = steep ? image.ptr<cv::Vec3b>(x)[row] : image.ptr<cv::Vec3b>(row)[x];
        blend(pixel, color, cvRound(alpha * (1 - mix)));
        if (mix > 0) {
            auto& neighbour = steep ? image.ptr<cv::Vec3b>(x)[row + 1] : image.ptr<cv::Vec3b>(row + 1)[x];
            blend(neighbour, color, cvRound(alpha * mix));
        }
    }
}

void velocity_arrow(cv::Mat& image, cv::Point2d previous, cv::Point2d current,
                    const cv::Vec3b& color, double opacity) {
    const auto delta = current - previous;
    const double speed = std::hypot(delta.x, delta.y);
    if (speed < 1) return;
    const auto direction = delta * (1 / speed);
    const double length = std::min(3 * speed, 28.0);
    const auto tip = current + direction * length;
    const double head = std::min(length * 0.45, 7.0);
    const auto shoulder = tip - direction * head;
    const auto normal = cv::Point2d(-direction.y, direction.x) * (0.65 * head);
    stroke(image, current, tip, color, opacity);
    stroke(image, tip, shoulder + normal, color, opacity);
    stroke(image, tip, shoulder - normal, color, opacity);
}

cv::Rect radar_panel(cv::Size size) {
    constexpr int max_side = 96, min_side = 54;
    // Prefer the lower left, below the tallest classic AUX panel and above
    // the precision sweep gauge. The central strip is clear of both insets.
    const int left_side = std::min({max_side, size.width - 16, size.height - 210 - 58});
    if (left_side >= min_side) return {8, size.height - 58 - left_side, left_side, left_side};

    const bool classic_radar = size.width >= 300 && size.height >= 244;
    const int right_reserved = classic_radar ? 180 : 154;
    const int middle_side = std::min({max_side, size.width - 154 - right_reserved, size.height - 74 - 22});
    if (middle_side >= min_side) {
        const int x = 154 + (size.width - 154 - right_reserved - middle_side) / 2;
        return {x, size.height - 22 - middle_side, middle_side, middle_side};
    }

    // A wide, short frame without the classic coverage dial can also fit
    // below PiP, between AUX and the lower-right clarity gauge.
    if (!classic_radar) {
        const int pip_bottom = size.height >= 250 ? 228 : 154;
        const int side = std::min({max_side, size.width - 154 - 48, size.height - pip_bottom - 22});
        if (side >= min_side) return {size.width - 48 - side, size.height - 22 - side, side, side};
    }
    return {};
}

cv::Point polar(int radius, double degrees) {
    const double angle = degrees * std::numbers::pi_v<double> / 180;
    return {cvRound(radius * std::cos(angle)), cvRound(radius * std::sin(angle))};
}

void arc(cv::Mat& image, cv::Point center, int radius, double start, double end,
         const cv::Scalar& color, int thickness = 1) {
    if (end > start) cv::ellipse(image, center, {radius, radius}, 0, start, end, color, thickness, cv::LINE_AA);
}

} // namespace

void SpatialHud::Trail::append(const RtTrackInfo& track) {
    centers[next] = {std::midpoint(track.x1, track.x2), std::midpoint(track.y1, track.y2)};
    next = (next + 1) % history_capacity;
    length = std::min(length + 1, history_capacity);
    coasting = is_coasting(track);
}

const cv::Point2f& SpatialHud::Trail::point(int index) const {
    return centers[(next + history_capacity - length + index) % history_capacity];
}

void SpatialHud::observe(std::span<const RtTrackInfo> tracks, int primary_id,
                         const QualityScore& quality, bool trail, bool radar) {
    radar_ = radar;
    if (radar_) {
        eqi_ = fraction(quality.score);
        stability_ = fraction(quality.stability_score);
        rapid_ = quality.rapid;
        std::transform(quality.quadrant_coverage.begin(), quality.quadrant_coverage.end(),
                       coverage_.begin(), fraction);
    }
    primary_id_ = primary_id;
    if (!trail) {
        active_ = 0;
        return;
    }
    tracks = tracks.first(std::min(tracks.size(), trails_.size()));
    std::size_t retained = 0;
    for (std::size_t i = 0; i < active_; ++i) {
        const auto track = std::find_if(tracks.begin(), tracks.end(), [&](const RtTrackInfo& candidate) {
            return candidate.id == trails_[i].id && active_track(candidate);
        });
        if (track == tracks.end()) continue;
        if (retained != i) trails_[retained] = trails_[i];
        trails_[retained++].append(*track);
    }
    for (const auto& track : tracks) {
        if (retained == tracks.size()) break;
        if (!active_track(track)) continue;
        const auto end = trails_.data() + retained;
        if (std::any_of(trails_.data(), end, [&](const Trail& item) { return item.id == track.id; })) continue;
        auto& history = trails_[retained++];
        history.id = track.id;
        history.length = history.next = 0;
        history.append(track);
    }
    active_ = retained;
}

int SpatialHud::trail_length() const noexcept {
    const auto end = trails_.data() + active_;
    const auto track = std::find_if(trails_.data(), end, [&](const Trail& item) { return item.id == primary_id_; });
    return track == end ? 0 : track->length;
}

void SpatialHud::draw(cv::Mat& image) const {
    if ((!active_ && !radar_) || image.empty() || image.dims != 2 || image.type() != CV_8UC3) return;
    const cv::Vec3b primary(183, 243, 81), secondary(245, 196, 106), predicted(73, 203, 250);
    for (std::size_t i = 0; i < active_; ++i) {
        const auto& trail = trails_[i];
        if (trail.length < 2) continue;
        const bool selected = trail.id == primary_id_;
        const auto& color = trail.coasting ? predicted : selected ? primary : secondary;
        const double brightness = selected ? 1.0 : 0.73;
        auto previous = trail.point(0);
        for (int j = 1; j < trail.length; ++j) {
            const auto& point = trail.point(j);
            const double age = static_cast<double>(trail.length - 1 - j) / (history_capacity - 1);
            stroke(image, previous, point, color, brightness * (0.74 - 0.61 * age));
            previous = point;
        }
        velocity_arrow(image, trail.point(trail.length - 2), previous, color, brightness * 0.92);
    }
    if (radar_) draw_radar(image);
}

void SpatialHud::draw_radar(cv::Mat& image) const {
    const auto rect = radar_panel(image.size());
    if (rect.empty()) return;
    auto panel = image(rect);
    const cv::Vec3b slate(42, 23, 15);
    for (int y = 0; y < panel.rows; ++y) {
        auto* row = panel.ptr<cv::Vec3b>(y);
        for (int x = 0; x < panel.cols; ++x) blend(row[x], slate, 171);
    }
    const cv::Scalar muted(81, 74, 65), white(239, 244, 246), teal(170, 223, 78);
    const cv::Scalar status = rapid_ ? cv::Scalar(68, 96, 255) : cv::Scalar(180, 218, 112);
    cv::rectangle(panel, {0, 0, panel.cols, panel.rows}, muted);
    const int side = rect.width;
    const cv::Point center(side / 2, side * 43 / 100);
    const int radius = side / 3, wedge_radius = radius - side / 13;
    constexpr std::array<double, 4> axis{-90, 90, 180, 0};  // Superior, inferior, left, right.
    for (std::size_t i = 0; i < axis.size(); ++i) {
        const double start = axis[i] - 42, end = axis[i] + 42;
        arc(panel, center, wedge_radius, start, end, cv::Scalar(77, 65, 50), cv::FILLED);
        const int filled = cvRound(wedge_radius * std::sqrt(coverage_[i]));
        if (filled > 0) arc(panel, center, filled, start, end, cv::Scalar(152, 162, 46), cv::FILLED);
    }

    cv::circle(panel, center, radius, muted, 1, cv::LINE_AA);
    arc(panel, center, radius, -90, -90 + 360 * eqi_, teal, 2);
    for (int i = 0; i < 8; ++i) {
        const double angle = -90 + i * 45;
        cv::line(panel, center + polar(radius + 1, angle), center + polar(radius + 3, angle),
                 white, 1, cv::LINE_AA);
    }
    const int stability_radius = radius + side / 15;
    arc(panel, center, stability_radius, 24, 156, muted, 2);
    arc(panel, center, stability_radius, 156 - 132 * stability_, 156, status, 2);

    char eqi[8];
    std::snprintf(eqi, sizeof(eqi), "EQI %d", cvRound(eqi_ * 100));
    constexpr int font = cv::FONT_HERSHEY_SIMPLEX;
    const double scale = side * 0.0027;
    const char* text = rapid_ ? "RAPID" : "NON-RAPID";
    const int text_width = cv::getTextSize(text, font, scale, 1, nullptr).width;
    const int y = side - side / 16;
    cv::putText(panel, eqi, {3, y}, font, scale, white, 1, cv::LINE_AA);
    cv::putText(panel, text, {side - text_width - 3, y}, font, scale, status, 1, cv::LINE_AA);
}

} // namespace rt
