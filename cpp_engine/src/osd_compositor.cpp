#include "osd_compositor.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <stdexcept>
#include <string>
#include <string_view>

namespace rt {
namespace {
const cv::Scalar green(110, 235, 100);
const cv::Scalar amber(40, 195, 255);
const cv::Scalar red(65, 65, 245);
const cv::Scalar white(235, 240, 245);
constexpr int line_height = 22;
constexpr int header_height = line_height * 3 + 8;
constexpr int pip_extent = 144;
constexpr double center_gain = 0.25;

// Printable ASCII, five columns and seven rows. Each row is pre-baked twice
// into an 8x16 cell below; rendering never calls a font rasterizer.
constexpr std::array<std::array<unsigned char, 7>, 95> ascii_rows{{
    {{0,0,0,0,0,0,0}}, {{4,4,4,4,4,0,4}}, {{10,10,10,0,0,0,0}},
    {{10,31,10,10,31,10,0}}, {{4,15,20,14,5,30,4}}, {{24,25,2,4,8,19,3}},
    {{12,18,20,8,21,18,13}}, {{4,4,8,0,0,0,0}}, {{2,4,8,8,8,4,2}},
    {{8,4,2,2,2,4,8}}, {{0,4,21,14,21,4,0}}, {{0,4,4,31,4,4,0}},
    {{0,0,0,0,4,4,8}}, {{0,0,0,31,0,0,0}}, {{0,0,0,0,0,12,12}},
    {{1,2,2,4,8,8,16}}, {{14,17,19,21,25,17,14}}, {{4,12,4,4,4,4,14}},
    {{14,17,1,2,4,8,31}}, {{30,1,1,14,1,1,30}}, {{2,6,10,18,31,2,2}},
    {{31,16,16,30,1,1,30}}, {{6,8,16,30,17,17,14}}, {{31,1,2,4,8,8,8}},
    {{14,17,17,14,17,17,14}}, {{14,17,17,15,1,2,12}}, {{0,12,12,0,12,12,0}},
    {{0,12,12,0,4,4,8}}, {{2,4,8,16,8,4,2}}, {{0,0,31,0,31,0,0}},
    {{8,4,2,1,2,4,8}}, {{14,17,1,2,4,0,4}}, {{14,17,23,21,23,16,14}},
    {{14,17,17,31,17,17,17}}, {{30,17,17,30,17,17,30}}, {{14,17,16,16,16,17,14}},
    {{30,17,17,17,17,17,30}}, {{31,16,16,30,16,16,31}}, {{31,16,16,30,16,16,16}},
    {{14,17,16,23,17,17,15}}, {{17,17,17,31,17,17,17}}, {{14,4,4,4,4,4,14}},
    {{7,2,2,2,2,18,12}}, {{17,18,20,24,20,18,17}}, {{16,16,16,16,16,16,31}},
    {{17,27,21,21,17,17,17}}, {{17,25,21,19,17,17,17}}, {{14,17,17,17,17,17,14}},
    {{30,17,17,30,16,16,16}}, {{14,17,17,17,21,18,13}}, {{30,17,17,30,20,18,17}},
    {{15,16,16,14,1,1,30}}, {{31,4,4,4,4,4,4}}, {{17,17,17,17,17,17,14}},
    {{17,17,17,17,17,10,4}}, {{17,17,17,21,21,21,10}}, {{17,17,10,4,10,17,17}},
    {{17,17,10,4,4,4,4}}, {{31,1,2,4,8,16,31}}, {{14,8,8,8,8,8,14}},
    {{16,8,8,4,2,2,1}}, {{14,2,2,2,2,2,14}}, {{4,10,17,0,0,0,0}},
    {{0,0,0,0,0,0,31}}, {{8,4,2,0,0,0,0}}, {{0,0,14,1,15,17,15}},
    {{16,16,30,17,17,17,30}}, {{0,0,14,16,16,17,14}}, {{1,1,15,17,17,17,15}},
    {{0,0,14,17,31,16,14}}, {{6,9,8,28,8,8,8}}, {{0,15,17,17,15,1,14}},
    {{16,16,30,17,17,17,17}}, {{4,0,12,4,4,4,14}}, {{2,0,6,2,2,18,12}},
    {{16,16,18,20,24,20,18}}, {{12,4,4,4,4,4,14}}, {{0,0,26,21,21,17,17}},
    {{0,0,30,17,17,17,17}}, {{0,0,14,17,17,17,14}}, {{0,0,30,17,30,16,16}},
    {{0,0,15,17,15,1,1}}, {{0,0,22,25,16,16,16}}, {{0,0,15,16,14,1,30}},
    {{8,8,28,8,8,9,6}}, {{0,0,17,17,17,19,13}}, {{0,0,17,17,17,10,4}},
    {{0,0,17,17,21,21,10}}, {{0,0,17,10,4,10,17}}, {{0,0,17,17,15,1,14}},
    {{0,0,31,2,4,8,31}}, {{2,4,4,8,4,4,2}}, {{4,4,4,4,4,4,4}},
    {{8,4,4,2,4,4,8}}, {{0,0,8,21,2,0,0}}
}};
constexpr auto glyphs = [] {
    std::array<std::array<unsigned char, 16>, 95> result{};
    for (std::size_t i = 0; i < result.size(); ++i)
        for (int y = 0; y < 14; ++y)
            result[i][y + 1] = static_cast<unsigned char>(ascii_rows[i][y / 2] << 2);
    return result;
}();

// Alpha is in [0,256]. Opaque spans skip reads; all other pixels use only
// integer arithmetic with round-to-nearest and a single >>8 per channel.
void blend_span(cv::Vec3b* pixels, int count, const cv::Vec3b& color, int alpha) {
    if (alpha == 256) {
        std::fill_n(pixels, count, color);
        return;
    }
    const int inverse = 256 - alpha;
    const std::array<int, 3> foreground{color[0] * alpha + 128,
                                       color[1] * alpha + 128,
                                       color[2] * alpha + 128};
    for (int x = 0; x < count; ++x)
        for (int c = 0; c < 3; ++c)
            pixels[x][c] = static_cast<unsigned char>((pixels[x][c] * inverse + foreground[c]) >> 8);
}

cv::Vec3b bgr_color(const cv::Scalar& color) {
    return {static_cast<unsigned char>(color[0]), static_cast<unsigned char>(color[1]),
            static_cast<unsigned char>(color[2])};
}

void glyph_text(cv::Mat& image, std::string_view value, cv::Point origin, const cv::Scalar& color = white) {
    // Origin is the baseline, retaining the old overlay's layout convention.
    const auto ink = bgr_color(color);
    int left = origin.x;
    for (unsigned char ch : value) {
        if (left >= image.cols) break;
        if (ch < 32 || ch > 126) ch = '?';
        const auto& glyph = glyphs[ch - 32];
        for (int row = 0; row < 16; ++row) {
            const int y = origin.y - 16 + row;
            if (y < 0 || y >= image.rows) continue;
            auto* pixels = image.ptr<cv::Vec3b>(y);
            for (int x = 0; x < 8;) {
                if (!(glyph[row] & (0x80 >> x))) { ++x; continue; }
                const int begin = x++;
                while (x < 8 && (glyph[row] & (0x80 >> x))) ++x;
                const int first = std::max(0, left + begin), last = std::min(image.cols, left + x);
                if (last > first) blend_span(pixels + first, last - first, ink, 256);
            }
        }
        left += 8;
    }
}

double finite_nonnegative(double value) {
    return std::isfinite(value) ? std::max(0.0, value) : 0.0;
}
int coordinate(double value, int extent) {
    return static_cast<int>(std::lround(std::clamp(value, 0.0, double(extent - 1))));
}
bool radar_visible(cv::Size size) {
    return size.width >= 300 && size.height >= header_height + 170;
}

void corner_box(cv::Mat& image, cv::Point first, cv::Point last, const cv::Scalar& color) {
    const int length = std::max(1, std::min({18, (last.x - first.x) / 3, (last.y - first.y) / 3}));
    for (const auto& corner : {first, cv::Point(last.x, first.y), last, cv::Point(first.x, last.y)}) {
        const int dx = corner.x == first.x ? length : -length;
        const int dy = corner.y == first.y ? length : -length;
        cv::line(image, corner, corner + cv::Point(dx, 0), color, 2, cv::LINE_AA);
        cv::line(image, corner, corner + cv::Point(0, dy), color, 2, cv::LINE_AA);
    }
}
std::string device_label(const char (&label)[32]) {
    std::string result;
    for (const unsigned char ch : label) {
        if (!ch) break;
        result += ch >= 32 && ch <= 126 ? static_cast<char>(ch) : '?';
    }
    return result.empty() ? "UNKNOWN" : result;
}

bool track_box(const RtTrackInfo& track, cv::Size size, cv::Rect2d& box) {
    if (!std::isfinite(track.x1) || !std::isfinite(track.y1) || !std::isfinite(track.x2) ||
        !std::isfinite(track.y2) || track.x2 <= track.x1 || track.y2 <= track.y1) return false;
    const double left = std::clamp(double(track.x1), 0.0, double(size.width));
    const double top = std::clamp(double(track.y1), 0.0, double(size.height));
    const double right = std::clamp(double(track.x2), 0.0, double(size.width));
    const double bottom = std::clamp(double(track.y2), 0.0, double(size.height));
    box = {left, top, right - left, bottom - top};
    return box.width > 0 && box.height > 0;
}
}  // namespace

void OsdCompositor::reset() {
    size_ = {};
    mask_.release();
    static_spans_.clear();
    pip_ = {};
}

void OsdCompositor::cache_layout(cv::Size size) {
    if (!mask_.empty()) return;
    static_spans_.clear();
    mask_.create(size, CV_8UC1);
    mask_.setTo(0);
    if (size.width >= 80 && size.height >= header_height + 32) {
        const int width = std::min(260, size.width - 24);
        for (int i = 1; i < 3; ++i)
            cv::line(mask_, {12 + width * i / 3, size.height - 20},
                     {12 + width * i / 3, size.height - 9}, cv::Scalar(255), 1, cv::LINE_AA);
    }
    if (radar_visible(size)) {
        const cv::Point center(size.width - 92, size.height - 91);
        cv::circle(mask_, center, 42, cv::Scalar(255), 1, cv::LINE_AA);
        cv::line(mask_, center - cv::Point(42, 0), center + cv::Point(42, 0), cv::Scalar(255), 1, cv::LINE_AA);
        cv::line(mask_, center - cv::Point(0, 42), center + cv::Point(0, 42), cv::Scalar(255), 1, cv::LINE_AA);
    }
    for (int y = 0; y < size.height; ++y) {
        const auto* row = mask_.ptr<unsigned char>(y);
        for (int x = 0; x < size.width;) {
            if (!row[x]) { ++x; continue; }
            const int begin = x++, alpha = row[begin] == 255 ? 256 : row[begin];
            while (x < size.width && row[x] == row[begin]) ++x;
            static_spans_.push_back({begin, y, x - begin, alpha, bgr_color(white)});
        }
    }
}

void OsdCompositor::translucent_polygon(cv::Mat& image, const cv::Point* points, int count,
                                       const cv::Scalar& color) {
    const cv::Mat vertices(count, 1, CV_32SC2, const_cast<cv::Point*>(points));
    const auto bounds = cv::boundingRect(vertices) & cv::Rect(0, 0, image.cols, image.rows);
    if (bounds.empty()) return;
    auto mask = mask_(bounds);
    mask.setTo(0);
    cv::fillPoly(mask, &points, &count, 1, cv::Scalar(255), cv::LINE_AA, 0, -bounds.tl());
    const auto ink = bgr_color(color);
    for (int y = 0; y < bounds.height; ++y) {
        const auto* alpha = mask.ptr<unsigned char>(y);
        auto* pixels = image.ptr<cv::Vec3b>(bounds.y + y) + bounds.x;
        for (int x = 0; x < bounds.width;) {
            if (!alpha[x]) { ++x; continue; }
            const int begin = x++, coverage = alpha[begin];
            while (x < bounds.width && alpha[x] == coverage) ++x;
            blend_span(pixels + begin, x - begin, ink, (coverage * 56 + 127) / 255);
        }
    }
    cv::polylines(image, &points, &count, 1, true, color, 1, cv::LINE_AA);
}

void OsdCompositor::render_pip(const cv::Mat& source, cv::Mat& output,
                             std::span<const RtTrackInfo> tracks, bool hud) {
    const int top = hud ? header_height + 8 : 8;
    const int bottom = hud && radar_visible(size_) ? size_.height - 180 : size_.height - 8;
    if (size_.width < pip_extent + 18 || bottom - top < pip_extent + 2) {
        pip_ = {};
        return;
    }
    const RtTrackInfo* selected = nullptr;
    cv::Rect2d box;
    for (const auto& track : tracks) {
        cv::Rect2d candidate;
        // TrackState::Confirmed == 1; coasting predictions must not keep PiP alive.
        if (track.state != 1 || !track_box(track, size_, candidate)) continue;
        if (!selected || (pip_.visible && track.id == pip_.track_id)) {
            selected = &track;
            box = candidate;
        }
        if (pip_.visible && track.id == pip_.track_id) break;
    }
    if (!selected) {
        pip_ = {};
        return;
    }
    const cv::Point2d center(box.x + box.width * 0.5, box.y + box.height * 0.5);
    if (!pip_.visible || pip_.track_id != selected->id) pip_.smoothed_center = center;
    else pip_.smoothed_center += (center - pip_.smoothed_center) * center_gain;
    pip_.track_id = selected->id;
    // A square expanded crop keeps aspect ratio and is clamped before conversion
    // to integer coordinates, including for very large finite track coordinates.
    const int extent = static_cast<int>(std::ceil(std::min(
        std::max(box.width, box.height) * 1.6, double(std::min(size_.width, size_.height)))));
    const int x = coordinate(pip_.smoothed_center.x - extent * 0.5, size_.width - extent + 1);
    const int y = coordinate(pip_.smoothed_center.y - extent * 0.5, size_.height - extent + 1);
    pip_.source_roi = {x, y, extent, extent};
    pip_.destination_roi = {size_.width - pip_extent - 9, top + 1, pip_extent, pip_extent};
    auto destination = output(pip_.destination_roi);
    cv::resize(source(pip_.source_roi), destination, {pip_extent, pip_extent}, 0, 0, cv::INTER_LINEAR);
    cv::rectangle(output, {pip_.destination_roi.x - 1, pip_.destination_roi.y - 1,
                          pip_extent + 2, pip_extent + 2}, white, 1, cv::LINE_8);
    pip_.visible = true;
}

cv::Mat OsdCompositor::compose(const cv::Mat& bgr, const RtTelemetryP10& telemetry,
                              std::span<const RtTrackInfo> tracks) {
    return OsdCompositor{}.render(bgr, telemetry, tracks);
}

cv::Mat OsdCompositor::render(const cv::Mat& bgr, const RtTelemetryP10& telemetry,
                             std::span<const RtTrackInfo> tracks, bool hud, bool pip) {
    if (bgr.empty() || bgr.dims != 2 || bgr.type() != CV_8UC3)
        throw std::invalid_argument("OSD requires a nonempty two-dimensional CV_8UC3 image");
    if (bgr.size() != size_) {
        size_ = bgr.size();
        mask_.release();
        static_spans_.clear();
        pip_ = {};
    }
    if (hud) cache_layout(bgr.size());
    cv::Mat image = bgr.clone();
    if (!pip) pip_ = {};
    if (!hud) {
        if (pip) render_pip(bgr, image, tracks, false);
        return image;
    }
    const auto& p6 = telemetry.p9.p8.p7.p6;
    const auto& physical = p6.p5.physical;
    const auto& p4 = p6.p5.p4;
    const auto& qc = p4.p2.qc;
    const auto& refinement = p4.p2.refinement;
    const int count = std::clamp(refinement.contour_count, 0, RT_MAX_CONTOUR_POINTS);
    if (count >= 3) {
        std::array<cv::Point, RT_MAX_CONTOUR_POINTS> polygon;
        bool valid = true;
        for (int i = 0; i < count; ++i) {
            const double x = refinement.contour_x[i], y = refinement.contour_y[i];
            if (!std::isfinite(x) || !std::isfinite(y)) { valid = false; break; }
            polygon[i] = {coordinate(x * (image.cols - 1), image.cols),
                          coordinate(y * (image.rows - 1), image.rows)};
        }
        if (valid) translucent_polygon(image, polygon.data(), count, green);
    }
    for (const auto& track : tracks) {
        const bool predicted = track.state == 2;
        const double x1 = predicted ? track.predicted_x1 : track.x1;
        const double y1 = predicted ? track.predicted_y1 : track.y1;
        const double x2 = predicted ? track.predicted_x2 : track.x2;
        const double y2 = predicted ? track.predicted_y2 : track.y2;
        if (!std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(x2) ||
            !std::isfinite(y2) || x2 <= x1 || y2 <= y1 ||
            x2 < 0 || y2 < 0 || x1 >= image.cols || y1 >= image.rows) continue;
        const cv::Point first(coordinate(x1, image.cols), coordinate(y1, image.rows));
        const cv::Point last(coordinate(x2, image.cols), coordinate(y2, image.rows));
        if (last.x <= first.x || last.y <= first.y) continue;
        const auto color = predicted || track.low_conf ? amber : (track.state == 1 ? green : white);
        corner_box(image, first, last, color);
        glyph_text(image, std::format("#{}{}", track.id, predicted ? " PRED" : ""),
                   {first.x, std::max(line_height, first.y - 6)}, color);
    }
    for (int y = 0; y < std::min(image.rows, header_height); ++y)
        blend_span(image.ptr<cv::Vec3b>(y), image.cols, {0, 0, 0}, 174);
    glyph_text(image, std::format("{} | Device {}", qc.optical_modality == 1 ? "NBI" : "WLI",
                                 device_label(p6.ep_device_label)), {8, line_height});
    const int state = std::clamp(qc.withdrawal_status, 0, 2);
    const std::array<const char*, 3> states{"NORMAL", "CAUTION", "RAPID"};
    const auto status_color = state == 2 ? red : (state == 1 ? amber : green);
    const double speed = finite_nonnegative(p6.calibrated_sweep_speed);
    glyph_text(image, std::format("Sweep {:.1f} px/s | {} | NICE {}", speed, states[state],
                                 refinement.nice_type == 1 ? "1" : (refinement.nice_type == 2 ? "2" : "N/A")),
               {8, line_height * 2}, status_color);
    const bool calibrated = physical.scale_calibrated &&
        std::isfinite(physical.scale_mm_per_px) && physical.scale_mm_per_px > 0;
    const bool measured = calibrated && std::isfinite(physical.physical_diameter_mm) &&
        physical.physical_diameter_mm > 0;
    glyph_text(image, measured ? std::format("CALIBRATED | Diameter {:.1f} mm", physical.physical_diameter_mm)
                               : (calibrated ? "CALIBRATED | Diameter -- mm" : "UNCALIBRATED | Diameter --"),
               {8, line_height * 3}, calibrated ? green : amber);
    if (image.cols >= 80 && image.rows >= header_height + 32) {
        const int width = std::min(260, image.cols - 24);
        const cv::Rect bar(12, image.rows - 18, width, 7);
        cv::rectangle(image, bar, cv::Scalar(50, 55, 60), cv::FILLED);
        const int filled = static_cast<int>(std::lround(std::min(speed / 450.0, 1.0) * width));
        if (filled > 0) cv::rectangle(image, cv::Rect(bar.x, bar.y, filled, bar.height), status_color, cv::FILLED);
    }
    for (const auto& span : static_spans_)
        blend_span(image.ptr<cv::Vec3b>(span.y) + span.x, span.length, span.color, span.alpha);
    // S, I, L, R retain the telemetry's anatomical order, not clockwise order.
    if (radar_visible(image.size())) {
        const cv::Point center(image.cols - 92, image.rows - 91);
        const std::array<cv::Point, 4> axes{cv::Point(0, -42), cv::Point(0, 42),
                                          cv::Point(-42, 0), cv::Point(42, 0)};
        std::array<cv::Point, 4> polygon;
        constexpr std::array<int, 4> clockwise{0, 3, 1, 2};
        for (int i = 0; i < 4; ++i) {
            const int q = clockwise[i];
            const double coverage = std::min(finite_nonnegative(p4.radar.quadrant_coverage[q]), 100.0);
            polygon[i] = center + cv::Point(static_cast<int>(std::lround(axes[q].x * coverage / 100)),
                                           static_cast<int>(std::lround(axes[q].y * coverage / 100)));
        }
        translucent_polygon(image, polygon.data(), 4, p4.radar.blind_spot_mask ? amber : green);
        const std::array<cv::Point, 4> labels{cv::Point(-24, -53), cv::Point(-24, 65),
                                            cv::Point(-82, 5), cv::Point(46, 5)};
        constexpr std::array<const char*, 4> names{"S", "I", "L", "R"};
        for (int q = 0; q < 4; ++q)
            glyph_text(image, std::format("{}{:.0f}", names[q], std::min(finite_nonnegative(p4.radar.quadrant_coverage[q]), 100.0)),
                       center + labels[q], p4.radar.blind_spot_mask & (1 << q) ? amber : white);
        glyph_text(image, "COVERAGE %", {center.x - 62, center.y - 73});
    }
    if (pip) render_pip(bgr, image, tracks, true);
    return image;
}

}  // namespace rt
