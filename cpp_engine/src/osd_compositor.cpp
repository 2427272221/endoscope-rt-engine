#include "osd_compositor.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <stdexcept>
#include <string>

namespace rt {
namespace {
const cv::Scalar green(110, 235, 100);
const cv::Scalar amber(40, 195, 255);
const cv::Scalar red(65, 65, 245);
const cv::Scalar white(235, 240, 245);

double finite_nonnegative(double value) {
    return std::isfinite(value) ? std::max(0.0, value) : 0.0;
}

int coordinate(double value, int extent) {
    return static_cast<int>(std::lround(std::clamp(value, 0.0, double(extent - 1))));
}

// Only the polygon's bounding ROI needs a mask, never a second color image.
void translucent_polygon(cv::Mat& image, const cv::Point* points, int count,
                         const cv::Scalar& color) {
    const cv::Mat vertices(count, 1, CV_32SC2, const_cast<cv::Point*>(points));
    const auto bounds = cv::boundingRect(vertices) & cv::Rect(0, 0, image.cols, image.rows);
    if (bounds.empty()) return;
    cv::Mat mask(bounds.size(), CV_8UC1, cv::Scalar(0));
    cv::fillPoly(mask, &points, &count, 1, cv::Scalar(255), cv::LINE_AA, 0, -bounds.tl());
    for (int y = 0; y < bounds.height; ++y) {
        const auto* alpha = mask.ptr<unsigned char>(y);
        auto* pixels = image.ptr<cv::Vec3b>(bounds.y + y) + bounds.x;
        for (int x = 0; x < bounds.width; ++x) {
            if (!alpha[x]) continue;
            const double weight = alpha[x] * (0.22 / 255.0);
            for (int c = 0; c < 3; ++c)
                pixels[x][c] = cv::saturate_cast<unsigned char>(
                    pixels[x][c] * (1.0 - weight) + color[c] * weight);
        }
    }
    cv::polylines(image, &points, &count, 1, true, color, 1, cv::LINE_AA);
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
}  // namespace

cv::Mat OsdCompositor::compose(const cv::Mat& bgr, const RtTelemetryP10& telemetry,
                               std::span<const RtTrackInfo> tracks) {
    if (bgr.empty() || bgr.dims != 2 || bgr.type() != CV_8UC3)
        throw std::invalid_argument("OSD requires a nonempty two-dimensional CV_8UC3 image");
    cv::Mat image = bgr.clone();
    const auto& p6 = telemetry.p9.p8.p7.p6;
    const auto& physical = p6.p5.physical;
    const auto& p4 = p6.p5.p4;
    const auto& qc = p4.p2.qc;
    const auto& refinement = p4.p2.refinement;
    const double font = std::clamp(image.cols / 1400.0, 0.45, 0.85);
    const int line = static_cast<int>(std::lround(29 * font / 0.6));
    const auto text = [&](const std::string& value, cv::Point origin, const cv::Scalar& color = white) {
        cv::putText(image, value, origin, cv::FONT_HERSHEY_SIMPLEX, font,
                    cv::Scalar(12, 15, 18), 3, cv::LINE_AA);
        cv::putText(image, value, origin, cv::FONT_HERSHEY_SIMPLEX, font, color, 1, cv::LINE_AA);
    };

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
        text(std::format("#{}{}", track.id, predicted ? " PRED" : ""),
             {first.x, std::max(line, first.y - 6)}, color);
    }

    const int header_height = std::min(image.rows, line * 3 + 8);
    auto header = image.rowRange(0, header_height);
    header.convertTo(header, -1, 0.32);  // In-place dimming, not a full-frame overlay copy.
    text(std::format("{} | Device {}", qc.optical_modality == 1 ? "NBI" : "WLI",
                     device_label(p6.ep_device_label)), {8, line});
    const int state = std::clamp(qc.withdrawal_status, 0, 2);
    const std::array<const char*, 3> states{"NORMAL", "CAUTION", "RAPID"};
    const auto status_color = state == 2 ? red : (state == 1 ? amber : green);
    const double speed = finite_nonnegative(p6.calibrated_sweep_speed);
    text(std::format("Sweep {:.1f} px/s | {} | NICE {}", speed, states[state],
                     refinement.nice_type == 1 ? "1" : (refinement.nice_type == 2 ? "2" : "N/A")),
         {8, line * 2}, status_color);
    const bool calibrated = physical.scale_calibrated &&
        std::isfinite(physical.scale_mm_per_px) && physical.scale_mm_per_px > 0;
    const bool measured = calibrated && std::isfinite(physical.physical_diameter_mm) &&
        physical.physical_diameter_mm > 0;
    text(measured ? std::format("CALIBRATED | Diameter {:.1f} mm", physical.physical_diameter_mm)
                  : (calibrated ? "CALIBRATED | Diameter -- mm" : "UNCALIBRATED | Diameter --"),
         {8, line * 3}, calibrated ? green : amber);

    if (image.cols >= 80 && image.rows >= header_height + 32) {
        const int width = std::min(260, image.cols - 24);
        const cv::Rect bar(12, image.rows - 18, width, 7);
        cv::rectangle(image, bar, cv::Scalar(50, 55, 60), cv::FILLED);
        const int filled = static_cast<int>(std::lround(std::min(speed / 450.0, 1.0) * width));
        if (filled > 0) cv::rectangle(image, cv::Rect(bar.x, bar.y, filled, bar.height), status_color, cv::FILLED);
        for (int i = 1; i < 3; ++i)
            cv::line(image, {bar.x + width * i / 3, bar.y - 2},
                     {bar.x + width * i / 3, bar.y + 9}, white, 1, cv::LINE_AA);
    }

    // S, I, L, R are the telemetry's native anatomical order, not clockwise order.
    if (image.cols >= 300 && image.rows >= header_height + 170) {
        const int radius = 42;
        const cv::Point center(image.cols - 92, image.rows - 91);
        const std::array<cv::Point, 4> axes{cv::Point(0, -radius), cv::Point(0, radius),
                                          cv::Point(-radius, 0), cv::Point(radius, 0)};
        std::array<cv::Point, 4> polygon;
        constexpr std::array<int, 4> clockwise{0, 3, 1, 2};
        for (int i = 0; i < 4; ++i) {
            const int q = clockwise[i];
            const double coverage = std::min(finite_nonnegative(p4.radar.quadrant_coverage[q]), 100.0);
            polygon[i] = center + cv::Point(static_cast<int>(std::lround(axes[q].x * coverage / 100)),
                                             static_cast<int>(std::lround(axes[q].y * coverage / 100)));
            cv::line(image, center, center + axes[q], white, 1, cv::LINE_AA);
        }
        cv::circle(image, center, radius, white, 1, cv::LINE_AA);
        translucent_polygon(image, polygon.data(), 4, p4.radar.blind_spot_mask ? amber : green);
        const std::array<cv::Point, 4> labels{cv::Point(-24, -53), cv::Point(-24, 65),
                                            cv::Point(-82, 5), cv::Point(46, 5)};
        constexpr std::array<const char*, 4> names{"S", "I", "L", "R"};
        for (int q = 0; q < 4; ++q)
            text(std::format("{}{:.0f}", names[q], std::min(finite_nonnegative(p4.radar.quadrant_coverage[q]), 100.0)),
                 center + labels[q], p4.radar.blind_spot_mask & (1 << q) ? amber : white);
        text("COVERAGE %", {center.x - 62, center.y - 73});
    }
    return image;
}

}  // namespace rt
