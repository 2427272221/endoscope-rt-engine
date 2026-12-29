#include "scale_calibrator.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace rt {
namespace {

// Verify a V: both arms are metal but the space between the tips is not.
double metal_fraction(const cv::Mat& metal, cv::Point a, cv::Point b) {
    cv::LineIterator line(metal, a, b);
    int hits = 0;
    for (int i = 0; i < line.count; ++i, ++line) hits += **line != 0;
    return static_cast<double>(hits) / line.count;
}

float nearby_span(const cv::Mat& bgr, const TrackerFrame& frame,
                  const std::vector<Detection>& forceps) {
    if (bgr.empty()) return 0;
    for (const auto& track : frame.tracks) {
        if (track.id != frame.primary_track_id || !track.observed || track.state != TrackState::Confirmed) continue;
        const auto& b = track.box;
        const int pad = std::max(48, cvCeil(std::max(b.x2 - b.x1, b.y2 - b.y1)));
        const cv::Rect region = cv::Rect(cv::Point(cvFloor(b.x1) - pad, cvFloor(b.y1) - pad),
                                         cv::Point(cvCeil(b.x2) + pad, cvCeil(b.y2) + pad)) &
                                cv::Rect({}, bgr.size()) & cv::Rect(frame.fov_rect);
        if (region.empty()) return 0;
        if (forceps.empty()) return open_jaw_span_px(bgr(region));
        for (const auto& d : forceps) {
            if (d.score < 0.45f) continue;
            const cv::Rect box(cv::Point(cvFloor(d.x1), cvFloor(d.y1)),
                               cv::Point(cvCeil(d.x2), cvCeil(d.y2)));
            if (box.empty() || (box & region) != box) continue;
            if (float span = open_jaw_span_px(bgr(box))) return span;
        }
    }
    return 0;
}

}  // namespace

float open_jaw_span_px(const cv::Mat& bgr) {
    if (bgr.empty()) return 0;
    cv::Mat hsv, metal;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, cv::Scalar(0, 0, 155), cv::Scalar(180, 38, 255), metal);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(metal, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    float found = 0;
    for (const auto& contour : contours) {
        if (contour.size() < 5 || cv::contourArea(contour) < 40) continue;
        std::vector<cv::Point> hull, triangle;
        cv::convexHull(contour, hull);
        cv::approxPolyDP(hull, triangle, .055 * cv::arcLength(hull, true), true);
        if (triangle.size() != 3) continue;
        const double fill = cv::contourArea(contour) / cv::contourArea(hull);
        if (fill < .05 || fill > .6) continue;
        for (int i = 0; i < 3; ++i) {
            const auto hinge = triangle[i], a = triangle[(i+1)%3], b = triangle[(i+2)%3];
            const double left = cv::norm(a - hinge), right = cv::norm(b - hinge);
            const double span = cv::norm(a - b);
            if (left < .72 * right || right < .72 * left || span < .35 * left || span > 1.7 * left) continue;
            if (metal_fraction(metal, a, b) > .3 || metal_fraction(metal, hinge, a) < .75 ||
                metal_fraction(metal, hinge, b) < .75) continue;
            // Hull vertices lie on the outer edge. Estimate the center of each tip
            // from the local metal pixels within one estimated arm thickness.
            const int radius = std::max(2, cvRound(cv::contourArea(contour) / (left + right)));
            const auto tip = [&](cv::Point p) {
                const cv::Rect patch = cv::Rect(p.x-radius, p.y-radius, radius*2+1, radius*2+1)
                                     & cv::Rect({}, metal.size());
                const auto m = cv::moments(metal(patch), true);
                return cv::Point2d(patch.x + m.m10/m.m00, patch.y + m.m01/m.m00);
            };
            if (found) return 0;  // Ambiguous reference.
            found = static_cast<float>(cv::norm(tip(a) - tip(b)));
            break;
        }
    }
    return found;
}

ScaleCalibrator::ScaleCalibrator(float span_mm) : span_mm_(span_mm) {
    if (!std::isfinite(span_mm) || span_mm <= 0) throw std::invalid_argument("invalid forceps span");
}

RtPhysicalSize ScaleCalibrator::update(const cv::Mat& bgr, const TrackerFrame& frame,
                                      const std::vector<Detection>& forceps, int backend,
                                      int mask_pixels, float injected_span_px) {
    if (frame.frame_index < last_reference_ || (last_reference_ >= 0 && frame.frame_index - last_reference_ > 75) ||
        (frame.primary_track_id > 0 && track_id_ != frame.primary_track_id)) {
        scale_ = 0;
    }
    const bool measured = frame.primary_track_measured && frame.primary_track_id > 0;
    if (measured) {
        const float px = injected_span_px != 0 ? injected_span_px : nearby_span(bgr, frame, forceps);
        const float sample = px > 0 ? span_mm_ / px : 0;
        if (sample >= .015f && sample <= .45f) {
            scale_ = scale_ > 0 ? .75f * scale_ + .25f * sample : sample;
            last_reference_ = frame.frame_index;
            track_id_ = frame.primary_track_id;
        }
    }
    RtPhysicalSize result{backend, scale_ > 0, span_mm_, scale_, 0, 0};
    if (measured && scale_ > 0 && mask_pixels > 0) {
        result.physical_area_mm2 = mask_pixels * scale_ * scale_;
        result.physical_diameter_mm = std::sqrt(4 * result.physical_area_mm2 / std::numbers::pi_v<float>);
    }
    return result;
}

}  // namespace rt
