#include "osd_compositor.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <stdexcept>
#include <string_view>
#include <utility>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

namespace rt {
namespace detail {
// Implemented in the only translation unit compiled with AVX2 enabled.
void osd_blend_avx2(cv::Vec3b*, int, const cv::Vec3b&, int) noexcept;
void osd_pip_vertical_avx2(const short*, const short*, unsigned char*, int, int) noexcept;
void osd_pip_horizontal_avx2(const unsigned char*, short*, const int*, const int*,
                             const int*, const int*, const int*, int) noexcept;
}  // namespace detail
namespace {

bool avx2_available() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int registers[4];
    __cpuid(registers, 0);
    if (registers[0] < 7) return false;
    __cpuidex(registers, 1, 0);
    constexpr int required = (1 << 26) | (1 << 27) | (1 << 28);
    if ((registers[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(registers, 7, 0);
    return (registers[1] & (1 << 5)) != 0;
#elif defined(__x86_64__) || defined(__i386__)
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    unsigned int a, b, c, d;
    __cpuid_count(1, 0, a, b, c, d);
    constexpr unsigned int required = (1u << 26) | (1u << 27) | (1u << 28);
    if ((c & required) != required) return false;
    unsigned int xcr0_low, xcr0_high;
    __asm__ volatile("xgetbv" : "=a"(xcr0_low), "=d"(xcr0_high) : "c"(0));
    if ((xcr0_low & 6) != 6) return false;
    __cpuid_count(7, 0, a, b, c, d);
    return (b & (1u << 5)) != 0;
#else
    return false;
#endif
}
const cv::Scalar green(110, 235, 100);
const cv::Scalar amber(40, 195, 255);
const cv::Scalar red(65, 65, 245);
const cv::Scalar white(235, 240, 245);
constexpr int line_height = 22;
constexpr int header_height = line_height * 3 + 8;
constexpr int speed_bar_extent = 22;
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
struct GlyphRun {
    unsigned char x, y, length;
};
struct Glyph {
    std::array<GlyphRun, 42> runs{};
    unsigned char count = 0;
};
constexpr auto glyphs = [] {
    std::array<Glyph, 95> result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
        for (int y = 0; y < 14; ++y) {
            const int bits = ascii_rows[i][y / 2] << 2;
            for (int x = 0; x < 8;) {
                if (!(bits & (0x80 >> x))) { ++x; continue; }
                const int first = x++;
                while (x < 8 && (bits & (0x80 >> x))) ++x;
                result[i].runs[result[i].count++] = {static_cast<unsigned char>(first),
                    static_cast<unsigned char>(y + 1), static_cast<unsigned char>(x - first)};
            }
        }
    }
    return result;
}();

// Alpha is in [0,256]. Opaque spans skip reads; all other pixels use only
// integer arithmetic with round-to-nearest and a single >>8 per channel.
void blend_span(cv::Vec3b* pixels, int count, const cv::Vec3b& color, int alpha) noexcept {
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

void blend_span_dispatched(cv::Vec3b* pixels, int count, const cv::Vec3b& color, int alpha) noexcept {
    // Most antialiased contour/radar edge spans are only one or two pixels.
    // Do not enter the AVX2 TU or prepare vector constants for these spans.
    if (count < 8) blend_span(pixels, count, color, alpha);
    else detail::osd_blend_avx2(pixels, count, color, alpha);
}

// Match OpenCV's 8-bit INTER_LINEAR fixed-point vertical stage. Horizontal
// rows contain the 11-bit weighted sum shifted right by four, fitting int16.
void pip_vertical(const short* upper, const short* lower, unsigned char* destination,
                  int count, int weight) noexcept {
    for (int c = 0; c < count; ++c)
        destination[c] = static_cast<unsigned char>((((2048 - weight) * upper[c] >> 16) +
                                                     (weight * lower[c] >> 16) + 2) >> 2);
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
        for (int i = 0; i < glyph.count; ++i) {
            const auto& run = glyph.runs[i];
            const int y = origin.y - 16 + run.y;
            if (y < 0 || y >= image.rows) continue;
            const int first = std::max(0, left + run.x);
            const int last = std::min(image.cols, left + run.x + run.length);
            if (last > first) std::fill_n(image.ptr<cv::Vec3b>(y) + first, last - first, ink);
        }
        left += 8;
    }
}

template <typename... Args>
void glyph_format(cv::Mat& image, cv::Point origin, const cv::Scalar& color,
                  std::format_string<Args...> format, Args&&... args) {
    // Telemetry labels are bounded; even a maximal finite double in fixed
    // notation fits. Formatting directly into the stack avoids per-label heaps.
    std::array<char, 512> buffer;
    const auto result = std::format_to_n(buffer.data(), buffer.size(), format, std::forward<Args>(args)...);
    glyph_text(image, {buffer.data(), std::min(buffer.size(), static_cast<std::size_t>(result.size))},
               origin, color);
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
std::string_view device_label(const char (&label)[32], std::array<char, 32>& storage) {
    std::size_t length = 0;
    for (const unsigned char ch : label) {
        if (!ch) break;
        storage[length++] = ch >= 32 && ch <= 126 ? static_cast<char>(ch) : '?';
    }
    return length ? std::string_view(storage.data(), length) : "UNKNOWN";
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

OsdCompositor::OsdCompositor(bool simd_enabled) noexcept {
    set_simd_enabled(simd_enabled);
}

bool OsdCompositor::simd_supported() noexcept {
    static const bool supported = avx2_available();
    return supported;
}

void OsdCompositor::set_simd_enabled(bool enabled) noexcept {
    simd_enabled_ = enabled;
    simd_active_ = enabled && simd_supported();
    blend_span_ = simd_active_ ? blend_span_dispatched : blend_span;
    pip_vertical_ = simd_active_ ? detail::osd_pip_vertical_avx2 : pip_vertical;
}

void OsdCompositor::reset() {
    size_ = {};
    mask_.release();
    static_spans_.clear();
    pip_ = {};
    pip_map_extent_ = 0;
    aux_frame_.release();
    aux_ = {};
    aux_map_source_ = aux_map_destination_ = {};
}

void OsdCompositor::cache_pip_maps(int extent) {
    if (pip_map_extent_ == extent) return;
    const double scale = double(extent) / pip_extent;
    for (int i = 0; i < pip_extent; ++i) {
        // OpenCV computes the coordinate in double and the coefficients in
        // float, rounding them to 11 fractional bits. Keep its edge convention.
        const float position = static_cast<float>((i + 0.5) * scale - 0.5);
        const int first = cvFloor(position);
        const float fraction = position - first;
        pip_y_.first[i] = std::clamp(first, 0, extent - 1);
        pip_y_.second[i] = std::clamp(first + 1, 0, extent - 1);
        pip_y_.weight[i] = cv::saturate_cast<short>(fraction * 2048);
        const int first_byte = pip_y_.first[i] * 3;
        const int second_byte = pip_y_.second[i] * 3;
        // A four-byte gather of the last BGR pixel would read past the row.
        // Gather one byte earlier and shift instead, keeping every load in ROI.
        pip_x_.first_shift[i] = extent > 1 && pip_y_.first[i] == extent - 1 ? 8 : 0;
        pip_x_.second_shift[i] = extent > 1 && pip_y_.second[i] == extent - 1 ? 8 : 0;
        pip_x_.first[i] = first_byte - pip_x_.first_shift[i] / 8;
        pip_x_.second[i] = second_byte - pip_x_.second_shift[i] / 8;
        pip_x_.weight[i] = first < 0 || first >= extent - 1 ? 0 : pip_y_.weight[i];
    }
    pip_map_extent_ = extent;
}

void OsdCompositor::cache_layout(cv::Size size) {
    if (!mask_.empty()) return;
    static_spans_.clear();
    mask_.create(size, CV_8UC1);
    mask_.setTo(0);
    int scan_top = size.height;
    if (size.width >= 80 && size.height >= header_height + 32) {
        scan_top = size.height - speed_bar_extent;
        const int width = std::min(260, size.width - 24);
        for (int i = 1; i < 3; ++i)
            cv::line(mask_, {12 + width * i / 3, size.height - 20},
                     {12 + width * i / 3, size.height - 9}, cv::Scalar(255), 1, cv::LINE_AA);
    }
    if (radar_visible(size)) {
        const cv::Point center(size.width - 92, size.height - 91);
        scan_top = std::min(scan_top, center.y - 44);
        cv::circle(mask_, center, 42, cv::Scalar(255), 1, cv::LINE_AA);
        cv::line(mask_, center - cv::Point(42, 0), center + cv::Point(42, 0), cv::Scalar(255), 1, cv::LINE_AA);
        cv::line(mask_, center - cv::Point(0, 42), center + cv::Point(0, 42), cv::Scalar(255), 1, cv::LINE_AA);
    }
    for (int y = scan_top; y < size.height; ++y) {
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
    int left = image.cols, right = -1, top = image.rows, bottom = -1;
    for (int i = 0; i < count; ++i) {
        left = std::min(left, points[i].x); right = std::max(right, points[i].x);
        top = std::min(top, points[i].y); bottom = std::max(bottom, points[i].y);
    }
    const cv::Rect bounds = cv::Rect(left, top, right - left + 1, bottom - top + 1) &
                            cv::Rect(0, 0, image.cols, image.rows);
    if (bounds.empty()) return;
    auto mask = mask_(bounds);
    mask.setTo(0);
    // OpenCV's LINE_AA polygon is an AA edge pass followed by an even/odd
    // 16.16 scan conversion. Fixed edge/active arrays replace fillPoly's two
    // per-call vectors; all supplied vertices are already clipped integer pixels.
    constexpr std::int64_t unit = 1 << 16;
    int edge_count = 0;
    for (int i = 0; i < count; ++i) {
        auto a = points[(i + count - 1) % count] - bounds.tl();
        auto b = points[i] - bounds.tl();
        cv::line(mask, a, b, cv::Scalar(255), 1, cv::LINE_AA);
        if (a.y == b.y) continue;
        if (a.y > b.y) std::swap(a, b);
        polygon_edges_[edge_count++] = {a.y, b.y, std::int64_t(a.x) * unit,
            (std::int64_t(b.x) - a.x) * unit / (b.y - a.y)};
    }
    for (int y = 0; y < bounds.height; ++y) {
        int active = 0;
        for (int i = 0; i < edge_count; ++i) {
            auto& edge = polygon_edges_[i];
            if (edge.top <= y && y < edge.bottom) active_edges_[active++] = &edge;
        }
        std::sort(active_edges_.begin(), active_edges_.begin() + active,
            [](const PolygonEdge* a, const PolygonEdge* b) {
                return a->x < b->x || (a->x == b->x && a->dx < b->dx);
            });
        auto* row = mask.ptr<unsigned char>(y);
        for (int i = 0; i + 1 < active; i += 2) {
            const int first = std::max(0, int((active_edges_[i]->x + unit - 1) >> 16));
            const int last = std::min(bounds.width - 1, int(active_edges_[i + 1]->x >> 16));
            if (first <= last) std::fill_n(row + first, last - first + 1, 255);
        }
        for (int i = 0; i < active; ++i) active_edges_[i]->x += active_edges_[i]->dx;
    }
    const auto ink = bgr_color(color);
    for (int y = 0; y < bounds.height; ++y) {
        const auto* alpha = mask.ptr<unsigned char>(y);
        auto* pixels = image.ptr<cv::Vec3b>(bounds.y + y) + bounds.x;
        for (int x = 0; x < bounds.width;) {
            if (!alpha[x]) { ++x; continue; }
            const int begin = x++, coverage = alpha[begin];
            while (x < bounds.width && alpha[x] == coverage) ++x;
            blend_span_(pixels + begin, x - begin, ink, (coverage * 56 + 127) / 255);
        }
    }
    for (int i = 0; i < count; ++i)
        cv::line(image, points[(i + count - 1) % count], points[i], color, 1, cv::LINE_AA);
}

void OsdCompositor::render_pip(const cv::Mat& source, cv::Mat& output,
                             std::span<const RtTrackInfo> tracks, bool hud) {
    const int top = hud ? header_height + 8 : 8;
    const int reserved = !hud ? 8 : (radar_visible(size_) ? 180 : speed_bar_extent);
    const int bottom = size_.height - reserved;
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
    cache_pip_maps(extent);
    auto* upper = pip_rows_[0].data();
    auto* lower = pip_rows_[1].data();
    int upper_index = -1, lower_index = -1;
    const auto horizontal = [&](int row, short* values) {
        const auto* pixels = source.ptr<unsigned char>(y + row) + x * 3;
        if (simd_active_ && extent > 1) {
            detail::osd_pip_horizontal_avx2(pixels, values, pip_x_.first.data(), pip_x_.second.data(),
                pip_x_.first_shift.data(), pip_x_.second_shift.data(), pip_x_.weight.data(), pip_extent);
            return;
        }
        for (int column = 0; column < pip_extent; ++column) {
            const auto* first = pixels + pip_x_.first[column] + pip_x_.first_shift[column] / 8;
            const auto* second = pixels + pip_x_.second[column] + pip_x_.second_shift[column] / 8;
            const int weight = pip_x_.weight[column];
            for (int channel = 0; channel < 3; ++channel)
                values[column * 3 + channel] = static_cast<short>((first[channel] * 2048 +
                    (int(second[channel]) - first[channel]) * weight) >> 4);
        }
    };
    for (int row = 0; row < pip_extent; ++row) {
        const int first = pip_y_.first[row], second = pip_y_.second[row];
        if (first == lower_index) {
            std::swap(upper, lower);
            std::swap(upper_index, lower_index);
        }
        if (first != upper_index) {
            horizontal(first, upper);
            upper_index = first;
        }
        if (second != first && second != lower_index) {
            horizontal(second, lower);
            lower_index = second;
        }
        auto* destination = output.ptr<unsigned char>(pip_.destination_roi.y + row) +
                            pip_.destination_roi.x * 3;
        pip_vertical_(upper, second == first ? upper : lower, destination,
                      pip_extent * 3, pip_y_.weight[row]);
    }
    cv::rectangle(output, {pip_.destination_roi.x - 1, pip_.destination_roi.y - 1,
                          pip_extent + 2, pip_extent + 2}, white, 1, cv::LINE_8);
    pip_.visible = true;
}

void OsdCompositor::set_aux_frame(const cv::Mat& bgr) {
    if (bgr.empty()) {
        aux_frame_.release();
        aux_ = {};
        return;
    }
    if (bgr.dims != 2 || bgr.type() != CV_8UC3)
        throw std::invalid_argument("AUX feed requires a two-dimensional CV_8UC3 image");
    bgr.copyTo(aux_frame_);
}

void OsdCompositor::cache_aux_maps(cv::Size destination) {
    if (aux_map_source_ == aux_frame_.size() && aux_map_destination_ == destination) return;
    const auto axis = [](PipAxis& map, int source, int target) {
        const double scale = double(source) / target;
        for (int i = 0; i < target; ++i) {
            const double position = (i + 0.5) * scale - 0.5;
            const int first = int(std::floor(position));
            map.first[i] = std::clamp(first, 0, source - 1);
            map.second[i] = std::clamp(first + 1, 0, source - 1);
            map.weight[i] = int(std::lround((position - first) * 2048));
        }
    };
    axis(aux_x_, aux_frame_.cols, destination.width);
    axis(aux_y_, aux_frame_.rows, destination.height);
    aux_map_source_ = aux_frame_.size();
    aux_map_destination_ = destination;
}

void OsdCompositor::render_aux(cv::Mat& output, bool hud) {
    aux_ = {};
    if (aux_frame_.empty()) return;
    const int top = hud ? header_height + 8 : 8;
    const int available_height = size_.height - (hud ? 28 : 8) - top - 18;
    const int available_width = std::min(144, size_.width - 18);
    if (available_width < 64 || available_height < 48) return;
    const double scale = std::min(double(available_width) / aux_frame_.cols,
        double(std::min(108, available_height)) / aux_frame_.rows);
    const int width = std::max(1, int(std::lround(aux_frame_.cols * scale)));
    const int height = std::max(1, int(std::lround(aux_frame_.rows * scale)));
    const cv::Rect image(9, top + 19, width, height);
    const cv::Rect panel(8, top, std::max(66, width + 2), height + 20);
    // On narrow frames keep the lesion crop in preference to the auxiliary
    // panel, including its label and both panels' one-pixel borders.
    if (pip_.visible && !(panel & cv::Rect(pip_.destination_roi.x - 1,
            pip_.destination_roi.y - 1, pip_extent + 2, pip_extent + 2)).empty()) return;
    cache_aux_maps(image.size());
    for (int y = 0; y < height; ++y) {
        const auto* a = aux_frame_.ptr<cv::Vec3b>(aux_y_.first[y]);
        const auto* b = aux_frame_.ptr<cv::Vec3b>(aux_y_.second[y]);
        auto* upper = pip_rows_[0].data();
        auto* lower = pip_rows_[1].data();
        for (int x = 0; x < width; ++x) {
            const int wx = aux_x_.weight[x];
            const int x0 = aux_x_.first[x], x1 = aux_x_.second[x];
            for (int c = 0; c < 3; ++c) {
                upper[x * 3 + c] = static_cast<short>((a[x0][c] * (2048 - wx) + a[x1][c] * wx) >> 4);
                lower[x * 3 + c] = static_cast<short>((b[x0][c] * (2048 - wx) + b[x1][c] * wx) >> 4);
            }
        }
        // Reuse the lesion PiP's persistent rows and runtime-dispatched AVX2
        // vertical stage; the two panels are composed sequentially.
        auto* dst = output.ptr<unsigned char>(image.y + y) + image.x * 3;
        pip_vertical_(upper, lower, dst, width * 3, aux_y_.weight[y]);
    }
    const cv::Rect label(8, top, panel.width, 18);
    cv::rectangle(output, label, cv::Scalar(0, 0, 0), cv::FILLED);
    glyph_text(output, "AUX FEED", {9, top + 16});
    cv::rectangle(output, {image.x - 1, image.y - 1, width + 2, height + 2}, white, 1);
    aux_ = {true, aux_frame_.size(), image, label};
}

cv::Mat OsdCompositor::compose(const cv::Mat& bgr, const RtTelemetryP10& telemetry,
                              std::span<const RtTrackInfo> tracks) {
    return OsdCompositor{}.render(bgr, telemetry, tracks);
}

cv::Mat OsdCompositor::render(const cv::Mat& bgr, const RtTelemetryP10& telemetry,
                             std::span<const RtTrackInfo> tracks, bool hud, bool pip) {
    cv::Mat output;
    render_into(bgr, output, telemetry, tracks, hud, pip);
    return output;
}

void OsdCompositor::render_into(const cv::Mat& bgr, cv::Mat& image,
                                const RtTelemetryP10& telemetry,
                                std::span<const RtTrackInfo> tracks, bool hud, bool pip) {
    if (bgr.empty() || bgr.dims != 2 || bgr.type() != CV_8UC3)
        throw std::invalid_argument("OSD requires a nonempty two-dimensional CV_8UC3 image");
    if (!image.empty() && reinterpret_cast<std::uintptr_t>(image.datastart) <
            reinterpret_cast<std::uintptr_t>(bgr.dataend) &&
        reinterpret_cast<std::uintptr_t>(bgr.datastart) <
            reinterpret_cast<std::uintptr_t>(image.dataend))
        throw std::invalid_argument("OSD render_into source and destination must not share storage");
    if (bgr.size() != size_) {
        size_ = bgr.size();
        mask_.release();
        static_spans_.clear();
        pip_ = {};
    }
    if (hud) cache_layout(bgr.size());
    bgr.copyTo(image);
    if (!pip) pip_ = {};
    if (!hud) {
        if (pip) render_pip(bgr, image, tracks, false);
        render_aux(image, false);
        return;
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
        // Reject contours wholly beyond one edge before clamping can turn
        // them into a spurious line along the frame border.
        int common_outside = 15;
        for (int i = 0; i < count; ++i) {
            const double x = refinement.contour_x[i], y = refinement.contour_y[i];
            if (!std::isfinite(x) || !std::isfinite(y)) { valid = false; break; }
            common_outside &= (x < 0 ? 1 : 0) | (x > 1 ? 2 : 0) |
                              (y < 0 ? 4 : 0) | (y > 1 ? 8 : 0);
            polygon[i] = {coordinate(x * (image.cols - 1), image.cols),
                          coordinate(y * (image.rows - 1), image.rows)};
        }
        if (valid && !common_outside) translucent_polygon(image, polygon.data(), count, green);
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
        glyph_format(image, {first.x, std::max(line_height, first.y - 6)}, color,
                     "#{}{}", track.id, predicted ? " PRED" : "");
    }
    for (int y = 0; y < std::min(image.rows, header_height); ++y)
        blend_span_(image.ptr<cv::Vec3b>(y), image.cols, {0, 0, 0}, 174);
    std::array<char, 32> label;
    glyph_format(image, {8, line_height}, white, "{} | Device {}",
                 qc.optical_modality == 1 ? "NBI" : "WLI", device_label(p6.ep_device_label, label));
    const int state = std::clamp(qc.withdrawal_status, 0, 2);
    const std::array<const char*, 3> states{"NORMAL", "CAUTION", "RAPID"};
    const auto status_color = state == 2 ? red : (state == 1 ? amber : green);
    const double speed = finite_nonnegative(p6.calibrated_sweep_speed);
    glyph_format(image, {8, line_height * 2}, status_color, "Sweep {:.1f} px/s | {} | NICE {}",
                 speed, states[state], refinement.nice_type == 1 ? "1" : (refinement.nice_type == 2 ? "2" : "N/A"));
    const bool calibrated = physical.scale_calibrated &&
        std::isfinite(physical.scale_mm_per_px) && physical.scale_mm_per_px > 0;
    const bool measured = calibrated && std::isfinite(physical.physical_diameter_mm) &&
        physical.physical_diameter_mm > 0;
    if (measured)
        glyph_format(image, {8, line_height * 3}, green,
                     "CALIBRATED | Diameter {:.1f} mm", physical.physical_diameter_mm);
    else
        glyph_text(image, calibrated ? "CALIBRATED | Diameter -- mm" : "UNCALIBRATED | Diameter --",
                   {8, line_height * 3}, calibrated ? green : amber);
    if (image.cols >= 80 && image.rows >= header_height + 32) {
        const int width = std::min(260, image.cols - 24);
        const cv::Rect bar(12, image.rows - 18, width, 7);
        cv::rectangle(image, bar, cv::Scalar(50, 55, 60), cv::FILLED);
        const int filled = static_cast<int>(std::lround(std::min(speed / 450.0, 1.0) * width));
        if (filled > 0) cv::rectangle(image, cv::Rect(bar.x, bar.y, filled, bar.height), status_color, cv::FILLED);
    }
    for (const auto& span : static_spans_)
        blend_span_(image.ptr<cv::Vec3b>(span.y) + span.x, span.length, span.color, span.alpha);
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
            glyph_format(image, center + labels[q], p4.radar.blind_spot_mask & (1 << q) ? amber : white,
                         "{}{:.0f}", names[q], std::min(finite_nonnegative(p4.radar.quadrant_coverage[q]), 100.0));
        glyph_text(image, "COVERAGE %", {center.x - 62, center.y - 73});
    }
    if (pip) render_pip(bgr, image, tracks, true);
    render_aux(image, true);
}

}  // namespace rt
