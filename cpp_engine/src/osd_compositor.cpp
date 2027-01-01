#include "osd_compositor.hpp"
#include "spatial_hud.hpp"
#include "phi_masker.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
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
void osd_vignette_avx2(unsigned char*, const std::uint16_t*, int) noexcept;
void osd_frost_downsample_avx2(const unsigned char*, std::size_t, std::uint64_t*, int) noexcept;
void osd_frost_box_avx2(const std::uint64_t*, std::uint64_t*, int, int, int) noexcept;
void osd_frost_horizontal_avx2(const unsigned char*, short*, int) noexcept;
void osd_frost_vertical_avx2(const short*, const short*, const unsigned char*,
                             unsigned char*, int, int) noexcept;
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
constexpr int vignette = RT_PRIVACY_VIGNETTE, frosted = RT_PRIVACY_FROSTED;
constexpr int solid = RT_PRIVACY_SOLID, privacy_off = RT_PRIVACY_OFF;
constexpr int precision = RT_HUD_PRECISION, classic = RT_HUD_CLASSIC;
const cv::Vec3b slate(42, 23, 15);  // #0F172A in BGR order.

cv::Size privacy_core(cv::Size size) {
    return {1 + (size.width - 1) / 5, 1 + (size.height - 1) / 10};
}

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

void edge_gauge(cv::Mat& image, cv::Point center, std::string_view label,
                double fraction, const cv::Scalar& color) {
    static const auto arc = [] {
        std::array<cv::Point, 31> points;
        for (int i = 0; i <= 30; ++i) {
            const double angle = (135 + 9 * i) * CV_PI / 180;
            points[i] = {cvRound(13 * std::cos(angle)), cvRound(13 * std::sin(angle))};
        }
        return points;
    }();
    const int filled = cvRound(std::min(1.0, fraction) * 30);
    for (int i = 1; i <= 30; ++i) {
        const auto a = center + arc[i - 1], b = center + arc[i];
        cv::line(image, a, b, cv::Scalar(42, 23, 15), 3, cv::LINE_8);
    }
    for (int i = 1; i <= 30; ++i)
        cv::line(image, center + arc[i - 1], center + arc[i],
                 i <= filled ? color : cv::Scalar(108, 92, 82), 1, cv::LINE_AA);
    glyph_text(image, label, center + cv::Point(-12, 30), color);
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

void OsdCompositor::set_visual_modes(int privacy_mode, int hud_style) {
    if (privacy_mode < -1 || privacy_mode > privacy_off || hud_style < -1 || hud_style > classic)
        throw std::invalid_argument("invalid OSD privacy mode or HUD style");
    if (privacy_mode != -1) privacy_mode_ = privacy_mode;
    if (hud_style != -1) hud_style_ = hud_style;
}

void OsdCompositor::reset() {
    size_ = {};
    masked_ratio_ = 0;
    feather_rows_.clear();
    feather_weights_.clear();
    frost_widths_.clear();
    frost_small_.clear();
    frost_temp_.clear();
    frost_line_.clear();
    frost_tint_.clear();
    frost_rows_.clear();
    pip_tile_.release();
    mask_.release();
    static_spans_.clear();
    pip_ = {};
    pip_map_extent_ = 0;
    aux_frame_.release();
    aux_ = {};
    aux_map_source_ = aux_map_destination_ = {};
}

void OsdCompositor::cache_vignette(cv::Size core) {
    if (!feather_rows_.empty()) return;
    // Center the aperture on the optical axis, not on the four text boxes.
    // Its opaque L4 level set passes through the innermost protected pixel.
    const auto norm4 = [](double x, double y) {
        return std::sqrt(std::sqrt(x * x * x * x + y * y * y * y));
    };
    const double cx = (size_.width - 1) * 0.5, cy = (size_.height - 1) * 0.5;
    const double ax = std::max(1.0, cx), ay = std::max(1.0, cy);
    const double radius = norm4((cx + 1 - core.width) / ax, (cy + 1 - core.height) / ay);
    const double rx = ax * radius, ry = ay * radius;
    const double fade = std::min(20.0, std::min(rx, ry) * 0.2);
    const int width = (size_.width + 1) / 2, height = (size_.height + 1) / 2;
    feather_rows_.reserve(height);
    feather_weights_.clear();
    double pixels = 0;
    for (int y = 0; y < height; ++y) {
        FeatherRow row{0, 0, feather_weights_.size()};
        for (int x = 0; x < width; ++x) {
            const double dx = cx - x, dy = cy - y;
            if (!radius || norm4(dx / ax, dy / ay) >= radius) { ++row.opaque; continue; }
            const double inner = norm4(dx / (rx - fade), dy / (ry - fade));
            if (inner <= 1) break;
            const double outer = norm4(dx / rx, dy / ry);
            const double t = (1 - outer) / (inner - outer);
            const auto gain = static_cast<std::uint16_t>(std::lround(256 * t * t * (3 - 2 * t)));
            if (gain == 256) break;
            if (gain == 0) { ++row.opaque; continue; }
            feather_weights_.insert(feather_weights_.end(), 3, gain);
            row.channels += 3;
        }
        // Mirror the transition only. On odd widths the center belongs to the left run.
        row.right_channels = std::min(row.channels, std::max(0, size_.width / 2 - row.opaque) * 3);
        for (int c = row.right_channels; c > 0; --c) {
            const auto gain = feather_weights_[row.offset + c - 1];
            feather_weights_.push_back(gain);
        }
        feather_rows_.push_back(row);
        pixels += std::min(size_.width, 2 * (row.opaque + row.channels / 3)) * (y == cy ? 1.0 : 2.0);
    }
    vignette_ratio_ = pixels / (double(size_.width) * size_.height);
}

namespace {
// Three independent 16-bit sums fit in one word: even a 32-sample box
// accumulates at most 8160 per channel. No carry can cross a lane.
void frost_downsample(const cv::Mat& roi, std::uint64_t* dst, bool simd) noexcept {
    for (int y = 0; y < roi.rows; y += 4) {
        const int height = std::min(4, roi.rows - y);
        const int pairs = simd && height == 4 ? roi.cols / 8 : 0;
        if (pairs) {
            detail::osd_frost_downsample_avx2(roi.ptr(y), roi.step[0], dst, pairs);
            dst += pairs * 2;
        }
        for (int x = pairs * 8; x < roi.cols; x += 4) {
            const int width = std::min(4, roi.cols - x), area = width * height;
            std::uint64_t pixel = 0;
            for (int c = 0; c < 3; ++c) {
                int sum = 0;
                for (int j = 0; j < height; ++j) {
                    const auto* row = roi.ptr(y + j) + x * 3;
                    for (int i = 0; i < width; ++i) sum += row[i * 3 + c];
                }
                pixel |= std::uint64_t((sum + area / 2) / area) << (16 * c);
            }
            *dst++ = pixel;
        }
    }
}

// Transpose on write. Opposite half-pixel anchors cancel over two passes;
// replicate boundary samples so tiny tiles also have unit DC gain.
void frost_box(const std::uint64_t* src, std::uint64_t* dst, int width, int height, int left, bool simd) noexcept {
    const int columns = simd ? width / 4 * 4 : 0;
    if (columns) detail::osd_frost_box_avx2(src, dst, width, height, left);
    const int right = 31 - left;
    for (int x = columns; x < width; ++x) {
        const auto load = [&](int y) { return src[std::size_t(y) * width + x]; };
        std::uint64_t sum = 0x001000100010ULL + load(0) * left;
        for (int i = 0; i < right; ++i) sum += load(std::min(i, height - 1));
        for (int y = 0; y < height; ++y) {
            sum += load(std::min(y + right, height - 1));
            dst[std::size_t(x) * height + y] = (sum >> 5) & 0x00ff00ff00ffULL;
            sum -= load(std::max(0, y - left));
        }
    }
}

// At 4x magnification the sample centers lie at 1.5, 5.5, ... . Keep the
// horizontal weights in eighths until the final vertical interpolation.
void frost_expand(unsigned char* src, int width, short* dst, int cols, bool simd) noexcept {
    const auto scalar = [&](int x) {
        const int next = (x + 2) / 4;
        const int t = ((x + 2) % 4) * 2 + 1;
        const auto* left = src + std::max(0, next - 1) * 3;
        const auto* right = src + std::min(width - 1, next) * 3;
        for (int c = 0; c < 3; ++c)
            dst[x * 3 + c] = static_cast<short>(left[c] * (8 - t) + right[c] * t);
    };
    if (simd && cols >= 18) {
        scalar(0);
        scalar(1);
        // Pad only the scratch row: the final vector may cross the last sample.
        const int blocks = (cols - 2 + 15) / 16;
        for (int i = width; i <= blocks * 4; ++i)
            std::memcpy(src + 3 * i, src + 3 * (width - 1), 3);
        detail::osd_frost_horizontal_avx2(src, dst + 6, blocks);
        return;
    }
    for (int x = 0; x < cols; ++x) scalar(x);
}
}  // namespace

void OsdCompositor::frost(const cv::Mat& input, cv::Mat output, bool right, bool lower) {
    const int w = (output.cols + 3) / 4, h = (output.rows + 3) / 4;
    auto* small = frost_small_.data();
    auto* temp = frost_temp_.data();
    frost_downsample(input, small, simd_active_);
    for (const int left : {15, 16}) {
        frost_box(small, temp, w, h, left, simd_active_);
        frost_box(temp, small, h, w, left, simd_active_);
    }
    const std::size_t pitch = std::size_t(output.cols) * 3 + 48;
    // Only the two rows bracketing the output scanline need expansion.
    auto* line = frost_line_.data();
    const auto expand = [&](int i) {
        for (int j = 0; j < w; ++j) {
            const auto pixel = *small++;
            line[3 * j] = static_cast<unsigned char>(pixel);
            line[3 * j + 1] = static_cast<unsigned char>(pixel >> 16);
            line[3 * j + 2] = static_cast<unsigned char>(pixel >> 32);
        }
        frost_expand(line, w, frost_rows_.data() + (i & 1) * pitch, output.cols, simd_active_);
    };
    int expanded = -1;
    const auto* base = frost_tint_.data() + (right ? frost_tint_.size() / 2 : 0);
    for (int row = 0; row < output.rows; ++row) {
        const int y = lower ? output.rows - 1 - row : row;
        const int width = frost_widths_[y];
        const int x = right ? output.cols - width : 0;
        const int next = (row + 2) / 4, t = ((row + 2) % 4) * 2 + 1;
        const int last = std::min(h - 1, next);
        if (last > expanded) expand(++expanded);
        const auto* upper = frost_rows_.data() + (std::max(0, next - 1) & 1) * pitch + x * 3;
        const auto* bottom = frost_rows_.data() + (last & 1) * pitch + x * 3;
        const auto* tint = base + std::size_t(y) * output.cols * 3;
        auto* bytes = output.ptr(row) + x * 3;
        const int channels = width * 3;
        if (simd_active_ && channels >= 16) {
            detail::osd_frost_vertical_avx2(upper, bottom, tint, bytes, channels, t);
        } else {
            for (int i = 0; i < channels; ++i)
                bytes[i] = static_cast<unsigned char>(tint[i] + ((upper[i] * (8 - t) + bottom[i] * t + 128) >> 8));
        }
    }
}

void OsdCompositor::apply_privacy(const cv::Mat& source, cv::Mat& image) {
    if (privacy_mode_ == frosted) image.create(source.size(), source.type());
    else source.copyTo(image);
    if (privacy_mode_ == privacy_off) { masked_ratio_ = 0; return; }
    const auto core = privacy_core(size_);
    if (privacy_mode_ == vignette) {
        cache_vignette(core);
        masked_ratio_ = vignette_ratio_;
        for (int y = 0; y < int(feather_rows_.size()); ++y) {
            const auto& row = feather_rows_[y];
            const auto attenuate = [&](unsigned char* p, const std::uint16_t* weights, int channels) {
                const int aligned = simd_active_ ? channels / 16 * 16 : 0;
                if (aligned) detail::osd_vignette_avx2(p, weights, aligned);
                for (int c = aligned; c < channels; ++c)
                    p[c] = static_cast<unsigned char>((p[c] * weights[c] + 128) >> 8);
            };
            const int sides = (image.rows - 1 - y == y) ? 1 : 2;
            for (int side = 0; side < sides; ++side) {
                auto* left = image.ptr<unsigned char>(side ? image.rows - 1 - y : y);
                auto* right = left + (image.cols - row.opaque) * 3;
                std::memset(left, 0, row.opaque * 3);
                std::memset(right, 0, row.opaque * 3);
                if (row.channels) {
                    const auto* gains = feather_weights_.data() + row.offset;
                    attenuate(left + row.opaque * 3, gains, row.channels);
                    attenuate(right - row.right_channels, gains + row.channels, row.right_channels);
                }
            }
        }
        return;
    }
    const int nx = std::min(2, image.cols), ny = std::min(2, image.rows);
    int w = core.width, h = core.height;
    if (privacy_mode_ == frosted) {
        // Include the entire ingress mosaic, not just the glyph rectangle:
        // otherwise its quantized gray blocks remain visible around the glass.
        if (frost_widths_.empty()) {
            const int rows = std::min(std::max(1, image.rows / 2), std::max(h, image.rows / 3) + 2);
            double pixels = 0;
            for (int y = 0; y < rows; ++y) {
                const int source_y = std::max(0, y - 2);
                const int span = phi_corner_span(image.cols, image.rows, source_y);
                const int width = std::max(span, source_y < h ? w : 0);
                if (!width) break;
                const int limit = y >= image.rows / 4 ? image.cols / 4 : image.cols / 2;
                frost_widths_.push_back(std::min(width + 2, std::max(w, limit)));
                pixels += frost_widths_.back();
            }
            frost_ratio_ = pixels * nx * ny / (double(image.cols) * image.rows);
            const std::size_t cols = frost_widths_.front(), height = frost_widths_.size();
            const auto small_cols = (cols + 3) / 4, small_rows = (height + 3) / 4;
            frost_small_.resize(small_cols * small_rows);
            frost_line_.resize(small_cols * 3 + 16);
            frost_temp_.resize(frost_small_.size());
            frost_rows_.resize((cols * 3 + 48) * 2);
            // Cache the 75% deep teal contribution and monochrome +/-1 grain.
            // The other 25% is folded into the bilinear normalization above.
            // Bake the one-pixel rim into the additive tint, including the
            // steps along the curved boundary. Both lower corners flip in Y.
            const auto plane = cols * height * 3;
            frost_tint_.resize(plane * 2);
            std::uint32_t seed = 1;
            for (std::size_t y = 0; y < height; ++y) {
                const int width = frost_widths_[y];
                const bool cap = y == 0 || y + 1 == height;
                const int edge = cap ? width : std::max(1, width - frost_widths_[y + 1]);
                auto* row = frost_tint_.data() + y * cols * 3;
                for (int x = 0; x < width; ++x) {
                    seed = seed * 1664525u + 1013904223u;
                    const int grain = int(seed >> 31) - int((seed >> 30) & 1);
                    const int rim = width >= 4 && height >= 4 && (!x || x >= width - edge) ? 8 : 0;
                    auto* a = row + x * 3;
                    auto* b = row + plane + (width - 1 - x) * 3;
                    a[0] = b[0] = static_cast<unsigned char>(48 + grain + rim);
                    a[1] = b[1] = static_cast<unsigned char>(42 + grain + rim);
                    a[2] = b[2] = static_cast<unsigned char>(9 + grain + rim);
                }
            }
        }
        w = frost_widths_.front();
        h = static_cast<int>(frost_widths_.size());
        masked_ratio_ = frost_ratio_;
        // Never copy the source pixels that the upsampler overwrites.
        for (int row = 0; row < image.rows; ++row) {
            const int y = std::min(row, image.rows - 1 - row);
            const int skip = y < h ? frost_widths_[y] : 0;
            const int count = image.cols - nx * skip;
            if (count) std::memcpy(image.ptr(row) + skip * 3, source.ptr(row) + skip * 3, std::size_t(count) * 3);
        }
    } else masked_ratio_ = double(w) * h * nx * ny / (double(image.cols) * image.rows);
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const cv::Rect bounds(i ? image.cols - w : 0, j ? image.rows - h : 0, w, h);
            if (privacy_mode_ == solid) image(bounds).setTo(0);
            else frost(source(bounds), image(bounds), i != 0, j != 0);
        }
    }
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

void OsdCompositor::precision_track(cv::Mat& image, const RtTrackInfo& track, cv::Point first,
                                    cv::Point last, const cv::Scalar& color, int nice, double diameter) {
    const auto ink = bgr_color(color);
    for (int y = first.y + 1; y < last.y; ++y)
        blend_span_(image.ptr<cv::Vec3b>(y) + first.x + 1, last.x - first.x - 1, ink, 20);
    const int arm = std::min({20, (last.x - first.x) / 3, (last.y - first.y) / 3});
    for (int y : {first.y, last.y}) {
        for (int x : {first.x, last.x}) {
            const int dx = x == first.x ? 1 : -1, dy = y == first.y ? 1 : -1;
            // Outline the outside only. The exposed edge and the interior retain
            // the original tissue detail between the short bracket arms.
            cv::line(image, {x - dx, y - dy}, {x + arm * dx, y - dy}, cv::Scalar(18, 11, 8));
            cv::line(image, {x - dx, y - dy}, {x - dx, y + arm * dy}, cv::Scalar(18, 11, 8));
            cv::line(image, {x, y}, {x + arm * dx, y}, color);
            cv::line(image, {x, y}, {x, y + arm * dy}, color);
        }
    }
    constexpr int height = 22, padding = 24;
    if (image.cols < padding + 16 || image.rows < height) return;
    const char* category = nice == 1 ? "NICE-1" : nice == 2 ? "NICE-2" : "POLYP";
    const auto confidence = std::isfinite(track.confidence) && track.confidence >= 0 && track.confidence <= 1
        ? cvRound(track.confidence * 100) : -1;
    // Even FLT_MAX in fixed notation fits. Drop whole fields on narrow
    // images rather than showing a truncated measurement or identifier.
    std::array<char, 96> text;
    auto* end = std::format_to(text.data(), "#{}", track.id);
    const int capacity = (image.cols - padding) / 8;
    if (end - text.data() > capacity) return;
    const auto append = [&](char* next) {
        if (next - text.data() <= capacity) end = next;
    };
    append(std::format_to(end, " {}{}", category, track.state == 2 ? " PRED" : ""));
    if (diameter > 0) append(std::format_to(end, " {:.1f}mm", diameter));
    if (confidence >= 0) append(std::format_to(end, " {}%", confidence));
    const int chars = int(end - text.data());
    const int width = chars * 8 + padding;
    const int left = std::min(first.x, image.cols - width);
    const int top = first.y >= height + 4 ? first.y - height - 4 :
        std::min(last.y + 4, image.rows - height);
    constexpr std::array<int, 8> inset{7, 5, 3, 2, 2, 1, 1, 1};
    for (int y = 0; y < height; ++y) {
        const int edge = std::min(y, height - 1 - y);
        const int pad = edge < int(inset.size()) ? inset[edge] : 0;
        auto* row = image.ptr<cv::Vec3b>(top + y) + left;
        blend_span_(row + pad, width - 2 * pad, slate, 214);
        if (edge >= 4) std::fill_n(row + 6, 3, ink);
    }
    glyph_text(image, {text.data(), std::size_t(chars)}, {left + 14, top + 19});
}

void OsdCompositor::render_pip(const cv::Mat& source, cv::Mat& output,
                             std::span<const RtTrackInfo> tracks, bool hud) {
    const bool full_hud = hud && hud_style_ == classic;
    const int top = full_hud ? header_height + 8 : 8;
    const int reserved = !hud ? 8 : !full_hud ? 58 : (radar_visible(size_) ? 180 : speed_bar_extent);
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
    // When privacy is active, sample the filtered image before drawing the HUD.
    // Stage the crop to avoid feedback if its source overlaps the destination.
    const bool staged = source.data == output.data;
    if (staged) pip_tile_.create(pip_extent, pip_extent, CV_8UC3);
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
        auto* destination = staged ? pip_tile_.ptr<unsigned char>(row) :
            output.ptr<unsigned char>(pip_.destination_roi.y + row) + pip_.destination_roi.x * 3;
        pip_vertical_(upper, second == first ? upper : lower, destination,
                      pip_extent * 3, pip_y_.weight[row]);
    }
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
    const int top = hud && hud_style_ == classic ? header_height + 8 : 8;
    const int available_height = size_.height - (!hud ? 8 : hud_style_ == classic ? 28 : 58) - top - 18;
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
    if (privacy_mode_ != privacy_off) {
        // Redact the auxiliary camera too. Include any pixel whose bilinear
        // support reaches its own protected corner, even when upsampling.
        const auto core = privacy_core(aux_frame_.size());
        int w = 0, h = 0;
        while (w < width && aux_x_.first[w] < core.width) ++w;
        while (h < height && aux_y_.first[h] < core.height) ++h;
        for (int y : {image.y, image.y + height - h})
            for (int x : {image.x, image.x + width - w})
                output(cv::Rect(x, y, w, h)).setTo(0);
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
                                std::span<const RtTrackInfo> tracks, bool hud, bool pip,
                                const SpatialHud* spatial) {
    if (bgr.empty() || bgr.dims != 2 || bgr.type() != CV_8UC3)
        throw std::invalid_argument("OSD requires a nonempty two-dimensional CV_8UC3 image");
    if (!image.empty() && reinterpret_cast<std::uintptr_t>(image.datastart) <
            reinterpret_cast<std::uintptr_t>(bgr.dataend) &&
        reinterpret_cast<std::uintptr_t>(bgr.datastart) <
            reinterpret_cast<std::uintptr_t>(image.dataend))
        throw std::invalid_argument("OSD render_into source and destination must not share storage");
    if (bgr.size() != size_) {
        size_ = bgr.size();
        feather_rows_.clear();
        frost_widths_.clear();
        mask_.release();
        static_spans_.clear();
        pip_ = {};
    }
    apply_privacy(bgr, image);
    if (!pip) pip_ = {};
    else if (privacy_mode_ != privacy_off) render_pip(image, image, tracks, hud);
    if (hud && spatial) spatial->draw(image);
    if (hud) render_hud(image, telemetry, tracks);
    if (pip && privacy_mode_ == privacy_off) render_pip(bgr, image, tracks, hud);
    if (pip_.visible) {
        if (privacy_mode_ != privacy_off) pip_tile_.copyTo(image(pip_.destination_roi));
        cv::rectangle(image, {pip_.destination_roi.x - 1, pip_.destination_roi.y - 1,
                              pip_extent + 2, pip_extent + 2}, white, 1, cv::LINE_8);
    }
    render_aux(image, hud);
}

void OsdCompositor::draw_interlock(cv::Mat& image) {
    if (image.empty()) return;
    constexpr auto message = "AI LIMITED - USE ORIGINAL OPTICAL VIEW";
    const double scale = std::min(0.72, image.cols / 760.0);
    const int height = std::max(8, cvRound(40 * scale));
    cv::rectangle(image, cv::Rect(0, 0, image.cols, height), cv::Scalar(24, 34, 146), cv::FILLED);
    cv::putText(image, message, {4, height * 3 / 4}, cv::FONT_HERSHEY_SIMPLEX, scale,
                cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
}

void OsdCompositor::render_hud(cv::Mat& image, const RtTelemetryP10& telemetry,
                               std::span<const RtTrackInfo> tracks) {
    if (hud_style_ == classic) cache_layout(size_);
    const auto& p6 = telemetry.p9.p8.p7.p6;
    const auto& physical = p6.p5.physical;
    const auto& p4 = p6.p5.p4;
    const auto& qc = p4.p2.qc;
    const auto& refinement = p4.p2.refinement;
    const bool calibrated = physical.scale_calibrated &&
        std::isfinite(physical.scale_mm_per_px) && physical.scale_mm_per_px > 0;
    const bool measured = calibrated && std::isfinite(physical.physical_diameter_mm) &&
        physical.physical_diameter_mm > 0;
    const int state = std::clamp(qc.withdrawal_status, 0, 2);
    const auto status_color = state == 2 ? red : (state == 1 ? amber : green);
    const double speed = finite_nonnegative(p6.calibrated_sweep_speed);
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
        if (valid && !common_outside) {
            if (hud_style_ == classic) translucent_polygon(image, polygon.data(), count, green);
            else for (int i = 0; i < count; ++i)
                cv::line(image, polygon[i], polygon[(i + 1) % count], green, 1, cv::LINE_AA);
        }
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
        if (hud_style_ == precision) {
            const int measured_id = refinement.mask_track_id > 0 ? refinement.mask_track_id : qc.base.primary_track_id;
            const bool paired = !predicted && track.id == measured_id;
            precision_track(image, track, first, last, color, paired ? refinement.nice_type : 0,
                            paired && measured ? physical.physical_diameter_mm : 0);
            continue;
        }
        corner_box(image, first, last, color);
        glyph_format(image, {first.x, std::max(line_height, first.y - 6)}, color,
                     "#{}{}", track.id, predicted ? " PRED" : "");
    }
    if (hud_style_ == precision) {
        if (image.cols >= 96 && image.rows >= 64) {
            edge_gauge(image, {24, image.rows - 36}, "SWP", speed / 450, status_color);
            const double clarity = finite_nonnegative(qc.base.blur_score) / 160;
            edge_gauge(image, {image.cols - 25, image.rows - 36}, "CLR", clarity,
                       qc.base.is_degraded || clarity < 0.5 ? amber : green);
        }
        return;
    }
    for (int y = 0; y < std::min(image.rows, header_height); ++y)
        blend_span_(image.ptr<cv::Vec3b>(y), image.cols, {0, 0, 0}, 174);
    std::array<char, 32> label;
    glyph_format(image, {8, line_height}, white, "{} | Device {}",
                 qc.optical_modality == 1 ? "NBI" : "WLI", device_label(p6.ep_device_label, label));
    const std::array<const char*, 3> states{"NORMAL", "CAUTION", "RAPID"};
    glyph_format(image, {8, line_height * 2}, status_color, "Sweep {:.1f} px/s | {} | NICE {}",
                 speed, states[state], refinement.nice_type == 1 ? "1" : (refinement.nice_type == 2 ? "2" : "N/A"));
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
}

}  // namespace rt
