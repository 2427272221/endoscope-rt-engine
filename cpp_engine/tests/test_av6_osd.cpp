#include "osd_compositor.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace rt::detail {
void osd_blend_avx2(cv::Vec3b*, int, const cv::Vec3b&, int) noexcept;
void osd_pip_vertical_avx2(const short*, const short*, unsigned char*, int, int) noexcept;
void osd_pip_horizontal_avx2(const unsigned char*, short*, const int*, const int*,
                             const int*, const int*, const int*, int) noexcept;
}  // namespace rt::detail

namespace {
void require_osd6(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void fill_pixels(cv::Mat& image) {
    unsigned int state = 0x6314a90d;
    for (int y = 0; y < image.rows; ++y) {
        auto* row = image.ptr<unsigned char>(y);
        for (int x = 0; x < image.cols * 3; ++x) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            row[x] = static_cast<unsigned char>(state);
        }
    }
}

RtTrackInfo osd6_track(float center_x, float center_y, float extent) {
    RtTrackInfo track{};
    track.id = 31;
    track.state = 1;
    track.observed = 1;
    const float half = (extent - 0.25f) / 3.2f;
    track.x1 = center_x - half;
    track.x2 = center_x + half;
    track.y1 = center_y - half;
    track.y2 = center_y + half;
    return track;
}

RtTelemetryP10 osd6_telemetry() {
    RtTelemetryP10 telemetry{};
    auto& p6 = telemetry.p9.p8.p7.p6;
    std::memcpy(p6.ep_device_label, "AV6", 4);
    p6.calibrated_sweep_speed = 237.5f;
    auto& p4 = p6.p5.p4;
    p4.p2.qc.withdrawal_status = 1;
    p4.p2.refinement.contour_count = 4;
    const std::array<float, 4> xs{0.03f, 0.89f, 0.91f, 0.04f};
    const std::array<float, 4> ys{0.22f, 0.27f, 0.75f, 0.71f};
    std::copy(xs.begin(), xs.end(), p4.p2.refinement.contour_x);
    std::copy(ys.begin(), ys.end(), p4.p2.refinement.contour_y);
    const std::array<float, 4> coverage{29, 53, 87, 100};
    std::copy(coverage.begin(), coverage.end(), p4.radar.quadrant_coverage);
    p4.radar.blind_spot_mask = 4;
    return telemetry;
}

void test_dispatch_and_toggles() {
    const bool supported = rt::OsdCompositor::simd_supported();
    if (cv::useOptimized())
        require_osd6(supported == cv::checkHardwareSupport(CV_CPU_AVX2),
                     "OSD dispatch disagrees with independently detected CPU/OS AVX2 support");
    rt::OsdCompositor compositor;
    require_osd6(compositor.simd_enabled() && compositor.simd_active() == supported,
                 "OSD does not enable AVX2 by default only on supported CPUs/OSes");
    compositor.set_simd_enabled(false);
    compositor.reset();
    require_osd6(!compositor.simd_enabled() && !compositor.simd_active(),
                 "OSD reset loses explicitly disabled SIMD configuration");
    cv::Mat source(19, 25, CV_8UC3);
    fill_pixels(source);
    const RtTelemetryP10 telemetry{};
    const auto scalar = compositor.render(source, telemetry, {}, true, false);
    compositor.set_simd_enabled(true);
    require_osd6(compositor.simd_enabled() && compositor.simd_active() == supported,
                 "runtime SIMD enable bypasses the hardware/OS gate");
    const auto dispatched = compositor.render(source, telemetry, {}, true, false);
    require_osd6(cv::norm(scalar, dispatched, cv::NORM_INF) == 0,
                 "changing CPU dispatch changes HUD pixels");
    rt::OsdCompositor disabled(false);
    require_osd6(!disabled.simd_enabled() && !disabled.simd_active(),
                 "OSD constructor cannot force scalar operation");
}

void test_blend_alpha_and_tails() {
    if (!rt::OsdCompositor::simd_supported()) return;
    std::array<cv::Vec3b, 37> actual, expected;
    for (int count = 0; count <= 33; ++count) {
        for (int alpha = 0; alpha <= 256; ++alpha) {
            const cv::Vec3b color(static_cast<unsigned char>(alpha * 19),
                                 static_cast<unsigned char>(255 - alpha),
                                 static_cast<unsigned char>(alpha * 73 + 29));
            for (int i = 0; i < int(actual.size()); ++i)
                actual[i] = cv::Vec3b(static_cast<unsigned char>(i * 71 + alpha),
                                      static_cast<unsigned char>(255 - i * 13),
                                      static_cast<unsigned char>(i * 47 + 123));
            expected = actual;
            for (int i = 1; i <= count; ++i)
                for (int c = 0; c < 3; ++c)
                    expected[i][c] = static_cast<unsigned char>((expected[i][c] * (256 - alpha) +
                                                                color[c] * alpha + 128) >> 8);
            rt::detail::osd_blend_avx2(actual.data() + 1, count, color, alpha);
            for (std::size_t i = 0; i < actual.size(); ++i)
                require_osd6(actual[i] == expected[i],
                             "AVX2 BGR blend changes rounding, channel phase, tail, or guard bytes");
        }
    }
}

#ifdef _WIN32
class GuardedEnd {
public:
    GuardedEnd() {
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        page_ = info.dwPageSize;
        memory_ = static_cast<unsigned char*>(VirtualAlloc(nullptr, page_ * 2,
            MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        if (!memory_) throw std::runtime_error("cannot allocate OSD guard-page fixture");
        DWORD old = 0;
        if (!VirtualProtect(memory_ + page_, page_, PAGE_NOACCESS, &old)) {
            VirtualFree(memory_, 0, MEM_RELEASE);
            throw std::runtime_error("cannot protect OSD guard-page fixture");
        }
    }
    ~GuardedEnd() { VirtualFree(memory_, 0, MEM_RELEASE); }
    GuardedEnd(const GuardedEnd&) = delete;
    GuardedEnd& operator=(const GuardedEnd&) = delete;
    unsigned char* end() const noexcept { return memory_ + page_; }
private:
    unsigned char* memory_ = nullptr;
    std::size_t page_ = 0;
};

void test_guarded_vector_boundaries() {
    if (!rt::OsdCompositor::simd_supported()) return;
    GuardedEnd blend, first_row, second_row, destination;
    const cv::Vec3b color(255, 17, 129);
    for (int count = 0; count <= 33; ++count) {
        auto* pixels = reinterpret_cast<cv::Vec3b*>(blend.end() - count * 3);
        for (int alpha : {0, 1, 56, 128, 174, 255, 256}) {
            std::fill_n(pixels, count, cv::Vec3b(255, 129, 0));
            rt::detail::osd_blend_avx2(pixels, count, color, alpha);
            for (int x = 0; x < count; ++x) {
                const cv::Vec3b background(255, 129, 0);
                for (int c = 0; c < 3; ++c)
                    require_osd6(pixels[x][c] == (background[c] * (256 - alpha) + color[c] * alpha + 128) / 256,
                                 "guard-page BGR blend differs from scalar arithmetic");
            }
        }
        const int extent = count + 2;
        auto* raw = blend.end() - extent * 3;
        for (int c = 0; c < extent * 3; ++c) raw[c] = static_cast<unsigned char>(c * 79 + 31);
        std::array<int, 33> first{}, second{}, first_shift{}, second_shift{}, weights{};
        for (int c = 0; c < count; ++c) {
            const int first_pixel = (c * 7 + extent - 1) % extent;
            const int second_pixel = std::min(first_pixel + 1, extent - 1);
            first_shift[c] = first_pixel == extent - 1 ? 8 : 0;
            second_shift[c] = second_pixel == extent - 1 ? 8 : 0;
            first[c] = first_pixel * 3 - first_shift[c] / 8;
            second[c] = second_pixel * 3 - second_shift[c] / 8;
            weights[c] = (c * 349) % 2049;
        }
        auto* horizontal = reinterpret_cast<short*>(destination.end() - count * 3 * sizeof(short));
        rt::detail::osd_pip_horizontal_avx2(raw, horizontal, first.data(), second.data(),
                                           first_shift.data(), second_shift.data(), weights.data(), count);
        for (int c = 0; c < count; ++c) {
            const auto* a = raw + first[c] + first_shift[c] / 8;
            const auto* b = raw + second[c] + second_shift[c] / 8;
            for (int channel = 0; channel < 3; ++channel)
                require_osd6(horizontal[c * 3 + channel] ==
                    (a[channel] * 2048 + (int(b[channel]) - a[channel]) * weights[c]) / 16,
                    "guard-page horizontal PiP gather changes channel order, rounding, or tails");
        }
        auto* upper = reinterpret_cast<short*>(first_row.end() - count * sizeof(short));
        auto* lower = reinterpret_cast<short*>(second_row.end() - count * sizeof(short));
        auto* output = destination.end() - count;
        for (int c = 0; c < count; ++c) {
            upper[c] = static_cast<short>((c * 997 + 32640) % 32641);
            lower[c] = static_cast<short>((c * 379 + 8192) % 32641);
        }
        for (int weight : {0, 1, 511, 1024, 1537, 2047, 2048}) {
            rt::detail::osd_pip_vertical_avx2(upper, lower, output, count, weight);
            for (int c = 0; c < count; ++c)
                require_osd6(output[c] == ((((2048 - weight) * upper[c] >> 16) +
                                            (weight * lower[c] >> 16) + 2) >> 2),
                             "guard-page PiP resampling differs from scalar arithmetic");
        }
    }
}
#endif

void test_strided_hud_and_pip_parity() {
    const auto telemetry = osd6_telemetry();
    for (int width : {1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 559, 560, 561, 567}) {
        const int height = width < 100 ? 81 : 480;
        cv::Mat owner(height + 3, width + 7, CV_8UC3);
        fill_pixels(owner);
        const auto original = owner.clone();
        const auto source = owner(cv::Rect(2, 1, width, height));
        require_osd6(!source.isContinuous(), "AV6 OSD stride fixture is not strided");
        auto track = osd6_track(width * 0.4f, height * 0.5f, 65);
        rt::OsdCompositor scalar(false), dispatched(true);
        for (const auto flags : {std::array<bool, 2>{true, true}, {true, false},
                                 {false, true}, {false, false}}) {
            const auto reference = scalar.render(source, telemetry, std::span(&track, 1), flags[0], flags[1]);
            const auto output = dispatched.render(source, telemetry, std::span(&track, 1), flags[0], flags[1]);
            require_osd6(cv::norm(output, reference, cv::NORM_INF) <= 1,
                         "dispatched HUD/PiP exceeds one LSB from scalar on strided/tail input");
            require_osd6(output.data != source.data && cv::norm(owner, original, cv::NORM_INF) == 0,
                         "AVX2 HUD/PiP aliases or modifies strided source storage");
            const auto& first = scalar.pip_diagnostics();
            const auto& second = dispatched.pip_diagnostics();
            require_osd6(first.visible == second.visible && first.source_roi == second.source_roi &&
                         first.destination_roi == second.destination_roi,
                         "CPU dispatch changes PiP tracking/crop selection");
        }
    }
}

void test_padded_render_into() {
    rt::OsdCompositor scalar(false), dispatched(true);
    const RtTelemetryP10 telemetry{};
    auto track = osd6_track(560, 480, 16);
    track.x1 = 556; track.y1 = 476;
    track.x2 = 1000000; track.y2 = 1000000;
    for (const auto size : {cv::Size(561, 481), cv::Size(15, 9), cv::Size(7, 5)}) {
        const int row_bytes = size.width * 3;
        const int src_step = row_bytes + 10, dst_step = row_bytes + 14;
        std::vector<unsigned char> source_bytes(src_step * size.height + 2, 0xA7);
        std::vector<unsigned char> output_bytes(dst_step * size.height + 2, 0xB9);
        cv::Mat source(size, CV_8UC3, source_bytes.data() + 1, src_step);
        cv::Mat output(size, CV_8UC3, output_bytes.data() + 1, dst_step);
        fill_pixels(source);
        const auto original = source_bytes;
        const auto expected = scalar.render(source.clone(), telemetry, std::span(&track, 1));
        dispatched.render_into(source, output, telemetry, std::span(&track, 1));
        require_osd6(source_bytes == original && output.data == output_bytes.data() + 1 &&
                     output_bytes.front() == 0xB9 && output_bytes.back() == 0xB9,
                     "render_into modifies source, replaces caller storage or overwrites guards");
        for (int y = 0; y < size.height; ++y) {
            const auto* row = output.ptr(y);
            require_osd6(std::equal(row, row + row_bytes, expected.ptr(y)) &&
                         std::all_of(row + row_bytes, row + dst_step, [](auto b) { return b == 0xB9; }),
                         "padded OSD row differs from packed pixels or clobbers padding");
        }
        for (int c = 0; c < 3; ++c)
            require_osd6(output.ptr(0)[c] == (source.ptr(0)[c] * 82 + 128) / 256,
                         "top-left HUD pixel must use the fixed-point header alpha");
        const auto& pip = dispatched.pip_diagnostics();
        if (size.width == 561) {
            const cv::Rect crop(553, 473, 8, 8);
            require_osd6(pip.visible && pip.source_roi == crop, "edge PiP must crop the visible box");
            cv::Mat zoom;
            cv::resize(source(crop), zoom, {144, 144}, 0, 0, cv::INTER_LINEAR);
            require_osd6(cv::norm(output(pip.destination_roi), zoom, cv::NORM_INF) <= 1,
                         "clipped PiP samples padding instead of the last BGR pixel");
        } else {
            require_osd6(!pip.visible && pip.source_roi.empty(), "tiny OSD retains previous PiP");
        }
    }
}

void test_overlay_clipping() {
    cv::Mat source(240, 260, CV_8UC3, cv::Scalar(9, 17, 31));
    rt::OsdCompositor compositor;
    RtTelemetryP10 telemetry{};
    auto track = osd6_track(130, 120, 64);
    const auto tracks = std::span(&track, 1);
    const auto hud = compositor.render(source, telemetry, tracks);
    require_osd6(!compositor.pip_diagnostics().visible &&
                 hud.at<cv::Vec3b>(223, 195) == cv::Vec3b(50, 55, 60),
                 "PiP must not overwrite the speed bar on short frames without a radar");
    auto& contour = telemetry.p9.p8.p7.p6.p5.p4.p2.refinement;
    contour.contour_count = 3;
    contour.contour_x[0] = -0.4f; contour.contour_y[0] = 0.5f;
    contour.contour_x[1] = -0.1f; contour.contour_y[1] = 0.6f;
    contour.contour_x[2] = -0.3f; contour.contour_y[2] = 0.8f;
    const auto clipped = compositor.render(source, telemetry, tracks);
    require_osd6(cv::norm(hud, clipped, cv::NORM_INF) == 0,
                 "a fully off-frame contour draws a line along the frame edge");
    contour.contour_x[1] = 0.2f;
    const auto partial = compositor.render(source, telemetry, tracks);
    require_osd6(partial.at<cv::Vec3b>(150, 10) != hud.at<cv::Vec3b>(150, 10),
                 "a contour crossing the frame edge must retain its visible fill");
    (void)compositor.render(source, telemetry, tracks, false, true);
    require_osd6(compositor.pip_diagnostics().visible, "HUD-free PiP reserves an invisible speed bar");
}

void test_cached_bilinear_maps() {
    cv::Mat owner(486, 568, CV_8UC3);
    fill_pixels(owner);
    const auto source = owner(cv::Rect(3, 2, 560, 480));
    const RtTelemetryP10 telemetry{};
    rt::OsdCompositor scalar(false), dispatched(true);
    for (int extent : {1, 2, 3, 7, 8, 9, 63, 64, 65, 143, 144, 145, 240, 479}) {
        for (int movement = 0; movement < 3; ++movement) {
            dispatched.set_simd_enabled(movement != 1);
            auto track = osd6_track(180.0f + movement * 13, 220.0f + movement * 7, float(extent));
            const auto reference = scalar.render(source, telemetry, std::span(&track, 1), false, true);
            const auto output = dispatched.render(source, telemetry, std::span(&track, 1), false, true);
            const auto& state = dispatched.pip_diagnostics();
            require_osd6(state.visible, "valid lesion has no bilinear PiP");
            cv::Mat expected;
            cv::resize(source(state.source_roi), expected, {144, 144}, 0, 0, cv::INTER_LINEAR);
            require_osd6(cv::norm(output(state.destination_roi), expected, cv::NORM_INF) <= 1,
                         "cached bilinear maps drift more than one LSB from OpenCV INTER_LINEAR");
            require_osd6(cv::norm(output, reference, cv::NORM_INF) == 0,
                         "scalar and vector cached bilinear resampling disagree");
        }
    }
    const auto retained = dispatched.render(source, telemetry, {}, false, false);
    const auto snapshot = retained.clone();
    dispatched.reset();
    auto track = osd6_track(420, 330, 65);
    (void)dispatched.render(source, telemetry, std::span(&track, 1));
    require_osd6(cv::norm(retained, snapshot, cv::NORM_INF) == 0,
                 "cached PiP buffers overwrite a previously returned owned frame");
}
}  // namespace

void test_av6_osd() {
    test_dispatch_and_toggles();
    test_blend_alpha_and_tails();
#ifdef _WIN32
    test_guarded_vector_boundaries();
#endif
    test_strided_hud_and_pip_parity();
    test_padded_render_into();
    test_overlay_clipping();
    test_cached_bilinear_maps();
}
