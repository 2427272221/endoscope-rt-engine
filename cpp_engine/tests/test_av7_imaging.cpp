#include "osd_compositor.hpp"
#include "simd_color.hpp"
#include "aux_video_source.hpp"
#include <opencv2/videoio.hpp>
#include <chrono>
#include <filesystem>
#include <thread>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <new>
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
#include <malloc.h>
#include <windows.h>
#endif

// Count only the calling test thread while explicitly armed. These replacements
// retain normal new-handler/throw semantics and do not perturb concurrent media
// workers or allocation behavior in other tests.
namespace av7_alloc {
thread_local bool armed = false;
thread_local std::size_t count = 0;
void* allocate(std::size_t size, std::size_t alignment = 0) {
    if (armed) ++count;
    for (;;) {
        void* memory = nullptr;
        if (!alignment) memory = std::malloc(std::max<std::size_t>(size, 1));
        else {
#ifdef _WIN32
            memory = _aligned_malloc(std::max<std::size_t>(size, 1), alignment);
#else
            const auto bytes = std::max<std::size_t>(size, 1);
            memory = std::aligned_alloc(alignment, (bytes + alignment - 1) / alignment * alignment);
#endif
        }
        if (memory) return memory;
        const auto handler = std::get_new_handler();
        if (!handler) throw std::bad_alloc();
        handler();
    }
}
void free_aligned(void* pointer) noexcept {
#ifdef _WIN32
    _aligned_free(pointer);
#else
    std::free(pointer);
#endif
}
}

void* operator new(std::size_t n) { return av7_alloc::allocate(n); }
void* operator new[](std::size_t n) { return av7_alloc::allocate(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t n, std::align_val_t a) {
    return av7_alloc::allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return av7_alloc::allocate(n, static_cast<std::size_t>(a));
}
void operator delete(void* p, std::align_val_t) noexcept { av7_alloc::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { av7_alloc::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { av7_alloc::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { av7_alloc::free_aligned(p); }

namespace {
void require_av7(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

std::uint32_t random_byte(std::uint32_t& state) {
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    return state & 255;
}

void test_yuv_layout(int width, int height, int phase, bool reverse, bool mixed = false) {
    constexpr int guard = 17;
    const int ys = width + 5, us = (width + 1) / 2 + 3, vs = (width + 1) / 2 + 7;
    const int ds = width * 3 + 11;
    const int ch = (height + 1) / 2;
    std::vector<std::uint8_t> y(ys * height + guard * 2, 0xA7);
    std::vector<std::uint8_t> u(us * ch + guard * 2, 0xA7);
    std::vector<std::uint8_t> v(vs * ch + guard * 2, 0xA7);
    std::vector<std::uint8_t> scalar(ds * height + guard * 2, 0xA7), actual = scalar;
    // U and destination are independently oriented from Y and V.
    const bool reverse_ud = reverse != mixed;
    auto* yp = y.data() + guard + (reverse ? ys * (height - 1) : 0);
    auto* up = u.data() + guard + (reverse_ud ? us * (ch - 1) : 0);
    auto* vp = v.data() + guard + (reverse ? vs * (ch - 1) : 0);
    auto* sp = scalar.data() + guard + (reverse_ud ? ds * (height - 1) : 0);
    auto* ap = actual.data() + guard + (reverse_ud ? ds * (height - 1) : 0);
    const int sign = reverse ? -1 : 1;
    const int u_stride = reverse_ud ? -us : us, dst_stride = reverse_ud ? -ds : ds;
    std::uint32_t seed = 0x471bed35u + phase;
    for (int row = 0; row < height; ++row)
        for (int x = 0; x < width; ++x)
            yp[row * ys * sign + x] = static_cast<std::uint8_t>(
                x % 3 == 0 ? phase : (x % 3 == 1 ? 255 - phase : random_byte(seed)));
    for (int row = 0; row < ch; ++row)
        for (int x = 0; x < (width + 1) / 2; ++x) {
            up[row * u_stride + x] = static_cast<std::uint8_t>(x % 2 ? phase : random_byte(seed));
            vp[row * vs * sign + x] = static_cast<std::uint8_t>(x % 2 ? random_byte(seed) : 255 - phase);
        }
    const auto original_y = y, original_u = u, original_v = v;
    require_av7(!rt::convert_yuv420p_to_bgr24(yp, up, vp, ys * sign, u_stride, vs * sign,
        sp, dst_stride, width, height, false), "disabled YUV conversion reports SIMD activity");
    const bool active = rt::convert_yuv420p_to_bgr24(yp, up, vp, ys * sign, u_stride, vs * sign,
        ap, dst_stride, width, height);
    require_av7(active == (width >= 16 && rt::yuv_simd_supported()),
                "YUV dispatch does not report actual 16-pixel CPU/OS-safe execution");
    for (int row = 0; row < height; ++row) {
        for (int x = 0; x < width; ++x) {
            const int yy = yp[row * ys * sign + x] - 16;
            const int uu = up[row / 2 * u_stride + x / 2] - 128;
            const int vv = vp[row / 2 * vs * sign + x / 2] - 128;
            const int expected[3]{(298 * yy + 516 * uu + 128) >> 8,
                (298 * yy - 100 * uu - 208 * vv + 128) >> 8,
                (298 * yy + 409 * vv + 128) >> 8};
            for (int c = 0; c < 3; ++c) {
                const auto index = row * dst_stride + x * 3 + c;
                require_av7(sp[index] == std::clamp(expected[c], 0, 255),
                            "scalar YUV conversion violates limited-range BT.601 integer arithmetic");
                require_av7(std::abs(int(ap[index]) - sp[index]) <= 1,
                            "AVX2 YUV conversion exceeds one LSB or changes channel/tail order");
            }
        }
    }
    // Compare the entire backing store, not just the visible rows: padding and
    // both guards must survive even for odd/reversed source and destination.
    for (std::size_t i = 0; i < actual.size(); ++i)
        require_av7(std::abs(int(actual[i]) - scalar[i]) <= 1,
                    "YUV conversion overwrites destination guards or padding");
    for (int row = 0; row < height; ++row)
        for (int x = width * 3; x < ds; ++x)
            require_av7(actual[guard + row * ds + x] == 0xA7 &&
                        scalar[guard + row * ds + x] == 0xA7, "YUV row padding was overwritten");
    for (int i = 0; i < guard; ++i)
        require_av7(actual[i] == 0xA7 && actual[actual.size() - 1 - i] == 0xA7 &&
                    scalar[i] == 0xA7 && scalar[scalar.size() - 1 - i] == 0xA7,
                    "YUV output end guard was overwritten");
    require_av7(y == original_y && u == original_u && v == original_v,
                "YUV conversion modifies source planes");
}

void test_yuv_conversion() {
    for (const auto size : {cv::Size(561, 481), cv::Size(15, 9), cv::Size(7, 5)})
        for (bool reverse : {false, true})
            test_yuv_layout(size.width, size.height, 97, reverse, true);
    for (int width : {1, 2, 7, 8, 15, 16, 17, 31, 32, 33, 47, 48, 49})
        for (int height : {1, 2, 3, 7})
            for (bool reverse : {false, true})
                test_yuv_layout(width, height, (width * 17 + height * 29) & 255, reverse);
    for (int value = 0; value <= 255; ++value)
        test_yuv_layout(35, 3, value, value % 2 != 0);
    const std::array<int, 12> levels{0, 1, 15, 16, 17, 127, 128, 129, 235, 240, 254, 255};
    std::array<std::uint8_t, 16> y;
    std::array<std::uint8_t, 8> u, v;
    std::array<std::uint8_t, 48> scalar, vector;
    for (int yy : levels) for (int uu : levels) for (int vv : levels) {
        y.fill(static_cast<std::uint8_t>(yy));
        u.fill(static_cast<std::uint8_t>(uu)); v.fill(static_cast<std::uint8_t>(vv));
        rt::convert_yuv420p_to_bgr24(y.data(), u.data(), v.data(), 16, 8, 8,
            scalar.data(), 48, 16, 1, false);
        rt::convert_yuv420p_to_bgr24(y.data(), u.data(), v.data(), 16, 8, 8,
            vector.data(), 48, 16, 1, true);
        const int expected[3]{(298 * (yy - 16) + 516 * (uu - 128) + 128) >> 8,
            (298 * (yy - 16) - 100 * (uu - 128) - 208 * (vv - 128) + 128) >> 8,
            (298 * (yy - 16) + 409 * (vv - 128) + 128) >> 8};
        for (int i = 0; i < 48; ++i)
            require_av7(scalar[i] == std::clamp(expected[i % 3], 0, 255) &&
                        std::abs(int(vector[i]) - scalar[i]) <= 1,
                        "YUV extreme/neutral input clips, rounds or interleaves incorrectly");
    }
    if (cv::useOptimized())
        require_av7(rt::yuv_simd_supported() == cv::checkHardwareSupport(CV_CPU_AVX2),
                    "YUV CPU/OS feature gate disagrees with independent detection");
}

#ifdef _WIN32
class GuardedYuvBuffer {
public:
    GuardedYuvBuffer() {
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        page_ = info.dwPageSize;
        data_ = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, page_ * 2,
            MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
        if (!data_) throw std::runtime_error("cannot allocate YUV guard-page fixture");
        DWORD previous;
        if (!VirtualProtect(data_ + page_, page_, PAGE_NOACCESS, &previous)) {
            VirtualFree(data_, 0, MEM_RELEASE);
            throw std::runtime_error("cannot protect YUV guard-page fixture");
        }
    }
    ~GuardedYuvBuffer() { VirtualFree(data_, 0, MEM_RELEASE); }
    GuardedYuvBuffer(const GuardedYuvBuffer&) = delete;
    GuardedYuvBuffer& operator=(const GuardedYuvBuffer&) = delete;
    std::uint8_t* ending(std::size_t bytes) { return data_ + page_ - bytes; }
private:
    std::uint8_t* data_ = nullptr;
    std::size_t page_ = 0;
};

void test_yuv_guard_pages() {
    GuardedYuvBuffer y_memory, u_memory, v_memory, dst_memory;
    std::array<std::uint8_t, 49 * 3 * 3> expected;
    for (int width = 1; width <= 49; ++width) for (int height : {1, 3}) {
        const int cw = (width + 1) / 2, ch = (height + 1) / 2;
        auto* y = y_memory.ending(width * height);
        auto* u = u_memory.ending(cw * ch);
        auto* v = v_memory.ending(cw * ch);
        auto* dst = dst_memory.ending(width * height * 3);
        for (int i = 0; i < width * height; ++i) y[i] = static_cast<std::uint8_t>(i * 71 + 17);
        for (int i = 0; i < cw * ch; ++i) {
            u[i] = static_cast<std::uint8_t>(i * 43 + 255);
            v[i] = static_cast<std::uint8_t>(i * 17 + 128);
        }
        rt::convert_yuv420p_to_bgr24(y, u, v, width, cw, cw, expected.data(), width * 3,
            width, height, false);
        rt::convert_yuv420p_to_bgr24(y, u, v, width, cw, cw, dst, width * 3,
            width, height, true);
        for (int i = 0; i < width * height * 3; ++i)
            require_av7(std::abs(int(dst[i]) - expected[i]) <= 1,
                        "guarded YUV row conversion changes vector blocks or odd tails");
    }
}
#endif

RtTrackInfo av7_track() {
    RtTrackInfo track{};
    track.id = 7; track.state = 1; track.observed = 1;
    track.x1 = 210; track.x2 = 270; track.y1 = 200; track.y2 = 260;
    return track;
}

void test_contour_pixel_parity() {
    cv::Mat source(480, 560, CV_8UC3, cv::Scalar(13, 90, 243));
    const cv::Vec3b ink(110, 235, 100);
    std::uint32_t seed = 0x3189fed7;
    for (int variant = 0; variant < 16; ++variant) {
        RtTelemetryP10 telemetry{};
        rt::OsdCompositor compositor(false);
        auto expected = compositor.render(source, telemetry, {}, true, false);
        auto& contour = telemetry.p9.p8.p7.p6.p5.p4.p2.refinement;
        contour.contour_count = variant < 3 ? 4 : RT_MAX_CONTOUR_POINTS;
        std::array<cv::Point, RT_MAX_CONTOUR_POINTS> points;
        for (int i = 0; i < contour.contour_count; ++i) {
            const int x = variant < 3 ? (i == 0 || i == 3 ? 40 : 260) : 40 + random_byte(seed) % 220;
            const int y = variant < 3 ? (i < 2 ? 110 : 300) : 110 + random_byte(seed) % 190;
            contour.contour_x[i] = float(x) / (source.cols - 1);
            contour.contour_y[i] = float(y) / (source.rows - 1);
            points[i] = {int(std::lround(double(contour.contour_x[i]) * (source.cols - 1))),
                         int(std::lround(double(contour.contour_y[i]) * (source.rows - 1)))};
        }
        if (variant == 1) { std::swap(points[1], points[2]);
            std::swap(contour.contour_x[1], contour.contour_x[2]);
            std::swap(contour.contour_y[1], contour.contour_y[2]); }
        if (variant == 2) { points[2] = points[1];
            contour.contour_x[2] = contour.contour_x[1];
            contour.contour_y[2] = contour.contour_y[1]; }
        const cv::Mat vertices_mat(contour.contour_count, 1, CV_32SC2, points.data());
        const auto bounds = cv::boundingRect(vertices_mat);
        cv::Mat mask(bounds.size(), CV_8UC1, cv::Scalar(0));
        const auto* vertices = points.data();
        cv::fillPoly(mask, &vertices, &contour.contour_count, 1, cv::Scalar(255), cv::LINE_AA, 0, -bounds.tl());
        for (int y = 0; y < mask.rows; ++y)
            for (int x = 0; x < mask.cols; ++x) {
                const int alpha = (mask.at<unsigned char>(y, x) * 56 + 127) / 255;
                auto& pixel = expected.at<cv::Vec3b>(bounds.y + y, bounds.x + x);
                for (int c = 0; c < 3; ++c)
                    pixel[c] = static_cast<unsigned char>((pixel[c] * (256 - alpha) + ink[c] * alpha + 128) >> 8);
            }
        cv::polylines(expected, &vertices, &contour.contour_count, 1, true, cv::Scalar(110, 235, 100), 1, cv::LINE_AA);
        const auto actual = compositor.render(source, telemetry, {}, true, false);
        require_av7(cv::norm(actual, expected, cv::NORM_INF) == 0,
                    "fixed scanline contour changes OpenCV AA fill/outline pixels");
    }
}

class CountingMatAllocator final : public cv::MatAllocator {
public:
    explicit CountingMatAllocator(cv::MatAllocator* base) : base_(base) {}
    cv::UMatData* allocate(int dims, const int* sizes, int type, void* data,
        std::size_t* steps, cv::AccessFlag access, cv::UMatUsageFlags usage) const override {
        if (armed) ++count;
        return base_->allocate(dims, sizes, type, data, steps, access, usage);
    }
    bool allocate(cv::UMatData* data, cv::AccessFlag access, cv::UMatUsageFlags usage) const override {
        if (armed) ++count;
        return base_->allocate(data, access, usage);
    }
    void deallocate(cv::UMatData* data) const override { base_->deallocate(data); }
    mutable std::size_t count = 0;
    bool armed = false;
private:
    cv::MatAllocator* base_;
};

void test_aux_and_warmed_render() {
    cv::Mat owner(486, 568, CV_8UC3, cv::Scalar(13, 90, 243));
    const auto source = owner(cv::Rect(3, 2, 560, 480));
    const auto original = owner.clone();
    cv::Mat aux(97, 163, CV_8UC3, cv::Scalar(189, 47, 21));
    rt::OsdCompositor compositor;
    compositor.set_aux_frame(aux);
    aux.setTo(cv::Scalar(0, 0, 0));
    auto track = av7_track();
    RtTelemetryP10 telemetry{};
    auto& contour = telemetry.p9.p8.p7.p6.p5.p4.p2.refinement;
    contour.contour_count = 4;
    const float xs[4]{0.1f, 0.4f, 0.5f, 0.2f}, ys[4]{0.3f, 0.35f, 0.65f, 0.6f};
    std::copy_n(xs, 4, contour.contour_x); std::copy_n(ys, 4, contour.contour_y);
    cv::Mat output;
    compositor.render_into(source, output, telemetry, std::span(&track, 1));
    const auto state = compositor.aux_diagnostics();
    const auto pip = compositor.pip_diagnostics();
    require_av7(state.visible && state.source_size == aux.size() && pip.visible &&
        (state.destination_roi & pip.destination_roi).empty() &&
        (state.label_roi & pip.destination_roi).empty() && state.destination_roi.x < source.cols / 2 &&
        state.destination_roi.y >= 82, "AUX panel is absent or overlaps the safe HUD/lesion PiP region");
    require_av7(output.at<cv::Vec3b>(state.destination_roi.tl()) == cv::Vec3b(189, 47, 21),
                "AUX feed is missing, resampled incorrectly, or aliases setter input");
    bool label_ink = false;
    for (int y = state.label_roi.y; y < state.label_roi.br().y; ++y)
        for (int x = state.label_roi.x; x < state.label_roi.br().x; ++x)
            label_ink |= output.at<cv::Vec3b>(y, x) == cv::Vec3b(235, 240, 245);
    require_av7(label_ink, "AUX FEED label has no visible glyph pixels");
    rt::OsdCompositor scalar_aux(false);
    cv::Mat gradient(97, 163, CV_8UC3);
    for (int y = 0; y < gradient.rows; ++y)
        for (int x = 0; x < gradient.cols; ++x)
            gradient.at<cv::Vec3b>(y, x) = {static_cast<unsigned char>(x + y),
                static_cast<unsigned char>(x * 7), static_cast<unsigned char>(y * 11)};
    compositor.set_aux_frame(gradient);
    scalar_aux.set_aux_frame(gradient);
    compositor.render_into(source, output, telemetry, std::span(&track, 1));
    const auto scalar_output = scalar_aux.render(source, telemetry, std::span(&track, 1));
    require_av7(cv::norm(output, scalar_output, cv::NORM_INF) == 0,
                "SIMD auxiliary compositor differs from scalar on resampled pixels");
    rt::OsdCompositor noaux;
    const auto reference = noaux.render(source, telemetry, std::span(&track, 1));
    require_av7(cv::norm(output(pip.destination_roi), reference(pip.destination_roi), cv::NORM_INF) == 0,
                "AUX feed modifies the lesion PiP");

    auto* previous_allocator = cv::Mat::getDefaultAllocator();
    CountingMatAllocator allocator(previous_allocator);
    struct Restore {
        cv::MatAllocator* allocator;
        ~Restore() { av7_alloc::armed = false; cv::Mat::setDefaultAllocator(allocator); }
    } restore{previous_allocator};
    cv::Mat::setDefaultAllocator(&allocator);
    // Warm all layout/font/resample routes before measuring the hot path.
    for (int i = 0; i < 3; ++i)
        compositor.render_into(source, output, telemetry, std::span(&track, 1));
    auto* storage = output.data;
    av7_alloc::count = 0; av7_alloc::armed = true; allocator.armed = true;
    for (int i = 0; i < 16; ++i) {
        track.x1 += 0.5f; track.x2 += 0.5f;
        contour.contour_x[0] += 0.001f;
        telemetry.p9.p8.p7.p6.calibrated_sweep_speed = float(i * 23);
        compositor.render_into(source, output, telemetry, std::span(&track, 1));
    }
    av7_alloc::armed = false; allocator.armed = false;
    require_av7(av7_alloc::count == 0 && allocator.count == 0 && output.data == storage,
                "warmed render_into allocates host/image heap storage");
    require_av7(cv::norm(owner, original, cv::NORM_INF) == 0,
                "render_into modifies its strided source");
    const auto retained = compositor.render(source, telemetry, std::span(&track, 1));
    const auto snapshot = retained.clone();
    compositor.render_into(source, output, telemetry, {}, false, false);
    require_av7(cv::norm(retained, snapshot, cv::NORM_INF) == 0,
                "legacy render no longer returns independent image storage");
    cv::Mat narrow(480, 260, CV_8UC3, cv::Scalar(0, 0, 0));
    track.x1 = 80; track.x2 = 120;
    compositor.render_into(narrow, output, telemetry, std::span(&track, 1));
    require_av7(compositor.pip_diagnostics().visible && !compositor.aux_diagnostics().visible,
                "narrow AUX panel overlaps the preferred lesion PiP");
    compositor.set_aux_frame({});
    compositor.render_into(source, output, telemetry, {}, false, false);
    require_av7(!compositor.aux_diagnostics().visible && cv::norm(source, output, cv::NORM_INF) == 0,
                "clearing AUX feed leaves stale pixels or diagnostics");
}
}  // namespace

void test_av7_aux_video() {
    const auto id = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = std::filesystem::temp_directory_path() / ("rt-av7-aux-" + std::to_string(id) + ".avi");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() { std::error_code error; std::filesystem::remove(path, error); }
    } cleanup{path};
    cv::VideoWriter writer(path.string(), cv::VideoWriter::fourcc('F','F','V','1'), 25, {96, 80});
    require_av7(writer.isOpened(), "auxiliary loop fixture encoder unavailable");
    writer.write(cv::Mat(80, 96, CV_8UC3, cv::Scalar(30, 30, 30)));
    writer.write(cv::Mat(80, 96, CV_8UC3, cv::Scalar(180, 180, 180)));
    writer.release();
    rt::AuxiliaryVideoSource source;
    source.open(path.string());
    require_av7(source.active() && source.sample(1'000'000).at<cv::Vec3b>(0, 0)[0] == 30,
                "auxiliary source must normalize to the first main-source PTS");
    const auto expect = [&](std::int64_t pts, int value) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        do {
            const auto frame = source.sample(pts);
            if (!frame.empty() && frame.at<cv::Vec3b>(0, 0)[0] == value) return;
            std::this_thread::yield();
        } while (std::chrono::steady_clock::now() < deadline);
        throw std::runtime_error("auxiliary video did not follow the main PTS across an EOF loop");
    };
    expect(1'040'000, 180);
    expect(1'080'000, 30);
    expect(1'120'000, 180);
    // Large main-clock jumps skip entire known loops; never replay them in a spin.
    expect(81'000'000, 30);
    source.close();
    require_av7(!source.active() && source.sample(81'040'000).empty(),
                "closing auxiliary source must wake its parked decoder and clear samples");
}

void test_av7_imaging() {
    test_yuv_conversion();
#ifdef _WIN32
    test_yuv_guard_pages();
#endif
    test_contour_pixel_parity();
    test_aux_and_warmed_render();
}
