#include "osd_compositor.hpp"

#include <opencv2/imgproc.hpp>

#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>

namespace {
void require_osd(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

RtTrackInfo confirmed_track(int id, float x, float y) {
    RtTrackInfo track{};
    track.id = id;
    track.state = 1;
    track.observed = 1;
    track.x1 = x - 20; track.y1 = y - 20;
    track.x2 = x + 20; track.y2 = y + 20;
    return track;
}

void require_center(const rt::OsdCompositor& compositor, double x, double y, const char* message) {
    const auto& pip = compositor.pip_diagnostics();
    require_osd(pip.visible && std::abs(pip.smoothed_center.x - x) < 1e-9 &&
                std::abs(pip.smoothed_center.y - y) < 1e-9, message);
}

void test_fixed_point_blending() {
    const cv::Vec3b background(13, 90, 243);
    const cv::Vec3b foreground(110, 235, 100);
    cv::Mat source(480, 560, CV_8UC3, cv::Scalar(background[0], background[1], background[2]));
    RtTelemetryP10 telemetry{};
    auto& contour = telemetry.p9.p8.p7.p6.p5.p4.p2.refinement;
    contour.contour_count = 4;
    const std::array<float, 4> xs{0.2f, 0.4f, 0.4f, 0.2f};
    const std::array<float, 4> ys{0.3f, 0.3f, 0.6f, 0.6f};
    for (int i = 0; i < 4; ++i) {
        contour.contour_x[i] = xs[i];
        contour.contour_y[i] = ys[i];
    }
    rt::OsdCompositor compositor;
    const auto output = compositor.render(source, telemetry, {}, true, false);
    cv::Vec3b polygon_expected, header_expected;
    for (int c = 0; c < 3; ++c) {
        polygon_expected[c] = static_cast<unsigned char>((background[c] * 200 + foreground[c] * 56 + 128) >> 8);
        header_expected[c] = static_cast<unsigned char>((background[c] * 82 + 128) >> 8);
    }
    require_osd(output.at<cv::Vec3b>(200, 170) == polygon_expected,
                "solid contour span does not use rounded 56/256 alpha blending");
    require_osd(output.at<cv::Vec3b>(0, 0) == header_expected,
                "HUD dimming does not use rounded 174/256 black alpha");
    require_osd(output.at<cv::Vec3b>(300, 20) == background,
                "integer blending changes pixels outside annotation spans");
    const auto repeated = compositor.render(source, telemetry, {}, true, false);
    require_osd(cv::norm(output, repeated, cv::NORM_INF) == 0,
                "reused HUD/polygon masks leak a previous frame into the result");
    const auto independent = rt::OsdCompositor::compose(source, telemetry, {});
    require_osd(cv::norm(output, independent, cv::NORM_INF) == 0,
                "legacy compositor does not preserve HUD rendering");
}

void test_strided_source_and_pip_pixels() {
    cv::Mat owner(486, 566, CV_8UC3);
    for (int y = 0; y < owner.rows; ++y)
        for (int x = 0; x < owner.cols; ++x)
            owner.at<cv::Vec3b>(y, x) = cv::Vec3b(static_cast<unsigned char>(x),
                static_cast<unsigned char>(y), static_cast<unsigned char>((x + 3 * y) % 256));
    const auto original = owner.clone();
    const auto source = owner(cv::Rect(2, 3, 560, 480));
    require_osd(!source.isContinuous(), "OSD strided-source fixture is continuous");
    auto track = confirmed_track(3, 150, 220);
    rt::OsdCompositor compositor;
    const RtTelemetryP10 telemetry{};
    auto output = compositor.render(source, telemetry, std::span(&track, 1));
    const auto state = compositor.pip_diagnostics();
    require_osd(state.visible && state.destination_roi.size() == cv::Size(144, 144),
                "confirmed track does not produce a 144x144 PiP");
    require_osd(state.source_roi.width > track.x2 - track.x1 &&
                state.source_roi.width == state.source_roi.height,
                "PiP crop is not expanded and aspect-preserving");
    require_osd(state.destination_roi.y > 74 && state.destination_roi.br().y < 300,
                "PiP overlaps the HUD or radar at 560x480");
    cv::Mat expected;
    cv::resize(source(state.source_roi), expected, {144, 144}, 0, 0, cv::INTER_LINEAR);
    require_osd(cv::norm(output(state.destination_roi), expected, cv::NORM_INF) == 0,
                "PiP is not bilinear resampling of raw source pixels");
    require_osd(output.at<cv::Vec3b>(state.destination_roi.y - 1, state.destination_roi.x - 1) ==
                    cv::Vec3b(235, 240, 245), "PiP border is missing");
    require_osd(output.data != source.data && cv::norm(owner, original, cv::NORM_INF) == 0,
                "OSD modifies or aliases a noncontinuous source");
    const auto retained = output.clone();
    track.x1 += 40; track.x2 += 40;
    (void)compositor.render(source, telemetry, std::span(&track, 1));
    require_osd(cv::norm(output, retained, cv::NORM_INF) == 0,
                "a later render overwrites the previously returned owned image");
    output.at<cv::Vec3b>(400, 20) = cv::Vec3b(0, 0, 0);
    require_osd(cv::norm(owner, original, cv::NORM_INF) == 0,
                "returned OSD pixels still share source storage");
    const auto disabled = compositor.render(source, telemetry, std::span(&track, 1), false, false);
    require_osd(disabled.data != source.data && cv::norm(disabled, source, cv::NORM_INF) == 0 &&
                !compositor.pip_diagnostics().visible,
                "disabling HUD and PiP loses the independently owned raw-image contract");
    const auto pip_only = compositor.render(source, telemetry, std::span(&track, 1), false, true);
    const auto pip_only_state = compositor.pip_diagnostics();
    require_osd(pip_only_state.visible && pip_only_state.destination_roi.y == 9 &&
                pip_only.at<cv::Vec3b>(0, 0) == source.at<cv::Vec3b>(0, 0) &&
                pip_only.at<cv::Vec3b>(int(track.y1), int(track.x1)) == source.at<cv::Vec3b>(int(track.y1), int(track.x1)),
                "PiP cannot be enabled independently from HUD/track annotations");
}

void test_pip_smoothing_and_resets() {
    const RtTelemetryP10 telemetry{};
    cv::Mat source(480, 560, CV_8UC3, cv::Scalar(20, 40, 60));
    rt::OsdCompositor compositor;
    auto track = confirmed_track(7, 140, 220);
    (void)compositor.render(source, telemetry, std::span(&track, 1));
    require_center(compositor, 140, 220, "first confirmed center is not initialized immediately");
    track = confirmed_track(7, 220, 260);
    (void)compositor.render(source, telemetry, std::span(&track, 1));
    require_center(compositor, 160, 230, "PiP center does not use a first-order exponential filter");
    (void)compositor.render(source, telemetry, std::span(&track, 1), false, true);
    require_center(compositor, 175, 237.5, "HUD toggle unexpectedly resets independently enabled PiP");
    rt::OsdCompositor independent;
    (void)independent.render(source, telemetry, std::span(&track, 1));
    require_center(independent, 220, 260, "two engine-local compositors share tracking history");
    track = confirmed_track(8, 300, 320);
    (void)compositor.render(source, telemetry, std::span(&track, 1));
    require_center(compositor, 300, 320, "track-ID change inherits another lesion's filter history");
    track.state = 2;
    (void)compositor.render(source, telemetry, std::span(&track, 1));
    require_osd(!compositor.pip_diagnostics().visible && compositor.pip_diagnostics().source_roi.empty(),
                "coasting prediction keeps a stale lesion PiP visible");
    track = confirmed_track(8, 100, 140);
    (void)compositor.render(source, telemetry, std::span(&track, 1));
    require_center(compositor, 100, 140, "lost confirmed track does not reset center history");
    (void)compositor.render(source, telemetry, {});
    require_osd(!compositor.pip_diagnostics().visible, "missing track leaves stale PiP visible");
    track = confirmed_track(8, 400, 300);
    (void)compositor.render(source, telemetry, std::span(&track, 1));
    cv::Mat resized(520, 640, CV_8UC3, cv::Scalar(80, 90, 100));
    track = confirmed_track(8, 200, 200);
    (void)compositor.render(resized, telemetry, std::span(&track, 1));
    require_center(compositor, 200, 200, "resolution change retains old center history");
    compositor.reset();
    require_osd(!compositor.pip_diagnostics().visible && compositor.pip_diagnostics().source_roi.empty(),
                "explicit compositor reset retains a visible crop");
    track = confirmed_track(8, 350, 280);
    (void)compositor.render(resized, telemetry, std::span(&track, 1));
    require_center(compositor, 350, 280, "explicit reset does not reset the exponential filter");
}

void test_tiny_frames_and_clamped_crops() {
    const RtTelemetryP10 telemetry{};
    rt::OsdCompositor compositor;
    for (const auto size : {cv::Size(1, 1), cv::Size(2, 7), cv::Size(80, 106),
                            cv::Size(160, 160), cv::Size(560, 480), cv::Size(300, 244)}) {
        cv::Mat source(size, CV_8UC3, cv::Scalar(9, 17, 31));
        const auto original = source.clone();
        auto track = confirmed_track(1, float(size.width - 1), float(size.height - 1));
        const auto output = compositor.render(source, telemetry, std::span(&track, 1));
        require_osd(output.size() == size && output.type() == CV_8UC3 && output.data != source.data &&
                    cv::norm(source, original, cv::NORM_INF) == 0,
                    "tiny/resized OSD changes layout, ownership, or source pixels");
        const auto& state = compositor.pip_diagnostics();
        if (size == cv::Size(560, 480)) {
            require_osd(state.visible && state.source_roi.x >= 0 && state.source_roi.y >= 0 &&
                        state.source_roi.br().x <= size.width && state.source_roi.br().y <= size.height,
                        "edge lesion crop is not clamped to the input frame");
        } else require_osd(!state.visible, "PiP overlays HUD/radar on a frame without safe 144x144 space");
    }
    cv::Mat source(480, 560, CV_8UC3, cv::Scalar(9, 17, 31));
    auto invalid = confirmed_track(2, 200, 200);
    invalid.x1 = std::numeric_limits<float>::quiet_NaN();
    (void)compositor.render(source, telemetry, std::span(&invalid, 1));
    require_osd(!compositor.pip_diagnostics().visible, "nonfinite track creates a PiP crop");
    invalid = confirmed_track(2, 2000, 2000);
    (void)compositor.render(source, telemetry, std::span(&invalid, 1));
    require_osd(!compositor.pip_diagnostics().visible, "offscreen track creates a PiP crop");
    invalid = confirmed_track(2, 200, 200);
    invalid.state = 0;
    (void)compositor.render(source, telemetry, std::span(&invalid, 1));
    require_osd(!compositor.pip_diagnostics().visible, "tentative track creates a PiP crop");
}
}  // namespace

void run_av5_osd_tests() {
    test_fixed_point_blending();
    test_strided_source_and_pip_pixels();
    test_pip_smoothing_and_resets();
    test_tiny_frames_and_clamped_crops();
}
