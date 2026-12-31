#include "osd_compositor.hpp"

#include <opencv2/imgproc.hpp>

#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

RtTrackInfo lesion() {
    RtTrackInfo track{};
    track.id = 7;
    track.state = 1;
    track.confidence = 0.91f;
    track.x1 = 168; track.y1 = 160;
    track.x2 = 288; track.y2 = 260;
    return track;
}

void strided_parity() {
    rt::OsdCompositor scalar(false), dispatched(true);
    cv::RNG random(12819);
    const RtTelemetryP10 telemetry{};
    auto track = lesion();
    for (auto size : {cv::Size(561, 481), cv::Size(15, 9), cv::Size(1, 1),
                      cv::Size(4, 3), cv::Size(561, 481)}) {
        cv::Mat storage(size.height + 2, size.width + 8, CV_8UC3);
        random.fill(storage, cv::RNG::UNIFORM, 0, 256);
        const auto original = storage.clone();
        const auto input = storage(cv::Rect(2, 1, size.width, size.height));
        cv::Mat destination(size.height + 4, size.width + 6, CV_8UC3, cv::Scalar(1, 2, 3));
        const cv::Rect region(1, 2, size.width, size.height);
        auto view = destination(region);
        for (int mode : {0, 1, 2, 3}) {
            scalar.set_visual_modes(mode, 0);
            dispatched.set_visual_modes(mode, 0);
            for (bool hud : {false, true}) {
                const auto reference = scalar.render(input, telemetry, std::span(&track, 1), hud, hud);
                cv::Mat expected(destination.size(), CV_8UC3, cv::Scalar(1, 2, 3));
                reference.copyTo(expected(region));
                dispatched.render_into(input, view, telemetry, std::span(&track, 1), hud, hud);
                require(cv::norm(expected, destination, cv::NORM_INF) == 0,
                        "AV18 SIMD, tail, PiP or guard pixels differ on a strided frame");
                const double ratio = dispatched.privacy_masked_ratio();
                require(ratio == scalar.privacy_masked_ratio() && ratio >= 0 && ratio <= 1 &&
                        (mode == 3) == (ratio == 0), "AV18 coverage lost on resolution or mode switch");
                if (mode == 3 && !hud)
                    require(cv::norm(input, view, cv::NORM_INF) == 0, "AV18 off changes source pixels");
            }
        }
        require(cv::norm(storage, original, cv::NORM_INF) == 0, "AV18 mutated input storage");
    }
}

void mask_geometry() {
    const cv::Mat white(481, 561, CV_8UC3, cv::Scalar::all(255));
    rt::OsdCompositor osd;
    for (int mode : {0, 1, 2, 3}) {
        osd.set_visual_modes(mode, 0);
        const auto result = osd.render(white, {}, {}, false, false);
        cv::Mat blue;
        cv::extractChannel(result, blue, 0);
        const double changed = double(cv::countNonZero(blue != 255)) / double(result.total());
        require(std::abs(changed - osd.privacy_masked_ratio()) < 1e-12,
                "AV18 ratio is not geometric coverage of the rendered mask");
        if (mode == 0) {
            int fade = 0;
            for (int x = 1; x < result.cols / 2; ++x) {
                const auto value = blue.at<unsigned char>(240, x);
                require(value >= blue.at<unsigned char>(240, x - 1), "AV18 vignette reverses direction");
                if (value && value < 255) ++fade;
            }
            cv::Mat reflected;
            cv::flip(blue, reflected, -1);
            require(cv::norm(blue, reflected, cv::NORM_INF) == 0 && blue.at<unsigned char>(100, 280) == 255,
                    "AV18 aperture is asymmetric or the center seam was attenuated twice");
            require(fade >= 16 && fade <= 24 && blue.at<unsigned char>(48, 112) == 0,
                    "AV18 feather length or opaque text core changed");
        } else if (mode == 1) {
            const auto tint = result.at<cv::Vec3b>(15, 35);
            double lo = 0, hi = 0;
            cv::minMaxLoc(blue(cv::Rect(1, 1, 110, 46)), &lo, &hi);
            require(tint[0] > tint[1] && tint[1] > tint[2] && tint[2] > 15 && tint[0] < 255 &&
                    blue.at<unsigned char>(0, 35) > hi && hi - lo == 2,
                    "Frosted tint, subtle grain or one-pixel inner stroke missing");
            require(blue.at<unsigned char>(90, 50) < 255 && blue.at<unsigned char>(30, 135) < 255 &&
                    blue.at<unsigned char>(120, 140) == 255,
                    "AV18 frosted glass leaves ingress mosaic strips or enters the central crop");
        } else if (mode == 2) {
            require(cv::countNonZero(blue == 0) == 4 * 113 * 49 &&
                    blue.at<unsigned char>(48, 112) == 0 && blue.at<unsigned char>(48, 113) == 255 &&
                    blue.at<unsigned char>(49, 112) == 255, "AV18 solid is not a hard black rectangle");
        }
    }
}

double gradient_energy(const cv::Mat& patch) {
    double sum = 0;
    for (int y = 1; y < patch.rows; ++y) {
        const auto* row = patch.ptr<cv::Vec3b>(y);
        const auto* above = patch.ptr<cv::Vec3b>(y - 1);
        for (int x = 1; x < patch.cols; ++x) {
            for (int c = 0; c < 3; ++c) {
                const int dx = row[x][c] - row[x - 1][c], dy = row[x][c] - above[x][c];
                sum += dx * dx + dy * dy;
            }
        }
    }
    return sum;
}

void glyph_suppression() {
    cv::Mat storage(485, 570, CV_8UC3);
    auto source = storage(cv::Rect(3, 2, 561, 481));
    cv::RNG rng(12389);
    rng.fill(source, cv::RNG::UNIFORM, 0, 256);
    const std::array<cv::Rect, 4> corners{{{0, 0, 112, 48}, {449, 0, 112, 48},
                                         {0, 433, 112, 48}, {449, 433, 112, 48}}};
    for (const auto& rect : corners) {
        auto patch = source(rect);
        patch.setTo(0);
        cv::putText(patch, "X83 M4", {1, 20}, cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar::all(255), 2);
        cv::putText(patch, "H9Z 376", {1, 43}, cv::FONT_HERSHEY_SIMPLEX, 0.75, cv::Scalar::all(255), 2);
    }
    rt::OsdCompositor osd, scalar(false);
    cv::Mat destination(485, 572, CV_8UC3, cv::Scalar::all(193));
    auto filtered = destination(cv::Rect(1, 2, 561, 481));
    const cv::Rect center(140, 120, 281, 241);
    for (int mode : {0, 1, 2}) {
        osd.set_visual_modes(mode, 0);
        scalar.set_visual_modes(mode, 0);
        osd.render_into(source, filtered, {}, {}, false, false);
        const auto baseline = scalar.render(source, {}, {}, false, false);
        require(cv::norm(filtered, baseline, cv::NORM_INF) == 0,
                "Strided glyph mask differs between scalar and SIMD");
        for (const auto& rect : corners) {
            const double energy = gradient_energy(source(rect));
            require(energy > 0 && gradient_energy(filtered(rect)) <= energy * 0.02,
                    "AV18 corner glyph energy suppression below 98 percent");
        }
        require(cv::norm(filtered(center), source(center), cv::NORM_INF) == 0,
                "AV18 mask touched central tissue");
        auto track = lesion();
        track.x1 = 5; track.y1 = 5; track.x2 = 28; track.y2 = 28;
        const auto inset = osd.render(source, {}, std::span(&track, 1), false, true);
        const auto& pip = osd.pip_diagnostics();
        require(pip.visible, "AV18 protected lesion PiP missing");
        cv::Mat reference;
        cv::resize(filtered(pip.source_roi), reference, pip.destination_roi.size(), 0, 0, cv::INTER_LINEAR);
        require(cv::norm(inset(pip.destination_roi), reference, cv::NORM_INF) <= 1,
                "AV18 lesion PiP exposed unfiltered corner pixels");
    }
}

void tiny_frost() {
    cv::Mat storage(11, 21, CV_8UC3, cv::Scalar::all(255));
    auto source = storage(cv::Rect(2, 1, 15, 9));
    source.setTo(cv::Scalar::all(0));
    rt::OsdCompositor osd, scalar(false);
    osd.set_visual_modes(RT_PRIVACY_FROSTED, RT_HUD_PRECISION);
    scalar.set_visual_modes(RT_PRIVACY_FROSTED, RT_HUD_PRECISION);
    const auto black = osd.render(source, {}, {}, false, false);
    source.setTo(cv::Scalar::all(255));
    const auto white = osd.render(source, {}, {}, false, false);
    require(cv::norm(white, scalar.render(source, {}, {}, false, false), cv::NORM_INF) == 0,
            "Tiny partial frost tiles differ between scalar and SIMD");
    for (int x : {1, 13}) {
        for (int y : {1, 7}) {
            const auto a = black.at<cv::Vec3b>(y, x), b = white.at<cv::Vec3b>(y, x);
            for (int c = 0; c < 3; ++c)
                require(b[c] - a[c] == 64, "Tiny frost sampled outside the ROI or lost its background");
        }
    }
    const cv::Rect center(3, 2, 9, 5);
    require(cv::norm(white(center), source(center), cv::NORM_INF) == 0,
            "Tiny frost escaped the corner mask");
}

void precision_hud() {
    const cv::Mat source(481, 561, CV_8UC3, cv::Scalar::all(180));
    rt::OsdCompositor osd;
    osd.set_visual_modes(3, 0);
    RtTelemetryP10 telemetry{};
    auto& p6 = telemetry.p9.p8.p7.p6;
    auto& mask = p6.p5.p4.p2.refinement;
    auto& physical = p6.p5.physical;
    auto track = lesion();
    mask.mask_track_id = track.id;
    mask.nice_type = 2;
    physical.scale_calibrated = 1;
    physical.scale_mm_per_px = 0.1f;
    physical.physical_diameter_mm = 6.8f;
    const auto render = [&] { return osd.render(source, telemetry, std::span(&track, 1), true, false); };
    const auto image = render();
    const cv::Vec3b green(110, 235, 100), background(180, 180, 180);
    require(image.at<cv::Vec3b>(160, 168) == green && image.at<cv::Vec3b>(260, 288) == green &&
            image.at<cv::Vec3b>(160, 225) == background && image.at<cv::Vec3b>(210, 168) == background,
            "AV18 precision reticle obscures the open edge or misses a bracket");
    for (int c = 0; c < 3; ++c)
        require(image.at<cv::Vec3b>(210, 225)[c] == (180 * 236 + green[c] * 20 + 128) / 256,
                "AV18 microglow is not the 8 percent integer blend");
    require(image.at<cv::Vec3b>(134, 168) == background && image.at<cv::Vec3b>(144, 175) == green &&
            image.at<cv::Vec3b>(144, 179)[0] < 100, "AV18 rounded badge backing or status stripe missing");
    const cv::Rect badge(168, 134, 250, 22);
    const auto badge_changed = [&] { return cv::norm(image(badge), render()(badge), cv::NORM_INF) > 0; };
    physical.physical_diameter_mm = 9.3f;
    require(badge_changed(), "AV18 measurement does not reach its paired badge");
    physical.physical_diameter_mm = 6.8f;
    mask.nice_type = 1;
    require(badge_changed(), "AV18 badge omits the lesion class");
    mask.nice_type = 2;
    track.confidence = 0.74f;
    require(badge_changed(), "AV18 badge omits confidence");
    track.confidence = 0.91f;
    mask.mask_track_id = track.id + 1;
    const auto unpaired = render();
    physical.physical_diameter_mm = 9.9f;
    require(cv::norm(unpaired, render(), cv::NORM_INF) == 0,
            "AV18 badge attributed another lesion's measurement to this track");
    p6.calibrated_sweep_speed = 450;
    p6.p5.p4.p2.qc.base.blur_score = 160;
    const auto gauges = render();
    for (int x : {0, source.cols - 48}) {
        const cv::Rect gauge(x, source.rows - 54, 48, 36);
        require(cv::norm(gauges(gauge), unpaired(gauge), cv::NORM_INF) > 0,
                "AV18 sweep or clarity arc did not react to telemetry");
    }
    osd.set_visual_modes(3, 1);
    require(cv::norm(render(), rt::OsdCompositor{}.render(source, telemetry, std::span(&track, 1), true, false),
                     cv::NORM_INF) == 0, "AV18 switching back to classic did not restore legacy HUD");
}

void clipped_hud() {
    rt::OsdCompositor osd;
    osd.set_visual_modes(3, 0);
    RtTelemetryP10 telemetry{};
    auto& p5 = telemetry.p9.p8.p7.p6.p5;
    p5.physical.scale_calibrated = 1;
    p5.physical.scale_mm_per_px = 1;
    p5.physical.physical_diameter_mm = std::numeric_limits<float>::max();
    p5.p4.p2.refinement.mask_track_id = std::numeric_limits<int>::max();
    for (auto size : {cv::Size(15, 9), cv::Size(83, 31), cv::Size(561, 481)}) {
        const cv::Mat source(size, CV_8UC3, cv::Scalar::all(80));
        cv::Mat owner(size.height + 2, size.width + 4, CV_8UC3, cv::Scalar::all(99));
        const cv::Rect roi(1, 1, size.width, size.height);
        auto output = owner(roi);
        auto track = lesion();
        track.id = p5.p4.p2.refinement.mask_track_id;
        track.x1 = float(size.width - 8); track.y1 = -100;
        track.x2 = std::numeric_limits<float>::max(); track.y2 = 7;
        osd.render_into(source, output, telemetry, std::span(&track, 1), true, false);
        require(output.at<cv::Vec3b>(0, size.width - 1) == cv::Vec3b(110, 235, 100),
                "AV18 clipped reticle missed the last pixel");
        track.x1 = -400; track.y1 = float(size.height - 5);
        track.x2 = 8; track.y2 = float(size.height + 45);
        osd.render_into(source, output, telemetry, std::span(&track, 1), true, false);
        require(output.at<cv::Vec3b>(size.height - 1, 0) == cv::Vec3b(110, 235, 100),
                "AV18 clipped reticle missed the bottom-left edge");
        output.setTo(cv::Scalar::all(99));
        require(cv::norm(owner, cv::Mat(owner.size(), CV_8UC3, cv::Scalar::all(99)), cv::NORM_INF) == 0,
                "AV18 clipped badge or reticle wrote outside the output ROI");
    }
}
}  // namespace

void test_av18_osd() {
    strided_parity();
    mask_geometry();
    glyph_suppression();
    tiny_frost();
    precision_hud();
    clipped_hud();
}
