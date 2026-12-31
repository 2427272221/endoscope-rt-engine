#include "spatial_hud.hpp"

#include "quality_scorer.hpp"

#include <array>
#include <cmath>
#include <stdexcept>

namespace {

const cv::Vec3b background(46, 65, 92);

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

RtTrackInfo track_at(int id, float x, float y, int state = 1) {
    RtTrackInfo track{};
    track.id = id;
    track.state = state;
    track.x1 = x - 2;
    track.x2 = x + 2;
    track.y1 = y - 2;
    track.y2 = y + 2;
    // These are raw detection-history points, deliberately unrelated to the
    // Kalman-smoothed box used by the spatial HUD.
    track.trail_count = 2;
    track.trail_x[0] = 45;
    track.trail_x[1] = 65;
    track.trail_y[0] = track.trail_y[1] = 145;
    return track;
}

cv::Mat canvas(cv::Size size) {
    return cv::Mat(size, CV_8UC3, cv::Scalar(background[0], background[1], background[2]));
}

cv::Mat draw(const rt::SpatialHud& hud, cv::Size size = {640, 480}) {
    auto frame = canvas(size);
    hud.draw(frame);
    return frame;
}

void small_strided_and_empty() {
    rt::SpatialHud hud;
    cv::Mat empty;
    hud.draw(empty);
    require(cv::norm(draw(hud), canvas({640, 480}), cv::NORM_INF) == 0,
            "AV19 default HUD changed pixels");
    const rt::QualityScore quality{};
    hud.observe({}, 3, quality, true, false);
    require(hud.trail_length() == 0 && cv::norm(draw(hud), canvas({640, 480}), cv::NORM_INF) == 0,
            "AV19 rendered a trail for an empty track span");

    const cv::Scalar guard(17, 33, 99);
    for (const auto size : {cv::Size(1, 1), cv::Size(1, 9), cv::Size(15, 1), cv::Size(15, 9),
                            cv::Size(320, 240)}) {
        const float y = static_cast<float>(size.height - 1) * 0.5f;
        hud = {};
        auto track = track_at(3, -1.0e30f, y);
        hud.observe(std::span(&track, 1), 3, quality, true, true);
        track = track_at(3, 1.0e30f, y);
        hud.observe(std::span(&track, 1), 3, quality, true, true);
        hud.draw(empty);
        cv::Mat storage(size.height + 4, size.width + 6, CV_8UC3, guard);
        auto view = storage(cv::Rect(2, 1, size.width, size.height));
        canvas(size).copyTo(view);
        hud.draw(view);
        require(cv::norm(view, draw(hud, size), cv::NORM_INF) == 0, "AV19 changed a strided ROI differently");
        view.setTo(guard);
        require(cv::norm(storage, cv::Mat(storage.size(), CV_8UC3, guard), cv::NORM_INF) == 0,
                "AV19 wrote outside the output ROI");
    }
}

void per_id_continuity() {
    rt::SpatialHud hud;
    const rt::QualityScore quality{};
    const std::array first{track_at(3, 24, 62), track_at(7, 220, 108)};
    const std::array second{track_at(7, 210, 108), track_at(3, 40, 62)};
    hud.observe(first, 3, quality, true, false);
    hud.observe(second, 7, quality, true, false);
    require(hud.trail_length() == 2, "AV19 primary switch reset an existing track's history");
    const auto rendered = draw(hud);
    require(rendered.at<cv::Vec3b>(62, 33) != background && rendered.at<cv::Vec3b>(108, 215) != background,
            "AV19 did not draw both tracks from their smoothed boxes after reordering");
    require(rendered.at<cv::Vec3b>(62, 53) != background && rendered.at<cv::Vec3b>(108, 198) != background,
            "AV19 velocity arrow did not point in the direction of box motion");
    const auto untouched = canvas(rendered.size());
    for (const auto gap : {cv::Rect(75, 38, 90, 90), cv::Rect(0, 144, rendered.cols, 3)})
        require(cv::norm(rendered(gap), untouched(gap), cv::NORM_INF) == 0,
                "AV19 connected different IDs or used raw detection history");

    const auto snapshot = hud;
    const std::array missing{track_at(7, 206, 108, 2), track_at(3, 36, 62, 0)};
    hud.observe(missing, 3, quality, true, false);
    require(hud.trail_length() == 0, "AV19 joined a tentative track to the previous confirmed track");
    const std::array returned{track_at(3, 142, 62), track_at(7, 204, 108)};
    hud.observe(returned, 3, quality, true, false);
    require(hud.trail_length() == 1, "AV19 kept samples across an inactive frame");
    const auto current = draw(hud);
    const cv::Rect former_path(0, 55, current.cols, 15);
    require(cv::norm(current(former_path), untouched(former_path), cv::NORM_INF) == 0,
            "AV19 drew a stale trail or bridged a gap to a returning ID");
    hud.observe(returned, 7, quality, true, false);
    require(hud.trail_length() == 5, "AV19 dropped a still-active coasting track's history");
    require(cv::norm(draw(snapshot), rendered, cv::NORM_INF) == 0,
            "AV19 async copy changed when the live state advanced");
}

void history_cap_and_toggle() {
    rt::SpatialHud hud;
    rt::QualityScore quality{};
    quality.score = 63;
    quality.stability_score = 72;
    for (int i = 0; i < 24; ++i) {
        const auto track = track_at(4, static_cast<float>(15 + i * 5), 33);
        hud.observe(std::span(&track, 1), 4, quality, true, false);
    }
    require(hud.trail_length() == 16, "AV19 primary history did not cap at 16 frames");
    const auto frame = draw(hud);
    const auto far = frame.at<cv::Vec3b>(33, 39);
    const auto faded = frame.at<cv::Vec3b>(33, 58);
    const auto recent = frame.at<cv::Vec3b>(33, 128);
    require(far == background && faded != background && faded[1] < recent[1],
            "AV19 retained expired centers or failed to fade older segments");

    const auto track = track_at(4, 146, 33);
    hud.observe(std::span(&track, 1), 4, quality, false, true);
    const auto radar_only = draw(hud);
    const auto untouched = canvas(frame.size());
    const cv::Rect former_path(0, 25, frame.cols, 17);
    require(hud.trail_length() == 0 && cv::norm(radar_only(former_path), untouched(former_path), cv::NORM_INF) == 0 &&
            cv::norm(radar_only, untouched, cv::NORM_INF) > 0, "AV19 toggling trails also removed radar or left ghosts");
    hud.observe(std::span(&track, 1), 4, quality, true, false);
    require(hud.trail_length() == 1 && cv::norm(draw(hud), untouched, cv::NORM_INF) == 0,
            "AV19 radar off still drew pixels or re-enabled trails reused old samples");
}

cv::Point2d change_center(const cv::Mat& before, const cv::Mat& after) {
    cv::Point2d sum;
    int count = 0;
    for (int y = 0; y < before.rows; ++y) {
        const auto* a = before.ptr<cv::Vec3b>(y);
        const auto* b = after.ptr<cv::Vec3b>(y);
        for (int x = 0; x < before.cols; ++x) {
            if (a[x] == b[x]) continue;
            sum += cv::Point2d(x, y);
            ++count;
        }
    }
    require(count > 0, "AV19 ignored a live quadrant value");
    return sum * (1.0 / count);
}

void radar_reacts_to_quality() {
    rt::SpatialHud hud;
    rt::QualityScore quality{};
    quality.score = 29;
    quality.stability_score = 42;
    const auto render = [&] {
        hud.observe({}, 0, quality, false, true);
        return draw(hud);
    };
    const auto baseline = render();
    const cv::Rect upper_insets(0, 0, baseline.cols, 228);
    require(cv::norm(baseline(upper_insets), canvas(baseline.size())(upper_insets), cv::NORM_INF) == 0,
            "AV19 radar obscured the PiP/AUX area");
    const cv::Vec3b bright(168, 189, 215);
    cv::Mat other(baseline.size(), CV_8UC3, cv::Scalar(bright[0], bright[1], bright[2]));
    hud.draw(other);
    bool transparent = false;
    for (int y = upper_insets.height; y < other.rows && !transparent; ++y) {
        const auto* a = baseline.ptr<cv::Vec3b>(y);
        const auto* b = other.ptr<cv::Vec3b>(y);
        for (int x = 0; x < other.cols; ++x) {
            if (a[x] != background && b[x] != bright && a[x] != b[x]) {
                transparent = true;
                break;
            }
        }
    }
    require(transparent, "AV19 radar did not let underlying frame pixels show through");
    std::array<cv::Point2d, 4> sectors;
    for (std::size_t i = 0; i < sectors.size(); ++i) {
        quality.quadrant_coverage[i] = 100;
        sectors[i] = change_center(baseline, render());
        quality.quadrant_coverage[i] = 0;
    }
    const auto vertical = sectors[1] - sectors[0], horizontal = sectors[3] - sectors[2];
    require(vertical.y > std::abs(vertical.x) && horizontal.x > std::abs(horizontal.y),
            "AV19 mapped superior/inferior or left/right coverage to the wrong radar sectors");

    quality.score = 91;
    auto changed = render();
    require(cv::norm(changed, baseline, cv::NORM_INF) > 0, "AV19 EQI ring did not react to a score change");
    quality.stability_score = 91;
    const auto more_stable = render();
    require(cv::norm(more_stable, changed, cv::NORM_INF) > 0, "AV19 withdrawal stability arc did not react");
    quality.rapid = true;
    require(cv::norm(render(), more_stable, cv::NORM_INF) > 0, "AV19 did not indicate rapid withdrawal");
}

} // namespace

void test_av19_hud() {
    small_strided_and_empty();
    per_id_continuity();
    history_cap_and_toggle();
    radar_reacts_to_quality();
}
