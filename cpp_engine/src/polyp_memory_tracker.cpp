#include "polyp_memory_tracker.hpp"

#include <algorithm>
#include <cmath>

namespace rt {
namespace {
constexpr std::int64_t lifetime_us = 15'000'000;
float cx(const RtGhostAnchor& a) { return (a.x1 + a.x2) * 0.5f; }
float cy(const RtGhostAnchor& a) { return (a.y1 + a.y2) * 0.5f; }
double size_px(const RtGhostAnchor& a) { return std::sqrt((a.x2 - a.x1) * (a.y2 - a.y1)); }
bool locked(const TrackInfo& t) {
    return t.id > 0 && t.observed && t.state == TrackState::Confirmed;
}
}

PolypMemoryTracker::PolypMemoryTracker(bool enabled, int lost_frames)
    : enabled_(enabled), lost_frames_(std::max(1, lost_frames)) {
    active_.reserve(RT_MAX_TRACKS);
    ghosts_.reserve(RT_MAX_GHOSTS + 1);
}

void PolypMemoryTracker::reset() noexcept {
    last_frame_ = -1;
    last_pts_ = -1;
    active_.clear();
    ghosts_.clear();
    events_ = {};
    memory_ = {};
}

PolypMemoryTracker::Histogram PolypMemoryTracker::fingerprint(const cv::Mat& bgr, const BBox& box) {
    // 三通道颜色直方图软分箱，L1 归一化，避免受 ROI 面积影响。
    Histogram hist{};
    int samples = 0;
    for (int y = static_cast<int>(box.y1); y < static_cast<int>(box.y2); y += 2) {
        const auto* row = bgr.ptr<cv::Vec3b>(y);
        for (int x = static_cast<int>(box.x1); x < static_cast<int>(box.x2); x += 2) {
            for (int channel = 0; channel < 3; ++channel) {
                const float value = row[x][channel] / 17.0f;
                const int bin = static_cast<int>(value);
                const float fraction = value - static_cast<float>(bin);
                hist[16 * channel + bin] += 1 - fraction;
                if (bin < 15) hist[16 * channel + bin + 1] += fraction;
            }
            ++samples;
        }
    }
    for (auto& value : hist) value /= 3.0f * static_cast<float>(samples);
    return hist;
}

double PolypMemoryTracker::distance(const Anchor& ghost, const Anchor& current, double diagonal) {
    const auto& a = ghost.pose;
    const auto& b = current.pose;
    // 仅在双侧均有标定时比较毫米，否则比较框的等效像素尺寸。
    const bool metric = a.diameter_mm > 0 && b.diameter_mm > 0;
    const double scale = metric ? a.diameter_mm / b.diameter_mm : size_px(a) / size_px(b);
    const double size_error = std::abs(std::log(scale));
    if (size_error > std::log(metric ? 1.35 : 1.65)) return 2;
    const double vdi_error = a.vascular_density_index >= 0 && b.vascular_density_index >= 0 ?
        std::abs(a.vascular_density_index - b.vascular_density_index) : 0;
    if (vdi_error > 0.22) return 2;
    // 回撤时运动方向可能反转，限制速度外推，允许从原离场点返回。
    const double dx = cx(b) - cx(a), dy = cy(b) - cy(a);
    const double dt = std::min(0.2, static_cast<double>(current.pts_us - ghost.pts_us) / 1e6);
    const double shift = std::min(std::hypot(dx, dy), std::hypot(dx - a.vx * dt, dy - a.vy * dt)) / diagonal;
    if (shift > 0.23 || std::hypot(dx, dy) > 0.35 * diagonal) return 2;
    double overlap = 0;
    for (std::size_t i = 0; i < ghost.color.size(); ++i)
        overlap += std::min(ghost.color[i], current.color[i]);
    if (overlap < 0.58) return 2;
    return 1 - overlap + 0.4 * size_error + shift + vdi_error;
}

EventMetrics PolypMemoryTracker::update(const TrackerFrame& frame, const cv::Mat& bgr,
                                        std::int64_t pts_us, double diameter_mm, double vdi) {
    if (frame.frame_index <= last_frame_ || pts_us <= last_pts_ || bgr.empty() || bgr.type() != CV_8UC3)
        return events_;
    last_frame_ = frame.frame_index;
    last_pts_ = pts_us;
    events_.unique_lesion_id = 0;
    memory_ = {};
    const auto expired = [pts_us](const Anchor& a) { return pts_us - a.pts_us > lifetime_us; };
    std::erase_if(ghosts_, expired);
    // GHOST_MEMORY 只由失去真实观测的锁定轨迹产生。预测框不更新离场时间。
    std::erase_if(active_, [&](const Anchor& a) {
        if (expired(a)) return true;
        const bool observed = std::any_of(frame.tracks.begin(), frame.tracks.end(),
            [&](const TrackInfo& t) { return locked(t) && t.id == a.pose.track_id; });
        if (frame.frame_index - a.frame_index - static_cast<int>(observed) < lost_frames_) return false;
        if (enabled_) {
            const auto pos = std::upper_bound(ghosts_.begin(), ghosts_.end(), a.pts_us,
                [](std::int64_t time, const Anchor& other) { return time < other.pts_us; });
            ghosts_.insert(pos, a);
            if (ghosts_.size() > RT_MAX_GHOSTS) ghosts_.erase(ghosts_.begin());
        }
        return true;
    });

    const double diagonal = std::hypot(bgr.cols, bgr.rows);
    for (const auto& t : frame.tracks) {
        if (!locked(t)) continue;
        const auto x = [&](float px) { return std::clamp(px, 0.0f, static_cast<float>(bgr.cols)); };
        const auto y = [&](float px) { return std::clamp(px, 0.0f, static_cast<float>(bgr.rows)); };
        const BBox box{x(t.box.x1), y(t.box.y1), x(t.box.x2), y(t.box.y2)};
        if (!(box.x2 - box.x1 >= 1 && box.y2 - box.y1 >= 1)) continue;
        const bool primary = t.id == frame.primary_track_id;
        Anchor next{{0, t.id, box.x1, box.y1, box.x2, box.y2, 0, 0,
                     0, primary && std::isfinite(diameter_mm) && diameter_mm > 0 ? diameter_mm : 0,
                     primary && vdi >= 0 && vdi <= 1 ? vdi : -1},
                    fingerprint(bgr, box), frame.frame_index, pts_us};
        auto& p = next.pose;
        auto live = std::find_if(active_.begin(), active_.end(),
            [&](const Anchor& a) { return a.pose.track_id == t.id; });
        if (live != active_.end()) {
            if (live->frame_index == frame.frame_index) continue;
            const auto& old = live->pose;
            const float rate = 1e6f / static_cast<float>(pts_us - live->pts_us);
            p.vx = (cx(p) - cx(old)) * rate;
            p.vy = (cy(p) - cy(old)) * rate;
            p.unique_lesion_id = old.unique_lesion_id;
            if (!p.diameter_mm) p.diameter_mm = old.diameter_mm;
            if (p.vascular_density_index < 0) p.vascular_density_index = old.vascular_density_index;
            *live = next;
        } else {
            auto best = ghosts_.end();
            double cost = 0.65;
            for (auto it = ghosts_.begin(); it != ghosts_.end(); ++it) {
                const double candidate = distance(*it, next, diagonal);
                if (candidate < cost) {
                    best = it;
                    cost = candidate;
                }
            }
            if (best != ghosts_.end()) {
                p.unique_lesion_id = best->pose.unique_lesion_id;
                if (!p.diameter_mm) p.diameter_mm = best->pose.diameter_mm;
                if (p.vascular_density_index < 0) p.vascular_density_index = best->pose.vascular_density_index;
                ghosts_.erase(best);
                ++events_.reid_recall_count;
            } else {
                p.unique_lesion_id = ++events_.unique_lesion_count;
            }
            active_.push_back(next);
        }
        if (primary) events_.unique_lesion_id = p.unique_lesion_id;
        if (memory_.link_count < RT_MAX_TRACKS)
            memory_.links[memory_.link_count++] = {t.id, p.unique_lesion_id};
    }
    for (const auto& ghost : ghosts_) {
        auto& g = memory_.ghosts[memory_.ghost_count++];
        g = ghost.pose;
        g.seconds_away = static_cast<double>(pts_us - ghost.pts_us) / 1e6;
    }
    return events_;
}

} // namespace rt
