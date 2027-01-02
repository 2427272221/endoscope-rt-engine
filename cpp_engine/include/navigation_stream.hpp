#pragma once

#include "openigtl_server.hpp"
#include "boundary_uncertainty.hpp"
#include "lumen_mosaic.hpp"
#include "lumen_odometry.hpp"
#include <chrono>
#include "polyp_memory_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace rt {

// Project image-plane observations into a case-local, approximate RAS frame.
// Keep last observed world positions through coasting and ghost transitions.
class NavigationStream {
    struct Observation {
        std::int64_t pts_us;
        IgtlPoint point;
    };
    std::unordered_map<std::uint32_t, Observation> last_;
    LumenConstrainedOdometry pose_;
    double yaw_ = 0;
    float spacing_ = 1;
    OdometryStats latest_;
    std::int64_t previous_ = -1;

public:
    void reset() {
        pose_ = {};
        latest_ = {};
        yaw_ = 0;
        previous_ = -1;
        last_.clear();
    }

    OdometryStats advance(cv::Size size, const TrackerFrame& frame, const SweepStats& sweep,
                          const RtPhysicalSize& physical, const LumenOptics& optics,
                          std::int64_t pts_us, bool bypass, bool damping = true) {
        using namespace std::chrono;
        const auto start = steady_clock::now();
        if (previous_ > pts_us) reset();
        const float diagonal = frame.fov_diag > 0 ? frame.fov_diag :
            std::hypot(static_cast<float>(size.width), static_cast<float>(size.height));
        spacing_ = physical.scale_calibrated && physical.scale_mm_per_px > 0
            ? physical.scale_mm_per_px : 50.f / diagonal;
        if (!bypass && pts_us > previous_ && previous_ >= 0 && frame.coherent_flow) {
            pose_.advance(-spacing_ * sweep.sweep_dx_px, spacing_ * sweep.sweep_dy_px, optics, damping);
            if (std::isfinite(frame.cam_dtheta)) yaw_ += frame.cam_dtheta;
        }
        previous_ = bypass ? -1 : pts_us;
        latest_ = pose_.stats();
        latest_.odom_lcc_gain = frame.odom_lcc_gain;
        latest_.odom_compute_ns = frame.odom_lcc_ns +
            duration_cast<nanoseconds>(steady_clock::now() - start).count();
        return latest_;
    }

    void publish(OpenIgtlServer& server, const cv::Mat& image, const TrackerFrame& frame,
                 const SweepStats& sweep, const RtPhysicalSize& physical,
                 const RtLesionMemory& memory, std::int64_t pts_us, bool bypass, bool send_frame = true,
                 const InstrumentStats& tool = {}, const LumenStats& lumen = {},
                 const BoundaryStats& boundary = {}) {
        const float w = static_cast<float>(image.cols), h = static_cast<float>(image.rows);
        const float spacing = spacing_;
        const float c = static_cast<float>(std::cos(yaw_)), s = static_cast<float>(std::sin(yaw_));
        const float tx = latest_.x_mm, ty = latest_.y_mm;
        const float z = static_cast<float>(sweep.sweep_depth_mm);
        std::array<IgtlPoint, RT_MAX_TRACKS + RT_MAX_GHOSTS + 1> points{};
        std::size_t count = 0;
        std::erase_if(last_, [pts_us](const auto& pair) { return pts_us - pair.second.pts_us > 15000000; });
        for (std::uint32_t i = 0; !bypass && i < memory.link_count && i < RT_MAX_TRACKS; ++i) {
            const auto& link = memory.links[i];
            const auto it = std::find_if(frame.tracks.begin(), frame.tracks.end(), [&](const TrackInfo& t) {
                return t.id == link.track_id && t.observed && t.state == TrackState::Confirmed;
            });
            if (it == frame.tracks.end()) continue;
            const auto& b = it->box;
            const float u = (std::clamp(b.x1, 0.f, w) + std::clamp(b.x2, 0.f, w) - w) * .5f * spacing;
            const float v = (h - std::clamp(b.y1, 0.f, h) - std::clamp(b.y2, 0.f, h)) * .5f * spacing;
            const float radius = frame.primary_track_id == it->id ? physical.physical_diameter_mm * .5f : 0;
            const IgtlPoint p{link.unique_lesion_id, false, {tx + c*u - s*v, ty + s*u + c*v, z}, radius};
            last_[p.id] = {pts_us, p};
            points[count++] = p;
        }
        for (std::uint32_t i = 0; !bypass && i < memory.ghost_count && i < RT_MAX_GHOSTS; ++i) {
            const auto it = last_.find(memory.ghosts[i].unique_lesion_id);
            if (it == last_.end()) continue;
            points[count] = it->second.point;
            points[count++].ghost = true;
        }
        if (!send_frame) return;
        if (!bypass && tool.tool_present) {
            const float u = (tool.tool_tip_x - .5f) * w * spacing;
            const float v = (.5f - tool.tool_tip_y) * h * spacing;
            points[count++] = {0, false, {tx + c*u - s*v, ty + s*u + c*v, z}, 0, true,
                               tool.tool_interaction_active, tool.tool_lesion_distance_mm};
        }
        server.publish({static_cast<std::uint32_t>(frame.frame_index), OpenIgtlServer::timestamp(),
                        image.cols, image.rows, image.step[0], image.data, spacing,
                        {c, s, 0, -s, c, 0, 0, 0, 1, tx, ty, z}, std::span(points).first(count), &lumen, &boundary, &latest_});
    }
};

} // namespace rt
