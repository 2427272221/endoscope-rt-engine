#pragma once

#include "artifact_detector.hpp"
#include "optical_flow_tracker.hpp"
#include "rt_c_api.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace rt {

enum class WorkflowPhase : std::int32_t {
    ADVANCEMENT = 0, WITHDRAWAL_INSPECTION = 1, CLOSEUP_VASCULAR = 2,
    MUCOSAL_WASH = 3, INTERVENTION = 4
};
std::string_view phase_name(WorkflowPhase phase) noexcept;

struct WorkflowStats {
    WorkflowPhase phase = WorkflowPhase::ADVANCEMENT;
    double effective_withdrawal_sec = 0;
    std::uint32_t autodoc_captured_count = 0;
    std::uint64_t workflow_phase_ns = 0;
};

struct PhaseStart {
    WorkflowPhase phase;
    int frame_index;
    std::int64_t pts_us;
};

class WorkflowPhaseEngine {
public:
    void reset() noexcept { *this = {}; }
    WorkflowStats observe(const TrackerFrame& frame, const ArtifactMetrics& optical,
                          double vdi, bool instrument, bool bypass,
                          std::int64_t pts_us, double fps) noexcept;
private:
    WorkflowStats stats_;
    WorkflowPhase direction_ = WorkflowPhase::ADVANCEMENT;
    WorkflowPhase pending_ = WorkflowPhase::ADVANCEMENT;
    int streak_ = 0, last_frame_ = -1;
    double dwell_ = 0;
    std::int64_t last_pts_ = -1;
};

// A frame winning several keys occupies only one gallery slot.
struct PhotoTarget {
    std::uint32_t unique_lesion_id;
    double score;
};
struct Photo {
    PhaseStart source;
    double quality_score, laplacian_variance, glare_ratio, centeredness, confidence;
    bool phase_best;
    std::vector<PhotoTarget> lesions;
    std::shared_ptr<const std::string> png;
};
struct PhotoSnapshot {
    std::vector<Photo> photos;
    std::uint64_t evaluated = 0, dropped = 0;
    double quality_sum = 0;
    std::string json(const WorkflowStats& stats, const std::vector<PhaseStart>& timeline,
                     bool thumbnails = true) const;
};

class AutoPhotoDocManager {
public:
    static constexpr std::size_t capacity = 24;
    AutoPhotoDocManager(int width, int height);
    ~AutoPhotoDocManager();
    // One producer. The queue owns its pixels before submit returns.
    bool submit(const cv::Mat& bgr, const TrackerFrame& frame, const ArtifactMetrics& optical,
                const RtLesionMemory& links, WorkflowPhase phase, std::int64_t pts_us) noexcept;
    void reset();
    void drain(); // EOF / tests only
    std::uint32_t count() const noexcept;
    PhotoSnapshot snapshot() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace rt
