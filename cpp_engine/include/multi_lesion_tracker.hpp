#pragma once

#include "detection_decoder.hpp"
#include <array>
#include <cstdint>
#include <span>

namespace rt {

struct ActiveLesion {
    std::uint32_t id = 0;
    Detection box{};
    bool primary = false;
    bool rescued = false;
};

struct MultiLesionStats {
    static constexpr int capacity = 8;
    bool safety_first_active = true;
    int active_lesion_count = 0;
    std::uint32_t small_lesion_rescued_count = 0;
    float mean_iou = 0;
    int matches = 0;
    std::uint64_t compute_ns = 0;
    std::array<ActiveLesion, capacity> lesions{};
};

// 输入为 NMS 和质量衰减后的候选。仅实测框进入输出，短暂缺测只保留关联状态。
class SafetyFirstMultiTracker {
public:
    MultiLesionStats update(std::span<const Detection> detections, const Detection& fov,
                            int frame, bool safety_first = true, bool blurred = false,
                            const Detection& primary = {}) noexcept;
    void clear_tracks() noexcept { slots_ = {}; }

private:
    struct Slot {
        std::uint32_t id = 0;
        Detection box{};
        int last = 0;
        int weak_run = 0;
    };
    std::array<Slot, MultiLesionStats::capacity> slots_{};
    std::uint32_t next_ = 1, rescued_ = 0;
};

}  // namespace rt
