#include "multi_lesion_tracker.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace rt {
namespace {
float area(const Detection& d) noexcept {
    return std::max(0.f, d.x2 - d.x1) * std::max(0.f, d.y2 - d.y1);
}

float intersection(const Detection& a, const Detection& b) noexcept {
    return area({std::max(a.x1, b.x1), std::max(a.y1, b.y1),
                 std::min(a.x2, b.x2), std::min(a.y2, b.y2)});
}

float iou(const Detection& a, const Detection& b) noexcept {
    const float common = intersection(a, b);
    return common > 0 ? common / (area(a) + area(b) - common) : 0.f;
}
}  // namespace

MultiLesionStats SafetyFirstMultiTracker::update(std::span<const Detection> detections,
        const Detection& fov, int frame, bool safety_first, bool blurred, const Detection& primary) noexcept {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    MultiLesionStats result;
    result.safety_first_active = safety_first;
    const float field = area(fov);
    // 兼容每三帧检测一次。过期框不能被低分候选重新激活。
    for (auto& slot : slots_) {
        if (slot.id && (frame <= slot.last || static_cast<std::int64_t>(frame) - slot.last > 3))
            slot = {};
    }
    std::array<const Detection*, MultiLesionStats::capacity> used{};
    auto available = [&](const Detection& d) {
        return d.class_id == 0 && d.score >= .25f && d.score <= 1.f &&
               std::isfinite(area(d)) && intersection(d, fov) > 0 &&
               std::find(used.begin(), used.end(), &d) == used.end();
    };
    auto observe = [&](Slot& slot, const Detection& d, bool low) {
        slot.box = d;
        slot.last = frame;
        slot.weak_run = low ? std::min(2, slot.weak_run + 1) : 0;
        if (low && rescued_ < std::numeric_limits<std::uint32_t>::max()) ++rescued_;
        const int index = result.active_lesion_count++;
        used[index] = &d;
        result.lesions[index] = {slot.id, d, false, low};
    };

    // 每次选全局最大 IoU。高分匹配先占用轨迹和框，第二轮只处理剩余轨迹。
    auto associate = [&](bool low) {
        for (;;) {
            Slot* best = nullptr;
            const Detection* candidate = nullptr;
            float overlap = 0;
            for (auto& slot : slots_) {
                if (!slot.id || slot.last == frame) continue;
                for (const auto& d : detections) {
                    if ((d.score < .45f) != low || !available(d)) continue;
                    if (low && !(intersection(d, fov) * 25.f < field ||
                                 (blurred && slot.weak_run < 2))) continue;
                    const float similarity = iou(slot.box, d);
                    if (similarity >= (low ? .30f : .20f) && similarity > overlap) {
                        overlap = similarity;
                        candidate = &d;
                        best = &slot;
                    }
                }
            }
            if (!best) break;
            observe(*best, *candidate, low);
            result.mean_iou += overlap;
            ++result.matches;
        }
    };
    associate(false);
    if (safety_first) associate(true);
    if (result.matches) result.mean_iou /= static_cast<float>(result.matches);

    // 新轨迹只能从高分框建立。优先使用空槽，其次替换最久未观测的槽。
    while (result.active_lesion_count < MultiLesionStats::capacity) {
        const Detection* next = nullptr;
        for (const auto& d : detections)
            if (d.score >= .45f && available(d) && (!next || d.score > next->score)) next = &d;
        if (!next) break;
        Slot* target = nullptr;
        for (auto& slot : slots_) {
            if (!slot.id) { target = &slot; break; }
            if (slot.last != frame && (!target || slot.last < target->last)) target = &slot;
        }
        if (!target) break;
        target->id = next_++;
        observe(*target, *next, false);
    }

    // 主锁定由原光流追踪器决定。两个 ID 空间独立，不能按数值相等去重。
    float best = 0;
    ActiveLesion* locked = nullptr;
    for (int i = 0; i < result.active_lesion_count; ++i) {
        auto& lesion = result.lesions[i];
        const float similarity = iou(lesion.box, primary);
        if (similarity >= .2f && similarity > best) {
            best = similarity;
            locked = &lesion;
        }
    }
    if (locked) locked->primary = true;
    result.small_lesion_rescued_count = rescued_;
    result.compute_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    return result;
}

}  // namespace rt
