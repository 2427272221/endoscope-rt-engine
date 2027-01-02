#include "multi_lesion_tracker.hpp"
#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace {
using rt::Detection;
constexpr Detection fov{10, 10, 110, 110};
constexpr Detection main_box{20, 20, 60, 60, .9f};
constexpr Detection tiny{80, 80, 90, 90, .45f};
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
}

void test_av34_sequence() {
    for (const bool enabled : {false, true}) {
        rt::SafetyFirstMultiTracker tracker;
        std::array boxes{main_box, tiny};
        for (int frame = 0; frame <= 12; ++frame) {
            const bool weak = frame >= 1 && frame <= 11;
            boxes[1].score = weak ? .32f : .45f;
            const auto s = tracker.update(boxes, fov, frame, enabled, false, main_box);
            check(s.active_lesion_count == (weak && !enabled ? 1 : 2), "observed count");
            check(s.lesions[0].primary && s.lesions[0].id == 1, "primary lock");
            if (s.active_lesion_count == 2) {
                check(!s.lesions[1].primary && s.lesions[1].id == (enabled || !frame ? 2u : 3u), "secondary ID");
                check(s.lesions[1].rescued == weak, "low flag");
            }
            check(s.small_lesion_rescued_count == (enabled ? static_cast<unsigned>(std::min(11, frame)) : 0u), "target-frame count");
            check(s.mean_iou == (frame ? 1.f : 0.f), "matched IoU");
        }
    }
}

void test_av34_thresholds() {
    rt::SafetyFirstMultiTracker tracker;
    std::array boxes{Detection{20, 20, 40, 40, .45f}, tiny};
    tracker.update(boxes, fov, 0);
    boxes[0].score = boxes[1].score = .25f;
    const auto first = tracker.update(boxes, fov, 1);
    check(first.active_lesion_count == 1 && first.lesions[0].id == 2, "strict 4 percent and inclusive .25");
    for (int i = 2; i < 5; ++i) {
        const auto s = tracker.update(boxes, fov, i, true, true);
        check(s.active_lesion_count == (i == 4 ? 1 : 2), "bounded blur rescue");
    }
    boxes[1].score = .249f;
    check(tracker.update(boxes, fov, 5).active_lesion_count == 0, "below low");
    tracker.clear_tracks();
    check(!tracker.update(boxes, fov, 6, true, true).active_lesion_count, "low cannot create");
    boxes[0].score = .45f;
    tracker.update(boxes, fov, 7);
    boxes[0].score = .32f;
    check(!tracker.update(boxes, fov, 11, true, true).active_lesion_count, "source gap");
}

void test_av34_capacity() {
    rt::SafetyFirstMultiTracker tracker;
    std::array<Detection, 10> boxes{};
    for (int i = 0; i < 10; ++i) {
        const float x = 10.f + 10.f * static_cast<float>(i);
        boxes[i] = {x, 20, x + 8, 30, .9f};
    }
    auto s = tracker.update(boxes, fov, 0);
    check(s.active_lesion_count == 8, "capacity");
    for (auto& b : boxes) b.score = .32f;
    s = tracker.update(boxes, fov, 1);
    check(s.small_lesion_rescued_count == 8 && s.matches == 8, "simultaneous rescue");
    for (int i = 0; i < 8; ++i) check(s.lesions[i].id == static_cast<unsigned>(i + 1), "unique IDs");
    check(!tracker.update(boxes, fov, 2, false).active_lesion_count, "hot off");
    check(tracker.update(boxes, fov, 3).small_lesion_rescued_count == 16, "hot on");
}

void test_av34_competition() {
    rt::SafetyFirstMultiTracker tracker;
    tracker.update(std::array{tiny}, fov, 0);
    std::array boxes{tiny, tiny, main_box, main_box};
    boxes[0].score = .32f;
    boxes[1].x1 += 2;
    boxes[2].class_id = 1;
    boxes[3].score = std::numeric_limits<float>::quiet_NaN();
    auto s = tracker.update(boxes, fov, 1);
    check(s.matches == 1 && s.active_lesion_count == 1 && s.small_lesion_rescued_count == 0 &&
          s.mean_iou == .8f && s.lesions[0].id == 1, "high before low, exclude tools");
    boxes[0].score = .9f;
    tracker.update(boxes, fov, 2);
    boxes[0].score = .32f;
    s = tracker.update(std::span(boxes).first(1), fov, 3);
    check(s.matches == 1 && s.active_lesion_count == 1 && s.small_lesion_rescued_count == 1, "one-to-one");
}
