#include "detection_decoder.hpp"

#include <algorithm>
#include <stdexcept>

namespace rt {
namespace {

constexpr int kOutputBoxes = 3549;
constexpr float kConfidenceThreshold = 0.15f;
constexpr float kIouThreshold = 0.45f;

}  // namespace

DetectionScratch::DetectionScratch() {
    candidates.reserve(kOutputBoxes);
    order.reserve(kOutputBoxes);
    kept.reserve(kOutputBoxes);
}

std::size_t decode_detections(const float* output,
                              int channels,
                              int boxes,
                              int frame_width,
                              int frame_height,
                              int model_size,
                              DetectionScratch& scratch) {
    if (output == nullptr || channels < 5 || boxes <= 0 ||
        frame_width <= 0 || frame_height <= 0 || model_size <= 0) {
        throw std::invalid_argument("invalid detection input");
    }

    scratch.candidates.clear();
    const float scale_x = static_cast<float>(frame_width) /
                          static_cast<float>(model_size);
    const float scale_y = static_cast<float>(frame_height) /
                          static_cast<float>(model_size);
    const float max_x = static_cast<float>(frame_width);
    const float max_y = static_cast<float>(frame_height);

    for (int index = 0; index < boxes; ++index) {
        const float score = output[4 * boxes + index];
        if (!(score >= kConfidenceThreshold)) {
            continue;
        }
        const float center_x = output[index];
        const float center_y = output[boxes + index];
        const float width = output[2 * boxes + index];
        const float height = output[3 * boxes + index];
        const float x1 = std::clamp((center_x - width * 0.5f) * scale_x, 0.0f, max_x);
        const float y1 = std::clamp((center_y - height * 0.5f) * scale_y, 0.0f, max_y);
        const float x2 = std::clamp((center_x + width * 0.5f) * scale_x, 0.0f, max_x);
        const float y2 = std::clamp((center_y + height * 0.5f) * scale_y, 0.0f, max_y);
        if (!(x2 > x1 && y2 > y1)) {
            continue;
        }
        scratch.candidates.push_back({x1, y1, x2, y2, score});
    }

    scratch.order.resize(scratch.candidates.size());
    for (std::size_t index = 0; index < scratch.order.size(); ++index) {
        scratch.order[index] = index;
    }
    std::sort(scratch.order.begin(), scratch.order.end(),
              [&](std::size_t left, std::size_t right) {
                  return scratch.candidates[left].score >
                         scratch.candidates[right].score;
              });

    scratch.kept.clear();
    for (const std::size_t index : scratch.order) {
        const Detection& candidate = scratch.candidates[index];
        bool suppressed = false;
        for (const Detection& selected : scratch.kept) {
            const float inter_x1 = std::max(candidate.x1, selected.x1);
            const float inter_y1 = std::max(candidate.y1, selected.y1);
            const float inter_x2 = std::min(candidate.x2, selected.x2);
            const float inter_y2 = std::min(candidate.y2, selected.y2);
            const float inter_width = std::max(0.0f, inter_x2 - inter_x1);
            const float inter_height = std::max(0.0f, inter_y2 - inter_y1);
            const float intersection = inter_width * inter_height;
            const float candidate_area =
                (candidate.x2 - candidate.x1) * (candidate.y2 - candidate.y1);
            const float selected_area =
                (selected.x2 - selected.x1) * (selected.y2 - selected.y1);
            const float union_area = candidate_area + selected_area - intersection;
            if (union_area > 0.0f && intersection / union_area > kIouThreshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            scratch.kept.push_back(candidate);
        }
    }
    return scratch.kept.size();
}

}  // namespace rt
