#pragma once

#include <cstddef>
#include <vector>

namespace rt {

struct Detection {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
};

struct DetectionScratch {
    std::vector<Detection> candidates;
    std::vector<std::size_t> order;
    std::vector<Detection> kept;

    DetectionScratch();
};

std::size_t decode_detections(const float* output,
                              int channels,
                              int boxes,
                              int frame_width,
                              int frame_height,
                              int model_size,
                              DetectionScratch& scratch);

}  // namespace rt
