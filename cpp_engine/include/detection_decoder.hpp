#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rt {

struct DetectionShape {
    int channels = 0;
    int boxes = 0;
    std::size_t elements() const { return static_cast<std::size_t>(channels) * boxes; }
};

DetectionShape detection_shape(const std::vector<int64_t>& shape);

struct Detection {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    int class_id = 0;
};

struct DetectionScratch {
    std::vector<Detection> candidates;
    std::vector<std::size_t> order;
    std::vector<Detection> kept;  // Only class 0 reaches the tracker.
    std::vector<Detection> forceps;

    DetectionScratch();
    // Frame-wide scaling commutes with class-wise NMS. Forceps are not lesions.
    bool attenuate_polyps(float scale, float threshold = 0.15f);
};

std::size_t decode_detections(const float* output,
                              int channels,
                              int boxes,
                              int frame_width,
                              int frame_height,
                              int model_size,
                              DetectionScratch& scratch,
                              float confidence_threshold = 0.15f);

}  // namespace rt
