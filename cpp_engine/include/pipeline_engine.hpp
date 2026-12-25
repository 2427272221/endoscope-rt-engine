#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace rt {

struct PipelineConfig {
    std::string model = "models/polyp_best.onnx";
    std::string video = "data/test_videos/102.mp4";
    std::string mode = "ring";
    std::string metrics_path;
    std::string trace_path;
    int threads = 0;
    int warmup = 3;
    int capacity = 4;
    bool pin_cores = false;
};

struct PipelineSummary {
    std::size_t captured = 0;
    std::size_t inferred = 0;
    std::size_t overwritten = 0;
    std::size_t skipped = 0;
    std::size_t result_overwritten = 0;
    std::size_t result_skipped = 0;
    double avg_e2e_ms = 0.0;
    double p95_e2e_ms = 0.0;
    double p99_e2e_ms = 0.0;
    double max_e2e_ms = 0.0;
    double effective_fps = 0.0;
    double avg_preprocess_ms = 0.0;
    double avg_infer_ms = 0.0;
    double avg_decode_ms = 0.0;
    double avg_quality_ms = 0.0;
    double avg_postprocess_ms = 0.0;
    double pipeline_wall_s = 0.0;
};

PipelineSummary run_pipeline(const PipelineConfig& config);

}  // namespace rt
