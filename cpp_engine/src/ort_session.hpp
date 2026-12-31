#pragma once

#include "pipeline_engine.hpp"

#include <onnxruntime_cxx_api.h>

#include <filesystem>
#include <memory>
#include <string_view>

namespace rt {

struct DmlContext;

struct SessionBundle {
    std::unique_ptr<Ort::Session> session;
    const char* active_ep = "unknown";
    std::string device_label;
    bool host_binding = false;
    bool fallback = false;
    std::shared_ptr<DmlContext> dml;

    std::string_view preprocess_mode(std::string_view requested) const noexcept {
        // CPU and OpenVINO-CPU consume host tensors. Avoid synchronous GPU readback.
        return requested == "auto" && host_binding ? std::string_view("cpu") : requested;
    }
};

Ort::SessionOptions detector_options(int intra_threads, bool spin);

SessionBundle create_session_bundle(
    Ort::Env& environment, const std::filesystem::path& model_path,
    int intra_threads, ExecutionProviderPreference requested, int gpu_id = 0, bool spin = false);

}  // namespace rt
