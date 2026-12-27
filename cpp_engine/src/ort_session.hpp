#pragma once

#include "pipeline_engine.hpp"

#include <onnxruntime_cxx_api.h>

#include <filesystem>
#include <memory>

namespace rt {

struct SessionBundle {
    std::unique_ptr<Ort::Session> session;
    const char* active_ep;
    bool fallback = false;
};

SessionBundle create_session_bundle(
    Ort::Env& environment, const std::filesystem::path& model_path,
    int intra_threads, ExecutionProviderPreference requested);

}  // namespace rt
