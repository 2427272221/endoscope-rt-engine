#include "ort_session.hpp"

#include <cpu_provider_factory.h>

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace rt {

const char* execution_provider_preference_name(
    ExecutionProviderPreference preference) noexcept {
    switch (preference) {
    case ExecutionProviderPreference::Auto:
        return "auto";
    case ExecutionProviderPreference::Cpu:
        return "cpu";
    case ExecutionProviderPreference::OpenVINO:
        return "openvino";
    case ExecutionProviderPreference::Dml:
        return "dml";
    }
    return "auto";
}

ExecutionProviderPreference parse_execution_provider_preference(
    const std::string& value) {
    std::string normalized = value;
    std::transform(normalized.begin(), normalized.end(), normalized.begin(),
                   [](unsigned char character) {
                       return static_cast<char>(std::tolower(character));
                   });
    if (normalized == "auto") {
        return ExecutionProviderPreference::Auto;
    }
    if (normalized == "cpu") {
        return ExecutionProviderPreference::Cpu;
    }
    if (normalized == "openvino") {
        return ExecutionProviderPreference::OpenVINO;
    }
    if (normalized == "dml") {
        return ExecutionProviderPreference::Dml;
    }
    throw std::invalid_argument(
        "execution provider must be auto, cpu, openvino, or dml");
}

std::vector<ExecutionProviderPreference> execution_provider_candidates(
    ExecutionProviderPreference requested,
    const std::vector<std::string>& available_providers) {
    const auto available = [&](const char* provider) {
        return std::find(available_providers.begin(), available_providers.end(),
                         provider) != available_providers.end();
    };
    if (requested == ExecutionProviderPreference::Auto) {
        std::vector<ExecutionProviderPreference> candidates;
        if (available("OpenVINOExecutionProvider")) {
            candidates.push_back(ExecutionProviderPreference::OpenVINO);
        }
        if (available("DmlExecutionProvider")) {
            candidates.push_back(ExecutionProviderPreference::Dml);
        }
        candidates.push_back(ExecutionProviderPreference::Cpu);
        return candidates;
    }
    if (requested == ExecutionProviderPreference::Cpu) {
        return {ExecutionProviderPreference::Cpu};
    }
    const char* provider = requested == ExecutionProviderPreference::OpenVINO
        ? "OpenVINOExecutionProvider"
        : "DmlExecutionProvider";
    if (available(provider)) {
        return {requested, ExecutionProviderPreference::Cpu};
    }
    return {ExecutionProviderPreference::Cpu};
}

namespace {

const char* provider_runtime_name(ExecutionProviderPreference preference) {
    switch (preference) {
    case ExecutionProviderPreference::Cpu:
        return "CPUExecutionProvider";
    case ExecutionProviderPreference::OpenVINO:
        return "OpenVINOExecutionProvider";
    case ExecutionProviderPreference::Dml:
        return "DmlExecutionProvider";
    case ExecutionProviderPreference::Auto:
        break;
    }
    return "CPUExecutionProvider";
}

void append_execution_provider(
    Ort::SessionOptions& options, ExecutionProviderPreference preference) {
    switch (preference) {
    case ExecutionProviderPreference::Cpu:
        options.AppendExecutionProvider_CPU(1);
        return;
    case ExecutionProviderPreference::OpenVINO:
        options.AppendExecutionProvider_OpenVINO_V2({});
        return;
    case ExecutionProviderPreference::Dml:
        options.AppendExecutionProvider("DML", {});
        return;
    case ExecutionProviderPreference::Auto:
        break;
    }
    throw std::invalid_argument("auto is not a concrete execution provider");
}

}  // namespace

SessionBundle create_session_bundle(
    Ort::Env& environment, const std::filesystem::path& model_path,
    int intra_threads, ExecutionProviderPreference requested) {
    const std::vector<std::string> available = Ort::GetAvailableProviders();
    const std::vector<ExecutionProviderPreference> candidates =
        execution_provider_candidates(requested, available);

    std::string last_error;
    for (const ExecutionProviderPreference candidate : candidates) {
        const char* provider = provider_runtime_name(candidate);
        try {
            Ort::SessionOptions options;
            options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            options.SetIntraOpNumThreads(intra_threads);
            options.SetInterOpNumThreads(1);
            append_execution_provider(options, candidate);
            auto session = std::make_unique<Ort::Session>(
                environment, model_path.c_str(), options);
            const bool fallback =
                (requested == ExecutionProviderPreference::Auto &&
                 candidate == ExecutionProviderPreference::Cpu) ||
                (requested != ExecutionProviderPreference::Auto &&
                 candidate != requested);
            return {std::move(session), provider, fallback};
        } catch (const Ort::Exception& error) {
            last_error = error.what();
        } catch (const std::exception& error) {
            last_error = error.what();
        }
    }
    throw std::runtime_error("unable to initialize an execution provider: " +
                             last_error);
}

}  // namespace rt
