#include "pipeline_engine.hpp"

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

}  // namespace rt
