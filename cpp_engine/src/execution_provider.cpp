#include "ort_session.hpp"
#include <thread>

#include <cpu_provider_factory.h>
#include <opencv2/core.hpp>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <bit>
#endif

#include "execution_provider.hpp"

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
        if (available("DmlExecutionProvider")) {
            candidates.push_back(ExecutionProviderPreference::Dml);
        }
        if (available("OpenVINOExecutionProvider")) {
            candidates.push_back(ExecutionProviderPreference::OpenVINO);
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

// Query the loaded ORT, not a separately installed provider or DirectML DLL.
std::shared_ptr<DmlContext> append_dml(Ort::SessionOptions& options, int gpu_id) {
    options.DisableMemPattern();
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
#ifdef _WIN32
    const void* extension = nullptr;
    const Ort::Status lookup(Ort::GetApi().GetExecutionProviderApi(
        "DML", ORT_API_VERSION, &extension));
    if (lookup.IsOK() && extension) {
        const auto* api = static_cast<const OrtDmlApi*>(extension);
        Ort::ThrowOnError(api->SessionOptionsAppendExecutionProvider_DML(options, gpu_id));

        // ORT owns the queue. GetDevice takes a reference to the exact D3D12
        // device used by this provider, including on non-default adapters.
        ID3D12CommandQueue* queue = nullptr;
        if (api->GetDMLCommandQueue && api->CreateGPUAllocationFromD3DResource &&
            api->FreeGPUAllocation &&
            Ort::Status(api->GetDMLCommandQueue(options, &queue)).IsOK() && queue) {
            auto context = std::make_shared<DmlContext>();
            context->api = api;
            if (SUCCEEDED(queue->GetDevice(IID_PPV_ARGS(context->device.GetAddressOf())))) {
                return context;
            }
        }
        // A functioning DML session does not require external buffer sharing.
        return {};
    }
    using Factory = OrtStatus* (ORT_API_CALL*)(OrtSessionOptions*, int);
    if (auto module = GetModuleHandleW(L"onnxruntime.dll")) {
        if (auto fn = GetProcAddress(module, "OrtSessionOptionsAppendExecutionProvider_DML")) {
            Ort::ThrowOnError(std::bit_cast<Factory>(fn)(options, gpu_id));
            return {};
        }
    }
#endif
    options.AppendExecutionProvider("DML", {{"device_id", std::to_string(gpu_id)}});
    return {};
}

}  // namespace

Ort::SessionOptions detector_options(int intra_threads, bool spin) {
    // Reserve room for decode, tracking and media. An explicit --threads wins.
    if (intra_threads == 0) {
        const auto logical = std::thread::hardware_concurrency();
        intra_threads = static_cast<int>(std::min(4u, logical > 3 ? logical - 3 : 1u));
    }
    Ort::SessionOptions options;
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    options.SetIntraOpNumThreads(intra_threads);
    options.SetInterOpNumThreads(1);
    options.AddConfigEntry("session.intra_op.allow_spinning", spin ? "1" : "0");
    return options;
}

SessionBundle create_session_bundle(
    Ort::Env& environment, const std::filesystem::path& model_path,
    int intra_threads, ExecutionProviderPreference requested, int gpu_id, bool spin) {
    using EP = ExecutionProviderPreference;
    if (gpu_id < 0) throw std::invalid_argument("negative DirectML adapter index");
    const auto candidates = execution_provider_candidates(requested, Ort::GetAvailableProviders());
    for (const auto candidate : candidates) {
        // Do not use OpenVINO AUTO: it can silently choose CPU on a GPU host.
        const bool ov = candidate == EP::OpenVINO;
        for (int attempt = 0; attempt < (ov ? 2 : 1); ++attempt) {
            try {
                auto options = detector_options(intra_threads, spin);
                if (candidate != EP::Cpu) {
                    options.AddConfigEntry("session.record_ep_graph_assignment_info", "1");
                }
                std::string label;
                std::shared_ptr<DmlContext> dml;
                if (candidate == EP::Dml) {
                    dml = append_dml(options, gpu_id);
                    label = "DML:GPU" + std::to_string(gpu_id);
                } else if (ov) {
                    const char* device = attempt == 0 ? "GPU" : "CPU";
                    options.AppendExecutionProvider_OpenVINO_V2({{"device_type", device}});
                    label = std::string("OpenVINO:") + device;
                } else {
                    options.AppendExecutionProvider_CPU(1);
                    label = cv::checkHardwareSupport(CV_CPU_AVX2) ? "CPU:AVX2" : "CPU:generic";
                }
                auto session = std::make_unique<Ort::Session>(environment, model_path.c_str(), options);
                const char* provider = provider_runtime_name(candidate);
                if (candidate != EP::Cpu) {
                    // A successful append alone does not imply this model uses the EP.
                    const auto graphs = session->GetEpGraphAssignmentInfo();
                    if (std::none_of(graphs.begin(), graphs.end(), [&](const auto& graph) {
                            return graph.GetEpName() == provider && !graph.GetNodes().empty();
                        })) continue;
                }
                // BindInput may copy to a GPU at bind time, before a reused slot
                // has been populated. Run with CPU tensors per frame in that case.
                const bool host_binding = candidate == EP::Cpu || (ov && attempt == 1);
                const bool fallback = attempt != 0 || (requested == EP::Auto
                    ? candidate == EP::Cpu || candidate != candidates.front() : candidate != requested);
                return {std::move(session), provider, std::move(label), host_binding, fallback, std::move(dml)};
            } catch (const Ort::Exception&) {
                if (candidate == EP::Cpu) throw;
            }
        }
    }
    throw std::runtime_error("no execution provider available");
}

}  // namespace rt
