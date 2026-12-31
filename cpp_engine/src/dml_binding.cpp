#include "dml_binding.hpp"

#include "d3d11_preprocessor.hpp"
#include "ort_session.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include "execution_provider.hpp"
#endif

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace rt {

#ifdef _WIN32
namespace {

struct FreeAllocation {
    const OrtDmlApi* api;

    void operator()(void* allocation) const noexcept {
        if (auto* error = api->FreeGPUAllocation(allocation)) {
            Ort::GetApi().ReleaseStatus(error);
        }
    }
};

bool create_buffer(ID3D12Device& device, std::uint64_t bytes, ID3D12Resource** buffer) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    heap.CreationNodeMask = 1;
    heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    return SUCCEEDED(device.CreateCommittedResource(
        &heap, D3D12_HEAP_FLAG_SHARED, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        nullptr, IID_PPV_ARGS(buffer)));
}

}  // namespace
#endif

struct DmlBinding::Impl {
    Ort::Session& session;
    std::string output_name;
#ifdef _WIN32
    // Destruction order: binding, tensor, DML allocation, D3D12 buffer.
    Microsoft::WRL::ComPtr<ID3D12Resource> buffer;
    std::unique_ptr<void, FreeAllocation> allocation;
    Ort::Value input{nullptr};
#endif
    Ort::IoBinding binding;

#ifdef _WIN32
    Impl(SessionBundle& bundle, const char* name)
        : session(*bundle.session), output_name(name),
          allocation(nullptr, FreeAllocation{bundle.dml->api}), binding(session) {}
#endif
};

DmlBinding::DmlBinding() = default;
DmlBinding::~DmlBinding() = default;
DmlBinding::DmlBinding(DmlBinding&&) noexcept = default;
DmlBinding& DmlBinding::operator=(DmlBinding&&) noexcept = default;

bool DmlBinding::init(SessionBundle& bundle, D3d11Preprocessor& gpu, int image_size,
                      const char* input_name, const char* output_name, Ort::Value& output) {
    impl_.reset();
#ifdef _WIN32
    if (!bundle.dml || !gpu.active() || image_size <= 0) return false;
    const auto side = static_cast<std::uint64_t>(image_size);
    const auto elements = 3 * side * side;
    if (elements > std::numeric_limits<std::uint32_t>::max() / sizeof(float)) return false;
    const auto bytes = static_cast<std::size_t>(elements) * sizeof(float);
    try {
        // The EP may own only a later partition. Binding a GPU tensor to a CPU
        // input would introduce a hidden readback, even with a DML session.
        const auto locations = bundle.session->GetMemoryInfoForInputs();
        if (locations.size() != 1 || locations[0].GetDeviceType() != OrtMemoryInfoDeviceType_GPU)
            return false;

        auto state = std::make_unique<Impl>(bundle, output_name);
        auto* device = bundle.dml->device.Get();
        if (!create_buffer(*device, bytes, state->buffer.GetAddressOf())) return false;

        void* allocation = nullptr;
        Ort::ThrowOnError(bundle.dml->api->CreateGPUAllocationFromD3DResource(
            state->buffer.Get(), &allocation));
        if (!allocation) return false;
        state->allocation.reset(allocation);
        const std::array<std::int64_t, 4> shape{1, 3, image_size, image_size};
        state->input = Ort::Value::CreateTensor(locations[0], allocation, bytes,
            shape.data(), shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
        state->binding.BindInput(input_name, state->input);
        state->binding.BindOutput(output_name, output);

        // Publish to D3D11 last. OpenSharedResource1 takes its own reference;
        // neither side needs the NT handle after this call.
        HANDLE handle = nullptr;
        if (FAILED(device->CreateSharedHandle(state->buffer.Get(), nullptr, GENERIC_ALL,
                                              nullptr, &handle))) return false;
        const std::unique_ptr<void, decltype(&CloseHandle)> close_handle(handle, &CloseHandle);
        if (!gpu.bind_shared_output(handle, image_size)) return false;
        impl_ = std::move(state);
        return true;
    } catch (const Ort::Exception&) {
        return false;
    }
#else
    (void)bundle;
    (void)gpu;
    (void)image_size;
    (void)input_name;
    (void)output_name;
    (void)output;
    return false;
#endif
}

void DmlBinding::run() {
    if (!impl_) throw std::logic_error("DML input is not bound");
    // dispatch_bound has already waited on the D3D11 event. Finish the DML
    // read and the CPU detector output before the next dispatch can overwrite it.
    impl_->session.Run(Ort::RunOptions{nullptr}, impl_->binding);
    impl_->binding.SynchronizeOutputs();
}

void DmlBinding::run(Ort::Value& output) {
    if (!impl_) throw std::logic_error("DML input is not bound");
    impl_->binding.BindOutput(impl_->output_name.c_str(), output);
    run();
}

}  // namespace rt
