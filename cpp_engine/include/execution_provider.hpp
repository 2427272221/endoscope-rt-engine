#pragma once

#ifdef _WIN32
#include <onnxruntime_c_api.h>
#include <d3d12.h>
#include <wrl/client.h>

struct IDMLDevice;
struct OrtDmlDeviceOptions;

namespace rt {

// ABI of ORT's dml_provider_factory.h through GetDMLCommandQueue. CPU-only
// ORT packages omit that header, and including it also requires DirectML.h.
// Keep the intervening slots even though we use the adapter-index factory.
struct OrtDmlApi {
    ORT_API2_STATUS(SessionOptionsAppendExecutionProvider_DML, OrtSessionOptions*, int);
    ORT_API2_STATUS(SessionOptionsAppendExecutionProvider_DML1, OrtSessionOptions*, IDMLDevice*, ID3D12CommandQueue*);
    ORT_API2_STATUS(CreateGPUAllocationFromD3DResource, ID3D12Resource*, void**);
    ORT_API2_STATUS(FreeGPUAllocation, void*);
    ORT_API2_STATUS(GetD3D12ResourceFromAllocation, OrtAllocator*, void*, ID3D12Resource**);
    ORT_API2_STATUS(SessionOptionsAppendExecutionProvider_DML2, OrtSessionOptions*, OrtDmlDeviceOptions*);
    ORT_API2_STATUS(GetDMLDevice, OrtSessionOptions*, IDMLDevice**);
    ORT_API2_STATUS(GetDMLCommandQueue, OrtSessionOptions*, ID3D12CommandQueue**);
};

struct DmlContext {
    const OrtDmlApi* api;
    Microsoft::WRL::ComPtr<ID3D12Device> device;
};

}  // namespace rt
#endif
