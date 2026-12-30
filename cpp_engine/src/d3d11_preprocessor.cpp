#include "d3d11_preprocessor.hpp"
#include "preprocessor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <cwchar>
#include <limits>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_2.h>
#include <wrl/client.h>
#include <opencv2/core/fast_math.hpp>
#endif

namespace rt {
namespace {
using Clock = std::chrono::steady_clock;
double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

#ifdef _WIN32
using Microsoft::WRL::ComPtr;
struct GpuFailure {};
void checked(HRESULT result) {
    if (FAILED(result)) throw GpuFailure{};
}

// OpenCV INTER_LINEAR for CV_8UC3 uses 11-bit coefficients and quantizes to
// uint8 before normalization. Floating-point lerp alone differs by whole LSBs.
constexpr char kShader[] = R"hlsl(
StructuredBuffer<uint> bgr : register(t0);
StructuredBuffer<uint4> coefficients : register(t1);
RWStructuredBuffer<float> tensor : register(u0);
cbuffer Dimensions : register(b0) {
    uint source_width;
    uint source_height;
    uint image_size;
    uint area_two;
    float4 rgb_mean;
    float4 rgb_inverse_stddev;
};
uint byte_at(uint offset) {
    return (bgr[offset >> 2] >> ((offset & 3) * 8)) & 255;
}
[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= image_size || id.y >= image_size) return;
    uint4 x = coefficients[id.x];
    uint4 y = coefficients[image_size + id.y];
    uint p00 = (y.x * source_width + x.x) * 3;
    uint p01 = (y.x * source_width + x.y) * 3;
    uint p10 = (y.y * source_width + x.x) * 3;
    uint p11 = (y.y * source_width + x.y) * 3;
    uint plane = image_size * image_size;
    uint pixel = id.y * image_size + id.x;
    [unroll] for (uint c = 0; c < 3; ++c) {
        uint a = byte_at(p00 + c), b = byte_at(p01 + c);
        uint d = byte_at(p10 + c), e = byte_at(p11 + c);
        uint value;
        if (area_two != 0) {
            value = (a + b + d + e + 2) >> 2;
        } else {
            uint top = a * x.z + b * x.w;
            uint bottom = d * x.z + e * x.w;
            value = ((((top >> 4) * y.z) >> 16) +
                     (((bottom >> 4) * y.w) >> 16) + 2) >> 2;
        }
        uint channel = 2 - c;
        tensor[channel * plane + pixel] = (float(value) / 255.0f - rgb_mean[channel]) * rgb_inverse_stddev[channel];
    }
}
)hlsl";

struct Coefficient {
    std::uint32_t first, second, left, right;
};
static_assert(sizeof(Coefficient) == 16);

// Preserve OpenCV's order of operations, including its float coordinate
// rounding and asymmetric horizontal/vertical boundary treatment.
void fill_coefficients(Coefficient* output, int input_size, int output_size, bool horizontal) {
    const double scale = 1.0 / (static_cast<double>(output_size) / input_size);
    for (int i = 0; i < output_size; ++i) {
        float fraction = static_cast<float>((i + 0.5) * scale - 0.5);
        int first = cvFloor(fraction);
        fraction -= static_cast<float>(first);
        if (horizontal && (first < 0 || first >= input_size - 1)) {
            first = std::clamp(first, 0, input_size - 1);
            fraction = 0.0f;
        }
        output[i] = {
            static_cast<std::uint32_t>(std::clamp(first, 0, input_size - 1)),
            static_cast<std::uint32_t>(std::clamp(first + 1, 0, input_size - 1)),
            static_cast<std::uint32_t>(cvRound((1.0f - fraction) * 2048.0f)),
            static_cast<std::uint32_t>(cvRound(fraction * 2048.0f))
        };
    }
}

std::string utf8_name(const WCHAR* name) {
    const int length = static_cast<int>(wcslen(name));
    const int count = WideCharToMultiByte(CP_UTF8, 0, name, length, nullptr, 0, nullptr, nullptr);
    if (count <= 0) throw GpuFailure{};
    std::string result(static_cast<std::size_t>(count), '\0');
    if (WideCharToMultiByte(CP_UTF8, 0, name, length, result.data(), count, nullptr, nullptr) != count)
        throw GpuFailure{};
    return result;
}
#endif
} // namespace

struct D3d11Preprocessor::Impl {
    bool gpu = false;
    std::string adapter = "cpu";
    D3d11PreprocessTimings last;
    std::vector<std::uint8_t> scratch;
    std::array<float, 4> mean{}, inverse_stddev{};
    bool standardize = false;
#ifdef _WIN32
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    ComPtr<ID3D11ComputeShader> shader;
    ComPtr<ID3D11Buffer> dimensions, input, output, readback, coefficient_buffer;
    ComPtr<ID3D11ShaderResourceView> input_view, coefficient_view;
    ComPtr<ID3D11UnorderedAccessView> output_view;
    ComPtr<ID3D11Query> disjoint, timestamp_begin, timestamp_end;
    std::vector<Coefficient> coefficient_data;
    std::size_t input_capacity = 0, output_capacity = 0, coefficient_capacity = 0;
    int cached_width = 0, cached_height = 0, cached_size = 0;

    void release_gpu() noexcept {
        if (context) context->ClearState();
        input_view.Reset(); coefficient_view.Reset(); output_view.Reset();
        dimensions.Reset(); input.Reset(); output.Reset(); readback.Reset(); coefficient_buffer.Reset();
        disjoint.Reset(); timestamp_begin.Reset(); timestamp_end.Reset(); shader.Reset();
        context.Reset(); device.Reset();
        input_capacity = output_capacity = coefficient_capacity = 0;
        cached_width = cached_height = cached_size = 0;
        gpu = false;
        adapter = "cpu";
    }

    void initialize() {
        ComPtr<ID3DBlob> bytecode;
        checked(D3DCompile(kShader, sizeof(kShader) - 1, nullptr, nullptr, nullptr,
            "main", "cs_5_0", D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0, bytecode.GetAddressOf(), nullptr));
        ComPtr<IDXGIFactory1> factory;
        checked(CreateDXGIFactory1(IID_PPV_ARGS(factory.GetAddressOf())));
        for (UINT index = 0;; ++index) {
            ComPtr<IDXGIAdapter1> candidate;
            const HRESULT enumerated = factory->EnumAdapters1(index, candidate.GetAddressOf());
            if (enumerated == DXGI_ERROR_NOT_FOUND) break;
            checked(enumerated);
            DXGI_ADAPTER_DESC1 description{};
            if (FAILED(candidate->GetDesc1(&description)) || (description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE))
                continue;
            const D3D_FEATURE_LEVEL levels[] = { D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0 };
            D3D_FEATURE_LEVEL selected{};
            HRESULT created = D3D11CreateDevice(candidate.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr,
                0, levels, 2, D3D11_SDK_VERSION, device.GetAddressOf(), &selected, context.GetAddressOf());
            if (created == E_INVALIDARG) {
                created = D3D11CreateDevice(candidate.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr,
                    0, levels + 1, 1, D3D11_SDK_VERSION, device.ReleaseAndGetAddressOf(),
                    &selected, context.ReleaseAndGetAddressOf());
            }
            if (FAILED(created)) { release_gpu(); continue; }
            try {
                checked(device->CreateComputeShader(bytecode->GetBufferPointer(), bytecode->GetBufferSize(),
                    nullptr, shader.GetAddressOf()));
                D3D11_BUFFER_DESC constants{};
                constants.ByteWidth = 48;
                constants.Usage = D3D11_USAGE_DEFAULT;
                constants.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
                checked(device->CreateBuffer(&constants, nullptr, dimensions.GetAddressOf()));
                D3D11_QUERY_DESC query{};
                query.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
                checked(device->CreateQuery(&query, disjoint.GetAddressOf()));
                query.Query = D3D11_QUERY_TIMESTAMP;
                checked(device->CreateQuery(&query, timestamp_begin.GetAddressOf()));
                checked(device->CreateQuery(&query, timestamp_end.GetAddressOf()));
                adapter = utf8_name(description.Description);
                gpu = true;
                return;
            } catch (const GpuFailure&) { release_gpu(); }
        }
    }

    void create_input_view(ID3D11Buffer* buffer, const D3D11_BUFFER_DESC& description,
                           ID3D11ShaderResourceView** view) {
        D3D11_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Format = DXGI_FORMAT_UNKNOWN;
        srv.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
        srv.Buffer.NumElements = description.ByteWidth / description.StructureByteStride;
        checked(device->CreateShaderResourceView(buffer, &srv, view));
    }

    void prepare(std::size_t input_bytes, std::size_t output_bytes, int width, int height, int size) {
        if (input_bytes > std::numeric_limits<UINT>::max() - 3ull ||
            output_bytes > std::numeric_limits<UINT>::max() ||
            size > static_cast<int>(D3D11_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION * 16))
            throw GpuFailure{};
        const auto padded_input = (input_bytes + 3) & ~std::size_t(3);
        if (padded_input > input_capacity) {
            input_view.Reset(); input.Reset();
            D3D11_BUFFER_DESC description{};
            description.ByteWidth = static_cast<UINT>(padded_input);
            description.Usage = D3D11_USAGE_DEFAULT;
            description.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            description.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
            description.StructureByteStride = sizeof(std::uint32_t);
            checked(device->CreateBuffer(&description, nullptr, input.GetAddressOf()));
            create_input_view(input.Get(), description, input_view.GetAddressOf());
            input_capacity = padded_input;
        }
        if (output_bytes > output_capacity) {
            output_view.Reset(); output.Reset(); readback.Reset();
            D3D11_BUFFER_DESC description{};
            description.ByteWidth = static_cast<UINT>(output_bytes);
            description.Usage = D3D11_USAGE_DEFAULT;
            description.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
            description.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
            description.StructureByteStride = sizeof(float);
            checked(device->CreateBuffer(&description, nullptr, output.GetAddressOf()));
            D3D11_UNORDERED_ACCESS_VIEW_DESC uav{};
            uav.Format = DXGI_FORMAT_UNKNOWN;
            uav.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
            uav.Buffer.NumElements = description.ByteWidth / description.StructureByteStride;
            checked(device->CreateUnorderedAccessView(output.Get(), &uav, output_view.GetAddressOf()));
            description.Usage = D3D11_USAGE_STAGING;
            description.BindFlags = 0;
            description.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            description.MiscFlags = 0;
            description.StructureByteStride = 0;
            checked(device->CreateBuffer(&description, nullptr, readback.GetAddressOf()));
            output_capacity = output_bytes;
        }
        if (width != cached_width || height != cached_height || size != cached_size) {
            coefficient_data.resize(static_cast<std::size_t>(size) * 2);
            fill_coefficients(coefficient_data.data(), width, size, true);
            fill_coefficients(coefficient_data.data() + size, height, size, false);
            const std::size_t bytes = coefficient_data.size() * sizeof(Coefficient);
            if (bytes > coefficient_capacity) {
                coefficient_view.Reset(); coefficient_buffer.Reset();
                D3D11_BUFFER_DESC description{};
                description.ByteWidth = static_cast<UINT>(bytes);
                description.Usage = D3D11_USAGE_DEFAULT;
                description.BindFlags = D3D11_BIND_SHADER_RESOURCE;
                description.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
                description.StructureByteStride = sizeof(Coefficient);
                checked(device->CreateBuffer(&description, nullptr, coefficient_buffer.GetAddressOf()));
                create_input_view(coefficient_buffer.Get(), description, coefficient_view.GetAddressOf());
                coefficient_capacity = bytes;
            }
            D3D11_BOX region{0, 0, 0, static_cast<UINT>(bytes), 1, 1};
            context->UpdateSubresource(coefficient_buffer.Get(), 0, &region, coefficient_data.data(), 0, 0);
            struct Dimensions {
                std::uint32_t width, height, size, area_two;
                std::array<float, 4> mean, inverse_stddev;
            };
            static_assert(sizeof(Dimensions) == 48);
            const Dimensions constants{
                static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height),
                static_cast<std::uint32_t>(size),
                static_cast<std::uint32_t>(static_cast<std::int64_t>(size) * 2 == width &&
                                          static_cast<std::int64_t>(size) * 2 == height),
                mean, inverse_stddev};
            context->UpdateSubresource(dimensions.Get(), 0, nullptr, &constants, 0, 0);
            cached_width = width; cached_height = height; cached_size = size;
        }
    }

    template<class T> void query_result(ID3D11Query* query, T& result) {
        const auto start = Clock::now();
        for (;;) {
            const HRESULT status = context->GetData(query, &result, sizeof(T), 0);
            checked(status);
            if (status == S_OK) return;
            if (milliseconds(start) > 2000.0) throw GpuFailure{};
            SwitchToThread();
        }
    }

    void process_gpu(const std::uint8_t* bgr, int width, int height, int size,
                     std::size_t input_bytes, std::size_t output_bytes, float* tensor) {
        auto start = Clock::now();
        prepare(input_bytes, output_bytes, width, height, size);
        // Structured buffers cannot carry CPU access flags. Upload directly
        // from the caller, with a separate final word to avoid reading padding
        // past tightly packed odd-sized images. No host packing buffer is used.
        const auto aligned_bytes = input_bytes & ~std::size_t(3);
        if (aligned_bytes) {
            D3D11_BOX region{0, 0, 0, static_cast<UINT>(aligned_bytes), 1, 1};
            context->UpdateSubresource(input.Get(), 0, &region, bgr, 0, 0);
        }
        if (aligned_bytes != input_bytes) {
            std::uint32_t tail = 0;
            std::memcpy(&tail, bgr + aligned_bytes, input_bytes - aligned_bytes);
            D3D11_BOX region{static_cast<UINT>(aligned_bytes), 0, 0,
                             static_cast<UINT>(aligned_bytes + 4), 1, 1};
            context->UpdateSubresource(input.Get(), 0, &region, &tail, 0, 0);
        }
        last.upload_ms = milliseconds(start);

        ID3D11ShaderResourceView* resources[] = { input_view.Get(), coefficient_view.Get() };
        ID3D11UnorderedAccessView* result = output_view.Get();
        ID3D11Buffer* constants = dimensions.Get();
        context->CSSetShader(shader.Get(), nullptr, 0);
        context->CSSetShaderResources(0, 2, resources);
        context->CSSetUnorderedAccessViews(0, 1, &result, nullptr);
        context->CSSetConstantBuffers(0, 1, &constants);
        context->Begin(disjoint.Get());
        context->End(timestamp_begin.Get());
        context->Dispatch((static_cast<UINT>(size) + 15) / 16,
                          (static_cast<UINT>(size) + 15) / 16, 1);
        context->End(timestamp_end.Get());
        context->End(disjoint.Get());
        ID3D11ShaderResourceView* no_resources[2]{};
        ID3D11UnorderedAccessView* no_result = nullptr;
        context->CSSetShaderResources(0, 2, no_resources);
        context->CSSetUnorderedAccessViews(0, 1, &no_result, nullptr);

        start = Clock::now();
        // Capacity survives smaller requests; only transfer the current tensor.
        const D3D11_BOX tensor_region{0, 0, 0, static_cast<UINT>(output_bytes), 1, 1};
        context->CopySubresourceRegion(readback.Get(), 0, 0, 0, 0, output.Get(), 0, &tensor_region);
        D3D11_MAPPED_SUBRESOURCE mapped{};
        checked(context->Map(readback.Get(), 0, D3D11_MAP_READ, 0, &mapped));
        std::memcpy(tensor, mapped.pData, output_bytes);
        context->Unmap(readback.Get(), 0);
        last.readback_ms = milliseconds(start);
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT frequency{};
        UINT64 begin = 0, end = 0;
        query_result(disjoint.Get(), frequency);
        query_result(timestamp_begin.Get(), begin);
        query_result(timestamp_end.Get(), end);
        if (frequency.Disjoint || frequency.Frequency == 0 || end < begin) throw GpuFailure{};
        last.compute_ms = static_cast<double>(end - begin) * 1000.0 / frequency.Frequency;
        checked(device->GetDeviceRemovedReason());
    }
#endif

    void process_cpu(const std::uint8_t* bgr, int width, int height, int size,
                     std::size_t output_pixels, float* tensor) {
        last = {};
        const auto start = Clock::now();
        scratch.resize(output_pixels * 3);
        fused_preprocess_avx2(bgr, width, height, size, scratch.data(), tensor);
        if (standardize) {
            for (std::size_t c = 0; c < 3; ++c) {
                auto* plane = tensor + c * output_pixels;
                for (std::size_t i = 0; i < output_pixels; ++i)
                    plane[i] = (plane[i] - mean[c]) * inverse_stddev[c];
            }
        }
        last.compute_ms = milliseconds(start);
    }
};

D3d11Preprocessor::D3d11Preprocessor(std::string_view mode, RgbNormalization normalization)
    : impl_(std::make_unique<Impl>()) {
    for (std::size_t c = 0; c < 3; ++c) {
        const auto deviation = normalization.stddev[c];
        if (!std::isfinite(normalization.mean[c]) || !std::isfinite(deviation) || deviation <= 0 ||
            !std::isfinite(1.0f / deviation))
            throw std::invalid_argument("RGB normalization requires finite means and positive standard deviations");
        impl_->mean[c] = normalization.mean[c];
        impl_->inverse_stddev[c] = 1.0f / deviation;
        impl_->standardize |= normalization.mean[c] != 0 || deviation != 1;
    }
    if (mode != "auto" && mode != "d3d11" && mode != "cpu")
        throw std::invalid_argument("preprocess mode must be auto, d3d11, or cpu");
#ifdef _WIN32
    if (mode != "cpu") {
        try { impl_->initialize(); }
        catch (const GpuFailure&) { impl_->release_gpu(); }
    }
#endif
}
D3d11Preprocessor::~D3d11Preprocessor() = default;

void D3d11Preprocessor::process(const std::uint8_t* bgr, int width, int height,
                              int image_size, float* tensor_chw) {
    if (!bgr || !tensor_chw || width <= 0 || height <= 0 || image_size <= 0 ||
        width > std::numeric_limits<int>::max() / 3)
        throw std::invalid_argument("invalid preprocess buffers or dimensions");
    const auto w = static_cast<std::size_t>(width);
    const auto h = static_cast<std::size_t>(height);
    const auto size = static_cast<std::size_t>(image_size);
    if (w > std::numeric_limits<std::size_t>::max() / 3 / h ||
        size > std::numeric_limits<std::size_t>::max() / (3 * sizeof(float)) / size)
        throw std::invalid_argument("preprocess dimensions overflow");
    const std::size_t pixels = size * size;
#ifdef _WIN32
    if (impl_->gpu) {
        try {
            impl_->process_gpu(bgr, width, height, image_size, w * h * 3,
                               pixels * 3 * sizeof(float), tensor_chw);
            return;
        } catch (const GpuFailure&) { impl_->release_gpu(); }
    }
#endif
    impl_->process_cpu(bgr, width, height, image_size, pixels, tensor_chw);
}
bool D3d11Preprocessor::active() const noexcept { return impl_->gpu; }
const std::string& D3d11Preprocessor::adapter_name() const noexcept { return impl_->adapter; }
const D3d11PreprocessTimings& D3d11Preprocessor::timings() const noexcept { return impl_->last; }

} // namespace rt
