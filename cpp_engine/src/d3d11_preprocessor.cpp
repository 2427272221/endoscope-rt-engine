#include "d3d11_preprocessor.hpp"
#include "preprocessor.hpp"
#include "simd_color.hpp"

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
#include <d3d11_1.h>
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

std::size_t tensor_bytes(int size) {
    return static_cast<std::size_t>(size) * size * 3 * sizeof(float);
}

void validate_yuv(const Yuv420View& frame, int size) {
    const auto fits = [](int stride, int width) {
        return stride >= width || stride <= -width;
    };
    if (!frame || size <= 0 || frame.width > std::numeric_limits<int>::max() / 3 ||
        static_cast<std::size_t>(size) > std::numeric_limits<std::size_t>::max() / (3 * sizeof(float)) / size)
        throw std::invalid_argument("invalid YUV buffers or dimensions");
    const int chroma_bytes = ((frame.width + 1) / 2) * (frame.nv12 ? 2 : 1);
    if (!fits(frame.y_stride, frame.width) || !fits(frame.u_stride, chroma_bytes) ||
        !fits(frame.v_stride, chroma_bytes) ||
        (frame.nv12 && (frame.v != frame.u + 1 || frame.u_stride != frame.v_stride)))
        throw std::invalid_argument("invalid YUV plane stride or layout");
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
#ifdef YUV420
Texture2D<uint> plane_y : register(t0);
Texture2D<uint> plane_u : register(t2);
Texture2D<uint> plane_v : register(t3);
RWBuffer<float> tensor : register(u0);
#else
StructuredBuffer<uint> bgr : register(t0);
RWStructuredBuffer<float> tensor : register(u0);
#endif
StructuredBuffer<uint4> coefficients : register(t1);
cbuffer Dimensions : register(b0) {
    uint source_width;
    uint source_height;
    uint image_size;
    uint flags;
    float4 rgb_mean;
    float4 rgb_inverse_stddev;
};
#ifdef YUV420
// Convert each contributing pixel before interpolation, matching the integer
// rounding and clipping in convert_yuv420p_to_bgr24 (including footroom).
uint3 rgb_at(uint x, uint y) {
    uint cy = y >> 1, cx = x >> 1;
    uint last_chroma = (source_height - 1) >> 1;
    uint row_y = (flags & 2) ? source_height - 1 - y : y;
    uint row_u = (flags & 4) ? last_chroma - cy : cy;
    uint row_v = (flags & 8) ? last_chroma - cy : cy;
    int luma = 298 * (int(plane_y[uint2(x, row_y)]) - 16) + 128;
    int u, v;
    if (flags & 16) {
        u = int(plane_u[uint2(2 * cx, row_u)]) - 128;
        v = int(plane_u[uint2(2 * cx + 1, row_u)]) - 128;
    } else {
        u = int(plane_u[uint2(cx, row_u)]) - 128;
        v = int(plane_v[uint2(cx, row_v)]) - 128;
    }
    int3 rgb = luma + int3(409 * v, -100 * u - 208 * v, 516 * u);
    return uint3(clamp(rgb >> 8, 0, 255));
}
#else
uint byte_at(uint offset) {
    return (bgr[offset >> 2] >> ((offset & 3) * 8)) & 255;
}
#endif
[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= image_size || id.y >= image_size) return;
    uint4 x = coefficients[id.x];
    uint4 y = coefficients[image_size + id.y];
#ifdef YUV420
    uint3 p00 = rgb_at(x.x, y.x), p01 = rgb_at(x.y, y.x);
    uint3 p10 = rgb_at(x.x, y.y), p11 = rgb_at(x.y, y.y);
#else
    uint p00 = (y.x * source_width + x.x) * 3;
    uint p01 = (y.x * source_width + x.y) * 3;
    uint p10 = (y.y * source_width + x.x) * 3;
    uint p11 = (y.y * source_width + x.y) * 3;
#endif
    uint plane = image_size * image_size;
    uint pixel = id.y * image_size + id.x;
    [unroll] for (uint c = 0; c < 3; ++c) {
#ifdef YUV420
        uint a = p00[c], b = p01[c], d = p10[c], e = p11[c];
        uint channel = c;
#else
        uint a = byte_at(p00 + c), b = byte_at(p01 + c);
        uint d = byte_at(p10 + c), e = byte_at(p11 + c);
        uint channel = 2 - c;
#endif
        uint value;
        if (flags & 1) {
            value = (a + b + d + e + 2) >> 2;
        } else {
            uint top = a * x.z + b * x.w;
            uint bottom = d * x.z + e * x.w;
            value = ((((top >> 4) * y.z) >> 16) +
                     (((bottom >> 4) * y.w) >> 16) + 2) >> 2;
        }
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
    struct Pending {
        Yuv420View frame;
        int size = 0;
    };
    std::array<Pending, 2> pending{};
    std::size_t head = 0, count = 0;
    std::vector<std::uint8_t> cpu_planes;
#ifdef _WIN32
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    ComPtr<ID3D11ComputeShader> shader;
    ComPtr<ID3D11Buffer> dimensions, input, output, readback, coefficient_buffer;
    ComPtr<ID3D11ShaderResourceView> input_view, coefficient_view;
    ComPtr<ID3D11UnorderedAccessView> output_view;
    struct Timestamps {
        ComPtr<ID3D11Query> disjoint, begin, end;
    } bgr_time;
    struct Plane {
        ComPtr<ID3D11Texture2D> texture;
        ComPtr<ID3D11ShaderResourceView> view;
        int width = 0, height = 0;
    };
    struct Transfer {
        Plane y, u, v;
        ComPtr<ID3D11Buffer> staging;
        ComPtr<ID3D11Query> ready;
        Timestamps time;
        std::size_t capacity = 0;
        double upload_ms = 0;
    };
    struct YuvResources {
        ComPtr<ID3D11ComputeShader> shader;
        ComPtr<ID3D11Buffer> output;
        ComPtr<ID3D11UnorderedAccessView> view, shared_view;
        std::size_t capacity = 0;
        int shared_size = 0;
        std::array<Transfer, 2> slots;
    } yuv;
    std::vector<Coefficient> coefficient_data;
    std::size_t input_capacity = 0, output_capacity = 0, coefficient_capacity = 0;
    int cached_width = 0, cached_height = 0, cached_size = 0;
    std::uint32_t cached_layout = 0;

    void release_gpu() noexcept {
        if (context) context->ClearState();
        input_view.Reset(); coefficient_view.Reset(); output_view.Reset();
        dimensions.Reset(); input.Reset(); output.Reset(); readback.Reset(); coefficient_buffer.Reset();
        bgr_time = {};
        yuv = {};
        shader.Reset();
        context.Reset(); device.Reset();
        input_capacity = output_capacity = coefficient_capacity = 0;
        cached_width = cached_height = cached_size = 0;
        gpu = false;
        adapter = "cpu";
    }

    void create_timestamps(Timestamps& time) {
        D3D11_QUERY_DESC query{};
        query.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
        checked(device->CreateQuery(&query, time.disjoint.GetAddressOf()));
        query.Query = D3D11_QUERY_TIMESTAMP;
        checked(device->CreateQuery(&query, time.begin.GetAddressOf()));
        checked(device->CreateQuery(&query, time.end.GetAddressOf()));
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
                create_timestamps(bgr_time);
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
        prepare_resize(width, height, size, 0);
    }

    void prepare_resize(int width, int height, int size, std::uint32_t layout) {
        const bool resized = width != cached_width || height != cached_height || size != cached_size;
        if (resized) {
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
        }
        if (resized || layout != cached_layout) {
            struct Dimensions {
                std::uint32_t width, height, size, flags;
                std::array<float, 4> mean, inverse_stddev;
            };
            static_assert(sizeof(Dimensions) == 48);
            const Dimensions constants{
                static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height),
                static_cast<std::uint32_t>(size),
                layout | static_cast<std::uint32_t>(static_cast<std::int64_t>(size) * 2 == width &&
                                                   static_cast<std::int64_t>(size) * 2 == height),
                mean, inverse_stddev};
            context->UpdateSubresource(dimensions.Get(), 0, nullptr, &constants, 0, 0);
            cached_width = width; cached_height = height; cached_size = size;
            cached_layout = layout;
        }
    }

    template<class T> void query_result(ID3D11Query* query, T& result, UINT flags = 0) {
        const auto start = Clock::now();
        for (;;) {
            const HRESULT status = context->GetData(query, &result, sizeof(T), flags);
            checked(status);
            if (status == S_OK) return;
            if (milliseconds(start) > 2000.0) throw GpuFailure{};
            SwitchToThread();
        }
    }

    void dispatch(ID3D11ComputeShader* program, int size, ID3D11ShaderResourceView** resources,
                  UINT resource_count, ID3D11UnorderedAccessView* result, const Timestamps& time) {
        ID3D11Buffer* constants = dimensions.Get();
        context->CSSetShader(program, nullptr, 0);
        context->CSSetShaderResources(0, resource_count, resources);
        context->CSSetUnorderedAccessViews(0, 1, &result, nullptr);
        context->CSSetConstantBuffers(0, 1, &constants);
        context->Begin(time.disjoint.Get());
        context->End(time.begin.Get());
        const auto groups = (static_cast<UINT>(size) + 15) / 16;
        context->Dispatch(groups, groups, 1);
        context->End(time.end.Get());
        context->End(time.disjoint.Get());
        ID3D11ShaderResourceView* no_resources[4]{};
        ID3D11UnorderedAccessView* no_result = nullptr;
        context->CSSetShaderResources(0, resource_count, no_resources);
        context->CSSetUnorderedAccessViews(0, 1, &no_result, nullptr);
    }

    void read_timestamps(const Timestamps& time) {
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT frequency{};
        UINT64 begin = 0, end = 0;
        query_result(time.disjoint.Get(), frequency);
        query_result(time.begin.Get(), begin);
        query_result(time.end.Get(), end);
        if (frequency.Disjoint || frequency.Frequency == 0 || end < begin) throw GpuFailure{};
        last.compute_ms = static_cast<double>(end - begin) * 1000.0 / frequency.Frequency;
        checked(device->GetDeviceRemovedReason());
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
        dispatch(shader.Get(), size, resources, 2, output_view.Get(), bgr_time);

        start = Clock::now();
        // Capacity survives smaller requests; only transfer the current tensor.
        const D3D11_BOX tensor_region{0, 0, 0, static_cast<UINT>(output_bytes), 1, 1};
        context->CopySubresourceRegion(readback.Get(), 0, 0, 0, 0, output.Get(), 0, &tensor_region);
        D3D11_MAPPED_SUBRESOURCE mapped{};
        checked(context->Map(readback.Get(), 0, D3D11_MAP_READ, 0, &mapped));
        std::memcpy(tensor, mapped.pData, output_bytes);
        context->Unmap(readback.Get(), 0);
        last.readback_ms = milliseconds(start);
        read_timestamps(bgr_time);
    }

    void upload_plane(Plane& plane, const std::uint8_t* data, int width, int height, int stride) {
        if (width != plane.width || height != plane.height) {
            D3D11_TEXTURE2D_DESC desc{};
            desc.Width = static_cast<UINT>(width);
            desc.Height = static_cast<UINT>(height);
            desc.MipLevels = desc.ArraySize = desc.SampleDesc.Count = 1;
            desc.Format = DXGI_FORMAT_R8_UINT;
            desc.Usage = D3D11_USAGE_DEFAULT;
            desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            checked(device->CreateTexture2D(&desc, nullptr, plane.texture.ReleaseAndGetAddressOf()));
            checked(device->CreateShaderResourceView(plane.texture.Get(), nullptr,
                                                     plane.view.ReleaseAndGetAddressOf()));
            plane.width = width;
            plane.height = height;
        }
        // The texture upload observes the caller's pitch, including odd bytes.
        // Negative strides are uploaded bottom-up and flipped in the shader.
        if (stride < 0) data += static_cast<std::ptrdiff_t>(height - 1) * stride;
        const auto pitch = static_cast<UINT>(std::abs(static_cast<std::int64_t>(stride)));
        context->UpdateSubresource(plane.texture.Get(), 0, nullptr, data, pitch, 0);
    }

    void create_tensor_view(ID3D11Buffer* buffer, UINT bytes, ID3D11UnorderedAccessView** view) {
        D3D11_UNORDERED_ACCESS_VIEW_DESC desc{};
        desc.Format = DXGI_FORMAT_R32_FLOAT;
        desc.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
        desc.Buffer.NumElements = bytes / static_cast<UINT>(sizeof(float));
        checked(device->CreateUnorderedAccessView(buffer, &desc, view));
    }

    void bind_shared(void* handle, int size) {
        ComPtr<ID3D11Device1> device1;
        checked(device.As(&device1));
        ComPtr<ID3D11Buffer> buffer;
        checked(device1->OpenSharedResource1(handle, IID_PPV_ARGS(buffer.GetAddressOf())));
        D3D11_BUFFER_DESC desc{};
        buffer->GetDesc(&desc);
        if (!(desc.BindFlags & D3D11_BIND_UNORDERED_ACCESS) || desc.ByteWidth < tensor_bytes(size))
            throw GpuFailure{};
        create_tensor_view(buffer.Get(), static_cast<UINT>(tensor_bytes(size)),
                           yuv.shared_view.GetAddressOf());
        yuv.shared_size = size;
    }

    void prepare_transfer(Transfer& slot, UINT bytes, bool shared) {
        if (!yuv.shader) {
            const D3D_SHADER_MACRO defines[] = {{"YUV420", "1"}, {nullptr, nullptr}};
            ComPtr<ID3DBlob> code;
            checked(D3DCompile(kShader, sizeof(kShader) - 1, nullptr, defines, nullptr,
                "main", "cs_5_0", D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3,
                0, code.GetAddressOf(), nullptr));
            checked(device->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(),
                                                nullptr, yuv.shader.GetAddressOf()));
        }
        if (!slot.ready) {
            const D3D11_QUERY_DESC event{D3D11_QUERY_EVENT, 0};
            checked(device->CreateQuery(&event, slot.ready.GetAddressOf()));
            create_timestamps(slot.time);
        }
        if (shared) return;
        // GPU dispatch and copy are ordered on one immediate context. Only the
        // CPU-visible staging resource and completion queries must ping-pong.
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth = bytes;
        if (bytes > yuv.capacity) {
            desc.Usage = D3D11_USAGE_DEFAULT;
            desc.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
            checked(device->CreateBuffer(&desc, nullptr, yuv.output.ReleaseAndGetAddressOf()));
            create_tensor_view(yuv.output.Get(), bytes, yuv.view.ReleaseAndGetAddressOf());
            yuv.capacity = bytes;
        }
        if (bytes > slot.capacity) {
            desc.Usage = D3D11_USAGE_STAGING;
            desc.BindFlags = 0;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            checked(device->CreateBuffer(&desc, nullptr, slot.staging.ReleaseAndGetAddressOf()));
            slot.capacity = bytes;
        }
    }

    void submit_gpu(Transfer& slot, const Yuv420View& frame, int size, bool shared) {
        const auto start = Clock::now();
        if (tensor_bytes(size) > std::numeric_limits<UINT>::max()) throw GpuFailure{};
        const auto bytes = static_cast<UINT>(tensor_bytes(size));
        prepare_transfer(slot, bytes, shared);
        const auto layout = (frame.y_stride < 0 ? 2u : 0u) | (frame.u_stride < 0 ? 4u : 0u) |
                            (frame.v_stride < 0 ? 8u : 0u) | (frame.nv12 ? 16u : 0u);
        prepare_resize(frame.width, frame.height, size, layout);
        const int cw = (frame.width + 1) / 2, ch = frame.height / 2 + frame.height % 2;
        upload_plane(slot.y, frame.y, frame.width, frame.height, frame.y_stride);
        upload_plane(slot.u, frame.u, frame.nv12 ? cw * 2 : cw, ch, frame.u_stride);
        if (!frame.nv12) upload_plane(slot.v, frame.v, cw, ch, frame.v_stride);
        slot.upload_ms = milliseconds(start);
        ID3D11ShaderResourceView* resources[] = {slot.y.view.Get(), coefficient_view.Get(),
            slot.u.view.Get(), frame.nv12 ? nullptr : slot.v.view.Get()};
        dispatch(yuv.shader.Get(), size, resources, 4,
                 shared ? yuv.shared_view.Get() : yuv.view.Get(), slot.time);
        if (!shared) {
            const D3D11_BOX region{0, 0, 0, bytes, 1, 1};
            context->CopySubresourceRegion(slot.staging.Get(), 0, 0, 0, 0, yuv.output.Get(), 0, &region);
        }
        context->End(slot.ready.Get());
        // Start execution now, not on the next receive after CPU inference.
        context->Flush();
    }

    void receive_gpu(Transfer& slot, int size, float* tensor) {
        const auto start = Clock::now();
        BOOL complete = FALSE;
        query_result(slot.ready.Get(), complete, D3D11_ASYNC_GETDATA_DONOTFLUSH);
        if (!complete) throw GpuFailure{};
        last.upload_ms = slot.upload_ms;
        last.readback_ms = 0;
        if (tensor) {
            D3D11_MAPPED_SUBRESOURCE mapped{};
            for (;;) {
                const auto status = context->Map(slot.staging.Get(), 0, D3D11_MAP_READ,
                                                 D3D11_MAP_FLAG_DO_NOT_WAIT, &mapped);
                if (status != DXGI_ERROR_WAS_STILL_DRAWING) {
                    checked(status);
                    break;
                }
                if (milliseconds(start) > 2000.0) throw GpuFailure{};
                SwitchToThread();
            }
            std::memcpy(tensor, mapped.pData, tensor_bytes(size));
            context->Unmap(slot.staging.Get(), 0);
            last.readback_ms = milliseconds(start);
        }
        read_timestamps(slot.time);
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

    void yuv_cpu(const Yuv420View& frame, int size, float* tensor) {
        const auto start = Clock::now();
        const auto bgr_bytes = static_cast<std::size_t>(frame.width) * frame.height * 3;
        const int cw = (frame.width + 1) / 2, ch = frame.height / 2 + frame.height % 2;
        const auto chroma = static_cast<std::size_t>(cw) * ch;
        cpu_planes.resize(bgr_bytes + (frame.nv12 ? 2 * chroma : 0));
        auto* bgr = cpu_planes.data();
        const auto* u = frame.u;
        const auto* v = frame.v;
        if (frame.nv12) {
            auto* planar = bgr + bgr_bytes;
            for (int row = 0; row < ch; ++row) {
                const auto* uv = frame.u + static_cast<std::ptrdiff_t>(row) * frame.u_stride;
                const auto base = static_cast<std::size_t>(row) * cw;
                for (int x = 0; x < cw; ++x) {
                    planar[base + x] = uv[2 * x];
                    planar[chroma + base + x] = uv[2 * x + 1];
                }
            }
            u = planar;
            v = planar + chroma;
        }
        convert_yuv420p_to_bgr24(frame.y, u, v, frame.y_stride,
            frame.nv12 ? cw : frame.u_stride, frame.nv12 ? cw : frame.v_stride,
            bgr, frame.width * 3, frame.width, frame.height);
        process_cpu(bgr, frame.width, frame.height, size, static_cast<std::size_t>(size) * size, tensor);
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

void D3d11Preprocessor::submit_yuv(const Yuv420View& frame, int image_size) {
    auto& state = *impl_;
    validate_yuv(frame, image_size);
    if (state.count == state.pending.size()) throw std::logic_error("YUV submission queue full");
    const auto index = (state.head + state.count) % state.pending.size();
#ifdef _WIN32
    if (state.gpu) {
        try { state.submit_gpu(state.yuv.slots[index], frame, image_size, false); }
        catch (const GpuFailure&) { state.release_gpu(); }
    }
#endif
    // Keep the original planes until receive so losing either GPU slot never
    // drops a frame or changes the order of a fallback to CPU.
    state.pending[index] = {frame, image_size};
    ++state.count;
}

void D3d11Preprocessor::receive(float* tensor_chw) {
    auto& state = *impl_;
    if (!tensor_chw) throw std::invalid_argument("null YUV tensor output");
    if (!state.count) throw std::logic_error("YUV submission queue empty");
    auto& item = state.pending[state.head];
#ifdef _WIN32
    if (state.gpu) {
        try { state.receive_gpu(state.yuv.slots[state.head], item.size, tensor_chw); }
        catch (const GpuFailure&) { state.release_gpu(); }
    }
#endif
    if (!state.gpu) state.yuv_cpu(item.frame, item.size, tensor_chw);
    item = {};
    state.head = (state.head + 1) % state.pending.size();
    --state.count;
}

void D3d11Preprocessor::process_yuv(const Yuv420View& frame, int image_size, float* tensor_chw) {
    if (!tensor_chw) throw std::invalid_argument("null YUV tensor output");
    if (impl_->count) throw std::logic_error("drain queued YUV frames before synchronous processing");
    submit_yuv(frame, image_size);
    receive(tensor_chw);
}

bool D3d11Preprocessor::bind_shared_output(void* shared_handle, int image_size) {
#ifdef _WIN32
    impl_->yuv.shared_view.Reset();
    impl_->yuv.shared_size = 0;
    if (!impl_->gpu || !shared_handle || image_size <= 0 ||
        static_cast<std::size_t>(image_size) > std::numeric_limits<UINT>::max() / (3 * sizeof(float)) / image_size)
        return false;
    try {
        impl_->bind_shared(shared_handle, image_size);
        return true;
    } catch (const GpuFailure&) { return false; }
#else
    (void)shared_handle;
    (void)image_size;
    return false;
#endif
}

void D3d11Preprocessor::dispatch_bound(const Yuv420View& frame, int image_size) {
    validate_yuv(frame, image_size);
#ifdef _WIN32
    auto& state = *impl_;
    if (state.count) throw std::logic_error("drain queued YUV frames before shared dispatch");
    if (state.gpu && state.yuv.shared_size == image_size) {
        try {
            auto& slot = state.yuv.slots[0];
            state.submit_gpu(slot, frame, image_size, true);
            state.receive_gpu(slot, image_size, nullptr);
            return;
        } catch (const GpuFailure&) {
            state.release_gpu();
            throw std::runtime_error("D3D11 shared tensor dispatch failed");
        }
    }
#endif
    throw std::logic_error("no matching D3D11 shared output bound");
}

bool D3d11Preprocessor::active() const noexcept { return impl_->gpu; }
const std::string& D3d11Preprocessor::adapter_name() const noexcept { return impl_->adapter; }
const D3d11PreprocessTimings& D3d11Preprocessor::timings() const noexcept { return impl_->last; }

} // namespace rt
