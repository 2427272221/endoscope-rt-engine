#include "d3d11_preprocessor.hpp"
#include "preprocessor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <d3d11.h>
#include <dxgi1_2.h>
#include <wrl/client.h>
#endif

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// Independently check hardware support: a broken implementation must not pass
// by silently selecting CPU on a machine with a real feature-level-11 adapter.
bool hardware_available() {
#ifdef _WIN32
    using Microsoft::WRL::ComPtr;
    ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(factory.GetAddressOf())))) return false;
    for (UINT index = 0;; ++index) {
        ComPtr<IDXGIAdapter1> adapter;
        const HRESULT status = factory->EnumAdapters1(index, adapter.GetAddressOf());
        if (status == DXGI_ERROR_NOT_FOUND) return false;
        require(SUCCEEDED(status), "DXGI adapter enumeration must complete");
        DXGI_ADAPTER_DESC1 description{};
        if (FAILED(adapter->GetDesc1(&description)) || (description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE))
            continue;
        ComPtr<ID3D11Device> device;
        const D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
        if (SUCCEEDED(D3D11CreateDevice(adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr,
                0, &level, 1, D3D11_SDK_VERSION, device.GetAddressOf(), nullptr, nullptr)))
            return true;
    }
#else
    return false;
#endif
}

void compare_case(rt::D3d11Preprocessor& preprocessor, int width, int height,
                  int size, int pattern, bool expect_gpu) {
    const std::size_t guard = pattern == 0 ? 1 : 0;
    std::vector<std::uint8_t> storage(static_cast<std::size_t>(width) * height * 3 + 2 * guard, 0xA7);
    auto* input = storage.data() + guard;
    std::uint32_t random = 0x19a78c31u;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < 3; ++c) {
                random ^= random << 13; random ^= random >> 17; random ^= random << 5;
                std::uint8_t value = static_cast<std::uint8_t>(random >> 24);
                if (pattern == 1) value = static_cast<std::uint8_t>(((x + y + c) & 1) ? 255 : 0);
                if (pattern == 2) value = static_cast<std::uint8_t>(c == 0 ? 7 : c == 1 ? 131 : 249);
                input[(static_cast<std::size_t>(y) * width + x) * 3 + c] = value;
            }
        }
    }
    const std::size_t elements = static_cast<std::size_t>(size) * size * 3;
    std::vector<std::uint8_t> scratch(elements);
    std::vector<float> reference(elements);
    constexpr float sentinel = -1234.0f;
    std::vector<float> actual(elements + 2, sentinel);
    rt::fused_preprocess_reference(input, width, height, size, scratch.data(), reference.data());
    // Repeated calls with different contents/sizes detect stale data and buffer
    // reuse errors, including 1/2/3-byte tails of the structured input buffer.
    preprocessor.process(input, width, height, size, actual.data() + 1);
    require(!guard || (storage.front() == 0xA7 && storage.back() == 0xA7),
            "preprocessing must leave unaligned packed BGR guards untouched");
    require(preprocessor.active() == expect_gpu,
            "hardware compute must stay active; CPU fallback must never claim GPU");
    require(actual.front() == sentinel && actual.back() == sentinel,
            "preprocessing must not overwrite caller tensor bounds");
    for (std::size_t i = 0; i < elements; ++i) {
        require(std::isfinite(actual[i + 1]) && actual[i + 1] >= 0.0f && actual[i + 1] <= 1.0f,
                "all normalized output components must be finite and in [0,1]");
        if (std::abs(actual[i + 1] - reference[i]) >= 1e-3f)
            throw std::runtime_error("D3D11/CPU preprocessing differs from INTER_LINEAR RGB NCHW reference");
    }
    const auto& timings = preprocessor.timings();
    require(std::isfinite(timings.upload_ms) && std::isfinite(timings.compute_ms) &&
            std::isfinite(timings.readback_ms) && timings.upload_ms >= 0.0 &&
            timings.compute_ms >= 0.0 && timings.readback_ms >= 0.0,
            "preprocess stage timings must be finite nonnegative measured durations");
    if (expect_gpu) {
        require(!preprocessor.adapter_name().empty() && preprocessor.adapter_name() != "cpu",
                "hardware compute must report its actual adapter");
        require(timings.upload_ms + timings.compute_ms + timings.readback_ms > 0.0,
                "GPU timings must measure completed work");
    } else {
        require(preprocessor.adapter_name() == "cpu" && timings.upload_ms == 0.0 && timings.readback_ms == 0.0,
                "CPU fallback must report CPU and no fabricated GPU transfers");
    }
}

void test_wide_checkerboard_quality() {
    // Two complete accumulator batches plus a vector and scalar tail. Each
    // interior Laplacian is exactly +1020 or -1020, in equal numbers.
    constexpr int width = 33060, height = 3;
    std::vector<std::uint8_t> bgr(width * height * 3 + 2, 0xA7);
    std::vector<std::uint8_t> gray(width * height + 2, 0xB9);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            std::fill_n(bgr.data() + 1 + (y * width + x) * 3, 3,
                        static_cast<std::uint8_t>(((x + y) & 1) * 255));
    const auto quality = rt::eval_frame_quality(bgr.data() + 1, width, height, gray.data() + 1);
    require(quality.blur_score == 1020.0 * 1020.0 && quality.glare_ratio == 0.5,
            "wide-frame Laplacian accumulation overflow or incorrect glare count");
    require(gray.front() == 0xB9 && gray.back() == 0xB9 && bgr.front() == 0xA7 && bgr.back() == 0xA7,
            "quality evaluation overwrites caller image bounds");
    for (int i = 0; i < width * height; ++i)
        require(gray[i + 1] == bgr[i * 3 + 1], "checkerboard grayscale changes vector or tail pixels");
}

void test_selection_and_validation(bool hardware) {
    rt::D3d11Preprocessor cpu("cpu"), automatic, requested("d3d11");
    require(!cpu.active() && cpu.adapter_name() == "cpu", "cpu mode must bypass Direct3D");
    require(automatic.active() == hardware && requested.active() == hardware,
            "auto/d3d11 must eagerly select hardware, or honestly fall back when unavailable");
    for (auto* selected : { &cpu, &automatic, &requested })
        compare_case(*selected, 7, 5, 9, 2, selected != &cpu && hardware);
    compare_case(cpu, 561, 481, 417, 0, false);
    compare_case(cpu, 15, 9, 17, 0, false);
    compare_case(cpu, 7, 5, 17, 0, false);
    for (const char* invalid : { "", "GPU", "AUTO", "warp", "cpu ", "d3d12" }) {
        bool rejected = false;
        try { rt::D3d11Preprocessor bad(invalid); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "unsupported preprocessing modes must be rejected");
    }
    std::uint8_t input[3]{};
    float output[3]{};
    for (const auto& dimensions : { std::array<int, 3>{0, 1, 1}, {1, -1, 1}, {1, 1, 0},
                                    {std::numeric_limits<int>::max(), 1, 1},
                                    {1, 1, std::numeric_limits<int>::max()} }) {
        bool rejected = false;
        try { cpu.process(input, dimensions[0], dimensions[1], dimensions[2], output); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "nonpositive and overflowing dimensions must fail before reading buffers");
    }
    bool rejected = false;
    try { cpu.process(nullptr, 1, 1, 1, output); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "null BGR input must be rejected");
    rejected = false;
    try { cpu.process(input, 1, 1, 1, nullptr); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "null tensor output must be rejected");
}
} // namespace

void test_av12_gpu() {
    test_wide_checkerboard_quality();
    const bool hardware = hardware_available();
    test_selection_and_validation(hardware);
    const rt::RgbNormalization normalization{{.5f, .25f, .75f}, {.25f, .5f, 2.f}};
    for (const auto* mode : {"cpu", "d3d11"}) {
        rt::D3d11Preprocessor normalized(mode, normalization);
        const std::uint8_t bgr[] = {0, 127, 255};
        float tensor[3]{};
        normalized.process(bgr, 1, 1, 1, tensor);
        require(std::abs(tensor[0] - 2.f) < 1e-3f &&
                std::abs(tensor[1] - (127.f / 255 - .25f) / .5f) < 1e-3f &&
                std::abs(tensor[2] + .375f) < 1e-3f, "RGB mean/stddev applied to wrong plane");
    }
    bool invalid = false;
    try { rt::D3d11Preprocessor bad("cpu", {{}, {1, 0, 1}}); }
    catch (const std::invalid_argument&) { invalid = true; }
    require(invalid, "zero standard deviation must be rejected");
    rt::D3d11Preprocessor selected("d3d11");
    // Deliberately alternate growing/shrinking, identity, exact 2x downscale,
    // noninteger downscale, clamped upscaling, and degenerate source axes.
    const std::array<std::array<int, 3>, 22> cases{{
        {1, 1, 1}, {1, 1, 17}, {1, 7, 9}, {9, 1, 13},
        {7, 5, 3}, {3, 3, 7}, {17, 11, 13}, {4, 4, 2},
        {560, 480, 416}, {2, 2, 1}, {31, 19, 23}, {16, 16, 16},
        {10, 10, 5}, {2, 3, 17}, {23, 17, 1}, {11, 13, 19},
        {640, 360, 224}, {1, 1, 2}, {561, 481, 417},
        {15, 9, 17}, {9, 15, 17}, {7, 5, 17}
    }};
    for (const auto& dimensions : cases)
        for (int pattern = 0; pattern < 3; ++pattern)
            compare_case(selected, dimensions[0], dimensions[1], dimensions[2], pattern, hardware);
}
