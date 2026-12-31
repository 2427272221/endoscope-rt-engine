#include "preprocessor.hpp"
#include "simd_color.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using Bytes = std::vector<std::uint8_t>;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void compare(int width, int height, int side, int flips, const rt::RgbNormalization& scale) {
    const int cw = (width + 1) / 2, ch = (height + 1) / 2;
    const int ys = width + (flips ? 4 : 0), us = cw + (flips ? 2 : 0), vs = cw + (flips ? 6 : 0);
    Bytes bytes(1 + ys * height + (us + vs) * ch);
    std::uint32_t seed = 17;
    for (auto& value : bytes) {
        seed = 1664525u * seed + 1013904223u;
        value = static_cast<std::uint8_t>(seed >> 24);
    }
    const auto* y = bytes.data() + 1;
    const auto* u = y + ys * height;
    const auto* v = u + us * ch;
    const rt::Yuv420View frame{
        (flips & 1) ? y + (height - 1) * ys : y, (flips & 2) ? u + (ch - 1) * us : u,
        (flips & 4) ? v + (ch - 1) * vs : v, width, height,
        (flips & 1) ? -ys : ys, (flips & 2) ? -us : us, (flips & 4) ? -vs : vs, {}, false};

    // Independent detector baseline: byte conversion, OpenCV resize, RGB packing.
    const auto plane = static_cast<std::size_t>(side) * side;
    Bytes bgr(static_cast<std::size_t>(width) * height * 3), scratch(3 * plane);
    rt::convert_yuv420p_to_bgr24(frame.y, frame.u, frame.v, frame.y_stride, frame.u_stride,
                                 frame.v_stride, bgr.data(), width * 3, width, height, false);
    std::vector<float> expected(3 * plane), scalar(3 * plane);
    rt::fused_preprocess_reference(bgr.data(), width, height, side, scratch.data(), expected.data());
    require(!rt::preprocess_yuv420p(frame, side, scalar.data(), false, scale), "scalar path reported AVX2");
    constexpr float guard = -1234.0f;
    std::vector<float> actual(3 * plane + 2, guard);
    const bool active = rt::preprocess_yuv420p(frame, side, actual.data() + 1, true, scale);
    require(active == (side >= 8 && rt::yuv_simd_supported()), "incorrect YUV tensor dispatch");
    require(actual.front() == guard && actual.back() == guard, "YUV tensor write overrun");
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto k = i / plane;
        const float baseline = (expected[i] - scale.mean[k]) / scale.stddev[k];
        require(std::abs(baseline - scalar[i]) < 1e-6f, "direct YUV differs from detector input");
        require(std::abs(actual[i + 1] - scalar[i]) < 1e-6f, "AVX2 differs from scalar YUV tensor");
    }
}

void check_invalid() {
    const std::array<std::uint8_t, 9> samples{};
    const rt::Yuv420View valid{samples.data(), samples.data(), samples.data(), 3, 3, 3, 2, 2, {}, false};
    std::array<float, 3> tensor{};
    const auto reject = [&](const rt::Yuv420View& view, int size, const rt::RgbNormalization& scale) {
        try { rt::preprocess_yuv420p(view, size, tensor.data(), true, scale); }
        catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("invalid YUV tensor input accepted");
    };
    reject({}, 1, {});
    reject(valid, 0, {});
    auto invalid = valid;
    invalid.u_stride = -1;
    reject(invalid, 1, {});
    invalid = valid;
    invalid.nv12 = true;
    reject(invalid, 1, {});
    rt::RgbNormalization scale;
    scale.stddev[2] = 0;
    reject(valid, 1, scale);
    scale = {};
    scale.mean[0] = std::numeric_limits<float>::quiet_NaN();
    reject(valid, 1, scale);
}
}  // namespace

void test_av14_yuv() {
    constexpr rt::RgbNormalization scale{{.485f, .456f, .406f}, {.229f, .224f, .225f}};
    compare(560, 480, 416, 0, {});
    compare(561, 481, 416, 5, scale);
    compare(561, 481, 417, 2, {});
    compare(33, 29, 521, 7, scale);  // second stripe plus scalar tail
    compare(127, 11, 13, 3, scale);  // noncontiguous sampling in all planes
    compare(32, 32, 16, 0, {});
    compare(1, 7, 9, 1, scale);
    compare(7, 1, 8, 4, {});
    compare(1, 1, 1, 0, scale);
    check_invalid();
}
