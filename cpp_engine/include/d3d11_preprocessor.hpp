#pragma once

#include "yuv420_view.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace rt {

struct D3d11PreprocessTimings {
    double upload_ms = 0.0;
    double compute_ms = 0.0;
    double readback_ms = 0.0;
};

// RGB plane order: (byte / 255 - mean) / stddev. Defaults match the detector.
struct RgbNormalization {
    std::array<float, 3> mean{};
    std::array<float, 3> stddev{1, 1, 1};
};

// Tightly packed BGR24 or signed-stride YUV420 -> square RGB NCHW FP32.
// Instances are not thread-safe. Buffers and resize coefficients survive calls.
class D3d11Preprocessor {
public:
    // auto/d3d11 select hardware only; unavailable or failed hardware falls back
    // permanently to CPU for this instance. cpu never initializes Direct3D.
    explicit D3d11Preprocessor(std::string_view mode = "auto", RgbNormalization normalization = {});
    ~D3d11Preprocessor();
    D3d11Preprocessor(const D3d11Preprocessor&) = delete;
    D3d11Preprocessor& operator=(const D3d11Preprocessor&) = delete;

    void process(const std::uint8_t* bgr, int width, int height,
                 int image_size, float* tensor_chw);
    // At most two submissions. Receive once per frame in FIFO order, including
    // at EOF. Keep borrowed planes immutable through receive for device-loss
    // recovery; views from FFmpegVideoReader carry their own lifetime.
    void submit_yuv(const Yuv420View& frame, int image_size);
    void receive(float* tensor_chw);
    // Synchronous equivalent; requires an empty submission queue.
    void process_yuv(const Yuv420View& frame, int image_size, float* tensor_chw);

    // The caller owns the shared NT handle. On success the opened buffer is
    // retained here; dispatch_bound waits for GPU writes without mapping it.
    bool bind_shared_output(void* shared_handle, int image_size);
    void dispatch_bound(const Yuv420View& frame, int image_size);
    bool active() const noexcept;
    const std::string& adapter_name() const noexcept;
    // GPU compute uses timestamp queries. Upload/readback are host wall time;
    // readback includes the GPU completion wait. CPU compute is host wall time,
    // with upload/readback zero. Query results describe the latest process().
    const D3d11PreprocessTimings& timings() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace rt
