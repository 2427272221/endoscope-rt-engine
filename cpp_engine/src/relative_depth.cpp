#include "relative_depth.hpp"

#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace rt {
namespace {
constexpr int side = 128;
constexpr float nearest = 0.45f, farthest = 2.20f;

void check_tensor(const Ort::TypeInfo& type, int channels) {
    const auto info = type.GetTensorTypeAndShapeInfo();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        info.GetShape() != std::vector<int64_t>{1, channels, side, side}) {
        throw std::invalid_argument("depth model requires float RGB and single-channel 128x128 output");
    }
}
}  // namespace

struct RelativeDepthEstimator::Model {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "relative_depth"};
    Ort::Session session{nullptr};
    std::string input_name, output_name;
    cv::Mat small;
    std::vector<float> rgb = std::vector<float>(3 * side * side);
    std::vector<float> depth = std::vector<float>(side * side);
    Ort::Value input{nullptr}, output{nullptr};

    explicit Model(const std::string& path) {
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(1).SetInterOpNumThreads(1).SetExecutionMode(ORT_SEQUENTIAL);
        options.AddConfigEntry("session.intra_op.allow_spinning", "0");
        session = Ort::Session(env, std::filesystem::path(path).c_str(), options);
        if (session.GetInputCount() != 1 || session.GetOutputCount() != 1) {
            throw std::invalid_argument("depth model must have one input and one output");
        }
        check_tensor(session.GetInputTypeInfo(0), 3);
        check_tensor(session.GetOutputTypeInfo(0), 1);
        Ort::AllocatorWithDefaultOptions allocator;
        input_name = session.GetInputNameAllocated(0, allocator).get();
        output_name = session.GetOutputNameAllocated(0, allocator).get();
        const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const int64_t in[] = {1, 3, side, side}, out[] = {1, 1, side, side};
        input = Ort::Value::CreateTensor<float>(memory, rgb.data(), rgb.size(), in, 4);
        output = Ort::Value::CreateTensor<float>(memory, depth.data(), depth.size(), out, 4);
    }

    void run(const cv::Mat& image) {
        cv::resize(image, small, {side, side}, 0, 0, cv::INTER_LINEAR);
        const int channels = small.channels();
        const auto* pixels = small.ptr<uchar>();
        for (int c = 0; c < 3; ++c) {
            const int offset = channels == 3 ? 2 - c : 0;
            for (int i = 0; i < side * side; ++i) {
                rgb[c * side * side + i] = pixels[i * channels + offset] * (1.0f / 255);
            }
        }
        const char* inputs[] = {input_name.c_str()};
        const char* outputs[] = {output_name.c_str()};
        session.Run(Ort::RunOptions{nullptr}, inputs, &input, 1, outputs, &output, 1);
        for (float d : depth) {
            if (!(d >= 0 && d <= 1)) throw std::runtime_error("depth output outside [0,1]");
        }
    }
};

RelativeDepthEstimator::RelativeDepthEstimator(const std::string& model_path) {
    if (!model_path.empty()) model_ = std::make_unique<Model>(model_path);
}
RelativeDepthEstimator::~RelativeDepthEstimator() = default;

DepthEstimate RelativeDepthEstimator::update(const cv::Mat& gray, const cv::Mat& bgr,
                                             cv::Rect2f fov, float scale, int frame_gap, float fps) {
    const cv::Rect roi = cv::Rect(fov) & cv::Rect(0, 0, gray.cols, gray.rows);
    if (roi.empty()) return {};
    if (model_) model_->run((bgr.empty() ? gray : bgr)(roi));
    float weighted = 0, weights = 0;
    // Sparse, center-weighted FOV samples exclude dark borders and clipped highlights.
    // Fixed-exposure proxy: I(r) = 106 * (1 - 0.35 r^2) / z^2 in 8-bit luma.
    constexpr int grid = 16;
    for (int y = 0; y < grid; ++y) {
        const float v = (y + .5f) / grid;
        const auto* row = gray.ptr<uchar>(roi.y + static_cast<int>(v * roi.height)) + roi.x;
        for (int x = 0; x < grid; ++x) {
            const float u = (x + .5f) / grid;
            const float r2 = 4 * ((u - .5f) * (u - .5f) + (v - .5f) * (v - .5f));
            if (r2 > .81f) continue;
            const int light = row[static_cast<int>(u * roi.width)];
            if (light < 10 || light >= 245) continue;
            const float weight = 1 - r2;
            const float z = model_ ? nearest + (farthest - nearest) * model_->depth[
                static_cast<int>(v * side) * side + static_cast<int>(u * side)]
                : std::sqrt(106.0f * (1 - .35f * r2) / light);
            weighted += weight * z;
            weights += weight;
        }
    }
    // Half the negative log-area divergence removes rotation and translation.
    // A failed similarity fit has unit scale; normalize by source time, not wall time.
    const int gap = std::max(1, frame_gap);
    const float axial = std::clamp(-std::log(scale) * fps / gap, -1.0f, 1.0f);
    if (weights < .055f * grid * grid) {
        smoothed_ = 0;
        return {1.0f, axial};  // No photometric evidence: preserve pixel QC.
    }
    const float estimate = std::clamp(weighted / weights * (1 + .12f * axial), nearest, farthest);
    const float alpha = smoothed_ == 0 ? 1.0f : 1 - std::pow(.7f, static_cast<float>(gap));
    smoothed_ += alpha * (estimate - smoothed_);
    return {smoothed_, axial};
}

}  // namespace rt
