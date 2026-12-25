#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

struct Options {
    std::string model = "models/polyp_best.onnx";
    std::string video = "data/test_videos/117.mp4";
    std::string output;
    int frame = 0;
    int warmup = 3;
    int runs = 20;
    int threads = 4;
};

int to_int(const std::string& value, const char* flag) {
    try {
        std::size_t consumed = 0;
        const int parsed = std::stoi(value, &consumed);
        if (consumed != value.size()) {
            throw std::invalid_argument("trailing characters");
        }
        return parsed;
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string("Invalid value for ") + flag + ": " + value);
    }
}

Options parse_args(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            std::cout << "Usage: smoke_infer [--model path] [--video path] [--frame N] "
                      << "[--output raw_f32_path] [--warmup N] [--runs N] [--threads N]\n";
            std::exit(0);
        }
        if (i + 1 >= argc) {
            throw std::invalid_argument("Missing value for " + flag);
        }
        const std::string value = argv[++i];
        if (flag == "--model") {
            options.model = value;
        } else if (flag == "--video") {
            options.video = value;
        } else if (flag == "--output") {
            options.output = value;
        } else if (flag == "--frame") {
            options.frame = to_int(value, "--frame");
        } else if (flag == "--warmup") {
            options.warmup = to_int(value, "--warmup");
        } else if (flag == "--runs") {
            options.runs = to_int(value, "--runs");
        } else if (flag == "--threads") {
            options.threads = to_int(value, "--threads");
        } else {
            throw std::invalid_argument("Unknown option: " + flag);
        }
    }
    if (options.frame < 0) {
        throw std::invalid_argument("--frame must be non-negative");
    }
    if (options.warmup < 0) {
        throw std::invalid_argument("--warmup must be non-negative");
    }
    if (options.runs <= 0) {
        throw std::invalid_argument("--runs must be positive");
    }
    if (options.threads <= 0) {
        throw std::invalid_argument("--threads must be positive");
    }
    return options;
}

cv::Mat read_frame(const std::string& video_path, int frame_index) {
    cv::VideoCapture capture(video_path);
    if (!capture.isOpened()) {
        throw std::runtime_error("Unable to open video: " + video_path);
    }
    if (frame_index > 0 &&
        !capture.set(cv::CAP_PROP_POS_FRAMES, static_cast<double>(frame_index))) {
        throw std::runtime_error("Unable to seek to frame " + std::to_string(frame_index));
    }
    cv::Mat frame;
    if (!capture.read(frame) || frame.empty()) {
        throw std::runtime_error("Unable to read frame " + std::to_string(frame_index));
    }
    return frame;
}

std::vector<float> preprocess_frame(const cv::Mat& frame, int image_size) {
    cv::Mat resized;
    cv::resize(
        frame,
        resized,
        cv::Size(image_size, image_size),
        0.0,
        0.0,
        cv::INTER_LINEAR
    );
    cv::Mat rgb;
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

    const std::size_t plane = static_cast<std::size_t>(image_size) * static_cast<std::size_t>(image_size);
    std::vector<float> tensor(plane * 3);
    for (int y = 0; y < image_size; ++y) {
        const cv::Vec3b* row = rgb.ptr<cv::Vec3b>(y);
        for (int x = 0; x < image_size; ++x) {
            const std::size_t offset = static_cast<std::size_t>(y) * image_size + x;
            tensor[offset] = static_cast<float>(row[x][0]) / 255.0f;
            tensor[plane + offset] = static_cast<float>(row[x][1]) / 255.0f;
            tensor[2 * plane + offset] = static_cast<float>(row[x][2]) / 255.0f;
        }
    }
    return tensor;
}

double elapsed_ms(
    const std::chrono::steady_clock::time_point& start,
    const std::chrono::steady_clock::time_point& end
) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

double percentile(std::vector<double> values, double fraction) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const std::size_t index = static_cast<std::size_t>(
        std::ceil(fraction * static_cast<double>(values.size())) - 1.0
    );
    return values[std::min(index, values.size() - 1)];
}

std::string shape_string(const std::vector<int64_t>& shape) {
    std::ostringstream stream;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            stream << 'x';
        }
        stream << shape[i];
    }
    return stream.str();
}

void write_raw_floats(const std::string& path, const float* data, std::size_t count) {
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("Unable to open output file: " + path);
    }
    output.write(
        reinterpret_cast<const char*>(data),
        static_cast<std::streamsize>(count * sizeof(float))
    );
    if (!output) {
        throw std::runtime_error("Unable to write output file: " + path);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_args(argc, argv);
        const cv::Mat frame = read_frame(options.video, options.frame);

        Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "smoke_infer");
        Ort::SessionOptions session_options;
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session_options.SetIntraOpNumThreads(options.threads);
        session_options.SetInterOpNumThreads(1);

        const std::filesystem::path model_path(options.model);
        Ort::Session session(environment, model_path.c_str(), session_options);
        Ort::AllocatorWithDefaultOptions allocator;
        const Ort::AllocatedStringPtr input_name = session.GetInputNameAllocated(0, allocator);
        const Ort::AllocatedStringPtr output_name = session.GetOutputNameAllocated(0, allocator);

        const std::vector<int64_t> input_shape =
            session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (input_shape.size() != 4 || input_shape[0] != 1 || input_shape[1] != 3 ||
            input_shape[2] <= 0 || input_shape[3] <= 0 || input_shape[2] != input_shape[3]) {
            throw std::runtime_error("Unsupported model input shape: " + shape_string(input_shape));
        }
        const int image_size = static_cast<int>(input_shape[2]);
        std::vector<int64_t> expected_shape{1, 3, image_size, image_size};
        const std::array<const char*, 1> input_names{input_name.get()};
        const std::array<const char*, 1> output_names{output_name.get()};
        const auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        std::vector<float> tensor = preprocess_frame(frame, image_size);
        auto run_inference = [&]() {
            Ort::Value input = Ort::Value::CreateTensor<float>(
                memory_info,
                tensor.data(),
                tensor.size(),
                expected_shape.data(),
                expected_shape.size()
            );
            return session.Run(
                Ort::RunOptions{nullptr},
                input_names.data(),
                &input,
                1,
                output_names.data(),
                1
            );
        };

        for (int i = 0; i < options.warmup; ++i) {
            (void)run_inference();
        }

        std::vector<double> preprocess_ms;
        std::vector<double> infer_ms;
        std::vector<double> total_ms;
        preprocess_ms.reserve(static_cast<std::size_t>(options.runs));
        infer_ms.reserve(static_cast<std::size_t>(options.runs));
        total_ms.reserve(static_cast<std::size_t>(options.runs));

        std::vector<Ort::Value> last_outputs;
        for (int i = 0; i < options.runs; ++i) {
            const auto start = std::chrono::steady_clock::now();
            tensor = preprocess_frame(frame, image_size);
            const auto preprocess_done = std::chrono::steady_clock::now();
            last_outputs = run_inference();
            const auto infer_done = std::chrono::steady_clock::now();
            preprocess_ms.push_back(elapsed_ms(start, preprocess_done));
            infer_ms.push_back(elapsed_ms(preprocess_done, infer_done));
            total_ms.push_back(elapsed_ms(start, infer_done));
        }

        if (last_outputs.empty() || !last_outputs[0].IsTensor()) {
            throw std::runtime_error("Model produced no tensor output");
        }
        const auto output_info = last_outputs[0].GetTensorTypeAndShapeInfo();
        if (output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw std::runtime_error("Model output is not float32");
        }
        const std::vector<int64_t> output_shape = output_info.GetShape();
        const std::size_t output_count = output_info.GetElementCount();
        const float* output_data = last_outputs[0].GetTensorMutableData<float>();
        if (options.output.empty()) {
            output_data = nullptr;
        }

        if (!options.output.empty()) {
            write_raw_floats(options.output, output_data, output_count);
        }

        auto mean = [](const std::vector<double>& values) {
            double sum = 0.0;
            for (double value : values) {
                sum += value;
            }
            return values.empty() ? 0.0 : sum / static_cast<double>(values.size());
        };

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "smoke_infer model=" << options.model
                  << " video=" << options.video
                  << " frame=" << options.frame
                  << " threads=" << options.threads
                  << " warmup=" << options.warmup
                  << " runs=" << options.runs << '\n';
        std::cout << "input_shape=" << shape_string(input_shape)
                  << " output_shape=" << shape_string(output_shape) << '\n';
        std::cout << "first_infer_ms=" << infer_ms.front()
                  << " avg_preprocess_ms=" << mean(preprocess_ms)
                  << " avg_infer_ms=" << mean(infer_ms)
                  << " min_infer_ms=" << *std::min_element(infer_ms.begin(), infer_ms.end())
                  << " p99_infer_ms=" << percentile(infer_ms, 0.99)
                  << " avg_frame_total_ms=" << mean(total_ms) << '\n';
        std::cout << "output_elements=" << output_count << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "smoke_infer error: " << error.what() << '\n';
        return 1;
    }
}
