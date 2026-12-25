#include "pipeline_engine.hpp"

#include "aligned_arena.hpp"
#include "bounded_queue.hpp"
#include "lockfree_ring.hpp"
#include "preprocessor.hpp"
#include "trace_recorder.hpp"

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace rt {
namespace {

constexpr int kRingCapacity = 4;
constexpr int kOutputChannels = 5;
constexpr int kOutputBoxes = 3549;
constexpr float kConfidenceThreshold = 0.15f;
constexpr float kIouThreshold = 0.45f;
constexpr int kCores = 8;

struct SharedState {
    std::atomic<bool> failed{false};
    std::mutex mutex;
    std::exception_ptr error;

    void fail(std::exception_ptr value) noexcept {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!error) {
                error = value;
            }
        }
        failed.store(true, std::memory_order_release);
    }

    std::exception_ptr take_error() {
        std::lock_guard<std::mutex> lock(mutex);
        return error;
    }
};

struct Detection {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
};

struct DetectionScratch {
    std::vector<Detection> candidates;
    std::vector<std::size_t> order;
    std::vector<Detection> kept;

    DetectionScratch() {
        candidates.reserve(kOutputBoxes);
        order.reserve(kOutputBoxes);
        kept.reserve(kOutputBoxes);
    }
};

struct FrameRow {
    std::uint64_t frame_index = 0;
    std::uint64_t capture_ns = 0;
    std::uint64_t infer_start_ns = 0;
    std::uint64_t preprocess_done_ns = 0;
    std::uint64_t infer_done_ns = 0;
    std::uint64_t postprocess_start_ns = 0;
    std::uint64_t postprocess_done_ns = 0;
    double queue_wait_ms = 0.0;
    double preprocess_ms = 0.0;
    double infer_ms = 0.0;
    double e2e_freshness_ms = 0.0;
    double e2e_result_ms = 0.0;
    double decode_ms = 0.0;
    double quality_ms = 0.0;
    double postprocess_ms = 0.0;
    double blur_score = 0.0;
    double glare_ratio = 0.0;
    std::size_t detections = 0;
};

double percentile(std::vector<double> values, double p) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    if (values.size() == 1) {
        return values.front();
    }
    const double rank = static_cast<double>(values.size() - 1) * p / 100.0;
    const std::size_t lower = static_cast<std::size_t>(std::floor(rank));
    const std::size_t upper = static_cast<std::size_t>(std::ceil(rank));
    const double weight = rank - static_cast<double>(lower);
    return values[lower] * (1.0 - weight) + values[upper] * weight;
}

double average(const std::vector<double>& values) {
    if (values.empty()) {
        return 0.0;
    }
    double total = 0.0;
    for (const double value : values) {
        total += value;
    }
    return total / static_cast<double>(values.size());
}

void sleep_until_ns(std::uint64_t deadline_ns) {
    std::this_thread::sleep_until(
        std::chrono::steady_clock::time_point(
            std::chrono::nanoseconds(deadline_ns)));
}

void pin_current_thread(int core) {
    if (core < 0 || core >= kCores) {
        throw std::runtime_error("thread core id is out of range");
    }
#ifdef _WIN32
    const DWORD_PTR mask = static_cast<DWORD_PTR>(1) << core;
    if (SetThreadAffinityMask(GetCurrentThread(), mask) == 0) {
        throw std::runtime_error("SetThreadAffinityMask failed");
    }
#else
    (void)core;
#endif
}

std::size_t decode_detections(const float* output,
                              int channels,
                              int boxes,
                              int frame_width,
                              int frame_height,
                              int model_size,
                              DetectionScratch& scratch) {
    if (output == nullptr || channels < 5 || boxes <= 0) {
        throw std::invalid_argument("invalid detection input");
    }

    scratch.candidates.clear();
    const float scale_x = static_cast<float>(frame_width) /
                           static_cast<float>(model_size);
    const float scale_y = static_cast<float>(frame_height) /
                           static_cast<float>(model_size);
    const float max_x = static_cast<float>(frame_width);
    const float max_y = static_cast<float>(frame_height);

    for (int index = 0; index < boxes; ++index) {
        const float score = output[4 * boxes + index];
        if (!(score >= kConfidenceThreshold)) {
            continue;
        }
        const float center_x = output[index];
        const float center_y = output[boxes + index];
        const float width = output[2 * boxes + index];
        const float height = output[3 * boxes + index];
        const float x1 = std::clamp((center_x - width * 0.5f) * scale_x, 0.0f, max_x);
        const float y1 = std::clamp((center_y - height * 0.5f) * scale_y, 0.0f, max_y);
        const float x2 = std::clamp((center_x + width * 0.5f) * scale_x, 0.0f, max_x);
        const float y2 = std::clamp((center_y + height * 0.5f) * scale_y, 0.0f, max_y);
        if (!(x2 > x1 && y2 > y1)) {
            continue;
        }
        scratch.candidates.push_back({x1, y1, x2, y2, score});
    }

    scratch.order.resize(scratch.candidates.size());
    for (std::size_t index = 0; index < scratch.order.size(); ++index) {
        scratch.order[index] = index;
    }
    std::sort(scratch.order.begin(), scratch.order.end(),
              [&](std::size_t left, std::size_t right) {
                  return scratch.candidates[left].score >
                         scratch.candidates[right].score;
              });

    scratch.kept.clear();
    for (const std::size_t index : scratch.order) {
        const Detection& candidate = scratch.candidates[index];
        bool suppressed = false;
        for (const Detection& selected : scratch.kept) {
            const float inter_x1 = std::max(candidate.x1, selected.x1);
            const float inter_y1 = std::max(candidate.y1, selected.y1);
            const float inter_x2 = std::min(candidate.x2, selected.x2);
            const float inter_y2 = std::min(candidate.y2, selected.y2);
            const float inter_width = std::max(0.0f, inter_x2 - inter_x1);
            const float inter_height = std::max(0.0f, inter_y2 - inter_y1);
            const float intersection = inter_width * inter_height;
            const float candidate_area =
                (candidate.x2 - candidate.x1) * (candidate.y2 - candidate.y1);
            const float selected_area =
                (selected.x2 - selected.x1) * (selected.y2 - selected.y1);
            const float union_area = candidate_area + selected_area - intersection;
            if (union_area > 0.0f && intersection / union_area > kIouThreshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            scratch.kept.push_back(candidate);
        }
    }
    return scratch.kept.size();
}

void write_metrics(const std::string& path, const std::vector<FrameRow>& rows) {
    const std::filesystem::path output_path(path);
    if (output_path.has_parent_path()) {
        std::filesystem::create_directories(output_path.parent_path());
    }
    std::ofstream output(output_path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("Unable to open metrics output: " + path);
    }

    output << "frame_index,capture_ns,infer_start_ns,preprocess_done_ns,"
              "infer_done_ns,postprocess_start_ns,postprocess_done_ns,"
              "queue_wait_ms,preprocess_ms,infer_ms,e2e_freshness_ms,"
              "e2e_result_ms,decode_ms,quality_ms,postprocess_ms,blur_score,"
              "glare_ratio,detections\n";
    for (const FrameRow& row : rows) {
        output << row.frame_index << ',' << row.capture_ns << ','
               << row.infer_start_ns << ',' << row.preprocess_done_ns << ','
               << row.infer_done_ns << ',' << row.postprocess_start_ns << ','
               << row.postprocess_done_ns << ','
               << std::fixed << std::setprecision(3)
               << row.queue_wait_ms << ',' << row.preprocess_ms << ','
               << row.infer_ms << ',' << row.e2e_freshness_ms << ','
               << row.e2e_result_ms << ',' << row.decode_ms << ','
               << row.quality_ms << ',' << row.postprocess_ms << ','
               << std::setprecision(6) << row.blur_score << ','
               << row.glare_ratio << ',' << row.detections << '\n';
    }
    if (!output) {
        throw std::runtime_error("Unable to write metrics output: " + path);
    }
}

}  // namespace

PipelineSummary run_pipeline(const PipelineConfig& config) {
    const bool is_ring = config.mode == "ring";
    if (!is_ring && config.mode != "fifo") {
        throw std::invalid_argument("pipeline mode must be ring or fifo");
    }
    if (config.capacity <= 0) {
        throw std::invalid_argument("pipeline capacity must be positive");
    }

    const std::string metrics_path = config.metrics_path.empty()
        ? "experiments/cpp_" + config.mode + "_metrics.csv"
        : config.metrics_path;
    const std::string trace_path = config.trace_path.empty()
        ? (is_ring ? "experiments/cpp_trace.json"
                   : "experiments/cpp_fifo_trace.json")
        : config.trace_path;

    const auto hardware_threads =
        std::max(1u, std::thread::hardware_concurrency());
    const int intra_threads = config.threads > 0
        ? config.threads
        : static_cast<int>(hardware_threads > 2 ? hardware_threads - 2 : 1);

    Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "rt_engine_cli");
    Ort::SessionOptions session_options;
    session_options.SetGraphOptimizationLevel(
        GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_options.SetIntraOpNumThreads(intra_threads);
    session_options.SetInterOpNumThreads(1);

    const std::filesystem::path model_path(config.model);
    Ort::Session session(environment, model_path.c_str(), session_options);
    Ort::AllocatorWithDefaultOptions allocator;
    const Ort::AllocatedStringPtr input_name_owned =
        session.GetInputNameAllocated(0, allocator);
    const Ort::AllocatedStringPtr output_name_owned =
        session.GetOutputNameAllocated(0, allocator);
    const char* const input_name = input_name_owned.get();
    const char* const output_name = output_name_owned.get();

    const std::vector<int64_t> input_shape =
        session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (input_shape != std::vector<int64_t>{1, 3, kImageSize, kImageSize}) {
        throw std::runtime_error("model input shape is not 1x3x416x416");
    }
    const std::vector<int64_t> output_shape =
        session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (output_shape != std::vector<int64_t>{1, kOutputChannels, kOutputBoxes}) {
        throw std::runtime_error("model output shape is not 1x5x3549");
    }

    const auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const std::array<const char*, 1> input_names{input_name};
    const std::array<const char*, 1> output_names{output_name};

    AlignedArena arena(kDefaultArenaSlots, kOutputElements);
    {
        FrameSlot* warmup_slot = arena.acquire();
        std::fill_n(warmup_slot->tensor, kTensorElements, 0.0f);
        for (int iteration = 0; iteration < std::max(0, config.warmup); ++iteration) {
            Ort::Value input = Ort::Value::CreateTensor<float>(
                memory_info,
                warmup_slot->tensor,
                kTensorElements,
                input_shape.data(),
                input_shape.size());
            Ort::Value output = Ort::Value::CreateTensor<float>(
                memory_info,
                warmup_slot->output,
                warmup_slot->output_elements,
                output_shape.data(),
                output_shape.size());
            session.Run(
                Ort::RunOptions{nullptr},
                input_names.data(),
                &input,
                1,
                output_names.data(),
                &output,
                1);
        }
        arena.release(warmup_slot);
    }

    LockFreeSpscRing<FrameSlot*, kRingCapacity> input_ring;
    LockFreeSpscRing<FrameSlot*, kRingCapacity> output_ring;
    BoundedBlockingQueue<FrameSlot*> input_queue(
        static_cast<std::size_t>(config.capacity));
    BoundedBlockingQueue<FrameSlot*> output_queue(
        static_cast<std::size_t>(config.capacity));

    TraceRecorder trace(32768);
    SharedState state;
    std::vector<FrameRow> rows;
    rows.reserve(1024);
    std::uint64_t first_capture_ns = 0;
    std::size_t captured_frames = 0;
    const std::uint64_t pipeline_start_ns = steady_now_ns();

    auto process_slot = [&](FrameSlot* slot) {
        const std::uint64_t infer_start_ns = steady_now_ns();
        slot->infer_start_ns = infer_start_ns;

        const std::uint64_t preprocess_start_ns = steady_now_ns();
        fused_preprocess_avx2(
            slot->bgr,
            kFrameWidth,
            kFrameHeight,
            kImageSize,
            slot->resized,
            slot->tensor);
        const std::uint64_t preprocess_done_ns = steady_now_ns();
        slot->preprocess_done_ns = preprocess_done_ns;
        trace.record(
            "AVX2_Preprocess", 1, preprocess_start_ns, preprocess_done_ns);

        Ort::Value input = Ort::Value::CreateTensor<float>(
            memory_info,
            slot->tensor,
            kTensorElements,
            input_shape.data(),
            input_shape.size());
        Ort::Value output = Ort::Value::CreateTensor<float>(
            memory_info,
            slot->output,
            slot->output_elements,
            output_shape.data(),
            output_shape.size());
        const std::uint64_t run_start_ns = steady_now_ns();
        session.Run(
            Ort::RunOptions{nullptr},
            input_names.data(),
            &input,
            1,
            output_names.data(),
            &output,
            1);
        const std::uint64_t run_end_ns = steady_now_ns();
        trace.record("ORT_Infer", 1, run_start_ns, run_end_ns);
        slot->infer_done_ns = run_end_ns;
    };

    std::thread decode_thread([&] {
        trace.register_thread(0, "T0_Decode_Quality");
        try {
            if (config.pin_cores) {
                pin_current_thread(0);
            }
            cv::VideoCapture capture(config.video);
            if (!capture.isOpened()) {
                throw std::runtime_error("Unable to open video: " + config.video);
            }
            double fps = capture.get(cv::CAP_PROP_FPS);
            if (!(fps > 0.0)) {
                fps = 25.0;
            }
            const std::uint64_t period_ns =
                static_cast<std::uint64_t>(1'000'000'000.0 / fps);
            std::uint64_t next_deadline_ns = steady_now_ns();
            std::uint64_t frame_index = 0;
            cv::Mat frame;
            while (!state.failed.load(std::memory_order_acquire)) {
                const std::uint64_t now_ns = steady_now_ns();
                if (next_deadline_ns > now_ns) {
                    sleep_until_ns(next_deadline_ns);
                }
                if (state.failed.load(std::memory_order_acquire)) {
                    break;
                }

                const std::uint64_t read_start_ns = steady_now_ns();
                if (!capture.read(frame)) {
                    break;
                }
                const std::uint64_t capture_ns = steady_now_ns();
                trace.record("Decode", 0, read_start_ns, capture_ns);
                if (frame.empty() || frame.cols != kFrameWidth ||
                    frame.rows != kFrameHeight || frame.type() != CV_8UC3 ||
                    !frame.isContinuous()) {
                    throw std::runtime_error(
                        "decoded frame does not match the preallocated 560x480 BGR slot");
                }

                FrameSlot* slot = nullptr;
                while (!state.failed.load(std::memory_order_acquire)) {
                    slot = arena.try_acquire();
                    if (slot != nullptr) {
                        break;
                    }
                    _mm_pause();
                }
                if (slot == nullptr) {
                    break;
                }

                const std::uint64_t quality_start_ns = steady_now_ns();
                std::memcpy(slot->bgr, frame.data, kRgbBytes);
                const FrameQuality quality = eval_frame_quality(
                    slot->bgr,
                    kFrameWidth,
                    kFrameHeight,
                    slot->gray);
                const std::uint64_t quality_done_ns = steady_now_ns();
                trace.record("Quality_Eval", 0, quality_start_ns, quality_done_ns);

                slot->frame_index = frame_index;
                slot->capture_ns = capture_ns;
                slot->video_decode_ms =
                    static_cast<double>(capture_ns - read_start_ns) / 1e6;
                slot->quality_ms =
                    static_cast<double>(quality_done_ns - quality_start_ns) / 1e6;
                slot->blur_score = quality.blur_score;
                slot->glare_ratio = quality.glare_ratio;

                bool published = true;
                if (is_ring) {
                    const auto overwritten = input_ring.publish(slot);
                    if (overwritten.has_value()) {
                        arena.release(overwritten.value());
                    }
                } else {
                    published = input_queue.push(slot);
                    if (!published) {
                        arena.release(slot);
                    }
                }
                if (!published) {
                    break;
                }
                if (first_capture_ns == 0) {
                    first_capture_ns = capture_ns;
                }
                ++captured_frames;
                ++frame_index;

                next_deadline_ns += period_ns;
                const std::uint64_t after_publish_ns = steady_now_ns();
                if (next_deadline_ns < after_publish_ns) {
                    next_deadline_ns = after_publish_ns;
                }
            }
        } catch (...) {
            state.fail(std::current_exception());
        }
        if (is_ring) {
            input_ring.close();
        } else {
            input_queue.close();
        }
    });

    std::thread infer_thread([&] {
        trace.register_thread(1, "T1_AVX2_ORT");
        FrameSlot* slot = nullptr;
        try {
            if (config.pin_cores) {
                pin_current_thread(1);
            }
            while (!state.failed.load(std::memory_order_acquire)) {
                FrameSlot* incoming = nullptr;
                if (is_ring) {
                    const auto acquired = input_ring.wait_acquire_latest();
                    for (std::size_t i = 0; i < acquired.skipped_count; ++i) {
                        arena.release(acquired.skipped[i]);
                    }
                    if (!acquired.value.has_value()) {
                        if (input_ring.closed()) {
                            break;
                        }
                        continue;
                    }
                    incoming = acquired.value.value();
                    input_ring.release();
                } else {
                    FrameSlot* popped = nullptr;
                    if (!input_queue.pop(popped)) {
                        break;
                    }
                    incoming = popped;
                }
                if (incoming == nullptr) {
                    continue;
                }
                if (state.failed.load(std::memory_order_acquire)) {
                    arena.release(incoming);
                    break;
                }

                slot = incoming;
                process_slot(slot);

                if (is_ring) {
                    const auto overwritten = output_ring.publish(slot);
                    slot = nullptr;
                    if (overwritten.has_value()) {
                        arena.release(overwritten.value());
                    }
                } else {
                    const bool pushed = output_queue.push(slot);
                    if (!pushed) {
                        arena.release(slot);
                        slot = nullptr;
                        break;
                    }
                    slot = nullptr;
                }
            }
        } catch (...) {
            state.fail(std::current_exception());
        }
        if (slot != nullptr) {
            arena.release(slot);
        }
        if (is_ring) {
            input_ring.close();
            output_ring.close();
        } else {
            input_queue.close();
            output_queue.close();
        }
    });

    std::thread postprocess_thread([&] {
        trace.register_thread(2, "T2_Postprocess");
        DetectionScratch scratch;
        FrameSlot* slot = nullptr;
        try {
            if (config.pin_cores) {
                pin_current_thread(2);
            }
            for (;;) {
                FrameSlot* incoming = nullptr;
                if (is_ring) {
                    const auto acquired = output_ring.wait_acquire_latest();
                    for (std::size_t i = 0; i < acquired.skipped_count; ++i) {
                        arena.release(acquired.skipped[i]);
                    }
                    if (!acquired.value.has_value()) {
                        if (output_ring.closed()) {
                            break;
                        }
                        continue;
                    }
                    incoming = acquired.value.value();
                    output_ring.release();
                } else {
                    FrameSlot* popped = nullptr;
                    if (!output_queue.pop(popped)) {
                        break;
                    }
                    incoming = popped;
                }
                if (incoming == nullptr) {
                    continue;
                }
                slot = incoming;
                if (state.failed.load(std::memory_order_acquire)) {
                    arena.release(slot);
                    slot = nullptr;
                    continue;
                }

                try {
                    const std::uint64_t postprocess_start_ns = steady_now_ns();
                    const std::size_t detections = decode_detections(
                        slot->output,
                        kOutputChannels,
                        kOutputBoxes,
                        kFrameWidth,
                        kFrameHeight,
                        kImageSize,
                        scratch);
                    const std::uint64_t postprocess_done_ns = steady_now_ns();
                    trace.record(
                        "Postprocess", 2, postprocess_start_ns, postprocess_done_ns);
                    slot->postprocess_start_ns = postprocess_start_ns;
                    slot->postprocess_done_ns = postprocess_done_ns;
                    slot->detections = detections;

                    FrameRow row;
                    row.frame_index = slot->frame_index;
                    row.capture_ns = slot->capture_ns;
                    row.infer_start_ns = slot->infer_start_ns;
                    row.preprocess_done_ns = slot->preprocess_done_ns;
                    row.infer_done_ns = slot->infer_done_ns;
                    row.postprocess_start_ns = slot->postprocess_start_ns;
                    row.postprocess_done_ns = slot->postprocess_done_ns;
                    row.queue_wait_ms =
                        static_cast<double>(slot->infer_start_ns - slot->capture_ns) / 1e6;
                    row.preprocess_ms =
                        static_cast<double>(slot->preprocess_done_ns - slot->infer_start_ns) / 1e6;
                    row.infer_ms =
                        static_cast<double>(slot->infer_done_ns - slot->preprocess_done_ns) / 1e6;
                    row.e2e_freshness_ms =
                        static_cast<double>(slot->infer_done_ns - slot->capture_ns) / 1e6;
                    row.e2e_result_ms =
                        static_cast<double>(slot->postprocess_done_ns - slot->capture_ns) / 1e6;
                    row.decode_ms = slot->video_decode_ms;
                    row.quality_ms = slot->quality_ms;
                    row.postprocess_ms =
                        static_cast<double>(slot->postprocess_done_ns - slot->postprocess_start_ns) / 1e6;
                    row.blur_score = slot->blur_score;
                    row.glare_ratio = slot->glare_ratio;
                    row.detections = slot->detections;
                    rows.push_back(row);
                } catch (...) {
                    state.fail(std::current_exception());
                }
                arena.release(slot);
                slot = nullptr;
            }
        } catch (...) {
            state.fail(std::current_exception());
            if (slot != nullptr) {
                arena.release(slot);
            }
            if (is_ring) {
                output_ring.close();
            } else {
                output_queue.close();
            }
        }
    });

    decode_thread.join();
    infer_thread.join();
    postprocess_thread.join();
    const std::uint64_t pipeline_end_ns = steady_now_ns();

    std::exception_ptr error = state.take_error();
    try {
        trace.export_json(trace_path);
    } catch (...) {
        if (!error) {
            error = std::current_exception();
        }
    }
    if (error) {
        std::rethrow_exception(error);
    }

    if (rows.empty() || first_capture_ns == 0) {
        throw std::runtime_error("pipeline finished without inference results");
    }

    PipelineSummary summary;
    summary.captured = captured_frames;
    summary.inferred = rows.size();
    if (is_ring) {
        summary.overwritten = input_ring.overwritten_count();
        summary.skipped = input_ring.skipped_count();
        summary.result_overwritten = output_ring.overwritten_count();
        summary.result_skipped = output_ring.skipped_count();
    }
    summary.pipeline_wall_s =
        static_cast<double>(pipeline_end_ns - pipeline_start_ns) / 1e9;

    std::vector<double> e2e_values;
    e2e_values.reserve(rows.size());
    std::vector<double> preprocess_values;
    preprocess_values.reserve(rows.size());
    std::vector<double> infer_values;
    infer_values.reserve(rows.size());
    std::vector<double> decode_values;
    decode_values.reserve(rows.size());
    std::vector<double> quality_values;
    quality_values.reserve(rows.size());
    std::vector<double> postprocess_values;
    postprocess_values.reserve(rows.size());
    std::uint64_t last_infer_done_ns = 0;

    for (const FrameRow& row : rows) {
        e2e_values.push_back(row.e2e_freshness_ms);
        preprocess_values.push_back(row.preprocess_ms);
        infer_values.push_back(row.infer_ms);
        decode_values.push_back(row.decode_ms);
        quality_values.push_back(row.quality_ms);
        postprocess_values.push_back(row.postprocess_ms);
        summary.max_e2e_ms = std::max(summary.max_e2e_ms, row.e2e_freshness_ms);
        last_infer_done_ns = std::max(last_infer_done_ns, row.infer_done_ns);
    }

    summary.avg_e2e_ms = average(e2e_values);
    summary.p95_e2e_ms = percentile(e2e_values, 95.0);
    summary.p99_e2e_ms = percentile(e2e_values, 99.0);
    summary.avg_preprocess_ms = average(preprocess_values);
    summary.avg_infer_ms = average(infer_values);
    summary.avg_decode_ms = average(decode_values);
    summary.avg_quality_ms = average(quality_values);
    summary.avg_postprocess_ms = average(postprocess_values);
    const double span_s =
        static_cast<double>(last_infer_done_ns - first_capture_ns) / 1e9;
    summary.effective_fps = span_s > 0.0
        ? static_cast<double>(rows.size()) / span_s
        : 0.0;

    write_metrics(metrics_path, rows);
    return summary;
}

}  // namespace rt
