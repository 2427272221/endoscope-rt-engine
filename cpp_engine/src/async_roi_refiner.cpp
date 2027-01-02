#include "async_roi_refiner.hpp"
#include "optical_modality.hpp"

#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <numbers>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace rt {
namespace {

constexpr int kMaxAge = 12;

struct Request {
    cv::Mat bgr;
    cv::Rect box;
    int id, index;
    int optical_modality = 0;
    float fov_area, fov_diag;
};

struct Results {
    int runs = 0;
    std::unordered_map<int, RefinedMask> by_id;
};

cv::Mat adaptive_mask(const cv::Mat& bgr, cv::Rect box) {
    cv::Mat lab, hsv, valid, glare;
    cv::cvtColor(bgr, lab, cv::COLOR_BGR2Lab);
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, cv::Scalar(0, 0, 240), cv::Scalar(180, 50, 255), glare);
    cv::inRange(hsv, cv::Scalar(0, 0, 18), cv::Scalar(180, 255, 255), valid);
    valid.setTo(0, glare);

    // Estimate local mucosa from the padding, not the center of the lesion.
    cv::Mat rim = valid.clone();
    rim(box).setTo(0);
    if (cv::countNonZero(rim) < 8) return {};
    const auto bg = cv::mean(lab, rim);
    const double saturation = cv::mean(hsv, rim)[1];
    cv::Mat score(bgr.size(), CV_8U, cv::Scalar(0));
    for (int y = 0; y < score.rows; ++y) {
        const auto* l = lab.ptr<cv::Vec3b>(y);
        const auto* h = hsv.ptr<cv::Vec3b>(y);
        auto* out = score.ptr<uchar>(y);
        for (int x = 0; x < score.cols; ++x) {
            if (!valid.at<uchar>(y, x)) continue;
            const double a = l[x][1] - bg[1], b = l[x][2] - bg[2];
            const double light = 0.35 * (l[x][0] - bg[0]);
            const double sat = 0.25 * (h[x][1] - saturation);
            out[x] = cv::saturate_cast<uchar>(3 * std::sqrt(a*a + b*b + light*light + sat*sat));
        }
    }
    cv::GaussianBlur(score, score, {5, 5}, 1.4);
    cv::Mat mask;
    cv::threshold(score, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    const auto kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, {5, 5});
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
    cv::bitwise_and(mask, valid, mask);
    return mask;
}

}  // namespace

class RoiSegmenter::SegModel {
public:
    explicit SegModel(const std::string& path) {
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(1);
        options.AddConfigEntry("session.intra_op.allow_spinning", "0");
        options.SetInterOpNumThreads(1);
        options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        // No growing ORT CPU arena. Reuse bounded, caller-owned I/O instead.
        options.DisableCpuMemArena();
        options.DisableMemPattern();
        session_ = Ort::Session(env_, std::filesystem::path(path).c_str(), options);
        const auto input = session_.GetInputTypeInfo(0);
        const auto output = session_.GetOutputTypeInfo(0);
        shape_ = input.GetTensorTypeAndShapeInfo().GetShape();
        const auto out = output.GetTensorTypeAndShapeInfo().GetShape();
        if (session_.GetInputCount() != 1 || session_.GetOutputCount() != 1 ||
            input.GetTensorTypeAndShapeInfo().GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            output.GetTensorTypeAndShapeInfo().GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            shape_.size() != 4 || shape_[0] != 1 || shape_[1] != 3 ||
            shape_[2] <= 0 || shape_[3] <= 0 || out.size() != 4 || out[0] != 1 ||
            out[1] != 1 || out[2] <= 0 || out[3] <= 0 ||
            std::max({shape_[2], shape_[3], out[2], out[3]}) > 2048) {
            throw std::invalid_argument("seg-model requires static float RGB [1,3,H,W] and logits or probabilities [1,1,h,w]");
        }
        Ort::AllocatorWithDefaultOptions allocator;
        input_ = session_.GetInputNameAllocated(0, allocator).get();
        output_ = session_.GetOutputNameAllocated(0, allocator).get();
        output_size_ = {static_cast<int>(out[3]), static_cast<int>(out[2])};
        rgb_.resize(3 * shape_[2] * shape_[3]);
        values_.resize(out[2] * out[3]);
        const auto memory = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
        input_tensor_ = Ort::Value::CreateTensor<float>(memory, rgb_.data(), rgb_.size(), shape_.data(), shape_.size());
        output_tensor_ = Ort::Value::CreateTensor<float>(memory, values_.data(), values_.size(), out.data(), out.size());
    }

    cv::Mat run(const cv::Mat& bgr) {
        cv::Mat resized;
        cv::resize(bgr, resized, {static_cast<int>(shape_[3]), static_cast<int>(shape_[2])});
        for (std::size_t i = 0; i < resized.total(); ++i) {
            for (int c = 0; c < 3; ++c) {
                rgb_[c * resized.total() + i] = resized.data[3 * i + 2 - c] / 255.0f;
            }
        }
        const char* in = input_.c_str();
        const char* out = output_.c_str();
        session_.Run(Ort::RunOptions{nullptr}, &in, &input_tensor_, 1, &out, &output_tensor_, 1);
        cv::Mat probability(output_size_, CV_32F, values_.data());
        if (!cv::checkRange(probability)) throw std::runtime_error("non-finite segmentation output");
        // The exporter names its output logits. Keep P2 probability models intact.
        if (output_.find("logits") != std::string::npos || !cv::checkRange(probability, true, nullptr, 0, 1.000001)) {
            for (auto& v : values_) v = 1.0f / (1.0f + std::exp(-std::clamp(v, -80.f, 80.f)));
        }
        cv::Mat resized_output;
        cv::resize(probability, resized_output, bgr.size());
        return resized_output;
    }

private:
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "roi"};
    Ort::Session session_{nullptr};
    std::vector<int64_t> shape_;
    cv::Size output_size_;
    std::string input_, output_;
    std::vector<float> rgb_, values_;
    Ort::Value input_tensor_{nullptr}, output_tensor_{nullptr};
};

cv::Rect padded_roi(cv::Rect box, cv::Rect bounds, int backend) {
    const double margin = backend == RT_SEG_ONNX ? .12 : .10;
    const cv::Size pad(cvCeil(margin * box.width), cvCeil(margin * box.height));
    return cv::Rect(box.tl() - cv::Point(pad), box.size() + pad * 2) & bounds;
}

RoiSegmenter::RoiSegmenter(const std::string& path)
    : model_(path.empty() ? nullptr : std::make_unique<SegModel>(path)) {}
RoiSegmenter::~RoiSegmenter() = default;

RefinedMask RoiSegmenter::segment(const cv::Mat& roi, cv::Rect box, double area, double diag,
                                  cv::Mat* component) {
    if (component) *component = cv::Mat::zeros(box.size(), CV_8U);
    if (model_) {
        const auto probability = model_->run(roi)(box);
        return measure_mask(probability >= .5f, area, diag, probability, component);
    }
    const auto binary = adaptive_mask(roi, box);
    return binary.empty() ? RefinedMask{} : measure_mask(binary(box), area, diag, {}, component);
}

RefinedMask measure_mask(const cv::Mat& mask, double fov_area, double fov_diag,
                         const cv::Mat& probability, cv::Mat* component) {
    RefinedMask result{};
    if (mask.empty() || fov_area <= 0 || fov_diag <= 0) return result;
    cv::Mat labels, stats, centers;
    const int count = cv::connectedComponentsWithStats(mask, labels, stats, centers);
    if (count < 2) return result;
    int best = 1;
    for (int i = 2; i < count; ++i) {
        if (stats.at<int>(i, cv::CC_STAT_AREA) > stats.at<int>(best, cv::CC_STAT_AREA)) best = i;
    }
    const double area = stats.at<int>(best, cv::CC_STAT_AREA);
    if (area < 9) return result;
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(labels == best, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    if (contours.empty() || cv::contourArea(contours.front()) <= 0) return result;
    if (component) *component = labels == best;
    result.pixels = static_cast<int>(area);
    const auto& points = contours.front();
    const double perimeter = cv::arcLength(points, true);
    constexpr double pi = std::numbers::pi;
    result.mask_bbox_area_pct = static_cast<float>(100 * mask.total() / fov_area);
    result.mask_area_pct = result.mask_raw_area_pct = static_cast<float>(100 * area / fov_area);
    result.mask_eq_diameter_pct = static_cast<float>(100 * std::sqrt(4 * area / pi) / fov_diag);
    result.circularity = static_cast<float>(std::min(1.0, 4 * pi * area / (perimeter * perimeter)));
    result.bbox_overestimation_pct = static_cast<float>(100 * (1 - area / mask.total()));
    result.contour_count = std::min(static_cast<int>(points.size()), RT_MAX_CONTOUR_POINTS);
    for (int i = 0; i < result.contour_count; ++i) {
        const auto& p = points[i * points.size() / result.contour_count];
        cv::Point2f center(p.x + .5f, p.y + .5f);
        if (!probability.empty()) {
            // Interpolate the 0.5 level set across the strongest adjacent edge.
            const float v = probability.at<float>(p);
            float low = .5f;
            cv::Point2f direction{};
            for (const auto d : {cv::Point(1,0), cv::Point(-1,0), cv::Point(0,1), cv::Point(0,-1)}) {
                if (cv::Rect({}, mask.size()).contains(p+d) && probability.at<float>(p+d) < low) {
                    low = probability.at<float>(p+d);
                    direction = d;
                }
            }
            if (low < .5f) center += direction * ((v - .5f) / (v - low));
        }
        result.contour_x[i] = center.x / mask.cols;
        result.contour_y[i] = center.y / mask.rows;
    }
    return result;
}

struct AsyncRoiRefiner::Impl {
    OverwriteMailbox<Request> requests;
    OverwriteMailbox<Results> completed;
    std::unique_ptr<Request> stop = std::make_unique<Request>();
    std::unique_ptr<Results> latest = std::make_unique<Results>();
    int last_index = -8;
    RoiSegmenter segmenter;
    ExecutionProfiler* profiler = nullptr;
    std::thread worker;

    explicit Impl(const std::string& path, ExecutionProfiler* trace_profiler)
        : segmenter(path),
          profiler(trace_profiler), worker([this] { run(); }) {}

    ~Impl() {
        requests.post(std::move(stop));
        worker.join();
    }

    void run() {
#ifdef _WIN32
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
        Results results;
        for (;;) {
            auto job = requests.wait();
            if (job->bgr.empty()) break;
            ScopedTraceEvent trace(profiler, "stage2_refine", "clinical",
                                   static_cast<std::uint64_t>(std::max(0, job->index)));
            std::erase_if(results.by_id, [&](const auto& entry) {
                return job->index - entry.second.mask_frame_index > kMaxAge;
            });
            RefinedMask mask{};
            try {
                mask = segmenter.segment(job->bgr, job->box, job->fov_area, job->fov_diag);
                if (job->optical_modality == 1) {
                    const NiceClassification nice = classify_nbi_nice(job->bgr, job->box);
                    mask.nice_type = nice.type;
                    mask.nice_confidence = nice.confidence;
                }
                ++results.runs;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "Stage 2: %s\n", e.what());
            }
            if (mask.contour_count) {
                auto& prior = results.by_id[job->id];
                if (prior.contour_count) mask.mask_area_pct = 0.7f * prior.mask_area_pct + 0.3f * mask.mask_area_pct;
                mask.mask_track_id = job->id;
                mask.mask_frame_index = job->index;
                prior = mask;
            } else {
                results.by_id.erase(job->id);
            }
            completed.post(std::make_unique<Results>(results));
        }
    }
};

AsyncRoiRefiner::AsyncRoiRefiner(const std::string& path, bool enabled,
                                 ExecutionProfiler* profiler) {
    if (!enabled) return;
    if (path.empty()) {
        // Build OpenCV's Lab lookup tables once before lowering worker priority.
        cv::Mat lab;
        cv::cvtColor(cv::Mat::zeros(1, 1, CV_8UC3), lab, cv::COLOR_BGR2Lab);
    }
    impl_ = std::make_unique<Impl>(path, profiler);
}
AsyncRoiRefiner::~AsyncRoiRefiner() = default;

int AsyncRoiRefiner::backend() const {
    return impl_ ? impl_->segmenter.backend() : RT_SEG_DISABLED;
}

RefinedMask AsyncRoiRefiner::update(const cv::Mat& bgr, const TrackerFrame& frame,
                                     int level, int optical_modality, bool submit) {
    RefinedMask result{};
    result.governor_level = level;
    if (!impl_) return result;
    auto& state = *impl_;
    if (auto next = state.completed.take()) state.latest = std::move(next);
    result.stage2_runs = state.latest->runs;
    if (level == 2) {
        state.requests.take();
        return result;
    }
    if (!frame.primary_track_measured) return result;
    const int id = frame.primary_track_id;
    auto track = std::find_if(frame.tracks.begin(), frame.tracks.end(), [id](const auto& t) {
        return t.id == id && t.state == TrackState::Confirmed && t.observed;
    });
    if (track == frame.tracks.end()) return result;
    const auto& b = track->box;
    const cv::Rect bounds = cv::Rect(frame.fov_rect) & cv::Rect({}, bgr.size());
    const auto box = cv::Rect(cv::Point(cvFloor(b.x1), cvFloor(b.y1)),
                              cv::Point(cvCeil(b.x2), cvCeil(b.y2))) & bounds;
    if (box.width < 4 || box.height < 4) return result;
    if (submit && frame.frame_index - state.last_index >= (level ? 8 : 3)) {
        const auto roi = padded_roi(box, bounds, backend());
        state.requests.post(std::make_unique<Request>(Request{
            bgr(roi).clone(), box - roi.tl(), id, frame.frame_index,
            optical_modality, frame.fov_area, frame.fov_diag}));
        state.last_index = frame.frame_index;
    }
    const auto found = state.latest->by_id.find(id);
    if (found == state.latest->by_id.end() || frame.frame_index - found->second.mask_frame_index > kMaxAge) {
        return result;
    }
    // Align the source polygon to the current measured box. Metrics stay source-paired.
    result = found->second;
    result.governor_level = level;
    result.stage2_runs = state.latest->runs;
    if (optical_modality != 1) {
        result.nice_type = 0;
        result.nice_confidence = 0.0f;
    }
    for (int i = 0; i < result.contour_count; ++i) {
        result.contour_x[i] = (box.x + result.contour_x[i] * box.width) / bgr.cols;
        result.contour_y[i] = (box.y + result.contour_y[i] * box.height) / bgr.rows;
    }
    return result;
}

}  // namespace rt
