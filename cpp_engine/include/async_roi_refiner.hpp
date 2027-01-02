#pragma once

#include "optical_flow_tracker.hpp"
#include "rt_c_api.h"
#include "execution_profiler.hpp"

#include <atomic>
#include <memory>
#include <string>

namespace rt {

// Exchange transfers sole ownership. A slow consumer never pins a producer slot.
template<class T>
class OverwriteMailbox {
public:
    ~OverwriteMailbox() { delete pending_.load(); }

    void post(std::unique_ptr<T> value) {
        delete pending_.exchange(value.release());
        pending_.notify_one();
    }

    std::unique_ptr<T> take() {
        return std::unique_ptr<T>(pending_.exchange(nullptr));
    }

    std::unique_ptr<T> wait() {
        for (;;) {
            pending_.wait(nullptr);
            if (auto value = take()) return value;
        }
    }

private:
    static_assert(std::atomic<T*>::is_always_lock_free);
    std::atomic<T*> pending_{nullptr};
};

// Pixel metrics use the full component, not its display polygon.
struct RefinedMask : RtRefinement {
    int pixels = 0;  // Exact source component, independent of display EMA and current FOV.
};

RefinedMask measure_mask(const cv::Mat& bbox_mask, double fov_area, double fov_diag,
                         const cv::Mat& probability = {}, cv::Mat* component = nullptr);

cv::Rect padded_roi(cv::Rect box, cv::Rect bounds, int backend);

// Single-threaded, shared by the async worker and offline pixel evaluator.
class RoiSegmenter {
public:
    explicit RoiSegmenter(const std::string& path);
    ~RoiSegmenter();
    RefinedMask segment(const cv::Mat& roi, cv::Rect box, double fov_area, double fov_diag,
                        cv::Mat* component = nullptr);
    int backend() const { return model_ ? RT_SEG_ONNX : RT_SEG_HEURISTIC_ROI; }
private:
    class SegModel;
    std::unique_ptr<SegModel> model_;
};

class AsyncRoiRefiner {
public:
    explicit AsyncRoiRefiner(const std::string& seg_model = {}, bool enabled = true,
                             ExecutionProfiler* profiler = nullptr);
    ~AsyncRoiRefiner();

    // Single Stage 1 caller. No frame storage is borrowed after return.
    int backend() const;
    RefinedMask update(const cv::Mat& bgr, const TrackerFrame& frame, int level,
                        int optical_modality = 0, bool submit = true);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rt
