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
RtRefinement measure_mask(const cv::Mat& bbox_mask, double fov_area, double fov_diag);

class AsyncRoiRefiner {
public:
    explicit AsyncRoiRefiner(const std::string& seg_model = {}, bool enabled = true,
                             ExecutionProfiler* profiler = nullptr);
    ~AsyncRoiRefiner();

    // Single Stage 1 caller. No frame storage is borrowed after return.
    RtRefinement update(const cv::Mat& bgr, const TrackerFrame& frame, int level,
                        int optical_modality = 0);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rt
