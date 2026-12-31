#pragma once

#include "optical_flow_tracker.hpp"

namespace rt {

// Owned by the tracking thread. A mode change or source gap starts a new GOP.
class DetectionSchedule {
    int interval_ = -1;
    int previous_ = -1;
    int skipped_ = 0;
    bool aborted_ = false;

public:
    bool aborted() const noexcept { return aborted_; }

    bool skip(int interval, OpticalFlowTracker& tracker, const cv::Mat& gray, int index,
              cv::Mat* gray_half = nullptr) {
        aborted_ = false;
        const bool contiguous = interval == interval_ && previous_ == index - 1;
        previous_ = index;
        interval_ = interval;
        const int limit = interval == 0 ? 2 : interval - 1;
        if (contiguous && skipped_ < limit) {
            if (interval != 0 || tracker.prepare_flow(gray, index, gray_half)) {
                ++skipped_;
                return true;
            }
            aborted_ = tracker.extrapolation_rejection() != ExtrapolationRejection::None;
        }
        skipped_ = 0;
        return false;
    }
};

}  // namespace rt
