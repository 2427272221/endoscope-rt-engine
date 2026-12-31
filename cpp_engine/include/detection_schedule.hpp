#pragma once

#include "optical_flow_tracker.hpp"

namespace rt {

// Owned by the tracking thread. A mode change or source gap starts a new GOP.
class DetectionSchedule {
    int interval_ = -1;
    int previous_ = -1;
    int skipped_ = 0;

public:
    bool skip(int interval, OpticalFlowTracker& tracker, const cv::Mat& gray, int index) {
        const bool contiguous = interval == interval_ && previous_ == index - 1;
        previous_ = index;
        interval_ = interval;
        const int limit = interval == 0 ? 2 : interval - 1;
        if (contiguous && skipped_ < limit && (interval != 0 || tracker.prepare_flow(gray, index))) {
            ++skipped_;
            return true;
        }
        skipped_ = 0;
        return false;
    }
};

}  // namespace rt
