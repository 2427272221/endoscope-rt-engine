#pragma once

#include "optical_flow_tracker.hpp"
#include <memory>
#include <string>

namespace rt {

struct MiningStats {
    int mined = 0, dropped = 0, errors = 0;
};

// One producer. Input must already be sanitized. No thread, frame copies or
// directory creation unless explicitly enabled. finish() drains accepted work,
// joins and is idempotent; unlike observe(), it may wait for queue space.
class HardExampleMiner {
public:
    explicit HardExampleMiner(const std::string& directory = {});
    ~HardExampleMiner();
    void observe(const cv::Mat& image, const TrackerFrame& frame, int regions);
    void finish();
    MiningStats stats() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rt
