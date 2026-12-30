#pragma once

#include <opencv2/core.hpp>

#include <cstdint>
#include <memory>
#include <string>

namespace rt {

// A bounded, demand-driven looping auxiliary video on the primary source clock.
// open may block while probing/decoding the first frame; sample never performs
// media I/O or waits for decoding. Returned shared pixels are read-only snapshots
// and remain alive across later samples. All main_pts_us values belong to one
// monotonic source timeline; the first sample establishes its origin.
// Public operations require external serialization, as does configuration.
class AuxiliaryVideoSource {
public:
    AuxiliaryVideoSource();
    ~AuxiliaryVideoSource();
    AuxiliaryVideoSource(const AuxiliaryVideoSource&) = delete;
    AuxiliaryVideoSource& operator=(const AuxiliaryVideoSource&) = delete;

    void open(const std::string& path, bool yuv_simd = true);
    cv::Mat sample(std::int64_t main_pts_us);
    bool active() const noexcept;
    void close() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rt
