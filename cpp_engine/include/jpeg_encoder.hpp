#pragma once

#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>

namespace rt {

class FastJpegEncoder {
public:
    explicit FastJpegEncoder(int default_quality = 75) noexcept;

    // Encodes a packed or strided 8-bit BGR image. The output buffer is reused.
    bool encode(const cv::Mat& bgr, std::vector<std::uint8_t>& output,
                int quality = -1) const;
    bool encode_bgr(const std::uint8_t* data, int width, int height,
                    std::size_t stride_bytes, std::vector<std::uint8_t>& output,
                    int quality = -1) const;

private:
    int default_quality_;
};

}  // namespace rt
