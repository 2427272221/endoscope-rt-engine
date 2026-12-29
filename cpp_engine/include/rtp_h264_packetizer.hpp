#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace rt {

struct RtpH264Config {
    std::size_t mtu = 1200;  // Includes the complete 12-byte RTP header.
    std::uint8_t payload_type = 96;
    std::uint32_t ssrc = 0x454e5343;
    std::uint16_t sequence = 0;
};

class RtpH264Packetizer {
public:
    explicit RtpH264Packetizer(RtpH264Config config = {});
    std::vector<std::vector<std::uint8_t>> packetize(
        std::span<const std::uint8_t> annexb, std::uint32_t timestamp);
    std::uint16_t next_sequence() const noexcept { return config_.sequence; }
private:
    RtpH264Config config_;
};

// Ordered RFC6184 single-NAL, STAP-A and FU-A receiver. Malformed packets,
// sequence loss, changed SSRC/timestamp mid-AU and oversized AUs reset the
// receiver and throw std::invalid_argument. A true return completes one AU,
// normalized to four-byte Annex-B start codes. Timestamp units are 90 kHz;
// caller maps its source PTS onto that clock (including natural wraparound).
class RtpH264Reassembler {
public:
    explicit RtpH264Reassembler(std::uint8_t payload_type = 96,
        std::size_t max_access_unit_bytes = 16 * 1024 * 1024);
    bool push(std::span<const std::uint8_t> packet,
              std::vector<std::uint8_t>& completed_annexb);
    void reset() noexcept;
private:
    std::uint8_t payload_type_;
    std::size_t max_bytes_;
    std::vector<std::uint8_t> au_;
    std::uint32_t timestamp_ = 0;
    std::uint32_t ssrc_ = 0;
    std::uint16_t next_sequence_ = 0;
    std::uint8_t fragment_header_ = 0;
    bool have_sequence_ = false;
    bool active_ = false;
    bool fragmented_ = false;
};

}  // namespace rt
