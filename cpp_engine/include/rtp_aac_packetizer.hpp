#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace rt {

struct RtpAacConfig {
    std::size_t mtu = 1200;  // Complete RTP packet, including its 12-byte header.
    std::uint8_t payload_type = 97;
    std::uint32_t ssrc = 0x454e5341;
    std::uint16_t sequence = 0;
};

// RFC3640 AAC-hbr, sizeLength=13/indexLength=3/indexDeltaLength=3.
// One raw AAC AU (not ADTS) per timestamp; large AUs are fragmented.
class RtpAacPacketizer {
public:
    explicit RtpAacPacketizer(RtpAacConfig config = {});
    std::vector<std::vector<std::uint8_t>> packetize(
        std::span<const std::uint8_t> raw_aac, std::uint32_t timestamp);
    std::uint16_t next_sequence() const noexcept { return config_.sequence; }
private:
    RtpAacConfig config_;
};

// Ordered single-AU AAC-hbr receiver. Every fragment repeats the complete AU
// size and index zero. Loss, invalid framing, changed size/SSRC/timestamp during
// fragmentation and non-forward timestamps throw invalid_argument and reset.
// Natural 16-bit sequence and 32-bit timestamp wrap are supported. A true
// result returns one complete raw AAC AU. reset() permits a new stream epoch.
class RtpAacReassembler {
public:
    explicit RtpAacReassembler(std::uint8_t payload_type = 97,
                               std::size_t max_access_unit_bytes = 8191);
    bool push(std::span<const std::uint8_t> packet,
              std::vector<std::uint8_t>& completed_raw_aac);
    void reset() noexcept;
private:
    std::uint8_t payload_type_;
    std::size_t max_bytes_, expected_size_ = 0;
    std::vector<std::uint8_t> au_;
    std::uint32_t timestamp_ = 0, ssrc_ = 0;
    std::uint16_t next_sequence_ = 0;
    bool have_sequence_ = false, active_ = false, have_timestamp_ = false;
};

}  // namespace rt
