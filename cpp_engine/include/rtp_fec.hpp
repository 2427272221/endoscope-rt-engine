#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace rt {
class SrtpCipher;
struct RtcpReceiverReport;

// Single-level RFC 5109-style protection for consecutive, fixed-header RTP
// video (PT 96). A second SSRC keeps repair packets out of media sequence and
// SRTP replay state. Compute parity before SRTP, authenticate both streams.
class RtpFec {
public:
    static constexpr std::uint8_t payload_type = 127;
    static constexpr std::uint32_t repair_ssrc(std::uint32_t media) { return media ^ 0x80000000u; }
    // Additional wire bytes relative to the largest protected RTP datagram.
    static std::size_t overhead(int group);
    explicit RtpFec(int group);
    // Returns mutable repair storage for optional SRTP, valid until next add.
    // Incomplete groups never produce a repair and can span access units.
    std::vector<std::uint8_t>* add(std::span<const std::uint8_t> media);
private:
    int group_, count_ = 0;
    std::size_t header_;
    std::uint16_t sequence_ = 0;
    std::vector<std::uint8_t> parity_;
};

class RtpFecReceiver {
public:
    // The receiver's cipher (when present) must outlive this instance and is
    // also used to authenticate feedback. Call on the RTP/RTCP receive thread.
    RtpFecReceiver(int group, std::uint32_t media_ssrc, SrtpCipher* cipher = nullptr);
    struct Result {
        bool accepted = false;
        std::span<const std::uint8_t> media;
        std::span<const std::uint8_t> recovered;
    };
    // Accept either wire payload. Media aliases the (decrypted) datagram;
    // recovered aliases receiver storage until the next receive. Feed both to
    // the jitter buffer by sequence. Two or more gaps remain for NACK; an early
    // repair may still complete on reordered media before the next repair.
    Result receive(std::vector<std::uint8_t>& datagram);
    std::uint64_t recovered_packets() const noexcept { return recovered_; }
    // RR + APP(FEC1): cumulative confirmed repairs for this receiver and SSRC.
    std::vector<std::uint8_t> receiver_report(const RtcpReceiverReport& report);
    // After the reorder deadline request all but one pending erasure. XOR
    // completes the group on receipt of the last requested packet.
    std::vector<std::uint8_t> pending_nack(std::uint32_t receiver_ssrc) const;
private:
    using Bytes = std::vector<std::uint8_t>;
    int group_;
    std::size_t header_;
    std::uint32_t ssrc_;
    SrtpCipher* cipher_;
    std::uint64_t recovered_ = 0;
    std::array<Bytes, 64> history_;
    Bytes pending_;
    std::uint16_t highest_ = 0;
    bool started_ = false;
    void advance(std::uint16_t sequence);
    std::span<const std::uint8_t> recover(Bytes& parity);
};
}  // namespace rt
