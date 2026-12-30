#pragma once

#include "rtp_h264_packetizer.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace rt {

struct RtpUdpConfig {
    std::string destination;
    std::string sdp_path;
    RtpH264Config packetizer;
};

struct RtpUdpStats {
    std::uint64_t packets_sent = 0;
    std::uint64_t bytes_sent = 0;
    std::uint64_t packets_dropped = 0;
    std::uint64_t send_errors = 0;
};

// Single-producer UDP sender. Construction resolves host:port (or [IPv6]:port),
// opens a nonblocking socket and validates optional SDP output. Payload type is
// 96. SDP is atomically published only after SPS and PPS have been observed.
class RtpUdpStreamer {
public:
    explicit RtpUdpStreamer(RtpUdpConfig config);
    ~RtpUdpStreamer();
    RtpUdpStreamer(const RtpUdpStreamer&) = delete;
    RtpUdpStreamer& operator=(const RtpUdpStreamer&) = delete;

    // PTS maps directly to the 90 kHz clock, with natural uint32 wraparound.
    // The caller supplies ordered source PTS. No network retry or blocking wait.
    // Every failed datagram counts as dropped; non-transient failures also
    // count as send_errors. bytes_sent includes RTP headers, not UDP/IP headers.
    void send(std::span<const std::uint8_t> annexb, std::int64_t pts_us);
    // Individual counters can be observed concurrently with the producer.
    RtpUdpStats stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rt
