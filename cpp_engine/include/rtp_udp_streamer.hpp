#pragma once

#include "rtp_h264_packetizer.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rt {

struct RtpUdpConfig {
    std::string destination;
    std::string sdp_path;
    RtpH264Config packetizer;
    // Local feedback bind port. Zero selects destination RTP port + 1.
    // SR/SDES always goes to the receiver's RTP port + 1. Set a distinct local
    // port when sender and receiver share a host; receivers can reply to SR source.
    std::uint16_t rtcp_port = 0;
    // Empty preserves RTP/AVP. Otherwise AES_CM_128_HMAC_SHA1_80 master key+salt.
    std::string srtp_key;
    // 0 disables FEC. Otherwise one repair packet per 2..32 media packets.
    int fec_group = 0;
};

struct RtcpSenderReport {
    std::uint32_t ssrc = 0;
    std::uint64_t ntp_timestamp = 0;
    std::uint32_t rtp_timestamp = 0;
    std::uint32_t packet_count = 0;
    std::uint32_t payload_octet_count = 0;
};

struct RtcpReceiverReport {
    std::uint32_t receiver_ssrc = 0;
    std::uint32_t report_ssrc = 0;
    double fraction_lost = 0;
    std::int32_t cumulative_lost = 0;
    std::uint32_t extended_sequence = 0;
    std::uint32_t jitter = 0;  // RTP clock ticks (90 kHz for this stream).
    std::uint32_t last_sr = 0;
    std::uint32_t delay_since_last_sr = 0;
    std::optional<std::uint64_t> fec_recovered_packets = std::nullopt;
    double jitter_ms() const noexcept { return static_cast<double>(jitter) / 90.0; }
};

// Pure wire interfaces: no sockets or clocks, suitable for deterministic tests.
std::uint64_t rtcp_ntp_timestamp(std::int64_t unix_time_us) noexcept;
std::vector<std::uint8_t> build_rtcp_sender_report(
    const RtcpSenderReport& report, std::string_view cname);
// Validate the entire datagram before returning its final matching RR block.
// Accepts standalone RR and compound SR/RR packets; mismatched report SSRC,
// malformed/truncated packets, invalid SDES and invalid padding return nullopt.
std::optional<RtcpReceiverReport> parse_rtcp_receiver_report(
    std::span<const std::uint8_t> datagram, std::uint32_t report_ssrc) noexcept;

struct RtpUdpStats {
    std::uint64_t packets_sent = 0;
    std::uint64_t bytes_sent = 0;
    std::uint64_t packets_dropped = 0;
    std::uint64_t send_errors = 0;
    double rtcp_fraction_lost = 0;
    double rtcp_jitter_ms = 0;
    std::uint64_t rtcp_rr_received = 0;
    int abr_target_bitrate_kbps = 1200;
    std::uint64_t srtp_protected_packets = 0;
    std::uint64_t srtp_auth_failures = 0;
    std::uint64_t srtcp_protected_packets = 0;
    std::uint64_t srtcp_auth_failures = 0;
    // abr_target_bitrate_kbps retains the P13 tier recommendation. Apply the
    // smooth target below to the encoder. Repairs use their own SSRC; only
    // receiver-confirmed recoveries count, never transmitted parity packets.
    int current_target_bitrate_kbps = 1200;
    std::uint64_t fec_packets_sent = 0;
    std::uint64_t fec_recovered_packets = 0;
    std::uint64_t rtcp_nack_received = 0, rtp_retransmitted_packets = 0;
};

// Single-producer UDP sender. Construction resolves host:port (or [IPv6]:port),
// opens a nonblocking socket and validates optional SDP output. Payload type is
// 96. SDP is atomically published only after SPS and PPS have been observed.
class RtpUdpStreamer {
public:
    explicit RtpUdpStreamer(RtpUdpConfig config);
    ~RtpUdpStreamer();
    // Terminal producer operation; release both ports while retaining stats.
    void close() noexcept;
    RtpUdpStreamer(const RtpUdpStreamer&) = delete;
    RtpUdpStreamer& operator=(const RtpUdpStreamer&) = delete;

    // PTS maps directly to the 90 kHz clock, with natural uint32 wraparound.
    // The caller supplies ordered source PTS. No network retry or blocking wait.
    // Every failed datagram counts as dropped; non-transient failures also
    // count as send_errors. bytes_sent includes RTP headers, not UDP/IP headers.
    void send(std::span<const std::uint8_t> annexb, std::int64_t pts_us);
    // Nonblocking; call on the same producer thread even during frame gaps.
    // Sends periodic compound SR+SDES after the first successful RTP packet.
    void poll_rtcp();
    // Producer-thread hot update; clamps the current target immediately.
    // Invalid bounds (outside 64..100000 kbps or min > max) leave state intact.
    void set_bitrate_bounds(int min_kbps, int max_kbps);
    // Explicit injection shares exactly the receive parser and ABR path. Secure
    // mode requires authenticated SRTCP, including here. Rejected input never
    // changes RR/ABR state; SRTCP rejection (including replay) increments srtcp_auth_failures.
    // Serialized with send()/poll_rtcp(). Provider/allocator failures throw.
    bool ingest_rtcp(std::span<const std::uint8_t> datagram);
    // Individual counters can be observed concurrently with the producer.
    RtpUdpStats stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rt
