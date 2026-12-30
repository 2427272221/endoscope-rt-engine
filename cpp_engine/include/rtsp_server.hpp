#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace rt {

struct RtspServerStats {
    int active_sessions = 0;
    std::uint16_t port = 0;
    std::uint64_t packets_sent = 0;
    int tcp_sessions = 0;
    int udp_sessions = 0;
    std::uint64_t audio_packets_sent = 0;
    std::uint64_t rtsp_sessions_reaped = 0;
    std::uint64_t rtcp_nack_received = 0;
    std::uint64_t rtp_retransmitted_packets = 0;
    std::uint64_t srtp_protected_packets = 0;
    std::uint64_t srtp_auth_failures = 0;
    std::uint64_t srtcp_protected_packets = 0;
    std::uint64_t srtcp_auth_failures = 0;
};

// IPv4 RTSP/1.0 server for /live (H264/PT96, optional mono AAC/PT97).
// Each track independently negotiates UDP unicast or TCP interleaving.
// poll(), send() and take_keyframe_request() share the media-worker thread;
// stats() alone may be called concurrently. All socket I/O is nonblocking.
// Port zero binds an ephemeral listener. Construction throws on bind failure.
// Complete RTSP requests and matching RTCP receiver reports refresh the finite,
// positive timeout; outgoing media and partial input do not keep sessions alive.
class RtspLiteServer {
public:
    explicit RtspLiteServer(std::uint16_t port, int width, int height, double fps,
                            std::string auth = {}, bool audio_enabled = false,
                            std::string audio_config = "1188", double timeout_sec = 15.0,
                            std::string srtp_key = {});
    ~RtspLiteServer();
    RtspLiteServer(const RtspLiteServer&) = delete;
    RtspLiteServer& operator=(const RtspLiteServer&) = delete;

    void poll();
    // Serialized with poll/send. Releases listener and sessions; subsequent
    // poll/send calls are inert and concurrent stats report port/session zero.
    void close() noexcept;
    // Observes current SPS/PPS even without clients. Preserves all input NALs,
    // including SEI. PTS maps directly onto the 90 kHz RTP clock.
    void send(std::span<const std::uint8_t> annexb, std::int64_t pts_us);
    void send_audio(std::span<const std::uint8_t> raw_aac, std::int64_t pts_us);
    // PLAY requests a fresh encoder IDR. A new player receives no inter frames
    // until an IDR and both parameter sets are available; those sets precede it.
    bool take_keyframe_request() noexcept;
    RtspServerStats stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rt
