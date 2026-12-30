#pragma once

#include <cstdint>
#include <memory>
#include <span>

namespace rt {

struct RtspServerStats {
    int active_sessions = 0;
    std::uint16_t port = 0;
    std::uint64_t packets_sent = 0;
};

// IPv4 RTSP/1.0 server for /live (H264, UDP unicast, payload type 96).
// poll(), send() and take_keyframe_request() share the media-worker thread;
// stats() alone may be called concurrently. All socket I/O is nonblocking.
// Port zero binds an ephemeral listener. Construction throws on bind failure.
class RtspLiteServer {
public:
    explicit RtspLiteServer(std::uint16_t port, int width, int height, double fps);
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
    // PLAY requests a fresh encoder IDR. A new player receives no inter frames
    // until an IDR and both parameter sets are available; those sets precede it.
    bool take_keyframe_request() noexcept;
    RtspServerStats stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rt
