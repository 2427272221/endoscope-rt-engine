#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "rtsp_server.hpp"
#include "rtp_aac_packetizer.hpp"
#include "rtp_h264_packetizer.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <deque>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {
using Clock8 = std::chrono::steady_clock;
void require8(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
#ifdef _WIN32
using Socket8 = SOCKET;
using Length8 = int;
constexpr Socket8 invalid8 = INVALID_SOCKET;
void close8(Socket8 socket) { closesocket(socket); }
bool blocked8() { return WSAGetLastError() == WSAEWOULDBLOCK; }
void nonblocking8(Socket8 socket) {
    u_long enabled = 1;
    require8(ioctlsocket(socket, FIONBIO, &enabled) == 0, "AV8 fixture nonblocking failed");
}
constexpr int flags8 = 0;
#else
using Socket8 = int;
using Length8 = socklen_t;
constexpr Socket8 invalid8 = -1;
void close8(Socket8 socket) { close(socket); }
bool blocked8() { return errno == EWOULDBLOCK || errno == EAGAIN; }
void nonblocking8(Socket8 socket) {
    const auto flags = fcntl(socket, F_GETFL, 0);
    require8(flags >= 0 && fcntl(socket, F_SETFL, flags | O_NONBLOCK) == 0,
             "AV8 fixture nonblocking failed");
}
#ifdef MSG_NOSIGNAL
constexpr int flags8 = MSG_NOSIGNAL;
#else
constexpr int flags8 = 0;
#endif
#endif
struct Owned8 {
    Socket8 value = invalid8;
    Owned8() = default;
    explicit Owned8(int type) : value(::socket(AF_INET, type, type == SOCK_STREAM ? IPPROTO_TCP : IPPROTO_UDP)) {
        require8(value != invalid8, "AV8 fixture socket failed");
    }
    Owned8(const Owned8&) = delete;
    Owned8& operator=(const Owned8&) = delete;
    Owned8(Owned8&& other) noexcept : value(std::exchange(other.value, invalid8)) {}
    Owned8& operator=(Owned8&& other) noexcept {
        if (this != &other) { reset(); value = std::exchange(other.value, invalid8); }
        return *this;
    }
    ~Owned8() { reset(); }
    void reset() { if (value != invalid8) close8(std::exchange(value, invalid8)); }
    bool bind_port(std::uint16_t port = 0) const {
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = htons(port);
        return bind(value, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0;
    }
    std::uint16_t port() const {
        sockaddr_in address{};
        Length8 length = sizeof(address);
        require8(getsockname(value, reinterpret_cast<sockaddr*>(&address), &length) == 0,
                 "AV8 fixture getsockname failed");
        return ntohs(address.sin_port);
    }
};
struct Pair8 {
    Owned8 rtp, rtcp;
    std::uint16_t port = 0;
    Pair8() {
        for (int attempt = 0; attempt < 64; ++attempt) {
            Owned8 first(SOCK_DGRAM), second(SOCK_DGRAM);
            if (!first.bind_port()) continue;
            const auto candidate = first.port();
            if (candidate == 65535 || !second.bind_port(static_cast<std::uint16_t>(candidate + 1))) continue;
            nonblocking8(first.value);
            nonblocking8(second.value);
            port = candidate;
            rtp = std::move(first);
            rtcp = std::move(second);
            return;
        }
        throw std::runtime_error("AV8 fixture cannot reserve UDP pair");
    }
    std::string transport() const {
        return "Transport: RTP/AVP;unicast;client_port=" + std::to_string(port) + "-" +
            std::to_string(port + 1) + "\r\n";
    }
};
std::string field8(std::string_view headers, std::string_view name) {
    const auto key = "\r\n" + std::string(name) + ": ";
    const auto at = headers.find(key);
    require8(at != std::string_view::npos, "AV8 response missing expected header");
    const auto begin = at + key.size(), end = headers.find("\r\n", begin);
    return std::string(headers.substr(begin, end - begin));
}
struct Response8 { int status; std::string headers, body; };
struct Frame8 { std::uint8_t channel; std::vector<std::uint8_t> packet; };
struct Client8 {
    rt::RtspLiteServer& server;
    Owned8 socket{SOCK_STREAM};
    std::string input;
    std::deque<Frame8> frames;
    int sequence = 0;
    explicit Client8(rt::RtspLiteServer& owner, int receive_buffer = 0) : server(owner) {
        if (receive_buffer) require8(setsockopt(socket.value, SOL_SOCKET, SO_RCVBUF,
            reinterpret_cast<const char*>(&receive_buffer), sizeof(receive_buffer)) == 0,
            "AV8 fixture cannot restrict receive buffer");
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = htons(server.stats().port);
        require8(connect(socket.value, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0,
                 "AV8 fixture connect failed");
        const int enabled = 1;
        setsockopt(socket.value, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&enabled), sizeof(enabled));
        nonblocking8(socket.value);
        server.poll();
    }
    void send_bytes(std::string_view bytes) {
        const auto deadline = Clock8::now() + std::chrono::seconds(2);
        while (!bytes.empty()) {
            server.poll();
            const auto count = ::send(socket.value, bytes.data(), static_cast<int>(bytes.size()), flags8);
            if (count > 0) bytes.remove_prefix(static_cast<std::size_t>(count));
            else require8(count < 0 && blocked8(), "AV8 fixture send failed");
            require8(Clock8::now() < deadline, "AV8 fixture send timeout");
            if (count < 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        server.poll();
    }
    void read_bytes(Clock8::time_point deadline) {
        server.poll();
        std::array<char, 65536> buffer{};
        const auto count = recv(socket.value, buffer.data(), static_cast<int>(buffer.size()), 0);
        if (count > 0) input.append(buffer.data(), static_cast<std::size_t>(count));
        else require8(count < 0 && blocked8(), "AV8 fixture disconnected during receive");
        require8(Clock8::now() < deadline, "AV8 fixture receive timeout");
        if (count < 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    void extract_frames() {
        while (input.size() >= 4 && input.front() == '$') {
            const std::size_t size = (std::size_t(static_cast<std::uint8_t>(input[2])) << 8) |
                                     static_cast<std::uint8_t>(input[3]);
            require8(size != 0, "AV8 server emitted empty interleaved frame");
            if (input.size() < size + 4) return;
            Frame8 frame{static_cast<std::uint8_t>(input[1]), {}};
            frame.packet.assign(input.begin() + 4, input.begin() + 4 + size);
            frames.push_back(std::move(frame));
            input.erase(0, size + 4);
        }
    }
    Response8 response() {
        const auto deadline = Clock8::now() + std::chrono::seconds(2);
        for (;;) {
            extract_frames();
            if (!input.empty() && input.front() != '$') {
                const auto end = input.find("\r\n\r\n");
                if (end != std::string::npos) {
                    const auto headers = input.substr(0, end + 4);
                    require8(headers.starts_with("RTSP/1.0 "), "AV8 response lost RTSP/TCP byte framing");
                    const auto length = static_cast<std::size_t>(std::stoul(field8(headers, "Content-Length")));
                    if (input.size() >= end + 4 + length) {
                        Response8 result{std::stoi(input.substr(9, 3)), headers, input.substr(end + 4, length)};
                        input.erase(0, end + 4 + length);
                        return result;
                    }
                }
            }
            read_bytes(deadline);
        }
    }
    Response8 request(std::string_view method, std::string_view headers = {},
                      std::string_view path = "/live") {
        const auto cseq = ++sequence;
        send_bytes(std::string(method) + " " + std::string(path) + " RTSP/1.0\r\nCSeq: " +
                   std::to_string(cseq) + "\r\n" + std::string(headers) + "\r\n");
        auto result = response();
        require8(field8(result.headers, "CSeq") == std::to_string(cseq), "AV8 response CSeq mismatch");
        return result;
    }
    std::vector<std::uint8_t> packet(std::uint8_t channel) {
        const auto deadline = Clock8::now() + std::chrono::seconds(2);
        for (;;) {
            extract_frames();
            for (auto it = frames.begin(); it != frames.end(); ++it) {
                if (it->channel != channel) continue;
                auto result = std::move(it->packet);
                frames.erase(it);
                return result;
            }
            read_bytes(deadline);
        }
    }
    void no_response() {
        server.poll();
        char byte{};
        const auto count = recv(socket.value, &byte, 1, 0);
        require8(input.empty() && count < 0 && blocked8(), "AV8 parsed an incomplete interleaved frame");
    }
};
std::string session8(const Response8& response) {
    auto value = field8(response.headers, "Session");
    const auto separator = value.find(';');
    if (separator != std::string::npos) value.resize(separator);
    return "Session: " + value + "\r\n";
}
std::string tcp8(unsigned first, unsigned second) {
    return "Transport: RTP/AVP/TCP;unicast;interleaved=" + std::to_string(first) + "-" +
        std::to_string(second) + "\r\n";
}
std::uint32_t read32_8(const std::uint8_t* bytes) {
    return (std::uint32_t(bytes[0]) << 24) | (std::uint32_t(bytes[1]) << 16) |
        (std::uint32_t(bytes[2]) << 8) | bytes[3];
}
std::vector<std::uint8_t> datagram8(rt::RtspLiteServer& server, const Owned8& socket) {
    const auto deadline = Clock8::now() + std::chrono::seconds(2);
    for (;;) {
        server.poll();
        std::array<std::uint8_t, 2048> buffer{};
        const auto count = recv(socket.value, reinterpret_cast<char*>(buffer.data()), static_cast<int>(buffer.size()), 0);
        if (count >= 0) return {buffer.begin(), buffer.begin() + count};
        require8(blocked8(), "AV8 UDP receive failed");
        require8(Clock8::now() < deadline, "AV8 UDP media timeout");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}
template<class Receiver, class Next>
std::vector<std::uint8_t> receive8(Receiver& receiver, Next&& next, std::uint32_t timestamp, int payload_type) {
    std::vector<std::uint8_t> output;
    for (unsigned count = 0; count < 32768; ++count) {
        const auto packet = next();
        require8(packet.size() >= 13 && packet.size() <= 1200 && (packet[1] & 127) == payload_type &&
                 read32_8(packet.data() + 4) == timestamp, "AV8 RTP payload type, length or timestamp changed");
        if (receiver.push(packet, output)) return output;
    }
    throw std::runtime_error("AV8 RTP AU did not complete");
}
const std::vector<std::uint8_t> parameters8{0, 0, 0, 1, 0x67, 0x64, 0, 0x1f, 0xac,
                                         0, 0, 0, 1, 0x68, 0xee, 0x3c, 0x80};
const std::vector<std::uint8_t> key8{0, 0, 0, 1, 0x65, 0x77, 0x44};
const std::vector<std::uint8_t> delta8{0, 0, 0, 1, 0x41, 0x55, 0x22};
std::vector<std::uint8_t> bootstrap8() {
    auto result = parameters8;
    result.insert(result.end(), key8.begin(), key8.end());
    return result;
}

void test_auth_and_sdp8() {
    // Deliberately synthetic local fixture credentials, not runtime secrets.
    rt::RtspLiteServer server(0, 640, 480, 30, "viewer:fixture", true);
    server.send(parameters8, 0);
    Client8 client(server);
    require8(client.request("OPTIONS").status == 200, "AV8 unnecessarily authenticated OPTIONS");
    const auto denied = client.request("DESCRIBE");
    require8(denied.status == 401 && field8(denied.headers, "WWW-Authenticate") ==
             "Basic realm=\"EndoscopeRTSP\"", "AV8 did not challenge DESCRIBE with the configured realm");
    const std::string auth = "Authorization: Basic dmlld2VyOmZpeHR1cmU=\r\n";
    require8(client.request("DESCRIBE", "Authorization: Basic aW52YWxpZA==\r\n").status == 401 &&
             client.request("DESCRIBE", "Authorization: Bearer dmlld2VyOmZpeHR1cmU=\r\n").status == 401,
             "AV8 accepted incorrect credentials or authorization scheme");
    const auto description = client.request("DESCRIBE", auth);
    require8(description.status == 200 && description.body.find("m=video 0 RTP/AVP 96\r\n") != std::string::npos &&
             description.body.find("a=control:trackID=0\r\n") != std::string::npos &&
             description.body.find("m=audio 0 RTP/AVP 97\r\n") != std::string::npos &&
             description.body.find("a=rtpmap:97 MPEG4-GENERIC/48000/1\r\n") != std::string::npos &&
             description.body.find("mode=AAC-hbr;config=1188;sizeLength=13;indexLength=3;indexDeltaLength=3") != std::string::npos &&
             description.body.find("a=control:trackID=1\r\n") != std::string::npos,
             "AV8 authenticated dual-track SDP is missing codec/control attributes");
    require8(client.request("SETUP", tcp8(0, 1)).status == 401 && server.stats().active_sessions == 0,
             "AV8 unauthenticated SETUP created a session");
    const auto setup = client.request("SETUP", auth + tcp8(0, 1));
    require8(setup.status == 200, "AV8 authenticated SETUP failed");
    const auto session = session8(setup);
    require8(client.request("PLAY", session).status == 401 && !server.take_keyframe_request() &&
             client.request("PLAY", session + "Authorization: Basic aW52YWxpZA==\r\n").status == 401,
             "AV8 unauthenticated PLAY changed playback state");
    require8(client.request("PLAY", auth + session).status == 200 && server.take_keyframe_request(),
             "AV8 authenticated PLAY failed");
    require8(client.request("TEARDOWN", session).status == 200, "AV8 session teardown failed");

    rt::RtspLiteServer silent(0, 320, 240, 25);
    silent.send(parameters8, 0);
    Client8 silent_client(silent);
    require8(silent_client.request("DESCRIBE").body.find("m=audio") == std::string::npos &&
             silent_client.request("SETUP", tcp8(2, 3), "/live/trackID=1").status == 404,
             "AV8 advertised an audio track while audio was disabled");
}

void test_fanout_and_fragmented_feedback8() {
    rt::RtspLiteServer server(0, 640, 480, 30, {}, true);
    server.send(parameters8, 0);
    Client8 tcp(server), udp(server);
    Pair8 udp_video, udp_audio;
    const auto tcp_video_setup = tcp.request("SETUP", tcp8(8, 9), "/live/trackID=0");
    require8(tcp_video_setup.status == 200 && field8(tcp_video_setup.headers, "Transport").find(
             "RTP/AVP/TCP;unicast;interleaved=8-9") == 0, "AV8 did not negotiate requested TCP channels");
    const auto tcp_session = session8(tcp_video_setup);
    for (const auto& transport : {tcp8(9, 10), tcp8(10, 8), tcp8(10, 10), tcp8(256, 257)})
        require8(tcp.request("SETUP", tcp_session + transport, "/live/trackID=1").status == 461,
                 "AV8 accepted colliding or out-of-range interleaved channels");
    const auto tcp_audio_setup = tcp.request("SETUP", tcp_session + tcp8(10, 11), "/live/trackID=1");
    require8(tcp_audio_setup.status == 200 && session8(tcp_audio_setup) == tcp_session,
             "AV8 audio SETUP did not retain the aggregate session");
    const auto udp_video_setup = udp.request("SETUP", udp_video.transport(), "/live/trackID=0");
    require8(udp_video_setup.status == 200, "AV8 UDP video SETUP failed");
    const auto udp_session = session8(udp_video_setup);
    require8(udp.request("SETUP", udp_session + udp_audio.transport(), "/live/trackID=1").status == 200 &&
             server.stats().active_sessions == 2 && server.stats().tcp_sessions == 1 && server.stats().udp_sessions == 1,
             "AV8 dual-track setup counted tracks instead of independent sessions");
    require8(tcp.request("PLAY", tcp_session).status == 200 && udp.request("PLAY", udp_session).status == 200,
             "AV8 mixed-transport clients did not start");
    server.send(key8, 1000000);
    const std::vector<std::uint8_t> audio(3000, 0x39);
    server.send_audio(audio, 1000000);
    rt::RtpH264Reassembler tcp_video_rx, udp_video_rx;
    rt::RtpAacReassembler tcp_audio_rx, udp_audio_rx;
    require8(receive8(tcp_video_rx, [&] { return tcp.packet(8); }, 90000, 96) == bootstrap8() &&
             receive8(udp_video_rx, [&] { return datagram8(server, udp_video.rtp); }, 90000, 96) == bootstrap8() &&
             receive8(tcp_audio_rx, [&] { return tcp.packet(10); }, 48000, 97) == audio &&
             receive8(udp_audio_rx, [&] { return datagram8(server, udp_audio.rtp); }, 48000, 97) == audio,
             "AV8 concurrent TCP/UDP fanout changed video or fragmented audio");
    const auto video_report = tcp.packet(9), audio_report = tcp.packet(11);
    require8(video_report.size() >= 28 && video_report[1] == 200 && read32_8(video_report.data() + 16) == 90000 &&
             audio_report.size() >= 28 && audio_report[1] == 200 && read32_8(audio_report.data() + 16) == 48000,
             "AV8 per-track interleaved RTCP used wrong channels or clocks");
    require8(server.stats().audio_packets_sent == 6, "AV8 audio packet accounting ignored fragments/fanout");

    // Split the $ header and a payload containing fake RTSP delimiters/requests.
    // Its length exceeds max_header, proving the two framing modes stay distinct.
    std::string feedback(9000, 'x');
    feedback[0] = static_cast<char>(0x80);
    feedback[1] = static_cast<char>(201);
    feedback.replace(100, 43, "\r\n\r\nOPTIONS /live RTSP/1.0\r\nCSeq: 999\r\n\r\n");
    const char frame_header[]{'$', 9, static_cast<char>(feedback.size() >> 8), static_cast<char>(feedback.size())};
    tcp.send_bytes(std::string_view(frame_header, 1));
    tcp.no_response();
    tcp.send_bytes(std::string_view(frame_header + 1, 2));
    tcp.no_response();
    tcp.send_bytes(std::string_view(frame_header + 3, 1));
    tcp.send_bytes(std::string_view(feedback).substr(0, 100));
    tcp.no_response();
    tcp.send_bytes(std::string_view(feedback).substr(100));
    tcp.no_response();
    require8(tcp.request("OPTIONS").status == 200, "AV8 failed to resume RTSP after fragmented inbound RTCP");
    server.send(delta8, 1100000);
    server.send_audio(audio, 1100000);
    require8(receive8(tcp_video_rx, [&] { return tcp.packet(8); }, 99000, 96) == delta8 &&
             receive8(udp_video_rx, [&] { return datagram8(server, udp_video.rtp); }, 99000, 96) == delta8 &&
             receive8(tcp_audio_rx, [&] { return tcp.packet(10); }, 52800, 97) == audio &&
             receive8(udp_audio_rx, [&] { return datagram8(server, udp_audio.rtp); }, 52800, 97) == audio,
             "AV8 inbound interleaved RTCP disturbed outgoing track state");
    tcp.socket.reset();
    const auto deadline = Clock8::now() + std::chrono::seconds(2);
    while (server.stats().active_sessions != 1) {
        server.poll();
        require8(Clock8::now() < deadline, "AV8 disconnect did not release only its own session");
    }
    require8(server.stats().tcp_sessions == 0 && server.stats().udp_sessions == 1,
             "AV8 TCP disconnect corrupted UDP session accounting");
    server.send(delta8, 1200000);
    server.send_audio(audio, 1200000);
    require8(receive8(udp_video_rx, [&] { return datagram8(server, udp_video.rtp); }, 108000, 96) == delta8 &&
             receive8(udp_audio_rx, [&] { return datagram8(server, udp_audio.rtp); }, 57600, 97) == audio,
             "AV8 TCP disconnect interrupted surviving UDP audio/video");
    require8(udp.request("TEARDOWN", udp_session).status == 200 && server.stats().active_sessions == 0,
             "AV8 dual-track teardown did not release aggregate state");
}

void test_independent_track_transports8() {
    rt::RtspLiteServer server(0, 320, 240, 25, {}, true);
    server.send(parameters8, 0);
    Client8 client(server);
    Pair8 video;
    const auto setup = client.request("SETUP", video.transport(), "/live/trackID=0");
    require8(setup.status == 200, "AV8 mixed-track UDP SETUP failed");
    const auto session = session8(setup);
    require8(client.request("SETUP", session + tcp8(0, 1), "/live/trackID=1").status == 200 &&
             server.stats().active_sessions == 1 && server.stats().tcp_sessions == 1 && server.stats().udp_sessions == 1 &&
             client.request("PLAY", session).status == 200,
             "AV8 forced both tracks onto the same transport");
    const std::vector<std::uint8_t> audio{1, 2, 3};
    server.send(key8, 1000000);
    server.send_audio(audio, 1000000);
    rt::RtpH264Reassembler video_rx;
    rt::RtpAacReassembler audio_rx;
    require8(receive8(video_rx, [&] { return datagram8(server, video.rtp); }, 90000, 96) == bootstrap8() &&
             receive8(audio_rx, [&] { return client.packet(0); }, 48000, 97) == audio,
             "AV8 per-track transport selection delivered media to the wrong transport");
    require8(client.request("TEARDOWN", session).status == 200 && server.stats().tcp_sessions == 0 &&
             server.stats().udp_sessions == 0, "AV8 mixed-track teardown retained a transport");
    // An audio-only session is independent of the H264 fresh-IDR gate.
    server.take_keyframe_request();
    const auto audio_setup = client.request("SETUP", tcp8(254, 255), "/live/trackID=1");
    require8(audio_setup.status == 200 && client.request("PLAY", session8(audio_setup)).status == 200 &&
             !server.take_keyframe_request(), "AV8 audio-only PLAY incorrectly required a video track");
    server.send_audio(audio, 2000000);
    rt::RtpAacReassembler audio_only_rx;
    require8(receive8(audio_only_rx, [&] { return client.packet(254); }, 96000, 97) == audio,
             "AV8 maximum interleaved channels or audio-only playback failed");
    const auto report = client.packet(255);
    require8(report.size() >= 28 && report[1] == 200, "AV8 channel 255 lost its unsigned channel identity");
}

void test_slow_tcp_isolation8() {
    rt::RtspLiteServer server(0, 640, 480, 30);
    server.send(parameters8, 0);
    Client8 slow(server, 1024), fast(server);
    const auto slow_setup = slow.request("SETUP", tcp8(0, 1));
    const auto fast_setup = fast.request("SETUP", tcp8(4, 5));
    require8(slow_setup.status == 200 && fast_setup.status == 200 &&
             slow.request("PLAY", session8(slow_setup)).status == 200 &&
             fast.request("PLAY", session8(fast_setup)).status == 200, "AV8 slow-client fixture PLAY failed");
    std::vector<std::uint8_t> access_unit(256 * 1024, 0x5a);
    access_unit[0] = access_unit[1] = access_unit[2] = 0;
    access_unit[3] = 1;
    access_unit[4] = 0x65;
    rt::RtpH264Reassembler receiver;
    for (int frame = 0; frame < 32; ++frame) {
        const auto pts = 1000000 + std::int64_t(frame) * 40000;
        server.send(access_unit, pts);
        const auto received = receive8(receiver, [&] { return fast.packet(4); },
            90000 + static_cast<std::uint32_t>(frame) * 3600, 96);
        auto expected = frame == 0 ? parameters8 : std::vector<std::uint8_t>{};
        expected.insert(expected.end(), access_unit.begin(), access_unit.end());
        require8(received == expected, "AV8 slow peer corrupted a healthy TCP client's partial-send stream");
        access_unit[4] = 0x41;
        if (server.stats().active_sessions == 1) break;
    }
    require8(server.stats().active_sessions == 1 && server.stats().tcp_sessions == 1,
             "AV8 slow TCP client was not isolated by the bounded output queue");
    server.send(delta8, 3000000);
    require8(receive8(receiver, [&] { return fast.packet(4); }, 270000, 96) == delta8 &&
             fast.request("OPTIONS").status == 200, "AV8 slow-client eviction broke healthy control/media traffic");
}
}  // namespace

void test_av8_rtsp() {
    test_auth_and_sdp8();
    test_fanout_and_fragmented_feedback8();
    test_independent_track_transports8();
    test_slow_tcp_isolation8();
}
