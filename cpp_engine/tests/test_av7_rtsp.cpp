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
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "rtsp_server.hpp"
#include "h264_sei_codec.hpp"
#include "rtp_h264_packetizer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {
void require_rtsp(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
#ifdef _WIN32
using Handle = SOCKET;
using AddressSize = int;
constexpr Handle invalid = INVALID_SOCKET;
void close_handle(Handle socket) { closesocket(socket); }
bool pending_io() { return WSAGetLastError() == WSAEWOULDBLOCK; }
void set_nonblocking(Handle socket) {
    u_long enabled = 1;
    require_rtsp(ioctlsocket(socket, FIONBIO, &enabled) == 0, "RTSP fixture nonblocking failed");
}
#else
using Handle = int;
using AddressSize = socklen_t;
constexpr Handle invalid = -1;
void close_handle(Handle socket) { close(socket); }
bool pending_io() { return errno == EWOULDBLOCK || errno == EAGAIN; }
void set_nonblocking(Handle socket) {
    const auto flags = fcntl(socket, F_GETFL, 0);
    require_rtsp(flags >= 0 && fcntl(socket, F_SETFL, flags | O_NONBLOCK) == 0,
                 "RTSP fixture nonblocking failed");
}
#endif
using Steady = std::chrono::steady_clock;
struct TestSocket {
    Handle value = invalid;
    TestSocket() = default;
    explicit TestSocket(int type) : value(::socket(AF_INET, type, type == SOCK_STREAM ? IPPROTO_TCP : IPPROTO_UDP)) {
        require_rtsp(value != invalid, "RTSP fixture socket creation failed");
    }
    ~TestSocket() { reset(); }
    TestSocket(const TestSocket&) = delete;
    TestSocket& operator=(const TestSocket&) = delete;
    TestSocket(TestSocket&& other) noexcept : value(std::exchange(other.value, invalid)) {}
    TestSocket& operator=(TestSocket&& other) noexcept {
        if (this != &other) { reset(); value = std::exchange(other.value, invalid); }
        return *this;
    }
    void reset() {
        if (value != invalid) close_handle(std::exchange(value, invalid));
    }
    bool bind_port(std::uint16_t port = 0) const {
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = htons(port);
        return bind(value, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0;
    }
    std::uint16_t port() const {
        sockaddr_in address{};
        AddressSize size = sizeof(address);
        require_rtsp(getsockname(value, reinterpret_cast<sockaddr*>(&address), &size) == 0,
                     "RTSP fixture getsockname failed");
        return ntohs(address.sin_port);
    }
};
struct PortPair {
    TestSocket rtp, rtcp;
    std::uint16_t port = 0;
    PortPair() {
        for (int attempt = 0; attempt < 64; ++attempt) {
            TestSocket first(SOCK_DGRAM), second(SOCK_DGRAM);
            if (!first.bind_port()) continue;
            const auto candidate = first.port();
            if (candidate == 65535 || !second.bind_port(static_cast<std::uint16_t>(candidate + 1))) continue;
            set_nonblocking(first.value);
            set_nonblocking(second.value);
            port = candidate;
            rtp = std::move(first);
            rtcp = std::move(second);
            return;
        }
        throw std::runtime_error("RTSP fixture cannot reserve UDP port pair");
    }
    std::string transport() const {
        return "Transport: RTP/AVP;unicast;client_port=" + std::to_string(port) + "-" +
            std::to_string(port + 1) + "\r\n";
    }
};
std::string header_value(std::string_view headers, std::string_view name) {
    const std::string key = "\r\n" + std::string(name) + ": ";
    const auto at = headers.find(key);
    require_rtsp(at != std::string_view::npos, "RTSP response is missing an expected header");
    const auto begin = at + key.size(), end = headers.find("\r\n", begin);
    return std::string(headers.substr(begin, end - begin));
}
struct Response {
    int status = 0;
    std::string headers, body;
};
struct Client {
    rt::RtspLiteServer& server;
    TestSocket socket{SOCK_STREAM};
    std::string input;
    explicit Client(rt::RtspLiteServer& owner) : server(owner) {
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = htons(server.stats().port);
        require_rtsp(connect(socket.value, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0,
                     "RTSP fixture TCP connect failed");
        const int enabled = 1;
        setsockopt(socket.value, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&enabled), sizeof(enabled));
        set_nonblocking(socket.value);
        server.poll();
    }
    void send_text(std::string_view text) {
        const auto deadline = Steady::now() + std::chrono::seconds(1);
        while (!text.empty()) {
            server.poll();
            const auto sent = ::send(socket.value, text.data(), static_cast<int>(text.size()), 0);
            if (sent > 0) text.remove_prefix(static_cast<std::size_t>(sent));
            else require_rtsp(sent < 0 && pending_io(), "RTSP fixture TCP send failed");
            require_rtsp(Steady::now() < deadline, "RTSP fixture TCP send timed out");
            if (sent < 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        server.poll();
    }
    Response receive() {
        const auto deadline = Steady::now() + std::chrono::seconds(1);
        for (;;) {
            server.poll();
            const auto end = input.find("\r\n\r\n");
            if (end != std::string::npos) {
                const auto headers = input.substr(0, end + 4);
                const auto length = static_cast<std::size_t>(std::stoul(header_value(headers, "Content-Length")));
                if (input.size() >= end + 4 + length) {
                    require_rtsp(input.starts_with("RTSP/1.0 "), "RTSP response uses wrong protocol version");
                    Response result{std::stoi(input.substr(9, 3)), headers, input.substr(end + 4, length)};
                    input.erase(0, end + 4 + length);
                    return result;
                }
            }
            std::array<char, 4096> buffer{};
            const auto count = recv(socket.value, buffer.data(), static_cast<int>(buffer.size()), 0);
            if (count > 0) input.append(buffer.data(), static_cast<std::size_t>(count));
            else require_rtsp(count < 0 && pending_io(), "RTSP connection closed before complete response");
            require_rtsp(Steady::now() < deadline, "RTSP response timed out");
            if (count < 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    Response request(std::string_view method, int sequence, std::string_view headers = {},
                     std::string_view path = "/live") {
        send_text(std::string(method) + " " + std::string(path) + " RTSP/1.0\r\nCSeq: " +
            std::to_string(sequence) + "\r\n" + std::string(headers) + "\r\n");
        auto result = receive();
        require_rtsp(header_value(result.headers, "CSeq") == std::to_string(sequence),
                     "RTSP CSeq did not match request");
        return result;
    }
    void expect_no_response() {
        server.poll();
        char byte{};
        const auto count = recv(socket.value, &byte, 1, 0);
        require_rtsp(input.empty() && count < 0 && pending_io(),
                     "RTSP responded before the entire request/body was framed");
    }
    void expect_closed() {
        const auto deadline = Steady::now() + std::chrono::seconds(1);
        for (;;) {
            server.poll();
            char byte{};
            const auto count = recv(socket.value, &byte, 1, 0);
            if (count == 0) {
                require_rtsp(input.empty(), "RTSP processed a request following a malformed frame");
                return;
            }
            require_rtsp(count < 0 && pending_io(), "RTSP emitted unexpected bytes instead of closing");
            require_rtsp(Steady::now() < deadline, "RTSP failed to close a malformed connection");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
};
std::string session_header(const Response& response) {
    auto session = header_value(response.headers, "Session");
    session.erase(session.find(';'));
    require_rtsp(!session.empty(), "RTSP SETUP returned empty session");
    return "Session: " + session + "\r\n";
}
std::uint16_t server_rtp_port(const Response& response) {
    const auto value = header_value(response.headers, "Transport");
    const auto at = value.find("server_port=");
    require_rtsp(at != std::string::npos, "RTSP SETUP omitted server UDP ports");
    const auto first = at + 12, dash = value.find('-', first), end = value.find(';', dash);
    const auto rtp = std::stoul(value.substr(first, dash - first));
    const auto rtcp = std::stoul(value.substr(dash + 1, end - dash - 1));
    require_rtsp(rtp > 0 && rtp < 65535 && !(rtp & 1) && rtcp == rtp + 1,
                 "RTSP SETUP did not reserve an even adjacent RTP/RTCP pair");
    return static_cast<std::uint16_t>(rtp);
}
std::vector<std::uint8_t> datagram(rt::RtspLiteServer& server, const TestSocket& socket,
                                   std::uint16_t expected_source_port) {
    const auto deadline = Steady::now() + std::chrono::seconds(1);
    for (;;) {
        server.poll();
        std::array<std::uint8_t, 2048> bytes{};
        sockaddr_in source{};
        AddressSize size = sizeof(source);
        const auto count = recvfrom(socket.value, reinterpret_cast<char*>(bytes.data()),
            static_cast<int>(bytes.size()), 0, reinterpret_cast<sockaddr*>(&source), &size);
        if (count >= 0) {
            require_rtsp(source.sin_addr.s_addr == htonl(INADDR_LOOPBACK) &&
                         ntohs(source.sin_port) == expected_source_port,
                         "RTSP media did not originate from the negotiated server port");
            return {bytes.begin(), bytes.begin() + count};
        }
        require_rtsp(pending_io(), "RTSP fixture UDP receive failed");
        require_rtsp(Steady::now() < deadline, "RTSP UDP media timed out");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}
void no_datagram(const TestSocket& socket) {
    fd_set ready;
    FD_ZERO(&ready);
    FD_SET(socket.value, &ready);
    timeval timeout{};
    timeout.tv_usec = 10000;
    require_rtsp(select(static_cast<int>(socket.value + 1), &ready, nullptr, nullptr, &timeout) == 0,
                 "RTSP sent media while stopped or before the requested fresh IDR");
}
std::uint32_t read32(const std::uint8_t* bytes) {
    return (std::uint32_t(bytes[0]) << 24) | (std::uint32_t(bytes[1]) << 16) |
        (std::uint32_t(bytes[2]) << 8) | bytes[3];
}
void append_nal(std::vector<std::uint8_t>& au, std::span<const std::uint8_t> nal) {
    au.insert(au.end(), {0, 0, 0, 1});
    au.insert(au.end(), nal.begin(), nal.end());
}
const std::vector<std::uint8_t> sps{0x67, 0x64, 0, 0x1f, 0xac, 0xd9};
const std::vector<std::uint8_t> pps{0x68, 0xee, 0x3c, 0x80};
std::vector<std::uint8_t> parameter_sets() {
    std::vector<std::uint8_t> au;
    append_nal(au, sps);
    append_nal(au, pps);
    return au;
}
std::vector<std::uint8_t> delta_au() {
    return {0, 0, 0, 1, 0x41, 0x9a, 0x23};
}
std::vector<std::uint8_t> idr_au() {
    const auto sei = rt::H264SeiCodec::encode("{\"frame_id\":77,\"diagnostic\":true}");
    std::vector<std::uint8_t> au;
    for (const auto nal : rt::split_h264_annexb(sei)) append_nal(au, nal);
    std::vector<std::uint8_t> idr(3600, 0x5a);
    idr[0] = 0x65;
    append_nal(au, idr);
    return au;
}
struct ReceivedAu {
    std::vector<std::uint8_t> bytes;
    std::uint32_t ssrc = 0, packets = 0, octets = 0;
};
ReceivedAu receive_au(rt::RtspLiteServer& server, const PortPair& pair, std::uint16_t source,
                       std::uint32_t timestamp, rt::RtpH264Reassembler& receiver) {
    ReceivedAu result;
    for (int count = 0; count < 32; ++count) {
        const auto packet = datagram(server, pair.rtp, source);
        require_rtsp(packet.size() >= 13 && packet.size() <= 1200 && packet[0] == 0x80 &&
                     (packet[1] & 127) == 96 && read32(packet.data() + 4) == timestamp,
                     "RTSP RTP header/MTU/timestamp does not match negotiated H264 stream");
        const auto ssrc = read32(packet.data() + 8);
        if (result.packets) require_rtsp(result.ssrc == ssrc, "RTSP changed SSRC within an AU");
        result.ssrc = ssrc;
        ++result.packets;
        result.octets += static_cast<std::uint32_t>(packet.size() - 12);
        if (receiver.push(packet, result.bytes)) return result;
    }
    throw std::runtime_error("RTSP RTP access unit never completed");
}
void expect_ports_released(std::uint16_t port) {
    TestSocket first(SOCK_DGRAM), second(SOCK_DGRAM);
    require_rtsp(first.bind_port(port) && second.bind_port(static_cast<std::uint16_t>(port + 1)),
                 "RTSP leaked a negotiated UDP socket after session end");
}

void test_protocol_and_media() {
    rt::RtspLiteServer server(0, 1280, 720, 29.97);
    require_rtsp(server.stats().port != 0, "RTSP ephemeral listener was not published");
    Client client(server);
    require_rtsp(client.request("DESCRIBE", 1).status == 503,
                 "RTSP DESCRIBE advertised fabricated SPS/PPS before encoder output");
    server.send(parameter_sets(), 0);
    const auto options = client.request("OPTIONS", 2, {}, "*");
    require_rtsp(options.status == 200 && header_value(options.headers, "Public").find("TEARDOWN") != std::string::npos,
                 "RTSP OPTIONS omitted supported methods");
    const auto description = client.request("DESCRIBE", 3);
    const auto base = header_value(description.headers, "Content-Base");
    require_rtsp(description.status == 200 && header_value(description.headers, "Content-Type") == "application/sdp" &&
                 base == "rtsp://127.0.0.1:" + std::to_string(server.stats().port) + "/live/" &&
                 description.body.find("a=control:trackID=0\r\n") != std::string::npos &&
                 description.body.find("profile-level-id=64001f;sprop-parameter-sets=Z2QAH6zZ,aO48gA==") != std::string::npos &&
                 description.body.find("a=framesize:96 1280-720\r\n") != std::string::npos &&
                 description.body.find("a=framerate:29.97\r\n") != std::string::npos,
                 "RTSP SDP lacks dynamic codec parameters or absolute usable track base");
    PortPair pair;
    const auto setup = client.request("SETUP", 4, pair.transport(), base + "trackID=0");
    require_rtsp(setup.status == 200 && server.stats().active_sessions == 1,
                 "RTSP SETUP did not establish a session");
    const auto session = session_header(setup);
    const auto source_port = server_rtp_port(setup);
    server.send(delta_au(), 500000);
    no_datagram(pair.rtp);
    require_rtsp(client.request("PLAY", 5, session).status == 200 && server.take_keyframe_request() &&
                 !server.take_keyframe_request(), "RTSP PLAY did not request exactly one fresh encoder keyframe");
    server.send(delta_au(), 900000);
    no_datagram(pair.rtp);
    const auto key = idr_au();
    server.send(key, 1000000);
    rt::RtpH264Reassembler receiver;
    const auto first = receive_au(server, pair, source_port, 90000, receiver);
    auto expected = parameter_sets();
    expected.insert(expected.end(), key.begin(), key.end());
    require_rtsp(first.bytes == expected && rt::extract_sei_from_annexb(first.bytes) ==
                 std::vector<std::string>{"{\"frame_id\":77,\"diagnostic\":true}"},
                 "RTSP first PLAY AU lacks SPS/PPS/IDR or altered embedded SEI");
    const auto report = datagram(server, pair.rtcp, static_cast<std::uint16_t>(source_port + 1));
    require_rtsp(report.size() > 36 && report[0] == 0x80 && report[1] == 200 && report[3] == 6 &&
                 read32(report.data() + 4) == first.ssrc && read32(report.data() + 16) == 90000 &&
                 read32(report.data() + 20) == first.packets && read32(report.data() + 24) == first.octets &&
                 report[28] == 0x81 && report[29] == 202,
                 "RTSP negotiated RTCP port did not deliver matching SR+SDES sender statistics");
    server.send(delta_au(), 1033333);
    const auto delta = receive_au(server, pair, source_port, 92999, receiver);
    require_rtsp(delta.bytes == delta_au() && delta.ssrc == first.ssrc &&
                 server.stats().packets_sent == first.packets + delta.packets,
                 "RTSP continuing RTP lost ordered timestamps, SSRC or packet accounting");
    const std::vector<std::uint8_t> replacement_sps{0x67, 0x42, 0, 0x1e, 0xab};
    std::vector<std::uint8_t> changed;
    append_nal(changed, replacement_sps);
    server.send(changed, 1100000);
    const auto parameters = receive_au(server, pair, source_port, 99000, receiver);
    require_rtsp(parameters.bytes == changed, "RTSP did not transmit a live parameter-set update");
    const auto updated = client.request("DESCRIBE", 6);
    require_rtsp(updated.body.find("profile-level-id=42001e;sprop-parameter-sets=Z0IAHqs=,aO48gA==") != std::string::npos,
                 "RTSP SDP did not update after changed encoder SPS");
    require_rtsp(client.request("TEARDOWN", 7, session).status == 200 && server.stats().active_sessions == 0,
                 "RTSP TEARDOWN did not release session");
    expect_ports_released(source_port);
    server.send(key, 1200000);
    no_datagram(pair.rtp);
    require_rtsp(client.request("OPTIONS", 8).status == 200,
                 "RTSP TEARDOWN unnecessarily broke the persistent TCP connection");
}

void test_transport_and_state_errors() {
    rt::RtspLiteServer server(0, 640, 480, 30);
    Client client(server);
    PortPair pair;
    int sequence = 1;
    const std::vector<std::string> transports{
        "RTP/AVP/TCP;unicast;interleaved=0-256", "RTP/AVP;multicast;client_port=5000-5001",
        "RTP/AVP;unicast", "RTP/AVP;unicast;client_port=5000-5002",
        "RTP/AVP;unicast;client_port=0-1", "RTP/AVP;unicast;client_port=65535-65536",
        "RTP/AVP;unicast;client_port=-1-0", "RTP/AVP;unicast;client_port=+5000-5001",
        "RTP/AVP;unicast;client_port=5000-5001;destination=127.0.0.2",
        "RTP/AVP;unicast;client_port=5000-5001;client_port=6000-6001",
        "RTP/AVP;unicast;client_port=5000-5001;mode=RECORD",
        "RTP/AVP;unicast;client_port=5000-5001,RTP/AVP/TCP;interleaved=0-1"};
    require_rtsp(client.request("SETUP", sequence++).status == 461,
                 "RTSP accepted missing Transport header");
    for (const auto& transport : transports)
        require_rtsp(client.request("SETUP", sequence++, "Transport: " + transport + "\r\n").status == 461 &&
                     server.stats().active_sessions == 0, "RTSP accepted unsafe or malformed UDP transport");
    require_rtsp(client.request("PLAY", sequence++).status == 454 &&
                 client.request("TEARDOWN", sequence++, "Session: absent\r\n").status == 454,
                 "RTSP accepted PLAY/TEARDOWN without an established matching session");
    require_rtsp(client.request("ANNOUNCE", sequence++).status == 405 &&
                 client.request("OPTIONS", sequence++, {}, "/missing").status == 404,
                 "RTSP did not distinguish unknown method from unknown resource");
    const auto setup = client.request("SETUP", sequence++, pair.transport());
    require_rtsp(setup.status == 200, "RTSP rejected valid UDP transport after errors");
    const auto session = session_header(setup);
    require_rtsp(client.request("PLAY", sequence++, "Session: wrong\r\n").status == 454 &&
                 client.request("PLAY", sequence++).status == 454 &&
                 client.request("SETUP", sequence++, pair.transport() + session).status == 455 &&
                 client.request("PLAY", sequence++, session + "Range: npt=10-\r\n").status == 457,
                 "RTSP session/state/range failures did not leave SETUP state intact");
    require_rtsp(client.request("PLAY", sequence++, session + "Range: npt=now-\r\n").status == 200 &&
                 client.request("PLAY", sequence++, session).status == 455 &&
                 client.request("TEARDOWN", sequence++, "Session: wrong\r\n").status == 454 &&
                 server.stats().active_sessions == 1,
                 "RTSP allowed invalid PLAY state or foreign-session teardown");
    require_rtsp(client.request("TEARDOWN", sequence++, session).status == 200 &&
                 client.request("TEARDOWN", sequence++, session).status == 454,
                 "RTSP reused an expired session identifier");
    const auto next = client.request("SETUP", sequence++, pair.transport());
    require_rtsp(next.status == 200 && session_header(next) != session,
                 "RTSP failed to create a new distinct session on a reused connection");
}

void test_request_framing() {
    rt::RtspLiteServer server(0, 320, 240, 25);
    Client client(server);
    client.send_text("OPTI");
    client.expect_no_response();
    client.send_text("ONS /live RTSP/1.0\r\ncSeQ: 41\r\ncontent-length: 4\r\n\r\nPI");
    client.expect_no_response();
    client.send_text("NGOPTIONS /live RTSP/1.0\r\nCSeq: 42\r\n\r\n");
    const auto first = client.receive(), second = client.receive();
    require_rtsp(first.status == 200 && second.status == 200 && header_value(first.headers, "CSeq") == "41" &&
                 header_value(second.headers, "CSeq") == "42", "RTSP lost fragmented body or pipelined request framing");
    std::string pipeline;
    for (int sequence = 50; sequence < 70; ++sequence)
        pipeline += "OPTIONS /live RTSP/1.0\r\nCSeq: " + std::to_string(sequence) + "\r\n\r\n";
    client.send_text(pipeline);
    for (int sequence = 50; sequence < 70; ++sequence) {
        const auto response = client.receive();
        require_rtsp(response.status == 200 && header_value(response.headers, "CSeq") == std::to_string(sequence),
                     "RTSP bounded poll parser lost or reordered a longer pipeline");
    }
    const std::vector<std::pair<std::string, int>> malformed{
        {"OPTIONS /live RTSP/1.0\r\n\r\n", 400},
        {"OPTIONS /live RTSP/1.0\r\nCSeq: 1\r\nCSeq: 2\r\n\r\n", 400},
        {"OPTIONS /live RTSP/1.0\r\nCSeq: -1\r\n\r\n", 400},
        {"OPTIONS /live RTSP/1.0\r\nCSeq: 1\r\nContent-Length: 1\r\nContent-Length: 1\r\n\r\nx", 400},
        {"OPTIONS /live RTSP/1.0\r\nCSeq: 1\r\nContent-Length: +1\r\n\r\nx", 400},
        {"OPTIONS /live RTSP/1.0\r\nCSeq: 1\r\nContent-Length: 16385\r\n\r\n", 413},
        {"OPTIONS /live RTSP/1.0\r\nCSeq: 1\r\nContent-Length: 4294967296\r\n\r\n", 400},
        {"OPTIONS /live RTSP/1.0\r\nCSeq: 1\r\nTransfer-Encoding: chunked\r\n\r\n", 400},
        {"OPTIONS /live RTSP/1.0\r\nCSeq: 1\r\nBrokenHeader\r\n\r\n", 400},
        {"OPTIONS /live RTSP/1.0\r\nCSeq: 1\r\n Session: folded\r\n\r\n", 400},
        {"OPTIONS /live RTSP/2.0\r\nCSeq: 1\r\n\r\n", 505},
        {"OPTIONS /live RTSP/1.0\r\nCSeq: 1\r\nX-Long: " + std::string(8200, 'a') + "\r\n\r\n", 400}};
    for (const auto& [request, status] : malformed) {
        Client invalid_client(server);
        invalid_client.send_text(request + "OPTIONS /live RTSP/1.0\r\nCSeq: 999\r\n\r\n");
        require_rtsp(invalid_client.receive().status == status, "RTSP accepted ambiguous/oversized request framing");
        invalid_client.expect_closed();
    }
    require_rtsp(client.request("OPTIONS", 100).status == 200,
                 "RTSP malformed peer disrupted a separate healthy connection");
}

void test_independent_players_and_disconnect() {
    rt::RtspLiteServer server(0, 640, 360, 30);
    server.send(parameter_sets(), 0);
    Client first(server), second(server);
    PortPair first_ports, second_ports;
    const auto setup1 = first.request("SETUP", 1, first_ports.transport());
    const auto session1 = session_header(setup1);
    const auto source1 = server_rtp_port(setup1);
    require_rtsp(first.request("PLAY", 2, session1).status == 200, "RTSP first simultaneous player failed");
    server.take_keyframe_request();
    const auto key = idr_au();
    server.send(key, 1000000);
    rt::RtpH264Reassembler receiver1, receiver2;
    receive_au(server, first_ports, source1, 90000, receiver1);
    datagram(server, first_ports.rtcp, static_cast<std::uint16_t>(source1 + 1));
    const auto setup2 = second.request("SETUP", 1, second_ports.transport());
    const auto session2 = session_header(setup2);
    const auto source2 = server_rtp_port(setup2);
    require_rtsp(source1 != source2 && server.stats().active_sessions == 2 &&
                 second.request("PLAY", 2, session1).status == 454 &&
                 second.request("PLAY", 3, session2).status == 200 && server.take_keyframe_request(),
                 "RTSP sessions shared ports/state or accepted a different connection's session");
    server.send(delta_au(), 1100000);
    require_rtsp(receive_au(server, first_ports, source1, 99000, receiver1).bytes == delta_au(),
                 "RTSP new player interrupted an existing player's stream");
    no_datagram(second_ports.rtp);
    server.send(key, 1200000);
    require_rtsp(receive_au(server, first_ports, source1, 108000, receiver1).bytes == key,
                 "RTSP active player lost its ordered stream while another joined");
    auto expected = parameter_sets();
    expected.insert(expected.end(), key.begin(), key.end());
    require_rtsp(receive_au(server, second_ports, source2, 108000, receiver2).bytes == expected,
                 "RTSP late player replayed an old timestamp or missed initial parameter sets");
    datagram(server, second_ports.rtcp, static_cast<std::uint16_t>(source2 + 1));
    first.socket.reset();
    const auto deadline = Steady::now() + std::chrono::seconds(1);
    while (server.stats().active_sessions != 1) {
        server.poll();
        require_rtsp(Steady::now() < deadline, "RTSP disconnect did not remove its session");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    expect_ports_released(source1);
    const auto before = server.stats().packets_sent;
    server.send(delta_au(), 1300000);
    const auto survivor = receive_au(server, second_ports, source2, 117000, receiver2);
    require_rtsp(server.stats().packets_sent == before + survivor.packets,
                 "RTSP continued sending to a disconnected session");
    std::atomic<bool> running{true}, invalid_stats{false};
    const auto published = server.stats().port;
    std::thread health_reader([&] {
        while (running.load(std::memory_order_relaxed)) {
            const auto stats = server.stats();
            if ((stats.port != published && stats.port != 0) || stats.active_sessions < 0 || stats.active_sessions > 1 ||
                stats.packets_sent < before) invalid_stats.store(true, std::memory_order_relaxed);
        }
    });
    server.close();
    running.store(false, std::memory_order_relaxed);
    health_reader.join();
    require_rtsp(!invalid_stats.load() && server.stats().port == 0 && server.stats().active_sessions == 0 &&
                 server.stats().packets_sent == before + survivor.packets,
                 "RTSP shutdown did not retain race-free final health counters");
    second.expect_closed();
    expect_ports_released(source2);
    server.close();
    server.poll();
    server.send(key, 1400000);
    no_datagram(second_ports.rtp);
    require_rtsp(!server.take_keyframe_request() && server.stats().port == 0 &&
                 server.stats().packets_sent == before + survivor.packets,
                 "RTSP closed server accepted media or retained a stale keyframe request");
}
}  // namespace

void test_av7_rtsp() {
    test_protocol_and_media();
    test_transport_and_state_errors();
    test_request_framing();
    test_independent_players_and_disconnect();
}
