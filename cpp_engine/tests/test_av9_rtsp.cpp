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

#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {
using Clock9 = std::chrono::steady_clock;
void require9(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
#ifdef _WIN32
using Socket9 = SOCKET;
using Length9 = int;
constexpr Socket9 invalid9 = INVALID_SOCKET;
void close9(Socket9 socket) { closesocket(socket); }
bool blocked9() { return WSAGetLastError() == WSAEWOULDBLOCK; }
void nonblocking9(Socket9 socket) {
    u_long enabled = 1;
    require9(ioctlsocket(socket, FIONBIO, &enabled) == 0, "AV9 fixture nonblocking failed");
}
constexpr int flags9 = 0;
#else
using Socket9 = int;
using Length9 = socklen_t;
constexpr Socket9 invalid9 = -1;
void close9(Socket9 socket) { close(socket); }
bool blocked9() { return errno == EWOULDBLOCK || errno == EAGAIN; }
void nonblocking9(Socket9 socket) {
    const auto flags = fcntl(socket, F_GETFL, 0);
    require9(flags >= 0 && fcntl(socket, F_SETFL, flags | O_NONBLOCK) == 0,
             "AV9 fixture nonblocking failed");
}
#ifdef MSG_NOSIGNAL
constexpr int flags9 = MSG_NOSIGNAL;
#else
constexpr int flags9 = 0;
#endif
#endif
struct Owned9 {
    Socket9 value = invalid9;
    Owned9() = default;
    explicit Owned9(int type) : value(::socket(AF_INET, type, type == SOCK_STREAM ? IPPROTO_TCP : IPPROTO_UDP)) {
        require9(value != invalid9, "AV9 fixture socket failed");
    }
    Owned9(const Owned9&) = delete;
    Owned9& operator=(const Owned9&) = delete;
    Owned9(Owned9&& other) noexcept : value(std::exchange(other.value, invalid9)) {}
    Owned9& operator=(Owned9&& other) noexcept {
        if (this != &other) { reset(); value = std::exchange(other.value, invalid9); }
        return *this;
    }
    ~Owned9() { reset(); }
    void reset() { if (value != invalid9) close9(std::exchange(value, invalid9)); }
    bool bind_port(std::uint16_t port = 0) const {
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = htons(port);
        return bind(value, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0;
    }
    std::uint16_t port() const {
        sockaddr_in address{};
        Length9 length = sizeof(address);
        require9(getsockname(value, reinterpret_cast<sockaddr*>(&address), &length) == 0,
                 "AV9 fixture getsockname failed");
        return ntohs(address.sin_port);
    }
};
struct Pair9 {
    Owned9 rtp, rtcp;
    std::uint16_t port = 0;
    Pair9() {
        for (int attempt = 0; attempt < 64; ++attempt) {
            Owned9 first(SOCK_DGRAM), second(SOCK_DGRAM);
            if (!first.bind_port()) continue;
            const auto candidate = first.port();
            if (candidate == 65535 || !second.bind_port(static_cast<std::uint16_t>(candidate + 1))) continue;
            nonblocking9(first.value);
            nonblocking9(second.value);
            port = candidate;
            rtp = std::move(first);
            rtcp = std::move(second);
            return;
        }
        throw std::runtime_error("AV9 fixture cannot reserve UDP pair");
    }
    std::string transport() const {
        return "Transport: RTP/AVP;unicast;client_port=" + std::to_string(port) + "-" +
            std::to_string(port + 1) + "\r\n";
    }
};
std::uint16_t be16_9(const std::uint8_t* bytes) {
    return static_cast<std::uint16_t>((unsigned(bytes[0]) << 8) | bytes[1]);
}
std::uint32_t be32_9(const std::uint8_t* bytes) {
    return (std::uint32_t(bytes[0]) << 24) | (std::uint32_t(bytes[1]) << 16) |
        (std::uint32_t(bytes[2]) << 8) | bytes[3];
}
void put16_9(std::vector<std::uint8_t>& bytes, std::size_t offset, std::uint16_t value) {
    bytes[offset] = static_cast<std::uint8_t>(value >> 8);
    bytes[offset + 1] = static_cast<std::uint8_t>(value);
}
void put32_9(std::vector<std::uint8_t>& bytes, std::size_t offset, std::uint32_t value) {
    bytes[offset] = static_cast<std::uint8_t>(value >> 24);
    bytes[offset + 1] = static_cast<std::uint8_t>(value >> 16);
    bytes[offset + 2] = static_cast<std::uint8_t>(value >> 8);
    bytes[offset + 3] = static_cast<std::uint8_t>(value);
}
std::vector<std::uint8_t> rr9(std::uint32_t ssrc) {
    std::vector<std::uint8_t> bytes(32, 0);
    bytes[0] = 0x81;
    bytes[1] = 201;
    bytes[3] = 7;
    put32_9(bytes, 4, 0x12345678);
    put32_9(bytes, 8, ssrc);
    return bytes;
}
std::vector<std::uint8_t> nack9(std::uint32_t ssrc,
    std::initializer_list<std::pair<std::uint16_t, std::uint16_t>> entries) {
    std::vector<std::uint8_t> bytes(12 + entries.size() * 4, 0);
    bytes[0] = 0x81;
    bytes[1] = 205;
    put16_9(bytes, 2, static_cast<std::uint16_t>(bytes.size() / 4 - 1));
    put32_9(bytes, 4, 0x12345678);
    put32_9(bytes, 8, ssrc);
    std::size_t offset = 12;
    for (const auto& [pid, blp] : entries) {
        put16_9(bytes, offset, pid);
        put16_9(bytes, offset + 2, blp);
        offset += 4;
    }
    return bytes;
}
void feedback9(const Owned9& socket, std::uint16_t port, const std::vector<std::uint8_t>& bytes) {
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(port);
    const auto* data = bytes.empty() ? "" : reinterpret_cast<const char*>(bytes.data());
    require9(sendto(socket.value, data, static_cast<int>(bytes.size()),
        flags9, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == static_cast<int>(bytes.size()),
        "AV9 fixture feedback send failed");
}
std::string field9(std::string_view headers, std::string_view name) {
    const auto key = "\r\n" + std::string(name) + ": ";
    const auto at = headers.find(key);
    require9(at != std::string_view::npos, "AV9 response missing expected header");
    const auto begin = at + key.size(), end = headers.find("\r\n", begin);
    return std::string(headers.substr(begin, end - begin));
}
struct Setup9 {
    std::string session;
    std::uint16_t feedback_port = 0;
    std::uint32_t ssrc = 0;
};
struct Client9 {
    rt::RtspLiteServer& server;
    Owned9 socket{SOCK_STREAM};
    std::string input;
    std::size_t offset = 0;
    int sequence = 0;
    explicit Client9(rt::RtspLiteServer& owner) : server(owner) {
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = htons(server.stats().port);
        require9(connect(socket.value, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0,
                 "AV9 fixture connect failed");
        const int enabled = 1;
        setsockopt(socket.value, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&enabled), sizeof(enabled));
        nonblocking9(socket.value);
        server.poll();
    }
    void send_bytes(std::string_view bytes) {
        const auto deadline = Clock9::now() + std::chrono::seconds(2);
        while (!bytes.empty()) {
            const auto count = ::send(socket.value, bytes.data(), static_cast<int>(bytes.size()), flags9);
            if (count > 0) bytes.remove_prefix(static_cast<std::size_t>(count));
            else require9(count < 0 && blocked9(), "AV9 fixture send failed");
            server.poll();
            require9(Clock9::now() < deadline, "AV9 fixture send timeout");
            if (count < 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    void feedback(std::uint8_t channel, const std::vector<std::uint8_t>& packet) {
        std::string bytes{'$', static_cast<char>(channel), static_cast<char>(packet.size() >> 8),
                          static_cast<char>(packet.size())};
        bytes.append(reinterpret_cast<const char*>(packet.data()), packet.size());
        send_bytes(bytes);
    }
    void read_bytes(Clock9::time_point deadline) {
        if (offset) { input.erase(0, offset); offset = 0; }
        server.poll();
        std::array<char, 65536> bytes{};
        const auto count = recv(socket.value, bytes.data(), static_cast<int>(bytes.size()), 0);
        if (count > 0) input.append(bytes.data(), static_cast<std::size_t>(count));
        else require9(count < 0 && blocked9(), "AV9 fixture disconnected during receive");
        require9(Clock9::now() < deadline, "AV9 fixture receive timeout");
        if (count < 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::size_t frame_size() const {
        if (input.size() - offset < 4 || input[offset] != '$') return 0;
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(input.data() + offset);
        const auto size = std::size_t(be16_9(bytes + 2)) + 4;
        return size <= input.size() - offset ? size : 0;
    }
    std::string request(std::string_view method, std::string_view headers = {},
                        std::string_view path = "/live") {
        const auto cseq = ++sequence;
        send_bytes(std::string(method) + " " + std::string(path) + " RTSP/1.0\r\nCSeq: " +
            std::to_string(cseq) + "\r\n" + std::string(headers) + "\r\n");
        const auto deadline = Clock9::now() + std::chrono::seconds(2);
        for (;;) {
            while (const auto size = frame_size()) offset += size;
            if (offset < input.size() && input[offset] != '$') {
                const auto end = input.find("\r\n\r\n", offset);
                if (end != std::string::npos) {
                    const auto response = input.substr(offset, end + 4 - offset);
                    const auto length = static_cast<std::size_t>(std::stoul(field9(response, "Content-Length")));
                    if (input.size() >= end + 4 + length) {
                        require9(response.starts_with("RTSP/1.0 200 ") &&
                            field9(response, "CSeq") == std::to_string(cseq), "AV9 RTSP request failed");
                        offset = end + 4 + length;
                        return response;
                    }
                }
            }
            read_bytes(deadline);
        }
    }
    Setup9 setup(const std::string& transport) {
        const auto response = request("SETUP", transport, "/live/trackID=0");
        auto session = field9(response, "Session");
        session.resize(session.find(';'));
        const auto negotiated = field9(response, "Transport");
        const auto source = negotiated.find(";ssrc=");
        require9(source != std::string::npos, "AV9 SETUP omitted media SSRC");
        Setup9 result{"Session: " + session + "\r\n", 0,
            static_cast<std::uint32_t>(std::stoul(negotiated.substr(source + 6), nullptr, 16))};
        const auto port = negotiated.find(";server_port=");
        if (port != std::string::npos)
            result.feedback_port = static_cast<std::uint16_t>(std::stoul(negotiated.substr(port + 13)) + 1);
        return result;
    }
    std::vector<std::uint8_t> packet(std::uint8_t channel = 6) {
        const auto deadline = Clock9::now() + std::chrono::seconds(2);
        for (;;) {
            while (const auto size = frame_size()) {
                const auto begin = offset;
                offset += size;
                if (static_cast<std::uint8_t>(input[begin + 1]) == channel)
                    return {input.begin() + begin + 4, input.begin() + begin + size};
            }
            read_bytes(deadline);
        }
    }
};
const std::string tcp9 = "Transport: RTP/AVP/TCP;unicast;interleaved=6-7\r\n";
const std::vector<std::uint8_t> parameters9{0, 0, 0, 1, 0x67, 0x64, 0, 0x1f, 0xac,
                                         0, 0, 0, 1, 0x68, 0xee, 0x3c, 0x80};
const std::vector<std::uint8_t> key9{0, 0, 0, 1, 0x65, 0x77, 0x44};
const std::vector<std::uint8_t> delta9{0, 0, 0, 1, 0x41, 0x55, 0x22};
std::vector<std::uint8_t> datagram9(rt::RtspLiteServer& server, const Owned9& socket) {
    const auto deadline = Clock9::now() + std::chrono::seconds(2);
    for (;;) {
        server.poll();
        std::array<std::uint8_t, 2048> bytes{};
        const auto count = recv(socket.value, reinterpret_cast<char*>(bytes.data()), static_cast<int>(bytes.size()), 0);
        if (count >= 0) return {bytes.begin(), bytes.begin() + count};
        require9(blocked9(), "AV9 fixture UDP receive failed");
        require9(Clock9::now() < deadline, "AV9 fixture UDP receive timeout");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}
void no_datagram9(const Owned9& socket) {
    std::array<char, 2048> bytes{};
    require9(recv(socket.value, bytes.data(), static_cast<int>(bytes.size()), 0) < 0 && blocked9(),
             "AV9 feedback emitted an unexpected RTP datagram");
}
template<class Next>
std::vector<std::uint8_t> bootstrap9(rt::RtspLiteServer& server, Client9& client,
                                  const Setup9& setup, Next&& next) {
    client.request("PLAY", setup.session);
    server.send(key9, 1000000);
    std::vector<std::uint8_t> last;
    for (int i = 0; i < 3; ++i) {
        last = next();
        require9(last.size() >= 13 && be32_9(last.data() + 8) == setup.ssrc,
                 "AV9 bootstrap used an unexpected RTP identity");
    }
    return last;
}

void test_udp_nack_and_cache9() {
    rt::RtspLiteServer server(0, 640, 480, 30);
    server.send(parameters9, 0);
    Client9 client(server);
    Pair9 media;
    const auto setup = client.setup(media.transport());
    bootstrap9(server, client, setup, [&] { return datagram9(server, media.rtp); });
    std::vector<std::vector<std::uint8_t>> originals;
    for (int i = 0; i < 18; ++i) {
        server.send(delta9, 1100000 + i * 1000);
        originals.push_back(datagram9(server, media.rtp));
    }
    const auto pid = be16_9(originals[1].data() + 2);
    auto compound = rr9(setup.ssrc);
    const auto nack = nack9(setup.ssrc, {{pid, 0x8005}});  // PID, PID+1, PID+3, PID+16.
    compound.insert(compound.end(), nack.begin(), nack.end());
    feedback9(media.rtcp, setup.feedback_port, compound);
    for (const auto index : {1, 2, 4, 17})
        require9(datagram9(server, media.rtp) == originals[index],
                 "AV9 UDP PID/BLP retransmission changed original RTP bytes or order");
    require9(server.stats().rtcp_nack_received == 1 && server.stats().rtp_retransmitted_packets == 4,
             "AV9 NACK packet or retransmission statistics are incorrect");
    no_datagram9(media.rtp);

    originals.clear();
    for (int i = 0; i < 129; ++i) {
        server.send(delta9, 1200000 + i * 1000);
        originals.push_back(datagram9(server, media.rtp));
    }
    const auto evicted = be16_9(originals[0].data() + 2);
    const auto oldest = be16_9(originals[1].data() + 2);
    const auto newest = be16_9(originals.back().data() + 2);
    feedback9(media.rtcp, setup.feedback_port, nack9(setup.ssrc,
        {{evicted, 0}, {oldest, 0}, {newest, 0}, {static_cast<std::uint16_t>(newest + 1), 0}}));
    require9(datagram9(server, media.rtp) == originals[1] &&
             datagram9(server, media.rtp) == originals.back(),
             "AV9 128-packet cache lost a boundary packet or replayed an evicted/future sequence");
    require9(server.stats().rtcp_nack_received == 2 && server.stats().rtp_retransmitted_packets == 6,
             "AV9 cache misses changed retransmission accounting");
    no_datagram9(media.rtp);
    client.request("TEARDOWN", setup.session);
    const auto replacement = client.setup(media.transport());
    feedback9(media.rtcp, replacement.feedback_port, nack9(replacement.ssrc, {{newest, 0}}));
    client.request("OPTIONS");
    require9(server.stats().rtp_retransmitted_packets == 6, "AV9 a replacement session inherited stale RTP bytes");
    no_datagram9(media.rtp);
}

void test_invalid_feedback9() {
    rt::RtspLiteServer server(0, 640, 480, 30);
    server.send(parameters9, 0);
    Client9 client(server);
    Pair9 media;
    Owned9 stranger(SOCK_DGRAM);
    require9(stranger.bind_port(), "AV9 fixture rogue RTCP bind failed");
    nonblocking9(stranger.value);
    const auto setup = client.setup(media.transport());
    const auto original = bootstrap9(server, client, setup, [&] { return datagram9(server, media.rtp); });
    const auto sequence = be16_9(original.data() + 2);
    const auto valid = nack9(setup.ssrc, {{sequence, 0}});
    feedback9(stranger, setup.feedback_port, valid);
    feedback9(media.rtcp, setup.feedback_port, nack9(setup.ssrc ^ 1, {{sequence, 0}}));
    for (std::size_t size = 0; size < valid.size(); ++size) {
        feedback9(media.rtcp, setup.feedback_port, {valid.begin(), valid.begin() + size});
        server.poll();
    }
    std::vector<std::vector<std::uint8_t>> invalid;
    auto bytes = valid;
    bytes[0] = 0x41;
    invalid.push_back(bytes);
    bytes = valid;
    bytes[0] = 0x82;  // Unsupported RTPFB format is not a Generic NACK.
    invalid.push_back(bytes);
    bytes = valid;
    bytes[2] = 0xff;
    invalid.push_back(bytes);
    bytes = valid;
    bytes.resize(12);
    bytes[3] = 2;  // Structurally complete RTPFB header, but no Generic NACK FCI.
    invalid.push_back(bytes);
    bytes = valid;
    bytes[0] |= 0x20;
    bytes.resize(20, 0);
    bytes[3] = 4;
    bytes.back() = 2;  // Leaves a partial FCI entry.
    invalid.push_back(bytes);
    bytes.back() = 0;
    invalid.push_back(bytes);
    bytes.back() = 17;  // Padding exceeds the available payload.
    invalid.push_back(bytes);
    bytes.back() = 4;
    const auto report = rr9(setup.ssrc);
    bytes.insert(bytes.end(), report.begin(), report.end());  // Non-final padding.
    invalid.push_back(bytes);
    bytes = valid;
    bytes.insert(bytes.end(), {0x80, 201, 0, 1});  // Valid NACK cannot hide a truncated tail.
    invalid.push_back(bytes);
    bytes = rr9(setup.ssrc);
    bytes[0] = 0x82;  // RR report count disagrees with its packet length.
    bytes.insert(bytes.end(), valid.begin(), valid.end());
    invalid.push_back(bytes);
    bytes = valid;
    bytes.resize(1500, 0);
    put16_9(bytes, 2, 374);
    bytes.insert(bytes.end(), {0x80, 201, 0, 1});  // Beyond the old 1500-byte receive buffer.
    invalid.push_back(bytes);
    for (const auto& packet : invalid) {
        feedback9(media.rtcp, setup.feedback_port, packet);
        server.poll();
    }
    client.request("OPTIONS");
    require9(server.stats().rtcp_nack_received == 0 && server.stats().rtp_retransmitted_packets == 0,
             "AV9 malformed, unsupported, wrong-peer or wrong-media feedback was acted upon");
    no_datagram9(media.rtp);
    no_datagram9(stranger);

    auto padded = valid;
    padded[0] |= 0x20;
    padded[3] = 4;
    padded.insert(padded.end(), {0, 0, 0, 4});
    feedback9(media.rtcp, setup.feedback_port, padded);
    require9(datagram9(server, media.rtp) == original && server.stats().rtcp_nack_received == 1 &&
             server.stats().rtp_retransmitted_packets == 1,
             "AV9 valid final padding or recovery after invalid feedback failed");
    no_datagram9(media.rtp);
    no_datagram9(stranger);
}

void test_tcp_wrap9() {
    rt::RtspLiteServer server(0, 640, 480, 30);
    server.send(parameters9, 0);
    Client9 client(server);
    const auto setup = client.setup(tcp9);
    const auto last = bootstrap9(server, client, setup, [&] { return client.packet(); });
    const auto next = static_cast<std::uint16_t>(be16_9(last.data() + 2) + 1);
    // Tiny independent NALs each produce one tiny RTP packet. One bounded AU
    // crosses the randomized initial sequence's wrap using under 400 KiB input.
    const std::size_t count = 65536u - unsigned(next) + 4;
    std::vector<std::uint8_t> access_unit;
    access_unit.reserve(count * 6);
    for (std::size_t i = 0; i < count; ++i) access_unit.insert(access_unit.end(), {0, 0, 0, 1, 0x41, 0x55});
    server.send(access_unit, 2000000);
    std::array<std::vector<std::uint8_t>, 3> expected;
    for (std::size_t i = 0; i < count; ++i) {
        auto packet = client.packet();
        const auto sequence = be16_9(packet.data() + 2);
        require9(sequence == static_cast<std::uint16_t>(next + i), "AV9 TCP wrap fixture lost an original packet");
        if (i + 132 >= count) {
            if (sequence == 65535) expected[0] = packet;
            if (sequence == 0) expected[1] = packet;
            if (sequence == 3) expected[2] = packet;
        }
    }
    client.feedback(7, nack9(setup.ssrc, {{65535, 0x0009}}));  // PID, wrapped PID+1 and PID+4.
    for (const auto& original : expected)
        require9(!original.empty() && client.packet() == original,
                 "AV9 TCP retransmission failed 16-bit PID/BLP wrap or changed RTP bytes");
    require9(server.stats().rtcp_nack_received == 1 && server.stats().rtp_retransmitted_packets == 3,
             "AV9 TCP retransmission statistics are incorrect");
    auto malformed = nack9(setup.ssrc, {{3, 0}});
    malformed.insert(malformed.end(), {0x80, 201, 0, 1});
    client.feedback(7, malformed);
    client.request("OPTIONS");
    require9(server.stats().rtp_retransmitted_packets == 3,
             "AV9 TCP malformed compound tail triggered a retransmission");
    server.send(delta9, 2100000);
    const auto subsequent = client.packet();
    require9(be16_9(subsequent.data() + 2) == 4, "AV9 retransmission advanced the original RTP sequence");
}

void test_timeout_and_heartbeat9() {
    rt::RtspLiteServer server(0, 640, 480, 30, {}, false, "1188", 0.2);
    server.send(parameters9, 0);
    Pair9 idle_media, invalid_media, live_media;
    Client9 idle_udp(server), idle_tcp(server), invalid_udp(server), live_udp(server), live_tcp(server), options(server);
    const auto idle_udp_setup = idle_udp.setup(idle_media.transport());
    const auto idle_tcp_setup = idle_tcp.setup(tcp9);
    const auto invalid = invalid_udp.setup(invalid_media.transport());
    const auto live = live_udp.setup(live_media.transport());
    const auto tcp = live_tcp.setup(tcp9);
    const auto control = options.setup(tcp9);
    require9(server.stats().active_sessions == 6, "AV9 timeout fixture did not create independent sessions");
    idle_udp.request("PLAY", idle_udp_setup.session);
    idle_tcp.request("PLAY", idle_tcp_setup.session);
    server.send(key9, 0);
    Owned9 stranger(SOCK_DGRAM);
    require9(stranger.bind_port(), "AV9 heartbeat stranger bind failed");
    const auto begin = Clock9::now(), deadline = begin + std::chrono::milliseconds(620);
    auto heartbeat = begin;
    while (Clock9::now() < deadline) {
        const auto now = Clock9::now();
        if (now >= heartbeat) {
            feedback9(live_media.rtcp, live.feedback_port, rr9(live.ssrc));
            live_tcp.feedback(7, rr9(tcp.ssrc));
            options.request("OPTIONS", control.session);
            // Continually sending RTP must not keep either inactive player alive.
            server.send(delta9, std::chrono::duration_cast<std::chrono::microseconds>(now - begin).count());
            if (server.stats().udp_sessions > 1) {
                feedback9(invalid_media.rtcp, invalid.feedback_port, rr9(invalid.ssrc ^ 1));
                auto malformed = rr9(invalid.ssrc);
                malformed[0] = 0x82;
                feedback9(invalid_media.rtcp, invalid.feedback_port, malformed);
                feedback9(stranger, invalid.feedback_port, rr9(invalid.ssrc));
            }
            heartbeat = now + std::chrono::milliseconds(15);
        }
        server.poll();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto live_stats = server.stats();
    require9(live_stats.active_sessions == 3 && live_stats.tcp_sessions == 2 && live_stats.udp_sessions == 1 &&
             live_stats.rtsp_sessions_reaped == 3,
             "AV9 inactivity reaping or validated UDP/TCP RR/RTSP keepalive is incorrect");
    const auto expiry = Clock9::now() + std::chrono::seconds(1);
    while (server.stats().active_sessions) {
        server.poll();
        require9(Clock9::now() < expiry, "AV9 sessions survived after their keepalive stopped");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    require9(server.stats().rtsp_sessions_reaped == 6 && server.stats().tcp_sessions == 0 &&
             server.stats().udp_sessions == 0, "AV9 timeout reaping double-counted or leaked transports");
}

void test_partial_request_timeout9() {
    rt::RtspLiteServer server(0, 640, 480, 30, {}, false, "1188", 0.12);
    Client9 client(server);
    client.setup(tcp9);
    const auto begin = Clock9::now();
    auto next_byte = begin;
    while (Clock9::now() - begin < std::chrono::milliseconds(90)) {
        if (Clock9::now() >= next_byte) {
            client.send_bytes("O");  // A slow, unfinished request must not renew the session.
            next_byte = Clock9::now() + std::chrono::milliseconds(10);
        }
        server.poll();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto deadline = begin + std::chrono::milliseconds(170);
    while (server.stats().active_sessions && Clock9::now() < deadline) {
        server.poll();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    server.poll();
    require9(server.stats().active_sessions == 0 && server.stats().rtsp_sessions_reaped == 1,
             "AV9 partial RTSP bytes incorrectly refreshed session activity");
}

void test_timeout_validation9() {
    for (const auto timeout : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::quiet_NaN()}) {
        bool rejected = false;
        try { rt::RtspLiteServer server(0, 640, 480, 30, {}, false, "1188", timeout); }
        catch (const std::invalid_argument&) { rejected = true; }
        require9(rejected, "AV9 invalid session timeout was accepted");
    }
}
}  // namespace

void test_av9_rtsp() {
    test_timeout_validation9();
    test_udp_nack_and_cache9();
    test_invalid_feedback9();
    test_tcp_wrap9();
    test_timeout_and_heartbeat9();
    test_partial_request_timeout9();
}
