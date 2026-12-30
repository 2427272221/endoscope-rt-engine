#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "rtp_udp_streamer.hpp"
#include "h264_sei_codec.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace rt {
namespace {
#ifdef _WIN32
using NativeSocket = SOCKET;
constexpr NativeSocket invalid_socket = INVALID_SOCKET;
struct SocketRuntime {
    SocketRuntime() {
        WSADATA data{};
        const int error = WSAStartup(MAKEWORD(2, 2), &data);
        if (error) throw std::runtime_error("RTP WSAStartup failed: " + std::to_string(error));
    }
    ~SocketRuntime() { WSACleanup(); }
};
int socket_error() { return WSAGetLastError(); }
bool transient_error(int error) {
    return error == WSAEWOULDBLOCK || error == WSAENOBUFS || error == WSAEINTR;
}
#else
using NativeSocket = int;
constexpr NativeSocket invalid_socket = -1;
struct SocketRuntime {};
int socket_error() { return errno; }
bool transient_error(int error) {
    return error == EWOULDBLOCK || error == EAGAIN || error == ENOBUFS || error == EINTR;
}
#endif

struct SocketOwner {
    NativeSocket value = invalid_socket;
    ~SocketOwner() {
        if (value == invalid_socket) return;
#ifdef _WIN32
        closesocket(value);
#else
        close(value);
#endif
    }
};

struct PendingSdp {
    std::filesystem::path path;
    ~PendingSdp() {
        if (path.empty()) return;
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }
};

struct Destination {
    std::string host;
    std::string port;
    int family = AF_INET;
};

Destination parse_destination(const std::string& text) {
    Destination result;
    if (!text.empty() && text.front() == '[') {
        const auto close = text.find(']');
        if (close == std::string::npos || close + 1 >= text.size() || text[close + 1] != ':')
            throw std::invalid_argument("RTP destination must be host:port or [IPv6]:port");
        result.host = text.substr(1, close - 1);
        result.port = text.substr(close + 2);
        result.family = AF_INET6;
    } else {
        const auto colon = text.find(':');
        if (colon == std::string::npos || text.find(':', colon + 1) != std::string::npos)
            throw std::invalid_argument("RTP destination must be host:port or [IPv6]:port");
        result.host = text.substr(0, colon);
        result.port = text.substr(colon + 1);
    }
    if (result.host.empty() || result.port.empty())
        throw std::invalid_argument("RTP destination requires host and port");
    for (unsigned char c : result.host)
        if (c <= 32 || c == 127 || c == '[' || c == ']' || c == '/' || c == '\\')
            throw std::invalid_argument("invalid RTP destination host");
    unsigned port = 0;
    for (unsigned char c : result.port) {
        if (c < '0' || c > '9' || port > 6553)
            throw std::invalid_argument("invalid RTP destination port");
        port = port * 10 + c - '0';
        if (port > 65535) throw std::invalid_argument("invalid RTP destination port");
    }
    if (!port) throw std::invalid_argument("RTP destination port must be nonzero");
    result.port = std::to_string(port);
    return result;
}

std::string base64(std::span<const std::uint8_t> bytes) {
    constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string result;
    result.reserve((bytes.size() + 2) / 3 * 4);
    for (std::size_t i = 0; i < bytes.size(); i += 3) {
        const bool second = i + 1 < bytes.size(), third = i + 2 < bytes.size();
        const auto bits = (std::uint32_t(bytes[i]) << 16) |
            (second ? std::uint32_t(bytes[i + 1]) << 8 : 0) |
            (third ? std::uint32_t(bytes[i + 2]) : 0);
        result.push_back(alphabet[(bits >> 18) & 63]);
        result.push_back(alphabet[(bits >> 12) & 63]);
        result.push_back(second ? alphabet[(bits >> 6) & 63] : '=');
        result.push_back(third ? alphabet[bits & 63] : '=');
    }
    return result;
}

void prepare_sdp(const std::filesystem::path& target, PendingSdp& pending) {
    if (target.empty() || target.filename().empty())
        throw std::invalid_argument("invalid RTP SDP output path");
    std::error_code error;
    const bool exists = std::filesystem::exists(target, error);
    if (error || (exists && !std::filesystem::is_regular_file(target, error)) || error)
        throw std::invalid_argument("RTP SDP output must be a regular file path");
    static std::atomic<std::uint64_t> serial{0};
#ifdef _WIN32
    const auto process = GetCurrentProcessId();
#else
    const auto process = getpid();
#endif
    for (int attempt = 0; attempt != 16; ++attempt) {
        auto candidate = target;
        candidate += ".tmp." + std::to_string(process) + "." + std::to_string(serial.fetch_add(1));
#ifdef _WIN32
        const auto handle = CreateFileW(candidate.c_str(), GENERIC_WRITE, 0, nullptr,
            CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle != INVALID_HANDLE_VALUE) {
            CloseHandle(handle);
            pending.path = std::move(candidate);
            return;
        }
        const auto code = GetLastError();
        if (code != ERROR_FILE_EXISTS && code != ERROR_ALREADY_EXISTS)
            throw std::runtime_error("cannot create RTP SDP output: " + std::to_string(code));
#else
        const int fd = open(candidate.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        if (fd >= 0) {
            close(fd);
            pending.path = std::move(candidate);
            return;
        }
        if (errno != EEXIST)
            throw std::runtime_error("cannot create RTP SDP output: " + std::to_string(errno));
#endif
    }
    throw std::runtime_error("cannot reserve unique RTP SDP output");
}
}  // namespace

struct RtpUdpStreamer::Impl {
    SocketRuntime runtime;
    SocketOwner socket;
    RtpUdpConfig config;
    RtpH264Packetizer packetizer;
    sockaddr_storage address{};
    int address_size = 0;
    std::string numeric_host;
    std::string port;
    bool ipv6 = false;
    bool ipv4_multicast = false;
    PendingSdp pending;
    std::vector<std::uint8_t> sps, pps;
    std::atomic<std::uint64_t> packets_sent{0}, bytes_sent{0}, packets_dropped{0}, send_errors{0};

    explicit Impl(RtpUdpConfig settings)
        : config(std::move(settings)), packetizer(config.packetizer) {
        if (config.packetizer.payload_type != 96 || config.packetizer.mtu > 65507)
            throw std::invalid_argument("RTP UDP requires payload type 96 and MTU <= 65507");
        const auto destination = parse_destination(config.destination);
        addrinfo hints{};
        hints.ai_family = destination.family;
        hints.ai_socktype = SOCK_DGRAM;
        hints.ai_protocol = IPPROTO_UDP;
        hints.ai_flags = AI_NUMERICSERV;
        addrinfo* raw = nullptr;
        const int error = getaddrinfo(destination.host.c_str(), destination.port.c_str(), &hints, &raw);
        if (error) throw std::invalid_argument("cannot resolve RTP destination: " + std::to_string(error));
        const std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> addresses(raw, freeaddrinfo);
        int last_error = 0;
        for (const auto* item = raw; item; item = item->ai_next) {
            if (item->ai_addrlen > sizeof(address)) continue;
            SocketOwner candidate;
            candidate.value = ::socket(item->ai_family, item->ai_socktype, item->ai_protocol);
            if (candidate.value == invalid_socket) { last_error = socket_error(); continue; }
#ifdef _WIN32
            u_long nonblocking = 1;
            if (ioctlsocket(candidate.value, FIONBIO, &nonblocking) != 0) {
#else
            const int flags = fcntl(candidate.value, F_GETFL, 0);
            if (flags < 0 || fcntl(candidate.value, F_SETFL, flags | O_NONBLOCK) < 0) {
#endif
                last_error = socket_error();
                continue;
            }
            char host[NI_MAXHOST]{};
            if (getnameinfo(item->ai_addr, static_cast<int>(item->ai_addrlen), host, sizeof(host),
                            nullptr, 0, NI_NUMERICHOST) != 0)
                throw std::runtime_error("cannot format RTP destination address");
            // RFC4566 connection addresses cannot carry an interface scope suffix.
            const std::string resolved_host(host);
            if (resolved_host == "0.0.0.0" || resolved_host == "::" ||
                resolved_host.find('%') != std::string::npos)
                throw std::invalid_argument("RTP destination must be a concrete unscoped address");
            std::copy_n(reinterpret_cast<const std::uint8_t*>(item->ai_addr), item->ai_addrlen,
                reinterpret_cast<std::uint8_t*>(&address));
            address_size = static_cast<int>(item->ai_addrlen);
            ipv6 = item->ai_family == AF_INET6;
            if (!ipv6) {
                const auto* v4 = reinterpret_cast<const sockaddr_in*>(item->ai_addr);
                ipv4_multicast = (ntohl(v4->sin_addr.s_addr) & 0xf0000000u) == 0xe0000000u;
            }
            numeric_host = resolved_host;
            socket.value = std::exchange(candidate.value, invalid_socket);
            break;
        }
        if (socket.value == invalid_socket)
            throw std::runtime_error("cannot open nonblocking RTP UDP socket: " + std::to_string(last_error));
        port = destination.port;
        if (config.sdp_path.find('\0') != std::string::npos)
            throw std::invalid_argument("invalid NUL in RTP SDP output path");
        if (!config.sdp_path.empty()) prepare_sdp(std::filesystem::path(config.sdp_path), pending);
    }

    void observe_parameter_sets(std::span<const std::uint8_t> annexb) {
        if (pending.path.empty()) return;
        for (const auto nal : split_h264_annexb(annexb)) {
            const auto type = nal.front() & 31;
            if (type == 7) {
                if (nal.size() < 4) throw std::invalid_argument("RTP SDP requires complete SPS profile bytes");
                sps.assign(nal.begin(), nal.end());
            } else if (type == 8) {
                pps.assign(nal.begin(), nal.end());
            }
        }
        if (sps.empty() || pps.empty()) return;
        std::ostringstream text;
        const auto family = ipv6 ? "IP6" : "IP4";
        text << "v=0\r\no=- " << config.packetizer.ssrc << " 1 IN " << family
             << (ipv6 ? " ::1" : " 127.0.0.1")
             << "\r\ns=Endoscope RTP\r\nc=IN " << family << ' ' << numeric_host
             << (ipv4_multicast ? "/1" : "")
             << "\r\nt=0 0\r\nm=video " << port << " RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\n"
             << "a=fmtp:96 packetization-mode=1;profile-level-id="
             << std::hex << std::setfill('0') << std::setw(2) << unsigned(sps[1])
             << std::setw(2) << unsigned(sps[2]) << std::setw(2) << unsigned(sps[3])
             << ";sprop-parameter-sets=" << base64(sps) << ',' << base64(pps) << "\r\na=sendonly\r\n";
        {
            std::ofstream output(pending.path, std::ios::binary | std::ios::trunc);
            output.exceptions(std::ios::failbit | std::ios::badbit);
            output << text.str();
            output.close();
        }
#ifdef _WIN32
        if (!MoveFileExW(pending.path.c_str(), std::filesystem::path(config.sdp_path).c_str(),
                         MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            throw std::runtime_error("cannot publish RTP SDP output: " + std::to_string(GetLastError()));
#else
        std::filesystem::rename(pending.path, std::filesystem::path(config.sdp_path));
#endif
        pending.path.clear();
    }
};

RtpUdpStreamer::RtpUdpStreamer(RtpUdpConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}
RtpUdpStreamer::~RtpUdpStreamer() = default;

void RtpUdpStreamer::send(std::span<const std::uint8_t> annexb, std::int64_t pts_us) {
    // Splitting the conversion keeps even INT64_MAX source PTS multiplication in range.
    const auto timestamp = static_cast<std::uint32_t>(
        (pts_us / 1000000) * 90000 + (pts_us % 1000000) * 9 / 100);
    auto packets = impl_->packetizer.packetize(annexb, timestamp);
    impl_->observe_parameter_sets(annexb);
    for (const auto& packet : packets) {
        const auto sent = sendto(impl_->socket.value,
            reinterpret_cast<const char*>(packet.data()), static_cast<int>(packet.size()), 0,
            reinterpret_cast<const sockaddr*>(&impl_->address), impl_->address_size);
        if (sent >= 0 && static_cast<std::size_t>(sent) == packet.size()) {
            impl_->packets_sent.fetch_add(1, std::memory_order_relaxed);
            impl_->bytes_sent.fetch_add(packet.size(), std::memory_order_relaxed);
        } else {
            const int error = sent < 0 ? socket_error() : 0;
            impl_->packets_dropped.fetch_add(1, std::memory_order_relaxed);
            if (sent >= 0 || !transient_error(error))
                impl_->send_errors.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

RtpUdpStats RtpUdpStreamer::stats() const noexcept {
    return {impl_->packets_sent.load(std::memory_order_relaxed),
        impl_->bytes_sent.load(std::memory_order_relaxed),
        impl_->packets_dropped.load(std::memory_order_relaxed),
        impl_->send_errors.load(std::memory_order_relaxed)};
}

}  // namespace rt
