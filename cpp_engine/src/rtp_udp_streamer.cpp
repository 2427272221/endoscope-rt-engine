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
#include "rtp_fec.hpp"
#include "h264_sei_codec.hpp"
#include "srtp_cipher.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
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
    ~SocketOwner() { reset(); }
    void reset() noexcept {
        if (value == invalid_socket) return;
#ifdef _WIN32
        closesocket(value);
#else
        close(value);
#endif
        value = invalid_socket;
    }
};

bool make_nonblocking(NativeSocket socket) {
#ifdef _WIN32
    u_long enabled = 1;
    return ioctlsocket(socket, FIONBIO, &enabled) == 0;
#else
    const int flags = fcntl(socket, F_GETFL, 0);
    return flags >= 0 && fcntl(socket, F_SETFL, flags | O_NONBLOCK) == 0;
#endif
}

std::uint32_t read_be32(const std::uint8_t* data) noexcept {
    return (std::uint32_t(data[0]) << 24) | (std::uint32_t(data[1]) << 16) |
        (std::uint32_t(data[2]) << 8) | data[3];
}
void append_be32(std::vector<std::uint8_t>& bytes, std::uint32_t value) {
    bytes.push_back(static_cast<std::uint8_t>(value >> 24));
    bytes.push_back(static_cast<std::uint8_t>(value >> 16));
    bytes.push_back(static_cast<std::uint8_t>(value >> 8));
    bytes.push_back(static_cast<std::uint8_t>(value));
}

bool valid_sdes(std::span<const std::uint8_t> packet, unsigned chunks) noexcept {
    std::size_t offset = 4;
    for (unsigned chunk = 0; chunk < chunks; ++chunk) {
        if (packet.size() - offset < 4) return false;
        offset += 4;  // Chunk SSRC/CSRC.
        bool ended = false;
        while (offset < packet.size()) {
            const auto type = packet[offset++];
            if (type == 0) { ended = true; break; }
            if (offset == packet.size()) return false;
            const auto length = packet[offset++];
            if (length > packet.size() - offset || (type == 1 && length == 0)) return false;
            offset += length;
        }
        if (!ended) return false;
        while (offset % 4) {
            if (offset == packet.size() || packet[offset++] != 0) return false;
        }
    }
    return offset == packet.size();
}

bool same_endpoint(const sockaddr_storage& first, const sockaddr_storage& second) noexcept {
    if (first.ss_family != second.ss_family) return false;
    if (first.ss_family == AF_INET) {
        const auto& a = reinterpret_cast<const sockaddr_in&>(first);
        const auto& b = reinterpret_cast<const sockaddr_in&>(second);
        return a.sin_port == b.sin_port && a.sin_addr.s_addr == b.sin_addr.s_addr;
    }
    const auto& a = reinterpret_cast<const sockaddr_in6&>(first);
    const auto& b = reinterpret_cast<const sockaddr_in6&>(second);
    return a.sin6_port == b.sin6_port && a.sin6_scope_id == b.sin6_scope_id &&
        std::equal(std::begin(a.sin6_addr.s6_addr), std::end(a.sin6_addr.s6_addr),
                   std::begin(b.sin6_addr.s6_addr));
}

RtpH264Config wire_packetizer_config(const RtpUdpConfig& config) {
    auto result = config.packetizer;
    if (config.fec_group) {
        const auto extra = RtpFec::overhead(config.fec_group);
        if (result.mtu < 15 + extra) throw std::invalid_argument("RTP MTU too small for FEC");
        result.mtu -= extra;  // Reserve room for the largest repair datagram.
    }
    if (!config.srtp_key.empty()) {
        if (result.mtu < 25) throw std::invalid_argument("SRTP MTU must be at least 25 bytes");
        result.mtu -= 10;  // Keep the configured wire MTU, including the auth tag.
    }
    return result;
}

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

std::uint64_t rtcp_ntp_timestamp(std::int64_t unix_time_us) noexcept {
    auto seconds = unix_time_us / 1000000;
    auto fraction_us = unix_time_us % 1000000;
    if (fraction_us < 0) { --seconds; fraction_us += 1000000; }
    const auto ntp_seconds = static_cast<std::uint32_t>(seconds + 2208988800LL);
    const auto fraction = (static_cast<std::uint64_t>(fraction_us) << 32) / 1000000;
    return (std::uint64_t(ntp_seconds) << 32) | fraction;
}

std::vector<std::uint8_t> build_rtcp_sender_report(
    const RtcpSenderReport& report, std::string_view cname) {
    if (cname.empty() || cname.size() > 255 || cname.find('\0') != std::string_view::npos)
        throw std::invalid_argument("RTCP CNAME must contain 1..255 non-NUL bytes");
    const auto sdes_bytes = (4 + 4 + 2 + cname.size() + 1 + 3) & ~std::size_t(3);
    std::vector<std::uint8_t> result;
    result.reserve(28 + sdes_bytes);
    result.insert(result.end(), {0x80, 200, 0, 6});
    append_be32(result, report.ssrc);
    append_be32(result, static_cast<std::uint32_t>(report.ntp_timestamp >> 32));
    append_be32(result, static_cast<std::uint32_t>(report.ntp_timestamp));
    append_be32(result, report.rtp_timestamp);
    append_be32(result, report.packet_count);
    append_be32(result, report.payload_octet_count);
    const auto words_minus_one = static_cast<std::uint16_t>(sdes_bytes / 4 - 1);
    result.insert(result.end(), {0x81, 202, static_cast<std::uint8_t>(words_minus_one >> 8),
        static_cast<std::uint8_t>(words_minus_one)});
    append_be32(result, report.ssrc);
    result.push_back(1);  // CNAME item.
    result.push_back(static_cast<std::uint8_t>(cname.size()));
    result.insert(result.end(), cname.begin(), cname.end());
    result.resize(28 + sdes_bytes, 0);  // END item and 32-bit chunk alignment.
    return result;
}

std::optional<RtcpReceiverReport> parse_rtcp_receiver_report(
    std::span<const std::uint8_t> datagram, std::uint32_t report_ssrc) noexcept {
    if (datagram.size() < 8 || datagram.size() % 4) return std::nullopt;
    std::optional<RtcpReceiverReport> found;
    std::size_t offset = 0;
    while (offset < datagram.size()) {
        if (datagram.size() - offset < 4) return std::nullopt;
        const auto* bytes = datagram.data() + offset;
        const auto count = static_cast<unsigned>(bytes[0] & 31);
        const auto type = bytes[1];
        const auto size = (std::size_t(bytes[2]) * 256 + bytes[3] + 1) * 4;
        if ((bytes[0] >> 6) != 2 || size > datagram.size() - offset ||
            type < 192 || type > 223 || (offset == 0 && type != 200 && type != 201))
            return std::nullopt;
        auto content_size = size;
        if (bytes[0] & 0x20) {
            const auto padding = bytes[size - 1];
            if (offset + size != datagram.size() || padding == 0 || padding > size - 4)
                return std::nullopt;
            content_size -= padding;
        }
        if (type == 200 || type == 201) {
            const std::size_t base = type == 200 ? 28 : 8;
            if (content_size != base + std::size_t(count) * 24) return std::nullopt;
            if (type == 201) {
                for (unsigned block = 0; block < count; ++block) {
                    const auto* report = bytes + base + block * 24;
                    if (read_be32(report) != report_ssrc) continue;
                    const auto lost = (std::uint32_t(report[5]) << 16) |
                        (std::uint32_t(report[6]) << 8) | report[7];
                    found = RtcpReceiverReport{read_be32(bytes + 4), report_ssrc,
                        double(report[4]) / 256.0,
                        lost & 0x800000 ? static_cast<std::int32_t>(lost) - 0x1000000 :
                                         static_cast<std::int32_t>(lost),
                        read_be32(report + 8), read_be32(report + 12),
                        read_be32(report + 16), read_be32(report + 20)};
                }
            }
        } else if (type == 202) {
            if (!valid_sdes({bytes, content_size}, count)) return std::nullopt;
        } else if (type == 203) {
            const auto base = 4 + std::size_t(count) * 4;
            if (content_size < base) return std::nullopt;
            if (content_size != base) {
                const auto end = base + 1 + bytes[base];
                if (end > content_size || ((end + 3) & ~std::size_t(3)) != content_size)
                    return std::nullopt;
                for (auto index = end; index < content_size; ++index)
                    if (bytes[index] != 0) return std::nullopt;
            }
        } else if ((type == 204 || type == 205 || type == 206) && content_size < 12) {
            return std::nullopt;
        } else if (type == 204 && read_be32(bytes + 8) == 0x46454331) {  // FEC1 APP
            if (count || content_size != 24 || !found || found->fec_recovered_packets ||
                read_be32(bytes + 4) != found->receiver_ssrc || read_be32(bytes + 12) != report_ssrc)
                return std::nullopt;
            found->fec_recovered_packets = (std::uint64_t(read_be32(bytes + 16)) << 32) |
                read_be32(bytes + 20);
        } else if (content_size < 4) {
            return std::nullopt;
        }
        offset += size;
    }
    return found;
}

struct RtpUdpStreamer::Impl {
    SocketRuntime runtime;
    SocketOwner socket;
    SocketOwner rtcp_socket;
    RtpUdpConfig config;
    RtpH264Packetizer packetizer;
    std::optional<RtpFec> fec;
    std::atomic<std::uint64_t> fec_packets_sent{0}, fec_recovered_packets{0};
    std::atomic<std::uint64_t> rtcp_nack_received{0}, rtp_retransmitted_packets{0};
    std::array<std::vector<std::uint8_t>, 64> wire_history;
    std::unique_ptr<SrtpCipher> srtp;
    std::atomic<std::uint64_t> srtp_protected_packets{0};
    std::atomic<std::uint64_t> srtcp_protected_packets{0}, srtcp_auth_failures{0};
    std::vector<std::uint8_t> rtcp_plain;
    sockaddr_storage address{};
    int address_size = 0;
    sockaddr_storage rtcp_address{};
    std::string cname;
    std::string numeric_host;
    std::string port;
    bool ipv6 = false;
    bool ipv4_multicast = false;
    PendingSdp pending;
    std::vector<std::uint8_t> sps, pps;
    std::atomic<std::uint64_t> packets_sent{0}, bytes_sent{0}, packets_dropped{0}, send_errors{0};
    std::uint64_t payload_octets_sent = 0;
    std::atomic<double> rtcp_fraction_lost{0}, rtcp_jitter_ms{0};
    std::atomic<std::uint64_t> rtcp_rr_received{0};
    std::atomic<int> abr_target_bitrate_kbps{1200};
    std::atomic<int> current_target_bitrate_kbps{1200};
    int abr_min_kbps = 450, abr_max_kbps = 1200;
    unsigned congested_reports = 0, stable_reports = 0;
    bool have_rtp_clock = false;
    std::uint32_t last_rtp_timestamp = 0;
    std::chrono::steady_clock::time_point last_rtp_time{}, next_rtcp_time{};

    explicit Impl(RtpUdpConfig settings)
        : config(std::move(settings)), packetizer(wire_packetizer_config(config)) {
        if (config.packetizer.payload_type != 96 || config.packetizer.mtu > 65507)
            throw std::invalid_argument("RTP UDP requires payload type 96 and MTU <= 65507");
        if (config.fec_group) fec.emplace(config.fec_group);
        if (!config.srtp_key.empty()) {
            srtp = std::make_unique<SrtpCipher>(config.srtp_key);
            std::fill(config.srtp_key.begin(), config.srtp_key.end(), '\0');
            config.srtp_key.clear();
        }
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
        const auto rtp_port = std::stoul(port);
        if (rtp_port == 65535)
            throw std::invalid_argument("RTP destination has no adjacent RTCP port");
        const auto receiver_port = static_cast<std::uint16_t>(rtp_port + 1);
        const auto local_port = config.rtcp_port ? config.rtcp_port : receiver_port;
        rtcp_address = address;
        sockaddr_storage local{};
        if (ipv6) {
            reinterpret_cast<sockaddr_in6&>(rtcp_address).sin6_port = htons(receiver_port);
            auto& bind_address = reinterpret_cast<sockaddr_in6&>(local);
            bind_address.sin6_family = AF_INET6;
            bind_address.sin6_port = htons(local_port);
            bind_address.sin6_addr = in6addr_any;
        } else {
            reinterpret_cast<sockaddr_in&>(rtcp_address).sin_port = htons(receiver_port);
            auto& bind_address = reinterpret_cast<sockaddr_in&>(local);
            bind_address.sin_family = AF_INET;
            bind_address.sin_port = htons(local_port);
            bind_address.sin_addr.s_addr = htonl(INADDR_ANY);
        }
        rtcp_socket.value = ::socket(ipv6 ? AF_INET6 : AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        if (rtcp_socket.value == invalid_socket || !make_nonblocking(rtcp_socket.value))
            throw std::runtime_error("cannot open nonblocking RTCP socket: " + std::to_string(socket_error()));
        if (bind(rtcp_socket.value, reinterpret_cast<const sockaddr*>(&local), address_size) != 0)
            throw std::runtime_error("cannot bind RTCP port " + std::to_string(local_port) +
                                     ": " + std::to_string(socket_error()));
        cname = "endoscope-" + std::to_string(config.packetizer.ssrc);
        if (config.sdp_path.find('\0') != std::string::npos)
            throw std::invalid_argument("invalid NUL in RTP SDP output path");
        if (!config.sdp_path.empty()) prepare_sdp(std::filesystem::path(config.sdp_path), pending);
    }

    bool handle_nack(std::span<const std::uint8_t> request) {
        // At most two PID/BLP entries cover the largest (32-packet) group.
        if ((request.size() != 16 && request.size() != 20) || request[0] != 0x81 ||
            request[2] != 0 || request[3] != request.size() / 4 - 1 ||
            read_be32(request.data() + 8) != config.packetizer.ssrc) return false;
        rtcp_nack_received.fetch_add(1, std::memory_order_relaxed);
        for (std::size_t at = 12; at < request.size(); at += 4) {
            const auto entry = read_be32(request.data() + at);
            const auto mask = 1u | ((entry & 0xffff) << 1);
            for (int i = 0; i <= 16; ++i) {
                if (!(mask & (1u << i))) continue;
                const auto seq = static_cast<std::uint16_t>((entry >> 16) + i);
                const auto& packet = wire_history[seq % wire_history.size()];
                if (packet.empty() || (read_be32(packet.data()) & 0xffff) != seq) continue;
                // Resend the exact SRTP bytes, never consume a new cipher index.
                if (transmit(packet, false, packet.size() - 12 - 10))
                    rtp_retransmitted_packets.fetch_add(1, std::memory_order_relaxed);
            }
        }
        return true;
    }

    bool ingest_rtcp(std::span<const std::uint8_t> datagram) {
        if (srtp) {
            rtcp_plain.assign(datagram.begin(), datagram.end());
            if (!srtp->unprotect_rtcp(rtcp_plain)) {
                srtcp_auth_failures.store(srtp->srtcp_auth_failures(), std::memory_order_relaxed);
                return false;
            }
            datagram = rtcp_plain;
            if (fec && datagram.size() >= 2 && datagram[1] == 205) return handle_nack(datagram);
        }
        const auto report = parse_rtcp_receiver_report(datagram, config.packetizer.ssrc);
        if (!report) return false;
        // One receiver endpoint per sender. Repeated or reordered cumulative
        // reports never double count, and parity transmission alone counts zero.
        if (fec && report->fec_recovered_packets) {
            const auto count = *report->fec_recovered_packets;
            if (count <= fec_packets_sent.load(std::memory_order_relaxed) &&
                count > fec_recovered_packets.load(std::memory_order_relaxed))
                fec_recovered_packets.store(count, std::memory_order_relaxed);
        }
        const auto loss = report->fraction_lost;
        const auto jitter = report->jitter_ms();
        rtcp_fraction_lost.store(loss, std::memory_order_relaxed);
        rtcp_jitter_ms.store(jitter, std::memory_order_relaxed);
        rtcp_rr_received.fetch_add(1, std::memory_order_relaxed);
        auto target = abr_target_bitrate_kbps.load(std::memory_order_relaxed);
        // Preserve P13's tier telemetry, but only authenticated reports can
        // move the live target. Back off 10% per pair of congested reports;
        // recover additively after three clean intervals, never in one jump.
        auto current = current_target_bitrate_kbps.load(std::memory_order_relaxed);
        if (loss > 0.05 || jitter >= 50.0) {
            stable_reports = 0;
            if (++congested_reports >= 2) {
                target = target > 750 ? 750 : 450;
                current -= std::max(1, current / 10);
                congested_reports = 0;
            }
        } else if (loss <= 0.01 && jitter < 20.0) {
            congested_reports = 0;
            if (++stable_reports >= 3)
                current += std::max(1, std::min(abr_max_kbps / 40, current / 20));
            if (stable_reports >= 8) {
                target = std::min(abr_max_kbps, target + 50);
                stable_reports = 0;
            }
        } else {
            congested_reports = stable_reports = 0;
        }
        abr_target_bitrate_kbps.store(std::clamp(target, abr_min_kbps, abr_max_kbps), std::memory_order_relaxed);
        if (srtp) current_target_bitrate_kbps.store(
            std::clamp(current, abr_min_kbps, abr_max_kbps), std::memory_order_relaxed);
        return true;
    }

    void poll_rtcp() {
        std::array<std::uint8_t, 65536> datagram;
        // Bound work even if the receiver continuously sends feedback.
        for (int received = 0; received < 64; ++received) {
            sockaddr_storage source{};
#ifdef _WIN32
            int source_size = sizeof(source);
#else
            socklen_t source_size = sizeof(source);
#endif
            const auto size = recvfrom(rtcp_socket.value, reinterpret_cast<char*>(datagram.data()),
                static_cast<int>(datagram.size()), 0, reinterpret_cast<sockaddr*>(&source), &source_size);
            if (size < 0) break;  // Nonblocking, including malformed oversized UDP.
            if (same_endpoint(source, rtcp_address))
                ingest_rtcp({datagram.data(), static_cast<std::size_t>(size)});
        }
        const auto now = std::chrono::steady_clock::now();
        if (!have_rtp_clock || now < next_rtcp_time) return;
        const auto wall_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(now - last_rtp_time).count();
        const auto elapsed_ticks = (elapsed_us / 1000000) * 90000 + (elapsed_us % 1000000) * 9 / 100;
        const RtcpSenderReport report{config.packetizer.ssrc, rtcp_ntp_timestamp(wall_us),
            last_rtp_timestamp + static_cast<std::uint32_t>(elapsed_ticks),
            static_cast<std::uint32_t>(packets_sent.load(std::memory_order_relaxed) -
                fec_packets_sent.load(std::memory_order_relaxed)),
            static_cast<std::uint32_t>(payload_octets_sent)};
        auto compound = build_rtcp_sender_report(report, cname);
        if (srtp) {
            if (!srtp->protect_rtcp(compound))
                throw std::runtime_error("SRTCP rejected outgoing sender report");
            srtcp_protected_packets.fetch_add(1, std::memory_order_relaxed);
        }
        // RTCP does not contaminate RTP packet/octet/error accounting. Never
        // retry a UDP datagram or spin if the feedback socket is saturated.
        sendto(rtcp_socket.value, reinterpret_cast<const char*>(compound.data()),
            static_cast<int>(compound.size()), 0,
            reinterpret_cast<const sockaddr*>(&rtcp_address), address_size);
        next_rtcp_time = now + std::chrono::seconds(5);
    }

    bool send_packet(std::vector<std::uint8_t>& packet, bool repair) {
        const auto payload_octets = packet.size() - 12;
        if (srtp) {
            if (!srtp->protect_rtp(packet)) throw std::runtime_error("SRTP rejected outgoing RTP packet");
            srtp_protected_packets.fetch_add(1, std::memory_order_relaxed);
            if (fec && !repair) wire_history[read_be32(packet.data()) % wire_history.size()] = packet;
        }
        return transmit(packet, repair, payload_octets);
    }

    bool transmit(const std::vector<std::uint8_t>& packet, bool repair, std::size_t payload_octets) {
        const auto sent = sendto(socket.value, reinterpret_cast<const char*>(packet.data()),
            static_cast<int>(packet.size()), 0, reinterpret_cast<const sockaddr*>(&address), address_size);
        if (sent >= 0 && static_cast<std::size_t>(sent) == packet.size()) {
            packets_sent.fetch_add(1, std::memory_order_relaxed);
            bytes_sent.fetch_add(packet.size(), std::memory_order_relaxed);
            if (repair) fec_packets_sent.fetch_add(1, std::memory_order_relaxed);
            else payload_octets_sent += payload_octets;
            return true;
        }
        packets_dropped.fetch_add(1, std::memory_order_relaxed);
        if (sent >= 0 || !transient_error(socket_error()))
            send_errors.fetch_add(1, std::memory_order_relaxed);
        return false;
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
             << "\r\nt=0 0\r\nm=video " << port << (srtp ? " RTP/SAVP 96" : " RTP/AVP 96")
             << (fec ? " 127\r\n" : "\r\n")
             << "a=rtpmap:96 H264/90000\r\n"
             << "a=fmtp:96 packetization-mode=1;profile-level-id="
             << std::hex << std::setfill('0') << std::setw(2) << unsigned(sps[1])
             << std::setw(2) << unsigned(sps[2]) << std::setw(2) << unsigned(sps[3])
             << ";sprop-parameter-sets=" << base64(sps) << ',' << base64(pps) << "\r\na=sendonly\r\n";
        if (fec) text << std::dec << "a=rtpmap:127 ulpfec/90000\r\na=ssrc-group:FEC-FR "
                      << config.packetizer.ssrc << ' ' << RtpFec::repair_ssrc(config.packetizer.ssrc)
                      << "\r\na=x-fec-group:" << config.fec_group << "\r\n";
        if (srtp) text << "a=crypto:1 AES_CM_128_HMAC_SHA1_80 " << srtp->inline_key() << "\r\n";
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
void RtpUdpStreamer::close() noexcept {
    impl_->rtcp_socket.reset();
    impl_->socket.reset();
    impl_->srtp.reset();
}

void RtpUdpStreamer::send(std::span<const std::uint8_t> annexb, std::int64_t pts_us) {
    // Splitting the conversion keeps even INT64_MAX source PTS multiplication in range.
    const auto timestamp = static_cast<std::uint32_t>(
        (pts_us / 1000000) * 90000 + (pts_us % 1000000) * 9 / 100);
    auto packets = impl_->packetizer.packetize(annexb, timestamp);
    impl_->observe_parameter_sets(annexb);
    const auto sent_time = std::chrono::steady_clock::now();
    bool sent_any = false;
    for (auto& packet : packets) {
        auto* repair = impl_->fec ? impl_->fec->add(packet) : nullptr;
        if (impl_->send_packet(packet, false)) sent_any = true;
        if (repair) impl_->send_packet(*repair, true);
    }
    if (sent_any) {
        impl_->last_rtp_timestamp = timestamp;
        impl_->last_rtp_time = sent_time;
        impl_->have_rtp_clock = true;
    }
    impl_->poll_rtcp();
}

void RtpUdpStreamer::poll_rtcp() { impl_->poll_rtcp(); }
void RtpUdpStreamer::set_bitrate_bounds(int min_kbps, int max_kbps) {
    if (min_kbps < 64 || max_kbps > 100000 || min_kbps > max_kbps)
        throw std::invalid_argument("ABR bounds require 64 <= min <= max <= 100000 kbps");
    if (min_kbps == impl_->abr_min_kbps && max_kbps == impl_->abr_max_kbps) return;
    impl_->abr_min_kbps = min_kbps;
    impl_->abr_max_kbps = max_kbps;
    impl_->congested_reports = impl_->stable_reports = 0;
    const auto target = impl_->abr_target_bitrate_kbps.load(std::memory_order_relaxed);
    impl_->abr_target_bitrate_kbps.store(std::clamp(target, min_kbps, max_kbps), std::memory_order_relaxed);
    const auto current = impl_->current_target_bitrate_kbps.load(std::memory_order_relaxed);
    impl_->current_target_bitrate_kbps.store(std::clamp(current, min_kbps, max_kbps), std::memory_order_relaxed);
}
bool RtpUdpStreamer::ingest_rtcp(std::span<const std::uint8_t> datagram) {
    return impl_->ingest_rtcp(datagram);
}

RtpUdpStats RtpUdpStreamer::stats() const noexcept {
    return {impl_->packets_sent.load(std::memory_order_relaxed),
        impl_->bytes_sent.load(std::memory_order_relaxed),
        impl_->packets_dropped.load(std::memory_order_relaxed),
        impl_->send_errors.load(std::memory_order_relaxed),
        impl_->rtcp_fraction_lost.load(std::memory_order_relaxed),
        impl_->rtcp_jitter_ms.load(std::memory_order_relaxed),
        impl_->rtcp_rr_received.load(std::memory_order_relaxed),
        impl_->abr_target_bitrate_kbps.load(std::memory_order_relaxed),
        impl_->srtp_protected_packets.load(std::memory_order_relaxed), 0,
        impl_->srtcp_protected_packets.load(std::memory_order_relaxed),
        impl_->srtcp_auth_failures.load(std::memory_order_relaxed),
        impl_->current_target_bitrate_kbps.load(std::memory_order_relaxed),
        impl_->fec_packets_sent.load(std::memory_order_relaxed),
        impl_->fec_recovered_packets.load(std::memory_order_relaxed),
        impl_->rtcp_nack_received.load(std::memory_order_relaxed),
        impl_->rtp_retransmitted_packets.load(std::memory_order_relaxed)};
}

}  // namespace rt
