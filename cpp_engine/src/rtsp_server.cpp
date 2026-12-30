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
#include "h264_sei_codec.hpp"
#include "rtp_h264_packetizer.hpp"
#include "rtp_aac_packetizer.hpp"
#include "rtp_udp_streamer.hpp"
#include "srtp_cipher.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <locale>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rt {
namespace {
using Clock = std::chrono::steady_clock;
#ifdef _WIN32
using Socket = SOCKET;
using SocketLength = int;
constexpr Socket no_socket = INVALID_SOCKET;
struct SocketRuntime {
    SocketRuntime() {
        WSADATA data{};
        if (WSAStartup(MAKEWORD(2, 2), &data) != 0)
            throw std::runtime_error("RTSP WSAStartup failed");
    }
    ~SocketRuntime() { WSACleanup(); }
};
void close_socket(Socket socket) { closesocket(socket); }
bool would_block() {
    const auto error = WSAGetLastError();
    return error == WSAEWOULDBLOCK || error == WSAEINTR || error == WSAENOBUFS;
}
bool nonblocking(Socket socket) {
    u_long enabled = 1;
    return ioctlsocket(socket, FIONBIO, &enabled) == 0;
}
constexpr int send_flags = 0;
#else
using Socket = int;
using SocketLength = socklen_t;
constexpr Socket no_socket = -1;
struct SocketRuntime {};
void close_socket(Socket socket) { close(socket); }
bool would_block() {
    return errno == EWOULDBLOCK || errno == EAGAIN || errno == EINTR || errno == ENOBUFS;
}
bool nonblocking(Socket socket) {
    const auto flags = fcntl(socket, F_GETFL, 0);
    return flags >= 0 && fcntl(socket, F_SETFL, flags | O_NONBLOCK) == 0;
}
#ifdef MSG_NOSIGNAL
constexpr int send_flags = MSG_NOSIGNAL;
#else
constexpr int send_flags = 0;
#endif
#endif

struct OwnedSocket {
    Socket value = no_socket;
    OwnedSocket() = default;
    explicit OwnedSocket(Socket socket) : value(socket) {}
    OwnedSocket(const OwnedSocket&) = delete;
    OwnedSocket& operator=(const OwnedSocket&) = delete;
    OwnedSocket(OwnedSocket&& other) noexcept : value(std::exchange(other.value, no_socket)) {}
    OwnedSocket& operator=(OwnedSocket&& other) noexcept {
        if (this != &other) {
            reset();
            value = std::exchange(other.value, no_socket);
        }
        return *this;
    }
    ~OwnedSocket() { reset(); }
    void reset() noexcept {
        if (value != no_socket) close_socket(std::exchange(value, no_socket));
    }
};

constexpr std::size_t max_clients = 16;
constexpr std::size_t max_header = 8192;
constexpr std::size_t max_body = 16384;
constexpr std::size_t max_input = 65539 + max_header + max_body;
// Slow clients are disconnected rather than dropping bytes from a TCP frame.
constexpr std::size_t max_output = 2 * 1024 * 1024;
constexpr std::size_t max_parameter_set = 4096;
constexpr std::size_t max_au = 16 * 1024 * 1024;
constexpr std::size_t video_history_size = 128;

std::uint16_t read_be16(const std::uint8_t* bytes) {
    return static_cast<std::uint16_t>((unsigned(bytes[0]) << 8) | bytes[1]);
}
std::uint32_t read_be32(const std::uint8_t* bytes) {
    return (std::uint32_t(bytes[0]) << 24) | (std::uint32_t(bytes[1]) << 16) |
        (std::uint32_t(bytes[2]) << 8) | bytes[3];
}
bool valid_sdes(std::span<const std::uint8_t> bytes, unsigned chunks) {
    std::size_t offset = 4;
    for (unsigned chunk = 0; chunk < chunks; ++chunk) {
        if (bytes.size() - offset < 4) return false;
        offset += 4;  // Chunk SSRC.
        bool ended = false;
        while (offset < bytes.size()) {
            const auto type = bytes[offset++];
            if (!type) { ended = true; break; }
            if (offset == bytes.size()) return false;
            const auto length = bytes[offset++];
            if (length > bytes.size() - offset) return false;
            offset += length;
        }
        if (!ended) return false;
        while (offset % 4) {
            if (offset == bytes.size() || bytes[offset++] != 0) return false;
        }
    }
    return offset == bytes.size();
}
// Validate the entire compound before any retransmission or keepalive effect.
// Reduced-size standalone feedback is accepted as well as compound RR+NACK.
// Padding is legal only on the final packet and never inside an FCI entry.
bool valid_feedback(std::span<const std::uint8_t> bytes) {
    if (bytes.empty() || bytes.size() % 4) return false;
    for (std::size_t offset = 0; offset < bytes.size();) {
        if (bytes.size() - offset < 4) return false;
        const auto* packet = bytes.data() + offset;
        const auto count = unsigned(packet[0] & 31);
        const auto type = packet[1];
        const auto size = (std::size_t(read_be16(packet + 2)) + 1) * 4;
        if ((packet[0] >> 6) != 2 || type < 192 || type > 223 || size > bytes.size() - offset)
            return false;
        auto content = size;
        if (packet[0] & 0x20) {
            const auto padding = packet[size - 1];
            if (offset + size != bytes.size() || !padding || padding > size - 4) return false;
            content -= padding;
        }
        if (type == 200 || type == 201) {
            if (content != (type == 200 ? 28u : 8u) + count * 24u) return false;
        } else if (type == 202) {
            if (!valid_sdes({packet, content}, count)) return false;
        } else if (type == 203) {
            const auto base = 4 + std::size_t(count) * 4;
            if (content < base) return false;
            if (content > base) {
                const auto end = base + 1 + packet[base];
                if (end > content || ((end + 3) & ~std::size_t(3)) != content) return false;
                for (auto at = end; at < content; ++at) if (packet[at]) return false;
            }
        } else if (type == 204 || type == 205 || type == 206) {
            if (content < 12 || content % 4) return false;
            if (type == 205 && count == 1 && content < 16) return false;
        } else if (content < 4) return false;
        offset += size;
    }
    return true;
}

std::string_view trim(std::string_view value) {
    while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) value.remove_prefix(1);
    while (!value.empty() && (value.back() == ' ' || value.back() == '\t')) value.remove_suffix(1);
    return value;
}
char ascii_lower(char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 'a' - 'A') : c; }
bool equal_ci(std::string_view a, std::string_view b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(),
        [](char x, char y) { return ascii_lower(x) == ascii_lower(y); });
}
bool token(std::string_view value) {
    if (value.empty()) return false;
    for (const auto ch : value) {
        const auto c = static_cast<unsigned char>(ch);
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              (c >= '0' && c <= '9') || std::string_view("!#$%&'*+-.^_`|~").find(ch) != std::string_view::npos))
            return false;
    }
    return true;
}
bool decimal(std::string_view value, std::uint32_t& number) {
    if (value.empty()) return false;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), number);
    return result.ec == std::errc{} && result.ptr == value.data() + value.size();
}
std::string base64(std::span<const std::uint8_t> bytes) {
    constexpr char chars[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string result;
    result.reserve((bytes.size() + 2) / 3 * 4);
    for (std::size_t i = 0; i < bytes.size(); i += 3) {
        const bool second = i + 1 < bytes.size(), third = i + 2 < bytes.size();
        const auto bits = (std::uint32_t(bytes[i]) << 16) |
            (second ? std::uint32_t(bytes[i + 1]) << 8 : 0) |
            (third ? std::uint32_t(bytes[i + 2]) : 0);
        result.push_back(chars[(bits >> 18) & 63]);
        result.push_back(chars[(bits >> 12) & 63]);
        result.push_back(second ? chars[(bits >> 6) & 63] : '=');
        result.push_back(third ? chars[bits & 63] : '=');
    }
    return result;
}
std::string hex32(std::uint32_t value) {
    std::ostringstream out;
    out << std::hex << std::setfill('0') << std::setw(8) << value;
    return out.str();
}
std::uint16_t local_port(Socket socket) {
    sockaddr_in address{};
    SocketLength size = sizeof(address);
    if (getsockname(socket, reinterpret_cast<sockaddr*>(&address), &size) != 0) return 0;
    return ntohs(address.sin_port);
}
std::string local_url(Socket socket, std::uint16_t port) {
    sockaddr_in address{};
    SocketLength size = sizeof(address);
    std::array<char, INET_ADDRSTRLEN> host{};
    if (getsockname(socket, reinterpret_cast<sockaddr*>(&address), &size) != 0 ||
        !inet_ntop(AF_INET, &address.sin_addr, host.data(), static_cast<SocketLength>(host.size())))
        throw std::runtime_error("RTSP cannot determine local address");
    return "rtsp://" + std::string(host.data()) + ":" + std::to_string(port) + "/live/";
}

struct Request {
    std::string_view method, uri, cseq, session, transport, range, authorization;
    std::uint32_t body_size = 0;
    bool has_session = false, has_transport = false, has_range = false, has_auth = false;
};
// Views refer to the input header and remain valid until that request is erased.
int parse_header(std::string_view header, Request& request) {
    const auto first_end = header.find("\r\n");
    if (first_end == std::string_view::npos || first_end > 2048) return 400;
    const auto line = header.substr(0, first_end);
    const auto first_space = line.find(' '), last_space = line.rfind(' ');
    if (first_space == std::string_view::npos || first_space == last_space) return 400;
    request.method = line.substr(0, first_space);
    request.uri = line.substr(first_space + 1, last_space - first_space - 1);
    if (!token(request.method) || request.uri.empty()) return 400;
    for (const auto ch : request.uri)
        if (static_cast<unsigned char>(ch) <= 32 || static_cast<unsigned char>(ch) >= 127) return 400;
    if (line.substr(last_space + 1) != "RTSP/1.0") return 505;
    bool has_cseq = false, has_length = false;
    unsigned count = 0;
    for (auto offset = first_end + 2; offset < header.size();) {
        const auto end = header.find("\r\n", offset);
        if (end == std::string_view::npos || ++count > 64) return 400;
        const auto field = header.substr(offset, end - offset);
        offset = end + 2;
        if (field.empty()) return offset == header.size() && has_cseq ? 0 : 400;
        const auto colon = field.find(':');
        if (colon == std::string_view::npos || !token(field.substr(0, colon))) return 400;
        const auto name = field.substr(0, colon);
        const auto value = trim(field.substr(colon + 1));
        for (const auto ch : value) {
            const auto c = static_cast<unsigned char>(ch);
            if ((c < 32 && c != '\t') || c == 127) return 400;
        }
        if (equal_ci(name, "CSeq")) {
            std::uint32_t ignored = 0;
            if (has_cseq || !decimal(value, ignored)) return 400;
            has_cseq = true;
            request.cseq = value;
        } else if (equal_ci(name, "Content-Length")) {
            if (has_length || !decimal(value, request.body_size)) return 400;
            has_length = true;
            if (request.body_size > max_body) return 413;
        } else if (equal_ci(name, "Transfer-Encoding")) {
            return 400;  // RTSP/1.0 has no chunked request framing.
        } else if (equal_ci(name, "Session")) {
            if (request.has_session) return 400;
            request.has_session = true;
            request.session = trim(value.substr(0, value.find(';')));
            if (request.session.empty() || !token(request.session)) return 400;
        } else if (equal_ci(name, "Transport")) {
            if (request.has_transport) return 400;
            request.has_transport = true;
            request.transport = value;
        } else if (equal_ci(name, "Authorization")) {
            if (request.has_auth) return 400;
            request.has_auth = true;
            request.authorization = value;
        } else if (equal_ci(name, "Range")) {
            if (request.has_range) return 400;
            request.has_range = true;
            request.range = value;
        }
    }
    return 400;
}
std::string_view resource_path(std::string_view uri) {
    if (uri.starts_with("rtsp://")) {
        const auto slash = uri.find('/', 7);
        if (slash == std::string_view::npos || slash == 7) return {};
        const auto authority = uri.substr(7, slash - 7);
        if (authority.find_first_of("@?#\\") != std::string_view::npos) return {};
        return uri.substr(slash);
    }
    return uri;
}
struct Transport {
    bool tcp = false;
    std::uint16_t first = 0, second = 0;
};
std::optional<Transport> parse_transport(std::string_view text, bool secure) {
    const auto separator = text.find(';');
    const auto profile = trim(text.substr(0, separator));
    Transport result;
    result.tcp = equal_ci(profile, secure ? "RTP/SAVP/TCP" : "RTP/AVP/TCP");
    if (!result.tcp && !equal_ci(profile, secure ? "RTP/SAVP" : "RTP/AVP") &&
        !equal_ci(profile, secure ? "RTP/SAVP/UDP" : "RTP/AVP/UDP")) return std::nullopt;
    if (separator == std::string_view::npos) return std::nullopt;
    bool unicast = false, have_pair = false, have_mode = false;
    auto remaining = text.substr(separator + 1);
    while (!remaining.empty()) {
        const auto next = remaining.find(';');
        const auto part = trim(remaining.substr(0, next));
        const auto equals = part.find('=');
        const auto name = trim(part.substr(0, equals));
        const auto value = equals == std::string_view::npos ? std::string_view{} : trim(part.substr(equals + 1));
        if (equal_ci(name, "unicast") && equals == std::string_view::npos && !unicast) {
            unicast = true;
        } else if (equal_ci(name, result.tcp ? "interleaved" : "client_port") && !have_pair &&
                   equals != std::string_view::npos) {
            std::uint32_t first = 0, second = 0;
            const auto dash = value.find('-');
            if (dash == std::string_view::npos || !decimal(value.substr(0, dash), first) ||
                !decimal(value.substr(dash + 1), second)) return std::nullopt;
            if (result.tcp ? (first > 255 || second > 255 || first == second) :
                (!first || first >= 65535 || second != first + 1)) return std::nullopt;
            result.first = static_cast<std::uint16_t>(first);
            result.second = static_cast<std::uint16_t>(second);
            have_pair = true;
        } else if (equal_ci(name, "mode") && !have_mode &&
                   (equal_ci(value, "PLAY") || equal_ci(value, "\"PLAY\""))) {
            have_mode = true;
        } else {
            return std::nullopt;
        }
        if (next == std::string_view::npos) break;
        remaining.remove_prefix(next + 1);
        if (remaining.empty()) return std::nullopt;
    }
    if (!unicast || !have_pair) return std::nullopt;
    return result;
}
const char* reason(int status) {
    switch (status) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 413: return "Request Entity Too Large";
    case 453: return "Not Enough Bandwidth";
    case 454: return "Session Not Found";
    case 455: return "Method Not Valid in This State";
    case 457: return "Invalid Range";
    case 461: return "Unsupported Transport";
    case 503: return "Service Unavailable";
    case 505: return "RTSP Version Not Supported";
    default: return "Internal Server Error";
    }
}
constexpr std::string_view public_header = "Public: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n";
}  // namespace

struct RtspLiteServer::Impl {
    struct Track {
        OwnedSocket rtp, rtcp;
        sockaddr_in destination{}, feedback{};
        bool setup = false, tcp = false;
        std::uint8_t rtp_channel = 0, rtcp_channel = 1;
        std::uint32_t ssrc = 0, last_timestamp = 0, packet_count = 0, octet_count = 0;
        RtpH264Packetizer video_packetizer{};
        RtpAacPacketizer audio_packetizer{};
        Clock::time_point rtp_time{}, next_report{};
    };
    struct Client {
        OwnedSocket tcp;
        sockaddr_in peer{};
        std::array<Track, 2> tracks;
        std::array<std::vector<std::uint8_t>, video_history_size> video_history;
        std::string input, output, session, base_url;
        std::size_t output_offset = 0;
        bool closing = false, output_shutdown = false, playing = false, awaiting_idr = true;
        Clock::time_point activity = Clock::now(), closing_deadline{};
    };
    SocketRuntime runtime;
    OwnedSocket listener;
    std::vector<std::unique_ptr<Client>> clients;
    std::vector<std::uint8_t> sps, pps;
    int width, height;
    double fps;
    std::string authorization, audio_config;
    std::unique_ptr<SrtpCipher> srtp;
    bool audio_enabled;
    std::chrono::duration<double> timeout;
    std::string session_timeout;
    std::uint16_t port = 0;
    std::mt19937 random{std::random_device{}()};
    std::uint32_t secure_ssrc = 0;
    std::uint64_t secure_ssrc_count = 0;
    std::uint64_t session_serial = 0, sdp_version = 0;
    bool keyframe_requested = false;
    std::atomic<int> active_sessions{0}, tcp_sessions{0}, udp_sessions{0};
    std::atomic<std::uint16_t> published_port{0};
    std::atomic<std::uint64_t> packets_sent{0}, audio_packets_sent{0};
    std::atomic<std::uint64_t> rtsp_sessions_reaped{0}, rtcp_nack_received{0}, rtp_retransmitted_packets{0};
    std::atomic<std::uint64_t> srtp_protected_packets{0};
    std::atomic<std::uint64_t> srtcp_protected_packets{0}, srtcp_auth_failures{0};
    std::vector<std::uint8_t> rtcp_plain;

    Impl(std::uint16_t requested_port, int w, int h, double rate, std::string auth,
         bool audio, std::string config, double timeout_sec, std::string srtp_key)
        : width(w), height(h), fps(rate), audio_config(std::move(config)), audio_enabled(audio),
          timeout(timeout_sec) {
        if (!srtp_key.empty()) {
            srtp = std::make_unique<SrtpCipher>(srtp_key);
            secure_ssrc = random();
            std::fill(srtp_key.begin(), srtp_key.end(), '\0');
        }
        if (!std::isfinite(timeout_sec) || timeout_sec <= 0)
            throw std::invalid_argument("RTSP requires a finite positive session timeout");
        std::ostringstream advertised_timeout;
        advertised_timeout.imbue(std::locale::classic());
        advertised_timeout << std::fixed << std::setprecision(0) << std::ceil(timeout_sec);
        session_timeout = advertised_timeout.str();
        if (width <= 0 || height <= 0 || !std::isfinite(fps) || fps <= 0)
            throw std::invalid_argument("RTSP requires positive dimensions and finite positive frame rate");
        if (audio_enabled && (audio_config.empty() || audio_config.size() > 128 ||
            audio_config.size() % 2 || !std::all_of(audio_config.begin(), audio_config.end(), [](char c) {
                return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
            }))) throw std::invalid_argument("RTSP invalid AAC configuration");
        if (!auth.empty()) authorization = base64({reinterpret_cast<const std::uint8_t*>(auth.data()), auth.size()});
        listener = OwnedSocket(::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP));
        if (listener.value == no_socket || !nonblocking(listener.value))
            throw std::runtime_error("RTSP cannot open nonblocking listener");
        const int enabled = 1;
#ifdef _WIN32
        if (setsockopt(listener.value, SOL_SOCKET, SO_EXCLUSIVEADDRUSE,
                       reinterpret_cast<const char*>(&enabled), sizeof(enabled)) != 0)
            throw std::runtime_error("RTSP cannot set exclusive listener address");
#else
        setsockopt(listener.value, SOL_SOCKET, SO_REUSEADDR, &enabled, sizeof(enabled));
#endif
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_ANY);
        address.sin_port = htons(requested_port);
        if (bind(listener.value, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0 ||
            listen(listener.value, static_cast<int>(max_clients)) != 0 ||
            (port = local_port(listener.value)) == 0)
            throw std::runtime_error("RTSP cannot bind/listen on port " + std::to_string(requested_port));
        clients.reserve(max_clients);
        published_port.store(port, std::memory_order_relaxed);
    }
    static bool has_transport(const Client& client, bool tcp) {
        return std::any_of(client.tracks.begin(), client.tracks.end(), [tcp](const Track& track) {
            return track.setup && track.tcp == tcp;
        });
    }
    void close() noexcept {
        listener.reset();
        if (srtp) {
            for (const auto& client : clients)
                for (const auto& track : client->tracks)
                    if (track.setup) srtp->retire_ssrc(track.ssrc);
        }
        clients.clear();
        active_sessions.store(0, std::memory_order_relaxed);
        tcp_sessions.store(0, std::memory_order_relaxed);
        udp_sessions.store(0, std::memory_order_relaxed);
        published_port.store(0, std::memory_order_relaxed);
        keyframe_requested = false;
        sps.clear();
        pps.clear();
    }
    void end_session(Client& client) {
        if (!client.session.empty()) active_sessions.fetch_sub(1, std::memory_order_relaxed);
        if (has_transport(client, true)) tcp_sessions.fetch_sub(1, std::memory_order_relaxed);
        if (has_transport(client, false)) udp_sessions.fetch_sub(1, std::memory_order_relaxed);
        client.session.clear();
        for (auto& track : client.tracks) {
            if (srtp && track.setup) srtp->retire_ssrc(track.ssrc);
            track = Track{};
        }
        for (auto& packet : client.video_history) packet.clear();
        client.playing = false;
        client.awaiting_idr = true;
    }
    void disconnect(Client& client) {
        end_session(client);
        client.tcp.reset();
    }
    bool reserve_output(Client& client, std::size_t count) {
        const auto pending = client.output.size() - client.output_offset;
        if (count > max_output - pending) {
            disconnect(client);
            return false;
        }
        // Compact only when needed, never copy the pending suffix per packet.
        if (client.output_offset && (client.output.size() + count > max_output ||
                                    client.output_offset >= 65536)) {
            client.output.erase(0, client.output_offset);
            client.output_offset = 0;
        }
        return true;
    }
    void reply(Client& client, const Request& request, int status,
               std::string_view headers = {}, std::string_view body = {}) {
        std::string response = "RTSP/1.0 " + std::to_string(status) + " " + reason(status) + "\r\n";
        if (!request.cseq.empty()) response += "CSeq: " + std::string(request.cseq) + "\r\n";
        response += "Server: EndoscopeRT\r\n";
        response.append(headers);
        response += "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n";
        if (!reserve_output(client, response.size() + body.size())) return;
        client.output += response;
        client.output.append(body);
    }
    bool interleave(Client& client, std::uint8_t channel, std::span<const std::uint8_t> packet) {
        if (!reserve_output(client, packet.size() + 4)) return false;
        const char header[]{'$', static_cast<char>(channel), static_cast<char>(packet.size() >> 8),
                            static_cast<char>(packet.size())};
        client.output.append(header, 4);
        client.output.append(reinterpret_cast<const char*>(packet.data()), packet.size());
        return true;
    }
    std::string sdp(const Client& client) const {
        std::ostringstream text;
        text.imbue(std::locale::classic());
        const auto host_end = client.base_url.find(':', 7);
        const auto host = client.base_url.substr(7, host_end - 7);
        text << "v=0\r\no=- " << port << ' ' << sdp_version << " IN IP4 " << host
             << "\r\ns=Endoscope live\r\nc=IN IP4 0.0.0.0\r\nt=0 0\r\na=control:*\r\n"
             << (srtp ? "m=video 0 RTP/SAVP 96\r\n" : "m=video 0 RTP/AVP 96\r\n")
             << "a=rtpmap:96 H264/90000\r\n"
             << "a=fmtp:96 packetization-mode=1;profile-level-id="
             << std::hex << std::setfill('0') << std::setw(2) << unsigned(sps[1])
             << std::setw(2) << unsigned(sps[2]) << std::setw(2) << unsigned(sps[3])
             << ";sprop-parameter-sets=" << base64(sps) << ',' << base64(pps)
             << std::dec << "\r\na=framesize:96 " << width << '-' << height
             << "\r\na=framerate:" << std::setprecision(8) << fps
             << "\r\na=control:trackID=0\r\na=sendonly\r\n";
        if (srtp) text << "a=crypto:1 AES_CM_128_HMAC_SHA1_80 " << srtp->inline_key() << "\r\n";
        if (audio_enabled) {
            text << (srtp ? "m=audio 0 RTP/SAVP 97\r\n" : "m=audio 0 RTP/AVP 97\r\n")
                 << "a=rtpmap:97 MPEG4-GENERIC/48000/1\r\n"
                 << "a=fmtp:97 streamtype=5;profile-level-id=1;mode=AAC-hbr;config=" << audio_config
                 << ";sizeLength=13;indexLength=3;indexDeltaLength=3\r\na=control:trackID=1\r\na=sendonly\r\n";
            if (srtp) text << "a=crypto:1 AES_CM_128_HMAC_SHA1_80 " << srtp->inline_key() << "\r\n";
        }
        return text.str();
    }
    bool open_udp_pair(Track& track, const Client& client, std::uint16_t client_port) {
        // Reserve an even ephemeral RTP port and its adjacent RTCP port.
        for (int attempt = 0; attempt < 64; ++attempt) {
            OwnedSocket rtp(::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP));
            OwnedSocket rtcp(::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP));
            if (rtp.value == no_socket || rtcp.value == no_socket ||
                !nonblocking(rtp.value) || !nonblocking(rtcp.value)) return false;
            sockaddr_in address{};
            address.sin_family = AF_INET;
            address.sin_addr.s_addr = htonl(INADDR_ANY);
            if (bind(rtp.value, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0) return false;
            const auto rtp_port = local_port(rtp.value);
            if (!rtp_port || (rtp_port & 1) || rtp_port == 65535) continue;
            address.sin_port = htons(static_cast<std::uint16_t>(rtp_port + 1));
            if (bind(rtcp.value, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0) continue;
            track.rtp = std::move(rtp);
            track.rtcp = std::move(rtcp);
            track.destination = track.feedback = client.peer;
            track.destination.sin_port = htons(client_port);
            track.feedback.sin_port = htons(static_cast<std::uint16_t>(client_port + 1));
            return true;
        }
        return false;
    }
    void handle(Client& client, const Request& request) {
        const auto path = resource_path(request.uri);
        const bool aggregate = path == "/live" || path == "/live/";
        const bool video = path == "/live/trackID=0";
        const bool audio = audio_enabled && path == "/live/trackID=1";
        if (!(aggregate || (request.method == "SETUP" && (video || audio)) ||
              (request.method == "OPTIONS" && path == "*"))) {
            reply(client, request, 404);
            return;
        }
        if (!authorization.empty() && (request.method == "DESCRIBE" || request.method == "SETUP" ||
                                       request.method == "PLAY")) {
            const auto space = request.authorization.find_first_of(" \t");
            if (space == std::string_view::npos ||
                !equal_ci(request.authorization.substr(0, space), "Basic") ||
                trim(request.authorization.substr(space + 1)) != authorization) {
                reply(client, request, 401, "WWW-Authenticate: Basic realm=\"EndoscopeRTSP\"\r\n");
                return;
            }
        }
        if (request.has_session && (client.session.empty() || request.session != client.session)) {
            reply(client, request, 454);
            return;
        }
        if (request.method == "OPTIONS") {
            reply(client, request, 200, public_header);
        } else if (request.method == "DESCRIBE") {
            if (sps.empty() || pps.empty()) {
                reply(client, request, 503, "Retry-After: 1\r\n");
                return;
            }
            reply(client, request, 200, "Content-Type: application/sdp\r\nContent-Base: " +
                client.base_url + "\r\n", sdp(client));
        } else if (request.method == "SETUP") {
            auto& track = client.tracks[audio ? 1 : 0];
            if (client.playing || track.setup) { reply(client, request, 455); return; }
            if (!client.session.empty() && !request.has_session) { reply(client, request, 454); return; }
            const auto transport = parse_transport(request.transport, bool(srtp));
            if (!transport) { reply(client, request, 461); return; }
            if (srtp && secure_ssrc_count == (std::uint64_t(1) << 32)) {
                reply(client, request, 453);
                return;
            }
            if (transport->tcp) {
                for (const auto& other : client.tracks) {
                    if (other.setup && other.tcp &&
                        (other.rtp_channel == transport->first || other.rtcp_channel == transport->first ||
                         other.rtp_channel == transport->second || other.rtcp_channel == transport->second)) {
                        reply(client, request, 461);
                        return;
                    }
                }
            } else if (!open_udp_pair(track, client, transport->first)) {
                reply(client, request, 453);
                return;
            }
            if (!has_transport(client, transport->tcp))
                (transport->tcp ? tcp_sessions : udp_sessions).fetch_add(1, std::memory_order_relaxed);
            track.tcp = transport->tcp;
            track.rtp_channel = static_cast<std::uint8_t>(transport->first);
            track.rtcp_channel = static_cast<std::uint8_t>(transport->second);
            if (srtp) { track.ssrc = secure_ssrc++; ++secure_ssrc_count; }
            else track.ssrc = random();
            const std::size_t packet_mtu = srtp ? 1190 : 1200;
            if (audio) track.audio_packetizer = RtpAacPacketizer({packet_mtu, 97, track.ssrc,
                static_cast<std::uint16_t>(random())});
            else track.video_packetizer = RtpH264Packetizer({packet_mtu, 96, track.ssrc,
                static_cast<std::uint16_t>(random())});
            track.setup = true;
            if (client.session.empty()) {
                client.session = hex32(random()) + hex32(static_cast<std::uint32_t>(++session_serial));
                active_sessions.fetch_add(1, std::memory_order_relaxed);
            }
            std::string transport_header;
            if (track.tcp) transport_header = std::string(srtp ? "RTP/SAVP/TCP;unicast;interleaved=" :
                                                               "RTP/AVP/TCP;unicast;interleaved=") +
                std::to_string(transport->first) + "-" + std::to_string(transport->second);
            else {
                const auto server_port = local_port(track.rtp.value);
                transport_header = std::string(srtp ? "RTP/SAVP;unicast;client_port=" :
                                                     "RTP/AVP;unicast;client_port=") + std::to_string(transport->first) + "-" +
                    std::to_string(transport->second) + ";server_port=" + std::to_string(server_port) + "-" +
                    std::to_string(server_port + 1);
            }
            reply(client, request, 200, "Session: " + client.session + ";timeout=" + session_timeout +
                "\r\nTransport: " +
                transport_header + ";ssrc=" + hex32(track.ssrc) + "\r\n");
        } else if (request.method == "PLAY" || request.method == "TEARDOWN") {
            if (!request.has_session || client.session.empty()) { reply(client, request, 454); return; }
            const auto session_header = "Session: " + client.session + "\r\n";
            if (request.method == "TEARDOWN") {
                reply(client, request, 200, session_header);
                end_session(client);
                return;
            }
            if (client.playing) { reply(client, request, 455); return; }
            if (request.has_range && request.range != "npt=0.000-" &&
                request.range != "npt=0-" && request.range != "npt=now-") {
                reply(client, request, 457);
                return;
            }
            client.playing = true;
            client.awaiting_idr = true;
            if (client.tracks[0].setup) keyframe_requested = true;
            reply(client, request, 200, session_header + "Range: npt=now-\r\n");
        } else {
            reply(client, request, 405, "Allow: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n");
        }
    }
    void malformed(Client& client, const Request& request = {}, int status = 400) {
        reply(client, request, status);
        client.closing = true;
        end_session(client);
    }
    void retransmit(Client& client, Track& track, std::uint16_t sequence) {
        const auto& packet = client.video_history[sequence % video_history_size];
        if (packet.empty() || read_be16(packet.data() + 2) != sequence) return;
        bool sent;
        if (track.tcp) sent = interleave(client, track.rtp_channel, packet);
        else sent = sendto(track.rtp.value, reinterpret_cast<const char*>(packet.data()),
            static_cast<int>(packet.size()), send_flags, reinterpret_cast<const sockaddr*>(&track.destination),
            sizeof(track.destination)) == static_cast<int>(packet.size());
        if (!sent) return;
        // History holds the exact wire datagram, including SRTP ciphertext/tag.
        // Never re-protect a retransmission or consume another packet index.
        rtp_retransmitted_packets.fetch_add(1, std::memory_order_relaxed);
        packets_sent.fetch_add(1, std::memory_order_relaxed);
        ++track.packet_count;
        track.octet_count += static_cast<std::uint32_t>(packet.size() - 12 - (srtp ? 10 : 0));
    }
    void feedback(Client& client, Track& track, std::span<const std::uint8_t> bytes) {
        if (srtp) {
            rtcp_plain.assign(bytes.begin(), bytes.end());
            if (!srtp->unprotect_rtcp(rtcp_plain)) {
                srtcp_auth_failures.store(srtp->srtcp_auth_failures(), std::memory_order_relaxed);
                return;
            }
            bytes = rtcp_plain;
        }
        if (!valid_feedback(bytes)) return;
        for (std::size_t offset = 0; offset < bytes.size() && client.tcp.value != no_socket;) {
            const auto* packet = bytes.data() + offset;
            const auto count = unsigned(packet[0] & 31);
            const auto size = (std::size_t(read_be16(packet + 2)) + 1) * 4;
            const auto content = size - ((packet[0] & 0x20) ? packet[size - 1] : 0);
            if (packet[1] == 201) {
                for (unsigned block = 0; block < count; ++block) {
                    if (read_be32(packet + 8 + block * 24) == track.ssrc) {
                        client.activity = Clock::now();
                        break;
                    }
                }
            } else if (packet[1] == 205 && count == 1 && &track == &client.tracks[0] &&
                       read_be32(packet + 8) == track.ssrc) {
                rtcp_nack_received.fetch_add(1, std::memory_order_relaxed);
                for (std::size_t at = 12; at < content && client.tcp.value != no_socket; at += 4) {
                    const auto pid = read_be16(packet + at), blp = read_be16(packet + at + 2);
                    retransmit(client, track, pid);
                    for (unsigned bit = 0; bit < 16 && client.tcp.value != no_socket; ++bit)
                        if (blp & (1u << bit))
                            retransmit(client, track, static_cast<std::uint16_t>(pid + bit + 1));
                }
            }
            offset += size;
        }
    }
    void parse(Client& client, unsigned& requests) {
        while (requests < 8 && !client.closing && client.tcp.value != no_socket && !client.input.empty()) {
            if (client.input.front() == '$') {
                if (client.input.size() < 4) return;
                const auto channel = static_cast<std::uint8_t>(client.input[1]);
                const std::size_t size = (std::size_t(static_cast<std::uint8_t>(client.input[2])) << 8) |
                                         static_cast<std::uint8_t>(client.input[3]);
                const auto feedback_track = std::find_if(client.tracks.begin(), client.tracks.end(),
                    [channel](const Track& track) {
                        return track.setup && track.tcp && track.rtcp_channel == channel;
                    });
                if (feedback_track == client.tracks.end() || (!srtp && size < 4)) { malformed(client); return; }
                if (client.input.size() < size + 4) return;
                feedback(client, *feedback_track,
                    {reinterpret_cast<const std::uint8_t*>(client.input.data() + 4), size});
                client.input.erase(0, size + 4);
                ++requests;
                continue;
            }
            const auto end = client.input.find("\r\n\r\n");
            if (end == std::string::npos) {
                if (client.input.size() >= max_header) malformed(client);
                return;
            }
            Request request;
            const auto header_size = end + 4;
            const auto status = header_size > max_header ? 400 :
                parse_header(std::string_view(client.input).substr(0, header_size), request);
            if (status != 0) { malformed(client, request, status); return; }
            const auto total = header_size + request.body_size;
            if (client.input.size() < total) return;
            ++requests;
            client.activity = Clock::now();
            handle(client, request);
            client.input.erase(0, total);
        }
    }
    void write(Client& client) {
        std::size_t budget = 65536;
        for (unsigned calls = 0; calls < 8 && budget && client.tcp.value != no_socket &&
             client.output_offset < client.output.size(); ++calls) {
            const auto count = std::min(budget, client.output.size() - client.output_offset);
            const auto sent = ::send(client.tcp.value, client.output.data() + client.output_offset,
                static_cast<int>(count), send_flags);
            if (sent < 0) {
                if (!would_block()) disconnect(client);
                return;
            }
            if (sent == 0) { disconnect(client); return; }
            client.output_offset += static_cast<std::size_t>(sent);
            budget -= static_cast<std::size_t>(sent);
        }
        if (client.output_offset == client.output.size()) {
            client.output.clear();
            client.output_offset = 0;
            if (client.closing && client.tcp.value != no_socket) {
                if (!client.output_shutdown) {
#ifdef _WIN32
                    shutdown(client.tcp.value, SD_SEND);
#else
                    shutdown(client.tcp.value, SHUT_WR);
#endif
                    client.output_shutdown = true;
                    client.closing_deadline = Clock::now() + std::chrono::milliseconds(250);
                }
                std::array<char, 4096> discarded{};
                for (unsigned reads = 0; reads < 8; ++reads) {
                    const auto count = recv(client.tcp.value, discarded.data(),
                        static_cast<int>(discarded.size()), 0);
                    if (count == 0 || (count < 0 && !would_block())) { disconnect(client); break; }
                    if (count < 0) break;
                }
                if (Clock::now() >= client.closing_deadline) disconnect(client);
            }
        }
    }
    void rtcp_poll(Client& client, Track& track, Clock::time_point now, int clock_rate) {
        if (!track.setup || client.tcp.value == no_socket) return;
        if (!track.tcp) {
            // Receive the entire possible UDP datagram; a truncated valid prefix
            // must never hide an invalid compound tail.
            std::array<std::uint8_t, 65536> bytes;
            for (int attempt = 0; attempt < 8; ++attempt) {
                sockaddr_in peer{};
                SocketLength size = sizeof(peer);
                const auto count = recvfrom(track.rtcp.value, reinterpret_cast<char*>(bytes.data()),
                    static_cast<int>(bytes.size()), 0, reinterpret_cast<sockaddr*>(&peer), &size);
                if (count < 0) break;
                if (size != sizeof(peer) || peer.sin_family != AF_INET ||
                    peer.sin_addr.s_addr != track.feedback.sin_addr.s_addr ||
                    peer.sin_port != track.feedback.sin_port) continue;
                feedback(client, track, {bytes.data(), static_cast<std::size_t>(count)});
            }
        }
        if (!track.packet_count || now < track.next_report) return;
        const auto wall_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(now - track.rtp_time).count();
        const auto elapsed_ticks = (elapsed_us / 1000000) * clock_rate +
                                   (elapsed_us % 1000000) * clock_rate / 1000000;
        auto report = build_rtcp_sender_report({track.ssrc, rtcp_ntp_timestamp(wall_us),
            track.last_timestamp + static_cast<std::uint32_t>(elapsed_ticks),
            track.packet_count, track.octet_count}, "endoscope-rtsp");
        if (srtp) {
            if (!srtp->protect_rtcp(report))
                throw std::runtime_error("SRTCP rejected outgoing RTSP sender report");
            srtcp_protected_packets.fetch_add(1, std::memory_order_relaxed);
        }
        // Advance before interleave(), which may reset the track on overflow.
        track.next_report = now + std::chrono::seconds(5);
        if (track.tcp) interleave(client, track.rtcp_channel, report);
        else sendto(track.rtcp.value, reinterpret_cast<const char*>(report.data()), static_cast<int>(report.size()),
            send_flags, reinterpret_cast<const sockaddr*>(&track.feedback), sizeof(track.feedback));
    }
    void poll() {
        if (listener.value == no_socket) return;
        const auto now = Clock::now();
        for (unsigned accepted = 0; accepted < 8; ++accepted) {
            sockaddr_in peer{};
            SocketLength size = sizeof(peer);
            OwnedSocket socket(accept(listener.value, reinterpret_cast<sockaddr*>(&peer), &size));
            if (socket.value == no_socket) break;
            if (clients.size() == max_clients || !nonblocking(socket.value)) continue;
            const int no_delay = 1;
            setsockopt(socket.value, IPPROTO_TCP, TCP_NODELAY,
                       reinterpret_cast<const char*>(&no_delay), sizeof(no_delay));
#ifdef SO_NOSIGPIPE
            const int enabled = 1;
            setsockopt(socket.value, SOL_SOCKET, SO_NOSIGPIPE, &enabled, sizeof(enabled));
#endif
            auto client = std::make_unique<Client>();
            client->base_url = local_url(socket.value, port);
            client->peer = peer;
            client->tcp = std::move(socket);
            clients.push_back(std::move(client));
        }
        for (auto& owned : clients) {
            auto& client = *owned;
            unsigned requests = 0;
            parse(client, requests);
            std::array<char, 4096> buffer{};
            for (unsigned reads = 0; reads < 8 && requests < 8 && !client.closing &&
                 client.tcp.value != no_socket; ++reads) {
                const auto capacity = std::min(buffer.size(), max_input - client.input.size());
                if (!capacity) break;
                const auto received = recv(client.tcp.value, buffer.data(), static_cast<int>(capacity), 0);
                if (received < 0) { if (!would_block()) disconnect(client); break; }
                if (received == 0) { disconnect(client); break; }
                client.input.append(buffer.data(), static_cast<std::size_t>(received));
                parse(client, requests);
            }
            rtcp_poll(client, client.tracks[0], now, 90000);
            rtcp_poll(client, client.tracks[1], now, 48000);
            if (client.tcp.value != no_socket && now - client.activity >= timeout) {
                if (!client.session.empty()) rtsp_sessions_reaped.fetch_add(1, std::memory_order_relaxed);
                disconnect(client);
                continue;
            }
            write(client);
        }
        clients.erase(std::remove_if(clients.begin(), clients.end(), [](const auto& client) {
            return client->tcp.value == no_socket;
        }), clients.end());
    }
    bool send_packets(Client& client, Track& track,
                      std::vector<std::vector<std::uint8_t>>& packets,
                      std::uint32_t timestamp, bool audio) {
        bool complete = true, any = false;
        for (auto& packet : packets) {
            const auto payload_octets = packet.size() - 12;
            if (srtp) {
                if (!srtp->protect_rtp(packet))
                    throw std::runtime_error("SRTP rejected outgoing RTSP media packet");
                srtp_protected_packets.fetch_add(1, std::memory_order_relaxed);
            }
            if (track.tcp && client.output.size() - client.output_offset >= 65536) {
                write(client);
                if (client.tcp.value == no_socket) return false;
            }
            bool sent;
            if (track.tcp) sent = interleave(client, track.rtp_channel, packet);
            else sent = sendto(track.rtp.value, reinterpret_cast<const char*>(packet.data()),
                static_cast<int>(packet.size()), send_flags, reinterpret_cast<const sockaddr*>(&track.destination),
                sizeof(track.destination)) == static_cast<int>(packet.size());
            if (client.tcp.value == no_socket) return false;
            if (sent) {
                if (!audio) {
                    const auto sequence = read_be16(packet.data() + 2);
                    client.video_history[sequence % video_history_size].assign(packet.begin(), packet.end());
                }
                packets_sent.fetch_add(1, std::memory_order_relaxed);
                if (audio) audio_packets_sent.fetch_add(1, std::memory_order_relaxed);
                ++track.packet_count;
                track.octet_count += static_cast<std::uint32_t>(payload_octets);
                any = true;
            } else complete = false;
        }
        const auto now = Clock::now();
        if (any) { track.last_timestamp = timestamp; track.rtp_time = now; }
        rtcp_poll(client, track, now, audio ? 48000 : 90000);
        write(client);
        return complete && client.tcp.value != no_socket;
    }
    void send(std::span<const std::uint8_t> annexb, std::int64_t pts_us) {
        if (listener.value == no_socket) return;
        if (annexb.size() > max_au) throw std::invalid_argument("RTSP H264 access unit is too large");
        const auto nals = split_h264_annexb(annexb);
        bool idr = false;
        for (const auto nal : nals) {
            const auto type = nal.front() & 31;
            if (type == 5) idr = true;
            if (type != 7 && type != 8) continue;
            if (nal.size() > max_parameter_set || (type == 7 && nal.size() < 4))
                throw std::invalid_argument("RTSP invalid H264 parameter set");
            auto& cached = type == 7 ? sps : pps;
            if (cached.size() != nal.size() || !std::equal(cached.begin(), cached.end(), nal.begin())) {
                cached.assign(nal.begin(), nal.end());
                ++sdp_version;
            }
        }
        const bool bootstrap_ready = idr && !sps.empty() && !pps.empty();
        std::vector<std::uint8_t> bootstrap;
        const auto timestamp = static_cast<std::uint32_t>(
            (pts_us / 1000000) * 90000 + (pts_us % 1000000) * 9 / 100);
        for (auto& owned : clients) {
            auto& client = *owned;
            auto& track = client.tracks[0];
            if (!client.playing || !track.setup || client.closing || client.tcp.value == no_socket) continue;
            auto access_unit = annexb;
            if (client.awaiting_idr) {
                if (!bootstrap_ready) continue;
                if (bootstrap.empty()) {
                    bootstrap.reserve(annexb.size() + sps.size() + pps.size() + 8);
                    const auto append = [&](std::span<const std::uint8_t> nal) {
                        bootstrap.insert(bootstrap.end(), {0, 0, 0, 1});
                        bootstrap.insert(bootstrap.end(), nal.begin(), nal.end());
                    };
                    append(sps);
                    append(pps);
                    for (const auto nal : nals)
                        if ((nal[0] & 31) != 7 && (nal[0] & 31) != 8) append(nal);
                }
                access_unit = bootstrap;
            }
            auto packets = track.video_packetizer.packetize(access_unit, timestamp);
            if (!send_packets(client, track, packets, timestamp, false)) {
                if (client.tcp.value != no_socket) {
                    client.awaiting_idr = true;
                    keyframe_requested = true;
                }
            } else client.awaiting_idr = false;
        }
    }
    void send_audio(std::span<const std::uint8_t> raw_aac, std::int64_t pts_us) {
        if (listener.value == no_socket || !audio_enabled) return;
        if (raw_aac.empty() || raw_aac.size() > 8191)
            throw std::invalid_argument("RTSP AAC-hbr AU size must be 1..8191");
        const auto timestamp = static_cast<std::uint32_t>(
            (pts_us / 1000000) * 48000 + (pts_us % 1000000) * 48 / 1000);
        for (auto& owned : clients) {
            auto& client = *owned;
            auto& track = client.tracks[1];
            if (!client.playing || !track.setup || client.closing || client.tcp.value == no_socket) continue;
            auto packets = track.audio_packetizer.packetize(raw_aac, timestamp);
            send_packets(client, track, packets, timestamp, true);
        }
    }
};

RtspLiteServer::RtspLiteServer(std::uint16_t port, int width, int height, double fps,
                               std::string auth, bool audio_enabled, std::string audio_config,
                               double timeout_sec, std::string srtp_key)
    : impl_(std::make_unique<Impl>(port, width, height, fps, std::move(auth), audio_enabled,
                                   std::move(audio_config), timeout_sec, std::move(srtp_key))) {}
RtspLiteServer::~RtspLiteServer() = default;
void RtspLiteServer::poll() { impl_->poll(); }
void RtspLiteServer::close() noexcept { impl_->close(); }
void RtspLiteServer::send(std::span<const std::uint8_t> annexb, std::int64_t pts_us) {
    impl_->send(annexb, pts_us);
}
void RtspLiteServer::send_audio(std::span<const std::uint8_t> raw_aac, std::int64_t pts_us) {
    impl_->send_audio(raw_aac, pts_us);
}
bool RtspLiteServer::take_keyframe_request() noexcept {
    return std::exchange(impl_->keyframe_requested, false);
}
RtspServerStats RtspLiteServer::stats() const noexcept {
    return {impl_->active_sessions.load(std::memory_order_relaxed),
        impl_->published_port.load(std::memory_order_relaxed),
        impl_->packets_sent.load(std::memory_order_relaxed),
        impl_->tcp_sessions.load(std::memory_order_relaxed),
        impl_->udp_sessions.load(std::memory_order_relaxed),
        impl_->audio_packets_sent.load(std::memory_order_relaxed),
        impl_->rtsp_sessions_reaped.load(std::memory_order_relaxed),
        impl_->rtcp_nack_received.load(std::memory_order_relaxed),
        impl_->rtp_retransmitted_packets.load(std::memory_order_relaxed),
        impl_->srtp_protected_packets.load(std::memory_order_relaxed), 0,
        impl_->srtcp_protected_packets.load(std::memory_order_relaxed),
        impl_->srtcp_auth_failures.load(std::memory_order_relaxed)};
}

}  // namespace rt
