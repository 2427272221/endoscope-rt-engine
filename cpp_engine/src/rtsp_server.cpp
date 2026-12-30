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
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "rtsp_server.hpp"
#include "h264_sei_codec.hpp"
#include "rtp_h264_packetizer.hpp"
#include "rtp_udp_streamer.hpp"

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
constexpr std::size_t max_input = max_header + max_body;
constexpr std::size_t max_output = 65536;
constexpr std::size_t max_parameter_set = 4096;
constexpr std::size_t max_au = 16 * 1024 * 1024;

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
    std::string_view method, uri, cseq, session, transport, range;
    std::uint32_t body_size = 0;
    bool has_session = false, has_transport = false, has_range = false;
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
std::optional<std::uint16_t> transport_port(std::string_view text) {
    const auto separator = text.find(';');
    const auto profile = trim(text.substr(0, separator));
    if (!equal_ci(profile, "RTP/AVP") && !equal_ci(profile, "RTP/AVP/UDP")) return std::nullopt;
    if (separator == std::string_view::npos) return std::nullopt;
    bool unicast = false, have_port = false, have_mode = false;
    std::uint32_t rtp = 0, rtcp = 0;
    auto remaining = text.substr(separator + 1);
    while (!remaining.empty()) {
        const auto next = remaining.find(';');
        const auto part = trim(remaining.substr(0, next));
        const auto equals = part.find('=');
        const auto name = trim(part.substr(0, equals));
        const auto value = equals == std::string_view::npos ? std::string_view{} : trim(part.substr(equals + 1));
        if (equal_ci(name, "unicast") && equals == std::string_view::npos && !unicast) {
            unicast = true;
        } else if (equal_ci(name, "client_port") && !have_port) {
            const auto dash = value.find('-');
            if (dash == std::string_view::npos || !decimal(value.substr(0, dash), rtp) ||
                !decimal(value.substr(dash + 1), rtcp) || rtp == 0 || rtp >= 65535 || rtcp != rtp + 1)
                return std::nullopt;
            have_port = true;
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
    if (!unicast || !have_port) return std::nullopt;
    return static_cast<std::uint16_t>(rtp);
}
const char* reason(int status) {
    switch (status) {
    case 200: return "OK";
    case 400: return "Bad Request";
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
    struct Client {
        OwnedSocket tcp, rtp, rtcp;
        sockaddr_in peer{}, destination{}, feedback{};
        std::string input, output, session, base_url;
        std::size_t output_offset = 0;
        bool closing = false, output_shutdown = false, playing = false, awaiting_idr = true;
        std::uint32_t ssrc = 0, last_timestamp = 0, packet_count = 0, octet_count = 0;
        RtpH264Packetizer packetizer;
        Clock::time_point activity = Clock::now(), rtp_time{}, next_report{}, closing_deadline{};
    };
    SocketRuntime runtime;
    OwnedSocket listener;
    std::vector<std::unique_ptr<Client>> clients;
    std::vector<std::uint8_t> sps, pps;
    int width, height;
    double fps;
    std::uint16_t port = 0;
    std::mt19937 random{std::random_device{}()};
    std::uint64_t session_serial = 0, sdp_version = 0;
    bool keyframe_requested = false;
    std::atomic<int> active_sessions{0};
    std::atomic<std::uint16_t> published_port{0};
    std::atomic<std::uint64_t> packets_sent{0};

    Impl(std::uint16_t requested_port, int w, int h, double rate) : width(w), height(h), fps(rate) {
        if (width <= 0 || height <= 0 || !std::isfinite(fps) || fps <= 0)
            throw std::invalid_argument("RTSP requires positive dimensions and finite positive frame rate");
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

    void close() noexcept {
        listener.reset();
        clients.clear();
        active_sessions.store(0, std::memory_order_relaxed);
        published_port.store(0, std::memory_order_relaxed);
        keyframe_requested = false;
        sps.clear();
        pps.clear();
    }
    void end_session(Client& client) {
        if (!client.session.empty()) active_sessions.fetch_sub(1, std::memory_order_relaxed);
        client.session.clear();
        client.rtp.reset();
        client.rtcp.reset();
        client.playing = false;
        client.awaiting_idr = true;
        client.packet_count = client.octet_count = 0;
    }
    void disconnect(Client& client) {
        end_session(client);
        client.tcp.reset();
    }
    void reply(Client& client, const Request& request, int status,
               std::string_view headers = {}, std::string_view body = {}) {
        if (client.output_offset) {
            client.output.erase(0, client.output_offset);
            client.output_offset = 0;
        }
        std::string response = "RTSP/1.0 " + std::to_string(status) + " " + reason(status) + "\r\n";
        if (!request.cseq.empty()) response += "CSeq: " + std::string(request.cseq) + "\r\n";
        response += "Server: EndoscopeRT\r\n";
        response.append(headers);
        response += "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n";
        if (response.size() + body.size() > max_output - client.output.size()) {
            disconnect(client);
            return;
        }
        client.output += response;
        client.output.append(body);
    }
    std::string sdp(const Client& client) const {
        std::ostringstream text;
        text.imbue(std::locale::classic());
        const auto host_end = client.base_url.find(':', 7);
        const auto host = client.base_url.substr(7, host_end - 7);
        text << "v=0\r\no=- " << port << ' ' << sdp_version << " IN IP4 " << host
             << "\r\ns=Endoscope live\r\nc=IN IP4 0.0.0.0\r\nt=0 0\r\na=control:*\r\n"
             << "m=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\n"
             << "a=fmtp:96 packetization-mode=1;profile-level-id="
             << std::hex << std::setfill('0') << std::setw(2) << unsigned(sps[1])
             << std::setw(2) << unsigned(sps[2]) << std::setw(2) << unsigned(sps[3])
             << ";sprop-parameter-sets=" << base64(sps) << ',' << base64(pps)
             << std::dec << "\r\na=framesize:96 " << width << '-' << height
             << "\r\na=framerate:" << std::setprecision(8) << fps
             << "\r\na=control:trackID=0\r\na=sendonly\r\n";
        return text.str();
    }
    bool open_udp_pair(Client& client, std::uint16_t client_port) {
        // The OS chooses an ephemeral RTP port; require an even RTP port and
        // reserve its adjacent RTCP port. Contention never causes an unbounded loop.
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
            client.rtp = std::move(rtp);
            client.rtcp = std::move(rtcp);
            client.destination = client.feedback = client.peer;
            client.destination.sin_port = htons(client_port);
            client.feedback.sin_port = htons(static_cast<std::uint16_t>(client_port + 1));
            return true;
        }
        return false;
    }
    void handle(Client& client, const Request& request) {
        const auto path = resource_path(request.uri);
        const bool aggregate = path == "/live" || path == "/live/";
        const bool track = path == "/live/trackID=0";
        if (!(aggregate || (request.method == "SETUP" && track) ||
              (request.method == "OPTIONS" && path == "*"))) {
            reply(client, request, 404);
            return;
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
            if (!client.session.empty()) { reply(client, request, 455); return; }
            const auto remote_port = transport_port(request.transport);
            if (!remote_port) { reply(client, request, 461); return; }
            if (!open_udp_pair(client, *remote_port)) { reply(client, request, 453); return; }
            client.ssrc = random();
            client.packetizer = RtpH264Packetizer({1200, 96, client.ssrc,
                static_cast<std::uint16_t>(random())});
            client.session = hex32(random()) + hex32(static_cast<std::uint32_t>(++session_serial));
            active_sessions.fetch_add(1, std::memory_order_relaxed);
            const auto server_port = local_port(client.rtp.value);
            reply(client, request, 200, "Session: " + client.session + ";timeout=60\r\nTransport: "
                "RTP/AVP;unicast;client_port=" + std::to_string(*remote_port) + "-" +
                std::to_string(*remote_port + 1) + ";server_port=" + std::to_string(server_port) +
                "-" + std::to_string(server_port + 1) + ";ssrc=" + hex32(client.ssrc) + "\r\n");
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
            keyframe_requested = true;
            // No RTP-Info rtptime is advertised before the fresh encoder IDR.
            reply(client, request, 200, session_header + "Range: npt=now-\r\n");
        } else {
            reply(client, request, 405, "Allow: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n");
        }
    }
    void parse(Client& client, unsigned& requests) {
        while (requests < 8 && !client.closing && client.tcp.value != no_socket) {
            const auto end = client.input.find("\r\n\r\n");
            if (end == std::string::npos) {
                if (client.input.size() >= max_header) {
                    reply(client, {}, 400);
                    client.closing = true;
                    end_session(client);
                }
                return;
            }
            Request request;
            const auto header_size = end + 4;
            const auto status = header_size > max_header ? 400 :
                parse_header(std::string_view(client.input).substr(0, header_size), request);
            if (status != 0) {
                reply(client, request, status);
                client.closing = true;
                end_session(client);
                return;
            }
            const auto total = header_size + request.body_size;
            if (client.input.size() < total) return;
            ++requests;
            handle(client, request);
            client.input.erase(0, total);
        }
    }
    void write(Client& client) {
        std::size_t budget = 16384;
        for (unsigned calls = 0; calls < 4 && budget && client.tcp.value != no_socket &&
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
                    // Half-close after the final response, then drain outstanding
                    // input rather than losing that response to an unread-data RST.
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
                    if (count == 0 || (count < 0 && !would_block())) {
                        disconnect(client);
                        break;
                    }
                    if (count < 0) break;
                }
                if (Clock::now() >= client.closing_deadline) disconnect(client);
            }
        }
    }
    void rtcp_poll(Client& client, Clock::time_point now) {
        if (client.rtcp.value == no_socket) return;
        std::array<char, 1500> bytes{};
        // Feedback is drained only, not trusted as an alternative destination.
        for (int count = 0; count < 8; ++count) {
            sockaddr_in source{};
            SocketLength size = sizeof(source);
            if (recvfrom(client.rtcp.value, bytes.data(), static_cast<int>(bytes.size()), 0,
                         reinterpret_cast<sockaddr*>(&source), &size) < 0) break;
        }
        if (!client.packet_count || now < client.next_report) return;
        const auto wall_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(now - client.rtp_time).count();
        const auto elapsed_ticks = (elapsed_us / 1000000) * 90000 + (elapsed_us % 1000000) * 9 / 100;
        const auto report = build_rtcp_sender_report({client.ssrc, rtcp_ntp_timestamp(wall_us),
            client.last_timestamp + static_cast<std::uint32_t>(elapsed_ticks),
            client.packet_count, client.octet_count}, "endoscope-rtsp");
        sendto(client.rtcp.value, reinterpret_cast<const char*>(report.data()), static_cast<int>(report.size()),
            send_flags, reinterpret_cast<const sockaddr*>(&client.feedback), sizeof(client.feedback));
        client.next_report = now + std::chrono::seconds(5);
    }
    void poll() {
        if (listener.value == no_socket) return;
        const auto now = Clock::now();
        // Includes rejections in the accept budget, even under connection floods.
        for (unsigned accepted = 0; accepted < 8; ++accepted) {
            sockaddr_in peer{};
            SocketLength size = sizeof(peer);
            OwnedSocket socket(accept(listener.value, reinterpret_cast<sockaddr*>(&peer), &size));
            if (socket.value == no_socket) break;
            if (clients.size() == max_clients || !nonblocking(socket.value)) continue;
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
            if (now - client.activity >= std::chrono::seconds(60)) {
                disconnect(client);
                continue;
            }
            unsigned requests = 0;
            parse(client, requests);
            std::array<char, 4096> buffer{};
            for (unsigned reads = 0; reads < 8 && requests < 8 && !client.closing &&
                 client.tcp.value != no_socket; ++reads) {
                const auto capacity = std::min(buffer.size(), max_input - client.input.size());
                if (!capacity) break;
                const auto received = recv(client.tcp.value, buffer.data(), static_cast<int>(capacity), 0);
                if (received < 0) {
                    if (!would_block()) disconnect(client);
                    break;
                }
                if (received == 0) { disconnect(client); break; }
                client.activity = now;
                client.input.append(buffer.data(), static_cast<std::size_t>(received));
                parse(client, requests);
            }
            write(client);
            rtcp_poll(client, now);
        }
        clients.erase(std::remove_if(clients.begin(), clients.end(), [](const auto& client) {
            return client->tcp.value == no_socket;
        }), clients.end());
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
        const auto now = Clock::now();
        for (auto& owned : clients) {
            auto& client = *owned;
            if (!client.playing || client.closing || client.tcp.value == no_socket) continue;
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
            const auto packets = client.packetizer.packetize(access_unit, timestamp);
            bool complete = true, any = false;
            for (const auto& packet : packets) {
                const auto sent = sendto(client.rtp.value, reinterpret_cast<const char*>(packet.data()),
                    static_cast<int>(packet.size()), send_flags,
                    reinterpret_cast<const sockaddr*>(&client.destination), sizeof(client.destination));
                if (sent == static_cast<int>(packet.size())) {
                    packets_sent.fetch_add(1, std::memory_order_relaxed);
                    ++client.packet_count;
                    client.octet_count += static_cast<std::uint32_t>(packet.size() - 12);
                    any = true;
                } else {
                    complete = false;
                }
            }
            if (!complete) {
                // Never queue/retry stale UDP. Recover a potentially damaged GOP
                // with a fresh IDR instead of feeding dependent frames to a client.
                client.awaiting_idr = true;
                keyframe_requested = true;
            } else {
                client.awaiting_idr = false;
            }
            if (any) {
                client.last_timestamp = timestamp;
                client.rtp_time = now;
            }
            rtcp_poll(client, now);
        }
    }
};

RtspLiteServer::RtspLiteServer(std::uint16_t port, int width, int height, double fps)
    : impl_(std::make_unique<Impl>(port, width, height, fps)) {}
RtspLiteServer::~RtspLiteServer() = default;
void RtspLiteServer::poll() { impl_->poll(); }
void RtspLiteServer::close() noexcept { impl_->close(); }
void RtspLiteServer::send(std::span<const std::uint8_t> annexb, std::int64_t pts_us) {
    impl_->send(annexb, pts_us);
}
bool RtspLiteServer::take_keyframe_request() noexcept {
    return std::exchange(impl_->keyframe_requested, false);
}
RtspServerStats RtspLiteServer::stats() const noexcept {
    return {impl_->active_sessions.load(std::memory_order_relaxed),
        impl_->published_port.load(std::memory_order_relaxed),
        impl_->packets_sent.load(std::memory_order_relaxed)};
}

}  // namespace rt
