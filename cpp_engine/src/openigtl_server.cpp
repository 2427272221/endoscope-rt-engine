#include "openigtl_server.hpp"
#include "lumen_mosaic.hpp"
#include "lumen_odometry.hpp"
#include "boundary_uncertainty.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <format>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace rt {
namespace {
using Bytes = std::vector<std::uint8_t>;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
constexpr std::size_t header_size = 58;

// OpenIGTLink uses non-reflected CRC-64/ECMA-182 with zero initial and final XOR.
constexpr auto crc_table = [] {
    std::array<std::array<std::uint64_t, 256>, 8> tables{};
    for (std::uint64_t i = 0; i < 256; ++i) {
        auto n = i << 56;
        for (int bit = 0; bit < 8; ++bit)
            n = (n << 1) ^ ((n >> 63) ? 0x42F0E1EBA9EA3693ULL : 0);
        tables[0][i] = n;
    }
    for (std::size_t k = 1; k < tables.size(); ++k) {
        for (std::size_t i = 0; i < 256; ++i) {
            const auto n = tables[k - 1][i];
            tables[k][i] = (n << 8) ^ tables[0][n >> 56];
        }
    }
    return tables;
}();

void number(Bytes& out, std::uint64_t n, int count) {
    for (int i = count - 1; i >= 0; --i) out.push_back(static_cast<std::uint8_t>(n >> (8 * i)));
}

void fixed(Bytes& out, std::string_view text, std::size_t width) {
    if (text.size() > width) throw std::invalid_argument("IGTL field too long");
    out.insert(out.end(), text.begin(), text.end());
    out.insert(out.end(), width - text.size(), 0);
}

void floats(Bytes& out, std::span<const float> values) {
    for (float x : values) number(out, std::bit_cast<std::uint32_t>(x), 4);
}

void begin_message(Bytes& out, const IgtlFrame& frame, std::string_view type,
                   std::string_view device, std::size_t length, std::size_t index_bytes = 2,
                   std::size_t data_bytes = 0) {
    // Protocol v3 uses general header v2. Both metadata sections follow the content.
    const auto body = 12 + length + index_bytes + data_bytes;
    out.reserve(header_size + body);
    number(out, 2, 2);
    fixed(out, type, 12);
    fixed(out, device, 20);
    number(out, frame.timestamp, 8);
    number(out, body, 8);
    number(out, 0, 8);
    number(out, 12, 2);
    number(out, index_bytes, 2);
    number(out, data_bytes, 4);
    number(out, frame.id, 4);
}

#ifdef _WIN32
using Socket = SOCKET;
using AddressSize = int;
constexpr Socket invalid = INVALID_SOCKET;
void release(Socket fd) { if (fd != invalid) closesocket(fd); }
bool retry() { return WSAGetLastError() == WSAEWOULDBLOCK; }
bool nonblocking(Socket fd) {
    u_long value = 1;
    return ioctlsocket(fd, FIONBIO, &value) == 0;
}
constexpr int send_flags = 0;
#else
using Socket = int;
using AddressSize = socklen_t;
constexpr Socket invalid = -1;
void release(Socket fd) { if (fd != invalid) ::close(fd); }
bool retry() { return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR; }
bool nonblocking(Socket fd) { return fcntl(fd, F_SETFL, O_NONBLOCK) == 0; }
constexpr int send_flags = MSG_NOSIGNAL;
#endif
} // namespace

std::uint64_t OpenIgtlServer::timestamp() noexcept {
    using namespace std::chrono;
    const auto ns = static_cast<std::uint64_t>(duration_cast<nanoseconds>(
        system_clock::now().time_since_epoch()).count());
    return ((ns / 1000000000) << 32) | (((ns % 1000000000) << 32) / 1000000000);
}

std::uint64_t OpenIgtlServer::crc64(std::span<const std::uint8_t> data) noexcept {
    std::uint64_t n = 0;
    const auto& t = crc_table;
    while (data.size() >= 8) {
        n = t[7][(n >> 56) ^ data[0]] ^ t[6][((n >> 48) & 255) ^ data[1]] ^
            t[5][((n >> 40) & 255) ^ data[2]] ^ t[4][((n >> 32) & 255) ^ data[3]] ^
            t[3][((n >> 24) & 255) ^ data[4]] ^ t[2][((n >> 16) & 255) ^ data[5]] ^
            t[1][((n >> 8) & 255) ^ data[6]] ^ t[0][(n & 255) ^ data[7]];
        data = data.subspan(8);
    }
    for (const auto b : data) n = (n << 8) ^ t[0][(n >> 56) ^ b];
    return n;
}

OpenIgtlServer::Bundle OpenIgtlServer::encode(const IgtlFrame& f) {
    if (f.width < 1 || f.height < 1 || f.width > 65535 || f.height > 65535 ||
        !f.bgr || f.stride < 3u * f.width || !(f.spacing > 0))
        throw std::invalid_argument("invalid IGTL frame");
    Bundle result;
    auto& [image, transform, points] = result;
    const std::size_t row_bytes = 3u * f.width;
    begin_message(image, f, "IMAGE", "EndoscopeRGB", 72 + row_bytes * f.height);
    image.insert(image.end(), {0, 1, 3, 3, 1, 1});  // IMAGE v1, RGB uint8, big endian, RAS
    const auto dimensions = [&] {
        number(image, f.width, 2);
        number(image, f.height, 2);
        number(image, 1, 2);
    };
    dimensions();
    floats(image, std::array<float, 12>{f.spacing, 0, 0, 0, f.spacing, 0, 0, 0, 1, 0, 0, 0});
    number(image, 0, 6);
    dimensions();
    const auto start = image.size();
    image.resize(start + row_bytes * f.height);
    auto* dst = image.data() + start;
    for (int y = 0; y < f.height; ++y) {
        const auto* src = f.bgr + y * f.stride;
        for (int x = 0; x < f.width; ++x, src += 3, dst += 3) {
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
        }
    }
    number(image, 0, 2);
    if (f.lumen) {
        const auto& s = *f.lumen;
        const auto code = [](int value) { return value ? std::to_string(value) : std::string("null"); };
        const auto b = f.boundary ? *f.boundary : BoundaryStats{};
        const auto o = f.odometry ? *f.odometry : OdometryStats{};
        const std::array<std::pair<std::string_view, std::string>, 10> metadata{{
            {"odom_lcc_gain", std::format("{}", o.odom_lcc_gain)},
            {"odom_radial_offset_mm", std::format("{}", o.odom_radial_offset_mm)},
            {"odom_damped_steps", std::to_string(o.odom_damped_steps)},
            {"lumen_coverage_pct", std::format("{}", s.lumen_coverage_pct)},
            {"lumen_keyframes_count", std::to_string(s.lumen_keyframes_count)},
            {"paris_class_code", code(s.phenotype.paris_class_code)},
            {"nice_class_code", code(s.phenotype.nice_class_code)},
            {"boundary_uncertainty_score", std::format("{}", b.boundary_uncertainty_score)},
            {"contour_uncertainty_mm", std::format("{}", b.contour_uncertainty_mm)},
            {"size_risk_tier", std::to_string(b.size_risk_tier)}
        }};
        std::size_t bytes = 0;
        for (const auto& [key, value] : metadata) bytes += key.size() + value.size();
        begin_message(transform, f, "TRANSFORM", "ProbeToRAS", 48, 2 + 8 * metadata.size(), bytes);
        floats(transform, f.transform);
        number(transform, metadata.size(), 2);
        for (const auto& [key, value] : metadata) {
            number(transform, key.size(), 2);
            number(transform, 3, 2); // US-ASCII
            number(transform, value.size(), 4);
        }
        for (const auto& [key, value] : metadata) {
            transform.insert(transform.end(), key.begin(), key.end());
            transform.insert(transform.end(), value.begin(), value.end());
        }
    } else {
        begin_message(transform, f, "TRANSFORM", "ProbeToRAS", 48);
        floats(transform, f.transform);
        number(transform, 0, 2);
    }
    begin_message(points, f, "POINT", "PolypMemory", 136 * f.points.size());
    for (const auto& p : f.points) {
        if (p.tool) {
            // POINT name indicates presence. Keep radius geometric and use the group for state and mm.
            fixed(points, "ToolTip", 64);
            const auto distance = p.distance_mm >= 0 ? std::format("{:.8g}", p.distance_mm) : "NA";
            fixed(points, std::format("Tool/{}/{}mm", p.frozen ? "Frozen" : "Live", distance), 32);
            number(points, 0xff9755ffu, 4);
        } else {
            fixed(points, (p.ghost ? "Ghost-" : "Lock-") + std::to_string(p.id), 64);
            fixed(points, p.ghost ? "Ghost" : "Locked", 32);
            number(points, p.ghost ? 0xffbf60ffu : 0x31dec5ffu, 4);
        }
        floats(points, p.position);
        number(points, std::bit_cast<std::uint32_t>(p.radius), 4);
        fixed(points, "", 20);  // World coordinates, no owning image.
    }
    number(points, 0, 2);
    for (auto& packet : result) {
        auto crc = crc64(std::span(packet).subspan(header_size));
        for (int i = 0; i < 8; ++i, crc >>= 8)
            packet[57 - i] = static_cast<std::uint8_t>(crc);
    }
    return result;
}

struct OpenIgtlServer::Impl {
    using Shared = std::shared_ptr<const Bundle>;
    struct Client {
        Socket fd = invalid;
        Shared current, next;
        std::size_t packet = 0, offset = 0;
    };
    Socket listener = invalid;
    std::array<Client, 8> peers{};
    std::thread worker;
    std::mutex mutex;
    std::condition_variable ready;
    IgtlStats totals;
    Shared pending;
    bool stopping = false, initialized = false;

    void accept_peers() {
        for (auto& peer : peers) {
            if (peer.fd != invalid) continue;
            const Socket fd = ::accept(listener, nullptr, nullptr);
            if (fd == invalid) break;
            if (!nonblocking(fd)) { release(fd); continue; }
            const int one = 1;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
            peer.fd = fd;
        }
    }

    static bool pump(Client& peer, const Shared& latest, IgtlStats& delta) {
        char discard[1024];
        const auto received = ::recv(peer.fd, discard, sizeof(discard), 0);
        if (!received || (received < 0 && !retry())) return false;
        // Never replace a partially written bundle. Only the waiting frame can expire.
        if (latest) peer.next = latest;
        if (!peer.current) peer.current = std::move(peer.next);
        for (int attempt = 0; peer.current && attempt < 12; ++attempt) {
            const auto& data = (*peer.current)[peer.packet];
            const auto count = static_cast<int>(std::min<std::size_t>(data.size() - peer.offset, 256 * 1024));
            const auto sent = ::send(peer.fd, reinterpret_cast<const char*>(data.data() + peer.offset),
                                     count, send_flags);
            if (sent <= 0) return sent < 0 && retry();
            delta.bytes += sent;
            peer.offset += sent;
            if (peer.offset == data.size()) {
                ++delta.packets;
                peer.offset = 0;
                if (++peer.packet == peer.current->size()) {
                    peer.packet = 0;
                    peer.current = std::move(peer.next);
                }
            }
        }
        return true;
    }

    void run() {
        auto deadline = Clock::time_point::max();
        bool busy = false;
        for (;;) {
            Shared latest;
            {
                std::unique_lock lock(mutex);
                ready.wait_for(lock, busy ? 1ms : 5ms, [&] {
                    return pending || (stopping && deadline == Clock::time_point::max());
                });
                if (stopping && deadline == Clock::time_point::max()) deadline = Clock::now() + 200ms;
                latest = std::move(pending);
            }
            if (deadline == Clock::time_point::max()) accept_peers();
            IgtlStats delta;
            busy = false;
            for (auto& peer : peers) {
                if (peer.fd == invalid) continue;
                if (!pump(peer, latest, delta)) {
                    release(peer.fd);
                    peer = {};
                    continue;
                }
                ++delta.clients;
                busy = busy || peer.current != nullptr;
            }
            std::lock_guard lock(mutex);
            totals.clients = delta.clients;
            totals.bytes += delta.bytes;
            totals.packets += delta.packets;
            if (deadline != Clock::time_point::max() && (!busy || Clock::now() >= deadline)) break;
        }
    }
};

OpenIgtlServer::OpenIgtlServer() : impl_(std::make_unique<Impl>()) {}
OpenIgtlServer::~OpenIgtlServer() { close(); }

void OpenIgtlServer::start(int port) {
    if (port < -1 || port > 65535) throw std::invalid_argument("invalid IGTL port");
    close();
    auto& s = *impl_;
    {
        std::lock_guard lock(s.mutex);
        s.stopping = false;
        s.totals = {};
    }
    if (!port) return;
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa)) throw std::runtime_error("IGTL WSAStartup failed");
    s.initialized = true;
#endif
    try {
        s.listener = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(static_cast<std::uint16_t>(port < 0 ? 0 : port));
        AddressSize size = sizeof(addr);
        if (s.listener == invalid || !nonblocking(s.listener) ||
            ::bind(s.listener, reinterpret_cast<sockaddr*>(&addr), size) ||
            ::listen(s.listener, 8) || ::getsockname(s.listener, reinterpret_cast<sockaddr*>(&addr), &size))
            throw std::runtime_error("cannot listen on IGTL loopback port " + std::to_string(port));
        {
            std::lock_guard lock(s.mutex);
            s.totals.port = ntohs(addr.sin_port);
        }
        s.worker = std::thread([&s] { s.run(); });
    } catch (...) {
        close();
        throw;
    }
}

void OpenIgtlServer::publish(const IgtlFrame& frame) {
    auto& s = *impl_;
    if (!stats().clients) return;
    const auto start = Clock::now();
    auto bundle = std::make_shared<Bundle>(encode(frame));
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
    {
        std::lock_guard lock(s.mutex);
        ++s.totals.frames;
        s.totals.serialization_ns += ns.count();
        s.pending = std::move(bundle);
    }
    s.ready.notify_one();
}

IgtlStats OpenIgtlServer::stats() const noexcept {
    std::lock_guard lock(impl_->mutex);
    return impl_->totals;
}

void OpenIgtlServer::close() noexcept {
    auto& s = *impl_;
    {
        std::lock_guard lock(s.mutex);
        s.stopping = true;
    }
    s.ready.notify_one();
    if (s.worker.joinable()) s.worker.join();
    for (auto& peer : s.peers) {
        release(peer.fd);
        peer = {};
    }
    release(s.listener);
    s.listener = invalid;
#ifdef _WIN32
    if (s.initialized) WSACleanup();
    s.initialized = false;
#endif
    std::lock_guard lock(s.mutex);
    s.pending.reset();
    s.totals.clients = s.totals.port = 0;
}

} // namespace rt
