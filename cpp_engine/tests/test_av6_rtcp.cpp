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
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "rtp_udp_streamer.hpp"
#include "ffmpeg_media_io.hpp"
#include "h264_sei_codec.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
void require_rtcp(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
template<class Fn>
void rejects_rtcp(Fn&& fn, const char* message) {
    try { fn(); } catch (const std::exception&) { return; }
    throw std::runtime_error(message);
}
std::uint32_t be32(const std::uint8_t* bytes) {
    return (std::uint32_t(bytes[0]) << 24) | (std::uint32_t(bytes[1]) << 16) |
        (std::uint32_t(bytes[2]) << 8) | bytes[3];
}
void put32(std::vector<std::uint8_t>& bytes, std::size_t offset, std::uint32_t value) {
    bytes[offset] = static_cast<std::uint8_t>(value >> 24);
    bytes[offset + 1] = static_cast<std::uint8_t>(value >> 16);
    bytes[offset + 2] = static_cast<std::uint8_t>(value >> 8);
    bytes[offset + 3] = static_cast<std::uint8_t>(value);
}
std::vector<std::uint8_t> rr(std::uint32_t ssrc, std::uint8_t loss, std::uint32_t jitter) {
    std::vector<std::uint8_t> bytes(32, 0);
    bytes[0] = 0x81;
    bytes[1] = 201;
    bytes[3] = 7;
    put32(bytes, 4, 0x11223344);
    put32(bytes, 8, ssrc);
    bytes[12] = loss;
    bytes[13] = 0xff;
    bytes[14] = 0xff;
    bytes[15] = 0xfe;  // Signed 24-bit cumulative loss = -2.
    put32(bytes, 16, 0x12345678);
    put32(bytes, 20, jitter);
    put32(bytes, 24, 0x98765432);
    put32(bytes, 28, 0x10000);
    return bytes;
}

void test_sr_layout_and_clocks() {
    require_rtcp(rt::rtcp_ntp_timestamp(0) == 0x83aa7e8000000000ULL,
                 "Unix epoch did not map to NTP epoch offset");
    require_rtcp(rt::rtcp_ntp_timestamp(1500000) == 0x83aa7e8180000000ULL,
                 "NTP fractional seconds are not accurate");
    require_rtcp(rt::rtcp_ntp_timestamp(-500000) == 0x83aa7e7f80000000ULL,
                 "NTP conversion mishandled a negative Unix fraction");
    constexpr std::int64_t ntp_era_wrap_unix_us = 2085978496000000LL;
    require_rtcp(rt::rtcp_ntp_timestamp(ntp_era_wrap_unix_us) == 0,
                 "NTP era did not wrap naturally at 32 seconds bits");
    const rt::RtcpSenderReport report{0x10203040, 0x123456789abcdef0ULL,
                                    0xfffffff0, 0xfedcba98, 0x76543210};
    for (const auto length : {1u, 2u, 3u, 4u, 19u, 255u}) {
        const std::string cname(length, 'x');
        const auto bytes = rt::build_rtcp_sender_report(report, cname);
        require_rtcp(bytes.size() == 28 + ((11 + length + 3) & ~std::size_t(3)),
                     "SR+SDES compound packet has incorrect padded size");
        require_rtcp(bytes[0] == 0x80 && bytes[1] == 200 && bytes[2] == 0 && bytes[3] == 6,
                     "SR common header differs from RFC3550 sender-info layout");
        require_rtcp(be32(bytes.data() + 4) == report.ssrc &&
                     be32(bytes.data() + 8) == 0x12345678 &&
                     be32(bytes.data() + 12) == 0x9abcdef0 &&
                     be32(bytes.data() + 16) == report.rtp_timestamp &&
                     be32(bytes.data() + 20) == report.packet_count &&
                     be32(bytes.data() + 24) == report.payload_octet_count,
                     "SR timestamps/counters are not in network-byte-order sender info");
        require_rtcp(bytes[28] == 0x81 && bytes[29] == 202 &&
                     (std::size_t(bytes[30]) * 256 + bytes[31] + 1) * 4 == bytes.size() - 28 &&
                     be32(bytes.data() + 32) == report.ssrc && bytes[36] == 1 &&
                     bytes[37] == length &&
                     std::equal(cname.begin(), cname.end(), bytes.begin() + 38),
                     "SDES CNAME chunk does not identify this sender");
        for (std::size_t index = 38 + length; index < bytes.size(); ++index)
            require_rtcp(bytes[index] == 0, "SDES missing END or zero alignment padding");
        // Valid sender compound can precede an RR in a larger compound datagram.
        auto compound = bytes;
        const auto feedback = rr(report.ssrc, 64, 9000);
        compound.insert(compound.end(), feedback.begin(), feedback.end());
        require_rtcp(rt::parse_rtcp_receiver_report(compound, report.ssrc).has_value(),
                     "parser rejected valid compound SR+SDES+RR");
    }
    rejects_rtcp([&] { rt::build_rtcp_sender_report(report, ""); }, "empty CNAME accepted");
    rejects_rtcp([&] { rt::build_rtcp_sender_report(report, std::string(256, 'x')); },
                 "oversized CNAME accepted");
    rejects_rtcp([&] { rt::build_rtcp_sender_report(report, std::string("x\0y", 3)); },
                 "embedded NUL CNAME accepted");
}

void test_rr_parser_and_malformed() {
    constexpr std::uint32_t ssrc = 0xabcdef12;
    const auto feedback = rr(ssrc, 64, 9000);
    const auto parsed = rt::parse_rtcp_receiver_report(feedback, ssrc);
    require_rtcp(parsed && parsed->receiver_ssrc == 0x11223344 && parsed->report_ssrc == ssrc &&
                 parsed->fraction_lost == 0.25 && parsed->jitter == 9000 &&
                 parsed->jitter_ms() == 100.0 && parsed->cumulative_lost == -2 &&
                 parsed->extended_sequence == 0x12345678 && parsed->last_sr == 0x98765432 &&
                 parsed->delay_since_last_sr == 0x10000,
                 "RR parser lost SSRC, signed cumulative loss, 90kHz jitter or timestamps");
    require_rtcp(!rt::parse_rtcp_receiver_report(feedback, ssrc + 1),
                 "RR for another report SSRC was attributed to this sender");
    auto maximum = rr(ssrc, 255, std::numeric_limits<std::uint32_t>::max());
    const auto max_report = rt::parse_rtcp_receiver_report(maximum, ssrc);
    require_rtcp(max_report && max_report->fraction_lost == 255.0 / 256.0 &&
                 std::abs(max_report->jitter_ms() - 47721858.83333333) < 0.001,
                 "maximum RR values overflowed or lost fraction normalization");
    for (std::size_t size = 0; size < feedback.size(); ++size)
        require_rtcp(!rt::parse_rtcp_receiver_report({feedback.data(), size}, ssrc),
                     "truncated RR was accepted");
    for (const auto index : {0u, 1u, 2u, 3u}) {
        auto invalid = feedback;
        invalid[index] = index == 0 ? 0x41 : index == 1 ? 202 : 0xff;
        require_rtcp(!rt::parse_rtcp_receiver_report(invalid, ssrc),
                     "RR accepted invalid version/type/length");
    }
    auto wrong_count = feedback;
    wrong_count[0] = 0x82;
    require_rtcp(!rt::parse_rtcp_receiver_report(wrong_count, ssrc), "RR accepted excess report count");
    auto multiple = rr(ssrc + 1, 255, 1);
    multiple[0] = 0x82;
    multiple[3] = 13;
    multiple.insert(multiple.end(), feedback.begin() + 8, feedback.end());
    const auto selected = rt::parse_rtcp_receiver_report(multiple, ssrc);
    require_rtcp(selected && selected->fraction_lost == 0.25 && selected->jitter_ms() == 100,
                 "RR parser did not find the matching SSRC after an unrelated block");
    auto padded = feedback;
    padded[0] |= 0x20;
    padded[3] = 8;
    padded.insert(padded.end(), {0, 0, 0, 4});
    require_rtcp(rt::parse_rtcp_receiver_report(padded, ssrc).has_value(),
                 "valid final RTCP padding was rejected");
    for (const auto padding : {0u, 33u, 255u}) {
        auto invalid = padded;
        invalid.back() = static_cast<std::uint8_t>(padding);
        require_rtcp(!rt::parse_rtcp_receiver_report(invalid, ssrc), "invalid RTCP padding accepted");
    }
    auto nonfinal_padding = padded;
    nonfinal_padding.insert(nonfinal_padding.end(), feedback.begin(), feedback.end());
    require_rtcp(!rt::parse_rtcp_receiver_report(nonfinal_padding, ssrc),
                 "non-final compound padding was accepted");
    auto compound = feedback;
    const auto sender = rt::build_rtcp_sender_report({ssrc, 0, 0, 0, 0}, "fixture");
    compound.insert(compound.end(), sender.begin() + 28, sender.end());
    require_rtcp(rt::parse_rtcp_receiver_report(compound, ssrc).has_value(),
                 "valid RR+SDES compound was rejected");
    compound[feedback.size() + 9] = 255;  // CNAME length beyond its SDES chunk.
    require_rtcp(!rt::parse_rtcp_receiver_report(compound, ssrc),
                 "valid prefix RR hid malformed trailing SDES");
    auto bad_tail = feedback;
    bad_tail.insert(bad_tail.end(), {0x80, 201, 0, 1});
    require_rtcp(!rt::parse_rtcp_receiver_report(bad_tail, ssrc),
                 "valid prefix RR hid truncated trailing packet");
}

#ifdef _WIN32
using SocketHandle = SOCKET;
constexpr SocketHandle no_socket = INVALID_SOCKET;
struct SocketRuntime {
    SocketRuntime() {
        WSADATA data{};
        require_rtcp(WSAStartup(MAKEWORD(2, 2), &data) == 0, "RTCP fixture WSAStartup failed");
    }
    ~SocketRuntime() { WSACleanup(); }
};
#else
using SocketHandle = int;
constexpr SocketHandle no_socket = -1;
struct SocketRuntime {};
#endif
struct UdpSocket {
    SocketHandle value = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    UdpSocket() { require_rtcp(value != no_socket, "RTCP fixture socket failed"); }
    UdpSocket(const UdpSocket&) = delete;
    UdpSocket& operator=(const UdpSocket&) = delete;
    ~UdpSocket() {
        if (value == no_socket) return;
#ifdef _WIN32
        closesocket(value);
#else
        close(value);
#endif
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
#ifdef _WIN32
        int size = sizeof(address);
#else
        socklen_t size = sizeof(address);
#endif
        require_rtcp(getsockname(value, reinterpret_cast<sockaddr*>(&address), &size) == 0,
                     "RTCP fixture getsockname failed");
        return ntohs(address.sin_port);
    }
    std::vector<std::uint8_t> receive(sockaddr_in* source = nullptr) const {
        fd_set ready;
        FD_ZERO(&ready);
        FD_SET(value, &ready);
        timeval wait{1, 0};
        require_rtcp(select(static_cast<int>(value + 1), &ready, nullptr, nullptr, &wait) == 1,
                     "RTCP loopback receive timed out");
        std::array<std::uint8_t, 65536> bytes;
        sockaddr_in sender{};
#ifdef _WIN32
        int size = sizeof(sender);
#else
        socklen_t size = sizeof(sender);
#endif
        const auto count = recvfrom(value, reinterpret_cast<char*>(bytes.data()),
            static_cast<int>(bytes.size()), 0, reinterpret_cast<sockaddr*>(&sender), &size);
        require_rtcp(count >= 0, "RTCP loopback receive failed");
        if (source) *source = sender;
        return {bytes.begin(), bytes.begin() + count};
    }
    void send(std::span<const std::uint8_t> bytes, const sockaddr_in& destination) const {
        require_rtcp(sendto(value, reinterpret_cast<const char*>(bytes.data()),
            static_cast<int>(bytes.size()), 0, reinterpret_cast<const sockaddr*>(&destination),
            sizeof(destination)) == static_cast<int>(bytes.size()), "RTCP loopback send failed");
    }
};
std::uint16_t unused_port() {
    UdpSocket reservation;
    require_rtcp(reservation.bind_port(), "cannot reserve RTCP fixture local port");
    return reservation.port();
}
rt::RtpUdpConfig injection_config() {
    rt::RtpUdpConfig config;
    config.destination = "127.0.0.1:35000";
    config.rtcp_port = unused_port();
    return config;
}

void test_abr_loss_jitter_recovery() {
    SocketRuntime runtime;
    const auto config = injection_config();
    rt::RtpUdpStreamer sender(config);
    const auto loss = rr(config.packetizer.ssrc, 26, 0);
    const auto stable = rr(config.packetizer.ssrc, 0, 90);
    const auto jitter = rr(config.packetizer.ssrc, 0, 4500);
    const auto medium = rr(config.packetizer.ssrc, 8, 2700);
    require_rtcp(sender.stats().abr_target_bitrate_kbps == 1200 && sender.stats().rtcp_rr_received == 0,
                 "ABR did not start at 1200 without invented receiver feedback");
    require_rtcp(!sender.ingest_rtcp(rr(config.packetizer.ssrc + 1, 255, 9000)),
                 "injected report for another sender was accepted");
    require_rtcp(sender.ingest_rtcp(loss) && sender.stats().abr_target_bitrate_kbps == 1200,
                 "ABR reacted to only one high-loss report");
    sender.ingest_rtcp(stable);
    sender.ingest_rtcp(loss);
    require_rtcp(sender.stats().abr_target_bitrate_kbps == 1200,
                 "non-consecutive congestion reports accumulated");
    sender.ingest_rtcp(loss);
    require_rtcp(sender.stats().abr_target_bitrate_kbps == 750, "sustained loss did not lower 1200 to750");
    sender.ingest_rtcp(jitter);
    require_rtcp(sender.stats().abr_target_bitrate_kbps == 750 && sender.stats().rtcp_jitter_ms == 50,
                 "high-jitter RR was not converted from 90kHz or lowered bitrate too soon");
    sender.ingest_rtcp(jitter);
    require_rtcp(sender.stats().abr_target_bitrate_kbps == 450,
                 "successive high jitter did not lower 750 to450 without loss");
    for (int index = 0; index < 6; ++index) sender.ingest_rtcp(loss);
    require_rtcp(sender.stats().abr_target_bitrate_kbps == 450, "ABR dropped below450 floor");
    const auto before_invalid = sender.stats();
    auto invalid = stable;
    invalid.insert(invalid.end(), {0x80, 201, 0, 1});
    require_rtcp(!sender.ingest_rtcp(invalid) &&
                 sender.stats().rtcp_rr_received == before_invalid.rtcp_rr_received &&
                 sender.stats().rtcp_fraction_lost == before_invalid.rtcp_fraction_lost,
                 "malformed datagram partially updated feedback stats");
    for (int index = 0; index < 7; ++index) sender.ingest_rtcp(stable);
    require_rtcp(sender.stats().abr_target_bitrate_kbps == 450, "ABR recovery did not require sustained stability");
    sender.ingest_rtcp(medium);
    for (int index = 0; index < 7; ++index) sender.ingest_rtcp(stable);
    require_rtcp(sender.stats().abr_target_bitrate_kbps == 450, "interrupted stability accumulated recovery");
    sender.ingest_rtcp(stable);
    require_rtcp(sender.stats().abr_target_bitrate_kbps == 500, "stable RR recovery did not rise slowly by50");
    for (int index = 0; index < 14 * 8; ++index) sender.ingest_rtcp(stable);
    require_rtcp(sender.stats().abr_target_bitrate_kbps == 1200, "sustained stable reports did not recover1200");
    for (int index = 0; index < 16; ++index) sender.ingest_rtcp(stable);
    require_rtcp(sender.stats().abr_target_bitrate_kbps == 1200, "ABR recovery exceeded1200 cap");
    sender.set_bitrate_bounds(600, 900);
    require_rtcp(sender.stats().abr_target_bitrate_kbps == 900, "hot maximum did not clamp target");
    for (int index = 0; index < 8; ++index) sender.ingest_rtcp(loss);
    require_rtcp(sender.stats().abr_target_bitrate_kbps == 600, "congestion ignored hot minimum");
    for (int index = 0; index < 80; ++index) sender.ingest_rtcp(stable);
    require_rtcp(sender.stats().abr_target_bitrate_kbps == 900, "recovery ignored hot maximum");
    rejects_rtcp([&] { sender.set_bitrate_bounds(901, 900); }, "inverted ABR bounds accepted");
    rejects_rtcp([&] { sender.set_bitrate_bounds(63, 900); }, "too-low ABR bound accepted");
    rejects_rtcp([&] { sender.set_bitrate_bounds(600, 100001); }, "too-high ABR bound accepted");
    require_rtcp(sender.stats().abr_target_bitrate_kbps == 900, "invalid bounds mutated target");
    sender.set_bitrate_bounds(1000, 1000);
    for (int index = 0; index < 16; ++index) sender.ingest_rtcp(loss);
    require_rtcp(sender.stats().abr_target_bitrate_kbps == 1000, "fixed hot target not respected");
    const auto count = sender.stats().rtcp_rr_received;
    sender.poll_rtcp();
    require_rtcp(sender.stats().rtcp_rr_received == count && sender.stats().packets_sent == 0,
                 "idle polling fabricated feedback or media traffic");
}

void test_real_loopback_sr_rr() {
    SocketRuntime runtime;
    std::unique_ptr<UdpSocket> receiver_rtp, receiver_rtcp;
    for (int attempt = 0; attempt < 32; ++attempt) {
        auto control = std::make_unique<UdpSocket>();
        auto media = std::make_unique<UdpSocket>();
        require_rtcp(control->bind_port(), "cannot bind RTCP loopback receiver");
        if (control->port() <= 1024 || !media->bind_port(static_cast<std::uint16_t>(control->port() - 1)))
            continue;
        receiver_rtcp = std::move(control);
        receiver_rtp = std::move(media);
        break;
    }
    require_rtcp(receiver_rtp && receiver_rtcp, "cannot reserve adjacent RTP/RTCP loopback ports");
    rt::RtpUdpConfig config;
    config.destination = "127.0.0.1:" + std::to_string(receiver_rtp->port());
    config.rtcp_port = unused_port();
    config.packetizer.mtu = 40;
    rt::RtpUdpStreamer sender(config);
    std::vector<std::uint8_t> au(105, 0x55);
    au[0] = au[1] = au[2] = 0;
    au[3] = 1;
    au[4] = 0x65;
    const auto wall_before = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const auto steady_before = std::chrono::steady_clock::now();
    sender.send(au, 1234567);
    const auto stats = sender.stats();
    require_rtcp(stats.packets_sent > 1 && stats.packets_dropped == 0 && stats.send_errors == 0,
                 "fragmented loopback AU was not sent completely");
    std::uint64_t actual_payload_octets = 0;
    for (std::uint64_t index = 0; index < stats.packets_sent; ++index) {
        const auto packet = receiver_rtp->receive();
        require_rtcp(packet.size() >= 14 && be32(packet.data() + 4) == 111111,
                     "RTP PTS did not map accurately onto90kHz");
        actual_payload_octets += packet.size() - 12;
    }
    sockaddr_in source{};
    const auto compound = receiver_rtcp->receive(&source);
    const auto wall_after = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - steady_before).count();
    require_rtcp(compound.size() >= 40 && compound[1] == 200 && compound[29] == 202 &&
                 be32(compound.data() + 4) == config.packetizer.ssrc,
                 "real RTCP sender did not send compound SR+SDES to receiver endpoint");
    const auto ntp = (std::uint64_t(be32(compound.data() + 8)) << 32) | be32(compound.data() + 12);
    require_rtcp(ntp >= rt::rtcp_ntp_timestamp(wall_before) && ntp <= rt::rtcp_ntp_timestamp(wall_after),
                 "real SR NTP timestamp was not wall-clock send time");
    require_rtcp(be32(compound.data() + 16) >= 111111 &&
                 be32(compound.data() + 16) - 111111 <= static_cast<std::uint32_t>(elapsed_us * 9 / 100 + 2),
                 "SR RTP timestamp was not extrapolated on the sender's90kHz timeline");
    require_rtcp(be32(compound.data() + 20) == stats.packets_sent &&
                 be32(compound.data() + 24) == actual_payload_octets &&
                 actual_payload_octets == stats.bytes_sent - stats.packets_sent * 12,
                 "SR sender octet count included RTP headers or excluded fragmentation payload");
    require_rtcp(ntohs(source.sin_port) == config.rtcp_port,
                 "RTCP sender did not bind the configured feedback port");
    const auto valid = rr(config.packetizer.ssrc, 32, 9000);
    UdpSocket wrong_source;
    require_rtcp(wrong_source.bind_port(), "cannot bind unexpected RTCP source fixture");
    wrong_source.send(valid, source);
    receiver_rtcp->send(rr(config.packetizer.ssrc + 1, 255, 9000), source);
    auto malformed = valid;
    malformed.push_back(0);
    receiver_rtcp->send(malformed, source);
    receiver_rtcp->send(valid, source);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
    do {
        sender.poll_rtcp();
        if (sender.stats().rtcp_rr_received != 0) break;
        std::this_thread::yield();
    } while (std::chrono::steady_clock::now() < deadline);
    require_rtcp(sender.stats().rtcp_rr_received == 1 && sender.stats().rtcp_fraction_lost == 0.125 &&
                 sender.stats().rtcp_jitter_ms == 100 && sender.stats().packets_sent == stats.packets_sent,
                 "idle nonblocking receive did not validate real RR source/SSRC/length before updating stats");
}

void require_idr_headers(const rt::EncodedAccessUnit& unit) {
    bool sps = false, pps = false, idr = false;
    for (const auto nal : rt::split_h264_annexb(unit.annexb)) {
        sps = sps || (nal[0] & 31) == 7;
        pps = pps || (nal[0] & 31) == 8;
        idr = idr || (nal[0] & 31) == 5;
    }
    require_rtcp(unit.keyframe && sps && pps && idr,
                 "bitrate reopen did not emit real independently decodable SPS/PPS+IDR");
}
void test_encoder_runtime_bitrate_and_pts() {
    rt::H264StreamEncoder encoder;
    rejects_rtcp([&] { encoder.set_bitrate_kbps(750); }, "unopened encoder accepted bitrate change");
    encoder.open(320, 240, 30);
    rejects_rtcp([&] { encoder.set_bitrate_kbps(0); }, "zero encoder bitrate accepted");
    rejects_rtcp([&] { encoder.set_bitrate_kbps(-1); }, "negative encoder bitrate accepted");
    rejects_rtcp([&] { encoder.set_bitrate_kbps(std::numeric_limits<int>::max()); },
                 "overflowing encoder bitrate accepted");
    cv::Mat frame(240, 320, CV_8UC3);
    std::int64_t pts = 1000000;
    const auto encode_window = [&] {
        std::uint64_t bytes = 0;
        for (unsigned index = 0; index < 12; ++index) {
            // Identical high-entropy input sequences at both rates prevent a
            // CRF/no-op setter from passing on a trivial compressible picture.
            std::uint32_t random = 0x12345678u + index;
            for (int row = 0; row < frame.rows; ++row) {
                auto* pixels = frame.ptr<std::uint8_t>(row);
                for (int column = 0; column < frame.cols * 3; ++column) {
                    random ^= random << 13;
                    random ^= random >> 17;
                    random ^= random << 5;
                    pixels[column] = static_cast<std::uint8_t>(random);
                }
            }
            const auto unit = encoder.encode(frame, pts);
            require_rtcp(unit.pts_us == pts, "bitrate change reset or altered source PTS");
            if (index == 0) require_idr_headers(unit);
            bytes += unit.annexb.size();
            pts += 33333;
        }
        return bytes;
    };
    const auto initial_bytes = encode_window();
    encoder.request_keyframe();
    encoder.set_bitrate_kbps(450);
    const auto low_bytes = encode_window();
    require_rtcp(low_bytes < initial_bytes,
                 "lower bitrate did not reduce actual noisy encoded output (CRF or no-op reconfiguration)");
    encoder.set_bitrate_kbps(1200);
    const auto restored = encoder.encode(frame, pts);
    require_rtcp(restored.pts_us == pts, "bitrate recovery reset source timestamp");
    require_idr_headers(restored);
    rejects_rtcp([&] { encoder.encode(frame, pts); }, "bitrate recovery lost monotonic PTS guard");
    encoder.set_bitrate_kbps(1200);  // Unchanged target must not force another reopen.
    const auto next = encoder.encode(frame, pts + 33333);
    require_rtcp(next.pts_us == pts + 33333, "encoder unusable after rejected duplicate PTS");
    const auto sub_tick = encoder.encode(frame, pts + 33334);
    require_rtcp(sub_tick.pts_us == pts + 33334,
                 "native codec-clock rounding changed sub-tick source PTS");
    encoder.set_bitrate_kbps(750);
    const auto sub_tick_reopen = encoder.encode(frame, pts + 33335);
    require_rtcp(sub_tick_reopen.pts_us == pts + 33335,
                 "bitrate reopen changed fractional native-clock source PTS");
    require_idr_headers(sub_tick_reopen);
}
}  // namespace

void run_av6_rtcp_tests() {
    test_sr_layout_and_clocks();
    test_rr_parser_and_malformed();
    test_abr_loss_jitter_recovery();
    test_real_loopback_sr_rr();
    test_encoder_runtime_bitrate_and_pts();
}
