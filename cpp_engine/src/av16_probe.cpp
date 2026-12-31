#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#endif

#include "artifact_detector.hpp"
#include "ffmpeg_media_io.hpp"
#include "rtp_fec.hpp"
#include "rtp_udp_streamer.hpp"
#include "srtp_cipher.hpp"

#include <algorithm>
#include <chrono>
#include <format>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
namespace {
using Clock = std::chrono::steady_clock;
using Bytes = std::vector<std::uint8_t>;
constexpr int group_size = 4;
constexpr int congested = 20;
constexpr int floor_kbps = 450, ceiling_kbps = 1200;
constexpr std::uint32_t loss_seed = 16023;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
struct Runtime {
    Runtime() {
        WSADATA wsa{};
        require(WSAStartup(MAKEWORD(2, 2), &wsa) == 0, "WSAStartup failed");
    }
    ~Runtime() { WSACleanup(); }
};
struct Socket {
    SOCKET value = INVALID_SOCKET;
    Socket() = default;
    Socket(const Socket&) = delete;
    Socket& operator=(const Socket&) = delete;
    ~Socket() { if (value != INVALID_SOCKET) closesocket(value); }
    bool bind_port(std::uint16_t port = 0) {
        value = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        require(value != INVALID_SOCKET, "UDP socket failed");
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        const DWORD timeout = 1500;
        const int buffer = 1024 * 1024;
        require(!setsockopt(value, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout)) &&
                !setsockopt(value, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&buffer), sizeof(buffer)),
                "UDP receive options failed");
        return !bind(value, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr));
    }
    std::uint16_t port() const {
        sockaddr_in addr{};
        int length = sizeof(addr);
        require(!getsockname(value, reinterpret_cast<sockaddr*>(&addr), &length), "UDP getsockname failed");
        return ntohs(addr.sin_port);
    }
    void receive(Bytes& packet, sockaddr_in* source = nullptr) const {
        packet.resize(1200);
        int length = sizeof(sockaddr_in);
        const int count = recvfrom(value, reinterpret_cast<char*>(packet.data()), static_cast<int>(packet.size()),
            0, reinterpret_cast<sockaddr*>(source), source ? &length : nullptr);
        require(count >= 12, "UDP timeout, truncation or short datagram");
        packet.resize(static_cast<std::size_t>(count));
    }
};
struct Loopback {
    Socket media, control;
    sockaddr_in feedback{};
    Loopback() {
        for (unsigned i = 0; i < 64; ++i) {
            Socket first, second;
            require(first.bind_port(), "cannot allocate loopback port");
            const auto port = first.port();
            if (port == 65535 || !second.bind_port(static_cast<std::uint16_t>(port + 1))) continue;
            std::swap(media.value, first.value);
            std::swap(control.value, second.value);
            return;
        }
        throw std::runtime_error("cannot reserve adjacent RTP/RTCP ports");
    }
    void send_report(rt::RtpUdpStreamer& sender, const Bytes& report, bool nack = false) const {
        const auto count = [&] {
            const auto stats = sender.stats();
            return nack ? stats.rtcp_nack_received : stats.rtcp_rr_received;
        };
        const auto before = count();
        const int size = static_cast<int>(report.size());
        require(sendto(control.value, reinterpret_cast<const char*>(report.data()), size, 0,
                       reinterpret_cast<const sockaddr*>(&feedback), sizeof(feedback)) == size,
                "UDP feedback send failed");
        const auto deadline = Clock::now() + std::chrono::seconds(1);
        for (;;) {
            sender.poll_rtcp();
            if (count() != before) return;
            require(Clock::now() < deadline, "sender did not accept authenticated receiver feedback");
            std::this_thread::yield();
        }
    }
};

// Drop only after receipt on the real UDP socket. The reference packetizer
// verifies every surviving/recovered byte but supplies nothing to the decoder.
struct LossChannel {
    std::mt19937 rng{loss_seed};
    int groups = 0, lost = 0, singles = 0, multiple = 0, eligible = 0, lost_repairs = 0;
    std::uint32_t media_count = 0;
    int holes = 0;
    Bytes wire, missing;
    std::vector<double> times;
    bool drop() { return rng() < std::mt19937::max() / 20; }
    void deliver(const Socket& socket, rt::RtpFecReceiver& sink, const Bytes& original) {
        socket.receive(wire);
        require((wire[1] & 127) == 96, "unexpected UDP media order");
        if (drop()) {
            if (++holes == 1) missing = original;
            ++lost;
        } else {
            const auto result = sink.receive(wire);
            require(result.accepted && std::ranges::equal(result.media, original) && result.recovered.empty(),
                    "unexpected SRTP data or recovery");
        }
        if (++media_count % group_size) return;
        ++groups;
        socket.receive(wire);
        require(wire[1] == rt::RtpFec::payload_type, "missing UDP repair packet");
        if (holes == 1) ++singles;
        if (holes > 1) ++multiple;
        if (drop()) ++lost_repairs;
        else {
            const auto start = Clock::now();
            const auto result = sink.receive(wire);
            const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            require(result.accepted && result.media.empty(), "invalid SRTP parity");
            if (holes == 1) {
                ++eligible;
                require(std::ranges::equal(result.recovered, missing), "FEC recovery byte mismatch");
                times.push_back(ms);
            } else require(result.recovered.empty(), "false positive FEC repair");
        }
        holes = 0;
    }
};

// Separate from the random-loss sample: two consecutive missing media packets,
// one protected retransmission and one XOR repair on the same UDP session.
void burst(Loopback& loop, rt::RtpUdpStreamer& sender, rt::RtpFecReceiver& receiver,
           rt::RtpH264Packetizer& reference, std::uint32_t receiver_ssrc, std::int64_t pts) {
    Bytes wire, lost_wire, first, second;
    const int pad = (group_size - reference.next_sequence() % group_size) % group_size;
    for (int i = -pad; i < group_size; ++i) {
        const Bytes nal{0, 0, 0, 1, 0x61, static_cast<std::uint8_t>(i + 11)};
        pts += 40000;
        auto packet = reference.packetize(nal, static_cast<std::uint32_t>(pts * 9 / 100)).front();
        sender.send(nal, pts);
        loop.media.receive(wire);
        if (i == 1) first = std::move(packet);
        else if (i == 2) {
            lost_wire = wire;
            second = std::move(packet);
        } else require(receiver.receive(wire).accepted, "burst media rejected");
        if (i == -1) loop.media.receive(wire); // Discard the partial sample's parity.
    }
    loop.media.receive(wire);
    const auto parity = receiver.receive(wire);
    require(parity.accepted && parity.recovered.empty(), "two holes must defer XOR");
    const auto request = receiver.pending_nack(receiver_ssrc);
    require(!request.empty(), "missing SRTCP burst request");
    loop.send_report(sender, request, true);
    loop.media.receive(wire);
    require(wire == lost_wire, "retransmitted SRTP datagram changed");
    const auto result = receiver.receive(wire);
    require(std::ranges::equal(result.media, second) && std::ranges::equal(result.recovered, first) &&
            receiver.pending_nack(receiver_ssrc).empty() && !sender.ingest_rtcp(request) &&
            sender.stats().rtp_retransmitted_packets == 1, "NACK and XOR did not close both holes exactly once");
}

void measure(const char* path) {
    Runtime runtime;
    Loopback loop;
    rt::RtpUdpConfig config;
    config.fec_group = group_size;
    config.destination = "127.0.0.1:" + std::to_string(loop.media.port());
    {
        Socket port;
        require(port.bind_port(), "cannot reserve sender RTCP port");
        config.rtcp_port = port.port();
    }
    std::random_device entropy;
    for (int i = 0; i < 30; ++i) config.srtp_key += std::format("{:02x}", entropy() & 255u);
    rt::SrtpCipher cipher(config.srtp_key);
    rt::RtpFecReceiver receiver(group_size, config.packetizer.ssrc, &cipher);
    rt::RtcpReceiverReport rr{0x11223344, config.packetizer.ssrc};
    auto profile = config.packetizer;
    profile.mtu -= rt::RtpFec::overhead(group_size) + 10;
    rt::RtpH264Packetizer reference(profile);
    rt::RtpUdpStreamer sender(std::move(config));
    sender.set_bitrate_bounds(floor_kbps, ceiling_kbps);
    const int initial = sender.stats().current_target_bitrate_kbps;
    rt::FFmpegVideoReader reader;
    if (path) reader.open(path, false);
    rt::H264StreamEncoder encoder;
    encoder.open(path ? reader.width() : 320, path ? reader.height() : 240, path ? reader.fps() : 30.0);
    rt::MediaFrame frame;
    if (!path) frame.bgr.create(240, 320, CV_8UC3);
    cv::RNG pixels(16);
    LossChannel loss;
    std::vector<int> curve;
    std::vector<std::uint8_t> gray(static_cast<std::size_t>(path ? reader.width() * reader.height() : 320 * 240));
    std::vector<double> detector_ms;
    double glare_sum = 0;
    int frames = 0, restarts = 0;
    while (path ? reader.read(frame) : frames < 242) {
        if (!path) {
            pixels.fill(frame.bgr, cv::RNG::UNIFORM, 0, 256);
            frame.pts_us = std::int64_t(frames) * 33333;
        }
        const auto start = Clock::now();
        const auto quality = rt::ArtifactDetector::analyze(frame.bgr, gray.data());
        detector_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        glare_sum += quality.glare_ratio;
        const auto unit = encoder.encode(frame.bgr, frame.pts_us);
        require(unit.pts_us == frame.pts_us, "source PTS changed during ABR");
        const auto timestamp = static_cast<std::uint32_t>(unit.pts_us * 9 / 100);
        const auto packets = reference.packetize(unit.annexb, timestamp);
        sender.send(unit.annexb, unit.pts_us);
        if (!frames) {
            Bytes sr;
            loop.control.receive(sr, &loop.feedback);
            require(cipher.unprotect_rtcp(sr) && sr[1] == 200, "unauthenticated sender report");
        }
        for (const auto& packet : packets) loss.deliver(loop.media, receiver, packet);
        // Controlled RR stimulus independent of the randomized FEC trial.
        rr.extended_sequence = loss.media_count - 1;
        rr.fraction_lost = frames < congested ? 0.25 : 0.0;
        loop.send_report(sender, receiver.receiver_report(rr));
        const auto stats = sender.stats();
        require(stats.fec_recovered_packets == receiver.recovered_packets(), "FEC feedback mismatch");
        const auto target = stats.current_target_bitrate_kbps;
        encoder.set_bitrate_kbps(target, false);
        const auto live = encoder.rate_control();
        if (live.frame_num == 1 && frames) ++restarts;
        require(live.frame_num == std::int64_t(frames) + 1 && live.bit_rate == target * 1000 &&
                live.rc_max_rate == live.bit_rate, "ABR lost codec state or live bitrate");
        curve.push_back(target);
        ++frames;
    }
    const auto stats = sender.stats();
    require(frames > congested && curve[congested - 1] < initial && curve.back() > curve[congested - 1],
            "missing authenticated congestion or recovery response");
    require(!loss.times.empty() && loss.times.size() == stats.fec_recovered_packets &&
            stats.fec_packets_sent == static_cast<std::uint64_t>(loss.groups) && !stats.packets_dropped,
            "incomplete UDP/FEC sample");
    burst(loop, sender, receiver, reference, rr.receiver_ssrc, std::int64_t(frames) * 100000);
    std::sort(detector_ms.begin(), detector_ms.end());
    const auto detector_mean = std::accumulate(detector_ms.begin(), detector_ms.end(), 0.0) / frames;
    std::sort(loss.times.begin(), loss.times.end());
    const auto mean = std::accumulate(loss.times.begin(), loss.times.end(), 0.0) / double(loss.times.size());
    const auto p95 = loss.times[(loss.times.size() * 95 - 1) / 100];
    std::cout << std::format(
        R"({{"frames":{},"fec_group":{},"groups":{},"media_packets":{},"loss_seed":{},"loss_probability":0.05,)"
        R"("lost_packets":{},"lost_repairs":{},"single_loss_groups":{},"multi_loss_groups":{},"eligible_groups":{},)"
        R"("fec_recovered_packets":{},"recovery_rate":{},"single_loss_recovery_rate":{},)"
        R"("recovery_mean_ms":{},"recovery_p95_ms":{},"recovery_max_ms":{},)"
        R"("abr_initial_kbps":{},"abr_min_kbps":{},"abr_max_kbps":{},"congestion_reports":{},)"
        R"("encoder_restarts":{},"encoder_backend":"{}","rtcp_rr_received":{},"abr_curve_kbps":[)",
        frames, group_size, loss.groups, loss.media_count, loss_seed, loss.lost, loss.lost_repairs,
        loss.singles, loss.multiple, loss.eligible, stats.fec_recovered_packets,
        double(stats.fec_recovered_packets) / loss.lost, double(stats.fec_recovered_packets) / loss.eligible,
        mean, p95, loss.times.back(), initial, floor_kbps, ceiling_kbps, congested,
        restarts, encoder.backend(), stats.rtcp_rr_received);
    for (std::size_t i = 0; i < curve.size(); ++i) std::cout << (i ? "," : "") << curve[i];
    std::cout << std::format(R"(],"burst_nack_retransmissions":{},"probe_artifact_mean_ms":{},)"
        R"("probe_artifact_p50_ms":{},"probe_artifact_p95_ms":{},"probe_artifact_max_ms":{},"probe_mean_glare":{}}})",
        sender.stats().rtp_retransmitted_packets, detector_mean, detector_ms[(detector_ms.size() - 1) / 2],
        detector_ms[(detector_ms.size() * 95 - 1) / 100], detector_ms.back(), glare_sum / frames) << '\n';
}
}  // namespace
#endif

int main(int argc, char** argv) {
#ifdef _WIN32
    try {
        if (argc > 2) throw std::invalid_argument("Usage: av16_probe [video]");
        measure(argc == 2 ? argv[1] : nullptr);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
#else
    (void)argc;
    (void)argv;
    std::cerr << "Authenticated AV16 probe requires Windows native CNG\n";
    return 1;
#endif
}
