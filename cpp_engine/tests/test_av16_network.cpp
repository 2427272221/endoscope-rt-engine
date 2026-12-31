#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#endif

#include "ffmpeg_media_io.hpp"
#include "rtp_fec.hpp"
#include "rtp_udp_streamer.hpp"
#include "srtp_cipher.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Bytes = std::vector<std::uint8_t>;
constexpr std::uint32_t ssrc = 0x12345678;
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct Group {
    std::vector<Bytes> media;
    Bytes parity;
    explicit Group(int size) {
        rt::RtpH264Packetizer packetizer({1200, 96, ssrc, 65534});
        rt::RtpFec fec(size);
        for (int i = 0; i < size; ++i) {
            Bytes nal{0, 0, 0, 1, 0x61};
            nal.resize(i == 1 ? 1160 : 6 + i * 13, static_cast<std::uint8_t>(i + 1));
            media.push_back(packetizer.packetize(nal, 0xfffff000u + 3000u * i).front());
            if (i % 2) media.back()[1] &= 0x7f;
            auto* repair = fec.add(media.back());
            require((repair != nullptr) == (i == size - 1), "AV16 premature or missing parity");
            if (repair) parity = *repair;
        }
    }
};

void test_repair(int n) {
    Group group(n);
    for (int missing = 0; missing < n; ++missing) {
        rt::RtpFecReceiver receiver(n, ssrc);
        for (int i = n - 1; i >= 0; --i) {
            if (i == missing) continue;
            auto result = receiver.receive(group.media[i]);
            require(result.accepted && result.recovered.empty(), "AV16 out-of-order media rejected");
        }
        Bytes parity = group.parity;
        auto repaired = receiver.receive(parity);
        require(std::ranges::equal(repaired.recovered, group.media[missing]),
                "AV16 variable-length sequence/timestamp wrap recovery mismatch");
        require(!receiver.receive(group.media[missing]).accepted && receiver.recovered_packets() == 1,
                "AV16 late original duplicated recovered media");
        rt::RtcpReceiverReport rr{123, ssrc};
        auto feedback = receiver.receiver_report(rr);
        auto parsed = rt::parse_rtcp_receiver_report(feedback, ssrc);
        require(parsed && parsed->fec_recovered_packets == 1, "AV16 recovery feedback lost");
        feedback[39] ^= 1;
        require(!rt::parse_rtcp_receiver_report(feedback, ssrc), "AV16 mismatched APP source accepted");
    }
    rt::RtpFecReceiver receiver(n, ssrc);
    for (int i = 1; i < n - 1; ++i) receiver.receive(group.media[i]);
    Bytes malformed = group.parity;
    malformed.pop_back();
    require(!receiver.receive(malformed).accepted, "AV16 truncated parity accepted");
    require(receiver.receive(group.parity).recovered.empty() && receiver.recovered_packets() == 0,
            "AV16 two erasures fabricated a packet");
    const auto late = receiver.receive(group.media.front());
    require(std::ranges::equal(late.media, group.media.front()) &&
            std::ranges::equal(late.recovered, group.media.back()), "AV16 reordered repair failed");
}

#ifdef _WIN32
std::uint16_t ephemeral_port() {
    WSADATA wsa{};
    require(WSAStartup(MAKEWORD(2, 2), &wsa) == 0, "AV16 WSAStartup failed");
    const auto sock = ::socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int length = sizeof(addr);
    const bool bound = sock != INVALID_SOCKET && !bind(sock, reinterpret_cast<sockaddr*>(&addr), length) &&
        !getsockname(sock, reinterpret_cast<sockaddr*>(&addr), &length);
    if (sock != INVALID_SOCKET) closesocket(sock);
    const auto port = ntohs(addr.sin_port);
    WSACleanup();
    require(bound, "AV16 cannot reserve RTCP port");
    return port;
}

void test_authenticated_feedback() {
    rt::RtpUdpConfig cfg;
    cfg.destination = "127.0.0.1:35000";
    cfg.packetizer.ssrc = ssrc;
    cfg.rtcp_port = ephemeral_port();
    cfg.fec_group = 4;
    rt::RtcpReceiverReport rr{123, ssrc};
    rr.fraction_lost = 0.25;
    rt::RtpFecReceiver plain(4, ssrc);
    const auto clear = plain.receiver_report(rr);
    {
        rt::RtpUdpStreamer unprotected(cfg);
        require(unprotected.ingest_rtcp(clear) && unprotected.ingest_rtcp(clear) &&
                unprotected.stats().current_target_bitrate_kbps == 1200,
                "AV16 plaintext RR changed live encoder target");
    }
    cfg.srtp_key.assign(60, '0');  // Synthetic, local-only fixture.
    rt::SrtpCipher tx(cfg.srtp_key), rx(cfg.srtp_key);
    rt::RtpFecReceiver receiver(4, ssrc, &rx);
    Group group(4);
    for (int i = 0; i < 4; ++i) {
        auto packet = group.media[i];
        require(tx.protect_rtp(packet), "AV16 SRTP media protection failed");
        if (i == 1) continue;
        require(receiver.receive(packet).accepted, "AV16 SRTP media rejected");
    }
    require(tx.protect_rtp(group.parity), "AV16 SRTP parity protection failed");
    auto forged = group.parity;
    forged.back() ^= 1;
    require(!receiver.receive(forged).accepted && receiver.recovered_packets() == 0,
            "AV16 tampered repair reached receiver");
    require(std::ranges::equal(receiver.receive(group.parity).recovered, group.media[1]),
            "AV16 secure repair not byte identical");

    rt::RtpUdpStreamer sender(cfg);
    sender.set_bitrate_bounds(600, 1000);
    rt::H264StreamEncoder encoder;
    encoder.open(160, 120, 30);
    cv::Mat image(120, 160, CV_8UC3, cv::Scalar::all(90));
    require(encoder.encode(image, 0).keyframe, "AV16 missing initial IDR");
    auto first = receiver.receiver_report(rr);
    require(!sender.ingest_rtcp(clear) && sender.ingest_rtcp(first) && !sender.ingest_rtcp(first),
            "AV16 unauthenticated or replayed feedback accepted");
    auto second = receiver.receiver_report(rr);
    second.back() ^= 1;
    require(!sender.ingest_rtcp(second) && sender.stats().current_target_bitrate_kbps == 1000,
            "AV16 forged feedback changed live ABR");
    int previous = 1000;
    for (int i = 0; i < 40; ++i) {
        const bool congested = i < 12;
        if (!congested) rr.fraction_lost = 0;
        require(sender.ingest_rtcp(receiver.receiver_report(rr)), "AV16 valid SRTCP RR rejected");
        const auto target = sender.stats().current_target_bitrate_kbps;
        const int change = target - previous;
        require(target >= 600 && target <= 1000 &&
                (congested ? change <= 0 && change >= -100 : change >= 0 && change <= 25),
                "AV16 excessive or reversed bitrate step");
        if (i == 11) require(target == 600, "AV16 sustained congestion did not reach minimum");
        previous = target;
        encoder.set_bitrate_kbps(target, false);
        const auto pts = std::int64_t(i + 1) * 33333;
        const auto unit = encoder.encode(image, pts);
        const auto live = encoder.rate_control();
        require(unit.pts_us == pts && live.frame_num == i + 2 && live.bit_rate == target * 1000 &&
                live.rc_max_rate == live.bit_rate && (i >= 29 || !unit.keyframe),
                "AV16 ABR restarted encoder, broke timing, forced IDR or missed rate update");
    }
    require(previous == 1000, "AV16 sustained recovery did not reach maximum");

    // Exercise a long mask spanning rollover and both generic NACK entries.
    Group gaps(32);
    rt::SrtpCipher source(cfg.srtp_key), sink(cfg.srtp_key);
    rt::RtpFecReceiver burst(32, ssrc, &sink);
    require(source.protect_rtp(gaps.parity) && burst.receive(gaps.parity).accepted &&
            !burst.recovered_packets(), "AV16 incomplete burst must not invent media");
    auto nack = burst.pending_nack(rr.receiver_ssrc);
    require(source.unprotect_rtcp(nack) && nack.size() == 20 && nack[1] == 205 &&
            nack[12] == 255 && nack[13] == 255 && nack[14] == 255 && nack[15] == 255 &&
            nack[16] == 0 && nack[17] == 16 && nack[18] == 31 && nack[19] == 255,
            "AV16 NACK must request all but the XOR hole across sequence wrap");
}
#endif
}  // namespace

void test_av16_network() {
    for (int n : {2, 4, 16, 17, 32}) test_repair(n);
    for (int invalid : {-1, 1, 33}) {
        bool rejected = false;
        try { rt::RtpFec::overhead(invalid); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "AV16 invalid FEC group accepted");
    }
#ifdef _WIN32
    test_authenticated_feedback();
#endif
}
