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
#include <bcrypt.h>
#endif

#include "srtp_cipher.hpp"
#include "rtp_udp_streamer.hpp"
#include "rtsp_server.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {
// Public RFC 3711 Appendix B.3 test material, not deployment credentials.
constexpr std::string_view key12 =
    "E1F97A0D3E018BE0D64FA32C06DE41390EC675AD498AFEEBB6960B3AABE6";
void require12(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
#ifdef _WIN32
using Bytes12 = std::vector<std::uint8_t>;
using Clock12 = std::chrono::steady_clock;
void put16_12(Bytes12& p, std::size_t at, std::uint16_t value) {
    p[at] = static_cast<std::uint8_t>(value >> 8); p[at + 1] = static_cast<std::uint8_t>(value);
}
void put32_12(Bytes12& p, std::size_t at, std::uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) p[at + i] = static_cast<std::uint8_t>(value >> (24 - 8 * i));
}
std::uint32_t be32_12(const std::uint8_t* p) {
    return (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) |
        (std::uint32_t(p[2]) << 8) | p[3];
}
constexpr std::uint32_t sender12 = 0x10203040, receiver12 = 0x55667788;
Bytes12 rr12(std::uint32_t media_ssrc = sender12) {
    Bytes12 p(32, 0);
    p[0] = 0x81; p[1] = 201; p[3] = 7;
    put32_12(p, 4, receiver12); put32_12(p, 8, media_ssrc);
    p[12] = 64; put32_12(p, 20, 9000);  // 25% loss, 100 ms jitter.
    return p;
}
Bytes12 nack12(std::uint32_t media_ssrc = sender12, std::uint16_t sequence = 7) {
    Bytes12 p(16, 0);
    p[0] = 0x81; p[1] = 205; p[3] = 3;
    put32_12(p, 4, receiver12); put32_12(p, 8, media_ssrc); put16_12(p, 12, sequence);
    return p;
}

// Independent, one-shot CNG reference primitives. The production implementation
// batches CTR blocks and reuses hash handles; this builds each RFC block directly.
struct Algorithm12 {
    BCRYPT_ALG_HANDLE value = nullptr;
    explicit Algorithm12(LPCWSTR name, ULONG flags = 0) {
        require12(BCryptOpenAlgorithmProvider(&value, name, nullptr, flags) >= 0,
                  "AV12 reference algorithm failed");
    }
    ~Algorithm12() { if (value) BCryptCloseAlgorithmProvider(value, 0); }
};
std::array<std::uint8_t, 16> aes12(std::span<const std::uint8_t, 16> key,
                                         std::array<std::uint8_t, 16> block) {
    Algorithm12 algorithm(BCRYPT_AES_ALGORITHM);
    require12(BCryptSetProperty(algorithm.value, BCRYPT_CHAINING_MODE,
        reinterpret_cast<PUCHAR>(const_cast<wchar_t*>(BCRYPT_CHAIN_MODE_ECB)),
        sizeof(BCRYPT_CHAIN_MODE_ECB), 0) >= 0, "AV12 reference ECB failed");
    BCRYPT_KEY_HANDLE native_key = nullptr;
    require12(BCryptGenerateSymmetricKey(algorithm.value, &native_key, nullptr, 0,
        const_cast<PUCHAR>(key.data()), 16, 0) >= 0, "AV12 reference AES key failed");
    ULONG written = 0;
    const auto status = BCryptEncrypt(native_key, block.data(), 16, nullptr, nullptr, 0,
        block.data(), 16, &written, 0);
    BCryptDestroyKey(native_key);
    require12(status >= 0 && written == 16, "AV12 reference AES encryption failed");
    return block;
}
rt::SrtpSessionKeys reference_keys12() {
    const auto master = rt::parse_srtp_master_key(key12);
    const auto derive = [&](std::uint8_t label, std::span<std::uint8_t> destination) {
        for (std::size_t offset = 0; offset < destination.size(); offset += 16) {
            std::array<std::uint8_t, 16> input{};
            std::copy(master.begin() + 16, master.end(), input.begin());
            input[7] ^= label; input[15] = static_cast<std::uint8_t>(offset / 16);
            const auto block = aes12(std::span<const std::uint8_t, 16>(master.data(), 16), input);
            std::copy_n(block.begin(), std::min<std::size_t>(16, destination.size() - offset),
                destination.begin() + offset);
        }
    };
    rt::SrtpSessionKeys result;
    derive(3, result.encryption); derive(4, result.authentication); derive(5, result.salt);
    return result;
}
void tag12(Bytes12& p, const rt::SrtpSessionKeys& keys) {
    Algorithm12 algorithm(BCRYPT_SHA1_ALGORITHM, BCRYPT_ALG_HANDLE_HMAC_FLAG);
    BCRYPT_HASH_HANDLE hash = nullptr;
    require12(BCryptCreateHash(algorithm.value, &hash, nullptr, 0,
        const_cast<PUCHAR>(keys.authentication.data()), 20, 0) >= 0, "AV12 reference HMAC key failed");
    auto status = BCryptHashData(hash, p.data(), static_cast<ULONG>(p.size()), 0);
    std::array<std::uint8_t, 20> tag{};
    if (status >= 0) status = BCryptFinishHash(hash, tag.data(), 20, 0);
    BCryptDestroyHash(hash);
    require12(status >= 0, "AV12 reference HMAC failed");
    p.insert(p.end(), tag.begin(), tag.begin() + 10);  // No RTP ROC suffix.
}
Bytes12 reference_wire12(Bytes12 plain, std::uint32_t index, bool encrypted = true) {
    const auto keys = reference_keys12();
    if (encrypted) {
        std::array<std::uint8_t, 16> iv{};
        std::copy(keys.salt.begin(), keys.salt.end(), iv.begin());
        // SSRC occupies octets 4..7; SRTCP's 31-bit index occupies 10..13.
        for (unsigned i = 0; i < 4; ++i) {
            iv[4 + i] ^= plain[4 + i];
            iv[10 + i] ^= static_cast<std::uint8_t>(index >> (24 - 8 * i));
        }
        for (std::size_t at = 8, block = 0; at < plain.size(); at += 16, ++block) {
            iv[14] = static_cast<std::uint8_t>(block >> 8); iv[15] = static_cast<std::uint8_t>(block);
            const auto stream = aes12(keys.encryption, iv);
            for (std::size_t j = 0; j < std::min<std::size_t>(16, plain.size() - at); ++j)
                plain[at + j] ^= stream[j];
        }
    }
    const auto at = plain.size(); plain.resize(at + 4);
    put32_12(plain, at, index | (encrypted ? 0x80000000u : 0));
    tag12(plain, keys);
    return plain;
}
void wire_and_domains12() {
    const auto actual = rt::derive_srtcp_session_keys(rt::parse_srtp_master_key(key12));
    const auto expected = reference_keys12();
    const auto rtp = rt::derive_srtp_session_keys(rt::parse_srtp_master_key(key12));
    require12(actual.encryption == expected.encryption && actual.authentication == expected.authentication &&
        actual.salt == expected.salt && actual.encryption != rtp.encryption &&
        actual.authentication != rtp.authentication && actual.salt != rtp.salt,
        "AV12 SRTCP KDF labels are not independently 03/04/05");
    rt::SrtpCipher tx(key12), rx(key12);
    auto sr = rt::build_rtcp_sender_report({sender12, 0x123456789abcdef0ULL, 1234, 7, 99}, "av12");
    auto compound = rr12();
    const auto nack = nack12(); compound.insert(compound.end(), nack.begin(), nack.end());
    for (const auto& plain : {sr, rr12(), nack, compound}) {
        auto wire = plain;
        require12(tx.protect_rtcp(wire), "AV12 SR/RR/NACK protection failed");
        const auto index = be32_12(wire.data() + plain.size());
        require12(wire.size() == plain.size() + 14 && (index & 0x80000000u) &&
            std::equal(plain.begin(), plain.begin() + 8, wire.begin()) &&
            !std::equal(plain.begin() + 8, plain.end(), wire.begin() + 8),
            "AV12 SRTCP clear header/encrypted region/trailer is incorrect");
        require12(wire == reference_wire12(plain, index & 0x7fffffffu),
            "AV12 RFC SRTCP AES-CTR IV or HMAC without ROC does not interoperate");
        require12(rx.unprotect_rtcp(wire) && wire == plain, "AV12 SR/RR/NACK decryption failed");
    }
    // A cipher's send/receive contexts and its RTP/RTCP index spaces are independent.
    auto both = rr12();
    require12(tx.protect_rtcp(both) && tx.unprotect_rtcp(both) && both == rr12(),
        "AV12 SRTCP sending and receiving contexts overlap");
    Bytes12 media(20, 0x55); media[0] = 0x80; media[1] = 96;
    put16_12(media, 2, 0); put32_12(media, 8, sender12);
    const auto original = media;
    require12(tx.protect_rtp(media) && rx.unprotect_rtp(media) && media == original,
        "AV12 SRTCP changed existing SRTP behavior or replay state");
    auto second_ssrc = rr12(); put32_12(second_ssrc, 4, receiver12 + 1);
    require12(tx.protect_rtcp(second_ssrc) && be32_12(second_ssrc.data() + 32) == 0x80000000u &&
        rx.unprotect_rtcp(second_ssrc), "AV12 SRTCP sender or receiver SSRC state is shared");
    auto auth_only = reference_wire12(rr12(), 100, false); const auto auth_only_copy = auth_only;
    require12(!rx.unprotect_rtcp(auth_only) && auth_only == auth_only_copy && rx.srtcp_auth_failures() == 1,
        "AV12 application profile accepted authenticated E=0 SRTCP or failed to count it");
    auto next_encrypted = reference_wire12(rr12(), 3);
    require12(rx.unprotect_rtcp(next_encrypted), "AV12 rejected E=0 advanced authenticated receive index");
    auto minimum = Bytes12{0x80, 201, 0, 1, 0x12, 0x34, 0x56, 0x78};
    const auto minimum_plain = minimum;
    require12(tx.protect_rtcp(minimum) && rx.unprotect_rtcp(minimum) && minimum == minimum_plain,
        "AV12 eight-byte RR with no encrypted payload rejected");
}
void tamper_and_replay12() {
    rt::SrtpCipher tx(key12), rx(key12);
    auto wire = rr12(); require12(tx.protect_rtcp(wire), "AV12 tamper fixture failed");
    for (const auto at : {std::size_t(1), std::size_t(2), std::size_t(4), std::size_t(8),
                          std::size_t(32), std::size_t(35), wire.size() - 1}) {
        auto bad = wire; bad[at] ^= 1; const auto unchanged = bad;
        require12(!rx.unprotect_rtcp(bad) && bad == unchanged,
            "AV12 header/ciphertext/E/index/tag tampering accepted or mutated input");
    }
    auto toggled_e = wire; toggled_e[32] ^= 0x80; const auto unchanged_e = toggled_e;
    require12(!rx.unprotect_rtcp(toggled_e) && toggled_e == unchanged_e,
        "AV12 unauthenticated encryption-flag change accepted");
    require12(rx.srtcp_auth_failures() == 8 && rx.auth_failures() == 0,
        "AV12 SRTCP authentication failures leaked into RTP counters");
    auto good = wire;
    require12(rx.unprotect_rtcp(good) && good == rr12(), "AV12 tampering advanced SRTCP receive state");
    auto duplicate = wire;
    require12(!rx.unprotect_rtcp(duplicate) && duplicate == wire && rx.srtcp_auth_failures() == 9,
        "AV12 replay accepted, mutated packet, or not counted as rejected secure ingress");
    for (std::size_t size = 0; size < wire.size(); ++size) {
        rt::SrtpCipher fresh(key12);
        Bytes12 bad(wire.begin(), wire.begin() + size); const auto unchanged = bad;
        require12(!fresh.unprotect_rtcp(bad) && bad == unchanged, "AV12 truncated SRTCP accepted or mutated");
        auto complete = wire;
        require12(fresh.unprotect_rtcp(complete), "AV12 truncated SRTCP advanced receive state");
    }
    // Even a correctly authenticated but malformed compound must be unchanged
    // on rejection and must not consume its receive index.
    auto malformed = rr12(); malformed[3] = 0xff;
    auto invalid_wire = reference_wire12(malformed, 9); const auto invalid_copy = invalid_wire;
    rt::SrtpCipher validated(key12);
    require12(!validated.unprotect_rtcp(invalid_wire) && invalid_wire == invalid_copy,
        "AV12 authenticated malformed RTCP accepted or changed ciphertext");
    auto valid_same_index = reference_wire12(rr12(), 9);
    require12(validated.unprotect_rtcp(valid_same_index), "AV12 invalid compound advanced replay window");
    auto invalid_plain = malformed; const auto invalid_plain_copy = invalid_plain;
    require12(!tx.protect_rtcp(invalid_plain) && invalid_plain == invalid_plain_copy,
        "AV12 malformed outbound RTCP accepted or mutated");
    rt::SrtpCipher window(key12);
    for (auto index : {7u, 70u, 71u}) {
        auto p = reference_wire12(rr12(), index);
        require12(window.unprotect_rtcp(p) && p == rr12(), "AV12 increasing authenticated SRTCP index rejected");
    }
    for (auto index : {6u, 7u, 69u, 8u, 70u, 71u}) {
        auto p = reference_wire12(rr12(), index); const auto unchanged = p;
        require12(!window.unprotect_rtcp(p) && p == unchanged,
            "AV12 strict profile accepted replay or previously unseen older SRTCP index");
    }
    require12(window.srtcp_auth_failures() == 6, "AV12 older/replayed SRTCP rejection not counted");
    auto forged = reference_wire12(rr12(), 72); forged[32] = 0xff;
    require12(!window.unprotect_rtcp(forged), "AV12 forged SRTCP forward jump accepted");
    auto next = reference_wire12(rr12(), 72);
    require12(window.unprotect_rtcp(next), "AV12 forged forward jump advanced receive index");
    auto maximum = reference_wire12(rr12(), 0x7fffffffu);
    require12(window.unprotect_rtcp(maximum), "AV12 maximum 31-bit SRTCP index rejected");
    auto wrapped = reference_wire12(rr12(), 0);
    require12(!window.unprotect_rtcp(wrapped), "AV12 SRTCP receive index rolled over and reused a nonce");
}
struct Runtime12 {
    Runtime12() { WSADATA data{}; require12(WSAStartup(MAKEWORD(2, 2), &data) == 0, "AV12 WSAStartup failed"); }
    ~Runtime12() { WSACleanup(); }
};
struct Socket12 {
    SOCKET value = INVALID_SOCKET;
    explicit Socket12(int type = SOCK_DGRAM) : value(::socket(AF_INET, type, 0)) {
        require12(value != INVALID_SOCKET, "AV12 fixture socket failed");
    }
    ~Socket12() { close(); }
    Socket12(const Socket12&) = delete;
    Socket12& operator=(const Socket12&) = delete;
    void close() { if (value != INVALID_SOCKET) closesocket(std::exchange(value, INVALID_SOCKET)); }
    bool bind_port(std::uint16_t port = 0) {
        sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(port);
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        return bind(value, reinterpret_cast<const sockaddr*>(&a), sizeof(a)) == 0;
    }
    std::uint16_t port() const {
        sockaddr_in a{}; int size = sizeof(a);
        require12(getsockname(value, reinterpret_cast<sockaddr*>(&a), &size) == 0, "AV12 getsockname failed");
        return ntohs(a.sin_port);
    }
    void nonblocking() {
        u_long yes = 1; require12(ioctlsocket(value, FIONBIO, &yes) == 0, "AV12 nonblocking failed");
    }
};
struct Pair12 {
    Socket12 rtp, rtcp;
    Pair12() {
        for (unsigned attempt = 0; attempt < 128; ++attempt) {
            Socket12 first, second;
            require12(first.bind_port(), "AV12 RTP bind failed");
            const auto port = first.port();
            if (port == 65535 || !second.bind_port(static_cast<std::uint16_t>(port + 1))) continue;
            std::swap(rtp.value, first.value); std::swap(rtcp.value, second.value);
            rtp.nonblocking(); rtcp.nonblocking(); return;
        }
        throw std::runtime_error("AV12 failed to reserve loopback RTP/RTCP pair");
    }
};
template<class Pump, class Ready> void until12(Pump&& pump, Ready&& ready) {
    const auto deadline = Clock12::now() + std::chrono::seconds(2);
    do {
        pump();
        if (ready()) return;
        require12(Clock12::now() < deadline, "AV12 loopback condition timed out");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } while (true);
}
template<class Pump> Bytes12 receive12(Socket12& socket, Pump&& pump, sockaddr_in* source = nullptr) {
    Bytes12 result;
    until12(pump, [&] {
        std::array<std::uint8_t, 65536> bytes{};
        sockaddr_in address{}; int size = sizeof(address);
        const auto count = recvfrom(socket.value, reinterpret_cast<char*>(bytes.data()), static_cast<int>(bytes.size()),
            0, reinterpret_cast<sockaddr*>(&address), &size);
        if (count < 0) {
            require12(WSAGetLastError() == WSAEWOULDBLOCK, "AV12 UDP receive failed"); return false;
        }
        result.assign(bytes.begin(), bytes.begin() + count);
        if (source) *source = address;
        return true;
    });
    return result;
}
void send12(const Socket12& socket, std::span<const std::uint8_t> packet, const sockaddr_in& address) {
    require12(sendto(socket.value, reinterpret_cast<const char*>(packet.data()), static_cast<int>(packet.size()),
        0, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == static_cast<int>(packet.size()),
        "AV12 UDP feedback send failed");
}
const Bytes12 parameters12{0, 0, 0, 1, 0x67, 0x42, 0xe0, 0x1f,
                           0, 0, 0, 1, 0x68, 0xce, 0x06, 0xe2};
const Bytes12 idr12{0, 0, 0, 1, 0x65, 1, 2, 3};
void udp_abr12(bool secure) {
    Pair12 peer;
    Socket12 local;
    require12(local.bind_port(), "AV12 local feedback reservation failed");
    rt::RtpUdpConfig config;
    config.destination = "127.0.0.1:" + std::to_string(peer.rtp.port());
    config.rtcp_port = local.port(); local.close();
    config.packetizer.ssrc = sender12;
    if (secure) config.srtp_key = key12;
    rt::RtpUdpStreamer streamer(config);
    streamer.send(idr12, 0);
    sockaddr_in endpoint{};
    auto sr = receive12(peer.rtcp, [&] { streamer.poll_rtcp(); }, &endpoint);
    const auto protected_count = streamer.stats().srtcp_protected_packets;
    if (secure) {
        rt::SrtpCipher decoder(key12);
        require12(protected_count == 1 && decoder.unprotect_rtcp(sr), "AV12 UDP SR not protected/counted");
    } else require12(protected_count == 0, "AV12 clear mode unexpectedly protected RTCP");
    require12(sr[1] == 200 && be32_12(sr.data() + 4) == sender12 && be32_12(sr.data() + 20) == 1,
        "AV12 UDP SR sender identity/counters changed");
    const auto plain = rr12();
    if (secure) {
        // Neither the public injection API nor real UDP feedback may bypass SRTCP.
        require12(!streamer.ingest_rtcp(plain) && !streamer.ingest_rtcp(plain),
            "AV12 injection accepted unauthenticated RR");
        send12(peer.rtcp, plain, endpoint);
        until12([&] { streamer.poll_rtcp(); }, [&] { return streamer.stats().srtcp_auth_failures == 3; });
        const auto stats = streamer.stats();
        require12(stats.rtcp_rr_received == 0 && stats.abr_target_bitrate_kbps == 1200 &&
            stats.rtcp_fraction_lost == 0 && stats.rtcp_jitter_ms == 0,
            "AV12 unauthenticated RR altered ABR or receiver-report statistics");
    }
    rt::SrtpCipher feedback(key12);
    for (std::uint64_t report = 1; report <= 2; ++report) {
        auto packet = plain;
        if (secure) require12(feedback.protect_rtcp(packet), "AV12 feedback protection failed");
        send12(peer.rtcp, packet, endpoint);
        until12([&] { streamer.poll_rtcp(); }, [&] { return streamer.stats().rtcp_rr_received == report; });
        if (secure && report == 1) {
            require12(!streamer.ingest_rtcp(packet) && streamer.stats().rtcp_rr_received == 1 &&
                streamer.stats().srtcp_auth_failures == 4, "AV12 replay changed ABR or was not counted");
            auto tampered = packet; tampered.back() ^= 1;
            require12(!streamer.ingest_rtcp(tampered) && streamer.stats().rtcp_rr_received == 1 &&
                streamer.stats().srtcp_auth_failures == 5, "AV12 forged RR changed ABR or was not counted");
        }
    }
    const auto stats = streamer.stats();
    require12(stats.abr_target_bitrate_kbps == 750 && stats.rtcp_fraction_lost == 0.25 &&
        stats.rtcp_jitter_ms == 100 && stats.rtcp_rr_received == 2 && stats.srtp_auth_failures == 0 &&
        stats.srtcp_auth_failures == (secure ? 5u : 0u),
        "AV12 authenticated/clear RR failed to reach live UDP ABR");
    if (secure) {
        auto third = plain; require12(feedback.protect_rtcp(third), "AV12 injected RR protection failed");
        require12(streamer.ingest_rtcp(third) && streamer.stats().rtcp_rr_received == 3,
            "AV12 authenticated explicit RR injection failed");
    }
}

struct Client12 {
    rt::RtspLiteServer& server;
    Socket12 socket{SOCK_STREAM};
    std::string input;
    unsigned sequence = 0;
    explicit Client12(rt::RtspLiteServer& owner) : server(owner) {
        sockaddr_in address{}; address.sin_family = AF_INET; address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = htons(server.stats().port);
        require12(connect(socket.value, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0,
            "AV12 RTSP connect failed");
        socket.nonblocking();
    }
    void pump() {
        server.poll();
        std::array<char, 8192> bytes{};
        const auto count = recv(socket.value, bytes.data(), static_cast<int>(bytes.size()), 0);
        if (count > 0) input.append(bytes.data(), static_cast<std::size_t>(count));
        else require12(count < 0 && WSAGetLastError() == WSAEWOULDBLOCK, "AV12 RTSP receive failed");
    }
    void send(std::string_view bytes) {
        until12([&] {
            if (bytes.empty()) return;
            const auto count = ::send(socket.value, bytes.data(), static_cast<int>(bytes.size()), 0);
            if (count > 0) bytes.remove_prefix(static_cast<std::size_t>(count));
            else require12(count < 0 && WSAGetLastError() == WSAEWOULDBLOCK, "AV12 RTSP send failed");
            server.poll();
        }, [&] { return bytes.empty(); });
    }
    std::string request(std::string_view method, std::string_view path, std::string_view headers = {}) {
        send(std::string(method) + " " + std::string(path) + " RTSP/1.0\r\nCSeq: " +
            std::to_string(++sequence) + "\r\n" + std::string(headers) + "\r\n");
        std::string response;
        until12([&] { pump(); }, [&] {
            const auto end = input.find("\r\n\r\n");
            if (end == std::string::npos) return false;
            require12(input.starts_with("RTSP/1.0 200"), "AV12 RTSP request failed");
            const auto length = input.find("Content-Length: ");
            require12(length != std::string::npos && length < end, "AV12 RTSP response length missing");
            const auto total = end + 4 + std::stoul(input.substr(length + 16));
            if (input.size() < total) return false;
            response = input.substr(0, total); input.erase(0, total); return true;
        });
        return response;
    }
    Bytes12 packet(std::uint8_t expected_channel) {
        Bytes12 result;
        until12([&] { pump(); }, [&] {
            if (input.size() < 4) return false;
            require12(input[0] == '$' && static_cast<std::uint8_t>(input[1]) == expected_channel,
                "AV12 RTSP interleaved channel mismatch");
            const auto size = (std::size_t(static_cast<std::uint8_t>(input[2])) << 8) |
                static_cast<std::uint8_t>(input[3]);
            if (input.size() < size + 4) return false;
            result.assign(input.begin() + 4, input.begin() + 4 + size); input.erase(0, size + 4); return true;
        });
        return result;
    }
    void feedback(std::span<const std::uint8_t> bytes) {
        std::string frame{'$', 1, static_cast<char>(bytes.size() >> 8), static_cast<char>(bytes.size())};
        frame.append(reinterpret_cast<const char*>(bytes.data()), bytes.size()); send(frame);
    }
};
void rtsp_feedback12(bool tcp) {
    rt::RtspLiteServer server(0, 640, 480, 30, {}, false, "1188", 15, std::string(key12));
    server.send(parameters12, 0);
    Pair12 media;
    Client12 client(server);
    const auto transport = tcp ? std::string("RTP/SAVP/TCP;unicast;interleaved=0-1") :
        "RTP/SAVP;unicast;client_port=" + std::to_string(media.rtp.port()) + "-" + std::to_string(media.rtcp.port());
    const auto setup = client.request("SETUP", "/live/trackID=0", "Transport: " + transport + "\r\n");
    const auto begin = setup.find("Session: ");
    require12(begin != std::string::npos, "AV12 session header missing");
    const auto session_begin = begin + 9;
    const auto session = setup.substr(session_begin, setup.find_first_of(";\r", session_begin) - session_begin);
    client.request("PLAY", "/live", "Session: " + session + "\r\n");
    server.send(idr12, 0);
    Bytes12 last;
    for (unsigned i = 0; i < 3; ++i)
        last = tcp ? client.packet(0) : receive12(media.rtp, [&] { server.poll(); });
    sockaddr_in feedback_endpoint{};
    auto sr = tcp ? client.packet(1) : receive12(media.rtcp, [&] { server.poll(); }, &feedback_endpoint);
    rt::SrtpCipher remote(key12);
    require12(remote.unprotect_rtcp(sr) && sr[1] == 200 && server.stats().srtcp_protected_packets == 1,
        "AV12 RTSP UDP/interleaved SR not protected or counted");
    const auto ssrc = be32_12(last.data() + 8);
    require12(be32_12(sr.data() + 4) == ssrc && be32_12(sr.data() + 20) == 3,
        "AV12 RTSP SRTCP sender report lost SSRC/media counters");
    const auto sequence = static_cast<std::uint16_t>((unsigned(last[2]) << 8) | last[3]);
    auto compound = rr12(ssrc);
    const auto nack = nack12(ssrc, sequence); compound.insert(compound.end(), nack.begin(), nack.end());
    const auto send_feedback = [&](std::span<const std::uint8_t> bytes) {
        if (tcp) client.feedback(bytes); else send12(media.rtcp, bytes, feedback_endpoint);
    };
    send_feedback(compound);
    until12([&] { server.poll(); }, [&] { return server.stats().srtcp_auth_failures == 1; });
    require12(server.stats().rtcp_nack_received == 0 && server.stats().rtp_retransmitted_packets == 0,
        "AV12 unauthenticated compound reached RTSP feedback/retransmission");
    require12(remote.protect_rtcp(compound), "AV12 RTSP compound protection failed");
    auto forged = compound; forged.back() ^= 1;
    send_feedback(forged);
    until12([&] { server.poll(); }, [&] { return server.stats().srtcp_auth_failures == 2; });
    require12(server.stats().rtcp_nack_received == 0 && server.stats().rtp_retransmitted_packets == 0,
        "AV12 forged compound reached RTSP feedback");
    const auto protected_before = server.stats().srtp_protected_packets;
    send_feedback(compound);
    const auto retransmitted = tcp ? client.packet(0) : receive12(media.rtp, [&] { server.poll(); });
    require12(retransmitted == last && server.stats().rtcp_nack_received == 1 &&
        server.stats().rtp_retransmitted_packets == 1 && server.stats().srtp_protected_packets == protected_before,
        "AV12 authenticated NACK did not retransmit exact original SRTP datagram");
    send_feedback(compound);
    // A separately counted invalid-tag packet after the replay is a processing
    // barrier on this loopback channel, avoiding arbitrary sleeps.
    auto barrier = nack12(ssrc + 1, sequence);
    require12(remote.protect_rtcp(barrier), "AV12 RTSP barrier protection failed");
    barrier.back() ^= 1; send_feedback(barrier);
    until12([&] { server.poll(); }, [&] { return server.stats().srtcp_auth_failures == 4; });
    require12(server.stats().rtcp_nack_received == 1 && server.stats().rtp_retransmitted_packets == 1 &&
        server.stats().srtp_auth_failures == 0, "AV12 replay retriggered RTSP NACK feedback");
    server.close();
}
#endif
}  // namespace

void test_av12_srtcp() {
#ifdef _WIN32
    wire_and_domains12();
    tamper_and_replay12();
    Runtime12 runtime;
    udp_abr12(true);
    udp_abr12(false);
    rtsp_feedback12(false);
    rtsp_feedback12(true);
#else
    bool rejected = false;
    try { rt::SrtpCipher cipher(key12); } catch (const std::exception&) { rejected = true; }
    require12(rejected, "AV12 unsupported platform silently enabled SRTCP");
#endif
}
