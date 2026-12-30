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
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {
// Public RFC 3711 Appendix B.3 test material, never deployment credentials.
constexpr std::string_view reference_key =
    "E1F97A0D3E018BE0D64FA32C06DE41390EC675AD498AFEEBB6960B3AABE6";
void require11(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
template<class F> void rejects11(F&& fn, const char* message) {
    bool rejected = false;
    try { fn(); } catch (const std::exception&) { rejected = true; }
    require11(rejected, message);
}
std::vector<std::uint8_t> hex11(std::string_view text) {
    std::vector<std::uint8_t> result;
    const auto digit = [](char c) -> unsigned {
        if (c >= '0' && c <= '9') return static_cast<unsigned>(c - '0');
        if (c >= 'A' && c <= 'F') return static_cast<unsigned>(c - 'A' + 10);
        if (c >= 'a' && c <= 'f') return static_cast<unsigned>(c - 'a' + 10);
        throw std::runtime_error("AV11 invalid reference hex");
    };
    require11(text.size() % 2 == 0, "AV11 odd reference hex");
    for (std::size_t i = 0; i < text.size(); i += 2)
        result.push_back(static_cast<std::uint8_t>((digit(text[i]) << 4) | digit(text[i + 1])));
    return result;
}
void test_key11() {
    const auto master = rt::parse_srtp_master_key(reference_key);
    const auto expected = hex11(reference_key);
    require11(std::equal(master.begin(), master.end(), expected.begin()), "AV11 master key hex decoding failed");
    for (const auto bad : {std::string{}, std::string(59, '0'), std::string(61, '0'),
        std::string(60, 'g'), std::string(39, 'A'), std::string(40, '='),
        std::string(40, '-'), std::string(40, '_'), std::string(40, ' ')}) {
        rejects11([&] { rt::parse_srtp_master_key(bad); }, "AV11 malformed master key accepted");
    }
    rejects11([&] { rt::parse_srtp_master_key(std::string(reference_key) + "\r\n"); },
              "AV11 key accepted trailing whitespace");
    rejects11([&] { rt::parse_srtp_master_key("inline:" + std::string(40, 'A') + "|2^20"); },
              "AV11 unsupported key lifetime accepted");
}

#ifdef _WIN32
using Clock11 = std::chrono::steady_clock;
void put16_11(std::vector<std::uint8_t>& p, std::size_t at, std::uint16_t value) {
    p[at] = static_cast<std::uint8_t>(value >> 8); p[at + 1] = static_cast<std::uint8_t>(value);
}
void put32_11(std::vector<std::uint8_t>& p, std::size_t at, std::uint32_t value) {
    p[at] = static_cast<std::uint8_t>(value >> 24); p[at + 1] = static_cast<std::uint8_t>(value >> 16);
    p[at + 2] = static_cast<std::uint8_t>(value >> 8); p[at + 3] = static_cast<std::uint8_t>(value);
}
std::uint16_t be16_11(const std::uint8_t* p) {
    return static_cast<std::uint16_t>((unsigned(p[0]) << 8) | p[1]);
}
std::uint32_t be32_11(const std::uint8_t* p) {
    return (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) |
        (std::uint32_t(p[2]) << 8) | p[3];
}
std::vector<std::uint8_t> packet11(std::uint16_t sequence, std::uint32_t ssrc = 0x12345678,
                                 bool audio = false) {
    std::vector<std::uint8_t> p(12 + 37, 0xab);
    p[0] = 0x80; p[1] = static_cast<std::uint8_t>(audio ? 97 : 96);
    put16_11(p, 2, sequence); put32_11(p, 4, 0x01020304); put32_11(p, 8, ssrc);
    return p;
}
void test_vectors11() {
    const auto keys = rt::derive_srtp_session_keys(rt::parse_srtp_master_key(reference_key));
    require11(std::equal(keys.encryption.begin(), keys.encryption.end(),
        hex11("C61E7A93744F39EE10734AFE3FF7A087").begin()), "AV11 RFC 3711 encryption KDF mismatch");
    require11(std::equal(keys.authentication.begin(), keys.authentication.end(),
        hex11("CEBE321F6FF7716B6FD4AB49AF256A156D38BAA4").begin()), "AV11 RFC 3711 authentication KDF mismatch");
    require11(std::equal(keys.salt.begin(), keys.salt.end(),
        hex11("30CBBC08863D8C85D49DB34A9AE1").begin()), "AV11 RFC 3711 salt KDF mismatch");
    rt::SrtpCipher sender(reference_key), receiver(reference_key);
    require11(rt::parse_srtp_master_key(sender.inline_key()) == rt::parse_srtp_master_key(reference_key),
              "AV11 inline base64 key roundtrip failed");
    require11(sender.inline_key().size() == 47, "AV11 inline key has incorrect base64 size");
    rt::SrtpCipher base64_sender(sender.inline_key().substr(7));
    // Widely used libsrtp AES_CM_128_HMAC_SHA1_80 interoperability reference.
    const auto plain = hex11("800f1234decafbadcafebabeabababababababababababababababab");
    const auto expected = hex11("800f1234decafbadcafebabe4e55dc4ce79978d88ca4d215949d2402"
                                "b78d6acc99ea179b8dbb");
    auto encrypted = plain;
    require11(sender.protect_rtp(encrypted) && encrypted == expected, "AV11 SRTP reference packet mismatch");
    auto from_base64 = plain;
    require11(base64_sender.protect_rtp(from_base64) && from_base64 == expected,
              "AV11 base64 configuration changed SRTP key material");
    auto decoded = encrypted;
    require11(receiver.unprotect_rtp(decoded) && decoded == plain, "AV11 SRTP reference decryption failed");
    require11(!receiver.unprotect_rtp(encrypted) && encrypted == expected, "AV11 reference replay accepted or mutated");
    auto duplicate_plain = plain;
    require11(!sender.protect_rtp(duplicate_plain) && duplicate_plain == plain,
              "AV11 sender reused a packet index");
}
void test_tamper11() {
    rt::SrtpCipher sender(reference_key), receiver(reference_key);
    const auto plain = packet11(100);
    auto protected_packet = plain;
    require11(sender.protect_rtp(protected_packet), "AV11 tamper fixture protection failed");
    // All fixed header bytes, ciphertext and authentication tag are covered.
    for (const auto offset : {std::size_t(1), std::size_t(2), std::size_t(4), std::size_t(8),
                              std::size_t(12), protected_packet.size() - 1}) {
        auto bad = protected_packet;
        bad[offset] ^= 1;
        const auto unchanged = bad;
        require11(!receiver.unprotect_rtp(bad) && bad == unchanged, "AV11 tampering accepted or input mutated");
    }
    require11(receiver.auth_failures() == 6, "AV11 authentication failure accounting incorrect");
    auto good = protected_packet;
    require11(receiver.unprotect_rtp(good) && good == plain, "AV11 tampering advanced receiver state");
    auto replay = protected_packet;
    require11(!receiver.unprotect_rtp(replay) && replay == protected_packet, "AV11 replay accepted");
    require11(receiver.auth_failures() == 6, "AV11 replay mislabeled as an authentication failure");
    for (std::size_t size = 0; size < protected_packet.size(); ++size) {
        rt::SrtpCipher fresh(reference_key);
        auto short_packet = std::vector(protected_packet.begin(), protected_packet.begin() + size);
        const auto unchanged = short_packet;
        require11(!fresh.unprotect_rtp(short_packet) && short_packet == unchanged,
                  "AV11 truncated SRTP accepted or mutated");
        auto original = protected_packet;
        require11(fresh.unprotect_rtp(original) && original == plain, "AV11 truncation advanced receiver state");
    }
}
void test_window11() {
    rt::SrtpCipher sender(reference_key), receiver(reference_key);
    std::vector<std::vector<std::uint8_t>> wire;
    for (const auto seq : std::array<std::uint16_t, 6>{65533, 65534, 65535, 0, 1, 2}) {
        auto p = packet11(seq);
        require11(sender.protect_rtp(p), "AV11 sender rollover failed");
        wire.push_back(std::move(p));
    }
    for (const auto at : {0, 3, 2, 4, 1, 5}) {
        auto p = wire[at];
        const auto expected = packet11(be16_11(p.data() + 2));
        require11(receiver.unprotect_rtp(p) && p == expected, "AV11 rollover or previous-ROC late packet rejected");
    }
    for (auto p : wire) require11(!receiver.unprotect_rtp(p), "AV11 previous-ROC replay accepted");
    // The highest packet was 2 after rollover. Exercise exact and larger forward gaps.
    for (const auto seq : std::array<std::uint16_t, 2>{66, 131}) {
        auto late = packet11(static_cast<std::uint16_t>(seq - 1));
        auto next = packet11(seq);
        require11(sender.protect_rtp(late) && sender.protect_rtp(next), "AV11 gap protection failed");
        auto duplicate = late;
        require11(receiver.unprotect_rtp(next) && next == packet11(seq), "AV11 forward gap rejected");
        require11(receiver.unprotect_rtp(late) && late == packet11(static_cast<std::uint16_t>(seq - 1)),
                  "AV11 gap did not clear previous window bits");
        require11(!receiver.unprotect_rtp(duplicate), "AV11 repeated late packet accepted after gap");
    }
    rt::SrtpCipher tx(reference_key), rx(reference_key);
    std::vector<std::vector<std::uint8_t>> window;
    for (std::uint16_t seq = 0; seq <= 70; ++seq) {
        auto p = packet11(seq);
        require11(tx.protect_rtp(p), "AV11 window fixture protection failed");
        window.push_back(std::move(p));
    }
    auto high = window[70];
    require11(rx.unprotect_rtp(high), "AV11 high sequence rejected");
    auto last_inside = window[7], first_outside = window[6];
    require11(rx.unprotect_rtp(last_inside) && last_inside == packet11(7), "AV11 63-packet late boundary rejected");
    require11(!rx.unprotect_rtp(first_outside) && first_outside == window[6], "AV11 64-packet old boundary accepted");
    for (int seq = 69; seq >= 8; --seq) {
        auto p = window[seq];
        require11(rx.unprotect_rtp(p) && p == packet11(static_cast<std::uint16_t>(seq)),
                  "AV11 unseen in-window packet rejected");
    }
    auto again = window[7];
    require11(!rx.unprotect_rtp(again), "AV11 late packet replay accepted");
    // A forged forward jump cannot move the replay window past genuine packets.
    auto forged = window[69]; put16_11(forged, 2, 20000);
    rt::SrtpCipher untampered(reference_key);
    require11(!untampered.unprotect_rtp(forged), "AV11 forged sequence jump accepted");
    auto first = window[0];
    require11(untampered.unprotect_rtp(first), "AV11 forged jump advanced replay state");
    rt::SrtpCipher underflow(reference_key);
    auto zero = window[0];
    require11(underflow.unprotect_rtp(zero), "AV11 zero index rejected");
    auto previous = wire[0];
    require11(!underflow.unprotect_rtp(previous), "AV11 ROC underflow accepted");
}
// Produce an authenticated but invalid padded packet to exercise transactional
// validation after decryption. This is test-only RFC interoperability material.
void retag11(std::vector<std::uint8_t>& p) {
    const auto keys = rt::derive_srtp_session_keys(rt::parse_srtp_master_key(reference_key));
    BCRYPT_ALG_HANDLE algorithm = nullptr;
    BCRYPT_HASH_HANDLE hash = nullptr;
    require11(BCryptOpenAlgorithmProvider(&algorithm, BCRYPT_SHA1_ALGORITHM, nullptr,
        BCRYPT_ALG_HANDLE_HMAC_FLAG) >= 0, "AV11 reference HMAC provider failed");
    auto status = BCryptCreateHash(algorithm, &hash, nullptr, 0,
        const_cast<PUCHAR>(keys.authentication.data()), 20, 0);
    if (status >= 0) status = BCryptHashData(hash, p.data(), static_cast<ULONG>(p.size() - 10), 0);
    std::array<std::uint8_t, 4> roc{};
    if (status >= 0) status = BCryptHashData(hash, roc.data(), 4, 0);
    std::array<std::uint8_t, 20> tag{};
    if (status >= 0) status = BCryptFinishHash(hash, tag.data(), 20, 0);
    if (hash) BCryptDestroyHash(hash);
    BCryptCloseAlgorithmProvider(algorithm, 0);
    require11(status >= 0, "AV11 reference HMAC operation failed");
    std::copy_n(tag.begin(), 10, p.end() - 10);
}
void test_headers11() {
    // Two CSRCs, one 8-byte extension, payload and encrypted 4-byte padding.
    auto plain = packet11(5);
    plain[0] = 0xb2;
    plain.insert(plain.begin() + 12, {1, 2, 3, 4, 5, 6, 7, 8,
        0xbe, 0xde, 0, 2, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17});
    plain.insert(plain.end(), {0, 0, 0, 4});
    rt::SrtpCipher sender(reference_key), receiver(reference_key);
    auto encrypted = plain;
    require11(sender.protect_rtp(encrypted), "AV11 extended padded RTP rejected");
    require11(std::equal(plain.begin(), plain.begin() + 32, encrypted.begin()), "AV11 CSRC/extension encrypted");
    require11(!std::equal(plain.begin() + 32, plain.end(), encrypted.begin() + 32), "AV11 extended payload not encrypted");
    for (const auto offset : {12u, 20u, 24u}) {
        auto tampered = encrypted; tampered[offset] ^= 1;
        require11(!receiver.unprotect_rtp(tampered), "AV11 CSRC/extension tampering accepted");
    }
    auto good = encrypted;
    require11(receiver.unprotect_rtp(good) && good == plain, "AV11 extension/padding roundtrip mismatch");
    for (const auto size : {12u, 19u, 20u, 23u, 31u}) {
        rt::SrtpCipher tx(reference_key), rx(reference_key);
        auto short_header = std::vector(plain.begin(), plain.begin() + size);
        const auto unchanged = short_header;
        require11(!tx.protect_rtp(short_header) && short_header == unchanged, "AV11 truncated extended RTP accepted");
        auto short_wire = unchanged; short_wire.resize(short_wire.size() + 10);
        require11(!rx.unprotect_rtp(short_wire), "AV11 truncated protected header accepted");
        auto complete = plain;
        require11(tx.protect_rtp(complete) && rx.unprotect_rtp(complete) && complete == plain,
                  "AV11 malformed header advanced state");
    }
    for (const auto padding : {0u, 255u}) {
        rt::SrtpCipher tx(reference_key), rx(reference_key);
        auto bad = plain; bad.back() = static_cast<std::uint8_t>(padding);
        const auto unchanged = bad;
        require11(!tx.protect_rtp(bad) && bad == unchanged, "AV11 invalid sender padding accepted");
        bad = encrypted;
        bad[plain.size() - 1] ^= static_cast<std::uint8_t>(4 ^ padding);
        retag11(bad);
        const auto invalid_wire = bad;
        require11(!rx.unprotect_rtp(bad) && bad == invalid_wire, "AV11 authenticated invalid padding accepted or mutated");
        auto complete = plain;
        require11(tx.protect_rtp(complete) && rx.unprotect_rtp(complete) && complete == plain,
                  "AV11 invalid padding advanced state");
    }
    auto bad_version = packet11(0); bad_version[0] = 0x40;
    rt::SrtpCipher tx(reference_key);
    require11(!tx.protect_rtp(bad_version), "AV11 invalid RTP version accepted");
    auto oversized_extension = plain; put16_11(oversized_extension, 22, 65535);
    require11(!tx.protect_rtp(oversized_extension), "AV11 oversized RTP extension accepted");
    auto empty_payload = packet11(0); empty_payload.resize(12);
    rt::SrtpCipher rx(reference_key);
    require11(tx.protect_rtp(empty_payload) && rx.unprotect_rtp(empty_payload) && empty_payload.size() == 12,
              "AV11 valid empty RTP payload rejected");
}
void test_ssrc11() {
    rt::SrtpCipher tx(reference_key), rx(reference_key);
    for (const auto sequence : {65535, 0, 1}) {
        const auto video_plain = packet11(static_cast<std::uint16_t>(sequence), 0x11111111);
        const auto audio_plain = packet11(static_cast<std::uint16_t>(sequence), 0x22222222, true);
        auto video = video_plain, audio = audio_plain;
        require11(tx.protect_rtp(video) && tx.protect_rtp(audio), "AV11 SSRC sender state crossed tracks");
        require11(!std::equal(video.begin() + 12, video.end(), audio.begin() + 12), "AV11 SSRC absent from counter IV");
        const auto replay = audio;
        require11(rx.unprotect_rtp(audio) && audio == audio_plain &&
                  rx.unprotect_rtp(video) && video == video_plain, "AV11 SSRC receiver state crossed tracks");
        auto duplicate = replay;
        require11(!rx.unprotect_rtp(duplicate), "AV11 audio replay accepted");
    }
    // Bidirectional use of one cipher must not share send and receive windows.
    auto p = packet11(1, 0x33333333);
    const auto plain = p;
    require11(tx.protect_rtp(p) && tx.unprotect_rtp(p) && p == plain, "AV11 sending and receiving state aliased");
    tx.retire_ssrc(0x33333333);
    // Retiring one ended stream must not reset any other active track.
    auto audio_replay = packet11(1, 0x22222222, true);
    require11(!tx.protect_rtp(audio_replay), "AV11 retiring SSRC reset an unrelated track");
    auto new_stream = packet11(0, 0x44444444);
    require11(tx.protect_rtp(new_stream) && rx.unprotect_rtp(new_stream) &&
              new_stream == packet11(0, 0x44444444), "AV11 new SSRC rejected after stream retirement");
}

struct Socket11 {
    SOCKET value = INVALID_SOCKET;
    explicit Socket11(int type) : value(::socket(AF_INET, type, type == SOCK_STREAM ? IPPROTO_TCP : IPPROTO_UDP)) {
        require11(value != INVALID_SOCKET, "AV11 fixture socket failed");
    }
    Socket11(const Socket11&) = delete;
    Socket11& operator=(const Socket11&) = delete;
    ~Socket11() { close(); }
    void close() { if (value != INVALID_SOCKET) closesocket(std::exchange(value, INVALID_SOCKET)); }
    bool bind_port(std::uint16_t port = 0) {
        sockaddr_in a{}; a.sin_family = AF_INET; a.sin_addr.s_addr = htonl(INADDR_LOOPBACK); a.sin_port = htons(port);
        return bind(value, reinterpret_cast<const sockaddr*>(&a), sizeof(a)) == 0;
    }
    std::uint16_t port() const {
        sockaddr_in a{}; int size = sizeof(a);
        require11(getsockname(value, reinterpret_cast<sockaddr*>(&a), &size) == 0, "AV11 getsockname failed");
        return ntohs(a.sin_port);
    }
    void nonblocking() {
        u_long enabled = 1;
        require11(ioctlsocket(value, FIONBIO, &enabled) == 0, "AV11 nonblocking failed");
    }
};
struct Runtime11 {
    Runtime11() { WSADATA data{}; require11(WSAStartup(MAKEWORD(2, 2), &data) == 0, "AV11 WSA startup failed"); }
    ~Runtime11() { WSACleanup(); }
};
struct Pair11 {
    Socket11 rtp{SOCK_DGRAM}, rtcp{SOCK_DGRAM};
    Pair11() {
        for (unsigned attempt = 0; attempt < 128; ++attempt) {
            Socket11 candidate(SOCK_DGRAM), feedback(SOCK_DGRAM);
            require11(candidate.bind_port(), "AV11 UDP bind failed");
            const auto p = candidate.port();
            if (p == 65535 || !feedback.bind_port(static_cast<std::uint16_t>(p + 1))) continue;
            std::swap(rtp.value, candidate.value); std::swap(rtcp.value, feedback.value);
            rtp.nonblocking(); rtcp.nonblocking(); return;
        }
        throw std::runtime_error("AV11 cannot reserve UDP pair");
    }
    std::string transport() const {
        return "RTP/SAVP;unicast;client_port=" + std::to_string(rtp.port()) + "-" + std::to_string(rtcp.port());
    }
};
std::vector<std::uint8_t> receive11(Socket11& socket, rt::RtspLiteServer* server = nullptr) {
    const auto deadline = Clock11::now() + std::chrono::seconds(2);
    std::array<std::uint8_t, 65536> bytes{};
    for (;;) {
        if (server) server->poll();
        const auto count = recv(socket.value, reinterpret_cast<char*>(bytes.data()), static_cast<int>(bytes.size()), 0);
        if (count > 0) return {bytes.begin(), bytes.begin() + count};
        require11(count < 0 && WSAGetLastError() == WSAEWOULDBLOCK, "AV11 UDP receive failed");
        require11(Clock11::now() < deadline, "AV11 UDP receive timed out");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}
const std::vector<std::uint8_t> parameters11{0, 0, 0, 1, 0x67, 0x42, 0xe0, 0x1f,
                                           0, 0, 0, 1, 0x68, 0xce, 0x06, 0xe2};
const std::vector<std::uint8_t> idr11{0, 0, 0, 1, 0x65, 1, 2, 3, 4, 5};
struct SdpFile11 {
    std::filesystem::path directory = std::filesystem::temp_directory_path() /
        ("rt-av11-srtp-" + std::to_string(Clock11::now().time_since_epoch().count()));
    SdpFile11() { require11(std::filesystem::create_directory(directory), "AV11 cannot reserve SDP directory"); }
    ~SdpFile11() { std::error_code error; std::filesystem::remove_all(directory, error); }
};
void test_udp11() {
    Runtime11 runtime;
    Pair11 receiver;
    Socket11 feedback(SOCK_DGRAM);
    require11(feedback.bind_port(), "AV11 local RTCP bind failed");
    const auto feedback_port = feedback.port(); feedback.close();
    SdpFile11 file;
    rt::RtpUdpConfig config;
    config.destination = "127.0.0.1:" + std::to_string(receiver.rtp.port());
    config.rtcp_port = feedback_port;
    config.sdp_path = (file.directory / "secure.sdp").string();
    config.srtp_key = reference_key;
    config.packetizer.mtu = 300;
    config.packetizer.sequence = 65534;
    rt::RtpUdpStreamer streamer(config);
    auto au = parameters11;
    au.insert(au.end(), idr11.begin(), idr11.end());
    au.resize(5000, 0x55);
    streamer.send(au, 0);
    const auto stats = streamer.stats();
    require11(stats.packets_sent > 3 && stats.srtp_protected_packets == stats.packets_sent &&
              stats.srtp_auth_failures == 0 && stats.packets_dropped == 0, "AV11 UDP SRTP accounting failed");
    rt::SrtpCipher cipher(reference_key);
    rt::RtpH264Reassembler reassembler;
    std::vector<std::uint8_t> decoded;
    std::uint64_t wire_bytes = 0;
    bool complete = false;
    for (std::uint64_t i = 0; i < stats.packets_sent; ++i) {
        auto packet = receive11(receiver.rtp);
        wire_bytes += packet.size();
        require11(packet.size() <= config.packetizer.mtu, "AV11 SRTP exceeded configured wire MTU");
        require11(cipher.unprotect_rtp(packet), "AV11 UDP sender ciphertext did not authenticate");
        complete = reassembler.push(packet, decoded);
        require11(complete == (i + 1 == stats.packets_sent), "AV11 UDP RTP AU marker changed");
    }
    require11(complete && decoded == au && wire_bytes == stats.bytes_sent, "AV11 UDP SRTP media roundtrip failed");
    std::ifstream input(config.sdp_path, std::ios::binary);
    const std::string sdp{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    require11(sdp.find("RTP/SAVP 96\r\n") != std::string::npos && sdp.find("RTP/AVP 96") == std::string::npos &&
              sdp.find("a=crypto:1 AES_CM_128_HMAC_SHA1_80 " + cipher.inline_key()) != std::string::npos,
              "AV11 UDP SDP did not advertise configured SRTP");
}
struct Client11 {
    rt::RtspLiteServer& server;
    Socket11 socket{SOCK_STREAM};
    std::string input;
    unsigned cseq = 0;
    explicit Client11(rt::RtspLiteServer& value) : server(value) {
        sockaddr_in address{}; address.sin_family = AF_INET; address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = htons(server.stats().port);
        require11(connect(socket.value, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0,
                  "AV11 RTSP fixture connect failed");
        socket.nonblocking();
    }
    void send(std::string_view bytes) {
        std::size_t offset = 0;
        const auto deadline = Clock11::now() + std::chrono::seconds(2);
        while (offset < bytes.size()) {
            const auto sent = ::send(socket.value, bytes.data() + offset, static_cast<int>(bytes.size() - offset), 0);
            if (sent > 0) offset += static_cast<std::size_t>(sent);
            else require11(sent < 0 && WSAGetLastError() == WSAEWOULDBLOCK, "AV11 RTSP fixture send failed");
            require11(Clock11::now() < deadline, "AV11 RTSP fixture send timed out");
            server.poll();
        }
    }
    void read_more() {
        server.poll();
        std::array<char, 8192> bytes{};
        const auto count = recv(socket.value, bytes.data(), static_cast<int>(bytes.size()), 0);
        if (count > 0) input.append(bytes.data(), static_cast<std::size_t>(count));
        else require11(count < 0 && WSAGetLastError() == WSAEWOULDBLOCK, "AV11 RTSP fixture receive failed");
    }
    std::string request(std::string_view method, std::string_view path = "/live", std::string_view headers = {}) {
        send(std::string(method) + " " + std::string(path) + " RTSP/1.0\r\nCSeq: " +
             std::to_string(++cseq) + "\r\n" + std::string(headers) + "\r\n");
        const auto deadline = Clock11::now() + std::chrono::seconds(2);
        for (;;) {
            const auto end = input.find("\r\n\r\n");
            if (end != std::string::npos) {
                const auto length = input.find("Content-Length: ");
                require11(length != std::string::npos && length < end, "AV11 RTSP response length missing");
                const auto size = end + 4 + std::stoul(input.substr(length + 16));
                if (input.size() >= size) {
                    auto response = input.substr(0, size); input.erase(0, size); return response;
                }
            }
            require11(Clock11::now() < deadline, "AV11 RTSP response timed out");
            read_more(); std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    std::vector<std::uint8_t> packet(std::uint8_t channel) {
        const auto deadline = Clock11::now() + std::chrono::seconds(2);
        for (;;) {
            if (input.size() >= 4) {
                require11(input[0] == '$', "AV11 RTSP interleaving framing lost");
                const auto size = (std::size_t(static_cast<std::uint8_t>(input[2])) << 8) |
                    static_cast<std::uint8_t>(input[3]);
                if (input.size() >= size + 4) {
                    const auto actual = static_cast<std::uint8_t>(input[1]);
                    std::vector<std::uint8_t> p(input.begin() + 4, input.begin() + 4 + size);
                    input.erase(0, size + 4);
                    if (actual == channel) return p;
                    continue;  // Sender reports are on the independently negotiated channel.
                }
            }
            require11(Clock11::now() < deadline, "AV11 RTSP interleaved packet timed out");
            read_more(); std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
};
std::string session11(std::string_view response) {
    const auto offset = response.find("Session: ");
    require11(offset != std::string_view::npos, "AV11 RTSP session missing");
    const auto begin = offset + 9;
    return std::string(response.substr(begin, response.find_first_of(";\r", begin) - begin));
}
std::uint16_t server_feedback11(std::string_view response) {
    const auto offset = response.find("server_port=");
    require11(offset != std::string_view::npos, "AV11 RTSP server UDP ports missing");
    const auto dash = response.find('-', offset);
    return static_cast<std::uint16_t>(std::stoul(std::string(response.substr(dash + 1))));
}
void test_rtsp11(bool tcp) {
    rt::RtspLiteServer server(0, 640, 480, 30, {}, true, "1188", 15, std::string(reference_key));
    server.send(parameters11, 0);
    Pair11 video_udp, audio_udp;
    Client11 client(server);
    const auto description = client.request("DESCRIBE");
    rt::SrtpCipher decoder(reference_key);
    const auto crypto = "a=crypto:1 AES_CM_128_HMAC_SHA1_80 " + decoder.inline_key();
    const auto first_crypto = description.find(crypto);
    require11(description.starts_with("RTSP/1.0 200") && first_crypto != std::string::npos &&
              description.find(crypto, first_crypto + 1) != std::string::npos &&
              description.find("m=video 0 RTP/SAVP 96") != std::string::npos &&
              description.find("m=audio 0 RTP/SAVP 97") != std::string::npos,
              "AV11 RTSP SDP missing per-track SRTP advertisement");
    const auto downgrade = client.request("SETUP", "/live/trackID=0",
        "Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n");
    require11(downgrade.starts_with("RTSP/1.0 461") && server.stats().active_sessions == 0,
              "AV11 secure RTSP accepted plaintext downgrade");
    const auto alternatives = client.request("SETUP", "/live/trackID=0",
        "Transport: RTP/AVP/TCP;unicast;interleaved=0-1,RTP/SAVP/TCP;unicast;interleaved=0-1\r\n");
    require11(alternatives.starts_with("RTSP/1.0 461"), "AV11 ambiguous RTSP transport alternatives accepted");
    const auto transport = tcp ? std::string("RTP/SAVP/TCP;unicast;interleaved=0-1") : video_udp.transport();
    const auto setup = client.request("SETUP", "/live/trackID=0", "Transport: " + transport + "\r\n");
    require11(setup.starts_with("RTSP/1.0 200") && setup.find("Transport: RTP/SAVP") != std::string::npos,
              "AV11 secure video SETUP failed");
    const auto session = session11(setup);
    const auto session_header = "Session: " + session + "\r\n";
    const auto audio_transport = tcp ? std::string("RTP/SAVP/TCP;unicast;interleaved=2-3") : audio_udp.transport();
    const auto audio_setup = client.request("SETUP", "/live/trackID=1",
        session_header + "Transport: " + audio_transport + "\r\n");
    require11(audio_setup.starts_with("RTSP/1.0 200"), "AV11 secure audio SETUP failed");
    require11(client.request("PLAY", "/live", session_header).starts_with("RTSP/1.0 200"), "AV11 secure PLAY failed");
    server.send(idr11, 0);
    std::vector<std::uint8_t> wire, video, bootstrap;
    rt::RtpH264Reassembler reassembler;
    for (unsigned nal = 0; nal < 3; ++nal) {
        wire = tcp ? client.packet(0) : receive11(video_udp.rtp, &server);
        video = wire;
        require11(decoder.unprotect_rtp(video) && (video[1] & 127) == 96,
                  "AV11 RTSP secure video not decryptable");
        require11(reassembler.push(video, bootstrap) == (nal == 2),
                  "AV11 secure RTSP bootstrap marker incorrect");
    }
    auto expected_bootstrap = parameters11;
    expected_bootstrap.insert(expected_bootstrap.end(), idr11.begin(), idr11.end());
    require11(bootstrap == expected_bootstrap, "AV11 secure RTSP bootstrap lost parameter sets or IDR");
    const auto sequence = be16_11(video.data() + 2);
    const auto video_ssrc = be32_11(video.data() + 8);
    const std::vector<std::uint8_t> audio{0x21, 0x10, 0x56, 0xe5, 0x00};
    server.send_audio(audio, 0);
    auto audio_packet = tcp ? client.packet(2) : receive11(audio_udp.rtp, &server);
    require11(decoder.unprotect_rtp(audio_packet) && (audio_packet[1] & 127) == 97 &&
              be32_11(audio_packet.data() + 8) != video_ssrc && audio_packet.size() == audio.size() + 16 &&
              std::equal(audio.begin(), audio.end(), audio_packet.begin() + 16),
              "AV11 secure RTSP audio SSRC or payload incorrect");
    std::vector<std::uint8_t> nack(16, 0);
    nack[0] = 0x81; nack[1] = 205; nack[3] = 3;
    put32_11(nack, 4, 0xabcdef01); put32_11(nack, 8, video_ssrc); put16_11(nack, 12, sequence);
    const auto protected_before = server.stats().srtp_protected_packets;
    const auto send_feedback = [&](const std::vector<std::uint8_t>& bytes) {
        if (tcp) {
            const char header[]{'$', 1, static_cast<char>(bytes.size() >> 8), static_cast<char>(bytes.size())};
            std::string frame(header, 4);
            frame.append(reinterpret_cast<const char*>(bytes.data()), bytes.size());
            client.send(frame);
        } else {
            sockaddr_in address{}; address.sin_family = AF_INET; address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            address.sin_port = htons(server_feedback11(setup));
            require11(sendto(video_udp.rtcp.value, reinterpret_cast<const char*>(bytes.data()), static_cast<int>(bytes.size()),
                0, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == static_cast<int>(bytes.size()),
                "AV11 NACK fixture send failed");
        }
    };
    const auto rejected_before = server.stats().srtcp_auth_failures;
    send_feedback(nack);
    const auto rejection_deadline = Clock11::now() + std::chrono::seconds(2);
    while (server.stats().srtcp_auth_failures == rejected_before) {
        server.poll();
        require11(Clock11::now() < rejection_deadline, "AV11 plaintext NACK rejection timed out");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    require11(server.stats().rtcp_nack_received == 0 && server.stats().rtp_retransmitted_packets == 0,
              "AV11 plaintext feedback triggered secure retransmission");
    require11(decoder.protect_rtcp(nack), "AV11 authenticated NACK fixture protection failed");
    send_feedback(nack);
    const auto retransmitted = tcp ? client.packet(0) : receive11(video_udp.rtp, &server);
    require11(retransmitted == wire && server.stats().rtp_retransmitted_packets == 1 &&
              server.stats().srtp_protected_packets == protected_before && server.stats().srtp_auth_failures == 0 &&
              server.stats().srtcp_auth_failures == rejected_before + 1,
              "AV11 NACK re-protected or modified the original SRTP datagram");
    auto replay = retransmitted;
    require11(!decoder.unprotect_rtp(replay), "AV11 retransmitted SRTP escaped replay protection");
    const std::vector<std::uint8_t> delta{0, 0, 0, 1, 0x41, 7, 8, 9};
    server.send(delta, 33333);
    auto next = tcp ? client.packet(0) : receive11(video_udp.rtp, &server);
    require11(decoder.unprotect_rtp(next) && be16_11(next.data() + 2) == static_cast<std::uint16_t>(sequence + 1),
              "AV11 secure NACK advanced sender RTP index");
    require11(client.request("TEARDOWN", "/live", session_header).starts_with("RTSP/1.0 200") &&
              server.stats().active_sessions == 0, "AV11 secure teardown retained the session");
    const auto replacement = client.request("SETUP", "/live/trackID=0", "Transport: " + transport + "\r\n");
    require11(replacement.starts_with("RTSP/1.0 200"), "AV11 secure replacement session SETUP failed");
    const auto new_header = "Session: " + session11(replacement) + "\r\n";
    require11(client.request("PLAY", "/live", new_header).starts_with("RTSP/1.0 200"),
              "AV11 secure replacement session PLAY failed");
    server.send(idr11, 66666);
    auto replacement_packet = tcp ? client.packet(0) : receive11(video_udp.rtp, &server);
    require11(decoder.unprotect_rtp(replacement_packet) && be32_11(replacement_packet.data() + 8) != video_ssrc,
              "AV11 replacement secure session reused a retired SSRC");
    server.close();
    require11(server.stats().active_sessions == 0 && server.stats().port == 0,
              "AV11 secure close retained active transport state");
}
void test_negotiation11() {
    rt::RtspLiteServer plain(0, 640, 480, 30);
    Client11 client(plain);
    const auto response = client.request("SETUP", "/live/trackID=0",
        "Transport: RTP/SAVP/TCP;unicast;interleaved=0-1\r\n");
    require11(response.starts_with("RTSP/1.0 461") && plain.stats().active_sessions == 0,
              "AV11 plaintext server falsely negotiated secure RTP");
}
#endif
}  // namespace

void test_av11_srtp() {
    test_key11();
#ifdef _WIN32
    test_vectors11();
    test_tamper11();
    test_window11();
    test_headers11();
    test_ssrc11();
    test_udp11();
    Runtime11 runtime;
    test_rtsp11(false);
    test_rtsp11(true);
    test_negotiation11();
#else
    rejects11([] { rt::SrtpCipher unsupported(reference_key); }, "AV11 unsupported platform silently accepted SRTP");
#endif
}
