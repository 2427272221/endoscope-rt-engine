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
#include "h264_sei_codec.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require_rtp(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Fn>
void rejects_rtp(Fn&& fn, const char* message) {
    try { fn(); } catch (const std::exception&) { return; }
    throw std::runtime_error(message);
}

struct TempDirectory {
    std::filesystem::path path;
    TempDirectory() {
        static std::atomic<unsigned> serial{0};
        path = std::filesystem::temp_directory_path() /
            ("rt-av5-rtp-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
             "-" + std::to_string(serial.fetch_add(1)));
        require_rtp(std::filesystem::create_directory(path), "cannot reserve RTP test directory");
    }
    ~TempDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};

#ifdef _WIN32
struct TestSocketRuntime {
    TestSocketRuntime() {
        WSADATA data{};
        require_rtp(WSAStartup(MAKEWORD(2, 2), &data) == 0, "test WSAStartup failed");
    }
    ~TestSocketRuntime() { WSACleanup(); }
};
using TestSocket = SOCKET;
constexpr TestSocket no_socket = INVALID_SOCKET;
#else
struct TestSocketRuntime {};
using TestSocket = int;
constexpr TestSocket no_socket = -1;
#endif

struct TestSocketOwner {
    TestSocket value = no_socket;
    ~TestSocketOwner() {
        if (value == no_socket) return;
#ifdef _WIN32
        closesocket(value);
#else
        close(value);
#endif
    }
};

struct LoopbackReceiver {
    TestSocketRuntime runtime;
    TestSocketOwner socket;
    std::uint16_t port = 0;
    explicit LoopbackReceiver(int family = AF_INET) {
        socket.value = ::socket(family, SOCK_DGRAM, IPPROTO_UDP);
        require_rtp(socket.value != no_socket, "cannot create UDP loopback receiver");
        const int receive_bytes = 256 * 1024;
        require_rtp(setsockopt(socket.value, SOL_SOCKET, SO_RCVBUF,
            reinterpret_cast<const char*>(&receive_bytes), sizeof(receive_bytes)) == 0,
            "cannot configure UDP loopback receive buffer");
        sockaddr_storage endpoint{};
        int length;
        if (family == AF_INET6) {
            auto& address = reinterpret_cast<sockaddr_in6&>(endpoint);
            address.sin6_family = AF_INET6;
            address.sin6_addr = in6addr_loopback;
            length = sizeof(address);
        } else {
            auto& address = reinterpret_cast<sockaddr_in&>(endpoint);
            address.sin_family = AF_INET;
            address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            length = sizeof(address);
        }
        require_rtp(bind(socket.value, reinterpret_cast<const sockaddr*>(&endpoint), length) == 0,
            "cannot bind ephemeral UDP loopback receiver");
#ifdef _WIN32
        int actual_length = sizeof(endpoint);
#else
        socklen_t actual_length = sizeof(endpoint);
#endif
        require_rtp(getsockname(socket.value, reinterpret_cast<sockaddr*>(&endpoint), &actual_length) == 0,
            "cannot inspect ephemeral UDP loopback port");
        port = family == AF_INET6 ? ntohs(reinterpret_cast<sockaddr_in6&>(endpoint).sin6_port) :
            ntohs(reinterpret_cast<sockaddr_in&>(endpoint).sin_port);
        require_rtp(port != 0, "UDP loopback port was not assigned");
    }
    std::string destination(bool ipv6 = false) const {
        return std::string(ipv6 ? "[::1]:" : "127.0.0.1:") + std::to_string(port);
    }
    std::vector<std::uint8_t> receive() const {
        fd_set ready;
        FD_ZERO(&ready);
        FD_SET(socket.value, &ready);
        timeval timeout{1, 0};
#ifdef _WIN32
        const int selected = select(0, &ready, nullptr, nullptr, &timeout);
#else
        const int selected = select(socket.value + 1, &ready, nullptr, nullptr, &timeout);
#endif
        require_rtp(selected == 1, "real UDP RTP loopback receive timed out");
        std::array<std::uint8_t, 65536> bytes{};
        const auto count = recv(socket.value, reinterpret_cast<char*>(bytes.data()),
            static_cast<int>(bytes.size()), 0);
        require_rtp(count >= 12, "received a truncated RTP datagram");
        return {bytes.begin(), bytes.begin() + count};
    }
};

std::uint16_t read16(const std::uint8_t* bytes) {
    return static_cast<std::uint16_t>((std::uint16_t(bytes[0]) << 8) | bytes[1]);
}
std::uint32_t read32(const std::uint8_t* bytes) {
    return (std::uint32_t(bytes[0]) << 24) | (std::uint32_t(bytes[1]) << 16) |
        (std::uint32_t(bytes[2]) << 8) | bytes[3];
}
void append_nal(std::vector<std::uint8_t>& au, const std::vector<std::uint8_t>& nal) {
    au.insert(au.end(), {0, 0, 0, 1});
    au.insert(au.end(), nal.begin(), nal.end());
}
std::string read_text(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    require_rtp(input.is_open(), "published SDP cannot be opened");
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}
std::vector<std::uint8_t> decode_base64(const std::string& text) {
    const std::string alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    require_rtp(!text.empty() && text.size() % 4 == 0, "SDP Base64 length is invalid");
    std::vector<std::uint8_t> bytes;
    unsigned accumulator = 0, bits = 0;
    bool padding = false;
    for (char c : text) {
        if (c == '=') { padding = true; continue; }
        const auto value = alphabet.find(c);
        require_rtp(!padding && value != std::string::npos, "SDP Base64 alphabet is invalid");
        accumulator = (accumulator << 6) | static_cast<unsigned>(value);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            bytes.push_back(static_cast<std::uint8_t>(accumulator >> bits));
        }
    }
    return bytes;
}

void check_sdp(const std::string& text, std::uint16_t port,
               const std::vector<std::uint8_t>& sps, const std::vector<std::uint8_t>& pps,
               bool ipv6 = false) {
    require_rtp(text.starts_with("v=0\r\no=- "), "SDP lacks RFC4566 version/origin");
    require_rtp(text.find("\r\ns=Endoscope RTP\r\n") != std::string::npos, "SDP lacks session name");
    require_rtp(text.find(ipv6 ? "\r\nc=IN IP6 ::1\r\n" : "\r\nc=IN IP4 127.0.0.1\r\n") !=
        std::string::npos, "SDP lacks the actual destination address");
    require_rtp(text.find("\r\nt=0 0\r\n") != std::string::npos, "SDP lacks session timing");
    require_rtp(text.find("\r\nm=video " + std::to_string(port) + " RTP/AVP 96\r\n") !=
        std::string::npos, "SDP destination port or payload type is wrong");
    require_rtp(text.find("\r\na=rtpmap:96 H264/90000\r\n") != std::string::npos,
        "SDP H264 clock mapping is wrong");
    require_rtp(text.find("a=fmtp:96 packetization-mode=1;profile-level-id=64001f;") !=
        std::string::npos, "SDP profile or packetization mode is wrong");
    const std::string key = "sprop-parameter-sets=";
    const auto start = text.find(key);
    require_rtp(start != std::string::npos, "SDP lacks parameter sets");
    const auto first = start + key.size();
    const auto comma = text.find(',', first);
    const auto end = text.find("\r\n", first);
    require_rtp(comma != std::string::npos && end != std::string::npos && comma < end,
        "SDP parameter sets framing is wrong");
    require_rtp(decode_base64(text.substr(first, comma - first)) == sps,
        "SDP decoded SPS differs from the source AU");
    require_rtp(decode_base64(text.substr(comma + 1, end - comma - 1)) == pps,
        "SDP decoded PPS differs from the source AU");
}

void test_rtp_packet_boundaries() {
    rt::RtpH264Packetizer sender({16, 96, 0x12345678, 65534});
    for (const auto& invalid : {std::vector<std::uint8_t>{0,0,1}, {0,0,1,0x65},
             {0,0,1,0x65,0x80,0,0,1}, {0,0,1,0x65,0x80,0,0,1,0x41},
             {0,0,1,0,0,1,0x41,0x80}}) {
        rejects_rtp([&] { sender.packetize(invalid, 42); }, "empty NAL or slice accepted");
    }
    require_rtp(sender.next_sequence() == 65534, "rejected AU consumed RTP sequence numbers");

    std::vector<std::uint8_t> au;
    append_nal(au, {0x65, 1, 2, 3});     // Exact MTU.
    append_nal(au, {0x41, 4, 5, 6, 7});  // One byte over; two full FU-A packets.
    append_nal(au, {0x0a});              // Legal end_of_sequence_rbsp().
    const auto packets = sender.packetize(au, 42);
    require_rtp(packets.size() == 4 && packets[0].size() == 16 && packets[0][12] == 0x65 &&
        packets[1].size() == 16 && packets[1][12] == 0x5c && packets[1][13] == 0x81 &&
        packets[2].size() == 16 && packets[2][12] == 0x5c && packets[2][13] == 0x41 &&
        packets[3].size() == 13 && packets[3][12] == 0x0a,
        "exact MTU and MTU+1 must select single NAL and FU-A respectively");
    rt::RtpH264Reassembler receiver;
    std::vector<std::uint8_t> decoded;
    for (const auto& packet : packets) {
        const bool last = packet[12] == 0x0a;
        require_rtp(((packet[1] & 0x80) != 0) == last && receiver.push(packet, decoded) == last,
            "non-final FU-A end must not mark the whole AU complete");
    }
    require_rtp(decoded == au, "MTU-boundary packetization changed NAL payload bytes");

    receiver.reset();
    auto bad = packets.back();
    bad[12] = 0x65;
    rejects_rtp([&] { receiver.push(bad, decoded); }, "header-only IDR accepted");
    bad[12] = 0x78;
    bad.insert(bad.end(), {0, 1, 0x65});
    rejects_rtp([&] { receiver.push(bad, decoded); }, "STAP-A accepted header-only IDR");
    require_rtp(decoded.empty(), "rejected slice leaked stale RTP output");
}

void test_rtp_loopback_and_sdp() {
    TempDirectory temporary;
    LoopbackReceiver receiver;
    const auto sdp = temporary.path / "stream.sdp";
    rt::RtpUdpConfig config;
    config.destination = receiver.destination();
    config.sdp_path = sdp.string();
    config.packetizer.mtu = 80;
    config.packetizer.sequence = 65534;
    rt::RtpUdpStreamer sender(config);
    require_rtp(!std::filesystem::exists(sdp), "SDP was published before actual SPS/PPS");
    rejects_rtp([&] { sender.send({}, 0); }, "empty AU was accepted");
    require_rtp(sender.stats().packets_sent == 0 && sender.stats().packets_dropped == 0,
        "invalid AU was counted as UDP traffic");

    const std::vector<std::uint8_t> sps{0x67, 0x64, 0, 0x1f, 0xac, 0xd9, 0x40};
    const std::vector<std::uint8_t> pps{0x68, 0xee, 0x3c, 0x80};
    const auto sei = rt::H264SeiCodec::encode("{\"frame_id\":7,\"av5\":true}");
    std::vector<std::uint8_t> slice(920, 0x55);
    slice[0] = 0x65;
    std::vector<std::uint8_t> first;
    append_nal(first, sps);
    first.insert(first.end(), sei.begin(), sei.end());
    append_nal(first, slice);
    std::vector<std::uint8_t> second;
    append_nal(second, pps);
    second.insert(second.end(), sei.begin(), sei.end());
    slice[0] = 0x41;
    append_nal(second, slice);
    std::vector<std::uint8_t> third;
    auto replacement_sps = sps;
    replacement_sps[3] = 0x28;
    append_nal(third, replacement_sps);
    append_nal(third, pps);
    append_nal(third, slice);

    rt::RtpH264Reassembler reassembler;
    std::uint16_t next_sequence = 65534;
    std::uint64_t received_packets = 0, received_bytes = 0;
    const std::int64_t origin = 47721858800LL; // 90 kHz timestamp is four ticks below wrap.
    const std::array<std::vector<std::uint8_t>, 3> aus{first, second, third};
    std::string published;
    for (std::size_t frame = 0; frame < aus.size(); ++frame) {
        const auto pts = origin + static_cast<std::int64_t>(frame) * 33333;
        sender.send(aus[frame], pts);
        const auto expected_timestamp = static_cast<std::uint32_t>(
            static_cast<std::uint64_t>(pts) / 100 * 9 + static_cast<std::uint64_t>(pts) % 100 * 9 / 100);
        bool completed = false;
        for (unsigned bounded = 0; bounded != 64 && !completed; ++bounded) {
            const auto packet = receiver.receive();
            require_rtp(packet.size() <= config.packetizer.mtu && packet[0] == 0x80 &&
                (packet[1] & 127) == 96, "UDP RTP header/MTU is wrong");
            require_rtp(read16(packet.data() + 2) == next_sequence++,
                "UDP RTP sequence does not advance across packet/uint16 wrap");
            require_rtp(read32(packet.data() + 4) == expected_timestamp,
                "UDP RTP timestamp does not follow source PTS across uint32 wrap");
            require_rtp(read32(packet.data() + 8) == config.packetizer.ssrc, "UDP RTP SSRC changed");
            ++received_packets;
            received_bytes += packet.size();
            std::vector<std::uint8_t> reconstructed;
            completed = reassembler.push(packet, reconstructed);
            require_rtp(completed == ((packet[1] & 0x80) != 0), "UDP RTP marker is not AU-final");
            if (completed) {
                require_rtp(reconstructed == aus[frame], "RFC6184 reassembly changed the Annex-B AU");
                if (frame < 2) require_rtp(rt::H264SeiCodec::extract_sei_from_annexb(reconstructed) ==
                    std::vector<std::string>{"{\"frame_id\":7,\"av5\":true}"},
                    "actual UDP transmission lost or modified SEI metadata");
            }
        }
        require_rtp(completed, "bounded RTP receive did not finish the AU");
        if (frame == 0) {
            require_rtp(!std::filesystem::exists(sdp), "SPS without PPS published fabricated SDP");
        } else if (frame == 1) {
            published = read_text(sdp);
            check_sdp(published, receiver.port, sps, pps);
        } else {
            require_rtp(read_text(sdp) == published, "SDP was regenerated after initial publication");
        }
    }
    const auto stats = sender.stats();
    require_rtp(stats.packets_sent == received_packets && stats.bytes_sent == received_bytes &&
        stats.packets_dropped == 0 && stats.send_errors == 0,
        "RTP statistics do not match actual successful UDP datagrams/bytes");
}

void test_rtp_invalid_configuration() {
    for (const std::string destination : {"", "127.0.0.1", ":5000", "127.0.0.1:",
        "127.0.0.1:0", "127.0.0.1:-1", "127.0.0.1:65536", "127.0.0.1:99999999999999999",
        "127.0.0.1:rtp", "127.0.0.1:5:6", "127.0.0.1 :5000", "[::1]5000", "[::1]:",
        "[]:5000", "::1:5000", "[::1]:5000suffix", "0.0.0.0:5000", "[::]:5000"}) {
        rejects_rtp([&] {
            rt::RtpUdpConfig config;
            config.destination = destination;
            rt::RtpUdpStreamer invalid(config);
        }, "malformed RTP destination was accepted");
    }
    LoopbackReceiver receiver;
    rt::RtpUdpConfig config;
    config.destination = receiver.destination();
    config.packetizer.payload_type = 97;
    rejects_rtp([&] { rt::RtpUdpStreamer invalid(config); }, "non-96 UDP RTP payload was accepted");
    config.packetizer.payload_type = 96;
    config.packetizer.mtu = 65508;
    rejects_rtp([&] { rt::RtpUdpStreamer invalid(config); }, "oversized UDP MTU was accepted");
    config.packetizer.mtu = 1200;
    TempDirectory temporary;
    config.sdp_path = temporary.path.string();
    rejects_rtp([&] { rt::RtpUdpStreamer invalid(config); }, "SDP directory output was accepted");
    config.sdp_path = (temporary.path / "missing-parent" / "output.sdp").string();
    rejects_rtp([&] { rt::RtpUdpStreamer invalid(config); }, "unwritable SDP parent was accepted");
    config.sdp_path = std::string("invalid\0path.sdp", 16);
    rejects_rtp([&] { rt::RtpUdpStreamer invalid(config); }, "embedded-NUL SDP path was accepted");
}

void test_rtp_closed_sdp_and_socket_lifetime() {
    TempDirectory temporary;
    LoopbackReceiver receiver;
    const auto sdp = temporary.path / "keep.sdp";
    {
        std::ofstream output(sdp);
        output << "existing complete SDP";
    }
    rt::RtpUdpConfig config;
    config.destination = "localhost:" + std::to_string(receiver.port);
    config.sdp_path = sdp.string();
    const std::vector<std::uint8_t> sps_only{0, 0, 0, 1, 0x67, 0x64, 0, 0x1f, 0x80};
    {
        auto first = std::make_unique<rt::RtpUdpStreamer>(config);
        {
            rt::RtpUdpConfig other;
            other.destination = receiver.destination();
            // Distinct local RTCP binds are required for simultaneous senders
            // targeting the same receiver. Keep the receiver's RTP endpoint.
            LoopbackReceiver feedback_port;
            other.rtcp_port = feedback_port.port;
            // Release the reservation before the streamer binds that port.
#ifdef _WIN32
            closesocket(feedback_port.socket.value);
#else
            close(feedback_port.socket.value);
#endif
            feedback_port.socket.value = no_socket;
            rt::RtpUdpStreamer independent(other);
            independent.send(sps_only, 0);
            require_rtp(receiver.receive().size() == 17, "independent sender did not reach UDP receiver");
        }
        first->send(sps_only, std::numeric_limits<std::int64_t>::max());
        const auto packet = receiver.receive();
        const auto pts = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
        const auto expected = static_cast<std::uint32_t>(pts / 100 * 9 + pts % 100 * 9 / 100);
        require_rtp(read32(packet.data() + 4) == expected,
            "large PTS overflowed RTP conversion or another sender closed Winsock");
        require_rtp(read_text(sdp) == "existing complete SDP", "incomplete SPS/PPS replaced existing SDP");
    }
    unsigned entries = 0;
    for (const auto& entry : std::filesystem::directory_iterator(temporary.path)) {
        ++entries;
        require_rtp(entry.path() == sdp, "sender destruction leaked a pending SDP file");
    }
    require_rtp(entries == 1, "SDP lifecycle removed or added unexpected output");

    const auto fail_path = temporary.path / "publish.sdp";
    config.sdp_path = fail_path.string();
    {
        rt::RtpUdpStreamer sender(config);
        require_rtp(std::filesystem::create_directory(fail_path), "cannot prepare atomic publication failure");
        std::vector<std::uint8_t> au = sps_only;
        append_nal(au, {0x68, 0xee, 0x80});
        rejects_rtp([&] { sender.send(au, 0); }, "failed atomic SDP publication was silently ignored");
        require_rtp(std::filesystem::is_directory(fail_path) && sender.stats().packets_sent == 0,
            "failed SDP publication damaged the target or sent unannounced data");
    }
    for (const auto& entry : std::filesystem::directory_iterator(temporary.path))
        require_rtp(entry.path() == sdp || entry.path() == fail_path,
            "failed SDP publication leaked its temporary file");
}

void test_rtp_ipv6_loopback() {
    TempDirectory temporary;
    LoopbackReceiver receiver(AF_INET6);
    rt::RtpUdpConfig config;
    config.destination = receiver.destination(true);
    const auto sdp = temporary.path / "ipv6.sdp";
    config.sdp_path = sdp.string();
    rt::RtpUdpStreamer sender(config);
    const std::vector<std::uint8_t> sps{0x67, 0x64, 0, 0x1f, 0x80};
    const std::vector<std::uint8_t> pps{0x68, 0xee, 0x80};
    std::vector<std::uint8_t> au;
    append_nal(au, sps);
    append_nal(au, pps);
    sender.send(au, 1000000);
    rt::RtpH264Reassembler reassembler;
    std::vector<std::uint8_t> completed;
    require_rtp(!reassembler.push(receiver.receive(), completed) &&
        reassembler.push(receiver.receive(), completed) && completed == au,
        "bracket-IPv6 UDP reassembly changed source bytes");
    check_sdp(read_text(sdp), receiver.port, sps, pps, true);
    require_rtp(sender.stats().packets_sent == 2 && sender.stats().send_errors == 0,
        "IPv6 RTP successful sends were miscounted");
}
}  // namespace

void run_av5_rtp_tests() {
    test_rtp_packet_boundaries();
    test_rtp_loopback_and_sdp();
    test_rtp_invalid_configuration();
    test_rtp_closed_sdp_and_socket_lifetime();
    test_rtp_ipv6_loopback();
}
