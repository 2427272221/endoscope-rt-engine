#include "rtp_aac_packetizer.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {
void require_aac(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
template<class Function> void invalid_aac(Function&& function) {
    bool rejected = false;
    try { function(); } catch (const std::invalid_argument&) { rejected = true; }
    require_aac(rejected, "AAC-hbr accepted malformed input");
}
void test_roundtrip_boundaries() {
    invalid_aac([] { rt::RtpAacPacketizer packetizer({16}); });
    invalid_aac([] { rt::RtpAacPacketizer packetizer({65536}); });
    invalid_aac([] { rt::RtpAacPacketizer packetizer({1200, 128}); });
    invalid_aac([] { rt::RtpAacReassembler receiver(97, 8192); });
    rt::RtpAacPacketizer packetizer;
    invalid_aac([&] { packetizer.packetize({}, 0); });
    invalid_aac([&] { packetizer.packetize(std::vector<std::uint8_t>(8192), 0); });
    for (const auto mtu : std::array<std::size_t, 4>{17, 31, 1200, 65535}) {
        rt::RtpAacPacketizer sender({mtu, 97, 0x12345678, 65534});
        rt::RtpAacReassembler receiver;
        std::uint32_t timestamp = 0xfffffc00u;
        std::uint16_t expected_sequence = 65534;
        for (const auto size : std::array<std::size_t, 6>{1, 15, 16, 1184, 1185, 8191}) {
            std::vector<std::uint8_t> source(size), decoded;
            for (std::size_t i = 0; i < size; ++i) source[i] = static_cast<std::uint8_t>(i * 17);
            const auto packets = sender.packetize(source, timestamp);
            require_aac(packets.size() == (size + mtu - 17) / (mtu - 16),
                        "AAC-hbr fragment count does not respect the MTU");
            for (std::size_t i = 0; i < packets.size(); ++i) {
                const auto& packet = packets[i];
                const auto offset = i * (mtu - 16);
                const auto count = std::min(mtu - 16, size - offset);
                require_aac(packet.size() == 16 + count && packet[0] == 0x80 && (packet[1] & 127) == 97 &&
                    packet[2] == static_cast<std::uint8_t>(expected_sequence >> 8) &&
                    packet[3] == static_cast<std::uint8_t>(expected_sequence) &&
                    packet[8] == 0x12 && packet[9] == 0x34 && packet[10] == 0x56 && packet[11] == 0x78 &&
                    packet[12] == 0 && packet[13] == 16 &&
                    ((std::size_t(packet[14]) << 8) | packet[15]) == (size << 3) &&
                    packet[4] == static_cast<std::uint8_t>(timestamp >> 24) &&
                    packet[5] == static_cast<std::uint8_t>(timestamp >> 16) &&
                    packet[6] == static_cast<std::uint8_t>(timestamp >> 8) &&
                    packet[7] == static_cast<std::uint8_t>(timestamp),
                    "AAC-hbr RTP header, sequence wrap, size or clock changed");
                require_aac(std::equal(packet.begin() + 16, packet.end(), source.begin() + offset),
                    "AAC-hbr fragment must contain unmodified raw AU bytes after its header");
                ++expected_sequence;
                const bool last = i + 1 == packets.size();
                require_aac(receiver.push(packet, decoded) == last &&
                            (((packet[1] & 0x80) != 0) == last),
                            "AAC-hbr emitted an incomplete AU or incorrect marker");
            }
            require_aac(decoded == source && sender.next_sequence() == expected_sequence,
                        "AAC-hbr round trip changed raw AU bytes");
            timestamp += 1024;
        }
    }
}
void test_malformed_and_recovery() {
    const std::vector<std::uint8_t> source(40, 0x55);
    const auto fragments = rt::RtpAacPacketizer({32, 97, 99, 65535}).packetize(source, 1000);
    for (int mutation = 0; mutation < 15; ++mutation) {
        rt::RtpAacReassembler receiver;
        std::vector<std::uint8_t> output{1, 2, 3};
        auto packet = fragments.front();
        switch (mutation) {
        case 0: packet.resize(11); break;
        case 1: packet[0] = 0x40; break;
        case 2: packet[1] = 96; break;
        case 3: packet[13] = 8; break;
        case 4: packet[15] |= 1; break;
        case 5: packet[14] = packet[15] = 0; break;
        case 6: packet[14] = 0; packet[15] = 8; break;
        case 7: packet[1] |= 0x80; break;
        case 8: packet[0] |= 0x20; packet.back() = 0; break;
        case 9: packet[0] |= 0x20; packet.back() = 255; break;
        case 10: packet[0] |= 0x10; packet[14] = packet[15] = 255; break;
        case 11: packet[0] |= 15; break;
        case 12: packet.resize(16); break;
        case 13: packet[12] = 1; break;
        case 14: packet[13] = 32; break;
        }
        invalid_aac([&] { receiver.push(packet, output); });
        require_aac(output.empty(), "AAC-hbr exposed stale output after malformed input");
        for (const auto& good : fragments) receiver.push(good, output);
        require_aac(output == source, "AAC-hbr receiver did not recover after malformed input");
    }
    for (int mutation = 0; mutation < 6; ++mutation) {
        rt::RtpAacReassembler receiver;
        std::vector<std::uint8_t> output;
        require_aac(!receiver.push(fragments[0], output), "AAC-hbr completed first fragment early");
        auto packet = fragments[1];
        switch (mutation) {
        case 0: ++packet[3]; break;
        case 1: ++packet[7]; break;
        case 2: ++packet[11]; break;
        case 3: packet[15] += 8; break;
        case 4: packet[1] |= 0x80; break;
        case 5: packet = fragments.back(); break;
        }
        invalid_aac([&] { receiver.push(packet, output); });
    }
    rt::RtpAacReassembler bounded(97, 39);
    std::vector<std::uint8_t> output;
    invalid_aac([&] { bounded.push(fragments[0], output); });
    auto no_marker = rt::RtpAacPacketizer().packetize(source, 1).front();
    no_marker[1] &= 127;
    rt::RtpAacReassembler receiver;
    invalid_aac([&] { receiver.push(no_marker, output); });
}
void test_timestamp_and_rtp_envelopes() {
    const std::vector<std::uint8_t> source{0x21, 0x10, 0x33};
    for (const auto next_timestamp : std::array<std::uint32_t, 3>{5000, 4999, 0x80001388u}) {
        rt::RtpAacPacketizer sender;
        rt::RtpAacReassembler receiver;
        std::vector<std::uint8_t> output;
        receiver.push(sender.packetize(source, 5000).front(), output);
        const auto invalid = sender.packetize(source, next_timestamp).front();
        invalid_aac([&] { receiver.push(invalid, output); });
    }
    rt::RtpAacPacketizer sender;
    auto packet = sender.packetize(source, 0xffffffffu).front();
    // One CSRC, a one-word extension and legal padding surround the AU payload.
    packet.insert(packet.begin() + 12, {0, 0, 0, 7, 0xbe, 0xde, 0, 1, 1, 2, 3, 4});
    packet[0] = 0xb1;
    packet.insert(packet.end(), {0, 0, 0, 4});
    rt::RtpAacReassembler receiver;
    std::vector<std::uint8_t> output;
    require_aac(receiver.push(packet, output) && output == source,
                "AAC-hbr rejected valid CSRC/extension/padding RTP envelope");
    require_aac(receiver.push(sender.packetize(source, 1023).front(), output) && output == source,
                "AAC-hbr rejected natural RTP timestamp wrap");
}
}  // namespace

void test_av8_aac() {
    test_roundtrip_boundaries();
    test_malformed_and_recovery();
    test_timestamp_and_rtp_envelopes();
}
