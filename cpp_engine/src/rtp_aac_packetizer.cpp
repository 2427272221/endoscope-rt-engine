#include "rtp_aac_packetizer.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace rt {
namespace {
std::uint16_t be16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>((std::uint16_t(p[0]) << 8) | p[1]);
}
std::uint32_t be32(const std::uint8_t* p) {
    return (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) |
        (std::uint32_t(p[2]) << 8) | p[3];
}
}

RtpAacPacketizer::RtpAacPacketizer(RtpAacConfig config) : config_(config) {
    if (config.mtu < 17 || config.mtu > 65535 || config.payload_type > 127)
        throw std::invalid_argument("invalid AAC RTP MTU or payload type");
}
std::vector<std::vector<std::uint8_t>> RtpAacPacketizer::packetize(
    std::span<const std::uint8_t> raw_aac, std::uint32_t timestamp) {
    if (raw_aac.empty() || raw_aac.size() > 8191)
        throw std::invalid_argument("AAC-hbr AU size must be 1..8191");
    const auto capacity = config_.mtu - 16;
    std::vector<std::vector<std::uint8_t>> packets;
    packets.reserve((raw_aac.size() + capacity - 1) / capacity);
    for (std::size_t offset = 0; offset < raw_aac.size();) {
        const auto count = std::min(capacity, raw_aac.size() - offset);
        const bool last = offset + count == raw_aac.size();
        auto& packet = packets.emplace_back(16 + count);
        packet[0] = 0x80;
        packet[1] = static_cast<std::uint8_t>(config_.payload_type | (last ? 0x80 : 0));
        const auto sequence = config_.sequence++;
        packet[2] = static_cast<std::uint8_t>(sequence >> 8);
        packet[3] = static_cast<std::uint8_t>(sequence);
        for (unsigned byte = 0; byte < 4; ++byte) {
            packet[4 + byte] = static_cast<std::uint8_t>(timestamp >> (24 - byte * 8));
            packet[8 + byte] = static_cast<std::uint8_t>(config_.ssrc >> (24 - byte * 8));
        }
        packet[12] = 0;
        packet[13] = 16;
        const auto header = static_cast<std::uint16_t>(raw_aac.size() << 3);
        packet[14] = static_cast<std::uint8_t>(header >> 8);
        packet[15] = static_cast<std::uint8_t>(header);
        std::copy_n(raw_aac.begin() + offset, count, packet.begin() + 16);
        offset += count;
    }
    return packets;
}

RtpAacReassembler::RtpAacReassembler(std::uint8_t payload_type, std::size_t max_access_unit_bytes)
    : payload_type_(payload_type), max_bytes_(max_access_unit_bytes) {
    if (payload_type > 127 || !max_bytes_ || max_bytes_ > 8191)
        throw std::invalid_argument("invalid AAC RTP receiver configuration");
}
void RtpAacReassembler::reset() noexcept {
    au_.clear();
    expected_size_ = 0;
    have_sequence_ = active_ = have_timestamp_ = false;
}
bool RtpAacReassembler::push(std::span<const std::uint8_t> packet,
                           std::vector<std::uint8_t>& completed_raw_aac) {
    completed_raw_aac.clear();
    const auto fail = [&]() -> void {
        reset();
        throw std::invalid_argument("malformed or discontinuous AAC-hbr RTP packet");
    };
    if (packet.size() < 16 || (packet[0] >> 6) != 2 || (packet[1] & 127) != payload_type_) fail();
    std::size_t begin = 12 + (packet[0] & 15) * 4, end = packet.size();
    if (begin > end) fail();
    if (packet[0] & 0x20) {
        const auto padding = packet.back();
        if (!padding || padding > end - begin) fail();
        end -= padding;
    }
    if (packet[0] & 0x10) {
        if (end - begin < 4) fail();
        const std::size_t extension = 4 + std::size_t(be16(packet.data() + begin + 2)) * 4;
        if (extension > end - begin) fail();
        begin += extension;
    }
    if (end - begin <= 4 || be16(packet.data() + begin) != 16) fail();
    const auto header = be16(packet.data() + begin + 2);
    const std::size_t size = header >> 3, count = end - begin - 4;
    if ((header & 7) || !size || size > max_bytes_) fail();
    const auto sequence = be16(packet.data() + 2);
    const auto timestamp = be32(packet.data() + 4), ssrc = be32(packet.data() + 8);
    if (have_sequence_ && (sequence != next_sequence_ || ssrc != ssrc_)) fail();
    if (active_) {
        if (timestamp != timestamp_ || size != expected_size_) fail();
    } else {
        // Unsigned subtraction accepts wrap but rejects duplicate/backward and
        // ambiguous half-clock jumps, without signed-overflow assumptions.
        const auto delta = timestamp - timestamp_;
        if (have_timestamp_ && (!delta || delta >= 0x80000000u)) fail();
        timestamp_ = timestamp;
        expected_size_ = size;
        active_ = true;
    }
    if (count > expected_size_ - au_.size()) fail();
    const bool complete = au_.size() + count == expected_size_;
    if (((packet[1] & 0x80) != 0) != complete) fail();
    au_.insert(au_.end(), packet.begin() + begin + 4, packet.begin() + end);
    ssrc_ = ssrc;
    next_sequence_ = static_cast<std::uint16_t>(sequence + 1);
    have_sequence_ = have_timestamp_ = true;
    if (!complete) return false;
    completed_raw_aac.swap(au_);
    au_.clear();
    active_ = false;
    return true;
}
}  // namespace rt
