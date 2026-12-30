#include "rtp_h264_packetizer.hpp"
#include "h264_sei_codec.hpp"

#include <algorithm>
#include <stdexcept>

namespace rt {
namespace {
std::uint16_t be16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>((p[0] << 8) | p[1]);
}
std::uint32_t be32(const std::uint8_t* p) {
    return (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) |
           (std::uint32_t(p[2]) << 8) | p[3];
}
bool single_nal(std::uint8_t header) {
    const auto type = header & 31;
    return !(header & 0x80) && type >= 1 && type <= 23;
}
// Coded slices require payload; end-of-sequence and end-of-stream may be header-only.
bool empty_slice(std::uint8_t header, std::size_t size) {
    const auto type = header & 31;
    return size == 1 && ((type >= 1 && type <= 5) || (type >= 19 && type <= 21));
}
}  // namespace

RtpH264Packetizer::RtpH264Packetizer(RtpH264Config config) : config_(config) {
    if (config_.mtu < 15 || config_.mtu > 65535 || config_.payload_type > 127) {
        throw std::invalid_argument("invalid RTP MTU or payload type");
    }
}

std::vector<std::vector<std::uint8_t>> RtpH264Packetizer::packetize(
    std::span<const std::uint8_t> annexb, std::uint32_t timestamp) {
    const auto nals = split_h264_annexb(annexb);
    if (nals.empty()) throw std::invalid_argument("empty H264 access unit");
    for (const auto nal : nals) {
        if (empty_slice(nal[0], nal.size())) throw std::invalid_argument("empty H264 coded slice");
    }
    std::vector<std::vector<std::uint8_t>> packets;
    const auto payload_limit = config_.mtu - 12;
    auto header = [&](std::size_t bytes, bool marker) -> std::vector<std::uint8_t>& {
        auto& p = packets.emplace_back(12 + bytes);
        p[0] = 0x80;
        p[1] = config_.payload_type | (marker ? 0x80 : 0);
        const auto seq = config_.sequence++;
        p[2] = static_cast<std::uint8_t>(seq >> 8);
        p[3] = static_cast<std::uint8_t>(seq);
        for (int i = 0; i < 4; ++i) {
            p[4 + i] = static_cast<std::uint8_t>(timestamp >> (24 - i * 8));
            p[8 + i] = static_cast<std::uint8_t>(config_.ssrc >> (24 - i * 8));
        }
        return p;
    };
    for (std::size_t index = 0; index < nals.size(); ++index) {
        const auto nal = nals[index];
        const bool last = index + 1 == nals.size();
        if (nal.size() <= payload_limit) {
            auto& p = header(nal.size(), last);
            std::copy(nal.begin(), nal.end(), p.begin() + 12);
            continue;
        }
        for (std::size_t offset = 1; offset < nal.size();) {
            const auto count = std::min(payload_limit - 2, nal.size() - offset);
            const bool end = offset + count == nal.size();
            auto& p = header(count + 2, last && end);
            p[12] = (nal[0] & 0xe0) | 28;
            p[13] = (nal[0] & 31) | (offset == 1 ? 0x80 : 0) | (end ? 0x40 : 0);
            std::copy_n(nal.begin() + offset, count, p.begin() + 14);
            offset += count;
        }
    }
    return packets;
}

RtpH264Reassembler::RtpH264Reassembler(std::uint8_t payload_type,
    std::size_t max_access_unit_bytes)
    : payload_type_(payload_type), max_bytes_(max_access_unit_bytes) {
    if (payload_type > 127 || max_bytes_ < 5) {
        throw std::invalid_argument("invalid RTP receiver configuration");
    }
}

void RtpH264Reassembler::reset() noexcept {
    au_.clear();
    have_sequence_ = active_ = fragmented_ = false;
}

bool RtpH264Reassembler::push(std::span<const std::uint8_t> packet,
    std::vector<std::uint8_t>& completed_annexb) {
    completed_annexb.clear();
    try {
        auto require = [](bool condition) {
            if (!condition) throw std::invalid_argument("malformed or discontinuous H264 RTP");
        };
        require(packet.size() >= 12 && (packet[0] >> 6) == 2 &&
                (packet[1] & 127) == payload_type_);
        std::size_t start = 12 + (packet[0] & 15) * 4;
        require(start <= packet.size());
        if (packet[0] & 0x10) {
            require(packet.size() - start >= 4);
            const std::size_t extension_bytes = 4 + std::size_t(be16(packet.data() + start + 2)) * 4;
            require(extension_bytes <= packet.size() - start);
            start += extension_bytes;
        }
        auto end = packet.size();
        if (packet[0] & 0x20) {
            const auto padding = packet.back();
            require(padding != 0 && padding <= end - start);
            end -= padding;
        }
        require(start < end);
        const auto sequence = be16(packet.data() + 2);
        const auto timestamp = be32(packet.data() + 4);
        const auto ssrc = be32(packet.data() + 8);
        require(!have_sequence_ || (sequence == next_sequence_ && ssrc == ssrc_));
        require(!active_ || timestamp == timestamp_);
        next_sequence_ = static_cast<std::uint16_t>(sequence + 1);
        have_sequence_ = active_ = true;
        timestamp_ = timestamp;
        ssrc_ = ssrc;
        const auto payload = packet.subspan(start, end - start);
        const auto nal = payload[0];
        require(!(nal & 0x80));
        auto append = [&](std::span<const std::uint8_t> bytes) {
            require(bytes.size() <= max_bytes_ - au_.size());
            au_.insert(au_.end(), bytes.begin(), bytes.end());
        };
        const std::uint8_t prefix[]{0, 0, 0, 1};
        if (single_nal(nal)) {
            require(!fragmented_ && !empty_slice(nal, payload.size()));
            append(prefix);
            append(payload);
        } else if ((nal & 31) == 24) {
            require(!fragmented_ && payload.size() > 1);
            std::size_t pos = 1;
            while (pos < payload.size()) {
                require(payload.size() - pos >= 2);
                const auto size = be16(payload.data() + pos);
                pos += 2;
                require(size > 0 && size <= payload.size() - pos && single_nal(payload[pos]) &&
                        !empty_slice(payload[pos], size));
                append(prefix);
                append(payload.subspan(pos, size));
                pos += size;
            }
        } else {
            require((nal & 31) == 28 && payload.size() >= 3);
            const auto fu = payload[1];
            const bool first = (fu & 0x80) != 0;
            const bool last = (fu & 0x40) != 0;
            const auto reconstructed = static_cast<std::uint8_t>((nal & 0xe0) | (fu & 31));
            require(!(fu & 0x20) && !(first && last) && single_nal(reconstructed));
            if (first) {
                require(!fragmented_);
                fragment_header_ = reconstructed;
                append(prefix);
                append(std::span<const std::uint8_t>(&fragment_header_, 1));
                fragmented_ = true;
            } else {
                require(fragmented_ && fragment_header_ == reconstructed);
            }
            append(payload.subspan(2));
            if (last) fragmented_ = false;
        }
        if (!(packet[1] & 0x80)) return false;
        require(!fragmented_ && !au_.empty());
        completed_annexb.swap(au_);
        active_ = false;
        return true;
    } catch (...) {
        reset();
        throw;
    }
}
}  // namespace rt
