#include "rtp_fec.hpp"
#include "rtp_udp_streamer.hpp"
#include "srtp_cipher.hpp"

#include <algorithm>
#include <stdexcept>

namespace rt {
namespace {
using Bytes = std::vector<std::uint8_t>;
using Packet = std::span<const std::uint8_t>;

std::uint16_t read16(Packet p, std::size_t i) {
    return static_cast<std::uint16_t>((p[i] << 8) | p[i + 1]);
}
std::uint32_t read32(Packet p, std::size_t i) {
    return (std::uint32_t(read16(p, i)) << 16) | read16(p, i + 2);
}
void put16(Bytes& p, std::size_t i, std::uint16_t v) {
    p[i] = static_cast<std::uint8_t>(v >> 8);
    p[i + 1] = static_cast<std::uint8_t>(v);
}
void put32(Bytes& p, std::size_t i, std::uint32_t v) {
    put16(p, i, static_cast<std::uint16_t>(v >> 16));
    put16(p, i + 2, static_cast<std::uint16_t>(v));
}
std::uint16_t distance(std::uint16_t next, std::uint16_t base) {
    return static_cast<std::uint16_t>(next - base);
}
std::uint8_t mask_byte(int remaining) {
    return static_cast<std::uint8_t>(0xffu << (8 - std::clamp(remaining, 0, 8)));
}
void combine(Bytes& parity, std::size_t header, Packet media) {
    parity[13] ^= media[1];  // M/PT recovery
    put32(parity, 16, read32(parity, 16) ^ read32(media, 4));
    put16(parity, 20, static_cast<std::uint16_t>(read16(parity, 20) ^ (media.size() - 12)));
    const auto payload = media.subspan(12);
    auto* dst = parity.data() + header;
    for (std::size_t i = 0; i < payload.size(); ++i) dst[i] ^= payload[i];
}
}  // namespace

std::size_t RtpFec::overhead(int group) {
    if (group < 2 || group > 32) throw std::invalid_argument("FEC group must be 2..32");
    return group <= 16 ? 14 : 18;  // 10-byte recovery header + length + 16/48-bit mask
}

RtpFec::RtpFec(int group) : group_(group), header_(12 + overhead(group)) {}

Bytes* RtpFec::add(Packet media) {
    if (media.size() <= 12 || media.size() - 12 > 65507 - header_ ||
        media[0] != 0x80 || (media[1] & 127) != 96)
        throw std::invalid_argument("invalid RTP video for FEC");
    const auto seq = read16(media, 2);
    const auto ssrc = repair_ssrc(read32(media, 8));
    if (count_ && (distance(seq, read16(parity_, 14)) != count_ || read32(parity_, 8) != ssrc))
        count_ = 0;  // No mask may straddle an upstream gap or stream change.
    if (!count_) {
        parity_.assign(header_ + media.size() - 12, 0);
        parity_[0] = 0x80;
        parity_[1] = payload_type;
        put16(parity_, 2, sequence_);
        put32(parity_, 8, ssrc);
        parity_[12] = group_ > 16 ? 0x40 : 0;
        put16(parity_, 14, seq);
        for (std::size_t i = 24; i < header_; ++i)
            parity_[i] = mask_byte(group_ - static_cast<int>(i - 24) * 8);
    } else if (parity_.size() < header_ + media.size() - 12) {
        parity_.resize(header_ + media.size() - 12);
    }
    combine(parity_, header_, media);
    if (++count_ != group_) return nullptr;
    put32(parity_, 4, read32(media, 4));
    put16(parity_, 22, static_cast<std::uint16_t>(parity_.size() - header_));
    count_ = 0;
    ++sequence_;
    return &parity_;
}

RtpFecReceiver::RtpFecReceiver(int group, std::uint32_t media_ssrc, SrtpCipher* cipher)
    : group_(group), header_(12 + RtpFec::overhead(group)), ssrc_(media_ssrc), cipher_(cipher) {}

void RtpFecReceiver::advance(std::uint16_t sequence) {
    if (!started_) {
        highest_ = sequence;
        started_ = true;
        return;
    }
    const auto delta = distance(sequence, highest_);
    if (delta >= 0x8000) return;
    // Expire skipped slots as well as received ones so data from a previous
    // cycle cannot reappear as valid after a 16-bit sequence rollover.
    for (std::size_t i = 1; i <= delta && i <= history_.size(); ++i)
        history_[(highest_ + i) % history_.size()].clear();
    highest_ = sequence;
    if (!pending_.empty() && distance(highest_, read16(pending_, 14)) >= history_.size())
        pending_.clear();
}

RtpFecReceiver::Result RtpFecReceiver::receive(Bytes& packet) {
    if (packet.size() <= 12 || packet.size() > 65507 || packet[0] != 0x80) return {};
    const bool repair = packet[1] == RtpFec::payload_type;
    if ((!repair && (packet[1] & 127) != 96) ||
        read32(packet, 8) != (repair ? RtpFec::repair_ssrc(ssrc_) : ssrc_)) return {};
    if (cipher_ && !cipher_->unprotect_rtp(packet)) return {};
    if (repair) {
        if (packet.size() <= header_ || read16(packet, 22) != packet.size() - header_ ||
            packet[12] != (group_ > 16 ? 0x40 : 0)) return {};
        for (std::size_t i = 24; i < header_; ++i)
            if (packet[i] != mask_byte(group_ - static_cast<int>(i - 24) * 8)) return {};
        const auto base = read16(packet, 14);
        advance(static_cast<std::uint16_t>(base + group_ - 1));
        if (distance(highest_, base) >= history_.size()) return {};
        pending_.clear();
        return {true, {}, recover(packet)};
    }
    if (packet.size() <= 12) return {};
    const auto seq = read16(packet, 2);
    advance(seq);
    auto& slot = history_[seq % history_.size()];
    if (distance(highest_, seq) >= history_.size() || !slot.empty()) return {};
    slot = packet;
    Result result{true, packet, {}};
    if (!pending_.empty() && distance(seq, read16(pending_, 14)) < group_)
        result.recovered = recover(pending_);
    return result;
}

Packet RtpFecReceiver::recover(Bytes& parity) {
    const auto base = read16(parity, 14);
    int missing = -1;
    for (int i = 0; i < group_; ++i) {
        const auto& slot = history_[(base + i) % history_.size()];
        if (slot.empty()) {
            if (missing >= 0) {
                if (&parity != &pending_) pending_ = parity;
                return {};
            }
            missing = i;
        } else if (slot.size() - 12 > parity.size() - header_) {
            pending_.clear();
            return {};
        }
    }
    if (missing < 0) return {};
    for (int i = 0; i < group_; ++i)
        if (i != missing) combine(parity, header_, history_[(base + i) % history_.size()]);
    const auto length = read16(parity, 20);
    if (!length || length > parity.size() - header_ || (parity[13] & 127) != 96) {
        pending_.clear();
        return {};
    }
    const auto seq = static_cast<std::uint16_t>(base + missing);
    auto& output = history_[seq % history_.size()];
    output.resize(12 + length);
    output[0] = 0x80;
    output[1] = parity[13];
    put16(output, 2, seq);
    put32(output, 4, read32(parity, 16));
    put32(output, 8, ssrc_);
    std::copy_n(parity.data() + header_, length, output.data() + 12);
    pending_.clear();
    ++recovered_;
    return output;
}

Bytes RtpFecReceiver::pending_nack(std::uint32_t receiver_ssrc) const {
    if (!cipher_ || pending_.empty()) return {};
    const auto base = read16(pending_, 14);
    std::uint32_t missing = 0;
    for (int i = 0; i < group_; ++i)
        if (history_[(base + i) % history_.size()].empty()) missing |= 1u << i;
    // Keep one hole for parity, including when the sequence crosses 65535.
    missing &= missing - 1;
    if (!missing) return {};
    Bytes request(12);
    request[0] = 0x81;
    request[1] = 205;
    put32(request, 4, receiver_ssrc);
    put32(request, 8, ssrc_);
    for (int i = 0; i < group_; ++i) {
        if (!(missing & (1u << i))) continue;
        const auto offset = request.size();
        request.resize(offset + 4);
        put16(request, offset, static_cast<std::uint16_t>(base + i));
        put16(request, offset + 2, static_cast<std::uint16_t>((missing >> i) >> 1));
        i += 16;
    }
    put16(request, 2, static_cast<std::uint16_t>(request.size() / 4 - 1));
    if (!cipher_->protect_rtcp(request)) throw std::runtime_error("SRTCP rejected FEC NACK");
    return request;
}

Bytes RtpFecReceiver::receiver_report(const RtcpReceiverReport& report) {
    if (report.report_ssrc != ssrc_ || !(report.fraction_lost >= 0 && report.fraction_lost <= 1) ||
        report.cumulative_lost < -8388608 || report.cumulative_lost > 8388607)
        throw std::invalid_argument("invalid FEC receiver report");
    Bytes result(56);
    result[0] = 0x81;
    result[1] = 201;
    result[3] = 7;
    put32(result, 4, report.receiver_ssrc);
    put32(result, 8, ssrc_);
    put32(result, 12, static_cast<std::uint32_t>(report.cumulative_lost) & 0xffffff);
    result[12] = static_cast<std::uint8_t>(std::min(255.0, report.fraction_lost * 256));
    put32(result, 16, report.extended_sequence);
    put32(result, 20, report.jitter);
    put32(result, 24, report.last_sr);
    put32(result, 28, report.delay_since_last_sr);
    result[32] = 0x80;
    result[33] = 204;
    result[35] = 5;
    put32(result, 36, report.receiver_ssrc);
    put32(result, 40, 0x46454331);  // FEC1
    put32(result, 44, ssrc_);
    put32(result, 48, static_cast<std::uint32_t>(recovered_ >> 32));
    put32(result, 52, static_cast<std::uint32_t>(recovered_));
    if (cipher_ && !cipher_->protect_rtcp(result))
        throw std::runtime_error("SRTCP rejected outgoing FEC receiver report");
    return result;
}
}  // namespace rt
