#include "h264_sei_codec.hpp"

#include <algorithm>
#include <limits>
#include <format>
#include <stdexcept>

namespace rt {
namespace {

[[noreturn]] void malformed(const char* message) {
    throw std::invalid_argument(message);
}

void validate_nal(std::span<const std::uint8_t> nal) {
    if (nal.empty() || (nal[0] & 0x80) || !(nal[0] & 0x1f) || (nal[0] & 0x1f) > 23) {
        malformed("invalid H.264 NAL header");
    }
}

struct StartCode { std::size_t offset; std::size_t size; };
StartCode find_start(std::span<const std::uint8_t> bytes, std::size_t from) {
    for (auto i = from; i < bytes.size() && bytes.size() - i >= 3; ++i) {
        if (bytes[i] || bytes[i + 1]) continue;
        if (bytes[i + 2] == 1) return {i, 3};
        if (bytes[i + 2] == 0 && bytes.size() - i >= 4 && bytes[i + 3] == 1) {
            return {i, 4};
        }
    }
    return {bytes.size(), 0};
}

std::vector<std::uint8_t> unescape(std::span<const std::uint8_t> nal) {
    std::vector<std::uint8_t> rbsp;
    rbsp.reserve(nal.size() - 1);
    unsigned zeros = 0;
    for (std::size_t i = 1; i < nal.size(); ++i) {
        const auto byte = nal[i];
        if (zeros >= 2) {
            if (byte == 3) {
                if (i + 1 == nal.size() || nal[i + 1] > 3) {
                    malformed("invalid H.264 emulation-prevention byte");
                }
                zeros = 0;
                continue;
            }
            if (byte <= 2) malformed("unescaped H.264 start-code emulation");
        }
        rbsp.push_back(byte);
        zeros = byte == 0 ? zeros + 1 : 0;
    }
    return rbsp;
}

std::size_t read_extended(std::span<const std::uint8_t> rbsp, std::size_t& offset) {
    std::size_t value = 0;
    while (offset < rbsp.size()) {
        const auto byte = rbsp[offset++];
        if (value > std::numeric_limits<std::size_t>::max() - byte) {
            malformed("overflowing H.264 SEI field");
        }
        value += byte;
        if (byte != 255) return value;
    }
    malformed("truncated H.264 SEI field");
}

std::vector<std::string> extract(
    const std::vector<std::span<const std::uint8_t>>& nals) {
    std::vector<std::string> messages;
    for (const auto nal : nals) {
        if ((nal[0] & 0x1f) != 6) continue;
        if (nal[0] != 6) malformed("SEI NAL must have nal_ref_idc zero");
        const auto storage = unescape(nal);
        const std::span<const std::uint8_t> rbsp(storage);
        std::size_t offset = 0;
        while (true) {
            if (offset == rbsp.size()) malformed("missing H.264 SEI trailing bits");
            if (rbsp.size() - offset == 1 && rbsp[offset] == 0x80) break;
            const auto type = read_extended(rbsp, offset);
            const auto length = read_extended(rbsp, offset);
            if (length > rbsp.size() - offset) malformed("truncated H.264 SEI payload");
            if (type == 5) {
                if (length < H264SeiCodec::uuid.size()) {
                    malformed("truncated unregistered SEI UUID");
                }
                if (std::equal(H264SeiCodec::uuid.begin(), H264SeiCodec::uuid.end(),
                               rbsp.begin() + offset)) {
                    const auto start = offset + H264SeiCodec::uuid.size();
                    messages.emplace_back(reinterpret_cast<const char*>(rbsp.data() + start),
                                          length - H264SeiCodec::uuid.size());
                }
            }
            offset += length;
        }
    }
    return messages;
}

}  // namespace

std::vector<std::span<const std::uint8_t>> split_h264_annexb(
    std::span<const std::uint8_t> bytes) {
    std::vector<std::span<const std::uint8_t>> nals;
    if (bytes.empty()) return nals;
    auto start = find_start(bytes, 0);
    if (!start.size || std::any_of(bytes.begin(), bytes.begin() + start.offset,
                                  [](auto byte) { return byte != 0; })) {
        malformed("missing H.264 Annex-B start code");
    }
    while (true) {
        const auto begin = start.offset + start.size;
        const auto next = find_start(bytes, begin);
        auto end = next.offset;
        // Byte-stream trailing zeros are not part of nal_unit(). RBSP itself
        // ends in a nonzero trailing-bits byte, so no payload bytes are lost.
        while (end > begin && bytes[end - 1] == 0) --end;
        const auto nal = bytes.subspan(begin, end - begin);
        validate_nal(nal);
        nals.push_back(nal);
        if (!next.size) break;
        start = next;
    }
    return nals;
}

std::vector<std::span<const std::uint8_t>> split_h264_avcc(
    std::span<const std::uint8_t> bytes, unsigned length_size) {
    if (length_size < 1 || length_size > 4) malformed("invalid AVC NAL length size");
    std::vector<std::span<const std::uint8_t>> nals;
    std::size_t offset = 0;
    while (offset < bytes.size()) {
        if (bytes.size() - offset < length_size) malformed("truncated AVC NAL length");
        std::uint32_t length = 0;
        for (unsigned i = 0; i < length_size; ++i) length = (length << 8) | bytes[offset++];
        if (!length || length > bytes.size() - offset) malformed("truncated AVC NAL payload");
        const auto nal = bytes.subspan(offset, length);
        validate_nal(nal);
        nals.push_back(nal);
        offset += length;
    }
    return nals;
}

std::string avc_codec_string_from_sps(std::span<const std::uint8_t> sps) {
    validate_nal(sps);
    if ((sps[0] & 31) != 7 || sps.size() < 4 || (sps[2] & 3))
        malformed("invalid or truncated H.264 SPS profile/constraints/level");
    return std::format("avc1.{:02x}{:02x}{:02x}", sps[1], sps[2], sps[3]);
}

void H264ParameterSets::prepare(std::vector<std::uint8_t>& annexb) {
    const auto nals = split_h264_annexb(annexb);
    // A later truncated SPS must not leave a rejected AU's parameter sets cached.
    std::span<const std::uint8_t> sps, pps;
    std::string codec;
    bool idr = false;
    for (const auto nal : nals) {
        const auto type = nal[0] & 31;
        if (type == 7) {
            codec = avc_codec_string_from_sps(nal);
            sps = nal;
        } else if (type == 8) pps = nal;
        else if (type == 5) idr = true;
    }
    if (idr && ((sps.empty() && sps_.empty()) || (pps.empty() && pps_.empty())))
        malformed("IDR requires SPS and PPS");
    if (!sps.empty()) {
        sps_.assign(sps.begin(), sps.end());
        codec_.swap(codec);
    }
    if (!pps.empty()) pps_.assign(pps.begin(), pps.end());
    if (!idr) return;
    if (nals.size() >= 2 && (nals[0][0] & 31) == 7 && (nals[1][0] & 31) == 8) return;
    std::vector<std::uint8_t> complete;
    complete.reserve(annexb.size() + sps_.size() + pps_.size() + 8);
    const auto append = [&](std::span<const std::uint8_t> nal) {
        complete.insert(complete.end(), {0, 0, 0, 1});
        complete.insert(complete.end(), nal.begin(), nal.end());
    };
    append(sps_);
    append(pps_);
    for (const auto nal : nals) {
        const auto type = nal[0] & 31;
        if (type != 7 && type != 8 && type != 9) append(nal);
    }
    annexb.swap(complete);
}

std::vector<std::uint8_t> H264SeiCodec::encode(std::string_view metadata_json) {
    if (metadata_json.size() > std::numeric_limits<std::size_t>::max() - uuid.size()) {
        throw std::length_error("H.264 SEI payload too large");
    }
    std::vector<std::uint8_t> result{0, 0, 0, 1, 6};
    const auto payload_size = metadata_json.size() + uuid.size();
    if (payload_size > result.max_size() - 8 - payload_size / 255) {
        throw std::length_error("H.264 SEI payload too large");
    }
    // Reserve the exact unescaped size; ordinary JSON needs no EPB growth.
    result.reserve(payload_size + 8 + payload_size / 255);
    unsigned zeros = 0;
    const auto append = [&](std::uint8_t byte) {
        if (zeros >= 2 && byte <= 3) {
            result.push_back(3);
            zeros = 0;
        }
        result.push_back(byte);
        zeros = byte == 0 ? zeros + 1 : 0;
    };
    append(5);
    auto size = payload_size;
    while (size >= 255) {
        append(255);
        size -= 255;
    }
    append(static_cast<std::uint8_t>(size));
    for (auto byte : uuid) append(byte);
    for (unsigned char byte : metadata_json) append(byte);
    append(0x80);
    return result;
}

std::vector<std::string> H264SeiCodec::extract_sei_from_annexb(
    std::span<const std::uint8_t> bytes) {
    return extract(split_h264_annexb(bytes));
}
std::vector<std::string> H264SeiCodec::extract_sei_from_avcc(
    std::span<const std::uint8_t> bytes, unsigned length_size) {
    return extract(split_h264_avcc(bytes, length_size));
}
std::vector<std::string> extract_sei_from_annexb(std::span<const std::uint8_t> bytes) {
    return H264SeiCodec::extract_sei_from_annexb(bytes);
}

}  // namespace rt
