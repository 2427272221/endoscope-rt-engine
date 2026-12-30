#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rt {

// Views exclude Annex-B start codes (three or four bytes) and byte-stream
// trailing_zero_8bits. Malformed framing/NAL headers throw invalid_argument.
std::vector<std::span<const std::uint8_t>> split_h264_annexb(
    std::span<const std::uint8_t> bytes);
std::vector<std::span<const std::uint8_t>> split_h264_avcc(
    std::span<const std::uint8_t> bytes, unsigned length_size = 4);

// RFC 6381 from one SPS NAL, excluding the Annex-B start code.
std::string avc_codec_string_from_sps(std::span<const std::uint8_t> sps);

// Encoder-local parameter cache; reset whenever the encoder is reopened.
class H264ParameterSets {
public:
    void prepare(std::vector<std::uint8_t>& annexb);
    const std::string& codec() const noexcept { return codec_; }
private:
    std::vector<std::uint8_t> sps_, pps_;
    std::string codec_;
};

class H264SeiCodec {
public:
    inline static constexpr std::array<std::uint8_t, 16> uuid{
        'E', 'N', 'S', 'C', '-', 'R', 'T', '-', 'A', 'V', '2', '-', 'S', 'E', 'I', '0'};

    // One Annex-B user_data_unregistered SEI NAL, including UUID, RBSP trailing
    // bits and emulation-prevention bytes. JSON bytes are preserved verbatim.
    static std::vector<std::uint8_t> encode(std::string_view metadata_json);
    // Only our UUID is returned, in bitstream order. Malformed SEI RBSP, EPB,
    // sizes or framing throw invalid_argument; foreign UUIDs are ignored.
    static std::vector<std::string> extract_sei_from_annexb(
        std::span<const std::uint8_t> bytes);
    static std::vector<std::string> extract_sei_from_avcc(
        std::span<const std::uint8_t> bytes, unsigned length_size = 4);
};

std::vector<std::string> extract_sei_from_annexb(std::span<const std::uint8_t> bytes);

}  // namespace rt
