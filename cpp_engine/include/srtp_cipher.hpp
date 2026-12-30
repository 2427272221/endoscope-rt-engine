#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rt {

// AES_CM_128_HMAC_SHA1_80, RFC 3711, kdr=0, no MKI. Key text is either
// 60 hexadecimal digits or 40 canonical base64 characters, optionally inline:.
// The returned key material is sensitive; never put it in logs or diagnostics.
using SrtpMasterKey = std::array<std::uint8_t, 30>;
struct SrtpSessionKeys {
    std::array<std::uint8_t, 16> encryption{};
    std::array<std::uint8_t, 20> authentication{};
    std::array<std::uint8_t, 14> salt{};
};
SrtpMasterKey parse_srtp_master_key(std::string_view text);
SrtpSessionKeys derive_srtp_session_keys(const SrtpMasterKey& master);
// RFC 3711 SRTCP labels 0x03/0x04/0x05, independent of SRTP keys.
SrtpSessionKeys derive_srtcp_session_keys(const SrtpMasterKey& master);

// Serialized caller only. Native Windows CNG backend; secure configuration
// fails explicitly on other platforms. RTP sending and receiving maintain
// separate 64-packet replay windows per SSRC. Invalid packets return false unchanged,
// including context state; provider/allocator failures throw. A sender must
// retain the protected datagram for retransmission, never protect it again.
class SrtpCipher {
public:
    explicit SrtpCipher(std::string_view master_key);
    ~SrtpCipher();
    SrtpCipher(const SrtpCipher&) = delete;
    SrtpCipher& operator=(const SrtpCipher&) = delete;

    bool protect_rtp(std::vector<std::uint8_t>& packet);
    bool unprotect_rtp(std::vector<std::uint8_t>& packet);
    // Compound or reduced-size RTCP. The first eight bytes remain clear;
    // encryption covers the remainder. The authenticated E/index trailer and
    // 80-bit tag add 14 bytes. A 31-bit sender index never wraps: exhaustion
    // returns false and requires a fresh SSRC/key. This application's SRTCP
    // profile requires E=1 and a strictly increasing authenticated receive index
    // per SSRC, separate from RTP/opposite-direction state. Invalid input stays unchanged.
    bool protect_rtcp(std::vector<std::uint8_t>& packet);
    bool unprotect_rtcp(std::vector<std::uint8_t>& packet);
    // Release an ended stream. The caller must never reuse this SSRC with the
    // same key: retirement intentionally discards its packet/replay history.
    void retire_ssrc(std::uint32_t ssrc) noexcept;
    // Sensitive SDP key parameter, intentionally returned only on explicit use.
    std::string inline_key() const;
    std::uint64_t auth_failures() const noexcept;
    // All rejected SRTCP ingress packets, including replay/old index/E=0.
    std::uint64_t srtcp_auth_failures() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rt
