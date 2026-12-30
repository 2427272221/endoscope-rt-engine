#include "srtp_cipher.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_map>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#endif

namespace rt {
namespace {
void erase_bytes(void* data, std::size_t size) noexcept {
#ifdef _WIN32
    SecureZeroMemory(data, size);
#else
    auto* bytes = static_cast<volatile std::uint8_t*>(data);
    while (size--) *bytes++ = 0;
#endif
}
template<class T> struct EraseOnExit {
    T& value;
    ~EraseOnExit() { erase_bytes(&value, sizeof(value)); }
};
int hex_digit(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}
constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
std::string encode_key(const SrtpMasterKey& master) {
    std::string result;
    result.reserve(40);
    for (std::size_t i = 0; i < master.size(); i += 3) {
        const auto value = (std::uint32_t(master[i]) << 16) |
            (std::uint32_t(master[i + 1]) << 8) | master[i + 2];
        result.push_back(alphabet[(value >> 18) & 63]);
        result.push_back(alphabet[(value >> 12) & 63]);
        result.push_back(alphabet[(value >> 6) & 63]);
        result.push_back(alphabet[value & 63]);
    }
    return result;
}
struct MasterKeyStorage : SrtpMasterKey {
    explicit MasterKeyStorage(std::string_view text) : SrtpMasterKey(parse_srtp_master_key(text)) {}
    ~MasterKeyStorage() { erase_bytes(data(), size()); }
};
struct SessionKeyStorage : SrtpSessionKeys {
    explicit SessionKeyStorage(const SrtpMasterKey& master, bool control = false)
        : SrtpSessionKeys(control ? derive_srtcp_session_keys(master) : derive_srtp_session_keys(master)) {}
    ~SessionKeyStorage() { erase_bytes(this, sizeof(*this)); }
};

#ifdef _WIN32
void check(NTSTATUS status) {
    if (status < 0) throw std::runtime_error("SRTP native cryptographic provider failed");
}
struct Algorithm {
    BCRYPT_ALG_HANDLE handle = nullptr;
    explicit Algorithm(LPCWSTR name, ULONG flags = 0) {
        check(BCryptOpenAlgorithmProvider(&handle, name, nullptr, flags));
    }
    ~Algorithm() { if (handle) BCryptCloseAlgorithmProvider(handle, 0); }
    Algorithm(const Algorithm&) = delete;
    Algorithm& operator=(const Algorithm&) = delete;
};
ULONG object_length(BCRYPT_ALG_HANDLE algorithm) {
    ULONG length = 0, received = 0;
    check(BCryptGetProperty(algorithm, BCRYPT_OBJECT_LENGTH,
        reinterpret_cast<PUCHAR>(&length), sizeof(length), &received, 0));
    return length;
}
struct Aes {
    Algorithm algorithm{BCRYPT_AES_ALGORITHM};
    BCRYPT_KEY_HANDLE key = nullptr;
    std::vector<std::uint8_t> object;
    explicit Aes(std::span<const std::uint8_t, 16> secret) {
        check(BCryptSetProperty(algorithm.handle, BCRYPT_CHAINING_MODE,
            reinterpret_cast<PUCHAR>(const_cast<wchar_t*>(BCRYPT_CHAIN_MODE_ECB)),
            sizeof(BCRYPT_CHAIN_MODE_ECB), 0));
        object.resize(object_length(algorithm.handle));
        const auto status = BCryptGenerateSymmetricKey(algorithm.handle, &key,
            object.data(), static_cast<ULONG>(object.size()), const_cast<PUCHAR>(secret.data()), 16, 0);
        if (status < 0) {
            erase_bytes(object.data(), object.size());
            check(status);
        }
    }
    ~Aes() {
        if (key) BCryptDestroyKey(key);
        erase_bytes(object.data(), object.size());
    }
    void encrypt(std::span<std::uint8_t> blocks) {
        ULONG written = 0;
        check(BCryptEncrypt(key, blocks.data(), static_cast<ULONG>(blocks.size()), nullptr,
            nullptr, 0, blocks.data(), static_cast<ULONG>(blocks.size()), &written, 0));
        if (written != blocks.size()) throw std::runtime_error("SRTP native AES output length invalid");
    }
};
struct Hmac {
    Algorithm algorithm{BCRYPT_SHA1_ALGORITHM, BCRYPT_ALG_HANDLE_HMAC_FLAG};
    BCRYPT_HASH_HANDLE hash = nullptr;
    std::vector<std::uint8_t> object;
    explicit Hmac(std::span<const std::uint8_t, 20> secret) {
        object.resize(object_length(algorithm.handle));
        const auto status = BCryptCreateHash(algorithm.handle, &hash, object.data(),
            static_cast<ULONG>(object.size()), const_cast<PUCHAR>(secret.data()), 20,
            BCRYPT_HASH_REUSABLE_FLAG);
        if (status < 0) {
            erase_bytes(object.data(), object.size());
            check(status);
        }
    }
    ~Hmac() {
        if (hash) BCryptDestroyHash(hash);
        erase_bytes(object.data(), object.size());
    }
    std::array<std::uint8_t, 20> sign(std::span<const std::uint8_t> bytes,
                                      std::optional<std::uint32_t> roc = std::nullopt) {
        check(BCryptHashData(hash, const_cast<PUCHAR>(bytes.data()), static_cast<ULONG>(bytes.size()), 0));
        if (roc) {
            std::array<std::uint8_t, 4> suffix{static_cast<std::uint8_t>(*roc >> 24),
                static_cast<std::uint8_t>(*roc >> 16), static_cast<std::uint8_t>(*roc >> 8),
                static_cast<std::uint8_t>(*roc)};
            check(BCryptHashData(hash, suffix.data(), static_cast<ULONG>(suffix.size()), 0));
        }
        std::array<std::uint8_t, 20> result{};
        check(BCryptFinishHash(hash, result.data(), static_cast<ULONG>(result.size()), 0));
        return result;
    }
};
void derive(Aes& aes, const SrtpMasterKey& master, std::uint8_t label,
            std::span<std::uint8_t> output) {
    // RFC 3711 4.3.3: (master_salt XOR (label || r)) * 2^16, r=0.
    std::array<std::uint8_t, 32> blocks{};
    EraseOnExit guard{blocks};
    std::copy_n(master.begin() + 16, 14, blocks.begin());
    blocks[7] ^= label;
    std::copy_n(blocks.begin(), 16, blocks.begin() + 16);
    blocks[31] = 1;
    aes.encrypt(blocks);
    std::copy_n(blocks.begin(), output.size(), output.begin());
}
std::uint16_t be16(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>((unsigned(p[0]) << 8) | p[1]);
}
std::uint32_t be32(const std::uint8_t* p) noexcept {
    return (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) |
        (std::uint32_t(p[2]) << 8) | p[3];
}
std::optional<std::size_t> header_size(std::span<const std::uint8_t> packet) noexcept {
    if (packet.size() < 12 || packet.size() > 65525 || (packet[0] >> 6) != 2) return std::nullopt;
    std::size_t offset = 12 + (packet[0] & 15) * 4;
    if (offset > packet.size()) return std::nullopt;
    if (packet[0] & 0x10) {
        if (packet.size() - offset < 4) return std::nullopt;
        const auto extension = std::size_t(be16(packet.data() + offset + 2)) * 4;
        offset += 4;
        if (extension > packet.size() - offset) return std::nullopt;
        offset += extension;
    }
    return offset;
}
bool valid_padding(std::span<const std::uint8_t> packet, std::size_t header) noexcept {
    return !(packet[0] & 0x20) || (packet.size() > header && packet.back() != 0 &&
        packet.back() <= packet.size() - header);
}
// Validate compound framing before sending and after authenticated decryption.
// Semantic report/feedback validation remains with the consuming RTCP parser.
bool valid_rtcp(std::span<const std::uint8_t> packet) noexcept {
    if (packet.size() < 8 || packet.size() > 65521 || packet.size() % 4) return false;
    for (std::size_t offset = 0; offset < packet.size();) {
        if (packet.size() - offset < 4) return false;
        const auto* bytes = packet.data() + offset;
        const auto size = (std::size_t(be16(bytes + 2)) + 1) * 4;
        if ((bytes[0] >> 6) != 2 || bytes[1] < 192 || bytes[1] > 223 ||
            size > packet.size() - offset || (offset == 0 && size < 8)) return false;
        if (bytes[0] & 0x20) {
            const auto padding = bytes[size - 1];
            if (offset + size != packet.size() || !padding || padding > size - 4) return false;
        }
        offset += size;
    }
    return true;
}
struct StreamState {
    std::uint64_t highest = 0, seen = 0;
    bool initialized = false;
    std::optional<std::uint64_t> estimate(std::uint16_t sequence) const noexcept {
        if (!initialized) return sequence;
        auto roc = highest >> 16;
        const auto last = static_cast<std::uint16_t>(highest);
        if (last < 0x8000) {
            if (int(sequence) - int(last) > 0x8000) {
                if (roc == 0) return std::nullopt;
                --roc;
            }
        } else if (int(last) - int(sequence) > 0x8000) {
            if (roc == std::numeric_limits<std::uint32_t>::max()) return std::nullopt;
            ++roc;
        }
        const auto index = (roc << 16) | sequence;
        if (index <= highest) {
            const auto delta = highest - index;
            if (delta >= 64 || (seen & (std::uint64_t(1) << delta))) return std::nullopt;
        }
        return index;
    }
    void commit(std::uint64_t index) noexcept {
        if (!initialized) { highest = index; seen = 1; initialized = true; }
        else if (index > highest) {
            const auto delta = index - highest;
            seen = delta >= 64 ? 1 : (seen << delta) | 1;
            highest = index;
        } else seen |= std::uint64_t(1) << (highest - index);
    }
};
#endif
}  // namespace

SrtpMasterKey parse_srtp_master_key(std::string_view text) {
    if (text.starts_with("inline:")) text.remove_prefix(7);
    SrtpMasterKey result{};
    if (text.size() == 60) {
        for (std::size_t i = 0; i < result.size(); ++i) {
            const auto hi = hex_digit(text[2 * i]), lo = hex_digit(text[2 * i + 1]);
            if (hi < 0 || lo < 0) {
                erase_bytes(result.data(), result.size());
                throw std::invalid_argument("SRTP requires a 30-byte hex or base64 master key and salt");
            }
            result[i] = static_cast<std::uint8_t>((hi << 4) | lo);
        }
    } else if (text.size() == 40) {
        for (std::size_t i = 0, out = 0; i < text.size(); i += 4) {
            std::uint32_t value = 0;
            for (unsigned j = 0; j < 4; ++j) {
                const auto digit = alphabet.find(text[i + j]);
                if (digit == std::string_view::npos) {
                    erase_bytes(result.data(), result.size());
                    throw std::invalid_argument("SRTP requires a 30-byte hex or base64 master key and salt");
                }
                value = (value << 6) | static_cast<std::uint32_t>(digit);
            }
            result[out++] = static_cast<std::uint8_t>(value >> 16);
            result[out++] = static_cast<std::uint8_t>(value >> 8);
            result[out++] = static_cast<std::uint8_t>(value);
        }
    } else throw std::invalid_argument("SRTP requires a 30-byte hex or base64 master key and salt");
    return result;
}

SrtpSessionKeys derive_srtp_session_keys(const SrtpMasterKey& master) {
#ifdef _WIN32
    Aes aes{std::span<const std::uint8_t, 16>(master.data(), 16)};
    SrtpSessionKeys result;
    derive(aes, master, 0, result.encryption);
    derive(aes, master, 1, result.authentication);
    derive(aes, master, 2, result.salt);
    return result;
#else
    (void)master;
    throw std::runtime_error("SRTP requires Windows native CNG");
#endif
}

SrtpSessionKeys derive_srtcp_session_keys(const SrtpMasterKey& master) {
#ifdef _WIN32
    Aes aes{std::span<const std::uint8_t, 16>(master.data(), 16)};
    SrtpSessionKeys result;
    derive(aes, master, 3, result.encryption);
    derive(aes, master, 4, result.authentication);
    derive(aes, master, 5, result.salt);
    return result;
#else
    (void)master;
    throw std::runtime_error("SRTCP requires Windows native CNG");
#endif
}

struct SrtpCipher::Impl {
    MasterKeyStorage master;
    std::uint64_t auth_failures = 0, srtcp_auth_failures = 0;
#ifdef _WIN32
    SessionKeyStorage keys, rtcp_keys;
    Aes aes, rtcp_aes;
    Hmac hmac, rtcp_hmac;
    std::unordered_map<std::uint32_t, StreamState> senders, receivers;
    std::unordered_map<std::uint32_t, std::uint32_t> rtcp_senders, rtcp_receivers;
    explicit Impl(std::string_view text)
        : master(text), keys(master), rtcp_keys(master, true), aes(keys.encryption),
          rtcp_aes(rtcp_keys.encryption), hmac(keys.authentication), rtcp_hmac(rtcp_keys.authentication) {}
    void crypt(std::span<std::uint8_t> payload, std::uint32_t ssrc, std::uint64_t index,
               bool control = false) {
        std::array<std::uint8_t, 16> iv{};
        EraseOnExit iv_guard{iv};
        const auto& salt = control ? rtcp_keys.salt : keys.salt;
        std::copy(salt.begin(), salt.end(), iv.begin());
        // RFC 3711 4.1.1: salt*2^16 XOR SSRC*2^64 XOR index*2^16.
        for (unsigned i = 0; i < 4; ++i) iv[7 - i] ^= static_cast<std::uint8_t>(ssrc >> (i * 8));
        for (unsigned i = 0; i < 6; ++i) iv[13 - i] ^= static_cast<std::uint8_t>(index >> (i * 8));
        std::array<std::uint8_t, 1024> blocks{};
        EraseOnExit blocks_guard{blocks};
        std::uint16_t counter = 0;
        while (!payload.empty()) {
            const auto count = std::min(payload.size(), blocks.size());
            const auto padded = (count + 15) & ~std::size_t(15);
            for (std::size_t offset = 0; offset < padded; offset += 16, ++counter) {
                std::copy(iv.begin(), iv.end(), blocks.begin() + offset);
                blocks[offset + 14] = static_cast<std::uint8_t>(counter >> 8);
                blocks[offset + 15] = static_cast<std::uint8_t>(counter);
            }
            (control ? rtcp_aes : aes).encrypt({blocks.data(), padded});
            for (std::size_t i = 0; i < count; ++i) payload[i] ^= blocks[i];
            payload = payload.subspan(count);
        }
    }
#else
    explicit Impl(std::string_view text) : master(text) {
        throw std::runtime_error("SRTP requires Windows native CNG");
    }
#endif
};
SrtpCipher::SrtpCipher(std::string_view master_key) : impl_(std::make_unique<Impl>(master_key)) {}
SrtpCipher::~SrtpCipher() = default;
std::string SrtpCipher::inline_key() const { return "inline:" + encode_key(impl_->master); }
std::uint64_t SrtpCipher::auth_failures() const noexcept { return impl_->auth_failures; }
std::uint64_t SrtpCipher::srtcp_auth_failures() const noexcept { return impl_->srtcp_auth_failures; }
void SrtpCipher::retire_ssrc(std::uint32_t ssrc) noexcept {
#ifdef _WIN32
    impl_->senders.erase(ssrc);
    impl_->receivers.erase(ssrc);
    impl_->rtcp_senders.erase(ssrc);
    impl_->rtcp_receivers.erase(ssrc);
#else
    (void)ssrc;
#endif
}

bool SrtpCipher::protect_rtp(std::vector<std::uint8_t>& packet) {
#ifdef _WIN32
    const auto header = header_size(packet);
    if (!header || !valid_padding(packet, *header)) return false;
    const auto ssrc = be32(packet.data() + 8);
    const auto found = impl_->senders.find(ssrc);
    const StreamState empty;
    const auto& state = found == impl_->senders.end() ? empty : found->second;
    const auto index = state.estimate(be16(packet.data() + 2));
    if (!index) return false;
    packet.reserve(packet.size() + 10);
    impl_->crypt(std::span(packet).subspan(*header), ssrc, *index);
    auto tag = impl_->hmac.sign(packet, static_cast<std::uint32_t>(*index >> 16));
    EraseOnExit guard{tag};
    packet.insert(packet.end(), tag.begin(), tag.begin() + 10);
    impl_->senders[ssrc].commit(*index);
    return true;
#else
    (void)packet;
    return false;
#endif
}
bool SrtpCipher::unprotect_rtp(std::vector<std::uint8_t>& packet) {
#ifdef _WIN32
    if (packet.size() < 22) return false;
    const auto content = std::span<const std::uint8_t>(packet).first(packet.size() - 10);
    const auto header = header_size(content);
    if (!header) return false;
    const auto ssrc = be32(packet.data() + 8);
    const auto found = impl_->receivers.find(ssrc);
    const StreamState empty;
    const auto& state = found == impl_->receivers.end() ? empty : found->second;
    const auto index = state.estimate(be16(packet.data() + 2));
    if (!index) return false;
    auto expected = impl_->hmac.sign(content, static_cast<std::uint32_t>(*index >> 16));
    EraseOnExit guard{expected};
    // Always visit all 80 authentication bits. No early-exit byte comparison.
    volatile std::uint8_t difference = 0;
    for (std::size_t i = 0; i < 10; ++i)
        difference = static_cast<std::uint8_t>(difference | (expected[i] ^ packet[content.size() + i]));
    if (difference) { ++impl_->auth_failures; return false; }
    std::vector<std::uint8_t> plain(content.begin(), content.end());
    impl_->crypt(std::span(plain).subspan(*header), ssrc, *index);
    if (!valid_padding(plain, *header)) {
        erase_bytes(plain.data(), plain.size());
        return false;
    }
    impl_->receivers[ssrc].commit(*index);
    packet.swap(plain);
    return true;
#else
    (void)packet;
    return false;
#endif
}

bool SrtpCipher::protect_rtcp(std::vector<std::uint8_t>& packet) {
#ifdef _WIN32
    if (!valid_rtcp(packet)) return false;
    const auto ssrc = be32(packet.data() + 4);
    auto& next_index = impl_->rtcp_senders[ssrc];
    // Keep the exhausted sentinel rather than rolling over the 31-bit index.
    if (next_index > 0x7fffffffu) return false;
    packet.reserve(packet.size() + 14);
    // Consume before provider calls so even a provider failure cannot permit a
    // retry to encrypt different plaintext under this SSRC/index nonce.
    const auto index = next_index++;
    impl_->crypt(std::span(packet).subspan(8), ssrc, index, true);
    const auto trailer = index | 0x80000000u;
    for (int shift = 24; shift >= 0; shift -= 8)
        packet.push_back(static_cast<std::uint8_t>(trailer >> shift));
    auto tag = impl_->rtcp_hmac.sign(packet);  // SRTCP has no RTP ROC suffix.
    EraseOnExit guard{tag};
    packet.insert(packet.end(), tag.begin(), tag.begin() + 10);
    return true;
#else
    (void)packet;
    return false;
#endif
}

bool SrtpCipher::unprotect_rtcp(std::vector<std::uint8_t>& packet) {
#ifdef _WIN32
    const auto reject = [this] { ++impl_->srtcp_auth_failures; return false; };
    if (packet.size() < 22 || packet.size() > 65535 || (packet.size() - 14) % 4 ||
        (packet[0] >> 6) != 2 || packet[1] < 192 || packet[1] > 223) return reject();
    const auto plain_size = packet.size() - 14;
    const auto authenticated = std::span<const std::uint8_t>(packet).first(plain_size + 4);
    auto expected = impl_->rtcp_hmac.sign(authenticated);
    EraseOnExit guard{expected};
    volatile std::uint8_t difference = 0;
    for (std::size_t i = 0; i < 10; ++i)
        difference = static_cast<std::uint8_t>(difference | (expected[i] ^ packet[authenticated.size() + i]));
    if (difference) return reject();
    const auto ssrc = be32(packet.data() + 4);
    const auto trailer = be32(packet.data() + plain_size);
    const auto index = trailer & 0x7fffffffu;
    if (!(trailer & 0x80000000u)) return reject();
    const auto found = impl_->rtcp_receivers.find(ssrc);
    if (found != impl_->rtcp_receivers.end() && index <= found->second) return reject();
    auto plain = std::span(packet).first(plain_size);
    impl_->crypt(plain.subspan(8), ssrc, index, true);
    if (!valid_rtcp(plain)) {
        impl_->crypt(plain.subspan(8), ssrc, index, true);
        return reject();
    }
    impl_->rtcp_receivers[ssrc] = index;
    packet.resize(plain_size);
    return true;
#else
    (void)packet;
    return false;
#endif
}

}  // namespace rt
