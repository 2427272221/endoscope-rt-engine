#include "audit_ledger.hpp"

#include <array>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace rt {
namespace {

constexpr std::array<std::uint32_t, 64> kRoundConstants{
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

std::uint32_t rotate_right(std::uint32_t value, unsigned count) {
    return (value >> count) | (value << (32u - count));
}

std::uint32_t choose(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    return (x & y) ^ (~x & z);
}

std::uint32_t majority(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    return (x & y) ^ (x & z) ^ (y & z);
}

std::uint64_t now_us() {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
}

std::string entry_material(const AuditEntry& entry) {
    return entry.prev_hash + "|" + std::to_string(entry.timestamp_us) + "|" +
           entry.event_type + "|" + entry.payload_digest;
}

}  // namespace

std::string AuditLedger::sha256_hex(std::string_view value) {
    std::vector<std::uint8_t> data(value.begin(), value.end());
    const auto bit_length = static_cast<std::uint64_t>(data.size()) * 8u;
    data.push_back(0x80u);
    while (data.size() % 64u != 56u) data.push_back(0);
    for (int shift = 7; shift >= 0; --shift)
        data.push_back(static_cast<std::uint8_t>(bit_length >> (shift * 8)));

    std::array<std::uint32_t, 8> state{
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    for (std::size_t offset = 0; offset < data.size(); offset += 64u) {
        std::array<std::uint32_t, 64> words{};
        for (unsigned index = 0; index < 16; ++index) {
            const std::size_t base = offset + static_cast<std::size_t>(index) * 4u;
            words[index] = (static_cast<std::uint32_t>(data[base]) << 24u) |
                (static_cast<std::uint32_t>(data[base + 1]) << 16u) |
                (static_cast<std::uint32_t>(data[base + 2]) << 8u) |
                static_cast<std::uint32_t>(data[base + 3]);
        }
        for (unsigned index = 16; index < 64; ++index) {
            const auto s0 = rotate_right(words[index - 15], 7) ^
                rotate_right(words[index - 15], 18) ^ (words[index - 15] >> 3);
            const auto s1 = rotate_right(words[index - 2], 17) ^
                rotate_right(words[index - 2], 19) ^ (words[index - 2] >> 10);
            words[index] = words[index - 16] + s0 + words[index - 7] + s1;
        }

        auto a = state[0];
        auto b = state[1];
        auto c = state[2];
        auto d = state[3];
        auto e = state[4];
        auto f = state[5];
        auto g = state[6];
        auto h = state[7];
        for (unsigned index = 0; index < 64; ++index) {
            const auto s1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^ rotate_right(e, 25);
            const auto temp1 = h + s1 + choose(e, f, g) + kRoundConstants[index] + words[index];
            const auto s0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^ rotate_right(a, 22);
            const auto temp2 = s0 + majority(a, b, c);
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
        state[4] += e;
        state[5] += f;
        state[6] += g;
        state[7] += h;
    }

    std::ostringstream result;
    result << std::hex << std::setfill('0');
    for (const auto word : state) result << std::setw(8) << word;
    return result.str();
}

void AuditLedger::append(std::string_view event_type, std::string_view payload,
                         std::uint64_t timestamp_us) {
    if (event_type.empty()) throw std::invalid_argument("audit event type is empty");
    std::lock_guard lock(mutex_);
    AuditEntry entry;
    entry.timestamp_us = timestamp_us == 0 ? now_us() : timestamp_us;
    entry.event_type = event_type;
    entry.payload_digest = sha256_hex(payload);
    entry.prev_hash = head_hash_.empty() ? std::string(64, '0') : head_hash_;
    entry.entry_hash = sha256_hex(entry_material(entry));
    auto next_head = entry.entry_hash;
    entries_.push_back(std::move(entry));
    head_hash_.swap(next_head);
}

bool AuditLedger::verify_entries(const std::vector<AuditEntry>& entries) {
    std::string previous(64, '0');
    for (const auto& entry : entries) {
        if (entry.prev_hash != previous || entry.payload_digest.size() != 64 ||
            entry.entry_hash.size() != 64 || entry.event_type.empty()) return false;
        if (sha256_hex(entry_material(entry)) != entry.entry_hash) return false;
        previous = entry.entry_hash;
    }
    return true;
}

bool AuditLedger::verify() const {
    std::lock_guard lock(mutex_);
    return valid_locked();
}

bool AuditLedger::valid_locked() const {
    return (entries_.empty() ? head_hash_.empty() : entries_.back().entry_hash == head_hash_) &&
           verify_entries(entries_);
}

std::vector<AuditEntry> AuditLedger::snapshot() const {
    std::lock_guard lock(mutex_);
    return entries_;
}

std::string AuditLedger::verify_json() const {
    std::lock_guard lock(mutex_);
    const bool valid = valid_locked();
    return std::string("{\"valid\":") + (valid ? "true" : "false") +
        ",\"chain_length\":" + std::to_string(entries_.size()) +
        ",\"head_hash\":\"" + (head_hash_.empty() ? std::string(64, '0') : head_hash_) + "\"}";
}

std::uint64_t AuditLedger::size() const {
    std::lock_guard lock(mutex_);
    return static_cast<std::uint64_t>(entries_.size());
}

}  // namespace rt
