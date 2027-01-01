#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace rt {

struct AuditEntry {
    std::uint64_t timestamp_us = 0;
    std::string event_type;
    std::string payload_digest;
    std::string prev_hash;
    std::string entry_hash;
};

class AuditLedger {
public:
    static std::string sha256_hex(std::string_view value);

    void append(std::string_view event_type, std::string_view payload,
                std::uint64_t timestamp_us = 0);
    bool verify() const;
    static bool verify_entries(const std::vector<AuditEntry>& entries);
    std::vector<AuditEntry> snapshot() const;
    std::string verify_json() const;
    std::uint64_t size() const;

private:
    bool valid_locked() const;
    std::string head_hash_;
    std::vector<AuditEntry> entries_;
    mutable std::mutex mutex_;
};

}  // namespace rt
