#include "audit_ledger.hpp"

#include <chrono>
#include <iostream>
#include <string>

int main() {
    using Clock = std::chrono::steady_clock;
    constexpr int count = 50000;
    const std::string payload(256, 'a');
    rt::AuditLedger ledger;
    const auto start = Clock::now();
    for (int i = 0; i < count; ++i) ledger.append("benchmark", payload);
    const auto appended = Clock::now();
    const bool valid = ledger.verify();
    const auto verified = Clock::now();
    auto copy = ledger.snapshot();
    copy[count / 2].payload_digest[0] = copy[count / 2].payload_digest[0] == 'a' ? 'b' : 'a';
    if (!valid || rt::AuditLedger::verify_entries(copy) || ledger.size() != count) return 1;
    std::cout << "{\"entries\":" << count << ",\"payload_bytes\":" << payload.size()
              << ",\"append_per_s\":" << count / std::chrono::duration<double>(appended - start).count()
              << ",\"verify_per_s\":" << count / std::chrono::duration<double>(verified - appended).count()
              << ",\"valid\":true,\"tamper_detected\":true}\n";
}
