#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace rt {
struct RingLogStats {
    std::uint64_t dropped_entries = 0, queue_depth = 0, queue_high_water = 0;
};

// Bounded MPSC sequence ring. Producers never allocate, lock or perform I/O.
// log()/stats() may run concurrently; close() requires producers to have stopped.
class AsyncRingLogger {
public:
    explicit AsyncRingLogger(const std::string& path);
    ~AsyncRingLogger();
    AsyncRingLogger(const AsyncRingLogger&) = delete;
    AsyncRingLogger& operator=(const AsyncRingLogger&) = delete;
    bool log(std::string_view level, std::string_view event, std::string_view message = {}) noexcept;
    RingLogStats stats() const noexcept;
    void close() noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// On Windows writes a real DbgHelp MiniDump without crashing the process.
// Returns false on unsupported platforms or write failure; never throws.
bool write_diagnostic_minidump(const std::string& path) noexcept;
// Called by the native fail-fast boundary before terminating corrupted state.
void capture_native_fault(void* exception_pointers) noexcept;

// One process-wide guard (installed by the executable, not per engine).
class CrashDumpGuard {
public:
    explicit CrashDumpGuard(const std::string& directory = ".");
    ~CrashDumpGuard();
    CrashDumpGuard(const CrashDumpGuard&) = delete;
    CrashDumpGuard& operator=(const CrashDumpGuard&) = delete;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace rt
