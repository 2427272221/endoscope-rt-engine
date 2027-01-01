#include "runtime_diag.hpp"
#include "flight_blackbox.hpp"
#include "cache_line_atomic.hpp"
#include "utf8_path.hpp"

#include <array>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dbghelp.h>
#endif

namespace rt {
namespace {
constexpr std::size_t capacity = 1024;
template<std::size_t N> struct LogText {
    char data[N];
    std::uint16_t size;
    void assign(std::string_view text) noexcept {
        auto length = (std::min)(N, text.size());
        // Do not split a UTF-8 character at the bounded field boundary.
        while (length && length < text.size() && (text[length] & 0xc0) == 0x80) --length;
        if (length) std::memcpy(data, text.data(), length);
        size = static_cast<std::uint16_t>(length);
    }
};
struct LogEntry {
    std::int64_t time_us;
    LogText<15> level;
    LogText<63> event;
    LogText<383> message;
};
template<std::size_t N> void json_text(std::ostream& file, const LogText<N>& text) {
    file.put('"');
    const auto* p = reinterpret_cast<const unsigned char*>(text.data);
    const auto* end = p + text.size;
    while (p < end) {
        const auto ch = *p++;
        if (ch == '"' || ch == '\\') file.put('\\');
        if (ch >= 32 && ch < 127) {
            file.put(static_cast<char>(ch));
            continue;
        }
        if (ch >= 0xc2 && ch <= 0xf4) {
            const int extra = ch < 0xe0 ? 1 : ch < 0xf0 ? 2 : 3;
            if (end - p >= extra && (ch != 0xe0 || *p >= 0xa0) && (ch != 0xed || *p < 0xa0) &&
                (ch != 0xf0 || *p >= 0x90) && (ch != 0xf4 || *p < 0x90) &&
                std::all_of(p, p + extra, [](unsigned char c) { return (c & 0xc0) == 0x80; })) {
                file.write(reinterpret_cast<const char*>(p - 1), extra + 1);
                p += extra;
                continue;
            }
        }
        constexpr char hex[] = "0123456789abcdef";
        file << "\\u00" << hex[ch >> 4] << hex[ch & 15];
    }
    file.put('"');
}
#ifdef _WIN32
std::mutex dump_mutex;
std::array<wchar_t, 32768> crash_directory{};
std::atomic_flag crash_writing = ATOMIC_FLAG_INIT;
bool dump_file(const wchar_t* path, EXCEPTION_POINTERS* exception) noexcept {
    const HANDLE file = CreateFileW(path, GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                                    FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    MINIDUMP_EXCEPTION_INFORMATION info{GetCurrentThreadId(), exception, FALSE};
    const BOOL ok = MiniDumpWriteDump(GetCurrentProcess(), GetCurrentProcessId(), file,
        MiniDumpNormal, exception ? &info : nullptr, nullptr, nullptr);
    CloseHandle(file);
    if (!ok) DeleteFileW(path);
    return ok != FALSE;
}
LONG WINAPI crash_filter(EXCEPTION_POINTERS* exception) noexcept {
    if (crash_writing.test_and_set()) return EXCEPTION_CONTINUE_SEARCH;
    wchar_t path[32768];
    const auto stamp = GetTickCount64();
    const int length = _snwprintf_s(path, _countof(path), _TRUNCATE,
        L"%s\\rt-crash-%lu-%llu.dmp", crash_directory.data(), GetCurrentProcessId(), stamp);
    if (length > 0) FlightBlackbox::crash_snapshot(path);
    // A competing diagnostic dump must not deadlock the failing process.
    if (length > 0 && dump_mutex.try_lock()) {
        dump_file(path, exception);
        dump_mutex.unlock();
    }
    return EXCEPTION_CONTINUE_SEARCH;
}
#endif
} // namespace

struct AsyncRingLogger::Impl {
    struct Cell { std::atomic<std::size_t> sequence{0}; LogEntry entry{}; };
    std::array<Cell, capacity> cells;
    CacheLineAtomic<std::size_t> enqueue;
    CacheLineAtomic<std::size_t> dequeue;
    std::atomic<std::uint64_t> dropped{0}, high_water{0};
    std::atomic<bool> stopping{false};
    std::ofstream file;
    std::thread worker;
    explicit Impl(const std::string& path) : file(utf8_path(path), std::ios::app | std::ios::binary) {
        if (!file) throw std::runtime_error("cannot open structured log file");
        for (std::size_t i = 0; i < capacity; ++i) cells[i].sequence.store(i);
        worker = std::thread([this] { run(); });
    }
    bool push(const LogEntry& entry) noexcept {
        if (stopping.load(std::memory_order_relaxed)) return false;
        auto position = enqueue.value.load(std::memory_order_relaxed);
        Cell* cell;
        for (;;) {
            cell = &cells[position % capacity];
            const auto sequence = cell->sequence.load(std::memory_order_acquire);
            const auto difference = static_cast<std::intptr_t>(sequence - position);
            if (difference == 0) {
                if (enqueue.value.compare_exchange_weak(position, position + 1, std::memory_order_relaxed)) break;
            } else if (difference < 0) {
                dropped.fetch_add(1, std::memory_order_relaxed);
                return false;
            } else position = enqueue.value.load(std::memory_order_relaxed);
        }
        cell->entry = entry;
        const auto depth = (std::min)(capacity, position + 1 - dequeue.value.load(std::memory_order_relaxed));
        auto high = high_water.load(std::memory_order_relaxed);
        while (depth > high && !high_water.compare_exchange_weak(high, depth, std::memory_order_relaxed)) {}
        cell->sequence.store(position + 1, std::memory_order_release);
        return true;
    }
    bool pop(LogEntry& entry) noexcept {
        const auto position = dequeue.value.load(std::memory_order_relaxed);
        auto& cell = cells[position % capacity];
        if (cell.sequence.load(std::memory_order_acquire) != position + 1) return false;
        entry = cell.entry;
        cell.sequence.store(position + capacity, std::memory_order_release);
        dequeue.value.store(position + 1, std::memory_order_release);
        return true;
    }
    void run() noexcept {
        for (;;) {
            LogEntry entry;
            std::size_t batch = 0;
            while (batch < capacity && pop(entry)) {
                ++batch;
                file << "{\"time_us\":" << entry.time_us << ",\"level\":";
                json_text(file, entry.level);
                file << ",\"event\":"; json_text(file, entry.event);
                file << ",\"message\":"; json_text(file, entry.message);
                file << "}\n";
            }
            if (batch && !file.flush()) dropped.fetch_add(batch, std::memory_order_relaxed);
            if (stopping.load(std::memory_order_acquire) &&
                dequeue.value.load() == enqueue.value.load()) break;
            if (batch < capacity) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        file.close();
    }
};
AsyncRingLogger::AsyncRingLogger(const std::string& path) : impl_(std::make_unique<Impl>(path)) {}
AsyncRingLogger::~AsyncRingLogger() { close(); }
bool AsyncRingLogger::log(std::string_view level, std::string_view event, std::string_view message) noexcept {
    LogEntry entry{};
    entry.time_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    entry.level.assign(level); entry.event.assign(event); entry.message.assign(message);
    return impl_->push(entry);
}
RingLogStats AsyncRingLogger::stats() const noexcept {
    for (;;) {
        const auto read = impl_->dequeue.value.load(std::memory_order_acquire);
        const auto written = impl_->enqueue.value.load(std::memory_order_acquire);
        if (read == impl_->dequeue.value.load(std::memory_order_acquire))
            return {impl_->dropped.load(), (std::min)(capacity, written - read), impl_->high_water.load()};
    }
}
void AsyncRingLogger::close() noexcept {
    impl_->stopping.store(true, std::memory_order_release);
    if (impl_->worker.joinable()) impl_->worker.join();
}

bool write_diagnostic_minidump(const std::string& path) noexcept {
#ifdef _WIN32
    try {
        const auto wide = utf8_path(path).wstring();
        std::lock_guard lock(dump_mutex);
        return dump_file(wide.c_str(), nullptr);
    } catch (...) { return false; }
#else
    (void)path;
    return false;
#endif
}
void capture_native_fault(void* exception_pointers) noexcept {
#ifdef _WIN32
    if (crash_directory[0]) crash_filter(static_cast<EXCEPTION_POINTERS*>(exception_pointers));
#else
    (void)exception_pointers;
#endif
}
struct CrashDumpGuard::Impl {
#ifdef _WIN32
    LPTOP_LEVEL_EXCEPTION_FILTER previous;
    explicit Impl(const std::string& directory) {
        const auto wide = std::filesystem::absolute(utf8_path(directory)).wstring();
        if (wide.size() >= crash_directory.size()) throw std::invalid_argument("dump directory too long");
        std::copy(wide.begin(), wide.end(), crash_directory.begin());
        crash_directory[wide.size()] = 0;
        crash_writing.clear();
        previous = SetUnhandledExceptionFilter(crash_filter);
    }
    ~Impl() { SetUnhandledExceptionFilter(previous); }
#else
    explicit Impl(const std::string&) {}
#endif
};
CrashDumpGuard::CrashDumpGuard(const std::string& directory) : impl_(std::make_unique<Impl>(directory)) {}
CrashDumpGuard::~CrashDumpGuard() = default;
} // namespace rt
