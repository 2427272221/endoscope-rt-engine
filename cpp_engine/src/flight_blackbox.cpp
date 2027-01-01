#include "flight_blackbox.hpp"

#include <algorithm>
#include <chrono>
#include <format>
#include <iterator>
#include <thread>
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

namespace rt {
namespace {
using Clock = std::chrono::steady_clock;
std::atomic_flag registry{};
FlightBlackbox* head = nullptr;
struct Guard {
    std::atomic_flag& flag;
    explicit Guard(std::atomic_flag& value) : flag(value) {
        while (flag.test_and_set(std::memory_order_acquire)) std::this_thread::yield();
    }
    ~Guard() { flag.clear(std::memory_order_release); }
};
constexpr const char* names[] = {"Decode", "Preprocess", "Infer", "Track", "OSD", "Encode",
                                 "OPEN_BYPASS", "HALF_OPEN", "CLOSED", "Bypass"};
}

FlightBlackbox::FlightBlackbox() : slots_(std::make_unique<Slot[]>(capacity)) {
    Guard lock(registry);
    next_ = head;
    head = this;
}
FlightBlackbox::~FlightBlackbox() {
    Guard lock(registry);
    auto** link = &head;
    while (*link != this) link = &(*link)->next_;
    *link = next_;
}
void FlightBlackbox::reset() {
    for (unsigned i = 0; i < capacity; ++i) {
        Guard lock(slots_[i].busy);
        slots_[i].frame = {};
    }
    latest_ = 0;
    overhead_ = 0;
}
void FlightBlackbox::record(std::uint64_t frame, Stage stage, std::uint64_t begin_ns, std::uint64_t end_ns) noexcept {
    const auto start = Clock::now();
    auto& slot = slots_[frame % capacity];
    {
        Guard lock(slot.busy);
        auto& data = slot.frame;
        if (data.index != frame) {
            if (data.index != UINT64_MAX && data.index > frame) return;
            data = {frame, {}};
        }
        const auto duration = end_ns > begin_ns ? (end_ns - begin_ns) / 1000 : 0;
        data.events[static_cast<unsigned>(stage)] = {begin_ns / 1000, duration, GetCurrentThreadId()};
    }
    auto old = latest_.load();
    while (old < frame && !latest_.compare_exchange_weak(old, frame)) {}
    overhead_.fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now() - start).count()), std::memory_order_relaxed);
}
std::string FlightBlackbox::chrome_json() const {
    std::string out = R"({"traceEvents":[)";
    const auto last = latest_.load();
    bool comma = false;
    for (auto i = last >= capacity ? last - capacity + 1 : 0; i <= last; ++i) {
        auto& slot = slots_[i % capacity];
        Frame copy;
        { Guard lock(slot.busy); copy = slot.frame; }
        if (copy.index != i) continue;
        for (unsigned k = 0; k < copy.events.size(); ++k) {
            const auto& event = copy.events[k];
            if (!event.tid) continue;
            if (comma) out += ',';
            comma = true;
            std::format_to(std::back_inserter(out), R"({{"name":"{}","pid":{},"tid":{},"ts":{},)" ,
                           names[k], GetCurrentProcessId(), event.tid, event.start_us);
            if (k < static_cast<unsigned>(Stage::Open))
                std::format_to(std::back_inserter(out), R"("cat":"pipeline","ph":"X","dur":{},)", event.duration_us);
            else out += R"("cat":"watchdog","ph":"i","s":"t",)";
            std::format_to(std::back_inserter(out), R"("args":{{"frame":{}}}}})", i);
        }
    }
    out += "]}";
    return out;
}

// Crash path: no heap, formatting, or waiting on a possibly interrupted writer.
void FlightBlackbox::crash_snapshot(const wchar_t* dump_path) noexcept {
    if (registry.test_and_set(std::memory_order_acquire)) return;
    static wchar_t path[32768];
    if (head && _snwprintf_s(path, _countof(path), _TRUNCATE, L"%s.av22", dump_path) > 0) {
        HANDLE file = CreateFileW(path, GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file != INVALID_HANDLE_VALUE) {
            DWORD bytes = 0;
            for (auto* box = head; box; box = box->next_) {
                for (unsigned i = 0; i < capacity; ++i) {
                    auto& slot = box->slots_[i];
                    if (slot.busy.test_and_set(std::memory_order_acquire)) continue;
                    Frame copy = slot.frame;
                    slot.busy.clear(std::memory_order_release);
                    if (copy.index != UINT64_MAX) WriteFile(file, &copy, sizeof(copy), &bytes, nullptr);
                }
            }
            CloseHandle(file);
        }
    }
    registry.clear(std::memory_order_release);
}
} // namespace rt
