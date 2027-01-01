#include "aligned_arena.hpp"
#include "clinical_watchdog.hpp"
#include "frame_arena.hpp"
#include "rt_c_api.h"

#include <chrono>
#include <filesystem>
#include <stdexcept>

namespace av7_alloc {
extern thread_local bool armed;
extern thread_local std::size_t count;
}

namespace {
void require(bool ok) {
    if (!ok) throw std::runtime_error("AV22 invariant failed");
}
}

void test_av22_arena() {
    rt::FrameArenaAllocator arena(128);
    const auto first = arena.allocate(1);
    require(reinterpret_cast<std::uintptr_t>(first) % 64 == 0);
    const auto second = arena.allocate(64);
    require(reinterpret_cast<std::uintptr_t>(second) % 64 == 0 && second != first);
    require(arena.used() == 128 && arena.allocations() == 0);
    require(arena.allocate(0) == nullptr);
    for (unsigned i = 1; i <= 4; ++i) {
        require(reinterpret_cast<std::uintptr_t>(arena.allocate(i)) % 64 == 0);
        require(arena.allocations() == i);
    }
    bool caught = false;
    try { arena.take<float>(SIZE_MAX); } catch (const std::bad_alloc&) { caught = true; }
    require(caught);
    av7_alloc::count = 0;
    av7_alloc::armed = true;
    for (int i = 0; i < 10000; ++i) {
        arena.reset();
        require(first == arena.allocate(128) && arena.allocations() == 4);
    }
    av7_alloc::armed = false;
    require(av7_alloc::count == 0);

    rt::AlignedArena pool(1, 1, false);
    auto* slot = pool.acquire();
    auto* tensor = slot->tensor;
    slot->gray[0] = 42;
    slot->owners.fetch_add(1);
    pool.release(slot);
    require(!pool.try_acquire() && slot->gray[0] == 42 && pool.allocations() == 3);
    pool.release(slot);
    auto* reused = pool.try_acquire();
    require(reused == slot && reused->tensor == tensor && pool.allocations() == 6);
    pool.release(reused);
}

void test_av22_watchdog() {
    using State = rt::WatchdogState;
    rt::CircuitBreaker breaker(100);
    breaker.complete(1, true);
    breaker.complete(2, false);
    breaker.complete(3, true);
    breaker.complete(4, true);
    require(breaker.state() == State::CLOSED);
    breaker.complete(5, true);
    require(breaker.state() == State::OPEN_BYPASS && breaker.trips() == 1);
    require(!breaker.admit(104, false) && !breaker.admit(105, true));
    require(breaker.admit(106, false) && breaker.state() == State::HALF_OPEN);
    breaker.complete(107, true);
    require(breaker.trips() == 2 && !breaker.admit(206, false));
    require(breaker.admit(207, false));
    breaker.complete(208, false);
    require(breaker.state() == State::CLOSED);

    rt::FlightBlackbox box;
    std::atomic<bool> release{false};
    rt::ClinicalWatchdog watchdog(box, 10, 0, [&](void*, bool) { release.wait(false); });
    const bool allowed = watchdog.begin(0, 0);
    const bool timeout = !watchdog.infer(nullptr, false);
    const bool direct = !watchdog.begin(1, 0) && !watchdog.begin(2, 0);
    release = true;
    release.notify_one();
    watchdog.drain();
    require(allowed && timeout && direct && watchdog.stats().bypass_frames == 3);
    require(watchdog.stats().watchdog_trip_count == 1);

    bool finished = false;
    {
        rt::ClinicalWatchdog exiting(box, 1, 0, [&](void*, bool) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            finished = true;
        });
        require(exiting.begin(3, 0));
        require(!exiting.infer(nullptr, false));
    }
    require(finished); // Destruction joins the owner of the outstanding input.
    rt::ClinicalWatchdog throwing(box, 1000, 0, [](void*, bool) { throw std::runtime_error("fault"); });
    require(throwing.begin(4, 0) && !throwing.infer(nullptr, false));
    require(throwing.stats().watchdog_trip_count == 1 && throwing.stats().bypass_active);
}

void test_av22_blackbox() {
    rt::FlightBlackbox box;
    av7_alloc::count = 0;
    av7_alloc::armed = true;
    for (unsigned i = 0; i < 513; ++i) box.record(i, rt::Stage::Decode, 1000, 4000);
    av7_alloc::armed = false;
    require(av7_alloc::count == 0);
    box.record(0, rt::Stage::Infer, 1000, 4000);
    const auto json = box.chrome_json();
    require(json.starts_with(R"({"traceEvents":[)"));
    require(json.find(R"("frame":0})") == std::string::npos);
    require(json.find(R"("frame":512})") != std::string::npos);
    require(json.find(R"("dur":3,)") != std::string::npos);
#ifdef _WIN32
    namespace fs = std::filesystem;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dump = fs::current_path() / ("av22-test-" + std::to_string(stamp));
    const fs::path snapshot = dump.wstring() + L".av22";
    require(!fs::exists(snapshot));
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code error; fs::remove(path, error); }
    } cleanup{snapshot};
    {
        rt::FlightBlackbox retired;
        retired.record(0, rt::Stage::Infer, 1000, 2000);
    }
    rt::FlightBlackbox::crash_snapshot(dump.c_str());
    const auto bytes = fs::file_size(snapshot);
    require(bytes > 0 && bytes % rt::FlightBlackbox::capacity == 0);
#endif
    box.reset();
    require(box.chrome_json() == R"({"traceEvents":[]})");
}
