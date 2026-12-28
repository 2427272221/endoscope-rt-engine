#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace rt {

class ExecutionProfiler {
public:
    static constexpr std::size_t kDefaultCapacity = 65536;

    explicit ExecutionProfiler(std::size_t capacity = kDefaultCapacity);
    ~ExecutionProfiler();

    ExecutionProfiler(const ExecutionProfiler&) = delete;
    ExecutionProfiler& operator=(const ExecutionProfiler&) = delete;

    void reset() noexcept;
    std::size_t event_count() const noexcept;

    void record(const char* name, const char* category,
                std::uint64_t start_us, std::uint64_t end_us,
                std::uint64_t frame_index = 0) noexcept;
    std::string export_chrome_trace_json() const;
    void export_chrome_trace_json(const std::string& path) const;

private:
    struct TraceEvent;

    std::uint64_t begin(const char* name, const char* category,
                        std::uint64_t start_us, std::uint64_t frame_index) noexcept;
    void finish(std::uint64_t index, std::uint64_t end_us) noexcept;

    std::size_t capacity_;
    std::unique_ptr<TraceEvent[]> events_;
    std::atomic<std::uint64_t> write_index_{0};

    friend class ScopedTraceEvent;
};

class ScopedTraceEvent {
public:
    ScopedTraceEvent(ExecutionProfiler* profiler, const char* name,
                     const char* category, std::uint64_t frame_index = 0) noexcept;
    ScopedTraceEvent(ExecutionProfiler& profiler, const char* name,
                     const char* category, std::uint64_t frame_index = 0) noexcept
        : ScopedTraceEvent(&profiler, name, category, frame_index) {}
    ~ScopedTraceEvent();

    ScopedTraceEvent(const ScopedTraceEvent&) = delete;
    ScopedTraceEvent& operator=(const ScopedTraceEvent&) = delete;

    void end() noexcept;

private:
    ExecutionProfiler* profiler_ = nullptr;
    std::uint64_t index_ = 0;
    bool active_ = false;
};

std::uint64_t profiler_now_us() noexcept;

}  // namespace rt
