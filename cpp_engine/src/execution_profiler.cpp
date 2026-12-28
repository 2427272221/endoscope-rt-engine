#include "execution_profiler.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <functional>
#include <limits>
#include <string_view>
#include <thread>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace rt {

struct ExecutionProfiler::TraceEvent {
    std::atomic<std::uint64_t> commit{0};
    std::atomic<const char*> name{nullptr};
    std::atomic<const char*> category{nullptr};
    std::atomic<std::uint64_t> start_us{0};
    std::atomic<std::uint64_t> end_us{0};
    std::atomic<std::uint64_t> frame_index{0};
    std::atomic<std::uint32_t> thread_id{0};
};

namespace {

std::uint32_t current_thread_id() noexcept {
#ifdef _WIN32
    return static_cast<std::uint32_t>(GetCurrentThreadId());
#else
    return static_cast<std::uint32_t>(std::hash<std::thread::id>{}(
        std::this_thread::get_id()));
#endif
}

void append_json_string(std::string& output, const char* value) {
    output.push_back('"');
    if (value != nullptr) {
        for (const char ch : std::string_view(value)) {
            switch (ch) {
                case '\\': output += "\\\\"; break;
                case '"': output += "\\\""; break;
                case '\n': output += "\\n"; break;
                case '\r': output += "\\r"; break;
                case '\t': output += "\\t"; break;
                default:
                    if (static_cast<unsigned char>(ch) < 0x20) {
                        output += "\\u00";
                        constexpr char digits[] = "0123456789abcdef";
                        output.push_back(digits[(static_cast<unsigned char>(ch) >> 4) & 0xf]);
                        output.push_back(digits[static_cast<unsigned char>(ch) & 0xf]);
                    } else {
                        output.push_back(ch);
                    }
            }
        }
    }
    output.push_back('"');
}

}  // namespace

std::uint64_t profiler_now_us() noexcept {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

ExecutionProfiler::ExecutionProfiler(std::size_t capacity)
    : capacity_(std::max<std::size_t>(1, capacity)),
      events_(std::make_unique<TraceEvent[]>(capacity_)) {}

ExecutionProfiler::~ExecutionProfiler() = default;

void ExecutionProfiler::reset() noexcept {
    write_index_.store(0, std::memory_order_release);
    for (std::size_t index = 0; index < capacity_; ++index) {
        events_[index].commit.store(0, std::memory_order_relaxed);
    }
}

std::size_t ExecutionProfiler::event_count() const noexcept {
    const auto count = write_index_.load(std::memory_order_acquire);
    return static_cast<std::size_t>(std::min<std::uint64_t>(count, capacity_));
}

std::uint64_t ExecutionProfiler::begin(const char* name, const char* category,
                                       std::uint64_t start_us,
                                       std::uint64_t frame_index) noexcept {
    const std::uint64_t index = write_index_.fetch_add(1, std::memory_order_relaxed);
    TraceEvent& event = events_[index % capacity_];
    event.commit.store(0, std::memory_order_release);
    event.name.store(name != nullptr ? name : "", std::memory_order_relaxed);
    event.category.store(category != nullptr ? category : "pipeline",
                         std::memory_order_relaxed);
    event.start_us.store(start_us, std::memory_order_relaxed);
    event.end_us.store(start_us, std::memory_order_relaxed);
    event.frame_index.store(frame_index, std::memory_order_relaxed);
    event.thread_id.store(current_thread_id(), std::memory_order_relaxed);
    return index;
}

void ExecutionProfiler::finish(std::uint64_t index, std::uint64_t end_us) noexcept {
    TraceEvent& event = events_[index % capacity_];
    const std::uint64_t start = event.start_us.load(std::memory_order_relaxed);
    event.end_us.store(std::max(start, end_us), std::memory_order_relaxed);
    event.commit.store(index + 1, std::memory_order_release);
}

void ExecutionProfiler::record(const char* name, const char* category,
                               std::uint64_t start_us, std::uint64_t end_us,
                               std::uint64_t frame_index) noexcept {
    const auto index = begin(name, category, start_us, frame_index);
    finish(index, end_us);
}

std::string ExecutionProfiler::export_chrome_trace_json() const {
    const std::uint64_t end = write_index_.load(std::memory_order_acquire);
    const std::uint64_t begin = end > capacity_ ? end - capacity_ : 0;
    const std::size_t count = static_cast<std::size_t>(end - begin);
    std::string output;
    output.reserve(64 + count * 150);
    output += R"({"traceEvents":[)";
    bool first = true;
    for (std::uint64_t index = begin; index < end; ++index) {
        const TraceEvent& event = events_[index % capacity_];
        const std::uint64_t expected = index + 1;
        const std::uint64_t commit = event.commit.load(std::memory_order_acquire);
        if (commit != expected) continue;
        const char* name = event.name.load(std::memory_order_relaxed);
        const char* category = event.category.load(std::memory_order_relaxed);
        const std::uint64_t start = event.start_us.load(std::memory_order_relaxed);
        const std::uint64_t finish = event.end_us.load(std::memory_order_relaxed);
        const std::uint64_t frame = event.frame_index.load(std::memory_order_relaxed);
        const std::uint32_t tid = event.thread_id.load(std::memory_order_relaxed);
        if (event.commit.load(std::memory_order_acquire) != expected) continue;
        if (!first) output.push_back(',');
        first = false;
        output += R"({"name":)";
        append_json_string(output, name);
        output += R"(,"cat":)";
        append_json_string(output, category);
        output += R"(,"ph":"X","ts":)";
        output += std::to_string(start);
        output += R"(,"dur":)";
        output += std::to_string(finish >= start ? finish - start : 0);
        output += R"(,"pid":1,"tid":)";
        output += std::to_string(tid);
        output += R"(,"args":{"frame_index":)";
        output += std::to_string(frame);
        output += "}}";
    }
    output += R"(],"displayTimeUnit":"ms"})";
    return output;
}

void ExecutionProfiler::export_chrome_trace_json(const std::string& path) const {
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("Unable to open Perfetto trace output: " + path);
    output << export_chrome_trace_json();
    if (!output) throw std::runtime_error("Unable to write Perfetto trace output: " + path);
}

ScopedTraceEvent::ScopedTraceEvent(ExecutionProfiler* profiler, const char* name,
                                   const char* category,
                                   std::uint64_t frame_index) noexcept
    : profiler_(profiler) {
    if (profiler_ != nullptr) {
        index_ = profiler_->begin(name, category, profiler_now_us(), frame_index);
        active_ = true;
    }
}

ScopedTraceEvent::~ScopedTraceEvent() { end(); }

void ScopedTraceEvent::end() noexcept {
    if (!active_) return;
    profiler_->finish(index_, profiler_now_us());
    active_ = false;
}

}  // namespace rt
