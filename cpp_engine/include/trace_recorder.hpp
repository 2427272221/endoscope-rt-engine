#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace rt {

inline std::uint64_t steady_now_ns() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

class TraceRecorder {
public:
    explicit TraceRecorder(std::size_t reserve_events = 16384)
        : origin_ns_(steady_now_ns()) {
        events_.reserve(reserve_events);
        threads_.reserve(4);
    }

    void register_thread(int tid, std::string name) {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& entry : threads_) {
            if (entry.first == tid) {
                entry.second = std::move(name);
                return;
            }
        }
        threads_.emplace_back(tid, std::move(name));
    }

    void record(const char* name, int tid, std::uint64_t start_ns, std::uint64_t end_ns) {
        Event event;
        event.name = name != nullptr ? name : "";
        event.tid = tid;
        event.start_ns = start_ns;
        event.end_ns = end_ns < start_ns ? start_ns : end_ns;
        std::lock_guard<std::mutex> lock(mutex_);
        events_.push_back(std::move(event));
    }

    std::size_t event_count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return events_.size();
    }

    void export_json(const std::string& path) const {
        std::vector<Event> events;
        std::vector<std::pair<int, std::string>> threads;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            events = events_;
            threads = threads_;
        }

        const std::filesystem::path output_path(path);
        if (output_path.has_parent_path()) {
            std::filesystem::create_directories(output_path.parent_path());
        }
        std::ofstream output(output_path, std::ios::binary);
        if (!output) {
            throw std::runtime_error("Unable to open trace output: " + path);
        }

        output << "{\n  \"traceEvents\": [\n";
        bool first = true;
        for (const auto& entry : threads) {
            if (!first) {
                output << ",\n";
            }
            first = false;
            output << "    {\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":"
                   << entry.first << ",\"args\":{\"name\":\""
                   << escape_json(entry.second) << "\"}}";
        }
        for (const auto& event : events) {
            if (!first) {
                output << ",\n";
            }
            first = false;
            const double start_us = to_us(event.start_ns);
            const double end_us = to_us(event.end_ns);
            output << "    {\"name\":\"" << escape_json(event.name)
                   << "\",\"cat\":\"pipeline\",\"ph\":\"X\",\"ts\":"
                   << start_us << ",\"dur\":" << (end_us - start_us)
                   << ",\"pid\":1,\"tid\":" << event.tid << "}";
        }
        output << "\n  ]\n}\n";
        if (!output) {
            throw std::runtime_error("Unable to write trace output: " + path);
        }
    }

private:
    struct Event {
        std::string name;
        int tid = 0;
        std::uint64_t start_ns = 0;
        std::uint64_t end_ns = 0;
    };

    double to_us(std::uint64_t ns) const noexcept {
        if (ns <= origin_ns_) {
            return 0.0;
        }
        return static_cast<double>(ns - origin_ns_) / 1000.0;
    }

    static std::string escape_json(const std::string& input) {
        std::string escaped;
        escaped.reserve(input.size());
        for (const char ch : input) {
            switch (ch) {
                case '\\':
                    escaped += "\\\\";
                    break;
                case '"':
                    escaped += "\\\"";
                    break;
                case '\n':
                    escaped += "\\n";
                    break;
                case '\r':
                    escaped += "\\r";
                    break;
                case '\t':
                    escaped += "\\t";
                    break;
                default:
                    escaped += ch;
                    break;
            }
        }
        return escaped;
    }

    mutable std::mutex mutex_;
    std::uint64_t origin_ns_ = 0;
    std::vector<Event> events_;
    std::vector<std::pair<int, std::string>> threads_;
};

}  // namespace rt
