#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

namespace rt {
struct MediaOutputStats {
    std::uint64_t queue_depth = 0;
    std::uint64_t dropped_frames = 0;
    std::uint64_t completed = 0;
    double async_encode_ms = 0;
    // First successful output, from first admitted job (including queue wait).
    double cold_start_first_frame_ms = 0;
};

// One producer, one consumer. Jobs own all input storage. Pending jobs are
// replaced oldest-first under overload; a running job is never overwritten.
// drain/close require producer admission to have stopped. Exceptions are retained
// and rethrown on the producer; shutdown still drains all retained jobs.
class MediaOutputWorker {
public:
    static constexpr std::size_t capacity = 4;
    explicit MediaOutputWorker(std::function<void()> idle = {});
    ~MediaOutputWorker();
    MediaOutputWorker(const MediaOutputWorker&) = delete;
    MediaOutputWorker& operator=(const MediaOutputWorker&) = delete;
    bool submit(std::function<void()> job);
    void drain();
    void close() noexcept;
    void rethrow_if_failed() const;
    MediaOutputStats stats() const noexcept;
private:
    struct Job {
        std::uint64_t sequence;
        std::chrono::steady_clock::time_point origin;
        std::function<void()> run;
    };
    using Entry = std::shared_ptr<Job>;
    Entry take_oldest();
    void run();
    void retain_error() noexcept;
    std::array<std::atomic<Entry>, capacity> slots_{};
    std::atomic<bool> closed_{false};
    std::atomic<std::uint64_t> submitted_{0}, dropped_{0}, completed_{0}, settled_{0};
    std::atomic<double> encode_ms_{0};
    std::atomic<double> cold_start_ms_{0};
    std::chrono::steady_clock::time_point first_admission_{};
    std::function<void()> idle_;
    mutable std::mutex mutex_;
    std::condition_variable wake_;
    std::exception_ptr error_;
    std::thread thread_;
};
}  // namespace rt
