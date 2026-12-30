#pragma once

#include <array>
#include <cstddef>
#include <condition_variable>
#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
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
// A callback can request close; the owner must still close/join before destruction.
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
    void run();
    std::array<std::function<void()>, capacity> slots_{};
    std::size_t head_ = 0, size_ = 0;
    bool closed_ = false, busy_ = false;
    MediaOutputStats stats_;
    std::chrono::steady_clock::time_point first_admission_{};
    std::function<void()> idle_;
    mutable std::mutex mutex_;
    std::condition_variable wake_, settled_;
    std::exception_ptr error_;
    std::thread::id worker_id_;
    std::once_flag joined_;
    std::thread thread_;
};
}  // namespace rt
