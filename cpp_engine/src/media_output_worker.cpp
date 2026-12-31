#include "media_output_worker.hpp"

#include <chrono>
#include <stdexcept>
#include <utility>

namespace rt {
MediaOutputWorker::MediaOutputWorker(std::function<void()> idle) : idle_(std::move(idle)), thread_([this] { run(); }) {}
MediaOutputWorker::~MediaOutputWorker() { close(); }

bool MediaOutputWorker::submit(std::function<void()> job) {
    {
        std::lock_guard lock(mutex_);
        if (error_) std::rethrow_exception(error_);
        if (closed_) return false;
        if (!job) throw std::invalid_argument("empty media output job");
        if (!size_ && !busy_ && !stats_.completed) first_admission_ = std::chrono::steady_clock::now();
        // The evicted callable leaves in job so its captures die outside the lock.
        slots_[(head_ + size_) % capacity].swap(job);
        if (size_ == capacity) {
            head_ = (head_ + 1) % capacity;
            ++stats_.dropped_frames;
        } else ++size_;
    }
    wake_.notify_one();
    return true;
}

void MediaOutputWorker::run() {
    std::unique_lock lock(mutex_);
    worker_id_ = std::this_thread::get_id();
    const auto ready = [this] { return closed_ || size_ != 0; };
    for (;;) {
        if (!size_) {
            if (closed_) break;
            if (idle_ && !error_) {
                lock.unlock();
                try { idle_(); }
                catch (...) {
                    lock.lock();
                    error_ = std::current_exception();
                    continue;
                }
                lock.lock();
                // Process receiver feedback between frames even at 60 fps.
                // A submitted encode still wakes us immediately.
                wake_.wait_for(lock, std::chrono::milliseconds(10), ready);
            } else wake_.wait(lock, ready);
            continue;
        }
        std::function<void()> job;
        slots_[head_].swap(job);
        head_ = (head_ + 1) % capacity;
        --size_;
        busy_ = true;
        lock.unlock();
        const auto start = std::chrono::steady_clock::now();
        std::exception_ptr failure;
        try { job(); } catch (...) { failure = std::current_exception(); }
        const auto end = std::chrono::steady_clock::now();
        job = {};
        lock.lock();
        if (!failure && stats_.cold_start_first_frame_ms == 0)
            stats_.cold_start_first_frame_ms = std::chrono::duration<double, std::milli>(end - first_admission_).count();
        if (failure && !error_) error_ = failure;
        stats_.async_encode_ms = std::chrono::duration<double, std::milli>(end - start).count();
        ++stats_.completed;
        busy_ = false;
        if (!size_) settled_.notify_all();
    }
    worker_id_ = {};
}
void MediaOutputWorker::drain() {
    std::unique_lock lock(mutex_);
    if (worker_id_ == std::this_thread::get_id()) throw std::logic_error("media worker cannot drain itself");
    settled_.wait(lock, [this] { return !busy_ && !size_; });
    if (error_) std::rethrow_exception(error_);
}
void MediaOutputWorker::close() noexcept {
    {
        std::lock_guard lock(mutex_);
        closed_ = true;
        if (worker_id_ == std::this_thread::get_id()) return;
    }
    wake_.notify_one();
    std::call_once(joined_, [this] { thread_.join(); });
}
void MediaOutputWorker::rethrow_if_failed() const {
    std::lock_guard lock(mutex_);
    if (error_) std::rethrow_exception(error_);
}
MediaOutputStats MediaOutputWorker::stats() const noexcept {
    std::lock_guard lock(mutex_);
    auto result = stats_;
    result.queue_depth = size_;
    return result;
}
}  // namespace rt
