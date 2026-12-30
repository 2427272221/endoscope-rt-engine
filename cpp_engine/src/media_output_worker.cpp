#include "media_output_worker.hpp"

#include <chrono>
#include <stdexcept>
#include <utility>

namespace rt {
MediaOutputWorker::MediaOutputWorker(std::function<void()> idle) : idle_(std::move(idle)), thread_([this] { run(); }) {}
MediaOutputWorker::~MediaOutputWorker() { close(); }

bool MediaOutputWorker::submit(std::function<void()> job) {
    rethrow_if_failed();
    if (closed_.load(std::memory_order_acquire)) return false;
    if (!job) throw std::invalid_argument("empty media output job");
    const auto sequence = submitted_.load(std::memory_order_relaxed) + 1;
    if (sequence == 1) first_admission_ = std::chrono::steady_clock::now();
    auto entry = std::make_shared<Job>(Job{sequence, first_admission_, std::move(job)});
    for (;;) {
        std::size_t target = 0;
        Entry oldest = slots_[0].load(std::memory_order_acquire);
        for (std::size_t i = 0; i < capacity; ++i) {
            auto candidate = slots_[i].load(std::memory_order_acquire);
            if (!candidate) { target = i; oldest.reset(); break; }
            if (!oldest || candidate->sequence < oldest->sequence) {
                target = i;
                oldest = std::move(candidate);
            }
        }
        if (!slots_[target].compare_exchange_weak(oldest, entry, std::memory_order_acq_rel)) continue;
        submitted_.fetch_add(1, std::memory_order_release);
        if (oldest) {
            dropped_.fetch_add(1, std::memory_order_relaxed);
            settled_.fetch_add(1, std::memory_order_release);
            settled_.notify_all();
        }
        wake_.notify_one();
        return true;
    }
}

MediaOutputWorker::Entry MediaOutputWorker::take_oldest() {
    for (;;) {
        std::size_t target = capacity;
        Entry oldest;
        for (std::size_t i = 0; i < capacity; ++i) {
            auto entry = slots_[i].load(std::memory_order_acquire);
            if (entry && (!oldest || entry->sequence < oldest->sequence)) {
                target = i;
                oldest = std::move(entry);
            }
        }
        if (!oldest) return {};
        if (slots_[target].compare_exchange_weak(oldest, {}, std::memory_order_acq_rel)) return oldest;
    }
}

void MediaOutputWorker::retain_error() noexcept {
    std::lock_guard lock(mutex_);
    if (!error_) error_ = std::current_exception();
}
void MediaOutputWorker::run() {
    for (;;) {
        if (auto job = take_oldest()) {
            const auto start = std::chrono::steady_clock::now();
            try {
                job->run();
                if (cold_start_ms_.load(std::memory_order_relaxed) == 0)
                    cold_start_ms_.store(std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - job->origin).count(), std::memory_order_relaxed);
            } catch (...) { retain_error(); }
            encode_ms_.store(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(), std::memory_order_relaxed);
            completed_.fetch_add(1, std::memory_order_relaxed);
            settled_.fetch_add(1, std::memory_order_release);
            settled_.notify_all();
            continue;
        }
        if (closed_.load(std::memory_order_acquire)) break;
        if (idle_) { try { idle_(); } catch (...) { retain_error(); } }
        std::unique_lock lock(mutex_);
        wake_.wait_for(lock, std::chrono::milliseconds(20), [this] {
            if (closed_.load(std::memory_order_acquire)) return true;
            for (const auto& slot : slots_) if (slot.load(std::memory_order_acquire)) return true;
            return false;
        });
    }
}
void MediaOutputWorker::drain() {
    const auto target = submitted_.load(std::memory_order_acquire);
    for (;;) {
        const auto done = settled_.load(std::memory_order_acquire);
        if (done >= target) break;
        settled_.wait(done, std::memory_order_acquire);
    }
    rethrow_if_failed();
}
void MediaOutputWorker::close() noexcept {
    closed_.store(true, std::memory_order_release);
    wake_.notify_all();
    if (thread_.joinable()) thread_.join();
}
void MediaOutputWorker::rethrow_if_failed() const {
    std::lock_guard lock(mutex_);
    if (error_) std::rethrow_exception(error_);
}
MediaOutputStats MediaOutputWorker::stats() const noexcept {
    MediaOutputStats result;
    for (const auto& slot : slots_) result.queue_depth += bool(slot.load(std::memory_order_acquire));
    result.dropped_frames = dropped_.load(std::memory_order_relaxed);
    result.completed = completed_.load(std::memory_order_relaxed);
    result.async_encode_ms = encode_ms_.load(std::memory_order_relaxed);
    result.cold_start_first_frame_ms = cold_start_ms_.load(std::memory_order_relaxed);
    return result;
}
}  // namespace rt
