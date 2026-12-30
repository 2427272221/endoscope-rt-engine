#include "aux_video_source.hpp"
#include "ffmpeg_media_io.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace rt {

struct AuxiliaryVideoSource::Impl {
    FFmpegVideoReader reader;
    std::string path;
    bool simd = true;
    std::thread worker;
    mutable std::mutex mutex;
    std::atomic<std::uint64_t> wake{0};
    std::atomic<bool> running{false};
    std::atomic<bool> stopped{false};
    bool origin_set = false;
    std::int64_t main_origin = 0;
    std::atomic<std::int64_t> target{0};
    cv::Mat current;
    cv::Mat sampled;  // Main-thread snapshot when publication lock is busy.
    std::exception_ptr failure;
    std::int64_t source_origin = 0;
    std::int64_t last_local = 0;
    std::int64_t final_step = 1;
    std::int64_t loop_duration = 0;
    std::int64_t loop_offset = 0;

    ~Impl() { close(); }

    void close() noexcept {
        stopped.store(true, std::memory_order_relaxed);
        running.store(false, std::memory_order_relaxed);
        wake.fetch_add(1, std::memory_order_release);
        wake.notify_one();
        reader.request_interrupt();
        if (worker.joinable()) worker.join();
        reader.close();
    }

    bool wait_until(std::int64_t pts) {
        for (;;) {
            const auto observed = wake.load(std::memory_order_acquire);
            if (stopped.load(std::memory_order_relaxed)) return false;
            if (target.load(std::memory_order_relaxed) >= pts) return true;
            // Epoch-based atomic waiting cannot lose a sample notification
            // between inspecting source time and parking the decoder worker.
            wake.wait(observed, std::memory_order_acquire);
        }
    }

    void run() noexcept {
        try {
            for (;;) {
                MediaFrame next;
                if (!reader.read(next)) {
                    if (stopped.load(std::memory_order_relaxed)) return;
                    if (!loop_duration) {
                        if (last_local > std::numeric_limits<std::int64_t>::max() - final_step)
                            throw std::runtime_error("auxiliary video duration overflows");
                        loop_duration = last_local + final_step;
                    }
                    if (loop_offset > std::numeric_limits<std::int64_t>::max() - loop_duration)
                        throw std::runtime_error("auxiliary video loop timestamp overflows");
                    if (!wait_until(loop_offset + loop_duration)) return;
                    // Once duration is known a large source-time jump skips
                    // entire loops rather than repeatedly decoding them.
                    loop_offset = target.load(std::memory_order_relaxed) / loop_duration * loop_duration;
                    reader.close();
                    reader.set_yuv_simd_enabled(simd);
                    reader.open(path, false);
                    if (!reader.read(next))
                        throw std::runtime_error("auxiliary video has no frames after rewind");
                    source_origin = next.pts_us;
                    last_local = 0;
                }
                const auto local = std::max<std::int64_t>(0, next.pts_us - source_origin);
                if (local > last_local) final_step = local - last_local;
                last_local = local;
                if (local > std::numeric_limits<std::int64_t>::max() - loop_offset)
                    throw std::runtime_error("auxiliary video timestamp overflows");
                const auto pts = loop_offset + local;
                if (!wait_until(pts)) return;
                {
                    std::lock_guard lock(mutex);
                    if (stopped) return;
                    current = std::move(next.bgr);
                }
            }
        } catch (...) {
            std::lock_guard lock(mutex);
            if (!stopped) failure = std::current_exception();
        }
        running.store(false, std::memory_order_relaxed);
    }
};

AuxiliaryVideoSource::AuxiliaryVideoSource() = default;
AuxiliaryVideoSource::~AuxiliaryVideoSource() = default;

void AuxiliaryVideoSource::open(const std::string& path, bool yuv_simd) {
    close();
    auto next = std::make_unique<Impl>();
    next->path = path;
    next->simd = yuv_simd;
    next->reader.set_yuv_simd_enabled(yuv_simd);
    next->reader.open(path, false);
    MediaFrame first;
    if (!next->reader.read(first)) throw std::runtime_error("auxiliary video has no video frames");
    next->source_origin = first.pts_us;
    next->final_step = std::max<std::int64_t>(1,
        static_cast<std::int64_t>(std::llround(1e6 / next->reader.fps())));
    next->current = std::move(first.bgr);
    next->sampled = next->current;
    next->running.store(true, std::memory_order_relaxed);
    next->worker = std::thread(&Impl::run, next.get());
    impl_ = std::move(next);
}

cv::Mat AuxiliaryVideoSource::sample(std::int64_t main_pts_us) {
    if (!impl_) return {};
    auto& state = *impl_;
    if (state.stopped.load(std::memory_order_relaxed)) return {};
    if (!state.origin_set) {
        state.main_origin = main_pts_us;
        state.origin_set = true;
    }
    const auto origin = state.main_origin;
    const auto relative = main_pts_us <= origin ? 0 :
        (origin < 0 && main_pts_us > std::numeric_limits<std::int64_t>::max() + origin
            ? std::numeric_limits<std::int64_t>::max() : main_pts_us - origin);
    state.target.store(std::max(state.target.load(std::memory_order_relaxed), relative),
                       std::memory_order_relaxed);
    state.wake.fetch_add(1, std::memory_order_release);
    state.wake.notify_one();
    // A preempted publisher must never stall inference, even on its tiny Mat
    // header critical section. On contention retain our last safe snapshot.
    std::unique_lock lock(state.mutex, std::try_to_lock);
    if (lock.owns_lock()) {
        if (state.failure) std::rethrow_exception(state.failure);
        state.sampled = state.current;
    }
    return state.sampled;
}

bool AuxiliaryVideoSource::active() const noexcept {
    return impl_ && impl_->running.load(std::memory_order_relaxed);
}

void AuxiliaryVideoSource::close() noexcept {
    impl_.reset();
}

}  // namespace rt
