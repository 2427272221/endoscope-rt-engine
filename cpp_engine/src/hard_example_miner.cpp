#include "hard_example_miner.hpp"
#include "utf8_path.hpp"

#include <opencv2/imgcodecs.hpp>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <format>
#include <fstream>
#include <mutex>
#include <thread>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

namespace rt {
namespace fs = std::filesystem;

struct HardExampleMiner::Impl {
    struct Sample {
        cv::Mat pixels;
        int index = -1, masked = 0;
        float blur = 0, glare = 0;
    };
    struct Job {
        MiningEvent event;
        Sample before, current, after;
    };
    static constexpr size_t capacity = 8;
    const fs::path root;
    Sample older, previous;
    std::vector<Job> pending;
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<Job> queue;
    bool closing = false;
    std::atomic<int> mined{0}, dropped{0}, errors{0};
    std::thread worker;

    explicit Impl(const std::string& path) : root(utf8_path(path)), worker([this]{ run(); }) {}

    void enqueue(Job job, bool drain = false) {
        std::unique_lock lock(mutex);
        if (drain) {
            ready.wait(lock, [this]{ return queue.size() < capacity; });
        } else if (queue.size() >= capacity) {
            ++dropped;
            return;
        }
        queue.push_back(std::move(job));
        ready.notify_one();
    }

    void observe(const cv::Mat& image, const TrackerFrame& frame, int regions) {
        if (closing) return;
        Sample now{image.clone(), frame.frame_index, regions, frame.blur_score, frame.glare_ratio};
        for (auto& job : pending) {
            job.after = now;
            enqueue(std::move(job));
        }
        pending.clear();
        for (const auto& event : frame.mining_events) {
            if (event.kind == MiningEvent::Kind::Transient) {
                if (previous.index != event.frame_index) { ++dropped; continue; }
                enqueue({event, older, previous, now});
            } else if (pending.size() < capacity) {
                pending.push_back({event, previous, now, {}});
            } else {
                ++dropped;
            }
        }
        older = std::move(previous);
        previous = std::move(now);
    }

    void finish() {
        if (!worker.joinable()) return;
        // EOF/stop may wait for space: accepted recoveries must not be dropped
        // merely because the writer is still draining the bounded queue.
        for (auto& job : pending) enqueue(std::move(job), true);
        pending.clear();
        {
            std::lock_guard lock(mutex);
            closing = true;
        }
        ready.notify_one();
        worker.join();
        older = previous = {};
    }

    static std::string save(const fs::path& path, const char* name, const Sample& sample) {
        if (sample.pixels.empty()) return "null";
        std::vector<uchar> bytes;
        if (!cv::imencode(".png", sample.pixels, bytes)) throw std::runtime_error("PNG failed");
        std::ofstream out(path / (std::string(name) + ".png"), std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        out.close();
        return std::format(R"({{"frame_index":{},"phi_masked_regions":{},"blur_score":{},"glare_ratio":{}}})",
                           sample.index, sample.masked, sample.blur, sample.glare);
    }

    void write(const Job& job) {
        const auto& e = job.event;
        const auto name = std::format("case_{}_{}_{}", std::chrono::system_clock::now().time_since_epoch().count(),
                                      e.frame_index, e.track_id);
        fs::create_directories(root);
        const auto tmp = root / (name + ".part");
        if (!fs::create_directory(tmp)) throw std::runtime_error("case collision");
        try {
            std::ofstream meta(tmp / "metadata.json");
            meta.exceptions(std::ios::badbit | std::ios::failbit);
            meta << std::format(R"({{"event":"{}","track_id":{},"confidence":{},"box":[{},{},{},{}],)"
                                R"("before":{},"current":{},"after":{}}})",
                    e.kind == MiningEvent::Kind::Transient ? "transient_glare_candidate" : "hsv_gallery_recovery",
                    e.track_id, e.confidence, e.box.x1, e.box.y1, e.box.x2, e.box.y2,
                    save(tmp, "before", job.before), save(tmp, "current", job.current), save(tmp, "after", job.after));
            meta.close();
            fs::rename(tmp, root / name);
        } catch (...) {
            std::error_code ignored;
            fs::remove_all(tmp, ignored);
            throw;
        }
    }

    void run() {
#ifdef _WIN32
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
        for (;;) {
            std::unique_lock lock(mutex);
            ready.wait(lock, [this]{ return closing || !queue.empty(); });
            if (queue.empty()) return;
            auto job = std::move(queue.front());
            queue.pop_front();
            lock.unlock();
            ready.notify_one();
            try { write(job); ++mined; }
            catch (...) { ++errors; }
        }
    }
};

HardExampleMiner::HardExampleMiner(const std::string& directory) {
    if (!directory.empty()) impl_ = std::make_unique<Impl>(directory);
}
HardExampleMiner::~HardExampleMiner() { finish(); }
void HardExampleMiner::finish() { if (impl_) impl_->finish(); }
void HardExampleMiner::observe(const cv::Mat& image, const TrackerFrame& frame, int regions) {
    if (impl_) impl_->observe(image, frame, regions);
}
MiningStats HardExampleMiner::stats() const {
    if (!impl_) return {};
    return {impl_->mined.load(), impl_->dropped.load(), impl_->errors.load()};
}

}  // namespace rt
