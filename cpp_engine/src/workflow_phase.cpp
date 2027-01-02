#include "workflow_phase.hpp"
#include "phi_masker.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <format>
#include <mutex>
#include <thread>

namespace rt {

std::string_view phase_name(WorkflowPhase phase) noexcept {
    switch (phase) {
    case WorkflowPhase::ADVANCEMENT: return "ADVANCEMENT";
    case WorkflowPhase::WITHDRAWAL_INSPECTION: return "WITHDRAWAL_INSPECTION";
    case WorkflowPhase::CLOSEUP_VASCULAR: return "CLOSEUP_VASCULAR";
    case WorkflowPhase::MUCOSAL_WASH: return "MUCOSAL_WASH";
    case WorkflowPhase::INTERVENTION: return "INTERVENTION";
    }
    return "UNKNOWN";
}

WorkflowStats WorkflowPhaseEngine::observe(const TrackerFrame& f, const ArtifactMetrics& optical,
                                          double vdi, bool instrument, bool bypass,
                                          std::int64_t pts_us, double fps) noexcept {
    using enum WorkflowPhase;
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    if (pts_us <= last_pts_ || f.frame_index <= last_frame_ || !std::isfinite(fps) || fps < 1)
        return stats_;
    const double period = 1 / fps;
    const double delta = last_pts_ < 0 ? period : static_cast<double>(pts_us - last_pts_) / 1e6;
    // 源时间只给当前帧记账。跳帧、旁路或时间断点打断候选驻留。
    const double seconds = std::min(period, delta);
    if (bypass || f.frame_index != last_frame_ + 1 || delta > 1.5 * period) {
        streak_ = 0;
        dwell_ = 0;
    }
    last_frame_ = f.frame_index;
    last_pts_ = pts_us;
    if (!bypass) {
        const bool coherent = f.coherent_flow && std::isfinite(f.cam_scale) && f.cam_scale > 0;
        const double axial = coherent ? std::log(f.cam_scale) * fps / std::max(f.frame_gap, 1) : 0;
        const bool rapid = f.withdrawal_status == 2 || !(f.camera_sweep_px_s < 300);
        const bool wash = optical.glare_ratio >= (stats_.phase == MUCOSAL_WASH ? .10 : .18);
        const bool near = stats_.phase == CLOSEUP_VASCULAR;
        const bool closeup = f.primary_track_measured && f.norm_area_pct >= (near ? 2.0f : 3.0f) &&
            vdi >= (near ? .07 : .10) && vdi <= 1 && f.camera_sweep_px_s < (near ? 180 : 120);
        // 方向死区保留最近一次已确认的运动方向。器械和冲洗优先于局部纹理。
        const auto direction = axial < -.04 ? WITHDRAWAL_INSPECTION : axial > .04 ? ADVANCEMENT : direction_;
        const auto candidate = instrument ? INTERVENTION : wash ? MUCOSAL_WASH :
                               closeup ? CLOSEUP_VASCULAR : direction;
        if (candidate != pending_ || candidate == stats_.phase) {
            pending_ = candidate;
            streak_ = 0;
            dwell_ = 0;
        }
        if (candidate != stats_.phase) {
            ++streak_;
            dwell_ += seconds;
            if (streak_ >= 3 && dwell_ + 1e-6 >= .12) {
                stats_.phase = candidate;
                if (candidate == ADVANCEMENT || candidate == WITHDRAWAL_INSPECTION) direction_ = candidate;
            }
        }
        if (stats_.phase == WITHDRAWAL_INSPECTION && candidate == WITHDRAWAL_INSPECTION &&
            coherent && !rapid && !optical.artifact_flagged && !f.is_degraded)
            stats_.effective_withdrawal_sec += seconds;
    }
    stats_.workflow_phase_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
    return stats_;
}

namespace {

std::string thumbnail(cv::Mat& bgr) {
    // 无论显示遮蔽开关如何，先在工作线程的独立副本上遮蔽四角。
    mask_phi(bgr, PhiMode::Corners);
    cv::Mat small;
    const double scale = std::min(1.0, 224.0 / std::max(bgr.cols, bgr.rows));
    cv::resize(bgr, small, cv::Size(std::max(1, cvRound(bgr.cols * scale)),
                                   std::max(1, cvRound(bgr.rows * scale))), 0, 0, cv::INTER_AREA);
    std::vector<uchar> bytes;
    if (!cv::imencode(".png", small, bytes, {cv::IMWRITE_PNG_COMPRESSION, 1})) return {};
    constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string result;
    result.reserve((bytes.size() + 2) / 3 * 4);
    for (std::size_t i = 0; i < bytes.size(); i += 3) {
        unsigned word = bytes[i] << 16;
        if (i + 1 < bytes.size()) word |= bytes[i + 1] << 8;
        if (i + 2 < bytes.size()) word |= bytes[i + 2];
        result += alphabet[word >> 18];
        result += alphabet[(word >> 12) & 63];
        result += i + 1 < bytes.size() ? alphabet[(word >> 6) & 63] : '=';
        result += i + 2 < bytes.size() ? alphabet[word & 63] : '=';
    }
    return result;
}

struct Target {
    BBox box;
    float confidence;
    std::uint32_t id;
};
struct Job {
    cv::Mat pixels;
    PhaseStart source{};
    ArtifactMetrics optical{};
    std::array<Target, RT_MAX_TRACKS> targets{};
    std::size_t size = 0;
    std::uint64_t generation = 0;
};

Photo score(const Job& job) {
    const auto& q = job.optical;
    const double base = .45 * q.sharpness_score / (q.sharpness_score + 100) + .25 * (1 - q.glare_ratio);
    Photo photo{job.source, base, q.sharpness_score, q.glare_ratio, 0, 0, true, {}, {}};
    for (std::size_t i = 0; i < job.size; ++i) {
        const auto& t = job.targets[i];
        const double x = (t.box.x1 + t.box.x2) / static_cast<double>(job.pixels.cols) - 1;
        const double y = (t.box.y1 + t.box.y2) / static_cast<double>(job.pixels.rows) - 1;
        const double center = std::max(0.0, 1 - std::hypot(x, y));
        const double confidence = std::clamp<double>(t.confidence, 0, 1);
        const double value = base + .15 * (center + confidence);
        photo.lesions.push_back({t.id, value});
        if (value > photo.quality_score) {
            photo.quality_score = value;
            photo.centeredness = center;
            photo.confidence = confidence;
        }
    }
    return photo;
}

// 每个阶段和每个实测病灶分别比较，多个目标可以共享同一份 PNG。
bool select(std::vector<Photo>& photos, Photo& next) {
    for (auto& old : photos) {
        if (old.phase_best && old.source.phase == next.source.phase) {
            next.phase_best = next.quality_score > old.quality_score;
            old.phase_best = !next.phase_best;
        }
        std::erase_if(next.lesions, [&](const PhotoTarget& target) {
            const auto it = std::find_if(old.lesions.begin(), old.lesions.end(), [&](const PhotoTarget& t) {
                return t.unique_lesion_id == target.unique_lesion_id;
            });
            if (it == old.lesions.end()) return false;
            if (it->score >= target.score) return true;
            old.lesions.erase(it);
            return false;
        });
    }
    if (!next.phase_best && next.lesions.empty()) return false;
    std::erase_if(photos, [](const Photo& p) { return !p.phase_best && p.lesions.empty(); });
    if (photos.size() == AutoPhotoDocManager::capacity) {
        const auto weakest = std::min_element(photos.begin(), photos.end(), [](const Photo& a, const Photo& b) {
            return a.phase_best != b.phase_best ? b.phase_best : a.quality_score < b.quality_score;
        });
        if (!next.phase_best && next.quality_score <= weakest->quality_score) return false;
        photos.erase(weakest);
    }
    return true;
}

} // namespace

struct AutoPhotoDocManager::Impl {
    std::array<Job, 6> queue;
    std::atomic<std::uint64_t> head{0}, tail{0}, generation{0}, dropped{0};
    std::atomic<std::uint32_t> captured{0};
    std::mutex mutex;
    PhotoSnapshot cache;
    std::thread worker;
    static constexpr std::uint64_t stop = std::uint64_t{1} << 63;

    Impl(int width, int height) {
        for (auto& job : queue) job.pixels.create(height, width, CV_8UC3);
        worker = std::thread([this] { run(); });
    }
    ~Impl() {
        head.fetch_or(stop);
        head.notify_one();
        worker.join();
    }

    void evaluate(Job& job) {
        auto next = score(job);
        std::vector<Photo> photos;
        {
            std::lock_guard lock(mutex);
            if (generation.load() != job.generation) return;
            ++cache.evaluated;
            cache.quality_sum += next.quality_score;
            photos = cache.photos;
        }
        if (!select(photos, next)) return;
        next.png = std::make_shared<const std::string>(thumbnail(job.pixels));
        if (next.png->empty()) { ++dropped; return; }
        photos.push_back(std::move(next));
        std::lock_guard lock(mutex);
        if (generation.load() != job.generation) return;
        cache.photos.swap(photos);
        captured.store(static_cast<std::uint32_t>(cache.photos.size()));
    }

    void run() noexcept {
        for (std::uint64_t i = 0;; ++i) {
            head.wait(i);
            if (head.load() == (stop | i)) return;
            auto& job = queue[i % queue.size()];
            if (job.generation == generation.load()) {
                try { evaluate(job); }
                catch (...) { ++dropped; }
            }
            tail.store(i + 1);
            tail.notify_all();
        }
    }
};

AutoPhotoDocManager::AutoPhotoDocManager(int width, int height)
    : impl_(std::make_unique<Impl>(width, height)) {}
AutoPhotoDocManager::~AutoPhotoDocManager() = default;

bool AutoPhotoDocManager::submit(const cv::Mat& bgr, const TrackerFrame& f, const ArtifactMetrics& optical,
                                const RtLesionMemory& links, WorkflowPhase phase, std::int64_t pts_us) noexcept {
    auto& s = *impl_;
    const auto i = s.head.load();
    auto& job = s.queue[i % s.queue.size()];
    if (i - s.tail.load() >= s.queue.size() || bgr.type() != CV_8UC3 || bgr.size() != job.pixels.size()) {
        ++s.dropped;
        return false;
    }
    job.generation = s.generation.load();
    job.source = {phase, f.frame_index, pts_us};
    job.optical = optical;
    job.size = 0;
    for (std::size_t n = 0; n < std::min<std::size_t>(links.link_count, job.targets.size()); ++n) {
        const auto& link = links.links[n];
        for (const auto& track : f.tracks) {
            if (link.unique_lesion_id && track.id == link.track_id && track.observed &&
                track.state == TrackState::Confirmed) {
                job.targets[job.size++] = {track.box, track.confidence, link.unique_lesion_id};
                break;
            }
        }
    }
    try { bgr.copyTo(job.pixels); }
    catch (...) { ++s.dropped; return false; }
    s.head.store(i + 1);
    s.head.notify_one();
    return true;
}

void AutoPhotoDocManager::reset() {
    std::lock_guard lock(impl_->mutex);
    ++impl_->generation;
    impl_->cache = {};
    impl_->captured.store(0);
    impl_->dropped.store(0);
}

void AutoPhotoDocManager::drain() {
    const auto end = impl_->head.load();
    for (auto i = impl_->tail.load(); i < end; i = impl_->tail.load()) impl_->tail.wait(i);
}

std::uint32_t AutoPhotoDocManager::count() const noexcept { return impl_->captured.load(); }

PhotoSnapshot AutoPhotoDocManager::snapshot() const {
    std::lock_guard lock(impl_->mutex);
    auto result = impl_->cache;
    result.dropped = impl_->dropped.load();
    return result;
}

std::string PhotoSnapshot::json(const WorkflowStats& stats, const std::vector<PhaseStart>& timeline,
                                bool thumbnails) const {
    std::string out = std::format(
        R"({{"schema_version":38,"workflow_phase":{},"effective_withdrawal_sec":{},"autodoc_captured_count":{},)"
        R"("evaluated_frames":{},"dropped_frames":{},"mean_quality":{},"timeline":[)",
        static_cast<int>(stats.phase), stats.effective_withdrawal_sec, photos.size(), evaluated, dropped,
        evaluated ? quality_sum / static_cast<double>(evaluated) : 0);
    for (const auto& t : timeline) {
        if (&t != &timeline.front()) out += ',';
        out += std::format(R"({{"workflow_phase":{},"phase_name":"{}","frame_index":{},"pts_us":{}}})",
            static_cast<int>(t.phase), phase_name(t.phase), t.frame_index, t.pts_us);
    }
    out += R"(],"photos":[)";
    for (const auto& photo : photos) {
        const auto& t = photo.source;
        if (&photo != &photos.front()) out += ',';
        out += std::format(
            R"({{"workflow_phase":{},"phase_name":"{}","frame_index":{},"pts_us":{},"phase_best":{},)"
            R"("quality_score":{},"laplacian_variance":{},"glare_ratio":{},"centeredness":{},"confidence":{},)"
            R"("unique_lesion_id":{},"lesions":[)",
            static_cast<int>(t.phase), phase_name(t.phase), t.frame_index, t.pts_us, photo.phase_best,
            photo.quality_score, photo.laplacian_variance, photo.glare_ratio, photo.centeredness, photo.confidence,
            photo.lesions.empty() ? 0u : photo.lesions.front().unique_lesion_id);
        for (const auto& lesion : photo.lesions) {
            if (&lesion != &photo.lesions.front()) out += ',';
            out += std::format(R"({{"unique_lesion_id":{},"quality_score":{}}})", lesion.unique_lesion_id, lesion.score);
        }
        out += ']';
        if (thumbnails) {
            out += R"(,"thumbnail_png_base64":")";
            out += *photo.png;
            out += '"';
        }
        out += '}';
    }
    return out + "]}";
}

} // namespace rt
