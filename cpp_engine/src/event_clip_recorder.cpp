#include "event_clip_recorder.hpp"
#include "h264_sei_codec.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <limits>
#include <iterator>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace rt {
namespace {
using Video = std::shared_ptr<const EncodedAccessUnit>;
using Audio = std::shared_ptr<const EncodedAudioPacket>;
constexpr std::int64_t second = 1000000;
// One predecessor AAC access unit restores the decoder's overlap state. Its
// negative rebased timestamp is removed by the fragmented MP4 edit list.
constexpr std::int64_t aac_preroll_us = 21334;
std::atomic<std::uint64_t> session_id{0};
std::size_t bytes(const EncodedAccessUnit& packet) { return sizeof(packet) + packet.annexb.size(); }
std::size_t bytes(const EncodedAudioPacket& packet) { return sizeof(packet) + packet.data.size(); }
}

struct EventClipRecorder::Impl {
    struct Gop {
        std::vector<Video> video;
        std::size_t bytes = 0;
        std::int64_t start() const { return video.front()->pts_us; }
    };
    struct Clip {
        std::vector<Video> video;
        std::vector<Audio> audio;
        std::size_t bytes = 0;
        std::int64_t end = 0;
        std::uint64_t id = 0;
        std::string case_id;
    };
    EventClipRecorderConfig config;
    std::deque<Gop> gops;
    std::deque<Audio> audio;
    std::size_t ring_bytes = 0;
    std::int64_t last_video = -1;
    std::int64_t last_audio = std::numeric_limits<std::int64_t>::min();
    std::int64_t audio_end = std::numeric_limits<std::int64_t>::min();
    std::optional<Clip> collecting;
    mutable std::mutex mutex;
    std::condition_variable ready;
    std::vector<Clip> jobs;
    EventClipRecorderStats status;
    std::thread writer;
    bool closing = false;
    bool closed = false;
    std::uint64_t next_id = 0;
    const std::string session = std::to_string(std::chrono::system_clock::now().time_since_epoch().count()) +
        "_" + std::to_string(session_id.fetch_add(1));

    explicit Impl(EventClipRecorderConfig value) : config(std::move(value)) {
        if (config.directory.empty() || config.width <= 0 || config.height <= 0 ||
            config.width % 2 || config.height % 2 || !std::isfinite(config.fps) ||
            config.fps <= 0 || config.fps > 1000 || config.pre_seconds < 0 ||
            config.post_seconds < 0 || config.max_bytes == 0)
            throw std::invalid_argument("invalid event clip recorder configuration");
        jobs.reserve(2); // Admission bounds all pending clips, including the EOF tail.
        writer = std::thread(&Impl::run, this);
    }
    ~Impl() { close(); }

    void error(std::string message) {
        std::lock_guard lock(mutex);
        status.error = std::move(message);
    }
    void publish_ring() {
        std::lock_guard lock(mutex);
        status.ring_bytes = ring_bytes;
        status.ring_gops = gops.size();
        status.earliest_pts_us = gops.empty() ? -1 : gops.front().start();
    }
    void drop_audio() {
        ring_bytes -= bytes(*audio.front());
        audio.pop_front();
    }
    void trim_audio() {
        if (gops.empty()) {
            audio.clear();
            ring_bytes = 0;
            return;
        }
        const auto origin = gops.front().start();
        // Retain exactly one AAC packet preceding the oldest video IDR.
        while (audio.size() > 1 && audio[1]->pts_us < origin) drop_audio();
        while (!audio.empty() && audio.front()->pts_us < origin - aac_preroll_us) drop_audio();
    }
    void drop_gop() {
        ring_bytes -= gops.front().bytes;
        gops.pop_front();
        trim_audio();
    }
    void trim() {
        auto cutoff = last_video - static_cast<std::int64_t>(config.pre_seconds) * second;
        // A delayed AAC tail can keep a clip open across subsequent GOPs.
        // Its next manual extension still needs every intervening video frame.
        if (collecting) cutoff = std::min(cutoff, collecting->end);
        while (gops.size() > 1 && gops[1].start() <= cutoff) drop_gop();
        while (ring_bytes > config.max_bytes && !gops.empty()) drop_gop();
        publish_ring();
    }
    void enqueue() {
        if (!collecting) return;
        {
            std::lock_guard lock(mutex);
            jobs.push_back(std::move(*collecting));
        }
        collecting.reset();
        ready.notify_one();
    }
    void finish_if_ready() {
        if (collecting && last_video >= collecting->end &&
            (!config.audio_enabled || audio_end >= collecting->end)) enqueue();
    }
    template<class Packet>
    bool clip_space(const Packet& packet) {
        if (bytes(packet) <= config.max_bytes - collecting->bytes) return true;
        error("event clip reached compressed byte limit; post-roll finalized early");
        enqueue();
        return false;
    }
    void append_video(const EncodedAccessUnit& packet) {
        if (closed) return;
        if (packet.pts_us < 0 || packet.pts_us <= last_video || packet.annexb.empty()) {
            error("invalid event video packet or non-increasing PTS");
            return;
        }
        // Trust the bitstream, not a stale caller-supplied keyframe flag.
        bool idr = false, sps = false, pps = false, vcl = false;
        try {
            for (const auto nal : split_h264_annexb(packet.annexb)) {
                const auto type = nal[0] & 31;
                idr = idr || type == 5;
                sps = sps || type == 7;
                pps = pps || type == 8;
                vcl = vcl || (type >= 1 && type <= 5);
            }
        } catch (const std::exception& exception) {
            error(exception.what());
            return;
        }
        if (!vcl || (idr && (!sps || !pps))) {
            error("event video requires VCL and SPS/PPS on every IDR");
            return;
        }
        last_video = packet.pts_us;
        if (bytes(packet) > config.max_bytes) {
            if (collecting) {
                error("event video packet exceeds compressed byte limit; clip finalized early");
                enqueue();
            } else error("event video packet exceeds compressed byte limit");
            gops.clear();
            audio.clear();
            ring_bytes = 0;
            publish_ring();
            return;
        }
        const bool keep_clip = collecting && packet.pts_us <= collecting->end;
        if (gops.empty() && !idr && !keep_clip) { finish_if_ready(); return; }
        auto owned = std::make_shared<EncodedAccessUnit>(packet);
        owned->keyframe = idr;
        if (keep_clip && clip_space(packet)) {
            collecting->video.push_back(owned);
            collecting->bytes += bytes(packet);
        }
        const bool first_idr = idr && gops.empty();
        if (idr) gops.emplace_back();
        if (!gops.empty()) {
            gops.back().video.push_back(owned);
            gops.back().bytes += bytes(packet);
            ring_bytes += bytes(packet);
            if (first_idr) {
                trim_audio();
                // Priming arriving before the IDR must not evict the IDR itself.
                while (ring_bytes > config.max_bytes && !audio.empty()) drop_audio();
            }
        }
        trim();
        finish_if_ready();
    }
    void append_audio(const EncodedAudioPacket& packet) {
        if (closed || !config.audio_enabled) return;
        const auto duration = (static_cast<std::int64_t>(packet.duration_samples) * second + 47999) / 48000;
        if (packet.data.empty() || packet.duration_samples <= 0 || packet.pts_us <= last_audio ||
            packet.pts_us > std::numeric_limits<std::int64_t>::max() - duration) {
            error("invalid event AAC packet or non-increasing PTS");
            return;
        }
        last_audio = packet.pts_us;
        audio_end = packet.pts_us + duration;
        const bool keep_clip = collecting && packet.pts_us >= collecting->video.front()->pts_us - aac_preroll_us &&
            packet.pts_us < collecting->end;
        const bool keep_ring = gops.empty() || packet.pts_us >= gops.front().start() - aac_preroll_us;
        if (!keep_clip && !keep_ring) { finish_if_ready(); return; }
        if (bytes(packet) > config.max_bytes) {
            if (collecting) {
                error("event AAC packet exceeds compressed byte limit; clip finalized early");
                enqueue();
            } else error("event AAC packet exceeds compressed byte limit");
            return;
        }
        auto owned = std::make_shared<EncodedAudioPacket>(packet);
        if (keep_clip && clip_space(packet)) {
            collecting->audio.push_back(owned);
            collecting->bytes += bytes(packet);
        }
        if (keep_ring) {
            audio.push_back(owned);
            ring_bytes += bytes(packet);
            while (gops.empty() && ring_bytes > config.max_bytes) drop_audio();
        }
        trim();
        finish_if_ready();
    }
    bool reject() {
        std::lock_guard lock(mutex);
        ++status.rejected_triggers;
        return false;
    }
    bool trigger(std::int64_t pts_us, bool extend_active, const std::string& case_id) {
        if (closed) return reject();
        if (gops.empty() || pts_us < gops.front().start() || pts_us > last_video ||
            pts_us > std::numeric_limits<std::int64_t>::max() - static_cast<std::int64_t>(config.post_seconds) * second)
            return reject();
        if (collecting) {
            if (!extend_active || collecting->case_id != case_id) return reject();
            const auto end = pts_us + static_cast<std::int64_t>(config.post_seconds) * second;
            if (end <= collecting->end) return true;
            collecting->end = end;
            // AAC can delay finalization beyond the old video end. Recover any
            // intervening packets from the ring before extending the live tail.
            for (const auto& gop : gops) for (const auto& packet : gop.video) {
                if (packet->pts_us <= collecting->video.back()->pts_us || packet->pts_us > collecting->end) continue;
                if (!clip_space(*packet)) return reject();
                collecting->video.push_back(packet);
                collecting->bytes += bytes(*packet);
            }
            for (const auto& packet : audio) {
                if ((!collecting->audio.empty() && packet->pts_us <= collecting->audio.back()->pts_us) ||
                    packet->pts_us < collecting->video.front()->pts_us - aac_preroll_us || packet->pts_us >= collecting->end) continue;
                if (!clip_space(*packet)) return reject();
                collecting->audio.push_back(packet);
                collecting->bytes += bytes(*packet);
            }
            finish_if_ready();
            return true;
        }
        {
            std::lock_guard lock(mutex);
            if (status.pending_clips >= 2) {
                ++status.rejected_triggers;
                return false;
            }
        }
        const auto cutoff = pts_us - static_cast<std::int64_t>(config.pre_seconds) * second;
        auto first = gops.begin();
        while (std::next(first) != gops.end() && std::next(first)->start() <= cutoff) ++first;
        Clip clip;
        clip.end = pts_us + static_cast<std::int64_t>(config.post_seconds) * second;
        clip.case_id = case_id;
        clip.id = ++next_id;
        for (auto it = first; it != gops.end(); ++it) {
            for (const auto& packet : it->video) {
                if (packet->pts_us > clip.end) break;
                clip.video.push_back(packet);
                clip.bytes += bytes(*packet);
            }
        }
        const auto origin = clip.video.front()->pts_us;
        for (const auto& packet : audio) {
            if (packet->pts_us >= origin - aac_preroll_us && packet->pts_us < clip.end) {
                clip.audio.push_back(packet);
                clip.bytes += bytes(*packet);
            }
        }
        // The snapshot is a subset of the bounded ring, so it always fits.
        {
            std::lock_guard lock(mutex);
            ++status.pending_clips;
        }
        collecting = std::move(clip);
        finish_if_ready();
        return true;
    }
    void write_clip(const Clip& clip) {
        std::filesystem::create_directories(config.directory);
        const auto path = std::filesystem::path(config.directory) /
            ("event_" + session + "_" + std::to_string(clip.id) + ".mp4");
        const auto temporary = path.string() + ".part";
        try {
            FMP4EncodedMuxer muxer;
            // No empty advertised audio track when EOF arrives before any AAC.
            muxer.open(temporary, config.width, config.height, config.fps, *clip.video.front(),
                       config.audio_enabled && !clip.audio.empty(), config.audio_config);
            std::size_t v = 0, a = 0;
            while (v < clip.video.size() || a < clip.audio.size()) {
                if (v < clip.video.size() && (a == clip.audio.size() || clip.video[v]->pts_us <= clip.audio[a]->pts_us))
                    muxer.append_video(*clip.video[v++]);
                else muxer.append_audio(*clip.audio[a++]);
            }
            muxer.finish();
            std::filesystem::rename(temporary, path);
        } catch (...) {
            std::error_code ignored;
            std::filesystem::remove(temporary, ignored);
            throw;
        }
        const auto saved_path = path.string();
        {
            std::lock_guard lock(mutex);
            ++status.clips_saved_count;
            status.latest_path = saved_path;
        }
        if (config.on_saved) config.on_saved(clip.case_id, saved_path);
    }
    void run() noexcept {
        while (true) {
            Clip clip;
            {
                std::unique_lock lock(mutex);
                ready.wait(lock, [this] { return closing || !jobs.empty(); });
                if (jobs.empty()) return;
                clip = std::move(jobs.front());
                jobs.erase(jobs.begin());
            }
            try { write_clip(clip); }
            catch (const std::exception& exception) { error(exception.what()); }
            catch (...) { error("unknown event clip writer failure"); }
            std::lock_guard lock(mutex);
            --status.pending_clips;
        }
    }
    void close() noexcept {
        if (closed) return;
        closed = true;
        enqueue();
        {
            std::lock_guard lock(mutex);
            closing = true;
        }
        ready.notify_one();
        if (writer.joinable()) writer.join();
        gops.clear();
        audio.clear();
        ring_bytes = 0;
        publish_ring();
    }
};

EventClipRecorder::EventClipRecorder(EventClipRecorderConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}
EventClipRecorder::~EventClipRecorder() = default;
void EventClipRecorder::append_video(const EncodedAccessUnit& packet) { impl_->append_video(packet); }
void EventClipRecorder::append_audio(const EncodedAudioPacket& packet) { impl_->append_audio(packet); }
bool EventClipRecorder::trigger(std::int64_t pts_us, bool extend_active, const std::string& case_id) {
    return impl_->trigger(pts_us, extend_active, case_id);
}
void EventClipRecorder::close() noexcept { impl_->close(); }
EventClipRecorderStats EventClipRecorder::stats() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->status;
}

}  // namespace rt
