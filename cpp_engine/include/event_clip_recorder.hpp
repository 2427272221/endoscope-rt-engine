#pragma once

#include "ffmpeg_media_io.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace rt {

struct EventClipRecorderConfig {
    std::string directory;
    int width = 0;
    int height = 0;
    double fps = 0;
    int pre_seconds = 5;
    int post_seconds = 2;
    std::size_t max_bytes = 64 * 1024 * 1024;
    std::string audio_config = "1188";
    bool audio_enabled = true;
    // Runs on the writer after final rename, with the owner captured at trigger.
    std::function<void(const std::string&, const std::string&)> on_saved;
};

struct EventClipRecorderStats {
    std::uint64_t clips_saved_count = 0;
    std::string latest_path;
    std::string error;
    std::size_t ring_bytes = 0;
    std::size_t ring_gops = 0;
    std::int64_t earliest_pts_us = -1;
    std::size_t pending_clips = 0;
    std::uint64_t rejected_triggers = 0;
};

// Producer methods (including trigger/close) are externally serialized on the
// media worker; stats alone may run concurrently. File creation, muxing and
// finalization happen only on a dedicated writer. Payloads are copied once on
// append, then shared by history and clips; the encoded bytes are never changed.
// History trims whole IDR GOPs. A GOP exceeding max_bytes is discarded in its
// entirety, then admission waits for the next SPS/PPS-bearing IDR. Short history
// is valid; no decodable IDR means trigger returns false. Normal rejection only
// increments rejected_triggers, never stats.error. Each clip is separately
// capped at max_bytes; at most two clips (collecting/queued/writing) are admitted.
// A post-roll reaching that cap is finalized early, with an explicit error.
// close drains accepted clips, including a partial post-roll at source EOF.
class EventClipRecorder {
public:
    explicit EventClipRecorder(EventClipRecorderConfig config);
    ~EventClipRecorder();
    EventClipRecorder(const EventClipRecorder&) = delete;
    EventClipRecorder& operator=(const EventClipRecorder&) = delete;
    void append_video(const EncodedAccessUnit& packet);
    void append_audio(const EncodedAudioPacket& packet);
    // Only the same owner may extend a collecting clip.
    bool trigger(std::int64_t pts_us, bool extend_active = false, const std::string& case_id = {});
    void close() noexcept;
    EventClipRecorderStats stats() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rt
