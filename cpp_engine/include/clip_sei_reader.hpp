#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace rt {

struct ClipSeiFrame {
    double pts_sec = 0;
    std::string metadata_json;
};

struct ClipSeiTimeline {
    int width = 0;
    int height = 0;
    double duration_seconds = -1;
    std::vector<ClipSeiFrame> frames;
};

// Demuxes only encoded H.264 packets. Throws on unreadable/non-video files;
// malformed or foreign SEI and packets without PTS are omitted.
ClipSeiTimeline read_clip_sei(const std::filesystem::path& path);
std::string clip_sei_timeline_json(const ClipSeiTimeline& timeline, std::string_view filename);

}  // namespace rt
