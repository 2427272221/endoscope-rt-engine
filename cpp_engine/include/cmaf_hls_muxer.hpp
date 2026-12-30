#pragma once

#include "ffmpeg_media_io.hpp"

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace rt {
// In-memory, GOP-aligned fragmented MP4 HLS. The caller serializes all calls.
// open reads SPS/PPS from first_video but does not append that access unit.
// Resources are owning snapshots; an empty vector means not yet available (or
// an unknown/evicted name). Only completed segments enter the six-item window.
// TARGETDURATION is fixed at open from the encoder's ceil(fps)-frame GOP plus
// AAC padding margin (normally 2 seconds). Longer GOPs/tails are rejected before
// publication; callers must reopen on a source-clock discontinuity.
class CmafHlsMuxer {
public:
    CmafHlsMuxer();
    ~CmafHlsMuxer();
    CmafHlsMuxer(const CmafHlsMuxer&) = delete;
    CmafHlsMuxer& operator=(const CmafHlsMuxer&) = delete;
    void open(int width, int height, double fps, const EncodedAccessUnit& first_video,
              bool audio_enabled = true, std::string_view audio_config = "1188");
    // Both inputs are independently encoded SPS/PPS-bearing IDRs at one PTS.
    // Low dimensions are 2*max(1,width/4) by 2*max(1,height/4): even half,
    // rounded down, with a minimum of two pixels. Neither first AU is appended.
    void open_variants(int width, int height, double fps,
                       const EncodedAccessUnit& high_first, const EncodedAccessUnit& low_first,
                       bool audio_enabled = true, std::string_view audio_config = "1188");
    // Dual mode requires paired calls; PTS and actual IDR status must match.
    void append_video(const EncodedAccessUnit& high, const EncodedAccessUnit& low);
    void append_video(const EncodedAccessUnit& packet);
    void append_audio(const EncodedAudioPacket& packet);
    void finish();
    std::vector<std::uint8_t> resource(std::string_view name) const;
    // Immutable storage can outlive eviction/reopen; lookup does not copy bytes.
    std::shared_ptr<const std::vector<std::uint8_t>> shared_resource(std::string_view name) const;
    // Zero before open, one for legacy open(), two for open_variants().
    std::uint64_t variant_count() const;
    std::uint64_t active_segments() const;
    // Sequence of the newest published segment; zero before the first segment.
    std::uint64_t sequence() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace rt
