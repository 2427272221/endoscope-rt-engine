#include "cmaf_hls_muxer.hpp"
#include "h264_sei_codec.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/error.h>
#include <libavutil/mem.h>
}

#include <algorithm>
#include <charconv>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <deque>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace rt {
namespace {
constexpr AVRational kUs{1, 1000000};
constexpr AVRational kAudio{1, 48000};
using Bytes = std::vector<std::uint8_t>;
using Snapshot = std::shared_ptr<const Bytes>;
void check(int result, const char* operation) {
    if (result >= 0) return;
    char error[AV_ERROR_MAX_STRING_SIZE]{};
    av_strerror(result, error, sizeof(error));
    throw std::runtime_error(std::string(operation) + ": " + error);
}
struct PacketDeleter { void operator()(AVPacket* p) const { av_packet_free(&p); } };
using Packet = std::unique_ptr<AVPacket, PacketDeleter>;
struct Queued {
    Packet packet;
    std::int64_t pts_us;
};
std::uint32_t be32(const std::uint8_t* p) {
    return (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) |
           (std::uint32_t(p[2]) << 8) | p[3];
}
unsigned hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    throw std::invalid_argument("non-hex AAC AudioSpecificConfig");
}
void extradata(AVCodecParameters* codec, const Bytes& bytes) {
    codec->extradata = static_cast<std::uint8_t*>(av_mallocz(bytes.size() + AV_INPUT_BUFFER_PADDING_SIZE));
    if (!codec->extradata) throw std::bad_alloc();
    std::copy(bytes.begin(), bytes.end(), codec->extradata);
    codec->extradata_size = static_cast<int>(bytes.size());
}
}  // namespace

struct CmafHlsMuxer::Impl {
    struct Segment { std::uint64_t sequence; double duration; Snapshot bytes; };
    AVFormatContext* format = nullptr;
    AVIOContext* io = nullptr;
    AVStream* video = nullptr;
    AVStream* audio = nullptr;
    Bytes output;
    Bytes init_bytes;
    Snapshot init, playlist;
    std::deque<Segment> segments;
    std::deque<Queued> videos, audios;
    std::int64_t origin = 0, nominal_duration = 0, segment_start = 0;
    std::int64_t video_pts = AV_NOPTS_VALUE, audio_pts = AV_NOPTS_VALUE;
    std::int64_t audio_end_us = AV_NOPTS_VALUE;
    std::deque<std::int64_t> boundaries;
    std::uint64_t next_sequence = 0;
    std::int64_t target_duration = 2;
    bool finished = false;

    ~Impl() {
        // Custom AVIO is ours, never avio_close(p): there is no URLContext.
        if (format) { format->pb = nullptr; avformat_free_context(format); }
        if (io) { av_freep(&io->buffer); avio_context_free(&io); }
    }
#if LIBAVFORMAT_VERSION_MAJOR >= 61
    static int write_bytes(void* opaque, const std::uint8_t* bytes, int size) noexcept {
#else
    static int write_bytes(void* opaque, std::uint8_t* bytes, int size) noexcept {
#endif
        auto& self = *static_cast<Impl*>(opaque);
        try { self.output.insert(self.output.end(), bytes, bytes + size); }
        catch (...) { return AVERROR(ENOMEM); }
        return size;
    }
    void flush_io() {
        avio_flush(io);
        check(io->error, "write in-memory CMAF bytes");
    }
    void update_playlist() {
        std::ostringstream text;
        text.imbue(std::locale::classic());
        text << "#EXTM3U\n#EXT-X-VERSION:7\n#EXT-X-TARGETDURATION:"
             << target_duration
             << "\n#EXT-X-MEDIA-SEQUENCE:" << (segments.empty() ? next_sequence : segments.front().sequence)
             << "\n#EXT-X-INDEPENDENT-SEGMENTS\n#EXT-X-MAP:URI=\"init.mp4\"\n";
        text << std::fixed << std::setprecision(6);
        for (const auto& segment : segments)
            text << "#EXTINF:" << segment.duration << ",\nseg_" << segment.sequence << ".m4s\n";
        if (finished) text << "#EXT-X-ENDLIST\n";
        const auto value = text.str();
        playlist = std::make_shared<const Bytes>(value.begin(), value.end());
    }
    Bytes collect() {
        flush_io();
        std::size_t media_begin = output.size(), media_end = 0;
        bool new_init = false;
        for (std::size_t offset = 0; offset < output.size();) {
            if (output.size() - offset < 8) throw std::runtime_error("truncated CMAF output box");
            std::uint64_t size = be32(output.data() + offset);
            std::size_t header = 8;
            if (size == 1) {
                if (output.size() - offset < 16) throw std::runtime_error("truncated CMAF extended box");
                size = (std::uint64_t(be32(output.data() + offset + 8)) << 32) | be32(output.data() + offset + 12);
                header = 16;
            }
            if (size < header || size > output.size() - offset) throw std::runtime_error("invalid CMAF output box size");
            const auto* type = output.data() + offset + 4;
            if (!std::memcmp(type, "ftyp", 4) || !std::memcmp(type, "moov", 4)) {
                init_bytes.insert(init_bytes.end(), output.begin() + offset, output.begin() + offset + size);
                new_init = new_init || !std::memcmp(type, "moov", 4);
            } else if (!std::memcmp(type, "moof", 4) || !std::memcmp(type, "mdat", 4)) {
                media_begin = std::min(media_begin, offset);
                media_end = offset + static_cast<std::size_t>(size);
            }
            offset += static_cast<std::size_t>(size);
        }
        Bytes media;
        if (media_end) {
            output.resize(media_end);
            if (media_begin) output.erase(output.begin(), output.begin() + media_begin);
            media.swap(output);
        } else {
            output.clear();
        }
        if (new_init) {
            init = std::make_shared<const Bytes>(std::move(init_bytes));
            update_playlist();
        }
        return media;
    }
    Queued make_packet(const Bytes& bytes, std::int64_t pts_us, std::int64_t duration,
                       AVRational duration_base, AVStream* stream, bool keyframe) {
        if (bytes.empty() || bytes.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("invalid CMAF packet size");
        Packet packet(av_packet_alloc());
        if (!packet) throw std::bad_alloc();
        check(av_new_packet(packet.get(), static_cast<int>(bytes.size())), "allocate CMAF packet");
        std::copy(bytes.begin(), bytes.end(), packet->data);
        packet->pts = packet->dts = av_rescale_q(pts_us - origin, kUs, stream->time_base);
        packet->duration = std::max<std::int64_t>(1, av_rescale_q(duration, duration_base, stream->time_base));
        packet->stream_index = stream->index;
        if (keyframe) packet->flags |= AV_PKT_FLAG_KEY;
        return {std::move(packet), pts_us};
    }
    void seal(std::int64_t end_us) {
        if (videos.empty() || videos.front().pts_us >= end_us) return;
        if ((end_us - segment_start) / 1000000.0 > target_duration)
            throw std::invalid_argument("CMAF GOP exceeds fixed HLS target duration");
        // The mov muxer buffers samples per track. Non-interleaved writes avoid
        // an interleaver retaining a packet across our explicit GOP flush.
        while (!videos.empty() && videos.front().pts_us < end_us) {
            auto& current = videos.front();
            if (videos.size() > 1)
                current.packet->duration = std::max<std::int64_t>(1,
                    av_rescale_q(videos[1].pts_us - current.pts_us, kUs, video->time_base));
            check(av_write_frame(format, current.packet.get()), "write CMAF video sample");
            videos.pop_front();
        }
        while (!audios.empty() && audios.front().pts_us < end_us) {
            check(av_write_frame(format, audios.front().packet.get()), "write CMAF AAC sample");
            audios.pop_front();
        }
        // delay_moov emits the edit-list-bearing init on its first flush. A
        // second flush emits that first fragment; subsequent empty flushes do
        // nothing. Retaining negative AAC priming PTS lets the edit list trim it
        // without shifting the video source timeline.
        check(av_write_frame(format, nullptr), "flush CMAF fragment");
        check(av_write_frame(format, nullptr), "flush initial CMAF fragment");
        auto bytes = collect();
        if (bytes.empty()) throw std::runtime_error("CMAF muxer emitted no GOP fragment");
        segments.push_back({next_sequence++, (end_us - segment_start) / 1000000.0,
                            std::make_shared<const Bytes>(std::move(bytes))});
        if (segments.size() > 6) segments.pop_front();
        segment_start = end_us;
        update_playlist();
    }
    void seal_ready(bool draining = false) {
        // An AAC encoder can retain more than one GOP when callers request
        // very short GOPs. Only its monotonic packet-start watermark proves
        // that no later AAC packet belongs before a queued IDR boundary.
        while (!boundaries.empty() && (draining || !audio ||
               (audio_pts != AV_NOPTS_VALUE && audio_pts >= boundaries.front()))) {
            seal(boundaries.front());
            boundaries.pop_front();
        }
    }
    void require_open() const {
        if (finished) throw std::logic_error("CMAF muxer is finished");
    }
};

CmafHlsMuxer::CmafHlsMuxer() = default;
CmafHlsMuxer::~CmafHlsMuxer() = default;
void CmafHlsMuxer::open(int width, int height, double fps, const EncodedAccessUnit& first_video,
                        bool audio_enabled, std::string_view audio_config) {
    if (width <= 0 || height <= 0 || !std::isfinite(fps) || fps <= 0 || fps > 1000)
        throw std::invalid_argument("invalid CMAF configuration");
    Bytes sps, pps;
    bool idr = false;
    for (const auto nal : split_h264_annexb(first_video.annexb)) {
        const auto type = nal[0] & 31;
        if (type == 7) sps.assign(nal.begin(), nal.end());
        if (type == 8) pps.assign(nal.begin(), nal.end());
        idr = idr || type == 5;
    }
    if (!idr || sps.empty() || pps.empty())
        throw std::invalid_argument("CMAF must start at SPS/PPS-bearing IDR");
    auto next = std::make_unique<Impl>();
    check(avformat_alloc_output_context2(&next->format, nullptr, "mp4", nullptr), "allocate CMAF muxer");
    if (!next->format) throw std::bad_alloc();
    next->format->flags |= AVFMT_FLAG_CUSTOM_IO;
    next->format->avoid_negative_ts = AVFMT_AVOID_NEG_TS_DISABLED;
    auto* buffer = static_cast<unsigned char*>(av_malloc(32768));
    if (!buffer) throw std::bad_alloc();
    next->io = avio_alloc_context(buffer, 32768, 1, next.get(), nullptr, &Impl::write_bytes, nullptr);
    if (!next->io) { av_free(buffer); throw std::bad_alloc(); }
    next->io->seekable = 0;
    next->format->pb = next->io;
    next->video = avformat_new_stream(next->format, nullptr);
    if (!next->video) throw std::bad_alloc();
    auto* video = next->video->codecpar;
    next->video->time_base = kUs;
    next->video->avg_frame_rate = av_d2q(fps, 1001000);
    video->codec_type = AVMEDIA_TYPE_VIDEO;
    video->codec_id = AV_CODEC_ID_H264;
    video->width = width;
    video->height = height;
    video->format = AV_PIX_FMT_YUV420P;
    Bytes extra{0, 0, 0, 1};
    extra.insert(extra.end(), sps.begin(), sps.end());
    extra.insert(extra.end(), {0, 0, 0, 1});
    extra.insert(extra.end(), pps.begin(), pps.end());
    extradata(video, extra);
    if (audio_enabled) {
        if (audio_config.size() < 4 || audio_config.size() > 128 || audio_config.size() % 2)
            throw std::invalid_argument("invalid AAC AudioSpecificConfig");
        Bytes config(audio_config.size() / 2);
        for (std::size_t i = 0; i < config.size(); ++i)
            config[i] = static_cast<std::uint8_t>((hex_digit(audio_config[i * 2]) << 4) | hex_digit(audio_config[i * 2 + 1]));
        next->audio = avformat_new_stream(next->format, nullptr);
        if (!next->audio) throw std::bad_alloc();
        next->audio->time_base = kAudio;
        auto* audio = next->audio->codecpar;
        audio->codec_type = AVMEDIA_TYPE_AUDIO;
        audio->codec_id = AV_CODEC_ID_AAC;
        audio->sample_rate = 48000;
        av_channel_layout_default(&audio->ch_layout, 1);
        audio->frame_size = 1024;
        extradata(audio, config);
    }
    next->origin = next->segment_start = first_video.pts_us;
    next->nominal_duration = static_cast<std::int64_t>(std::llround(1000000.0 / fps));
    // The encoder uses ceil(fps) frames per GOP. Reserve room for AAC tail
    // padding, and never change TARGETDURATION after publishing a playlist.
    next->target_duration = std::max<std::int64_t>(2,
        static_cast<std::int64_t>(std::ceil(std::ceil(fps) / fps + 2048.0 / 48000)));
    AVDictionary* options = nullptr;
    av_dict_set(&options, "movflags", "+cmaf+frag_custom+empty_moov+delay_moov+default_base_moof+skip_trailer", 0);
    av_dict_set(&options, "use_editlist", "1", 0);
    const auto result = avformat_write_header(next->format, &options);
    av_dict_free(&options);
    check(result, "write CMAF header");
    next->collect();
    impl_ = std::move(next);
}
void CmafHlsMuxer::append_video(const EncodedAccessUnit& packet) {
    if (!impl_) throw std::logic_error("CMAF muxer is not open");
    auto& self = *impl_;
    self.require_open();
    bool idr = false;
    for (const auto nal : split_h264_annexb(packet.annexb)) idr = idr || (nal[0] & 31) == 5;
    if (idr != packet.keyframe) throw std::invalid_argument("CMAF keyframe flag does not match H.264 NALs");
    if ((self.video_pts == AV_NOPTS_VALUE && (!idr || packet.pts_us != self.origin)) ||
        (self.video_pts != AV_NOPTS_VALUE && packet.pts_us <= self.video_pts))
        throw std::invalid_argument("invalid CMAF video timeline");
    const auto group_start = self.boundaries.empty() ? self.segment_start : self.boundaries.back();
    const auto group_end = packet.pts_us + (idr && self.video_pts != AV_NOPTS_VALUE ? 0 : self.nominal_duration);
    if ((group_end - group_start) / 1000000.0 > self.target_duration)
        throw std::invalid_argument("CMAF GOP exceeds fixed HLS target duration");
    // Recovery/preview consumers may request an IDR every frame. A six-item
    // window must represent seconds of media, not six such frames: retain
    // complete short GOPs together until an IDR reaches one source second.
    // Queue selected boundaries independently of the delayed AAC watermark.
    if (idr && self.video_pts != AV_NOPTS_VALUE && packet.pts_us - group_start >= 1000000)
        self.boundaries.push_back(packet.pts_us);
    self.videos.push_back(self.make_packet(packet.annexb, packet.pts_us, self.nominal_duration, kUs, self.video, idr));
    self.video_pts = packet.pts_us;
    self.seal_ready();
}
void CmafHlsMuxer::append_audio(const EncodedAudioPacket& packet) {
    if (!impl_ || !impl_->audio) throw std::logic_error("CMAF audio is not open");
    auto& self = *impl_;
    self.require_open();
    if (packet.duration_samples <= 0 || (self.audio_pts != AV_NOPTS_VALUE && packet.pts_us <= self.audio_pts) ||
        (self.next_sequence && packet.pts_us < self.segment_start))
        throw std::invalid_argument("invalid CMAF audio timeline");
    self.audios.push_back(self.make_packet(packet.data, packet.pts_us, packet.duration_samples, kAudio, self.audio, true));
    self.audio_pts = packet.pts_us;
    self.audio_end_us = packet.pts_us + av_rescale_q(packet.duration_samples, kAudio, kUs);
    self.seal_ready();
}
void CmafHlsMuxer::finish() {
    if (!impl_ || impl_->finished) return;
    auto& self = *impl_;
    self.seal_ready(true);
    if (!self.videos.empty()) {
        auto end = self.videos.back().pts_us + self.nominal_duration;
        // A short-GOP boundary may already have consumed the final AAC packet
        // even though its samples extend beyond the trailing video interval.
        if (self.audio_end_us != AV_NOPTS_VALUE) end = std::max(end, self.audio_end_us);
        self.seal(end);
    }
    check(av_write_trailer(self.format), "finish CMAF stream");
    self.collect();
    self.finished = true;
    if (self.init) self.update_playlist();
}
std::shared_ptr<const std::vector<std::uint8_t>> CmafHlsMuxer::shared_resource(std::string_view name) const {
    if (!impl_) return {};
    if (name == "init.mp4") return impl_->init;
    if (name == "stream.m3u8") return impl_->playlist;
    if (!name.starts_with("seg_") || !name.ends_with(".m4s")) return {};
    name.remove_prefix(4);
    name.remove_suffix(4);
    if (name.empty() || (name.size() > 1 && name.front() == '0')) return {};
    std::uint64_t sequence = 0;
    const auto result = std::from_chars(name.data(), name.data() + name.size(), sequence);
    if (result.ec != std::errc{} || result.ptr != name.data() + name.size()) return {};
    for (const auto& segment : impl_->segments) if (segment.sequence == sequence) return segment.bytes;
    return {};
}
std::vector<std::uint8_t> CmafHlsMuxer::resource(std::string_view name) const {
    const auto snapshot = shared_resource(name);
    return snapshot ? *snapshot : Bytes{};
}
std::uint64_t CmafHlsMuxer::active_segments() const { return impl_ ? impl_->segments.size() : 0; }
std::uint64_t CmafHlsMuxer::sequence() const { return impl_ && impl_->next_sequence ? impl_->next_sequence - 1 : 0; }
}  // namespace rt
