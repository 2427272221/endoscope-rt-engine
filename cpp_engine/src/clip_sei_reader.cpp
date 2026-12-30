#include "clip_sei_reader.hpp"
#include "clip_sei_json.hpp"
#include "h264_sei_codec.hpp"

extern "C" {
#include <libavformat/avformat.h>
}

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace rt {
ClipSeiTimeline read_clip_sei(const std::filesystem::path& path) {
    ClipSeiTimeline result;
    AVFormatContext* format = nullptr;
    const auto utf8 = path.u8string();
    const std::string filename(reinterpret_cast<const char*>(utf8.data()), utf8.size());
    AVDictionary* options = nullptr;
    av_dict_set(&options, "protocol_whitelist", "file,pipe", 0);
    const int opened = avformat_open_input(&format, filename.c_str(), av_find_input_format("mov"), &options);
    av_dict_free(&options);
    if (opened < 0) throw std::invalid_argument("Cannot open recorded clip");
    struct FormatCloser { AVFormatContext*& value; ~FormatCloser() { avformat_close_input(&value); } } closer{format};
    // MP4 codec parameters and edit-list-adjusted start_time come from headers.
    // Do not call find_stream_info: it may decode frames while probing.
    const int video = av_find_best_stream(format, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (video < 0) throw std::invalid_argument("Recorded clip has no video stream");
    const auto* stream = format->streams[video];
    result.width = stream->codecpar->width;
    result.height = stream->codecpar->height;
    const double time_base = av_q2d(stream->time_base);
    if (stream->duration != AV_NOPTS_VALUE && stream->duration >= 0)
        result.duration_seconds = stream->duration * time_base;
    else if (format->duration != AV_NOPTS_VALUE && format->duration >= 0)
        result.duration_seconds = static_cast<double>(format->duration) / AV_TIME_BASE;
    if (stream->codecpar->codec_id != AV_CODEC_ID_H264) return result;
    unsigned length_size = 4;
    if (stream->codecpar->extradata_size >= 5 && stream->codecpar->extradata[0] == 1)
        length_size = (stream->codecpar->extradata[4] & 3) + 1;
    AVPacket* packet = av_packet_alloc();
    if (!packet) throw std::bad_alloc();
    struct PacketCloser { AVPacket*& value; ~PacketCloser() { av_packet_free(&value); } } packet_closer{packet};
    std::int64_t first = AV_NOPTS_VALUE;
    while (av_read_frame(format, packet) >= 0) {
        if (packet->stream_index == video && packet->pts != AV_NOPTS_VALUE) {
            first = first == AV_NOPTS_VALUE ? packet->pts : std::min(first, packet->pts);
            try {
                auto records = H264SeiCodec::extract_sei_from_avcc(
                    {packet->data, static_cast<std::size_t>(packet->size)}, length_size);
                for (auto& json : records) {
                    try {
                        std::string_view remaining(json);
                        const auto document = clip_detail::json_value(remaining);
                        clip_detail::json_space(remaining);
                        if (!remaining.empty() || document.empty() || document.front() != '{') continue;
                        const auto telemetry = clip_detail::json_member(document, "telemetry");
                        if (telemetry.empty() || telemetry.front() != '{') continue;
                        result.frames.push_back({packet->pts * time_base, std::move(json)});
                    } catch (const std::invalid_argument&) { /* Not a valid recorded observation. */ }
                }
            } catch (const std::invalid_argument&) { /* Malformed NAL/SEI packet. */ }
        }
        av_packet_unref(packet);
    }
    const auto origin = stream->start_time != AV_NOPTS_VALUE ? stream->start_time : first;
    if (origin != AV_NOPTS_VALUE) {
        const double start = origin * time_base;
        for (auto& frame : result.frames) frame.pts_sec -= start;
        // Edit-list preroll is not visible on the HTML video playback timeline.
        std::erase_if(result.frames, [](const auto& frame) { return !std::isfinite(frame.pts_sec) || frame.pts_sec < 0; });
    }
    std::stable_sort(result.frames.begin(), result.frames.end(),
        [](const auto& left, const auto& right) { return left.pts_sec < right.pts_sec; });
    return result;
}

std::string clip_sei_timeline_json(const ClipSeiTimeline& timeline, std::string_view filename) {
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << std::setprecision(std::numeric_limits<double>::max_digits10);
    output << "{\"filename\":\"";
    constexpr char hex[] = "0123456789abcdef";
    for (const unsigned char c : filename) {
        if (c == '"' || c == '\\') output << '\\' << static_cast<char>(c);
        else if (c < 32) output << "\\u00" << hex[c >> 4] << hex[c & 15];
        else output << static_cast<char>(c);
    }
    output << "\",\"width\":" << timeline.width << ",\"height\":" << timeline.height << ",\"duration_seconds\":";
    if (std::isfinite(timeline.duration_seconds) && timeline.duration_seconds >= 0) output << timeline.duration_seconds;
    else output << "null";
    output << ",\"frames\":[";
    bool comma = false;
    for (const auto& frame : timeline.frames) {
        if (comma) output << ',';
        comma = true;
        output << "{\"pts_sec\":" << frame.pts_sec << ",\"metadata\":" << frame.metadata_json << '}';
    }
    output << "]}";
    return output.str();
}
}  // namespace rt
