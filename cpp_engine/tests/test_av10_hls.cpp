#include "cmaf_hls_muxer.hpp"
#include "h264_sei_codec.hpp"
#include "media_output_worker.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/mem.h>
}

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <future>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Bytes = std::vector<std::uint8_t>;
constexpr std::int64_t kOrigin = 7000000;
constexpr AVRational kUs{1, 1000000};
void require(bool condition, const char* message) { if (!condition) throw std::runtime_error(message); }
std::string text(const Bytes& bytes) { return {bytes.begin(), bytes.end()}; }
std::uint32_t be32(const std::uint8_t* p) {
    return (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) | (std::uint32_t(p[2]) << 8) | p[3];
}
std::vector<std::string> box_types(const Bytes& bytes) {
    std::vector<std::string> result;
    for (std::size_t offset = 0; offset < bytes.size();) {
        require(bytes.size() - offset >= 8, "HLS returned a truncated MP4 box");
        std::uint64_t size = be32(bytes.data() + offset);
        std::size_t header = 8;
        if (size == 1) {
            require(bytes.size() - offset >= 16, "HLS returned a truncated extended MP4 box");
            size = (std::uint64_t(be32(bytes.data() + offset + 8)) << 32) | be32(bytes.data() + offset + 12);
            header = 16;
        }
        require(size >= header && size <= bytes.size() - offset, "HLS MP4 box extends outside resource");
        result.emplace_back(reinterpret_cast<const char*>(bytes.data() + offset + 4), 4);
        offset += static_cast<std::size_t>(size);
    }
    return result;
}
bool cmaf_brand(const Bytes& init) {
    if (init.size() < 20 || std::memcmp(init.data() + 4, "ftyp", 4)) return false;
    const auto size = be32(init.data());
    if (size > init.size() || size < 20) return false;
    for (std::size_t offset = 16; offset + 4 <= size; offset += 4)
        if (!std::memcmp(init.data() + offset, "cmfc", 4)) return true;
    return false;
}
struct Fixture {
    std::vector<rt::EncodedAccessUnit> video;
    std::vector<rt::EncodedAudioPacket> audio;
    std::string audio_config;
};
Fixture fixture() {
    Fixture result;
    rt::H264StreamEncoder encoder;
    encoder.open(64, 48, 4);
    cv::Mat frame(48, 64, CV_8UC3);
    for (int i = 0; i < 33; ++i) {
        frame.setTo(cv::Scalar(i * 7 % 256, i * 11 % 256, i * 19 % 256));
        if (i % 4 == 0) encoder.request_keyframe();
        result.video.push_back(encoder.encode(frame, kOrigin + i * 250000));
        require(result.video.back().keyframe == (i % 4 == 0), "HLS fixture requires exact IDR GOPs");
    }
    rt::AACStreamEncoder aac;
    aac.open();
    result.audio_config = aac.config_hex();
    std::vector<float> pcm(12000);
    // Two full GOPs plus one trailing video frame, with audible non-silent PCM.
    for (int i = 0; i < 9; ++i) {
        for (std::size_t j = 0; j < pcm.size(); ++j)
            pcm[j] = static_cast<float>(0.2 * std::sin(2 * 3.141592653589793 * 440 * (i * pcm.size() + j) / 48000.0));
        auto packets = aac.encode(pcm, kOrigin + i * 250000);
        for (auto& packet : packets) result.audio.push_back(std::move(packet));
    }
    auto tail = aac.flush();
    for (auto& packet : tail) result.audio.push_back(std::move(packet));
    require(!result.audio.empty() && result.audio.front().pts_us < kOrigin,
            "AAC fixture must preserve encoder priming for HLS rebase coverage");
    return result;
}

// Real libavformat/libavcodec consumer using seekable memory, not a temporary file.
struct MemoryInput {
    const Bytes& bytes;
    std::size_t position = 0;
    AVIOContext* io = nullptr;
    AVFormatContext* format = nullptr;
    explicit MemoryInput(const Bytes& source) : bytes(source) {}
    ~MemoryInput() {
        avformat_close_input(&format);
        if (io) { av_freep(&io->buffer); avio_context_free(&io); }
    }
    static int read(void* opaque, std::uint8_t* target, int count) {
        auto& self = *static_cast<MemoryInput*>(opaque);
        if (self.position == self.bytes.size()) return AVERROR_EOF;
        const auto size = std::min<std::size_t>(count, self.bytes.size() - self.position);
        std::memcpy(target, self.bytes.data() + self.position, size);
        self.position += size;
        return static_cast<int>(size);
    }
    static std::int64_t seek(void* opaque, std::int64_t offset, int whence) {
        auto& self = *static_cast<MemoryInput*>(opaque);
        if (whence == AVSEEK_SIZE) return static_cast<std::int64_t>(self.bytes.size());
        whence &= ~AVSEEK_FORCE;
        const auto base = whence == SEEK_SET ? 0 : whence == SEEK_CUR ? static_cast<std::int64_t>(self.position) :
                          whence == SEEK_END ? static_cast<std::int64_t>(self.bytes.size()) : -1;
        if (base < 0 || offset < -base || offset > static_cast<std::int64_t>(self.bytes.size()) - base)
            return AVERROR(EINVAL);
        self.position = static_cast<std::size_t>(base + offset);
        return static_cast<std::int64_t>(self.position);
    }
    void open() {
        auto* buffer = static_cast<unsigned char*>(av_malloc(4096));
        require(buffer != nullptr, "allocate HLS demux memory");
        io = avio_alloc_context(buffer, 4096, 0, this, &read, nullptr, &seek);
        if (!io) { av_free(buffer); throw std::bad_alloc(); }
        format = avformat_alloc_context();
        require(format != nullptr, "allocate HLS demuxer");
        format->pb = io;
        format->flags |= AVFMT_FLAG_CUSTOM_IO;
        require(avformat_open_input(&format, nullptr, nullptr, nullptr) >= 0, "FFmpeg cannot open HLS init+fragment");
        require(avformat_find_stream_info(format, nullptr) >= 0, "FFmpeg cannot probe HLS init+fragment");
    }
};
struct CodecDelete { void operator()(AVCodecContext* p) const { avcodec_free_context(&p); } };
struct FrameDelete { void operator()(AVFrame* p) const { av_frame_free(&p); } };
struct PacketDelete { void operator()(AVPacket* p) const { av_packet_free(&p); } };
struct Decoded {
    std::vector<std::int64_t> video_pts, audio_pts;
    std::vector<Bytes> aac_packets;
    std::int64_t audio_samples = 0;
    double audio_energy = 0;
    int audio_streams = 0;
};
Decoded decode(const Bytes& bytes) {
    MemoryInput input(bytes);
    input.open();
    const auto video_index = av_find_best_stream(input.format, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    const auto audio_index = av_find_best_stream(input.format, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
    require(video_index >= 0, "HLS fragment lost video stream");
    const auto codec_for = [&](int index) {
        std::unique_ptr<AVCodecContext, CodecDelete> codec;
        if (index < 0) return codec;
        auto* parameters = input.format->streams[index]->codecpar;
        const auto* implementation = avcodec_find_decoder(parameters->codec_id);
        require(implementation != nullptr, "HLS decoder unavailable");
        codec.reset(avcodec_alloc_context3(implementation));
        require(codec && avcodec_parameters_to_context(codec.get(), parameters) >= 0, "copy HLS decode parameters");
        codec->thread_count = 1;
        codec->pkt_timebase = input.format->streams[index]->time_base;
        require(avcodec_open2(codec.get(), implementation, nullptr) >= 0, "open HLS decoder");
        return codec;
    };
    auto video = codec_for(video_index), audio = codec_for(audio_index);
    std::unique_ptr<AVFrame, FrameDelete> frame(av_frame_alloc());
    std::unique_ptr<AVPacket, PacketDelete> packet(av_packet_alloc());
    require(frame && packet, "allocate HLS decode frames");
    Decoded result;
    result.audio_streams = audio ? 1 : 0;
    const auto receive = [&](AVCodecContext* codec, int index, bool is_video) {
        for (;;) {
            const auto status = avcodec_receive_frame(codec, frame.get());
            if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) return;
            require(status >= 0, "HLS media failed independent FFmpeg decode");
            require(frame->best_effort_timestamp != AV_NOPTS_VALUE, "HLS decoded frame lost its source timestamp");
            const auto pts = av_rescale_q(frame->best_effort_timestamp, input.format->streams[index]->time_base, kUs);
            if (is_video) {
                if (result.video_pts.empty())
                    require((frame->flags & AV_FRAME_FLAG_KEY) != 0, "HLS segment does not start with independently decodable IDR");
                result.video_pts.push_back(pts);
            } else {
                result.audio_pts.push_back(pts);
                result.audio_samples += frame->nb_samples;
                require(frame->format == AV_SAMPLE_FMT_FLTP, "unexpected decoded HLS AAC format");
                const auto* samples = reinterpret_cast<const float*>(frame->data[0]);
                for (int i = 0; i < frame->nb_samples; ++i) result.audio_energy += samples[i] * samples[i];
            }
            av_frame_unref(frame.get());
        }
    };
    int status = 0;
    while ((status = av_read_frame(input.format, packet.get())) >= 0) {
        if (packet->stream_index == video_index) {
            if (result.video_pts.empty()) {
                bool idr = false;
                for (const auto nal : rt::split_h264_avcc({packet->data, static_cast<std::size_t>(packet->size)}))
                    idr = idr || (nal[0] & 31) == 5;
                require(idr, "HLS first video packet is not an IDR");
            }
            require(avcodec_send_packet(video.get(), packet.get()) >= 0, "submit HLS H264 packet");
            receive(video.get(), video_index, true);
        } else if (packet->stream_index == audio_index) {
            result.aac_packets.emplace_back(packet->data, packet->data + packet->size);
            require(avcodec_send_packet(audio.get(), packet.get()) >= 0, "submit HLS AAC packet");
            receive(audio.get(), audio_index, false);
        }
        av_packet_unref(packet.get());
    }
    require(status == AVERROR_EOF, "HLS fragment demux ended with an error");
    require(avcodec_send_packet(video.get(), nullptr) >= 0, "flush HLS H264 decoder");
    receive(video.get(), video_index, true);
    if (audio) {
        require(avcodec_send_packet(audio.get(), nullptr) >= 0, "flush HLS AAC decoder");
        receive(audio.get(), audio_index, false);
    }
    return result;
}
Bytes joined(const Bytes& init, const Bytes& fragment) {
    Bytes result = init;
    result.insert(result.end(), fragment.begin(), fragment.end());
    return result;
}

void video_window(const Fixture& fixture) {
    rt::CmafHlsMuxer muxer;
    require(muxer.resource("stream.m3u8").empty(), "unopened HLS playlist must not be advertised");
    muxer.open(64, 48, 4, fixture.video.front(), false);
    require(muxer.active_segments() == 0 && muxer.resource("seg_0.m4s").empty(),
            "HLS open must configure without appending the first AU");
    for (std::size_t i = 0; i < 4; ++i) muxer.append_video(fixture.video[i]);
    require(muxer.active_segments() == 0 && muxer.resource("stream.m3u8").empty(),
            "HLS must accumulate a source second of complete GOPs even when every frame is IDR");
    muxer.append_video(fixture.video[4]);
    require(muxer.active_segments() == 1 && muxer.sequence() == 0, "HLS must publish at first GOP boundary");
    const auto init = muxer.resource("init.mp4");
    require(box_types(init) == std::vector<std::string>({"ftyp", "moov"}), "HLS init must contain ftyp+moov only");
    require(cmaf_brand(init), "HLS CMAF init must advertise the cmfc compatible brand");
    const auto retained = muxer.shared_resource("seg_0.m4s");
    require(retained && box_types(*retained) == std::vector<std::string>({"moof", "mdat"}),
            "HLS segment must contain moof+mdat, not a standalone MP4");
    const auto first = decode(joined(init, *retained));
    require(first.audio_streams == 0 && first.video_pts == std::vector<std::int64_t>({0, 250000, 500000, 750000}),
            "HLS first GOP lost/doubled first AU or shifted source timeline");
    auto playlist = text(muxer.resource("stream.m3u8"));
    require(playlist.starts_with("#EXTM3U\n#EXT-X-VERSION:7\n") &&
        playlist.find("#EXT-X-TARGETDURATION:2\n") != std::string::npos &&
        playlist.find("#EXT-X-MEDIA-SEQUENCE:0\n") != std::string::npos &&
        playlist.find("#EXT-X-MAP:URI=\"init.mp4\"\n") != std::string::npos &&
        playlist.find("#EXTINF:1.000000,\nseg_0.m4s\n") != std::string::npos &&
        playlist.find("ENDLIST") == std::string::npos, "live HLS v7 playlist contract is incorrect");
    for (std::size_t i = 5; i < fixture.video.size(); ++i) muxer.append_video(fixture.video[i]);
    require(muxer.active_segments() == 6 && muxer.sequence() == 7 && muxer.resource("seg_0.m4s").empty(),
            "HLS live retention must evict old completed GOPs");
    require(!retained->empty(), "HLS immutable snapshot must survive ring eviction");
    playlist = text(muxer.resource("stream.m3u8"));
    require(playlist.find("#EXT-X-MEDIA-SEQUENCE:2\n") != std::string::npos &&
        playlist.find("seg_1.m4s") == std::string::npos && playlist.find("ENDLIST") == std::string::npos,
        "HLS live media sequence must advance with its window");
    muxer.finish();
    muxer.finish();
    require(muxer.active_segments() == 6 && muxer.sequence() == 8, "HLS finish must publish trailing GOP exactly once");
    playlist = text(muxer.resource("stream.m3u8"));
    require(playlist.find("#EXT-X-MEDIA-SEQUENCE:3\n") != std::string::npos &&
        playlist.ends_with("#EXT-X-ENDLIST\n") && playlist.find("#EXTINF:0.250000,\nseg_8.m4s\n") != std::string::npos,
        "HLS VOD tail must have real duration and ENDLIST");
    for (std::uint64_t seq = 3; seq <= 8; ++seq) {
        const auto decoded = decode(joined(init, muxer.resource("seg_" + std::to_string(seq) + ".m4s")));
        const auto count = seq == 8 ? 1 : 4;
        require(decoded.video_pts.size() == static_cast<std::size_t>(count), "HLS retained GOP lost video samples");
        for (int j = 0; j < count; ++j)
            require(decoded.video_pts[j] == static_cast<std::int64_t>(seq) * 1000000 + j * 250000,
                    "HLS independently decoded GOP must retain continuous rebased timestamps");
    }
    for (const auto name : {"../init.mp4", "seg_03.m4s", "seg_-1.m4s", "seg_3.m4s?x=1", "seg_18446744073709551616.m4s"})
        require(muxer.resource(name).empty(), "HLS must not alias malformed/unsafe resource names");
    muxer.open(64, 48, 4, fixture.video.front(), false);
    require(muxer.active_segments() == 0 && muxer.resource("seg_3.m4s").empty() && !retained->empty(),
            "HLS reopen must reset resources without invalidating existing immutable snapshots");
}
void all_idr_video_window(const Fixture& fixture) {
    Fixture all_idr;
    for (const auto& source : fixture.video) {
        auto packet = fixture.video.front();
        packet.pts_us = source.pts_us;
        all_idr.video.push_back(std::move(packet));
    }
    // All-IDR input must retain the same six-second window, per-segment frame
    // counts and continuous independent decode timestamps as nominal GOPs.
    video_window(all_idr);
}
void audio_timeline(const Fixture& fixture) {
    rt::CmafHlsMuxer muxer;
    muxer.open(64, 48, 4, fixture.video.front(), true, fixture.audio_config);
    std::size_t audio = 0;
    for (std::size_t video = 0; video < 9; ++video) {
        muxer.append_video(fixture.video[video]);
        while (audio < fixture.audio.size() && fixture.audio[audio].pts_us < fixture.video[video].pts_us + 250000)
            muxer.append_audio(fixture.audio[audio++]);
    }
    while (audio < fixture.audio.size()) muxer.append_audio(fixture.audio[audio++]);
    muxer.finish();
    auto bytes = muxer.resource("init.mp4");
    require(box_types(bytes) == std::vector<std::string>({"ftyp", "moov"}), "AAC HLS init is not a valid MP4 init");
    require(cmaf_brand(bytes), "AAC HLS init must advertise the CMAF compatible brand");
    for (std::uint64_t seq = 0; seq <= muxer.sequence(); ++seq) {
        const auto segment = muxer.resource("seg_" + std::to_string(seq) + ".m4s");
        const auto single = decode(joined(muxer.resource("init.mp4"), segment));
        require(single.audio_streams == 1 && !single.video_pts.empty(), "AAC HLS GOP must decode independently with both tracks");
        bytes.insert(bytes.end(), segment.begin(), segment.end());
    }
    const auto decoded = decode(bytes);
    require(decoded.video_pts == std::vector<std::int64_t>({0,250000,500000,750000,1000000,1250000,1500000,1750000,2000000}),
            "AAC priming must not shift HLS video PTS or drop/duplicate GOP-boundary frames");
    std::vector<Bytes> expected;
    for (const auto& packet : fixture.audio) expected.push_back(packet.data);
    require(decoded.aac_packets == expected, "HLS must preserve every original AAC packet exactly once across GOPs");
    require(!decoded.audio_pts.empty() && decoded.audio_pts.front() >= -21334 && decoded.audio_pts.front() <= 21334 &&
        decoded.audio_samples >= 108000 && decoded.audio_samples <= 110592 && decoded.audio_energy > 1,
        "HLS AAC priming/rebase must preserve source audio duration, alignment and audible PCM");
    for (std::size_t i = 1; i < decoded.audio_pts.size(); ++i)
        require(decoded.audio_pts[i] > decoded.audio_pts[i - 1] && decoded.audio_pts[i] - decoded.audio_pts[i - 1] <= 21334,
                "HLS AAC timestamps must remain continuous across segment boundaries");
}
void short_gop_delayed_aac(const Fixture& fixture) {
    // Five sub-AAC-frame IDR GOPs are one trailing segment, not five tiny
    // resources that could evict each other while an HLS consumer fetches.
    rt::CmafHlsMuxer muxer;
    auto video = fixture.video.front();
    muxer.open(64, 48, 1000, video, true, fixture.audio_config);
    for (int i = 0; i < 5; ++i) {
        video.pts_us = kOrigin + i * 1000;
        muxer.append_video(video);
    }
    require(fixture.audio.size() >= 3, "delayed AAC regression requires priming and source packets");
    for (std::size_t i = 0; i < 3; ++i) muxer.append_audio(fixture.audio[i]);
    require(muxer.active_segments() == 0 && muxer.resource("stream.m3u8").empty(),
            "sub-second IDR GOPs must remain grouped even after AAC catches up");
    muxer.finish();
    require(muxer.active_segments() == 1 && muxer.sequence() == 0,
            "EOF must publish one grouped short-GOP tail, not one segment per IDR");
    const auto tiny = decode(joined(muxer.resource("init.mp4"), muxer.resource("seg_0.m4s")));
    require(tiny.video_pts == std::vector<std::int64_t>({0, 1000, 2000, 3000, 4000}) &&
        tiny.aac_packets == std::vector<Bytes>({fixture.audio[0].data, fixture.audio[1].data, fixture.audio[2].data}),
        "grouping must preserve every sub-AAC-frame IDR and original delayed AAC packet exactly once");
    const auto tail_end = fixture.audio[2].pts_us - kOrigin +
        av_rescale_q(fixture.audio[2].duration_samples, AVRational{1,48000}, kUs);
    const auto tiny_playlist = text(muxer.resource("stream.m3u8"));
    const auto final_inf = tiny_playlist.rfind("#EXTINF:");
    require(final_inf != std::string::npos &&
        std::abs(std::stod(tiny_playlist.substr(final_inf + 8)) - tail_end / 1000000.0) < 0.000001,
        "grouped HLS tail duration must preserve all delayed AAC samples");

    // Deliver over two seconds of all-IDR video before supplying any AAC:
    // selected one-second boundaries must remain queued until its watermark.
    const auto append_all_idr = [&](rt::CmafHlsMuxer& output) {
        auto packet = fixture.video.front();
        output.open(64, 48, 4, packet, true, fixture.audio_config);
        for (int i = 0; i < 9; ++i) {
            packet.pts_us = kOrigin + i * 250000;
            output.append_video(packet);
        }
    };
    rt::CmafHlsMuxer delayed;
    append_all_idr(delayed);
    require(delayed.active_segments() == 0,
            "grouped IDR boundaries must not overtake AAC output delayed by multiple segments");
    std::vector<Bytes> expected_audio;
    for (const auto& packet : fixture.audio) {
        delayed.append_audio(packet);
        expected_audio.push_back(packet.data);
        const auto expected_segments = packet.pts_us < kOrigin + 1000000 ? 0u :
                                       packet.pts_us < kOrigin + 2000000 ? 1u : 2u;
        require(delayed.active_segments() == expected_segments,
                "AAC watermark must release only the grouped segment boundaries it covers");
    }
    delayed.finish();
    require(delayed.active_segments() == 3 && delayed.sequence() == 2,
            "delayed AAC must retain two full grouped segments and the trailing partial segment");
    const auto decode_all = [&](const rt::CmafHlsMuxer& source) {
        auto bytes = source.resource("init.mp4");
        for (std::uint64_t seq = 0; seq <= source.sequence(); ++seq) {
            const auto segment = source.resource("seg_" + std::to_string(seq) + ".m4s");
            const auto single = decode(joined(source.resource("init.mp4"), segment));
            require(single.video_pts.size() == (seq == 2 ? 1u : 4u) &&
                single.video_pts.front() == static_cast<std::int64_t>(seq) * 1000000,
                "grouped short-IDR segments must independently decode every original video frame");
            bytes.insert(bytes.end(), segment.begin(), segment.end());
        }
        return decode(bytes);
    };
    const auto decoded = decode_all(delayed);
    const std::vector<std::int64_t> expected_video{0,250000,500000,750000,1000000,1250000,1500000,1750000,2000000};
    require(decoded.video_pts == expected_video && decoded.aac_packets == expected_audio,
            "delayed AAC grouping must not drop, duplicate or retimestamp any source media");

    // EOF itself drains selected boundaries when the final AAC watermark has
    // not reached them, preserving all admitted packets without fake silence.
    rt::CmafHlsMuxer eof;
    append_all_idr(eof);
    eof.append_audio(fixture.audio[0]);
    eof.append_audio(fixture.audio[1]);
    eof.finish();
    const auto drained = decode_all(eof);
    require(eof.active_segments() == 3 && text(eof.resource("stream.m3u8")).ends_with("#EXT-X-ENDLIST\n") &&
        drained.video_pts == expected_video &&
        drained.aac_packets == std::vector<Bytes>({fixture.audio[0].data, fixture.audio[1].data}),
        "EOF before an AAC watermark must drain grouped boundaries and preserve every admitted packet");
}
void irregular_duration(const Fixture& fixture) {
    auto first = fixture.video[0], next = fixture.video[4];
    next.pts_us = first.pts_us + 1250000;
    rt::CmafHlsMuxer muxer;
    muxer.open(64, 48, 4, first, false);
    muxer.append_video(first);
    muxer.append_video(next);
    const auto playlist = text(muxer.resource("stream.m3u8"));
    require(playlist.find("#EXT-X-TARGETDURATION:2\n") != std::string::npos &&
        playlist.find("#EXTINF:1.250000,\n") != std::string::npos,
        "HLS fixed target must cover variable source GOP durations");
    for (int i = 1; i <= 6; ++i) {
        next.pts_us = first.pts_us + 1250000 + i * 1000000;
        muxer.append_video(next);
    }
    require(text(muxer.resource("stream.m3u8")).find("#EXT-X-TARGETDURATION:2\n") != std::string::npos,
            "HLS target duration must remain stable when a longer GOP leaves the window");
    const auto before_invalid = muxer.resource("stream.m3u8");
    const auto previous_pts = next.pts_us;
    next.pts_us += 2250000;
    bool rejected = false;
    try { muxer.append_video(next); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected && muxer.resource("stream.m3u8") == before_invalid,
            "HLS must reject an oversized GOP without publishing an invalid or changed target");
    auto delta = fixture.video[1];
    delta.pts_us = previous_pts + 1900000;
    rejected = false;
    try { muxer.append_video(delta); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected && muxer.resource("stream.m3u8") == before_invalid,
            "HLS must bound unfinished non-IDR GOPs without invalidating published resources");
    next.pts_us = previous_pts + 1000000;
    muxer.append_video(next);
    muxer.finish();
    require(text(muxer.resource("stream.m3u8")).find("#EXT-X-TARGETDURATION:2\n") != std::string::npos,
            "HLS target duration must remain stable through finalization");
}
void first_job_measurement() {
    rt::MediaOutputWorker worker;
    require(worker.stats().cold_start_first_frame_ms == 0, "cold output measurement must not invent a startup sample");
    std::promise<void> entered, release;
    auto released = release.get_future();
    worker.submit([&] { entered.set_value(); released.wait(); });
    entered.get_future().wait();
    const auto before_completion = worker.stats().cold_start_first_frame_ms;
    release.set_value();
    worker.drain();
    require(before_completion == 0, "cold output measurement must await successful completion");
    const auto first = worker.stats().cold_start_first_frame_ms;
    require(first > 0 && std::isfinite(first), "cold output measurement must record actual first successful job latency");
    worker.submit([] {});
    worker.drain();
    require(worker.stats().cold_start_first_frame_ms == first, "warm jobs must not overwrite cold output measurement");
}
}  // namespace

void test_av10_hls() {
    const auto encoded = fixture();
    video_window(encoded);
    all_idr_video_window(encoded);
    audio_timeline(encoded);
    short_gop_delayed_aac(encoded);
    irregular_duration(encoded);
    first_job_measurement();
}
