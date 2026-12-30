#include "cmaf_hls_muxer.hpp"
#include "h264_sei_codec.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/mem.h>
}

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Bytes = std::vector<std::uint8_t>;
constexpr std::int64_t kOrigin = 9000000;
constexpr AVRational kUs{1, 1000000};
void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
std::string text(const Bytes& bytes) { return {bytes.begin(), bytes.end()}; }
template<class Exception = std::invalid_argument, class Operation>
void rejects(Operation operation, const char* message) {
    bool rejected = false;
    try { operation(); } catch (const Exception&) { rejected = true; }
    require(rejected, message);
}
struct Fixture {
    std::vector<rt::EncodedAccessUnit> high, low;
    std::vector<rt::EncodedAudioPacket> audio;
    std::string config;
};
const Fixture& fixture() {
    static const Fixture value = [] {
        Fixture result;
        rt::H264StreamEncoder high, low;
        // Half of 66x50 is odd: the low encoder must use 32x24, not 33x25.
        high.open(66, 50, 4);
        low.open(32, 24, 4);
        low.set_bitrate_kbps(300);
        cv::Mat frame(50, 66, CV_8UC3), reduced;
        for (int i = 0; i < 33; ++i) {
            for (int y = 0; y < frame.rows; ++y)
                for (int x = 0; x < frame.cols; ++x)
                    frame.at<cv::Vec3b>(y, x) = cv::Vec3b((x * 9 + i * 13) % 256,
                        (y * 11 + i * 17) % 256, (x * 3 + y * 7 + i * 19) % 256);
            cv::resize(frame, reduced, cv::Size(32, 24), 0, 0, cv::INTER_AREA);
            if (i % 4 == 0) { high.request_keyframe(); low.request_keyframe(); }
            result.high.push_back(high.encode(frame, kOrigin + i * 250000));
            result.low.push_back(low.encode(reduced, kOrigin + i * 250000));
            require(result.high.back().keyframe == (i % 4 == 0) &&
                    result.low.back().keyframe == (i % 4 == 0), "dual HLS fixture requires aligned actual IDRs");
        }
        rt::AACStreamEncoder aac;
        aac.open();
        result.config = aac.config_hex();
        std::vector<float> pcm(12000);
        for (int i = 0; i < 9; ++i) {
            for (std::size_t j = 0; j < pcm.size(); ++j)
                pcm[j] = static_cast<float>(0.2 * std::sin(2 * 3.141592653589793 * 440 *
                    (i * pcm.size() + j) / 48000.0));
            auto packets = aac.encode(pcm, kOrigin + i * 250000);
            for (auto& packet : packets) result.audio.push_back(std::move(packet));
        }
        auto tail = aac.flush();
        for (auto& packet : tail) result.audio.push_back(std::move(packet));
        return result;
    }();
    return value;
}
struct MemoryInput {
    const Bytes& bytes;
    std::size_t position = 0;
    AVIOContext* io = nullptr;
    AVFormatContext* format = nullptr;
    explicit MemoryInput(const Bytes& input) : bytes(input) {}
    ~MemoryInput() {
        avformat_close_input(&format);
        if (io) { av_freep(&io->buffer); avio_context_free(&io); }
    }
    static int read(void* opaque, std::uint8_t* output, int count) {
        auto& self = *static_cast<MemoryInput*>(opaque);
        if (self.position == self.bytes.size()) return AVERROR_EOF;
        const auto size = std::min<std::size_t>(count, self.bytes.size() - self.position);
        std::memcpy(output, self.bytes.data() + self.position, size);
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
        if (!buffer) throw std::bad_alloc();
        io = avio_alloc_context(buffer, 4096, 0, this, &read, nullptr, &seek);
        if (!io) { av_free(buffer); throw std::bad_alloc(); }
        format = avformat_alloc_context();
        if (!format) throw std::bad_alloc();
        format->pb = io;
        format->flags |= AVFMT_FLAG_CUSTOM_IO;
        require(avformat_open_input(&format, nullptr, nullptr, nullptr) >= 0, "cannot demux dual HLS init+segment");
        require(avformat_find_stream_info(format, nullptr) >= 0, "cannot probe dual HLS segment");
    }
};
struct CodecDelete { void operator()(AVCodecContext* p) const { avcodec_free_context(&p); } };
struct FrameDelete { void operator()(AVFrame* p) const { av_frame_free(&p); } };
struct PacketDelete { void operator()(AVPacket* p) const { av_packet_free(&p); } };
struct Decoded {
    int width = 0, height = 0, audio_streams = 0;
    std::vector<std::int64_t> video_pts, audio_pts;
    std::vector<Bytes> aac;
    std::int64_t audio_samples = 0;
    double audio_energy = 0;
};
Decoded decode(const Bytes& bytes) {
    MemoryInput input(bytes);
    input.open();
    const auto vi = av_find_best_stream(input.format, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    const auto ai = av_find_best_stream(input.format, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
    require(vi >= 0, "dual HLS segment lost H264 video");
    const auto codec_for = [&](int index) {
        std::unique_ptr<AVCodecContext, CodecDelete> codec;
        if (index < 0) return codec;
        const auto* parameters = input.format->streams[index]->codecpar;
        const auto* implementation = avcodec_find_decoder(parameters->codec_id);
        require(implementation != nullptr, "dual HLS decoder unavailable");
        codec.reset(avcodec_alloc_context3(implementation));
        require(codec && avcodec_parameters_to_context(codec.get(), parameters) >= 0, "copy dual HLS codec parameters");
        codec->thread_count = 1;
        codec->pkt_timebase = input.format->streams[index]->time_base;
        require(avcodec_open2(codec.get(), implementation, nullptr) >= 0, "open dual HLS decoder");
        return codec;
    };
    auto video = codec_for(vi), audio = codec_for(ai);
    std::unique_ptr<AVFrame, FrameDelete> frame(av_frame_alloc());
    std::unique_ptr<AVPacket, PacketDelete> packet(av_packet_alloc());
    require(frame && packet, "allocate dual HLS decoder buffers");
    Decoded result;
    result.audio_streams = audio ? 1 : 0;
    const auto receive = [&](AVCodecContext* codec, int index, bool is_video) {
        for (;;) {
            const auto status = avcodec_receive_frame(codec, frame.get());
            if (status == AVERROR_EOF || status == AVERROR(EAGAIN)) break;
            require(status >= 0, "dual HLS segment fails real FFmpeg decode");
            require(frame->best_effort_timestamp != AV_NOPTS_VALUE, "dual HLS decoded sample lost PTS");
            const auto pts = av_rescale_q(frame->best_effort_timestamp, input.format->streams[index]->time_base, kUs);
            if (is_video) {
                if (result.video_pts.empty())
                    require((frame->flags & AV_FRAME_FLAG_KEY) != 0, "dual HLS segment is not independently IDR-decodable");
                result.width = frame->width;
                result.height = frame->height;
                result.video_pts.push_back(pts);
            } else {
                result.audio_pts.push_back(pts);
                result.audio_samples += frame->nb_samples;
                require(frame->format == AV_SAMPLE_FMT_FLTP, "unexpected dual HLS AAC decode format");
                const auto* pcm = reinterpret_cast<const float*>(frame->data[0]);
                for (int i = 0; i < frame->nb_samples; ++i) result.audio_energy += pcm[i] * pcm[i];
            }
            av_frame_unref(frame.get());
        }
    };
    int status = 0;
    while ((status = av_read_frame(input.format, packet.get())) >= 0) {
        if (packet->stream_index == vi) {
            if (result.video_pts.empty()) {
                bool idr = false;
                for (const auto nal : rt::split_h264_avcc({packet->data, static_cast<std::size_t>(packet->size)}))
                    idr = idr || (nal[0] & 31) == 5;
                require(idr, "dual HLS segment first packet is not actual IDR");
            }
            require(avcodec_send_packet(video.get(), packet.get()) >= 0, "submit dual HLS H264 packet");
            receive(video.get(), vi, true);
        } else if (packet->stream_index == ai) {
            result.aac.emplace_back(packet->data, packet->data + packet->size);
            require(avcodec_send_packet(audio.get(), packet.get()) >= 0, "submit dual HLS AAC packet");
            receive(audio.get(), ai, false);
        }
        av_packet_unref(packet.get());
    }
    require(status == AVERROR_EOF, "dual HLS segment demux failed before EOF");
    require(avcodec_send_packet(video.get(), nullptr) >= 0, "flush dual HLS video decoder");
    receive(video.get(), vi, true);
    if (audio) {
        require(avcodec_send_packet(audio.get(), nullptr) >= 0, "flush dual HLS AAC decoder");
        receive(audio.get(), ai, false);
    }
    return result;
}
Bytes joined(const Bytes& init, const Bytes& media) {
    auto result = init;
    result.insert(result.end(), media.begin(), media.end());
    return result;
}
std::string codec_string(const rt::EncodedAccessUnit& packet) {
    constexpr char digits[] = "0123456789abcdef";
    for (const auto nal : rt::split_h264_annexb(packet.annexb)) {
        if ((nal[0] & 31) != 7 || nal.size() < 4) continue;
        std::string result = "avc1.";
        for (std::size_t i = 1; i <= 3; ++i) { result += digits[nal[i] >> 4]; result += digits[nal[i] & 15]; }
        return result;
    }
    throw std::runtime_error("fixture lacks SPS codec bytes");
}
void aligned(const rt::CmafHlsMuxer& muxer) {
    require(muxer.resource("high/stream.m3u8") == muxer.resource("low/stream.m3u8"),
            "dual HLS playlists must publish identical sequence windows, durations and finalization");
    require(muxer.shared_resource("stream.m3u8") == muxer.shared_resource("high/stream.m3u8") &&
            muxer.shared_resource("init.mp4") == muxer.shared_resource("high/init.mp4"),
            "legacy HLS resource aliases must refer to high snapshots");
}
}  // namespace

void test_av11_hls_variants() {
    const auto& f = fixture();
    rt::CmafHlsMuxer muxer;
    require(muxer.variant_count() == 0, "unopened HLS reports phantom variants");
    muxer.open_variants(66, 50, 4, f.high[0], f.low[0], false);
    require(muxer.variant_count() == 2 && muxer.active_segments() == 0 && muxer.resource("master.m3u8").empty(),
            "dual HLS open must not append or advertise unavailable renditions");
    for (std::size_t i = 0; i < 5; ++i) { muxer.append_video(f.high[i], f.low[i]); aligned(muxer); }
    require(muxer.active_segments() == 1 && muxer.sequence() == 0, "paired first GOP was not atomically published");
    auto master = text(muxer.resource("master.m3u8"));
    require(master.starts_with("#EXTM3U\n#EXT-X-VERSION:7\n") &&
        master.find("RESOLUTION=66x50,CODECS=\"" + codec_string(f.high[0]) + "\"\nhigh/stream.m3u8\n") != std::string::npos &&
        master.find("RESOLUTION=32x24,CODECS=\"" + codec_string(f.low[0]) + "\"\nlow/stream.m3u8\n") != std::string::npos,
        "master must describe actual codec SPS and even-half independent low resolution");
    const auto high_entry = master.find("#EXT-X-STREAM-INF:BANDWIDTH=");
    const auto low_entry = master.find("#EXT-X-STREAM-INF:BANDWIDTH=", high_entry + 1);
    require(high_entry != std::string::npos && low_entry != std::string::npos &&
        master.find("#EXT-X-STREAM-INF:", low_entry + 1) == std::string::npos,
        "master must advertise exactly two rendition streams");
    const auto bandwidth_offset = std::string("#EXT-X-STREAM-INF:BANDWIDTH=").size();
    const auto high_bw = std::stoull(master.substr(high_entry + bandwidth_offset));
    const auto low_bw = std::stoull(master.substr(low_entry + bandwidth_offset));
    require(high_bw >= 1500000 && low_bw >= 375000 && high_bw > low_bw,
            "master bandwidth must reflect the distinct 1200/300kbps encoders and container margin");
    const auto high_init = muxer.shared_resource("high/init.mp4"), low_init = muxer.shared_resource("low/init.mp4");
    const auto high_first = muxer.shared_resource("high/seg_0.m4s"), low_first = muxer.shared_resource("low/seg_0.m4s");
    const auto old_playlist = muxer.shared_resource("low/stream.m3u8"), old_master = muxer.shared_resource("master.m3u8");
    require(high_init && low_init && high_first && low_first && *high_first != *low_first && *high_init != *low_init,
            "low rendition must not copy or relabel high encoded media");
    for (std::size_t i = 5; i < f.high.size(); ++i) { muxer.append_video(f.high[i], f.low[i]); aligned(muxer); }
    require(muxer.active_segments() == 6 && muxer.sequence() == 7 &&
        muxer.resource("high/seg_0.m4s").empty() && muxer.resource("low/seg_0.m4s").empty() &&
        text(muxer.resource("high/stream.m3u8")).find("#EXT-X-MEDIA-SEQUENCE:2\n") != std::string::npos,
        "both variants must evict the same old segments from their six-item windows");
    muxer.finish();
    const auto final_playlist = muxer.shared_resource("high/stream.m3u8");
    muxer.finish();
    aligned(muxer);
    require(muxer.sequence() == 8 && muxer.active_segments() == 6 &&
        muxer.shared_resource("high/stream.m3u8") == final_playlist &&
        text(*final_playlist).ends_with("#EXT-X-ENDLIST\n") &&
        text(*final_playlist).find("#EXTINF:0.250000,\nseg_8.m4s\n") != std::string::npos,
        "finish must publish both exact tails and ENDLIST once");
    for (std::uint64_t seq = 3; seq <= 8; ++seq) {
        std::vector<std::int64_t> expected;
        for (int j = 0; j < (seq == 8 ? 1 : 4); ++j) expected.push_back(seq * 1000000 + j * 250000);
        const auto path = "seg_" + std::to_string(seq) + ".m4s";
        const auto high = decode(joined(*high_init, muxer.resource("high/" + path)));
        const auto low = decode(joined(*low_init, muxer.resource("low/" + path)));
        require(high.width == 66 && high.height == 50 && low.width == 32 && low.height == 24 &&
            high.video_pts == expected && low.video_pts == expected && !high.audio_streams && !low.audio_streams,
            "independently decoded dual segments must preserve actual resolutions and matching source timelines");
        require(muxer.shared_resource(path) == muxer.shared_resource("high/" + path), "legacy segment alias differs from high");
    }
    for (const auto* name : {"high/../init.mp4", "low/../high/init.mp4", "high/seg_03.m4s", "low/seg_-1.m4s",
             "low/seg_18446744073709551616.m4s", "high/seg_3.m4s?x=1", "/high/init.mp4", "high/master.m3u8", "low/high/init.mp4"})
        require(muxer.resource(name).empty(), "dual resource route aliases unsafe or malformed path");
    rejects<std::logic_error>([&] { muxer.append_video(f.high.back(), f.low.back()); }, "finished dual HLS accepted more media");
    muxer.open(66, 50, 4, f.high[0], false);
    require(muxer.variant_count() == 1 && muxer.resource("master.m3u8").empty() &&
        muxer.resource("low/init.mp4").empty() && muxer.active_segments() == 0,
        "legacy reopen must clear dual routing and segment state");
    const auto retained_high = decode(joined(*high_init, *high_first));
    const auto retained_low = decode(joined(*low_init, *low_first));
    require(retained_high.video_pts == retained_low.video_pts && retained_high.video_pts.size() == 4 &&
        text(*old_playlist).find("seg_0.m4s") != std::string::npos && text(*old_master) == master,
        "all retained immutable snapshots must survive eviction, finish and reopen");
}

void test_av11_hls_validation() {
    const auto& f = fixture();
    rt::CmafHlsMuxer muxer;
    rejects<std::logic_error>([&] { muxer.append_video(f.high[0], f.low[0]); }, "unopened dual append accepted");
    muxer.open(66, 50, 4, f.high[0], false);
    rejects<std::logic_error>([&] { muxer.append_video(f.high[0], f.low[0]); }, "legacy mode accepted paired append");
    // Local x264 66x50 High 4:4:4 IDR, SPS matrix flag set, first scaling list
    // uses se(-8) for the default matrix. Exercise libavcodec, not a second SPS parser.
    auto high444 = f.high[0];
    high444.annexb = {
        0x00,0x00,0x00,0x01,0x67,0xf4,0x00,0x0a,0x91,0xb0,0x88,0x00,0xd9,0x45,0x27,0x8f,
        0x8f,0xc0,0x44,0x00,0x00,0x03,0x00,0x04,0x00,0x00,0x03,0x00,0x20,0x3c,0x48,0x96,
        0x58,0x00,0x00,0x00,0x01,0x68,0xeb,0xe3,0xc4,0x48,0x44,0x00,0x00,0x00,0x01,0x65,
        0x88,0x84,0x00,0x10,0xff,0xfe,0xf7,0x4a,0x7c,0xcb,0x2d,0x10,0xe9,0xfc,0xcb,0x2b,
        0xe2,0x26,0xfc,0xcb,0x15,0x06,0x7f,0xff,0xd3,0xff,0x93,0x5d,0x14,0x5d,0x77,0xbe,
        0x45,0xf9,0x0a,0x67,0xc1,
    };
    rt::CmafHlsMuxer variants;
    variants.open_variants(66, 50, 4, high444, f.low[0], false);
    variants.append_video(high444, f.low[0]);
    variants.finish();
    const auto picture = decode(joined(variants.resource("high/init.mp4"), variants.resource("high/seg_0.m4s")));
    require(picture.width == 66 && picture.height == 50 && picture.video_pts.size() == 1,
            "High 4:4:4 SPS with scaling list did not preserve dimensions");
    high444.annexb.erase(high444.annexb.begin() + 10, high444.annexb.begin() + 33);
    rejects([&] { variants.open_variants(66, 50, 4, high444, f.low[0], false); },
            "truncated scaling-list Exp-Golomb code accepted");
    rejects([&] { muxer.open_variants(66, 50, 4, f.high[0], f.high[0], false); }, "high media was mislabeled low");
    require(muxer.variant_count() == 1, "invalid dual reopen destroyed current muxer");
    auto low = f.low[0];
    low.pts_us++;
    rejects([&] { muxer.open_variants(66, 50, 4, f.high[0], low, false); }, "dual open accepted mismatched PTS");
    low = f.low[0]; low.keyframe = false;
    rejects([&] { muxer.open_variants(66, 50, 4, f.high[0], low, false); }, "dual open accepted incorrect key flag");
    rejects([&] { muxer.open_variants(68, 50, 4, f.high[0], f.low[0], false); }, "dual open accepted false SPS resolution");
    rejects([&] { muxer.open_variants(66, 50, 0, f.high[0], f.low[0], false); }, "dual open accepted invalid rate");
    rejects([&] { muxer.open(66, 50, std::numeric_limits<double>::min(), f.high[0], false); },
            "unrepresentable frame interval accepted");
    auto invalid_start = f.high[0];
    invalid_start.pts_us = AV_NOPTS_VALUE;
    rejects([&] { muxer.open(66, 50, 4, invalid_start, false); }, "missing source PTS accepted");
    muxer.open(66, 50, 4, f.high[0], true, f.config);
    auto early = f.audio.front();
    early.pts_us = INT64_MIN + 1;
    rejects([&] { muxer.append_audio(early); }, "overflowing AAC offset accepted");
    muxer.append_audio(f.audio.front());
    rejects([&] { muxer.open_variants(66, 50, 4, f.high[0], f.low[0], true, "zzzz"); }, "dual open accepted invalid AAC config");
    muxer.open_variants(66, 50, 4, f.high[0], f.low[0], false);
    rejects<std::logic_error>([&] { muxer.append_video(f.high[0]); }, "dual mode accepted unpaired high media");
    rejects<std::logic_error>([&] { muxer.append_audio(f.audio.front()); }, "video-only dual HLS accepted AAC");
    for (int i = 0; i < 8; ++i) muxer.append_video(f.high[i], f.low[i]);
    const auto before_high = muxer.shared_resource("high/stream.m3u8");
    const auto before_low = muxer.shared_resource("low/stream.m3u8");
    low = f.low[8]; low.pts_us++;
    rejects([&] { muxer.append_video(f.high[8], low); }, "dual append accepted one-sided PTS");
    low = f.low[8]; low.keyframe = false;
    rejects([&] { muxer.append_video(f.high[8], low); }, "dual append accepted false low keyframe flag");
    low = f.low[7]; low.pts_us = f.high[8].pts_us;
    rejects([&] { muxer.append_video(f.high[8], low); }, "dual append accepted mismatched actual IDRs");
    low = f.low[8]; low.annexb.clear();
    rejects([&] { muxer.append_video(f.high[8], low); }, "dual append accepted missing low access unit");
    rejects([&] { muxer.append_video(f.high[7], f.low[7]); }, "dual append accepted backward source clock");
    auto high = f.high[8]; low = f.low[8]; high.pts_us += 3000000; low.pts_us = high.pts_us;
    rejects([&] { muxer.append_video(high, low); }, "dual append accepted discontinuous source clock");
    rejects([&] { muxer.append_video(f.high[8], f.high[8]); }, "dual append accepted changed low parameter sets");
    require(muxer.shared_resource("high/stream.m3u8") == before_high &&
        muxer.shared_resource("low/stream.m3u8") == before_low && muxer.sequence() == 0,
        "rejected pair partially published one rendition");
    muxer.append_video(f.high[8], f.low[8]);
    muxer.finish();
    aligned(muxer);
    for (const auto* variant : {"high/", "low/"}) {
        auto bytes = muxer.resource(std::string(variant) + "init.mp4");
        for (int seq = 0; seq < 3; ++seq) {
            const auto segment = muxer.resource(std::string(variant) + "seg_" + std::to_string(seq) + ".m4s");
            bytes.insert(bytes.end(), segment.begin(), segment.end());
        }
        const auto decoded = decode(bytes);
        require(decoded.video_pts == std::vector<std::int64_t>({0,250000,500000,750000,1000000,1250000,1500000,1750000,2000000}),
                "rejected dual pairs consumed valid media or corrupted recovery timeline");
    }
    muxer.open_variants(66, 50, 4, f.high[0], f.low[0], false);
    muxer.finish(); muxer.finish();
    require(muxer.active_segments() == 0 && muxer.resource("master.m3u8").empty(), "empty finish advertised nonexistent variant media");
    // Repeated keyframe requests must not reduce either live window to six
    // frames. Both inputs remain separately encoded actual-resolution IDRs.
    muxer.open_variants(66, 50, 4, f.high[0], f.low[0], false);
    for (int i = 0; i < 9; ++i) {
        high = f.high[0]; low = f.low[0];
        high.pts_us = low.pts_us = kOrigin + i * 250000;
        muxer.append_video(high, low);
        aligned(muxer);
        require(muxer.active_segments() == static_cast<std::uint64_t>(i / 4),
                "frequent paired IDRs must still accumulate whole source-second segments");
    }
    muxer.finish();
    aligned(muxer);
    for (const auto* variant : {"high/", "low/"}) {
        const auto init = muxer.resource(std::string(variant) + "init.mp4");
        for (int seq = 0; seq < 3; ++seq) {
            const auto decoded = decode(joined(init, muxer.resource(std::string(variant) + "seg_" + std::to_string(seq) + ".m4s")));
            require(decoded.video_pts.size() == (seq == 2 ? 1u : 4u) && decoded.video_pts.front() == seq * 1000000,
                    "paired all-IDR grouping dropped frames or misaligned independent segment timelines");
        }
    }
}

void test_av11_hls_audio() {
    const auto& f = fixture();
    rt::CmafHlsMuxer muxer;
    muxer.open_variants(66, 50, 4, f.high[0], f.low[0], true, f.config);
    // Force more than two GOPs of AAC delay; neither playlist can overtake it.
    for (int i = 0; i < 9; ++i) muxer.append_video(f.high[i], f.low[i]);
    require(muxer.active_segments() == 0 && muxer.resource("master.m3u8").empty(),
            "dual video publication overtook the common audio watermark");
    auto invalid = f.audio.front(); invalid.duration_samples = 0;
    rejects([&] { muxer.append_audio(invalid); }, "dual audio accepted zero duration");
    std::vector<Bytes> expected;
    for (const auto& packet : f.audio) {
        muxer.append_audio(packet);
        expected.push_back(packet.data);
        aligned(muxer);
        const auto count = packet.pts_us < kOrigin + 1000000 ? 0u : packet.pts_us < kOrigin + 2000000 ? 1u : 2u;
        require(muxer.active_segments() == count, "common AAC watermark did not release exactly the aligned variant boundaries");
    }
    rejects([&] { muxer.append_audio(f.audio.back()); }, "dual audio accepted duplicate packet PTS");
    muxer.finish();
    aligned(muxer);
    require(text(muxer.resource("master.m3u8")).find(",mp4a.40.2\"") != std::string::npos,
            "audio-enabled master omitted its actual AAC codec");
    std::vector<Decoded> decoded;
    for (const auto* variant : {"high/", "low/"}) {
        const auto init = muxer.resource(std::string(variant) + "init.mp4");
        auto bytes = init;
        for (std::uint64_t seq = 0; seq <= muxer.sequence(); ++seq) {
            const auto segment = muxer.resource(std::string(variant) + "seg_" + std::to_string(seq) + ".m4s");
            const auto single = decode(joined(init, segment));
            require(single.audio_streams == 1 && !single.video_pts.empty(), "variant fragment cannot independently decode AAC+H264");
            bytes.insert(bytes.end(), segment.begin(), segment.end());
        }
        decoded.push_back(decode(bytes));
    }
    require(decoded[0].video_pts == decoded[1].video_pts && decoded[0].video_pts ==
        std::vector<std::int64_t>({0,250000,500000,750000,1000000,1250000,1500000,1750000,2000000}) &&
        decoded[0].aac == expected && decoded[1].aac == expected && decoded[0].audio_pts == decoded[1].audio_pts &&
        decoded[0].audio_samples == decoded[1].audio_samples && decoded[0].audio_samples >= 108000 &&
        decoded[0].audio_samples <= 110592 && decoded[0].audio_energy > 1 && decoded[1].audio_energy > 1,
        "shared AAC must preserve every packet, audible sample and timestamp exactly once in each rendition");
    require(!decoded[0].audio_pts.empty() && decoded[0].audio_pts.front() >= -21334 && decoded[0].audio_pts.front() <= 21334,
            "dual AAC priming shifted the common source timeline");
    for (std::size_t i = 1; i < decoded[0].audio_pts.size(); ++i)
        require(decoded[0].audio_pts[i] > decoded[0].audio_pts[i - 1] &&
            decoded[0].audio_pts[i] - decoded[0].audio_pts[i - 1] <= 21334,
            "shared AAC timeline contains duplicate packets or cross-segment gaps");
    // EOF must also drain both aligned boundaries if AAC never catches up.
    rt::CmafHlsMuxer eof;
    eof.open_variants(66, 50, 4, f.high[0], f.low[0], true, f.config);
    for (int i = 0; i < 9; ++i) eof.append_video(f.high[i], f.low[i]);
    eof.append_audio(f.audio.front());
    eof.finish();
    aligned(eof);
    require(eof.active_segments() == 3 && text(eof.resource("low/stream.m3u8")).ends_with("#EXT-X-ENDLIST\n"),
            "EOF did not drain both variants while waiting for delayed AAC");
}
