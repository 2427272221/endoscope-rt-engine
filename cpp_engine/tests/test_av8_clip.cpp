#include "event_clip_recorder.hpp"
#include "audio_engine.hpp"
#include "h264_sei_codec.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/samplefmt.h>
}

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
void require_clip(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
struct TempClips {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("rt_av8_clip_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TempClips() { std::filesystem::create_directories(path); }
    ~TempClips() { std::error_code ignored; std::filesystem::remove_all(path, ignored); }
};
rt::EventClipRecorderConfig clip_config(const std::filesystem::path& directory) {
    rt::EventClipRecorderConfig result;
    result.directory = directory.string();
    result.width = 64;
    result.height = 48;
    result.fps = 5;
    result.audio_enabled = false;
    return result;
}
rt::EncodedAccessUnit fake_video(std::int64_t pts, bool idr, std::size_t payload = 32) {
    rt::EncodedAccessUnit result;
    result.pts_us = pts;
    result.keyframe = idr;
    if (idr) result.annexb = {0, 0, 0, 1, 0x67, 0x42, 0, 0x1e, 0x80,
                             0, 0, 0, 1, 0x68, 0xce, 0x80};
    result.annexb.insert(result.annexb.end(), {0, 0, 0, 1, static_cast<std::uint8_t>(idr ? 0x65 : 0x41)});
    result.annexb.insert(result.annexb.end(), payload, 0x55);
    return result;
}
void test_history_and_memory() {
    TempClips files;
    auto config = clip_config(files.path);
    rt::EventClipRecorder recorder(config);
    require_clip(!recorder.trigger(0) && recorder.stats().error.empty(), "no-IDR trigger is a normal rejection");
    for (int i = 0; i < 28; ++i) recorder.append_video(fake_video(i * 250000LL, i % 4 == 0));
    auto stats = recorder.stats();
    require_clip(stats.earliest_pts_us == 1000000 && stats.ring_gops == 6,
                 "history must retain the IDR preceding the five-second cutoff");
    require_clip(stats.ring_bytes <= config.max_bytes, "GOP history exceeded byte bound");
    recorder.close();

    config.max_bytes = 512;
    rt::EventClipRecorder bounded(config);
    for (int i = 0; i < 1000; ++i) {
        bounded.append_video(fake_video(i * 1000LL, false));
        require_clip(bounded.stats().ring_bytes == 0, "non-IDR history must not accumulate");
    }
    bounded.append_video(fake_video(1000000, true));
    for (int i = 1; i < 100; ++i) {
        bounded.append_video(fake_video(1000000 + i * 1000LL, false, 100));
        require_clip(bounded.stats().ring_bytes <= config.max_bytes, "oversized GOP escaped memory bound");
    }
    require_clip(bounded.stats().ring_gops == 0 && !bounded.trigger(1099000),
                 "oversized single GOP must be dropped entirely, not leave undecodable slices");
    bounded.append_video(fake_video(2000000, true));
    require_clip(bounded.stats().earliest_pts_us == 2000000, "IDR must restore history after overflow");
}
void test_aac_sample_timeline() {
    rt::AACStreamEncoder encoder;
    encoder.open();
    require_clip(!encoder.config_hex().empty(), "AAC stream must expose AudioSpecificConfig");
    std::vector<float> pcm(1024, 0.02f);
    std::vector<rt::EncodedAudioPacket> packets;
    const auto collect = [&](std::vector<rt::EncodedAudioPacket> next) {
        for (auto& packet : next) packets.push_back(std::move(packet));
    };
    collect(encoder.encode(pcm, 3000000));
    collect(encoder.encode(pcm, 3021333));
    // The repeated chunk overlaps exactly; it must not advance the sample clock.
    collect(encoder.encode(pcm, 3021333));
    // One missing 1024-sample interval must become silence, not collapse PTS.
    collect(encoder.encode(pcm, 3064000));
    collect(encoder.flush());
    require_clip(packets.size() >= 4 && packets.front().pts_us < 3000000,
                 "AAC encoder priming must retain its true source timestamp");
    std::int64_t duration = 0;
    for (std::size_t i = 0; i < packets.size(); ++i) {
        require_clip(!packets[i].data.empty() && packets[i].duration_samples > 0, "AAC output must contain raw access units");
        if (i) {
            const auto delta = packets[i].pts_us - packets[i - 1].pts_us;
            require_clip(delta == 21333 || delta == 21334, "AAC source/sample clock drifted or overlap was duplicated");
        }
        duration += packets[i].duration_samples;
    }
    require_clip(duration == 5 * 1024, "AAC timeline must include gap and priming, but not overlapping PCM twice");
    require_clip(encoder.flush().empty(), "AAC flush must be idempotent");
    encoder.open();
    require_clip(encoder.flush().empty(), "empty reopened AAC encoder must not emit a fabricated timeline");
    encoder.open();
    bool overflow = false;
    try {
        encoder.encode(std::vector<float>(3 * 1024), std::numeric_limits<std::int64_t>::max() - 1000);
        encoder.flush();
    } catch (const std::overflow_error&) { overflow = true; }
    require_clip(overflow, "AAC output must not wrap a source timestamp into the negative range");
}

struct EncodedFixture {
    static constexpr std::int64_t origin = 2000000;
    std::vector<rt::EncodedAccessUnit> video;
    std::vector<rt::EncodedAudioPacket> audio;
    std::string config;
    EncodedFixture() {
        rt::H264StreamEncoder h264;
        h264.open(64, 48, 5);
        rt::AACStreamEncoder aac;
        aac.open();
        config = aac.config_hex();
        rt::AudioEngine cues;
        cues.start("synthetic", false);
        require_clip(cues.enqueue_cue(rt::AudioCue::Caution, origin + 1400000), "warning fixture cue admission failed");
        std::vector<float> pcm(9600);
        const auto collect = [&](std::vector<rt::EncodedAudioPacket> next) {
            for (auto& packet : next) audio.push_back(std::move(packet));
        };
        for (int i = 0; i < 46; ++i) {
            cv::Mat image(48, 64, CV_8UC3, cv::Scalar(20 + i, 80, 160 - i));
            auto packet = h264.encode(image, origin + i * 200000LL);
            const auto sei = rt::H264SeiCodec::encode("{\"frame\":" + std::to_string(i) + "}");
            // Prefixing SEI does not modify any encoder-produced NAL bytes.
            packet.annexb.insert(packet.annexb.begin(), sei.begin(), sei.end());
            video.push_back(std::move(packet));
            cues.render(pcm, origin + i * 200000LL);
            collect(aac.encode(pcm, origin + i * 200000LL));
        }
        collect(aac.flush());
        cues.stop();
    }
};
struct FormatCloser { void operator()(AVFormatContext* value) const { avformat_close_input(&value); } };
struct CodecCloser { void operator()(AVCodecContext* value) const { avcodec_free_context(&value); } };
struct FrameCloser { void operator()(AVFrame* value) const { av_frame_free(&value); } };
struct PacketCloser { void operator()(AVPacket* value) const { av_packet_free(&value); } };
struct DecodedClip {
    int frames = 0;
    std::int64_t first_video_us = -1;
    std::int64_t last_video_us = -1;
    std::int64_t first_audio_us = -1;
    std::int64_t audio_samples = 0;
    double audio_energy = 0;
    std::vector<std::string> metadata;
    std::vector<std::vector<std::uint8_t>> first_nals;
    std::vector<std::vector<std::uint8_t>> aac_packets;
};
DecodedClip decode_clip(const std::string& path) {
    AVFormatContext* raw_format = nullptr;
    require_clip(avformat_open_input(&raw_format, path.c_str(), nullptr, nullptr) >= 0, "open event clip failed");
    std::unique_ptr<AVFormatContext, FormatCloser> format(raw_format);
    require_clip(avformat_find_stream_info(format.get(), nullptr) >= 0, "probe event clip failed");
    const int video_stream = av_find_best_stream(format.get(), AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    const int audio_stream = av_find_best_stream(format.get(), AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
    require_clip(video_stream >= 0, "event clip has no video stream");
    const auto decoder = [&](int index) {
        std::unique_ptr<AVCodecContext, CodecCloser> codec;
        if (index < 0) return codec;
        const auto* implementation = avcodec_find_decoder(format->streams[index]->codecpar->codec_id);
        require_clip(implementation != nullptr, "event clip decoder unavailable");
        codec.reset(avcodec_alloc_context3(implementation));
        require_clip(codec && avcodec_parameters_to_context(codec.get(), format->streams[index]->codecpar) >= 0,
                     "event clip decoder parameters failed");
        codec->thread_count = 1;
        require_clip(avcodec_open2(codec.get(), implementation, nullptr) >= 0, "event clip decoder open failed");
        return codec;
    };
    auto video = decoder(video_stream), audio = decoder(audio_stream);
    std::unique_ptr<AVFrame, FrameCloser> frame(av_frame_alloc());
    std::unique_ptr<AVPacket, PacketCloser> packet(av_packet_alloc());
    require_clip(frame && packet, "allocate clip decode buffers failed");
    DecodedClip result;
    const auto receive = [&](AVCodecContext* codec, bool is_video, int stream) {
        while (true) {
            const int status = avcodec_receive_frame(codec, frame.get());
            if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) return;
            require_clip(status >= 0, "event clip failed independent decode");
            const auto pts = av_rescale_q(frame->best_effort_timestamp, format->streams[stream]->time_base,
                                          AVRational{1, 1000000});
            if (is_video) {
                if (!result.frames) {
                    result.first_video_us = pts;
                    require_clip((frame->flags & AV_FRAME_FLAG_KEY) != 0, "event clip first frame is not independently decodable");
                }
                ++result.frames;
                result.last_video_us = pts;
            } else {
                if (!result.audio_samples) result.first_audio_us = pts;
                result.audio_samples += frame->nb_samples;
                require_clip(frame->format == AV_SAMPLE_FMT_FLTP, "unexpected AAC decoder PCM format");
                const auto* samples = reinterpret_cast<const float*>(frame->data[0]);
                for (int i = 0; i < frame->nb_samples; ++i) result.audio_energy += samples[i] * samples[i];
            }
            av_frame_unref(frame.get());
        }
    };
    int status = 0;
    while ((status = av_read_frame(format.get(), packet.get())) >= 0) {
        if (packet->stream_index == video_stream) {
            const auto nals = rt::split_h264_avcc(std::span<const std::uint8_t>(packet->data, packet->size));
            if (result.first_nals.empty()) for (const auto nal : nals) result.first_nals.emplace_back(nal.begin(), nal.end());
            const auto metadata = rt::H264SeiCodec::extract_sei_from_avcc(std::span<const std::uint8_t>(packet->data, packet->size));
            result.metadata.insert(result.metadata.end(), metadata.begin(), metadata.end());
            require_clip(avcodec_send_packet(video.get(), packet.get()) >= 0, "submit event H264 failed");
            receive(video.get(), true, video_stream);
        } else if (packet->stream_index == audio_stream) {
            result.aac_packets.emplace_back(packet->data, packet->data + packet->size);
            require_clip(avcodec_send_packet(audio.get(), packet.get()) >= 0, "submit event AAC failed");
            receive(audio.get(), false, audio_stream);
        }
        av_packet_unref(packet.get());
    }
    require_clip(status == AVERROR_EOF, "event clip demux failed before EOF");
    require_clip(avcodec_send_packet(video.get(), nullptr) >= 0, "flush event H264 failed");
    receive(video.get(), true, video_stream);
    if (audio) {
        require_clip(avcodec_send_packet(audio.get(), nullptr) >= 0, "flush event AAC failed");
        receive(audio.get(), false, audio_stream);
    }
    return result;
}
void feed_until(rt::EventClipRecorder& recorder, const EncodedFixture& fixture,
                std::size_t& v, std::size_t& a, std::int64_t through) {
    while (v < fixture.video.size() && fixture.video[v].pts_us <= through) {
        recorder.append_video(fixture.video[v++]);
        while (a < fixture.audio.size() && fixture.audio[a].pts_us <= fixture.video[v - 1].pts_us)
            recorder.append_audio(fixture.audio[a++]);
    }
}
void test_clip_decode_history_and_writer(const EncodedFixture& fixture) {
    TempClips files;
    auto config = clip_config(files.path);
    config.audio_enabled = true;
    config.audio_config = fixture.config;
    rt::EventClipRecorder recorder(config);
    std::atomic<bool> stop{false};
    std::atomic<unsigned> observations{0};
    std::thread observer([&] {
        while (!stop.load(std::memory_order_relaxed)) {
            recorder.stats();
            if (observations.fetch_add(1, std::memory_order_relaxed) == 0)
                observations.notify_one();
            std::this_thread::yield();
        }
    });
    struct JoinObserver {
        std::atomic<bool>& stop;
        std::thread& observer;
        ~JoinObserver() { stop.store(true, std::memory_order_relaxed); observer.join(); }
    } join{stop, observer};
    observations.wait(0, std::memory_order_relaxed);
    std::size_t v = 0, a = 0;
    const auto trigger = EncodedFixture::origin + 6000000;
    feed_until(recorder, fixture, v, a, trigger);
    const auto original = recorder.stats();
    require_clip(trigger - original.earliest_pts_us >= 5000000, "event snapshot lost requested pre-trigger history");
    require_clip(recorder.trigger(trigger), "event trigger with IDR history failed");
    // Repeated control events are rejected immediately, not queued or blocked.
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 10000; ++i) require_clip(!recorder.trigger(trigger), "active post-roll must reject duplicate trigger");
    require_clip(std::chrono::steady_clock::now() - start < std::chrono::milliseconds(500),
                 "event trigger admission blocked on writer/post-roll");
    feed_until(recorder, fixture, v, a, trigger + 3000000);
    while (a < fixture.audio.size()) recorder.append_audio(fixture.audio[a++]);
    require_clip(recorder.stats().earliest_pts_us > original.earliest_pts_us,
                 "live ring must keep trimming while an independent clip owns its snapshot");
    recorder.close();
    const auto stats = recorder.stats();
    require_clip(stats.error.empty() && stats.clips_saved_count == 1 && stats.pending_clips == 0,
                 "event writer failed or did not drain accepted work");
    const auto decoded = decode_clip(stats.latest_path);
    require_clip(decoded.frames >= 36 && decoded.first_video_us == 0 && decoded.last_video_us >= 7000000,
                 "event clip does not contain independently decodable pre5/post2 video with rebased PTS");
    require_clip(!decoded.metadata.empty() && decoded.metadata.front() == "{\"frame\":5}",
                 "event clip did not preserve original first-frame SEI/history");
    require_clip(decoded.audio_samples >= 7 * 48000 && decoded.first_audio_us >= -21334 && decoded.first_audio_us <= 21334 &&
                 decoded.audio_energy > 0.01, "event clip AAC did not decode on rebased video timeline with warning PCM");
    std::vector<std::vector<std::uint8_t>> expected_aac;
    for (const auto& packet : fixture.audio)
        if (packet.pts_us >= fixture.video[5].pts_us - 21334 && packet.pts_us < trigger + 2000000)
            expected_aac.push_back(packet.data);
    require_clip(decoded.aac_packets == expected_aac, "event clip changed or re-encoded original AAC packets");
    const auto nals = rt::split_h264_annexb(fixture.video[5].annexb);
    require_clip(nals.size() == decoded.first_nals.size(), "event remux changed H264 NAL count");
    for (std::size_t i = 0; i < nals.size(); ++i)
        require_clip(std::equal(nals[i].begin(), nals[i].end(), decoded.first_nals[i].begin(), decoded.first_nals[i].end()),
                     "event muxer re-encoded or changed an original H264/SEI NAL");
}
void test_manual_overlap_with_delayed_audio(const EncodedFixture& fixture) {
    TempClips files;
    auto config = clip_config(files.path);
    config.audio_enabled = true;
    config.audio_config = fixture.config;
    rt::EventClipRecorder recorder(config);
    std::size_t v = 0, a = 0;
    const auto origin = EncodedFixture::origin;
    feed_until(recorder, fixture, v, a, origin + 4000000);
    require_clip(recorder.trigger(origin + 4000000), "initial automatic clip admission failed");
    while (v < fixture.video.size() && fixture.video[v].pts_us <= origin + 6200000)
        recorder.append_video(fixture.video[v++]);
    require_clip(recorder.trigger(origin + 6200000, true), "manual event must extend active automatic post-roll");
    require_clip(recorder.stats().pending_clips == 1 && !recorder.trigger(origin + 6200000),
                 "extension must not admit another job or change automatic duplicate rejection");
    feed_until(recorder, fixture, v, a, origin + 9000000);
    while (a < fixture.audio.size()) recorder.append_audio(fixture.audio[a++]);
    recorder.close();
    const auto stats = recorder.stats();
    require_clip(stats.error.empty() && stats.clips_saved_count == 1 && stats.pending_clips == 0,
                 "extended event must remain bounded and drain exactly once");
    const auto decoded = decode_clip(stats.latest_path);
    require_clip(decoded.frames == 42 && decoded.first_video_us == 0 && decoded.last_video_us == 8200000,
                 "manual overlap lost pre5/post2 or the video frame skipped while waiting for AAC");
    require_clip(decoded.metadata.size() == 42 && decoded.audio_energy > 0.01,
                 "extended event must preserve original SEI and independently decoded warning AAC");
    for (std::size_t i = 0; i < decoded.metadata.size(); ++i)
        require_clip(decoded.metadata[i] == "{\"frame\":" + std::to_string(i) + "}",
                     "extended event has a missing or duplicate frame across its former end");
}
void test_media_reopen_and_rebase(const EncodedFixture& fixture) {
    TempClips files;
    const auto path = (files.path / "reopen.mp4").string();
    rt::FMP4EncodedMuxer muxer;
    muxer.open(path, 64, 48, 5, fixture.video.front(), false);
    auto invalid = fixture.video.front();
    invalid.pts_us = std::numeric_limits<std::int64_t>::min() + 1;
    bool rejected = false;
    try { muxer.append_video(invalid); } catch (const std::invalid_argument&) { rejected = true; }
    require_clip(rejected, "clip accepted a timestamp which overflows when rebased");
    muxer.append_video(fixture.video.front());
    muxer.finish();
    rt::FFmpegVideoReader reader;
    std::stop_source stopped;
    stopped.request_stop();
    bool cancelled = false;
    try { reader.open(path, false, 2000, stopped.get_token()); }
    catch (const rt::MediaInputError& error) { cancelled = error.kind() == rt::MediaInputErrorKind::Cancelled; }
    rt::MediaFrame frame;
    require_clip(cancelled && !reader.read(frame), "pre-cancelled rewind opened a fresh decoder");
    reader.open(path, false);
    require_clip(reader.read(frame) && !frame.bgr.empty() && !reader.read(frame),
                 "a cancelled rewind prevented a fresh local session from reaching EOF");
}

void test_early_audio_and_retriggers(const EncodedFixture& fixture) {
    TempClips files;
    auto config = clip_config(files.path);
    config.audio_enabled = true;
    config.audio_config = fixture.config;
    config.pre_seconds = 0;
    config.post_seconds = 1;
    const auto origin = EncodedFixture::origin;
    rt::EventClipRecorder recorder(config);
    recorder.append_audio(fixture.audio[0]);
    recorder.append_audio(fixture.audio[1]);
    recorder.append_video(fixture.video[0]);
    require_clip(recorder.trigger(origin), "first GOP was unavailable after AAC priming");
    for (std::size_t i = 1; i <= 11; ++i) recorder.append_video(fixture.video[i]);
    for (int i = 0; i < 8; ++i)
        require_clip(recorder.trigger(fixture.video[11].pts_us, true), "rapid manual extension rejected");
    for (std::size_t i = 2; i < fixture.audio.size() && fixture.audio[i].pts_us < origin + 2200000; ++i)
        recorder.append_audio(fixture.audio[i]);
    recorder.close();
    const auto stats = recorder.stats();
    require_clip(stats.error.empty() && stats.clips_saved_count == 1 && stats.pending_clips == 0,
                 "rapid extensions must finalize exactly one clip");
    const auto clip = decode_clip(stats.latest_path);
    require_clip(clip.frames == 12 && clip.last_video_us == 2200000,
                 "delayed AAC with short history lost a GOP during extension");
    require_clip(clip.aac_packets.size() >= 2 && clip.aac_packets[0] == fixture.audio[0].data &&
                 clip.aac_packets[1] == fixture.audio[1].data, "audio preceding the first video append lost priming");

    config.post_seconds = 0;
    config.max_bytes = sizeof(rt::EncodedAccessUnit) + std::max(fixture.video[0].annexb.size(), fixture.video[5].annexb.size());
    rt::EventClipRecorder bounded(config);
    bounded.append_video(fixture.video[0]);
    require_clip(bounded.trigger(origin), "bounded initial trigger failed");
    bounded.append_video(fixture.video[5]);
    require_clip(!bounded.trigger(fixture.video[5].pts_us, true) && bounded.stats().rejected_triggers == 1,
                 "byte-capped manual extension was not counted as rejected");
    bounded.close();
    require_clip(bounded.stats().clips_saved_count == 1 && !bounded.stats().error.empty(),
                 "byte-capped extension lost the admitted clip or hid early finalization");

    rt::EventClipRecorder invalid(config);
    auto packet = fixture.audio.front();
    packet.duration_samples = 96000;
    packet.pts_us = std::numeric_limits<std::int64_t>::max() - 1500000;
    invalid.append_audio(packet);
    require_clip(!invalid.stats().error.empty(), "AAC packet end must not overflow the source clock");
}

void test_short_history_and_eof(const EncodedFixture& fixture) {
    TempClips files;
    rt::EventClipRecorder recorder(clip_config(files.path));
    recorder.append_video(fixture.video[0]);
    require_clip(recorder.trigger(fixture.video[0].pts_us), "short IDR history must be accepted");
    recorder.append_video(fixture.video[1]);
    recorder.close();
    const auto stats = recorder.stats();
    require_clip(stats.error.empty() && stats.clips_saved_count == 1, "EOF must finalize incomplete post-roll");
    const auto decoded = decode_clip(stats.latest_path);
    require_clip(decoded.frames == 2 && decoded.first_video_us == 0 && decoded.last_video_us == 200000,
                 "EOF clip did not retain short history or source PTS");
}
void test_queued_writer(const EncodedFixture& fixture) {
    TempClips files;
    auto config = clip_config(files.path);
    config.pre_seconds = 0;
    config.post_seconds = 0;
    rt::EventClipRecorder recorder(config);
    std::uint64_t accepted = 0;
    for (std::size_t i = 0; i < 16; ++i) {
        recorder.append_video(fixture.video[i]);
        if (recorder.trigger(fixture.video[i].pts_us)) ++accepted;
        require_clip(recorder.stats().pending_clips <= 2, "concurrent writer exceeded its accepted-job bound");
    }
    recorder.close();
    const auto stats = recorder.stats();
    require_clip(accepted > 0 && stats.clips_saved_count == accepted && stats.pending_clips == 0 && stats.error.empty(),
                 "concurrent writer lost an admitted event clip during drain");
    std::uint64_t files_saved = 0;
    for (const auto& entry : std::filesystem::directory_iterator(files.path)) {
        require_clip(entry.path().extension() == ".mp4", "writer left an unfinished temporary clip");
        const auto decoded = decode_clip(entry.path().string());
        require_clip(decoded.frames > 0 && decoded.first_video_us == 0, "queued event lost its independent IDR origin");
        ++files_saved;
    }
    require_clip(files_saved == accepted, "concurrent writer overwrote an accepted output path");
}
void test_writer_error_and_bounded_admission(const EncodedFixture& fixture) {
    TempClips files;
    const auto not_directory = files.path / "file";
    { std::ofstream file(not_directory); file << "not a directory"; }
    auto config = clip_config(not_directory);
    config.post_seconds = 0;
    rt::EventClipRecorder recorder(config);
    recorder.append_video(fixture.video.front());
    // File-system failure belongs to the writer; trigger itself never opens it.
    const auto before = std::chrono::steady_clock::now();
    require_clip(recorder.trigger(fixture.video.front().pts_us), "first write job was not admitted asynchronously");
    for (int i = 0; i < 1000; ++i) {
        recorder.trigger(fixture.video.front().pts_us);
        require_clip(recorder.stats().pending_clips <= 2, "event writer queue is unbounded");
    }
    require_clip(std::chrono::steady_clock::now() - before < std::chrono::milliseconds(500),
                 "bounded admission waited for file I/O or writer capacity");
    recorder.close();
    require_clip(!recorder.stats().error.empty() && recorder.stats().clips_saved_count == 0 &&
                 recorder.stats().pending_clips == 0, "writer error was hidden or close did not drain failed jobs");
}
}

void test_av8_clip() {
    test_history_and_memory();
    test_aac_sample_timeline();
    const EncodedFixture fixture;
    test_clip_decode_history_and_writer(fixture);
    test_manual_overlap_with_delayed_audio(fixture);
    test_media_reopen_and_rebase(fixture);
    test_early_audio_and_retriggers(fixture);
    test_short_history_and_eof(fixture);
    test_queued_writer(fixture);
    test_writer_error_and_bounded_admission(fixture);
}
