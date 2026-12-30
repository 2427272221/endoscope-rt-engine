#include "ffmpeg_media_io.hpp"
#include "h264_sei_codec.hpp"
#include "audio_engine.hpp"
#include "av_sync_controller.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/error.h>
#include <libavutil/mathematics.h>
}

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr AVRational kUs{1, 1000000};
constexpr AVRational kSamples{1, 48000};
using Clock = std::chrono::steady_clock;
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
void check(int code, const char* message) {
    if (code >= 0) return;
    char error[AV_ERROR_MAX_STRING_SIZE]{};
    av_strerror(code, error, sizeof(error));
    throw std::runtime_error(std::string(message) + ": " + error);
}
double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
struct Options {
    std::string video, baseline, dual, json;
    int limit = 242, gap_frame = -1, overlap_frame = -1, audio_delay_us = 0;
    bool empty_pcm = false;
};
Options options(int argc, char** argv) {
    Options out;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--empty-pcm") { out.empty_pcm = true; continue; }
        require(++i < argc, "missing option value");
        const std::string value = argv[i];
        if (key == "--video") out.video = value;
        else if (key == "--video-only") out.baseline = value;
        else if (key == "--dual") out.dual = value;
        else if (key == "--json") out.json = value;
        else if (key == "--limit" || key == "--gap-frame" || key == "--overlap-frame" || key == "--audio-delay-us") {
            std::size_t used = 0;
            const int number = std::stoi(value, &used);
            require(used == value.size(), "invalid integer option");
            if (key == "--limit") out.limit = number;
            else if (key == "--gap-frame") out.gap_frame = number;
            else if (key == "--overlap-frame") out.overlap_frame = number;
            else out.audio_delay_us = number;
        } else throw std::invalid_argument("unknown av3_probe option");
    }
    require(!out.video.empty() && !out.baseline.empty() && !out.dual.empty() && !out.json.empty() &&
            out.limit > 0 && out.limit <= 242 && out.gap_frame >= -1 && out.gap_frame < out.limit &&
            out.overlap_frame >= -1 && out.overlap_frame < out.limit && out.overlap_frame != 0 &&
            out.audio_delay_us >= 0 && out.audio_delay_us <= 200000,
            "av3_probe --video PATH --video-only PATH --dual PATH --json PATH [--limit 1..242] [--gap-frame N] [--empty-pcm] [--audio-delay-us N] [--overlap-frame N]");
    std::vector<std::filesystem::path> paths;
    for (const auto& path : {out.video, out.baseline, out.dual, out.json}) {
        const auto canonical = std::filesystem::weakly_canonical(path);
        require(std::find(paths.begin(), paths.end(), canonical) == paths.end(), "probe paths must differ");
        paths.push_back(canonical);
    }
    for (const auto& path : {out.baseline, out.dual, out.json})
        require(!std::filesystem::exists(path), "probe refuses to overwrite artifacts");
    return out;
}
struct Sample {
    rt::MediaFrame frame;
    std::string metadata;
    std::vector<float> pcm, capture;
    rt::AudioStats audio;
    rt::AvSyncSnapshot sync;
    std::int64_t start_sample = 0;
    std::int64_t pcm_pts_us = -1;
    bool cue = false;
};
struct Recording {
    double wall_ms = 0, video_encode_ms = 0, audio_encode_ms = 0;
    std::uint64_t bytes = 0, frames = 0, samples = 0, padding = 0, gaps = 0, overlaps = 0;
    std::string video_backend, audio_backend;
};
Recording record(const std::string& path, const std::vector<Sample>& samples,
                 int width, int height, double fps, bool audio, bool empty_pcm) {
    rt::FMP4VideoRecorder recorder;
    const auto begin = Clock::now();
    // Bounded by the explicit 242-frame probe limit, so this benchmark measures
    // encoding/muxing, not scheduling-dependent queue loss or admission retries.
    if (audio) recorder.open(path, width, height, fps, samples.size());
    else recorder.open(path, width, height, fps, samples.size(), false);
    for (const auto& sample : samples) {
        const auto pcm = empty_pcm ? std::span<const float>{} : std::span<const float>(sample.pcm);
        require(recorder.append(sample.frame.bgr, sample.frame.pts_us, sample.metadata, pcm, sample.pcm_pts_us),
                "probe recording admission failed");
    }
    recorder.close();
    require(recorder.error().empty(), recorder.error().c_str());
    require(recorder.dropped() == 0 && recorder.encoded() == samples.size(), "probe recording lost video");
    return {milliseconds(begin), recorder.encode_ms(), recorder.audio_encode_ms(),
            std::filesystem::file_size(path), recorder.encoded(), recorder.audio_samples(),
            recorder.audio_padding_samples(), recorder.audio_gap_samples(), recorder.audio_overlap_samples(),
            recorder.backend(), recorder.audio_backend()};
}
struct FormatDelete { void operator()(AVFormatContext* p) const { avformat_close_input(&p); } };
struct CodecDelete { void operator()(AVCodecContext* p) const { avcodec_free_context(&p); } };
struct PacketDelete { void operator()(AVPacket* p) const { av_packet_free(&p); } };
struct FrameDelete { void operator()(AVFrame* p) const { av_frame_free(&p); } };
using Codec = std::unique_ptr<AVCodecContext, CodecDelete>;
struct Demux {
    std::uint64_t video_packets = 0, audio_packets = 0, video_frames = 0;
    std::uint64_t decoded_audio_samples = 0, timeline_audio_samples = 0, sei_matches = 0;
    int audio_streams = 0, video_streams = 0;
    std::int64_t first_audio_pts_us = 0;
    std::vector<float> pcm;
    std::vector<std::int64_t> video_pts;
    double cue_energy = 0;
};
Demux demux(const std::string& path, const std::vector<Sample>& expected,
            std::int64_t timeline_samples, bool audio, bool tail = false) {
    AVFormatContext* raw = nullptr;
    check(avformat_open_input(&raw, path.c_str(), nullptr, nullptr), "reopen recording");
    std::unique_ptr<AVFormatContext, FormatDelete> format(raw);
    check(avformat_find_stream_info(raw, nullptr), "read recorded streams");
    Demux result;
    std::vector<Codec> codecs(raw->nb_streams);
    std::vector<std::int64_t> last_pts(raw->nb_streams, AV_NOPTS_VALUE), last_dts = last_pts;
    std::vector<std::uint8_t> covered(static_cast<std::size_t>(timeline_samples), 0);
    result.pcm.resize(static_cast<std::size_t>(timeline_samples), 0);
    for (unsigned i = 0; i < raw->nb_streams; ++i) {
        const auto* parameters = raw->streams[i]->codecpar;
        if (parameters->codec_type == AVMEDIA_TYPE_VIDEO) {
            require(parameters->codec_id == AV_CODEC_ID_H264, "recording video must be H.264");
            ++result.video_streams;
        } else if (parameters->codec_type == AVMEDIA_TYPE_AUDIO) {
            require(audio && parameters->codec_id == AV_CODEC_ID_AAC && parameters->sample_rate == 48000 &&
                    parameters->ch_layout.nb_channels == 1, "recording audio must be mono 48k AAC");
            ++result.audio_streams;
        } else continue;
        const auto* decoder = avcodec_find_decoder(parameters->codec_id);
        require(decoder != nullptr, "recorded stream decoder unavailable");
        codecs[i].reset(avcodec_alloc_context3(decoder));
        if (!codecs[i]) throw std::bad_alloc();
        check(avcodec_parameters_to_context(codecs[i].get(), parameters), "copy recorded decoder parameters");
        codecs[i]->pkt_timebase = raw->streams[i]->time_base;
        codecs[i]->thread_count = 1;
        check(avcodec_open2(codecs[i].get(), decoder, nullptr), "open recorded decoder");
    }
    require(result.video_streams == 1 && result.audio_streams == (audio ? 1 : 0), "wrong recording track count");
    std::unique_ptr<AVPacket, PacketDelete> packet(av_packet_alloc());
    std::unique_ptr<AVFrame, FrameDelete> frame(av_frame_alloc());
    if (!packet || !frame) throw std::bad_alloc();
    const auto receive = [&](unsigned stream) {
        while (true) {
            const int status = avcodec_receive_frame(codecs[stream].get(), frame.get());
            if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) break;
            if (tail && status < 0) break;
            check(status, "decode recorded frame");
            if (raw->streams[stream]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
                ++result.video_frames;
            } else {
                require(frame->format == AV_SAMPLE_FMT_FLTP && frame->ch_layout.nb_channels == 1 &&
                        frame->sample_rate == 48000, "unexpected decoded AAC PCM format");
                require(frame->best_effort_timestamp != AV_NOPTS_VALUE, "decoded AAC lost timestamp");
                const auto start = av_rescale_q(frame->best_effort_timestamp,
                    raw->streams[stream]->time_base, kSamples);
                if (result.decoded_audio_samples == 0)
                    result.first_audio_pts_us = av_rescale_q(start, kSamples, kUs);
                const auto* pcm = reinterpret_cast<const float*>(frame->extended_data[0]);
                result.decoded_audio_samples += frame->nb_samples;
                for (int j = 0; j < frame->nb_samples; ++j) {
                    const auto sample = start + j;
                    if (sample >= 0 && sample < timeline_samples) {
                        const auto at = static_cast<std::size_t>(sample);
                        result.pcm[at] = pcm[j];
                        covered[at] = 1;
                    }
                }
            }
            av_frame_unref(frame.get());
        }
    };
    int status = 0;
    while ((status = av_read_frame(raw, packet.get())) >= 0) {
        const auto stream = static_cast<unsigned>(packet->stream_index);
        if (stream >= codecs.size() || !codecs[stream]) { av_packet_unref(packet.get()); continue; }
        require(packet->pts != AV_NOPTS_VALUE && packet->dts != AV_NOPTS_VALUE &&
                (last_pts[stream] == AV_NOPTS_VALUE || packet->pts > last_pts[stream]) &&
                (last_dts[stream] == AV_NOPTS_VALUE || packet->dts > last_dts[stream]),
                "demuxed stream DTS/PTS not strictly increasing");
        last_pts[stream] = packet->pts;
        last_dts[stream] = packet->dts;
        const auto* parameters = raw->streams[stream]->codecpar;
        if (parameters->codec_type == AVMEDIA_TYPE_VIDEO) {
            const auto pts = av_rescale_q(packet->pts, raw->streams[stream]->time_base, kUs);
            result.video_pts.push_back(pts);
            if (!tail) {
                const auto index = static_cast<std::size_t>(result.video_packets);
                require(index < expected.size(), "recording has extra video packet");
                const bool avcc = parameters->extradata_size >= 5 && parameters->extradata[0] == 1;
                const auto bytes = std::span<const std::uint8_t>(packet->data, packet->size);
                const auto sei = avcc ? rt::H264SeiCodec::extract_sei_from_avcc(bytes, (parameters->extradata[4] & 3) + 1)
                                      : rt::H264SeiCodec::extract_sei_from_annexb(bytes);
                require(sei.size() == 1 && sei.front() == expected[index].metadata,
                        "recording SEI count/PTS/boxes do not match admitted metadata");
                const auto expected_pts = expected[index].frame.pts_us - expected.front().frame.pts_us;
                require(std::abs(pts - expected_pts) <= 1, "recording changed H.264 source-media PTS");
                ++result.sei_matches;
            }
            ++result.video_packets;
        } else ++result.audio_packets;
        const int sent = avcodec_send_packet(codecs[stream].get(), packet.get());
        if (!tail || sent >= 0) { check(sent, "submit recorded packet"); receive(stream); }
        av_packet_unref(packet.get());
    }
    if (!tail) require(status == AVERROR_EOF, "full recording demux failed");
    for (unsigned i = 0; i < codecs.size(); ++i) {
        if (!codecs[i]) continue;
        const int sent = avcodec_send_packet(codecs[i].get(), nullptr);
        if (sent >= 0) receive(i);
        else if (!tail) check(sent, "flush recorded decoder");
    }
    result.timeline_audio_samples = std::count(covered.begin(), covered.end(), std::uint8_t{1});
    for (const auto value : result.pcm) result.cue_energy += static_cast<double>(value) * value;
    if (!tail) {
        require(result.video_frames == expected.size() && result.sei_matches == expected.size(),
                "recording did not decode all admitted annotated video");
        if (audio) {
            require(result.timeline_audio_samples == static_cast<std::uint64_t>(timeline_samples),
                    "decoded AAC does not cover the full source-media sample timeline");
            require(result.decoded_audio_samples >= static_cast<std::uint64_t>(timeline_samples) &&
                    result.decoded_audio_samples <= static_cast<std::uint64_t>(timeline_samples + 3072),
                    "AAC decoded sample count exceeds priming/tail allowance");
        }
    }
    return result;
}
// Remove bytes from the last media payload, not merely the optional mfra index.
// Prefix decode is real corruption recovery; it is not a successful full decode.
std::uint64_t cut_tail(const std::string& source, const std::string& target) {
    std::ifstream in(source, std::ios::binary);
    require(static_cast<bool>(in), "cannot read tail-cut source");
    const auto size = std::filesystem::file_size(source);
    std::uint64_t position = 0, media_start = 0, media_end = 0;
    while (position + 8 <= size) {
        unsigned char header[16]{};
        in.seekg(static_cast<std::streamoff>(position));
        in.read(reinterpret_cast<char*>(header), 8);
        require(static_cast<bool>(in), "cannot read MP4 box");
        std::uint64_t length = 0;
        for (int i = 0; i < 4; ++i) length = (length << 8) | header[i];
        std::uint64_t header_size = 8;
        if (length == 1) {
            in.read(reinterpret_cast<char*>(header + 8), 8);
            length = 0;
            for (int i = 8; i < 16; ++i) length = (length << 8) | header[i];
            header_size = 16;
        } else if (!length) length = size - position;
        require(length >= header_size && length <= size - position, "invalid MP4 top-level box");
        if (std::equal(header + 4, header + 8, "mdat")) {
            media_start = position + header_size;
            media_end = position + length;
        }
        position += length;
    }
    require(media_end > media_start + 16, "no complete media payload to truncate");
    const auto cut = std::min<std::uint64_t>(128, (media_end - media_start) / 8);
    const auto keep = media_end - cut;
    in.clear();
    in.seekg(0);
    std::ofstream out(target, std::ios::binary);
    require(static_cast<bool>(out), "cannot create tail-cut recording");
    char buffer[65536];
    for (std::uint64_t copied = 0; copied < keep;) {
        const auto take = static_cast<std::streamsize>(std::min<std::uint64_t>(sizeof(buffer), keep - copied));
        in.read(buffer, take);
        out.write(buffer, take);
        require(static_cast<bool>(in) && static_cast<bool>(out), "cannot copy tail-cut recording");
        copied += take;
    }
    return size - keep;
}
struct TailCleanup {
    std::string path;
    ~TailCleanup() { std::error_code ignored; std::filesystem::remove(path, ignored); }
};
void write_record(std::ostream& out, const Recording& value, const Demux& decoded) {
    out << "{\"bytes\":" << value.bytes << ",\"wall_ms\":" << value.wall_ms
        << ",\"video_encode_ms\":" << value.video_encode_ms << ",\"audio_encode_ms\":" << value.audio_encode_ms
        << ",\"video_backend\":" << std::quoted(value.video_backend) << ",\"audio_backend\":" << std::quoted(value.audio_backend)
        << ",\"video_frames\":" << decoded.video_frames << ",\"audio_packets\":" << decoded.audio_packets
        << ",\"pcm_samples\":" << value.samples << ",\"padding_samples\":" << value.padding
        << ",\"gap_samples\":" << value.gaps << ",\"overlap_samples\":" << value.overlaps
        << ",\"decoded_audio_samples\":" << decoded.decoded_audio_samples
        << ",\"timeline_audio_samples\":" << decoded.timeline_audio_samples
        << ",\"first_audio_pts_us\":" << decoded.first_audio_pts_us
        << ",\"sei_matches\":" << decoded.sei_matches << ",\"cue_energy\":" << decoded.cue_energy << '}';
}
}  // namespace

int main(int argc, char** argv) try {
    const auto args = options(argc, argv);
    cv::setNumThreads(1);
    rt::FFmpegVideoReader reader;
    reader.open(args.video, false);
    const auto width = reader.width(), height = reader.height();
    const auto fps = reader.fps();
    const auto nominal_us = av_rescale_q(1, av_inv_q(av_d2q(fps, 1001000)), kUs);
    std::vector<Sample> samples;
    samples.reserve(args.limit);
    for (int i = 0; i < args.limit; ++i) {
        Sample sample;
        if (!reader.read(sample.frame)) break;
        if (args.gap_frame >= 0 && i >= args.gap_frame) sample.frame.pts_us += 2 * nominal_us;
        sample.metadata = "{\"frame_index\":" + std::to_string(i) + ",\"pts_us\":" +
            std::to_string(sample.frame.pts_us) + ",\"tracks\":[{\"id\":7,\"bbox\":[" +
            std::to_string(4 + i % 13) + ",8,20,24],\"class_id\":0,\"confidence\":0.875}]}";
        samples.push_back(std::move(sample));
    }
    reader.close();
    require(!samples.empty(), "source has no frames");
    const auto origin = samples.front().frame.pts_us;
    std::int64_t generated_samples = 0;
    double pcm_energy = 0;
    // Exercise the production synthetic capture/cue mixer and clock controller.
    // Their sample clock is observed, never assigned from the current video PTS.
    // The muted twin provides identical capture without cues for onset detection.
    // This is source-media replay, not wall-clock pacing or hardware drift proof.
    rt::AvSyncController sync;
    rt::AudioEngine audio, capture;
    audio.set_time_origin(sync.time_origin());
    capture.set_time_origin(sync.time_origin());
    audio.start("synthetic", args.empty_pcm);
    capture.start("synthetic", true);
    require(audio.backend() == "synthetic" && capture.backend() == "synthetic", "probe did not use synthetic capture");
    sync.set_audio_enabled(true);
    for (std::size_t i = 0; i < samples.size(); ++i) {
        auto& sample = samples[i];
        const auto video_sample = av_rescale_q(sample.frame.pts_us - origin, kUs, kSamples);
        const auto end = av_rescale_q(sample.frame.pts_us - origin + nominal_us, kUs, kSamples);
        const auto count = end - video_sample;
        if (args.audio_delay_us || args.overlap_frame >= 0) {
            sample.pcm_pts_us = sample.frame.pts_us + args.audio_delay_us;
            if (static_cast<int>(i) == args.overlap_frame)
                sample.pcm_pts_us = samples[i - 1].frame.pts_us + args.audio_delay_us;
        }
        sample.start_sample = av_rescale_q((sample.pcm_pts_us >= 0 ? sample.pcm_pts_us : sample.frame.pts_us) - origin,
                                          kUs, kSamples);
        require(count > 0 && count <= 48000, "source frame interval outside probe bounds");
        sample.pcm.resize(static_cast<std::size_t>(count), 0);
        sample.capture.resize(static_cast<std::size_t>(count), 0);
        sample.cue = i % 12 == std::min<std::size_t>(2, samples.size() - 1);
        if (sample.cue && !args.empty_pcm)
            require(audio.enqueue_cue(rt::AudioCue::Confirmed, sample.frame.pts_us), "production cue queue overflowed");
        audio.render(sample.pcm, sample.frame.pts_us);
        capture.render(sample.capture, sample.frame.pts_us);
        sample.audio = audio.stats();
        require(sample.audio.audio_sample_rate == 48000, "production audio sample rate changed");
        sync.observe_video(sample.frame.pts_us, sample.frame.pts_us);
        sync.observe_audio(sample.audio.audio_pts_us, sample.audio.audio_pts_us);
        sample.sync = sync.snapshot();
        if (args.empty_pcm) {
            // Explicit legacy-empty-PCM check is separate from the enabled engine path.
            std::fill(sample.pcm.begin(), sample.pcm.end(), 0.0f);
            std::fill(sample.capture.begin(), sample.capture.end(), 0.0f);
        }
        for (const auto value : sample.pcm) pcm_energy += static_cast<double>(value) * value;
        generated_samples = std::max(generated_samples, sample.start_sample + count);
    }
    audio.stop();
    capture.stop();
    const auto baseline = record(args.baseline, samples, width, height, fps, false, args.empty_pcm);
    const auto dual = record(args.dual, samples, width, height, fps, true, args.empty_pcm);
    require(dual.samples == static_cast<std::uint64_t>(generated_samples), "recorder PCM sample counter mismatch");
    require((dual.samples + dual.padding) % 1024 == 0 && dual.padding < 1024,
            "AAC partial-tail padding accounting mismatch");
    const auto baseline_decoded = demux(args.baseline, samples, 0, false);
    const auto dual_decoded = demux(args.dual, samples, generated_samples, true);
    require(baseline_decoded.video_pts == dual_decoded.video_pts, "dual-track mux changed paired video PTS");
    if (!args.empty_pcm) require(dual_decoded.cue_energy > 0.1 && pcm_energy > 0.1, "AAC lost all diagnostic cues");
    else require(dual_decoded.cue_energy < 1e-6, "empty PCM did not produce silence");
    double gap_energy = 0;
    if (args.gap_frame > 0 && static_cast<std::size_t>(args.gap_frame) < samples.size()) {
        const auto right = samples[static_cast<std::size_t>(args.gap_frame)].start_sample;
        const auto& previous = samples[static_cast<std::size_t>(args.gap_frame - 1)];
        const auto left = previous.start_sample + static_cast<std::int64_t>(previous.pcm.size());
        // Avoid AAC's transient edges: inspect the middle half of the real gap.
        for (auto at = left + (right - left) / 4; at < right - (right - left) / 4; ++at) {
            const auto value = dual_decoded.pcm[static_cast<std::size_t>(at)];
            gap_energy += static_cast<double>(value) * value;
        }
        require(gap_energy < 0.01, "discontinuity was compressed instead of filled with silence");
    }
    const auto tail_path = args.dual + ".tail.mp4";
    require(!std::filesystem::exists(tail_path), "tail-cut artifact already exists");
    TailCleanup tail{tail_path};
    const auto removed = cut_tail(args.dual, tail.path);
    const auto prefix = demux(tail.path, samples, generated_samples, true, true);
    require(prefix.video_frames > 0 && prefix.decoded_audio_samples > 0, "tail cut left no decodable AV prefix");
    std::ofstream out(args.json);
    require(static_cast<bool>(out), "cannot create probe JSON");
    out.imbue(std::locale::classic());
    out << std::setprecision(12) << "{\"schema_version\":1,\"frames\":" << samples.size()
        << ",\"width\":" << width << ",\"height\":" << height << ",\"fps\":" << fps
        << ",\"sample_rate\":48000,\"source_pcm_energy\":" << pcm_energy
        << ",\"gap_silence_energy\":" << gap_energy << ",\"video_only\":";
    write_record(out, baseline, baseline_decoded);
    out << ",\"dual\":";
    write_record(out, dual, dual_decoded);
    out << ",\"tail_cut\":{\"removed_bytes\":" << removed << ",\"video_frames\":" << prefix.video_frames
        << ",\"decoded_audio_samples\":" << prefix.decoded_audio_samples << "},\"samples\":[";
    std::vector<double> cue_responses, aac_responses;
    std::vector<float> capture_timeline(static_cast<std::size_t>(generated_samples), 0);
    std::int64_t capture_cursor = 0;
    for (const auto& sample : samples) {
        const auto skip = std::min<std::int64_t>(sample.capture.size(), std::max<std::int64_t>(0, capture_cursor - sample.start_sample));
        std::copy(sample.capture.begin() + skip, sample.capture.end(),
                  capture_timeline.begin() + sample.start_sample + skip);
        capture_cursor = std::max(capture_cursor, sample.start_sample + static_cast<std::int64_t>(sample.capture.size()));
    }
    for (std::size_t i = 0; i < samples.size(); ++i) {
        if (i) out << ',';
        const auto& sample = samples[i];
        const auto video_us = sample.frame.pts_us - origin;
        const auto audio_us = sample.audio.audio_pts_us - origin;
        out << "{\"frame_index\":" << i << ",\"video_pts_us\":" << video_us
            << ",\"audio_pts_us\":" << audio_us << ",\"offset_ms\":" << sample.sync.av_sync_offset_ms
            << ",\"av_sync_state\":" << sample.sync.av_sync_state
            << ",\"sync_corrections\":" << sample.sync.sync_corrections
            << ",\"audio_rms_dbfs\":" << sample.audio.audio_rms_dbfs
            << ",\"acoustic_alerts_played\":" << sample.audio.acoustic_alerts_played
            << ",\"voice_markers_count\":" << sample.audio.voice_markers_count << '}';
        if (sample.cue && !args.empty_pcm) {
            bool generated_onset = false;
            for (std::size_t row = i; row < samples.size() && !generated_onset; ++row) {
                const auto& chunk = samples[row];
                for (std::size_t j = 0; j < chunk.pcm.size(); ++j) {
                    const auto time = chunk.audio.audio_pts_us + av_rescale_q(static_cast<std::int64_t>(j), kSamples, kUs);
                    if (time < sample.frame.pts_us) continue;
                    if (std::abs(chunk.pcm[j] - chunk.capture[j]) > 1e-7f) {
                        cue_responses.push_back((time - sample.frame.pts_us) / 1000.0);
                        generated_onset = true;
                        break;
                    }
                }
            }
            require(generated_onset, "production cue did not generate any nonzero PCM after its event");
            const auto first = std::max<std::int64_t>(0, sample.start_sample - 1024);
            const auto last = std::min<std::int64_t>(generated_samples, sample.start_sample + 4096);
            auto detected = last;
            for (auto at = first; at < last; ++at) {
                const auto at_index = static_cast<std::size_t>(at);
                if (std::abs(dual_decoded.pcm[at_index] - capture_timeline[at_index]) > 0.04f) { detected = at; break; }
            }
            require(detected != last, "AAC cue missing near its scheduled source-media timestamp");
            aac_responses.push_back((detected - av_rescale_q(video_us, kUs, kSamples)) * 1000.0 / 48000);
        }
    }
    out << "],\"cue_response_ms\":[";
    for (std::size_t i = 0; i < cue_responses.size(); ++i) { if (i) out << ','; out << cue_responses[i]; }
    out << "],\"aac_cue_response_ms\":[";
    for (std::size_t i = 0; i < aac_responses.size(); ++i) { if (i) out << ','; out << aac_responses[i]; }
    out << "]}\n";
    out.flush();
    require(static_cast<bool>(out), "cannot write probe JSON");
    std::cout << "av3_probe: " << samples.size() << " paired annotated frames; " << dual.samples
              << " PCM samples; " << prefix.video_frames << " tail-prefix frames decoded\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "av3_probe: " << error.what() << '\n';
    return 1;
}
