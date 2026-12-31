#include "ffmpeg_media_io.hpp"
#include "bounded_queue.hpp"
#include "h264_sei_codec.hpp"
#include "simd_color.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/error.h>
#include <libavutil/hwcontext.h>
#include <libavutil/mem.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace rt {
namespace {

using Clock = std::chrono::steady_clock;
constexpr AVRational kMicroseconds{1, 1000000};

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void check_av(int result, const char* operation) {
    if (result >= 0) return;
    char text[AV_ERROR_MAX_STRING_SIZE]{};
    av_strerror(result, text, sizeof(text));
    throw std::runtime_error(std::string(operation) + ": " + text);
}

struct FrameDeleter {
    void operator()(AVFrame* frame) const { av_frame_free(&frame); }
};
struct PacketDeleter {
    void operator()(AVPacket* packet) const { av_packet_free(&packet); }
};
using FramePtr = std::unique_ptr<AVFrame, FrameDeleter>;
using PacketPtr = std::unique_ptr<AVPacket, PacketDeleter>;

FramePtr make_frame() {
    FramePtr frame(av_frame_alloc());
    if (!frame) throw std::bad_alloc();
    return frame;
}
PacketPtr make_packet() {
    PacketPtr packet(av_packet_alloc());
    if (!packet) throw std::bad_alloc();
    return packet;
}

struct InputIo;

struct Input {
    InputIo* io = nullptr;
    std::atomic<bool> closing{false};
    AVFormatContext* format = nullptr;
    AVCodecContext* codec = nullptr;
    AVBufferRef* device = nullptr;
    SwsContext* sws = nullptr;
    FramePtr frame = make_frame();
    FramePtr software = make_frame();
    PacketPtr packet = make_packet();
    int stream = -1;
    bool hardware_attempt = false;

    ~Input() {
        // URL contexts retain a copy of our interrupt callback. Cancel cleanup
        // too (for example RTSP TEARDOWN after a failed probe), without cancelling
        // the next local-file software-decoder fallback session.
        closing.store(true, std::memory_order_relaxed);
        sws_freeContext(sws);
        avcodec_free_context(&codec);
        av_buffer_unref(&device);
        avformat_close_input(&format);
    }
};

AVPixelFormat choose_d3d11(AVCodecContext*, const AVPixelFormat* formats) {
    for (auto p = formats; *p != AV_PIX_FMT_NONE; ++p) {
        if (*p == AV_PIX_FMT_D3D11) return *p;
    }
    // Do not silently advertise a software decode as hardware success.
    return AV_PIX_FMT_NONE;
}

bool is_live_input(std::string_view path) {
    const auto starts_with = [path](std::string_view prefix) {
        if (path.size() < prefix.size()) return false;
        for (std::size_t i = 0; i < prefix.size(); ++i) {
            const unsigned char ch = static_cast<unsigned char>(path[i]);
            const char lower = ch >= 'A' && ch <= 'Z' ? static_cast<char>(ch + ('a' - 'A'))
                                                     : static_cast<char>(ch);
            if (lower != prefix[i]) return false;
        }
        return true;
    };
    return starts_with("rtsp://") || starts_with("udp://");
}

struct InputIo {
    std::atomic<bool> stopped{false};
    std::atomic<std::int64_t> deadline_us{0};
    int timeout_ms = 2000;
    bool live = false;

    static std::int64_t now_us() noexcept {
        return std::chrono::duration_cast<std::chrono::microseconds>(
            Clock::now().time_since_epoch()).count();
    }
    static int interrupt(void* opaque) noexcept {
        const auto& io = *static_cast<InputIo*>(opaque);
        const auto deadline = io.deadline_us.load(std::memory_order_relaxed);
        return io.stopped.load(std::memory_order_relaxed) ||
            (deadline != 0 && now_us() >= deadline);
    }
};

// Only the thread performing FFmpeg I/O changes deadlines; cancellation is
// independently atomic, including while open/probe is still on the caller.
struct InputOperation {
    InputIo& io;
    explicit InputOperation(InputIo& control) : io(control) {
        io.deadline_us.store(InputIo::now_us() + static_cast<std::int64_t>(io.timeout_ms) * 1000,
                             std::memory_order_relaxed);
    }
    ~InputOperation() { io.deadline_us.store(0, std::memory_order_relaxed); }

    void check(int result, const char* operation) const {
        if (io.stopped.load(std::memory_order_relaxed)) {
            throw MediaInputError(MediaInputErrorKind::Cancelled,
                                  std::string(operation) + ": input cancelled");
        }
        const auto deadline = io.deadline_us.load(std::memory_order_relaxed);
        if (result == AVERROR(ETIMEDOUT) || (deadline != 0 && InputIo::now_us() >= deadline)) {
            // Stream probing can return success after an interrupted underlying
            // read if it found partial parameters. Do not reuse that demux state.
            throw MediaInputError(MediaInputErrorKind::Timeout,
                                  std::string(operation) + ": input timeout");
        }
        if (result >= 0) return;
        // The FFmpeg DLL may use MinGW errno values, not the caller's MSVC
        // socket errno values. Exclude configuration/format errors instead of
        // comparing cross-CRT ECONN* integers for a network I/O failure.
        const bool disconnected = io.live && result != AVERROR(EINVAL) &&
            result != AVERROR(ENOMEM) && result != AVERROR_INVALIDDATA &&
            result != AVERROR_DEMUXER_NOT_FOUND && result != AVERROR_PROTOCOL_NOT_FOUND &&
            result != AVERROR_OPTION_NOT_FOUND;
        char text[AV_ERROR_MAX_STRING_SIZE]{};
        av_strerror(result, text, sizeof(text));
        throw MediaInputError(disconnected ? MediaInputErrorKind::Disconnected : MediaInputErrorKind::Other,
            std::string(operation) + (disconnected ? ": input disconnected: " : ": ") + text);
    }
};

struct AvOptions {
    AVDictionary* value = nullptr;
    ~AvOptions() { av_dict_free(&value); }
    void set(const char* key, const char* text) {
        check_av(av_dict_set(&value, key, text, 0), key);
    }
    void set(const char* key, std::int64_t number) {
        check_av(av_dict_set_int(&value, key, number, 0), key);
    }
};

void open_video_decoder(Input& input, const AVCodec* decoder, bool hardware, bool low_delay) {
    input.codec = avcodec_alloc_context3(decoder);
    if (!input.codec) throw std::bad_alloc();
    check_av(avcodec_parameters_to_context(input.codec,
             input.format->streams[input.stream]->codecpar), "copy video parameters");
    input.codec->pkt_timebase = input.format->streams[input.stream]->time_base;
    if (low_delay) input.codec->flags |= AV_CODEC_FLAG_LOW_DELAY;
    input.hardware_attempt = hardware;
    if (hardware) {
        bool compatible = false;
        for (int index = 0; const auto* config = avcodec_get_hw_config(decoder, index); ++index) {
            if (config->device_type == AV_HWDEVICE_TYPE_D3D11VA &&
                config->pix_fmt == AV_PIX_FMT_D3D11 &&
                (config->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX)) {
                compatible = true;
                break;
            }
        }
        if (!compatible) throw std::runtime_error("decoder has no D3D11VA device path");
        check_av(av_hwdevice_ctx_create(&input.device, AV_HWDEVICE_TYPE_D3D11VA,
                                       nullptr, nullptr, 0), "create D3D11VA device");
        input.codec->hw_device_ctx = av_buffer_ref(input.device);
        if (!input.codec->hw_device_ctx) throw std::bad_alloc();
        input.codec->get_format = choose_d3d11;
        input.codec->thread_count = 1;
    } else {
        input.codec->thread_count = low_delay ? 1 : 0;
        input.codec->thread_type = FF_THREAD_FRAME | FF_THREAD_SLICE;
    }
    check_av(avcodec_open2(input.codec, decoder, nullptr), "open video decoder");
}

std::unique_ptr<Input> open_input(const std::string& path, bool hardware, InputIo& io) {
    auto input = std::make_unique<Input>();
    input->io = &io;
    input->format = avformat_alloc_context();
    if (!input->format) throw std::bad_alloc();
    input->format->interrupt_callback.callback = [](void* opaque) noexcept -> int {
        const auto& source = *static_cast<Input*>(opaque);
        return source.closing.load(std::memory_order_relaxed) || InputIo::interrupt(source.io);
    };
    input->format->interrupt_callback.opaque = input.get();
    AvOptions options;
    if (io.live) {
        // Leave local-file probing defaults untouched. Protocol-specific options
        // not consumed by UDP are harmless and released with the dictionary.
        options.set("rtsp_transport", "tcp");
        options.set("fflags", "nobuffer");
        options.set("flags", "low_delay");
        // Live probing must finish before its wall deadline even for a source
        // paced in real time. Local inputs keep FFmpeg's original probe defaults.
        options.set("analyzeduration", std::min<std::int64_t>(500000, static_cast<std::int64_t>(io.timeout_ms) * 500));
        options.set("rw_timeout", static_cast<std::int64_t>(io.timeout_ms) * 1000);
    }
    {
        InputOperation operation(io);
        operation.check(avformat_open_input(&input->format, path.c_str(), nullptr, &options.value),
                        "open input");
    }
    {
        InputOperation operation(io);
        operation.check(avformat_find_stream_info(input->format, nullptr), "read stream info");
    }
    const AVCodec* decoder = nullptr;
    input->stream = av_find_best_stream(input->format, AVMEDIA_TYPE_VIDEO, -1, -1,
                                       &decoder, 0);
    check_av(input->stream, "find video stream");
    if (hardware) {
        try {
            open_video_decoder(*input, decoder, true, io.live);
        } catch (const std::bad_alloc&) {
            throw;
        } catch (const std::exception&) {
            // Device initialization is not a reason to reconnect a live input.
            avcodec_free_context(&input->codec);
            av_buffer_unref(&input->device);
            open_video_decoder(*input, decoder, false, io.live);
        }
    } else {
        open_video_decoder(*input, decoder, false, io.live);
    }
    return input;
}

struct Output {
    AVFormatContext* format = nullptr;
    AVCodecContext* codec = nullptr;
    AVStream* stream = nullptr;
    AVCodecContext* audio_codec = nullptr;
    AVStream* audio_stream = nullptr;
    FramePtr audio_frame;
    PacketPtr audio_packet;
    SwsContext* bgr_to_yuv = nullptr;
    SwsContext* yuv_to_nv12 = nullptr;
    FramePtr yuv;
    FramePtr nv12;
    PacketPtr packet;
    bool header_written = false;

    ~Output() {
        sws_freeContext(bgr_to_yuv);
        sws_freeContext(yuv_to_nv12);
        avcodec_free_context(&codec);
        avcodec_free_context(&audio_codec);
        if (format) {
            if (!(format->oformat->flags & AVFMT_NOFILE)) avio_closep(&format->pb);
            avformat_free_context(format);
        }
    }
};

void allocate_video_frame(AVFrame* frame, AVPixelFormat format, int width, int height) {
    frame->format = format;
    frame->width = width;
    frame->height = height;
    check_av(av_frame_get_buffer(frame, 32), "allocate video frame");
}

AVPixelFormat encoder_pixel_format(const AVCodec* codec) {
    const void* configs = nullptr;
    int count = 0;
    check_av(avcodec_get_supported_config(nullptr, codec, AV_CODEC_CONFIG_PIX_FORMAT,
                                         0, &configs, &count), "query encoder pixel formats");
    const auto* formats = static_cast<const AVPixelFormat*>(configs);
    if (!formats) return AV_PIX_FMT_YUV420P;
    for (int i = 0; i < count; ++i) {
        if (formats[i] == AV_PIX_FMT_YUV420P) return AV_PIX_FMT_YUV420P;
    }
    for (int i = 0; i < count; ++i) {
        if (formats[i] == AV_PIX_FMT_NV12) return AV_PIX_FMT_NV12;
    }
    throw std::runtime_error("H.264 encoder has no supported software 4:2:0 input");
}

void open_h264_encoder(Output& output, int width, int height, double fps,
                       bool global_header, bool streaming, std::string& backend,
                       int bitrate_kbps = 1200) {
    // Keep synchronous live startup off the hardware-driver probe path when
    // software encoding is available. QSV remains a fallback; recording still
    // prefers hardware. Backend telemetry always reports the actual encoder.
    const char* stream_names[]{"libx264", "h264_qsv"};
    const char* recorder_names[]{"h264_nvenc", "h264_qsv", "h264_amf", "libx264"};
    const auto names = streaming ? std::span<const char* const>(stream_names)
                                 : std::span<const char* const>(recorder_names);
    for (const char* name : names) {
        const AVCodec* encoder = avcodec_find_encoder_by_name(name);
        if (!encoder) continue;
        AVCodecContext* candidate = avcodec_alloc_context3(encoder);
        if (!candidate) throw std::bad_alloc();
        try {
            candidate->width = width;
            candidate->height = height;
            candidate->pix_fmt = encoder_pixel_format(encoder);
            // QSV timestamps traverse the Media SDK's 90 kHz clock. A
            // microsecond codec time base cannot round-trip arbitrary source
            // PTS through it (e.g. 1,066,666us returns 1,066,667us). Keep the
            // streaming codec clock native; source microseconds remain on the
            // EncodedAccessUnit used by RTP and are never reconstructed from it.
            candidate->time_base = streaming ? AVRational{1, 90000} : kMicroseconds;
            candidate->framerate = av_d2q(fps, 1001000);
            candidate->gop_size = std::max(1, static_cast<int>(std::ceil(fps)));
            candidate->max_b_frames = 0;
            candidate->bit_rate = streaming ? std::int64_t(bitrate_kbps) * 1000 : 4000000;
            if (streaming) {
                candidate->rc_max_rate = candidate->bit_rate;
                candidate->rc_buffer_size = bitrate_kbps * 1000;
            }
            candidate->thread_count = streaming ? 1 : 0;
            if (global_header) candidate->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
            if (streaming) candidate->flags |= AV_CODEC_FLAG_LOW_DELAY;
            AvOptions options;
            if (std::string_view(name) == "libx264") {
                options.set("preset", streaming ? "ultrafast" : "veryfast");
                options.set("tune", "zerolatency");
                // CRF overrides bit_rate in libx264. Streaming must use real
                // bitrate-controlled encoding so RTCP feedback changes output.
                if (!streaming) options.set("crf", "23");
                options.set("forced-idr", "1");
                if (streaming) {
                    options.set("bf", "0");
                    options.set("rc-lookahead", "0");
                }
                options.set("x264-params", streaming
                    ? "bframes=0:rc-lookahead=0:sync-lookahead=0:sliced-threads=1:repeat-headers=1:annexb=1"
                    : "bframes=0");
            } else if (std::string_view(name) == "h264_qsv") {
                options.set("async_depth", "1");
                options.set("look_ahead", "0");
                options.set("low_delay_brc", "1");
                options.set("forced_idr", "1");
                options.set("repeat_pps", "1");
            }
            check_av(avcodec_open2(candidate, encoder, &options.value), "open H.264 encoder");
            if (candidate->max_b_frames != 0 || candidate->has_b_frames != 0) {
                throw std::runtime_error("H.264 encoder did not disable B frames");
            }
            backend = name;
            output.codec = candidate;
            break;
        } catch (const std::bad_alloc&) {
            avcodec_free_context(&candidate);
            throw;
        } catch (const std::exception&) {
            avcodec_free_context(&candidate);
        }
    }
    if (!output.codec) throw std::runtime_error("no H.264 encoder could be opened");
    output.yuv = make_frame();
    output.packet = make_packet();
    allocate_video_frame(output.yuv.get(), AV_PIX_FMT_YUV420P, width, height);
    output.bgr_to_yuv = sws_getContext(width, height, AV_PIX_FMT_BGR24,
        width, height, AV_PIX_FMT_YUV420P, SWS_BILINEAR, nullptr, nullptr, nullptr);
    if (!output.bgr_to_yuv) throw std::runtime_error("create BGR to YUV420P converter");
    if (output.codec->pix_fmt == AV_PIX_FMT_NV12) {
        output.nv12 = make_frame();
        allocate_video_frame(output.nv12.get(), AV_PIX_FMT_NV12, width, height);
        output.yuv_to_nv12 = sws_getContext(width, height, AV_PIX_FMT_YUV420P,
            width, height, AV_PIX_FMT_NV12, SWS_POINT, nullptr, nullptr, nullptr);
        if (!output.yuv_to_nv12) throw std::runtime_error("create YUV420P to NV12 converter");
    }
}

AVFrame* convert_bgr(Output& output, const cv::Mat& bgr) {
    auto* frame = output.yuv.get();
    check_av(av_frame_make_writable(frame), "make YUV420P frame writable");
    const std::uint8_t* source[4]{bgr.data, nullptr, nullptr, nullptr};
    const int stride[4]{static_cast<int>(bgr.step), 0, 0, 0};
    if (sws_scale(output.bgr_to_yuv, source, stride, 0, bgr.rows,
                  frame->data, frame->linesize) != bgr.rows) {
        throw std::runtime_error("incomplete YUV420P conversion");
    }
    if (output.codec->pix_fmt == AV_PIX_FMT_NV12) {
        auto* nv12 = output.nv12.get();
        check_av(av_frame_make_writable(nv12), "make NV12 frame writable");
        if (sws_scale(output.yuv_to_nv12, frame->data, frame->linesize, 0,
                      bgr.rows, nv12->data, nv12->linesize) != bgr.rows) {
            throw std::runtime_error("incomplete NV12 packing");
        }
        frame = nv12;
    }
    return frame;
}

void open_aac_encoder(Output& output) {
    const auto* encoder = avcodec_find_encoder(AV_CODEC_ID_AAC);
    if (!encoder) throw std::runtime_error("AAC encoder unavailable");
    output.audio_codec = avcodec_alloc_context3(encoder);
    if (!output.audio_codec) throw std::bad_alloc();
    auto* codec = output.audio_codec;
    codec->sample_fmt = AV_SAMPLE_FMT_FLTP;
    codec->sample_rate = 48000;
    codec->time_base = AVRational{1, 48000};
    av_channel_layout_default(&codec->ch_layout, 1);
    codec->bit_rate = 96000;
    codec->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    check_av(avcodec_open2(codec, encoder, nullptr), "open mono 48k AAC encoder");
    if (codec->frame_size <= 0 || codec->sample_fmt != AV_SAMPLE_FMT_FLTP)
        throw std::runtime_error("AAC encoder requires unsupported PCM format");
    output.audio_frame = make_frame();
    output.audio_packet = make_packet();
    auto* frame = output.audio_frame.get();
    frame->format = codec->sample_fmt;
    frame->sample_rate = codec->sample_rate;
    frame->nb_samples = codec->frame_size;
    check_av(av_channel_layout_copy(&frame->ch_layout, &codec->ch_layout), "copy mono layout");
    check_av(av_frame_get_buffer(frame, 0), "allocate AAC PCM frame");
}

void write_output_header(Output& output, const std::string& path, bool audio_enabled) {
    if (audio_enabled) output.format->avoid_negative_ts = AVFMT_AVOID_NEG_TS_DISABLED;
    if (!(output.format->oformat->flags & AVFMT_NOFILE))
        check_av(avio_open(&output.format->pb, path.c_str(), AVIO_FLAG_WRITE), "open MP4 output");
    AvOptions options;
    options.set("movflags", audio_enabled
        ? "+frag_keyframe+empty_moov+default_base_moof+delay_moov"
        : "+frag_keyframe+empty_moov+default_base_moof");
    options.set("frag_duration", "1000000");
    if (audio_enabled) options.set("use_editlist", "1");
    check_av(avformat_write_header(output.format, &options.value), "write fragmented MP4 header");
    output.header_written = true;
    avio_flush(output.format->pb);
    check_av(output.format->pb->error, "flush fragmented MP4 header");
}

std::unique_ptr<Output> open_output(const std::string& path, int width, int height,
                                    double fps, std::string& backend, bool audio_enabled) {
    auto output = std::make_unique<Output>();
    check_av(avformat_alloc_output_context2(&output->format, nullptr, "mp4", path.c_str()),
             "allocate MP4 muxer");
    if (!output->format) throw std::bad_alloc();
    open_h264_encoder(*output, width, height, fps,
                      (output->format->oformat->flags & AVFMT_GLOBALHEADER) != 0,
                      false, backend);
    output->stream = avformat_new_stream(output->format, nullptr);
    if (!output->stream) throw std::bad_alloc();
    output->stream->time_base = kMicroseconds;
    output->stream->avg_frame_rate = output->codec->framerate;
    check_av(avcodec_parameters_from_context(output->stream->codecpar, output->codec),
             "copy encoder parameters");
    if (audio_enabled) {
        open_aac_encoder(*output);
        output->audio_stream = avformat_new_stream(output->format, nullptr);
        if (!output->audio_stream) throw std::bad_alloc();
        output->audio_stream->time_base = output->audio_codec->time_base;
        check_av(avcodec_parameters_from_context(output->audio_stream->codecpar, output->audio_codec),
                 "copy AAC parameters");
    }
    write_output_header(*output, path, audio_enabled);
    return output;
}

struct H264PacketLayout {
    std::vector<std::span<const std::uint8_t>> nals;
    bool annexb = true;
    unsigned length_size = 4;
};

H264PacketLayout packet_layout(const AVPacket& packet, const AVCodecContext& codec) {
    if (packet.size <= 0) throw std::runtime_error("empty H.264 packet");
    const std::span<const std::uint8_t> bytes(packet.data, packet.size);
    const bool avcc_config = codec.extradata_size >= 5 && codec.extradata[0] == 1;
    const unsigned length_size = avcc_config ? (codec.extradata[4] & 3) + 1 : 4;
    // avcC is authoritative when present. Otherwise Annex B is the normal
    // encoder output; validate complete framing before accepting either form.
    try {
        return {avcc_config ? split_h264_avcc(bytes, length_size) : split_h264_annexb(bytes),
                !avcc_config, length_size};
    } catch (const std::invalid_argument&) {
        return {avcc_config ? split_h264_annexb(bytes) : split_h264_avcc(bytes, length_size),
                avcc_config, length_size};
    }
}

bool is_vcl(std::span<const std::uint8_t> nal) {
    const auto type = nal[0] & 0x1f;
    return (type >= 1 && type <= 5) || type == 19 || type == 20 || type == 21;
}

void inject_sei(AVPacket& packet, const H264PacketLayout& layout,
                std::string_view metadata) {
    const auto vcl = std::find_if(layout.nals.begin(), layout.nals.end(), is_vcl);
    if (vcl == layout.nals.end()) throw std::runtime_error("SEI target packet has no VCL NAL");
    const auto sei = H264SeiCodec::encode(metadata);
    std::size_t insert = static_cast<std::size_t>(vcl->data() - packet.data);
    std::size_t prefix_size = layout.length_size;
    if (layout.annexb) {
        prefix_size = insert >= 4 && packet.data[insert - 4] == 0 ? 4 : 3;
    }
    insert -= prefix_size;
    const auto nal_size = sei.size() - 4;
    const auto added = layout.annexb ? sei.size() : layout.length_size + nal_size;
    if ((!layout.annexb && nal_size > ((std::uint64_t{1} << (8 * layout.length_size)) - 1)) ||
        added > static_cast<std::size_t>(std::numeric_limits<int>::max() - packet.size)) {
        throw std::length_error("H.264 SEI exceeds packet length capacity");
    }
    auto replacement = make_packet();
    check_av(av_new_packet(replacement.get(), packet.size + static_cast<int>(added)),
             "allocate SEI packet");
    check_av(av_packet_copy_props(replacement.get(), &packet), "preserve SEI packet properties");
    auto* target = replacement->data;
    std::copy_n(packet.data, insert, target);
    target += insert;
    if (layout.annexb) {
        target = std::copy(sei.begin(), sei.end(), target);
    } else {
        for (unsigned i = layout.length_size; i > 0; --i) {
            *target++ = static_cast<std::uint8_t>(nal_size >> (8 * (i - 1)));
        }
        target = std::copy(sei.begin() + 4, sei.end(), target);
    }
    std::copy(packet.data + insert, packet.data + packet.size, target);
    av_packet_unref(&packet);
    av_packet_move_ref(&packet, replacement.get());
}

void append_annexb(std::vector<std::uint8_t>& output, std::span<const std::uint8_t> nal) {
    output.insert(output.end(), {0, 0, 0, 1});
    output.insert(output.end(), nal.begin(), nal.end());
}

void cache_parameter_set(std::span<const std::uint8_t> nal,
                         std::vector<std::uint8_t>& sps, std::vector<std::uint8_t>& pps) {
    const auto type = nal[0] & 0x1f;
    if (type != 7 && type != 8) return;
    auto& cache = type == 7 ? sps : pps;
    if (!std::equal(cache.begin(), cache.end(), nal.begin(), nal.end())) {
        cache.assign(nal.begin(), nal.end());
    }
}

void cache_extradata(const AVCodecContext& codec, std::vector<std::uint8_t>& sps,
                     std::vector<std::uint8_t>& pps) {
    if (codec.extradata_size <= 0) return;
    const std::span<const std::uint8_t> bytes(codec.extradata, codec.extradata_size);
    if (bytes[0] != 1) {
        for (const auto nal : split_h264_annexb(bytes)) cache_parameter_set(nal, sps, pps);
        return;
    }
    if (bytes.size() < 7) throw std::runtime_error("truncated AVC configuration");
    std::size_t offset = 6;
    const auto read_sets = [&](unsigned count) {
        for (unsigned i = 0; i < count; ++i) {
            if (bytes.size() - offset < 2) throw std::runtime_error("truncated AVC parameter length");
            const std::size_t length = (static_cast<unsigned>(bytes[offset]) << 8) | bytes[offset + 1];
            offset += 2;
            if (!length || length > bytes.size() - offset) {
                throw std::runtime_error("truncated AVC parameter set");
            }
            cache_parameter_set(bytes.subspan(offset, length), sps, pps);
            offset += length;
        }
    };
    read_sets(bytes[5] & 31);
    if (offset == bytes.size()) throw std::runtime_error("missing AVC PPS count");
    read_sets(bytes[offset++]);
}

}  // namespace

struct FFmpegVideoReader::Impl {
    BoundedBlockingQueue<MediaFrame> frames{8};
    InputIo io;
    std::atomic<bool>& stopped = io.stopped;
    std::mutex lifecycle_mutex;
    std::unique_ptr<Input> input;
    std::thread worker;
    std::exception_ptr failure;
    std::mutex failure_mutex;
    std::string path;
    int width = 0;
    int height = 0;
    double fps = 0;
    std::int64_t last_pts = -1;
    std::int64_t pts_step = 1;
    std::uint64_t published = 0;
    double demux_pending_ms = 0;
    double decode_pending_ms = 0;
    bool yuv_simd_enabled = true;
    bool retain_yuv = false;

    ~Impl() { close(); }

    void request_interrupt() noexcept {
        stopped.store(true, std::memory_order_relaxed);
        frames.close();
    }

    void close() noexcept {
        request_interrupt();
        // open holds this lock until initialization and worker publication end.
        std::lock_guard lock(lifecycle_mutex);
        if (worker.joinable()) worker.join();
        input.reset();
    }

    void publish_frame(std::uint64_t& decoded, std::uint64_t skip) {
        ++decoded;
        if (decoded <= skip || stopped) return;
        auto* frame = input->frame.get();
        const auto raw_pts = frame->best_effort_timestamp;
        MediaFrame result;
        if (raw_pts != AV_NOPTS_VALUE) {
            result.pts_us = av_rescale_q(raw_pts,
                input->format->streams[input->stream]->time_base, kMicroseconds);
        } else {
            if (last_pts > std::numeric_limits<std::int64_t>::max() - pts_step) {
                throw std::runtime_error("video timestamps overflow microseconds");
            }
            result.pts_us = last_pts < 0 ? 0 : last_pts + pts_step;
        }
        if (result.pts_us < 0) result.pts_us = 0;
        if (result.pts_us <= last_pts) {
            if (last_pts > std::numeric_limits<std::int64_t>::max() - pts_step) {
                throw std::runtime_error("video timestamps overflow microseconds");
            }
            result.pts_us = last_pts + pts_step;
        }
        const auto conversion_start = Clock::now();
        const auto colorspace = frame->colorspace == AVCOL_SPC_UNSPECIFIED
            ? input->codec->colorspace : frame->colorspace;
        const auto color_range = frame->color_range == AVCOL_RANGE_UNSPECIFIED
            ? input->codec->color_range : frame->color_range;
        result.hw_decode_active = frame->format == AV_PIX_FMT_D3D11 && frame->hw_frames_ctx;
        if (result.hw_decode_active) {
            av_frame_unref(input->software.get());
            check_av(av_hwframe_transfer_data(input->software.get(), frame, 0),
                     "download D3D11VA video frame");
            frame = input->software.get();
        } else {
            const auto* descriptor = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(frame->format));
            if (!descriptor || (descriptor->flags & AV_PIX_FMT_FLAG_HWACCEL)) {
                throw std::runtime_error("unsupported decoder surface");
            }
        }
        if (frame->width <= 0 || frame->height <= 0) {
            throw std::runtime_error("invalid decoded video dimensions");
        }
        result.bgr.create(frame->height, frame->width, CV_8UC3);
        // swscale's default for untagged YUV420P is limited-range BT.601.
        // Explicit full-range/other matrices retain their configured swscale path.
        const bool bt601_limited =
            (color_range == AVCOL_RANGE_MPEG || color_range == AVCOL_RANGE_UNSPECIFIED) &&
            (colorspace == AVCOL_SPC_SMPTE170M || colorspace == AVCOL_SPC_BT470BG ||
             colorspace == AVCOL_SPC_UNSPECIFIED);
        if (bt601_limited && frame->format == AV_PIX_FMT_YUV420P) {
            result.yuv_simd_active = convert_yuv420p_to_bgr24(frame->data[0], frame->data[1],
                frame->data[2], frame->linesize[0], frame->linesize[1], frame->linesize[2],
                result.bgr.data, static_cast<std::ptrdiff_t>(result.bgr.step),
                frame->width, frame->height, yuv_simd_enabled);
        } else {
            input->sws = sws_getCachedContext(input->sws, frame->width, frame->height,
                static_cast<AVPixelFormat>(frame->format), frame->width, frame->height,
                AV_PIX_FMT_BGR24, SWS_BILINEAR, nullptr, nullptr, nullptr);
            if (!input->sws) throw std::runtime_error("create decoded BGR converter");
            int matrix = SWS_CS_DEFAULT;
            switch (colorspace) {
            case AVCOL_SPC_BT709: matrix = SWS_CS_ITU709; break;
            case AVCOL_SPC_FCC: matrix = SWS_CS_FCC; break;
            case AVCOL_SPC_BT470BG:
            case AVCOL_SPC_SMPTE170M: matrix = SWS_CS_ITU601; break;
            case AVCOL_SPC_SMPTE240M: matrix = SWS_CS_SMPTE240M; break;
            case AVCOL_SPC_BT2020_NCL:
            case AVCOL_SPC_BT2020_CL: matrix = SWS_CS_BT2020; break;
            default: break;
            }
            const auto* coefficients = sws_getCoefficients(matrix);
            check_av(sws_setColorspaceDetails(input->sws, coefficients,
                color_range == AVCOL_RANGE_JPEG, coefficients, 1, 0, 1 << 16, 1 << 16),
                "configure decoded color matrix");
            std::uint8_t* destination[4]{result.bgr.data, nullptr, nullptr, nullptr};
            int stride[4]{static_cast<int>(result.bgr.step), 0, 0, 0};
            const int rows = sws_scale(input->sws, frame->data, frame->linesize, 0,
                                      frame->height, destination, stride);
            if (rows != frame->height) throw std::runtime_error("incomplete decoded BGR conversion");
        }
        if (retain_yuv && bt601_limited &&
            (frame->format == AV_PIX_FMT_YUV420P || frame->format == AV_PIX_FMT_NV12)) {
            const bool nv12 = frame->format == AV_PIX_FMT_NV12;
            // Move all AVBufferRefs out of the decoder's reusable AVFrame.
            // A view copied into the inference queue can outlive the reader.
            std::shared_ptr<AVFrame> retained(make_frame());
            av_frame_move_ref(retained.get(), frame);
            const auto& src = *retained;
            result.yuv = {src.data[0], src.data[1], nv12 ? src.data[1] + 1 : src.data[2],
                src.width, src.height, src.linesize[0], src.linesize[1],
                src.linesize[nv12 ? 1 : 2], std::move(retained), nv12};
        }
        result.sws_ms = elapsed_ms(conversion_start);
        result.demux_ms = demux_pending_ms;
        result.decode_ms = decode_pending_ms;
        const auto pts = result.pts_us;
        if (!frames.push(std::move(result))) return;
        last_pts = pts;
        ++published;
        demux_pending_ms = 0;
        decode_pending_ms = 0;
    }

    int receive(std::uint64_t& decoded, std::uint64_t skip) {
        while (!stopped) {
            const auto start = Clock::now();
            const int status = avcodec_receive_frame(input->codec, input->frame.get());
            decode_pending_ms += elapsed_ms(start);
            if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) return status;
            check_av(status, "decode video frame");
            publish_frame(decoded, skip);
            av_frame_unref(input->frame.get());
        }
        return AVERROR_EXIT;
    }

    void send(AVPacket* packet, std::uint64_t& decoded, std::uint64_t skip) {
        while (!stopped) {
            const auto start = Clock::now();
            const int status = avcodec_send_packet(input->codec, packet);
            decode_pending_ms += elapsed_ms(start);
            if (status == AVERROR(EAGAIN)) {
                receive(decoded, skip);
                continue;
            }
            if (!packet && status == AVERROR_EOF) return;
            check_av(status, "submit video packet");
            receive(decoded, skip);
            return;
        }
    }

    void decode(std::uint64_t skip) {
        std::uint64_t decoded = 0;
        while (!stopped) {
            const auto start = Clock::now();
            int status;
            {
                InputOperation operation(io);
                status = av_read_frame(input->format, input->packet.get());
                if (stopped) return;
                operation.check(status == AVERROR_EOF && !io.live ? 0 : status, "demux video packet");
            }
            demux_pending_ms += elapsed_ms(start);
            if (status == AVERROR_EOF) {
                send(nullptr, decoded, skip);
                if (!stopped && decoded < skip) {
                    throw std::runtime_error("CPU replay ended before the hardware resume frame");
                }
                return;
            }
            if (stopped) return;
            check_av(status, "demux video packet");
            if (input->packet->stream_index == input->stream) {
                send(input->packet.get(), decoded, skip);
            }
            av_packet_unref(input->packet.get());
        }
    }

    void run() noexcept {
        try {
            try {
                decode(0);
            } catch (const MediaInputError&) {
                // A timeout/disconnect is not a hardware-decoder failure.
                throw;
            } catch (...) {
                if (stopped) return;
                if (!input->hardware_attempt || io.live) throw;
                // Reopen from the beginning and discard exactly the already-published
                // display-order frames, including those still in the bounded queue.
                // Unlike a timestamp seek this also works for missing/duplicate PTS.
                input.reset();
                input = open_input(path, false, io);
                decode(published);
            }
        } catch (...) {
            if (!stopped) {
                std::lock_guard lock(failure_mutex);
                failure = std::current_exception();
            }
        }
        frames.close();
    }
};

FFmpegVideoReader::FFmpegVideoReader() = default;
FFmpegVideoReader::~FFmpegVideoReader() { close(); }

void FFmpegVideoReader::open(const std::string& path, bool prefer_hardware, int timeout_ms,
                             std::stop_token cancel_open) {
    if (path.empty()) throw std::invalid_argument("empty video input path");
    if (timeout_ms <= 0 || timeout_ms > 60000) {
        throw std::invalid_argument("video input timeout must be between 1 and 60000 ms");
    }
    close();
    auto next = std::make_shared<Impl>();
    next->path = path;
    next->yuv_simd_enabled = yuv_simd_enabled_;
    next->retain_yuv = retain_yuv_;
    next->io.timeout_ms = timeout_ms;
    next->io.live = is_live_input(path);
    std::unique_lock lock(next->lifecycle_mutex);
    // Publish cancellation before the first blocking open/probe operation.
    impl_.store(next, std::memory_order_release);
    std::stop_callback cancel(cancel_open, [state = next.get()] { state->request_interrupt(); });
    try {
        if (next->stopped) throw MediaInputError(MediaInputErrorKind::Cancelled, "open input: input cancelled");
        next->input = open_input(path, prefer_hardware, next->io);
        if (next->stopped) {
            throw MediaInputError(MediaInputErrorKind::Cancelled, "open input: input cancelled");
        }
        next->width = next->input->codec->width;
        next->height = next->input->codec->height;
        if (next->width <= 0 || next->height <= 0) throw std::runtime_error("invalid video dimensions");
        const auto rate = av_guess_frame_rate(next->input->format,
            next->input->format->streams[next->input->stream], nullptr);
        next->fps = av_q2d(rate);
        if (!std::isfinite(next->fps) || next->fps <= 0) next->fps = 30;
        next->pts_step = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::llround(1e6 / next->fps)));
        next->worker = std::thread(&Impl::run, next.get());
    } catch (...) {
        next->request_interrupt();
        next->input.reset();
        throw;
    }
}

bool FFmpegVideoReader::read(MediaFrame& frame) {
    const auto state = impl_.load(std::memory_order_acquire);
    if (!state) throw std::logic_error("video reader is not open");
    if (state->stopped) return false;
    if (state->frames.pop(frame) && !state->stopped) return true;
    if (state->stopped) return false;
    std::lock_guard lock(state->failure_mutex);
    if (state->failure) std::rethrow_exception(state->failure);
    return false;
}
bool FFmpegVideoReader::try_read(MediaFrame& frame) {
    const auto state = impl_.load(std::memory_order_acquire);
    return state && !state->stopped && state->frames.try_pop(frame) && !state->stopped;
}
void FFmpegVideoReader::request_interrupt() noexcept {
    if (const auto state = impl_.load(std::memory_order_acquire)) state->request_interrupt();
}
void FFmpegVideoReader::close() noexcept {
    if (const auto state = impl_.load(std::memory_order_acquire)) state->close();
}
int FFmpegVideoReader::width() const {
    const auto state = impl_.load(std::memory_order_acquire);
    return state ? state->width : 0;
}
int FFmpegVideoReader::height() const {
    const auto state = impl_.load(std::memory_order_acquire);
    return state ? state->height : 0;
}
double FFmpegVideoReader::fps() const {
    const auto state = impl_.load(std::memory_order_acquire);
    return state ? state->fps : 0;
}

struct H264StreamEncoder::Impl {
    std::unique_ptr<Output> output = std::make_unique<Output>();
    std::string backend;
    std::vector<std::uint8_t> sps;
    std::vector<std::uint8_t> pps;
    std::int64_t last_pts_us = -1;
    std::int64_t last_codec_pts = 0;
    int bitrate_kbps = 1200;
    int active_bitrate_kbps = 1200;
    bool force_idr = true;
    bool output_is_new = true;
    bool failed = false;

    EncodedAccessUnit encode(const cv::Mat& bgr, std::int64_t pts_us) {
        if (active_bitrate_kbps != bitrate_kbps) {
            // QSV runtime rate reset support varies by driver/FFmpeg version.
            // Reopen at the frame boundary for both supported backends rather
            // than silently changing an unused AVCodecContext field. The old
            // synchronous zero-delay context has no pending frames to discard.
            auto next = std::make_unique<Output>();
            std::string next_backend;
            const auto& codec = *output->codec;
            open_h264_encoder(*next, codec.width, codec.height,
                av_q2d(codec.framerate), false, true, next_backend, bitrate_kbps);
            std::vector<std::uint8_t> next_sps, next_pps;
            cache_extradata(*next->codec, next_sps, next_pps);
            output = std::move(next);
            backend = std::move(next_backend);
            sps = std::move(next_sps);
            pps = std::move(next_pps);
            active_bitrate_kbps = bitrate_kbps;
            force_idr = true;
            output_is_new = true;
        }
        auto& state = *output;
        auto* frame = convert_bgr(state, bgr);
        auto codec_pts = av_rescale_q(pts_us, kMicroseconds, state.codec->time_base);
        // Source timestamps may differ by less than one native codec tick.
        // Keep a unique monotonically ordered codec token for strict synchronous
        // output matching, without changing the source timestamp returned below.
        if (!output_is_new && codec_pts <= last_codec_pts) codec_pts = last_codec_pts + 1;
        frame->pts = codec_pts;
        frame->duration = av_rescale_q(1, av_inv_q(state.codec->framerate), state.codec->time_base);
        const bool requested_idr = force_idr;
        frame->pict_type = requested_idr ? AV_PICTURE_TYPE_I : AV_PICTURE_TYPE_NONE;
        force_idr = false;
        // A synchronous encoder must consume exactly this frame before returning
        // EAGAIN. Never attribute an older delayed packet to the current input.
        check_av(avcodec_send_frame(state.codec, frame), "submit synchronous H.264 frame");
        EncodedAccessUnit result;
        result.pts_us = pts_us;
        bool has_vcl = false;
        bool has_sps = false;
        bool has_pps = false;
        while (true) {
            const auto status = avcodec_receive_packet(state.codec, state.packet.get());
            if (status == AVERROR(EAGAIN)) break;
            check_av(status, "receive synchronous H.264 packet");
            const auto& packet = *state.packet;
            if (packet.pts == AV_NOPTS_VALUE || packet.pts != codec_pts) {
                throw std::runtime_error("synchronous H.264 encoder returned delayed/mismatched PTS");
            }
            const auto layout = packet_layout(packet, *state.codec);
            for (const auto nal : layout.nals) {
                const auto type = nal[0] & 0x1f;
                has_vcl = has_vcl || is_vcl(nal);
                has_sps = has_sps || type == 7;
                has_pps = has_pps || type == 8;
                result.keyframe = result.keyframe || type == 5;
                cache_parameter_set(nal, sps, pps);
                append_annexb(result.annexb, nal);
            }
            av_packet_unref(state.packet.get());
        }
        if (!has_vcl) throw std::runtime_error("synchronous H.264 encoder delayed its output");
        if (output_is_new && !result.keyframe) {
            throw std::runtime_error("synchronous H.264 encoder did not start with an IDR");
        }
        if (result.keyframe && (!has_sps || !has_pps)) {
            if (sps.empty() || pps.empty()) {
                throw std::runtime_error("H.264 keyframe has no SPS/PPS");
            }
            std::vector<std::uint8_t> headers;
            if (!has_sps) append_annexb(headers, sps);
            if (!has_pps) append_annexb(headers, pps);
            // Keep an access-unit delimiter first if the encoder emitted one.
            std::size_t insert = 0;
            const auto nals = split_h264_annexb(result.annexb);
            if (!nals.empty() && (nals.front()[0] & 0x1f) == 9) insert = 4 + nals.front().size();
            result.annexb.insert(result.annexb.begin() + insert, headers.begin(), headers.end());
        }
        output_is_new = false;
        last_codec_pts = codec_pts;
        last_pts_us = pts_us;
        return result;
    }
};

H264StreamEncoder::H264StreamEncoder() = default;
H264StreamEncoder::~H264StreamEncoder() = default;

void H264StreamEncoder::open(int width, int height, double fps) {
    impl_.reset();
    if (width <= 0 || height <= 0 || width % 2 || height % 2 ||
        !std::isfinite(fps) || fps <= 0 || fps > 1000) {
        throw std::invalid_argument("invalid H.264 stream configuration (even dimensions required)");
    }
    auto next = std::make_unique<Impl>();
    open_h264_encoder(*next->output, width, height, fps, false, true, next->backend);
    cache_extradata(*next->output->codec, next->sps, next->pps);
    impl_ = std::move(next);
}

EncodedAccessUnit H264StreamEncoder::encode(const cv::Mat& bgr, std::int64_t pts_us) {
    if (!impl_ || impl_->failed) throw std::logic_error("H.264 stream encoder is not usable");
    const auto& codec = *impl_->output->codec;
    if (bgr.type() != CV_8UC3 || bgr.cols != codec.width || bgr.rows != codec.height ||
        bgr.step > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        pts_us < 0 || pts_us <= impl_->last_pts_us) {
        throw std::invalid_argument("invalid H.264 BGR frame or non-increasing timestamp");
    }
    try {
        return impl_->encode(bgr, pts_us);
    } catch (...) {
        impl_->failed = true;
        throw;
    }
}

void H264StreamEncoder::request_keyframe() noexcept { if (impl_) impl_->force_idr = true; }
void H264StreamEncoder::set_bitrate_kbps(int bitrate_kbps) {
    if (bitrate_kbps <= 0 || bitrate_kbps > std::numeric_limits<int>::max() / 1000)
        throw std::invalid_argument("invalid H.264 stream bitrate");
    if (!impl_ || impl_->failed) throw std::logic_error("H.264 stream encoder is not usable");
    impl_->bitrate_kbps = bitrate_kbps;
}
std::string H264StreamEncoder::backend() const { return impl_ ? impl_->backend : ""; }

struct AACStreamEncoder::Impl {
    Output output;
    std::int64_t origin = AV_NOPTS_VALUE;
    std::int64_t samples = 0;
    std::int64_t submitted = 0;
    int fill = 0;
    bool flushed = false;
    bool failed = false;

    void receive(std::vector<EncodedAudioPacket>& packets) {
        auto* packet = output.audio_packet.get();
        while (true) {
            const int status = avcodec_receive_packet(output.audio_codec, packet);
            if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) return;
            check_av(status, "receive live AAC packet");
            if (packet->pts == AV_NOPTS_VALUE) throw std::runtime_error("AAC packet has no source PTS");
            const auto duration = flushed && packet->pts >= 0
                ? std::min<std::int64_t>(packet->duration, samples - packet->pts) : packet->duration;
            if (duration > 0) {
                EncodedAudioPacket result;
                result.data.assign(packet->data, packet->data + packet->size);
                const auto offset = av_rescale_q(packet->pts, AVRational{1, 48000}, kMicroseconds);
                if (offset == AV_NOPTS_VALUE || (offset > 0 && origin > std::numeric_limits<std::int64_t>::max() - offset))
                    throw std::overflow_error("AAC timestamp exceeds microseconds");
                result.pts_us = origin + offset;
                result.duration_samples = static_cast<int>(duration);
                packets.push_back(std::move(result));
            }
            av_packet_unref(packet);
        }
    }
    void send(AVFrame* frame, std::vector<EncodedAudioPacket>& packets) {
        while (true) {
            const int status = avcodec_send_frame(output.audio_codec, frame);
            if (status == AVERROR(EAGAIN)) { receive(packets); continue; }
            if (!frame && status == AVERROR_EOF) return;
            check_av(status, "submit live AAC PCM");
            receive(packets);
            return;
        }
    }
    void feed(std::span<const float> pcm, std::int64_t count,
              std::vector<EncodedAudioPacket>& packets) {
        auto* frame = output.audio_frame.get();
        while (count > 0) {
            check_av(av_frame_make_writable(frame), "make live AAC PCM writable");
            const int take = static_cast<int>(std::min<std::int64_t>(count, frame->nb_samples - fill));
            auto* destination = reinterpret_cast<float*>(frame->data[0]) + fill;
            if (pcm.empty()) std::fill_n(destination, take, 0.0f);
            else { std::copy_n(pcm.data(), take, destination); pcm = pcm.subspan(take); }
            fill += take;
            samples += take;
            count -= take;
            if (fill == frame->nb_samples) {
                frame->pts = submitted;
                send(frame, packets);
                submitted += frame->nb_samples;
                fill = 0;
            }
        }
    }
};

AACStreamEncoder::AACStreamEncoder() = default;
AACStreamEncoder::~AACStreamEncoder() = default;
void AACStreamEncoder::open() {
    auto next = std::make_unique<Impl>();
    open_aac_encoder(next->output);
    impl_ = std::move(next);
}
std::vector<EncodedAudioPacket> AACStreamEncoder::encode(std::span<const float> pcm,
                                                        std::int64_t pts_us) {
    if (!impl_ || impl_->flushed || impl_->failed) throw std::logic_error("AAC stream encoder is not usable");
    if (pts_us < 0) throw std::invalid_argument("negative PCM source timestamp");
    std::vector<EncodedAudioPacket> result;
    if (pcm.empty()) return result;
    auto& state = *impl_;
    try {
        if (state.origin == AV_NOPTS_VALUE) state.origin = pts_us;
        const auto start = av_rescale_q(pts_us - state.origin, kMicroseconds, AVRational{1, 48000});
        if (start > state.samples) state.feed({}, start - state.samples, result);
        const auto skip = static_cast<std::size_t>(std::min<std::int64_t>(
            static_cast<std::int64_t>(pcm.size()), std::max<std::int64_t>(0, state.samples - start)));
        const auto remaining = pcm.subspan(skip);
        state.feed(remaining, static_cast<std::int64_t>(remaining.size()), result);
        return result;
    } catch (...) { state.failed = true; throw; }
}
std::vector<EncodedAudioPacket> AACStreamEncoder::flush() {
    if (!impl_ || impl_->failed) throw std::logic_error("AAC stream encoder is not usable");
    std::vector<EncodedAudioPacket> result;
    auto& state = *impl_;
    if (state.flushed) return result;
    state.flushed = true;
    if (state.origin == AV_NOPTS_VALUE) return result;
    try {
        if (state.fill) {
            auto* frame = state.output.audio_frame.get();
            check_av(av_frame_make_writable(frame), "make live AAC tail writable");
            std::fill_n(reinterpret_cast<float*>(frame->data[0]) + state.fill,
                        frame->nb_samples - state.fill, 0.0f);
            frame->pts = state.submitted;
            state.send(frame, result);
            state.fill = 0;
        }
        state.send(nullptr, result);
        return result;
    } catch (...) { state.failed = true; throw; }
}
std::string AACStreamEncoder::config_hex() const {
    if (!impl_) throw std::logic_error("AAC stream encoder is not open");
    constexpr char hex[] = "0123456789abcdef";
    const auto& codec = *impl_->output.audio_codec;
    std::string result;
    result.reserve(static_cast<std::size_t>(codec.extradata_size) * 2);
    for (int i = 0; i < codec.extradata_size; ++i) {
        result += hex[codec.extradata[i] >> 4];
        result += hex[codec.extradata[i] & 15];
    }
    return result;
}

struct FMP4EncodedMuxer::Impl {
    Output output;
    std::int64_t origin = 0;
    std::int64_t video_pts = AV_NOPTS_VALUE;
    std::int64_t audio_pts = AV_NOPTS_VALUE;
    std::int64_t video_duration = 0;
    void write(std::span<const std::uint8_t> bytes, std::int64_t pts_us,
               std::int64_t duration, AVRational duration_base, AVStream* stream,
               std::int64_t& last_pts, bool keyframe) {
        if (!output.header_written) throw std::logic_error("encoded MP4 muxer is not open");
        if (bytes.empty() || bytes.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("invalid encoded MP4 packet size");
        if (pts_us == AV_NOPTS_VALUE || (origin > 0 && pts_us <= std::numeric_limits<std::int64_t>::min() + origin) ||
            (origin < 0 && pts_us > std::numeric_limits<std::int64_t>::max() + origin))
            throw std::invalid_argument("encoded clip timestamp cannot be rebased");
        auto* packet = output.packet.get();
        av_packet_unref(packet);
        check_av(av_new_packet(packet, static_cast<int>(bytes.size())), "allocate remux packet");
        std::copy(bytes.begin(), bytes.end(), packet->data);
        packet->pts = packet->dts = av_rescale_q(pts_us - origin, kMicroseconds, stream->time_base);
        packet->duration = std::max<std::int64_t>(1, av_rescale_q(duration, duration_base, stream->time_base));
        if (last_pts != AV_NOPTS_VALUE && packet->pts <= last_pts)
            throw std::runtime_error("non-increasing encoded clip PTS");
        last_pts = packet->pts;
        packet->stream_index = stream->index;
        if (keyframe) packet->flags |= AV_PKT_FLAG_KEY;
        check_av(av_interleaved_write_frame(output.format, packet), "remux event packet");
        check_av(output.format->pb->error, "write event fragment");
    }
};
FMP4EncodedMuxer::FMP4EncodedMuxer() = default;
FMP4EncodedMuxer::~FMP4EncodedMuxer() = default;
void FMP4EncodedMuxer::open(const std::string& path, int width, int height, double fps,
                           const EncodedAccessUnit& first_video, bool audio_enabled,
                           std::string_view audio_config) {
    if (path.empty() || width <= 0 || height <= 0 || !std::isfinite(fps) || fps <= 0 || fps > 1000 ||
        first_video.pts_us == AV_NOPTS_VALUE || av_d2q(fps, 1001000).num <= 0)
        throw std::invalid_argument("invalid encoded MP4 configuration");
    const auto nals = split_h264_annexb(first_video.annexb);
    bool idr = false;
    std::vector<std::uint8_t> sps, pps;
    for (const auto nal : nals) {
        idr = idr || (nal[0] & 31) == 5;
        cache_parameter_set(nal, sps, pps);
    }
    if (!idr || sps.empty() || pps.empty()) throw std::invalid_argument("event clip must start at SPS/PPS-bearing IDR");
    auto next = std::make_unique<Impl>();
    auto& output = next->output;
    check_av(avformat_alloc_output_context2(&output.format, nullptr, "mp4", path.c_str()), "allocate clip MP4 muxer");
    if (!output.format) throw std::bad_alloc();
    output.stream = avformat_new_stream(output.format, nullptr);
    if (!output.stream) throw std::bad_alloc();
    output.stream->time_base = kMicroseconds;
    output.stream->avg_frame_rate = av_d2q(fps, 1001000);
    auto* video = output.stream->codecpar;
    video->codec_type = AVMEDIA_TYPE_VIDEO;
    video->codec_id = AV_CODEC_ID_H264;
    video->width = width;
    video->height = height;
    video->format = AV_PIX_FMT_YUV420P;
    std::vector<std::uint8_t> extra;
    append_annexb(extra, sps);
    append_annexb(extra, pps);
    video->extradata = static_cast<std::uint8_t*>(av_mallocz(extra.size() + AV_INPUT_BUFFER_PADDING_SIZE));
    if (!video->extradata) throw std::bad_alloc();
    std::copy(extra.begin(), extra.end(), video->extradata);
    video->extradata_size = static_cast<int>(extra.size());
    if (audio_enabled) {
        if (audio_config.size() < 4 || audio_config.size() % 2 || audio_config.size() > 128)
            throw std::invalid_argument("invalid AAC AudioSpecificConfig");
        output.audio_stream = avformat_new_stream(output.format, nullptr);
        if (!output.audio_stream) throw std::bad_alloc();
        output.audio_stream->time_base = AVRational{1, 48000};
        auto* audio = output.audio_stream->codecpar;
        audio->codec_type = AVMEDIA_TYPE_AUDIO;
        audio->codec_id = AV_CODEC_ID_AAC;
        audio->sample_rate = 48000;
        av_channel_layout_default(&audio->ch_layout, 1);
        audio->frame_size = 1024;
        audio->extradata_size = static_cast<int>(audio_config.size() / 2);
        audio->extradata = static_cast<std::uint8_t*>(av_mallocz(audio->extradata_size + AV_INPUT_BUFFER_PADDING_SIZE));
        if (!audio->extradata) throw std::bad_alloc();
        const auto digit = [](char c) -> unsigned {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            throw std::invalid_argument("non-hex AAC AudioSpecificConfig");
        };
        for (int i = 0; i < audio->extradata_size; ++i)
            audio->extradata[i] = static_cast<std::uint8_t>((digit(audio_config[i * 2]) << 4) | digit(audio_config[i * 2 + 1]));
    }
    output.packet = make_packet();
    next->origin = first_video.pts_us;
    next->video_duration = static_cast<std::int64_t>(std::llround(1000000.0 / fps));
    write_output_header(output, path, audio_enabled);
    impl_ = std::move(next);
}
void FMP4EncodedMuxer::append_video(const EncodedAccessUnit& packet) {
    if (!impl_) throw std::logic_error("encoded MP4 muxer is not open");
    impl_->write(packet.annexb, packet.pts_us, impl_->video_duration, kMicroseconds,
                 impl_->output.stream, impl_->video_pts, packet.keyframe);
}
void FMP4EncodedMuxer::append_audio(const EncodedAudioPacket& packet) {
    if (!impl_ || !impl_->output.audio_stream) throw std::logic_error("encoded MP4 audio is not open");
    if (packet.duration_samples <= 0) throw std::invalid_argument("invalid encoded AAC duration");
    impl_->write(packet.data, packet.pts_us, packet.duration_samples, AVRational{1, 48000},
                 impl_->output.audio_stream, impl_->audio_pts, true);
}
void FMP4EncodedMuxer::finish() {
    if (!impl_) return;
    // Release the file handle even if trailer writing or flushing throws.
    auto state = std::move(impl_);
    auto& output = state->output;
    const int trailer = av_write_trailer(output.format);
    output.header_written = false;
    check_av(trailer, "finalize encoded clip");
    avio_flush(output.format->pb);
    check_av(output.format->pb->error, "flush encoded clip trailer");
    check_av(avio_closep(&output.format->pb), "close encoded clip");
}

struct FMP4VideoRecorder::Impl {
    struct Pending {
        cv::Mat bgr;
        std::int64_t pts_us = 0;
        std::string metadata_json;
        std::vector<float> pcm;
        std::int64_t pcm_pts_us = -1;
        std::uint64_t capture_ns = 0;
    };
    std::function<void(std::uint64_t, double)> on_encoded;
    mutable std::mutex mutex;
    std::condition_variable ready;
    std::vector<Pending> queue;
    std::size_t head = 0;
    std::size_t tail = 0;
    std::size_t size = 0;
    std::uint64_t admitted = 0;
    bool closing = false;
    bool open = false;
    std::thread worker;
    std::unique_ptr<Output> output;
    std::string backend;
    std::string error;
    int width = 0;
    int height = 0;
    std::atomic<std::uint64_t> dropped{0};
    std::atomic<std::uint64_t> encoded{0};
    std::atomic<double> encode_ms{0};
    std::atomic<double> audio_encode_ms{0};
    std::atomic<std::uint64_t> audio_samples{0};
    std::atomic<std::uint64_t> audio_padding_samples{0};
    std::atomic<std::uint64_t> audio_gap_samples{0};
    std::atomic<std::uint64_t> audio_overlap_samples{0};
    std::string audio_backend;
    std::int64_t audio_submitted = 0;
    int audio_fill = 0;
    bool audio_flushing = false;
    std::int64_t video_dts = AV_NOPTS_VALUE, video_pts = AV_NOPTS_VALUE;
    std::int64_t audio_dts = AV_NOPTS_VALUE, audio_pts = AV_NOPTS_VALUE;
    std::int64_t origin_pts = AV_NOPTS_VALUE;
    std::int64_t last_pts = -1;
    // Encoder timestamps, not queue order: hardware codecs can retain packets
    // until later submits or flush, even with all B frames disabled.
    struct Metadata {
        std::string json;
        std::uint64_t capture_ns;
        Clock::time_point start;
    };
    std::map<std::int64_t, Metadata> metadata_by_pts;

    ~Impl() { close(); }

    void set_error(const char* message) noexcept {
        try {
            std::lock_guard lock(mutex);
            if (error.empty()) error = message;
        } catch (...) {
            // The worker must still shut down if allocating an error string fails.
        }
    }

    void close() noexcept {
        {
            std::lock_guard lock(mutex);
            closing = true;
        }
        ready.notify_all();
        if (worker.joinable()) worker.join();
        // Initialization may have written a header before thread creation failed.
        if (output && output->header_written) {
            const int result = av_write_trailer(output->format);
            if (result < 0) set_error("unable to finalize fragmented MP4");
            output->header_written = false;
        }
        if (output && output->format && output->format->pb) {
            const int result = avio_closep(&output->format->pb);
            if (result < 0) set_error("unable to close fragmented MP4 output");
        }
        output.reset();
        metadata_by_pts.clear();
        std::lock_guard lock(mutex);
        open = false;
        queue.clear();
        size = 0;
    }

    void write_packet(AVPacket* packet, AVCodecContext* codec, AVStream* stream,
                      std::int64_t& last_dts, std::int64_t& stream_pts) {
        av_packet_rescale_ts(packet, codec->time_base, stream->time_base);
        if (packet->dts == AV_NOPTS_VALUE || packet->pts == AV_NOPTS_VALUE ||
            (last_dts != AV_NOPTS_VALUE && packet->dts <= last_dts) ||
            (stream_pts != AV_NOPTS_VALUE && packet->pts <= stream_pts))
            throw std::runtime_error("non-increasing recording stream DTS/PTS");
        last_dts = packet->dts;
        stream_pts = packet->pts;
        packet->stream_index = stream->index;
        check_av(av_interleaved_write_frame(output->format, packet), "interleave recording packet");
        av_packet_unref(packet);
    }

    void receive_audio() {
        auto* packet = output->audio_packet.get();
        while (true) {
            const auto start = Clock::now();
            const int status = avcodec_receive_packet(output->audio_codec, packet);
            audio_encode_ms.fetch_add(elapsed_ms(start));
            if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) return;
            check_av(status, "receive AAC packet");
            // A partial final frame is explicitly padded for the fixed-size codec.
            // Its packet duration describes only the real timeline samples.
            const auto valid_end = static_cast<std::int64_t>(audio_samples.load());
            if (audio_flushing && packet->pts >= 0 && packet->duration > valid_end - packet->pts)
                packet->duration = std::max<std::int64_t>(1, valid_end - packet->pts);
            write_packet(packet, output->audio_codec, output->audio_stream, audio_dts, audio_pts);
        }
    }

    void send_audio(AVFrame* frame) {
        while (true) {
            const auto start = Clock::now();
            const int status = avcodec_send_frame(output->audio_codec, frame);
            audio_encode_ms.fetch_add(elapsed_ms(start));
            if (status == AVERROR(EAGAIN)) { receive_audio(); continue; }
            if (!frame && status == AVERROR_EOF) return;
            check_av(status, "submit AAC PCM frame");
            receive_audio();
            return;
        }
    }

    void feed_audio(std::span<const float> pcm, std::int64_t count) {
        auto* frame = output->audio_frame.get();
        while (count > 0) {
            check_av(av_frame_make_writable(frame), "make AAC frame writable");
            const auto take = static_cast<int>(std::min<std::int64_t>(count, frame->nb_samples - audio_fill));
            auto* destination = reinterpret_cast<float*>(frame->data[0]) + audio_fill;
            if (pcm.empty()) std::fill_n(destination, take, 0.0f);
            else { std::copy_n(pcm.data(), take, destination); pcm = pcm.subspan(take); }
            audio_fill += take;
            audio_samples.fetch_add(take);
            count -= take;
            if (audio_fill == frame->nb_samples) {
                frame->pts = audio_submitted;
                send_audio(frame);
                audio_submitted += frame->nb_samples;
                audio_fill = 0;
            }
        }
    }

    void encode_audio(const Pending& pending) {
        if (!output->audio_codec) return;
        const auto pcm_pts = pending.pcm_pts_us >= 0 ? pending.pcm_pts_us : pending.pts_us;
        const auto start = av_rescale_q(pcm_pts - origin_pts, kMicroseconds, AVRational{1, 48000});
        auto cursor = static_cast<std::int64_t>(audio_samples.load());
        if (start > cursor) {
            audio_gap_samples.fetch_add(static_cast<std::uint64_t>(start - cursor));
            feed_audio({}, start - cursor);
        }
        cursor = static_cast<std::int64_t>(audio_samples.load());
        const auto skip = std::max<std::int64_t>(0, cursor - start);
        if (pending.pcm.empty()) {
            const auto end = av_rescale_q(pcm_pts - origin_pts +
                av_rescale_q(1, av_inv_q(output->codec->framerate), kMicroseconds),
                kMicroseconds, AVRational{1, 48000});
            if (end > cursor) feed_audio({}, end - cursor);
        } else {
            const auto trimmed = std::min<std::uint64_t>(pending.pcm.size(), static_cast<std::uint64_t>(skip));
            audio_overlap_samples.fetch_add(trimmed);
            const auto remaining = std::span<const float>(pending.pcm).subspan(static_cast<std::size_t>(trimmed));
            if (!remaining.empty()) feed_audio(remaining, static_cast<std::int64_t>(remaining.size()));
        }
    }

    void flush_audio() {
        if (!output->audio_codec) return;
        audio_flushing = true;
        if (audio_fill) {
            auto* frame = output->audio_frame.get();
            check_av(av_frame_make_writable(frame), "make AAC tail writable");
            const int padding = frame->nb_samples - audio_fill;
            std::fill_n(reinterpret_cast<float*>(frame->data[0]) + audio_fill, padding, 0.0f);
            audio_padding_samples = padding;
            frame->pts = audio_submitted;
            send_audio(frame);
            audio_submitted += frame->nb_samples;
            audio_fill = 0;
        }
        send_audio(nullptr);
    }

    int receive() {
        while (true) {
            const auto start = Clock::now();
            const int status = avcodec_receive_packet(output->codec, output->packet.get());
            encode_ms.fetch_add(elapsed_ms(start));
            if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) return status;
            check_av(status, "receive H.264 packet");
            auto* packet = output->packet.get();
            const auto layout = packet_layout(*packet, *output->codec);
            const bool has_vcl = std::any_of(layout.nals.begin(), layout.nals.end(), is_vcl);
            if (has_vcl) {
                const auto metadata = metadata_by_pts.find(packet->pts);
                if (packet->pts == AV_NOPTS_VALUE || metadata == metadata_by_pts.end()) {
                    throw std::runtime_error("recording packet has no matching input PTS");
                }
                const auto& info = metadata->second;
                if (on_encoded) on_encoded(info.capture_ns, elapsed_ms(info.start));
                if (!info.json.empty()) inject_sei(*packet, layout, info.json);
                metadata_by_pts.erase(metadata);
            }
            if (packet->duration <= 0) {
                packet->duration = av_rescale_q(1, av_inv_q(output->codec->framerate),
                                                output->codec->time_base);
            }
            write_packet(packet, output->codec, output->stream, video_dts, video_pts);
            // Flush userspace buffers of completed fragments, not the OS/device cache.
            avio_flush(output->format->pb);
            check_av(output->format->pb->error, "flush H.264 fragment");
            if (has_vcl) ++encoded;
        }
    }

    void send(AVFrame* frame) {
        while (true) {
            const auto start = Clock::now();
            const int status = avcodec_send_frame(output->codec, frame);
            encode_ms.fetch_add(elapsed_ms(start));
            if (status == AVERROR(EAGAIN)) {
                receive();
                continue;
            }
            if (!frame && status == AVERROR_EOF) return;
            check_av(status, "submit H.264 frame");
            receive();
            return;
        }
    }

    void encode(Pending& pending) {
        const auto start = on_encoded ? Clock::now() : Clock::time_point{};
        auto* frame = convert_bgr(*output, pending.bgr);
        if (origin_pts == AV_NOPTS_VALUE) origin_pts = pending.pts_us;
        encode_audio(pending);
        auto pts = av_rescale_q(pending.pts_us - origin_pts, kMicroseconds,
                                output->codec->time_base);
        if (pts <= last_pts) {
            if (last_pts == std::numeric_limits<std::int64_t>::max()) {
                throw std::runtime_error("recording timestamps overflow encoder time base");
            }
            pts = last_pts + 1;
        }
        frame->pts = pts;
        frame->duration = av_rescale_q(1, av_inv_q(output->codec->framerate),
                                       output->codec->time_base);
        last_pts = pts;
        metadata_by_pts.emplace(pts, Metadata{std::move(pending.metadata_json), pending.capture_ns, start});
        send(frame);
    }

    void run() noexcept {
        bool failed = false;
        try {
            while (true) {
                Pending pending;
                {
                    std::unique_lock lock(mutex);
                    ready.wait(lock, [this] { return closing || size > 0; });
                    if (size == 0) break;
                    pending = std::move(queue[head]);
                    head = (head + 1) % queue.size();
                    --size;
                }
                encode(pending);
            }
            send(nullptr);
            flush_audio();
            if (!metadata_by_pts.empty()) {
                throw std::runtime_error("H.264 flush left input frames without output packets");
            }
            const int result = av_write_trailer(output->format);
            output->header_written = false;
            check_av(result, "finalize fragmented MP4");
            avio_flush(output->format->pb);
            check_av(output->format->pb->error, "flush fragmented MP4 trailer");
        } catch (const std::exception& exception) {
            failed = true;
            set_error(exception.what());
        } catch (...) {
            failed = true;
            set_error("unknown fragmented MP4 encoder failure");
        }
        std::lock_guard lock(mutex);
        open = false;
        if (failed) dropped.fetch_add(admitted - encoded.load());
        queue.clear();
        size = 0;
    }
};

FMP4VideoRecorder::FMP4VideoRecorder() = default;
FMP4VideoRecorder::~FMP4VideoRecorder() { close(); }

void FMP4VideoRecorder::open(const std::string& path, int width, int height,
                             double fps, std::size_t capacity, bool audio_enabled) {
    close();
    if (path.empty() || width <= 0 || height <= 0 || (width % 2) || (height % 2) ||
        !std::isfinite(fps) || fps <= 0 || fps > 1000 || capacity == 0) {
        throw std::invalid_argument("invalid fragmented MP4 configuration (even dimensions required)");
    }
    auto next = std::make_unique<Impl>();
    next->width = width;
    next->height = height;
    next->queue.resize(capacity);
    next->on_encoded = on_encoded_;
    next->output = open_output(path, width, height, fps, next->backend, audio_enabled);
    if (next->output->audio_codec) next->audio_backend = next->output->audio_codec->codec->name;
    next->open = true;
    next->worker = std::thread(&Impl::run, next.get());
    impl_ = std::move(next);
}

bool FMP4VideoRecorder::append(const cv::Mat& bgr, std::int64_t pts_us,
                              std::string_view metadata_json, std::span<const float> pcm,
                              std::int64_t pcm_pts_us, std::uint64_t capture_ns) {
    if (!impl_) return false;
    auto& state = *impl_;
    // Serialize only admission/copy, never wait for encoder work or queue space.
    std::unique_lock lock(state.mutex);
    if (!state.open || state.closing || !state.error.empty() || state.size == state.queue.size()) {
        ++state.dropped;
        return false;
    }
    if (bgr.type() != CV_8UC3 || bgr.cols != state.width || bgr.rows != state.height ||
        bgr.step > static_cast<std::size_t>(std::numeric_limits<int>::max()) || pts_us < 0 || pcm_pts_us < -1) {
        state.error = "invalid fragmented MP4 BGR frame or timestamp";
        ++state.dropped;
        return false;
    }
    try {
        auto& slot = state.queue[state.tail];
        slot.bgr = bgr.clone();
        slot.pts_us = pts_us;
        slot.metadata_json.assign(metadata_json);
        slot.pcm_pts_us = pcm_pts_us;
        slot.capture_ns = capture_ns;
        if (state.output->audio_codec) slot.pcm.assign(pcm.begin(), pcm.end());
        else slot.pcm.clear();
        state.tail = (state.tail + 1) % state.queue.size();
        ++state.size;
        ++state.admitted;
    } catch (const std::exception&) {
        state.error = "unable to own fragmented MP4 input frame";
        ++state.dropped;
        return false;
    }
    lock.unlock();
    state.ready.notify_one();
    return true;
}

void FMP4VideoRecorder::close() noexcept { if (impl_) impl_->close(); }
std::string FMP4VideoRecorder::backend() const { return impl_ ? impl_->backend : ""; }
std::string FMP4VideoRecorder::error() const {
    if (!impl_) return {};
    std::lock_guard lock(impl_->mutex);
    return impl_->error;
}
std::uint64_t FMP4VideoRecorder::dropped() const { return impl_ ? impl_->dropped.load() : 0; }
std::uint64_t FMP4VideoRecorder::encoded() const { return impl_ ? impl_->encoded.load() : 0; }
double FMP4VideoRecorder::encode_ms() const { return impl_ ? impl_->encode_ms.load() : 0; }
std::string FMP4VideoRecorder::audio_backend() const { return impl_ ? impl_->audio_backend : ""; }
double FMP4VideoRecorder::audio_encode_ms() const { return impl_ ? impl_->audio_encode_ms.load() : 0; }
std::uint64_t FMP4VideoRecorder::audio_samples() const { return impl_ ? impl_->audio_samples.load() : 0; }
std::uint64_t FMP4VideoRecorder::audio_padding_samples() const {
    return impl_ ? impl_->audio_padding_samples.load() : 0;
}
std::uint64_t FMP4VideoRecorder::audio_gap_samples() const {
    return impl_ ? impl_->audio_gap_samples.load() : 0;
}
std::uint64_t FMP4VideoRecorder::audio_overlap_samples() const {
    return impl_ ? impl_->audio_overlap_samples.load() : 0;
}

}  // namespace rt
