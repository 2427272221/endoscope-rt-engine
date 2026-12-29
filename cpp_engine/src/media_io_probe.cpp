#include "ffmpeg_media_io.hpp"
#include "flight_recorder.hpp"
#include "phi_masker.hpp"

#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Options {
    std::string video;
    std::string backend = "ffmpeg";
    std::string mp4;
    std::string rtrec;
    std::string json;
    std::size_t capacity = 512;
};

Options parse_options(int argc, char** argv) {
    Options result;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (i + 1 == argc) throw std::invalid_argument("missing probe option value");
        const std::string value = argv[++i];
        if (key == "--video") result.video = value;
        else if (key == "--backend") result.backend = value;
        else if (key == "--record-mp4") result.mp4 = value;
        else if (key == "--record-rtrec") result.rtrec = value;
        else if (key == "--json") result.json = value;
        else if (key == "--capacity") {
            std::size_t used = 0;
            const auto capacity = std::stoull(value, &used);
            if (used != value.size() || capacity == 0 || capacity > 8192) {
                throw std::invalid_argument("probe capacity must be between 1 and 8192");
            }
            result.capacity = static_cast<std::size_t>(capacity);
        } else throw std::invalid_argument("unknown probe option");
    }
    if (result.video.empty() || (result.backend != "ffmpeg" && result.backend != "cpu" &&
                                result.backend != "opencv")) {
        throw std::invalid_argument("usage: media_io_probe --video PATH --backend ffmpeg|cpu|opencv "
            "[--record-mp4 PATH] [--record-rtrec PATH] [--json PATH] [--capacity N]");
    }
    // Never let a benchmark overwrite its input or another requested artifact.
    std::vector<std::filesystem::path> paths{std::filesystem::weakly_canonical(result.video)};
    for (const auto& path : {result.mp4, result.rtrec, result.json}) {
        if (path.empty()) continue;
        const auto canonical = std::filesystem::weakly_canonical(path);
        if (std::find(paths.begin(), paths.end(), canonical) != paths.end()) {
            throw std::invalid_argument("probe input and output paths must be distinct");
        }
        paths.push_back(canonical);
        if (canonical.has_parent_path()) std::filesystem::create_directories(canonical.parent_path());
    }
    return result;
}

struct FrameStats {
    std::int64_t pts_us = 0;
    double demux_ms = 0;
    double decode_ms = 0;
    double sws_ms = 0;
    bool hardware = false;
};

const char* label(bool opencv, bool hardware) {
    return opencv ? "OpenCV" : hardware ? "D3D11VA" : "FFmpeg-CPU";
}

std::uintmax_t file_size(const std::string& path) {
    return path.empty() ? 0 : std::filesystem::file_size(path);
}

}  // namespace

int main(int argc, char** argv) try {
    const auto options = parse_options(argc, argv);
    cv::setNumThreads(1);
    const bool opencv = options.backend == "opencv";
    rt::FFmpegVideoReader reader;
    cv::VideoCapture capture;
    rt::FMP4VideoRecorder mp4;
    rt::FlightRecorder rtrec;
    int width = 0;
    int height = 0;
    double fps = 0;
    const auto start = Clock::now();
    if (opencv) {
        if (!capture.open(options.video)) throw std::runtime_error("cannot open OpenCV probe input");
        width = static_cast<int>(capture.get(cv::CAP_PROP_FRAME_WIDTH));
        height = static_cast<int>(capture.get(cv::CAP_PROP_FRAME_HEIGHT));
        fps = capture.get(cv::CAP_PROP_FPS);
    } else {
        reader.open(options.video, options.backend == "ffmpeg");
        width = reader.width();
        height = reader.height();
        fps = reader.fps();
    }
    if (!std::isfinite(fps) || fps <= 0) fps = 30;
    if (width <= 0 || height <= 0) throw std::runtime_error("invalid probe video dimensions");
    if (!options.mp4.empty()) mp4.open(options.mp4, width, height, fps, options.capacity);
    if (!options.rtrec.empty()) {
        rtrec.open(options.rtrec, static_cast<std::uint32_t>(width),
                   static_cast<std::uint32_t>(height), fps);
    }
    std::vector<FrameStats> frames;
    double read_ms = 0;
    double demux_ms = 0;
    double decode_ms = 0;
    double sws_ms = 0;
    double mp4_append_ms = 0;
    double rtrec_append_ms = 0;
    std::size_t hardware_frames = 0;
    std::int64_t last_pts = -1;
    const auto step = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::llround(1e6 / fps)));
    while (true) {
        rt::MediaFrame frame;
        const auto read_start = Clock::now();
        bool available;
        if (opencv) {
            available = capture.read(frame.bgr);
            frame.decode_ms = elapsed_ms(read_start);  // OpenCV does not expose the stage split.
            if (available) {
                const double milliseconds = capture.get(cv::CAP_PROP_POS_MSEC);
                frame.pts_us = std::isfinite(milliseconds) && milliseconds >= 0 &&
                    milliseconds < static_cast<double>(std::numeric_limits<std::int64_t>::max()) / 1000
                    ? static_cast<std::int64_t>(std::llround(milliseconds * 1000)) : 0;
                if (frame.pts_us <= last_pts) frame.pts_us = last_pts + step;
            }
        } else {
            available = reader.read(frame);
        }
        read_ms += elapsed_ms(read_start);
        if (!available) break;
        if (frame.pts_us <= last_pts) throw std::runtime_error("non-monotonic probe timestamp");
        last_pts = frame.pts_us;
        if (frame.bgr.type() != CV_8UC3 || frame.bgr.cols != width || frame.bgr.rows != height) {
            throw std::runtime_error("probe video changes dimensions or pixel type");
        }
        rt::mask_phi(frame.bgr);  // Apply the same default PHI policy before either recording.
        if (!options.mp4.empty()) {
            const auto append_start = Clock::now();
            const bool admitted = mp4.append(frame.bgr, frame.pts_us);
            mp4_append_ms += elapsed_ms(append_start);
            if (!admitted && !mp4.error().empty()) throw std::runtime_error(mp4.error());
        }
        if (!options.rtrec.empty()) {
            if (!frame.bgr.isContinuous()) frame.bgr = frame.bgr.clone();
            const auto append_start = Clock::now();
            if (!rtrec.append(static_cast<std::uint64_t>(frame.pts_us), frame.bgr.data,
                              frame.bgr.total() * frame.bgr.elemSize())) {
                throw std::runtime_error(rtrec.error());
            }
            rtrec_append_ms += elapsed_ms(append_start);
        }
        frames.push_back({frame.pts_us, frame.demux_ms, frame.decode_ms, frame.sws_ms,
                          frame.hw_decode_active});
        demux_ms += frame.demux_ms;
        decode_ms += frame.decode_ms;
        sws_ms += frame.sws_ms;
        hardware_frames += frame.hw_decode_active ? 1 : 0;
    }
    const auto decode_wall_ms = elapsed_ms(start);
    reader.close();
    capture.release();
    mp4.close();
    rtrec.close();
    const auto wall_ms = elapsed_ms(start);
    if (!mp4.error().empty()) throw std::runtime_error(mp4.error());
    if (!rtrec.error().empty()) throw std::runtime_error(rtrec.error());
    if (!options.mp4.empty() && mp4.encoded() + mp4.dropped() != frames.size()) {
        throw std::runtime_error("fragmented MP4 frame accounting mismatch");
    }
    if (!options.rtrec.empty() && rtrec.frame_count() != frames.size()) {
        throw std::runtime_error("RTRC frame accounting mismatch");
    }
    std::ofstream json;
    if (!options.json.empty()) {
        json.open(options.json, std::ios::out | std::ios::trunc);
        if (!json) throw std::runtime_error("cannot open probe JSON output");
    }
    std::ostream& out = options.json.empty() ? std::cout : json;
    out.imbue(std::locale::classic());
    out << std::setprecision(12) << "{\"schema_version\":1,\"backend_requested\":"
        << std::quoted(options.backend) << ",\"demuxer_backend\":"
        << std::quoted(label(opencv, !frames.empty() && frames.back().hardware))
        << ",\"width\":" << width << ",\"height\":" << height << ",\"fps\":" << fps
        << ",\"total_frames\":" << frames.size() << ",\"hw_decode_frames\":" << hardware_frames
        << ",\"wall_ms\":" << wall_ms << ",\"decode_wall_ms\":" << decode_wall_ms
        << ",\"read_wall_ms\":" << read_ms << ",\"demux_ms\":" << demux_ms
        << ",\"decode_ms\":" << decode_ms << ",\"sws_ms\":" << sws_ms
        << ",\"phi_mode\":\"auto\",\"video_encoder_backend\":" << std::quoted(mp4.backend())
        << ",\"encoded\":" << mp4.encoded() << ",\"dropped\":" << mp4.dropped()
        << ",\"encode_ms\":" << mp4.encode_ms() << ",\"mp4_append_ms\":" << mp4_append_ms
        << ",\"record_bytes\":" << file_size(options.mp4)
        << ",\"rtrec_frames\":" << rtrec.frame_count() << ",\"rtrec_append_ms\":" << rtrec_append_ms
        << ",\"rtrec_bytes\":" << file_size(options.rtrec) << ",\"frames\":[";
    for (std::size_t i = 0; i < frames.size(); ++i) {
        const auto& frame = frames[i];
        if (i) out << ',';
        out << "{\"index\":" << i << ",\"pts_us\":" << frame.pts_us
            << ",\"demuxer_backend\":" << std::quoted(label(opencv, frame.hardware))
            << ",\"hw_decode_active\":" << (frame.hardware ? "true" : "false")
            << ",\"demux_ms\":" << frame.demux_ms << ",\"decode_ms\":" << frame.decode_ms
            << ",\"sws_ms\":" << frame.sws_ms << '}';
    }
    out << "]}\n";
    out.flush();
    if (!out) throw std::runtime_error("cannot write probe JSON output");
    return 0;
} catch (const std::exception& exception) {
    std::cerr << "media_io_probe: " << exception.what() << '\n';
    return 1;
}
