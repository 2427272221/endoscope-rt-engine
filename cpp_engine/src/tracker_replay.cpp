#include "optical_flow_tracker.hpp"
#include "preprocessor.hpp"

#include <opencv2/videoio.hpp>

#include <format>
#include <iostream>
#include <stdexcept>
#include <string_view>

// Replay identical post-NMS detections without a scheduler, model or frame drops.
int main(int argc, char** argv) try {
    if (argc != 3 || (std::string_view(argv[2]) != "2d" && std::string_view(argv[2]) != "p1")) {
        throw std::invalid_argument("usage: tracker_replay VIDEO 2d|p1 < detections.txt");
    }
    cv::setNumThreads(1);
    cv::VideoCapture video(argv[1]);
    if (!video.isOpened()) throw std::runtime_error("cannot open replay video");
    const int width = static_cast<int>(video.get(cv::CAP_PROP_FRAME_WIDTH));
    const int height = static_cast<int>(video.get(cv::CAP_PROP_FRAME_HEIGHT));
    rt::TrackerOptions options;
    options.fps = static_cast<float>(video.get(cv::CAP_PROP_FPS));
    if (!(options.fps > 0)) throw std::runtime_error("invalid source frame rate");
    options.similarity_flow = options.appearance_reid = std::string_view(argv[2]) == "p1";
    rt::OpticalFlowTracker tracker(width, height, options);
    cv::Mat bgr, gray(height, width, CV_8UC1);
    int index = 0;
    while (video.read(bgr)) {
        int frame, count;
        if (!(std::cin >> frame >> count) || frame != index || count < 0 || count > 3549 ||
            bgr.size() != gray.size() || bgr.type() != CV_8UC3 || !bgr.isContinuous()) {
            throw std::runtime_error("invalid replay frame");
        }
        std::vector<rt::TrackDetection> detections(count);
        for (auto& det : detections) {
            auto& b = det.box;
            if (!(std::cin >> b.x1 >> b.y1 >> b.x2 >> b.y2 >> det.score)) {
                throw std::runtime_error("invalid detection");
            }
        }
        const auto quality = rt::eval_frame_quality(bgr.data, width, height, gray.data);
        double reid_ms = 0;
        const auto f = tracker.update(detections, index, gray, quality.blur_score, quality.glare_ratio,
            static_cast<double>(index) / options.fps,
            [&](std::string_view name, auto start, auto end) {
                if (name == "Appearance_ReID") reid_ms = static_cast<double>(end - start) / 1e6;
            }, bgr);
        std::cout << std::format(
            R"({{"frame":{},"primary":{},"switches":{},"recoveries":{},"noise":{},)"
            R"("gallery":{},"confirmed":{},"sweep":{},"status":{},"reid_ms":{},"tracks":[)",
            index, f.primary_track_id, f.id_switches, f.reid_recoveries, f.filtered_noise,
            f.gallery_recoveries, f.confirmed_tracks, f.camera_sweep_px_s, f.withdrawal_status, reid_ms);
        for (const auto& t : f.tracks) {
            if (&t != &f.tracks.front()) std::cout << ',';
            std::cout << std::format(R"({{"id":{},"observed":{},"box":[{},{},{},{}]}})",
                t.id, t.observed && t.state == rt::TrackState::Confirmed,
                t.box.x1, t.box.y1, t.box.x2, t.box.y2);
        }
        std::cout << "]}\n";
        ++index;
    }
    if (!(std::cin >> std::ws).eof()) throw std::runtime_error("unconsumed input");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
