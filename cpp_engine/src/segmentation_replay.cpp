// Offline pixel evaluator. Run the same decoders as the worker, not a rasterized
// approximation of its 24-point display contour. The caller provides a scratch dir.
#include "async_roi_refiner.hpp"
#include "scale_calibrator.hpp"

#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("usage: segmentation_replay model.onnx < boxes.txt");
        cv::setNumThreads(1);
        rt::RoiSegmenter heuristic(""), network(argv[1]);
        cv::Rect box;
        int index = 0;
        while (std::cin >> box.x >> box.y >> box.width >> box.height) {
            const auto prefix = std::to_string(index++);
            const auto bgr = cv::imread(prefix + ".png");
            if (box.empty() || (box & cv::Rect({}, bgr.size())) != box) {
                throw std::invalid_argument("invalid ROI or box");
            }
            for (auto* segmenter : {&heuristic, &network}) {
                const auto roi = rt::padded_roi(box, cv::Rect({}, bgr.size()), segmenter->backend());
                cv::Mat component;
                segmenter->segment(bgr(roi), box - roi.tl(), static_cast<double>(bgr.total()),
                                   std::hypot(bgr.cols, bgr.rows), &component);
                if (!cv::imwrite(prefix + "_" + rt::seg_backend_name(segmenter->backend()) + ".png", component)) {
                    throw std::runtime_error("cannot write mask");
                }
            }
        }
        if (!std::cin.eof() || !index) throw std::invalid_argument("invalid boxes");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
