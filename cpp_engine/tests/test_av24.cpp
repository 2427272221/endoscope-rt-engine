#include "clinical_interop.hpp"
#include "vesselness_analyzer.hpp"

#include <opencv2/imgproc.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

cv::Mat stripes() {
    cv::Mat image(79, 101, CV_8UC3, cv::Scalar(80, 170, 165));
    for (int x = 5; x < image.cols; x += 19)
        cv::line(image, {x, 0}, {x + 9, 78}, {80, 60, 165}, 1 + x % 5);
    return image;
}
}  // namespace

void test_av24_tubes() {
    rt::VesselnessAnalyzer analyzer;
    const auto flat = analyzer.analyze_roi(cv::Mat(79, 101, CV_8UC1, cv::Scalar(170)));
    const auto tubes = analyzer.analyze_roi(stripes());
    require(flat.valid() && flat.vascular_density_index == 0 && tubes.valid() &&
            tubes.vascular_density_index > .1 && tubes.vascular_density_index < .6, "dark tube response");
    require(cv::checkRange(analyzer.response(), true, nullptr, 0, 1.00001), "Frangi response bounds");
    const auto rotated = analyzer.analyze_roi(stripes().t());
    require(std::abs(rotated.vascular_density_index - tubes.vascular_density_index) < .001, "rotation");
}

void test_av24_simd() {
    rt::VesselnessAnalyzer analyzer;
    cv::Mat backing(83, 111, CV_8U);
    cv::RNG rng(31);
    rng.fill(backing, cv::RNG::UNIFORM, 0, 256);
    for (int width : {1, 7, 8, 9, 17, 67, 101}) {
        const auto roi = backing(cv::Rect(3, 1, width, 77));
        const auto scalar = analyzer.analyze_roi(roi, {}, false);
        const auto reference = analyzer.response().clone();
        const auto simd = analyzer.analyze_roi(roi);
        require(simd.valid() && scalar.vascular_density_index == simd.vascular_density_index &&
                cv::norm(reference, analyzer.response(), cv::NORM_INF) < 1.e-5, "odd stride / SIMD tail");
    }
}

void test_av24_roi() {
    rt::VesselnessAnalyzer analyzer;
    const auto image = stripes();
    RtRefinement contour{};
    contour.contour_count = 4;
    contour.contour_x[1] = contour.contour_x[2] = 1;
    contour.contour_y[2] = contour.contour_y[3] = 1;
    const auto all = analyzer.analyze(image, contour);
    require(all.valid() && all.vascular_density_index == analyzer.analyze_roi(image).vascular_density_index,
            "clipped full frame");
    cv::Mat one(image.size(), CV_8U, cv::Scalar(0));
    cv::Point peak;
    cv::minMaxLoc(analyzer.response(), nullptr, nullptr, nullptr, &peak);
    one.at<unsigned char>(peak) = 255;
    require(analyzer.analyze_roi(image, one).vascular_density_index == 1, "masked denominator");
    contour.contour_x[0] = std::numeric_limits<float>::quiet_NaN();
    require(!analyzer.analyze(image, contour).valid() && analyzer.response().empty(), "stale result");
    require(!analyzer.analyze(image, {}).valid() && !analyzer.analyze_roi(image, cv::Mat::zeros(one.size(), CV_8U)).valid(),
            "empty contour or mask");
}

void test_av24_export() {
    rt::ClinicalReport report;
    report.frame_index = 5;
    const auto sr_text = [&] {
        const auto bytes = rt::encode_dicom_sr(report);
        return std::string(bytes.begin(), bytes.end());
    };
    require(sr_text().find("VDI unavailable.") != std::string::npos &&
            rt::encode_fhir_bundle(report).find("valueQuantity") == std::string::npos, "absent VDI");
    report.vessels = {0, .1};
    const auto fhir = rt::encode_fhir_bundle(report);
    require(sr_text().find("Vascular density index") != std::string::npos &&
            fhir.find("vascular-density-index") != std::string::npos &&
            fhir.find(R"("valueQuantity":{"value":0)") != std::string::npos &&
            fhir.find("Physical scale unavailable.") != std::string::npos, "zero VDI without scale");
}
