#include "artifact_detector.hpp"
#include "clinical_interop.hpp"
#include "specular_restorer.hpp"

#include <opencv2/imgproc.hpp>
#include <cmath>
#include <stdexcept>

namespace {
void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

cv::Mat tissue() {
    cv::Mat image(151, 213, CV_8UC3);
    for (int y = 0; y < image.rows; ++y) for (int x = 0; x < image.cols; ++x) {
        const int v = cvRound(8 * std::sin(0.18 * x) + 5 * std::cos(0.29 * y));
        image.at<cv::Vec3b>(y, x) = cv::Vec3b(cv::saturate_cast<uchar>(65 + v),
            cv::saturate_cast<uchar>(93 + v), cv::saturate_cast<uchar>(153 + v));
    }
    return image;
}

double edge(const cv::Mat& frame, const cv::Mat& band) {
    cv::Mat green, x, y, magnitude;
    cv::extractChannel(frame, green, 1);
    cv::Sobel(green, x, CV_32F, 1, 0);
    cv::Sobel(green, y, CV_32F, 0, 1);
    cv::magnitude(x, y, magnitude);
    return cv::mean(magnitude, band)[0];
}
}  // namespace

void test_av31_texture() {
    const auto truth = tissue();
    auto image = truth.clone();
    cv::Mat spot = cv::Mat::zeros(image.size(), CV_8U), band;
    cv::ellipse(spot, {100, 80}, {16, 9}, 22, 0, 360, cv::Scalar(255), -1);
    image.setTo(cv::Scalar(248, 252, 255), spot);
    cv::morphologyEx(spot, band, cv::MORPH_GRADIENT, cv::Mat());
    rt::SpecularRestorer restorer;
    rt::SpecularFrame output;
    restorer.apply(image, output);
    const auto& result = output.view(image);
    check(output.stats.active && output.stats.ms > 0 && output.stats.pixels ==
          static_cast<unsigned>(cv::countNonZero(spot)), "core count");
    check(cv::norm(spot, restorer.mask(), cv::NORM_INF) == 0, "core mask");
    check(cv::PSNR(truth, result) > cv::PSNR(truth, image) + 15, "texture PSNR");
    check(edge(result, band) < 0.15 * edge(image, band), "false edge energy");
    check(cv::norm(result, truth, cv::NORM_INF, ~spot) == 0, "normal tissue modified");
    check(cv::norm(image, truth, cv::NORM_INF) > 100, "source overwritten");
}

void test_av31_mask() {
    auto image = tissue();
    const cv::Vec3b white(250, 250, 250), halo(201, 206, 228);
    image.at<cv::Vec3b>(0, 0) = white;
    image.at<cv::Vec3b>(80, 90) = {45, 105, 255};
    image.at<cv::Vec3b>(80, 100) = white;
    for (int x = 101; x <= 103; ++x) image.at<cv::Vec3b>(80, x) = halo;
    rt::SpecularRestorer restorer;
    rt::SpecularFrame out;
    restorer.apply(image, out);
    const auto* mask = restorer.mask().ptr<uchar>(80);
    check(out.stats.pixels == 3 && mask[100] == 255 && mask[101] == 170 && mask[102] == 85 &&
          mask[103] == 0 && mask[90] == 0 && !restorer.mask().at<uchar>(0, 0), "FOV or halo");
    check(out.restored.at<cv::Vec3b>(80, 103) == halo && out.restored.at<cv::Vec3b>(0, 0) == white, "halo leak");
    restorer.apply(image, out, false);
    check(!out.stats.active && !out.stats.pixels && !out.stats.ms && out.view(image).data == image.data, "off");
    image.setTo(cv::Scalar::all(255));
    restorer.apply(image, out);
    check(out.stats.active && !out.stats.pixels && out.view(image).data == image.data, "no diffuse support");
}

void test_av31_simd_flow() {
    cv::Mat padded(155, 225, CV_8UC3);
    auto source = padded(cv::Rect(2, 2, 213, 151));
    tissue().copyTo(source);
    cv::RNG random(31);
    for (int i = 0; i < 700; ++i)
        source.at<cv::Vec3b>(random.uniform(0, 151), random.uniform(0, 213)) =
            cv::Vec3b(221, 237, static_cast<uchar>(random.uniform(225, 256)));
    rt::SpecularRestorer restorer;
    rt::SpecularFrame a, b;
    cv::Mat gray(source.size(), CV_8U), half, expected(source.size(), CV_8U), small;
    rt::FrameFrontEndFuser::analyze(source, gray.data, half);
    restorer.apply(source, a, true, true, gray.data, &half);
    const auto mask = restorer.mask().clone();
    restorer.apply(source, b, true, false);
    check(a.stats.pixels > 100 && a.stats.pixels == b.stats.pixels &&
          !cv::norm(mask, restorer.mask(), cv::NORM_INF) &&
          !cv::norm(a.restored, b.restored, cv::NORM_INF), "SIMD vs scalar or stride");
    rt::FrameFrontEndFuser::analyze(a.restored, expected.data, small);
    check(!cv::norm(gray, expected, cv::NORM_INF) && !cv::norm(half, small, cv::NORM_INF),
          "flow planes differ from restored pixels");
}

void test_av31_exports() {
    rt::ClinicalReport report;
    report.frame_index = 1;
    report.specular = rt::SpecularStats{true, 312, 0.128};
    const auto bytes = rt::encode_dicom_sr(report);
    const std::string sr(bytes.begin(), bytes.end());
    const auto fhir = rt::encode_fhir_bundle(report);
    for (const auto* code : {"SPEC-ACTIVE", "SPEC-PIXELS", "SPEC-MS"})
        check(sr.find(code) != std::string::npos && fhir.find(code) != std::string::npos, "P38 code");
    for (const auto* value : {"312", "0.128"})
        check(sr.find(value) != std::string::npos && fhir.find(value) != std::string::npos, "P38 value");
}
