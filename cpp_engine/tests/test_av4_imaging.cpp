#include "dicom_writer.hpp"
#include "osd_compositor.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
void require_imaging(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

RtTelemetryP10 imaging_telemetry() {
    RtTelemetryP10 telemetry{};
    auto& p6 = telemetry.p9.p8.p7.p6;
    std::copy_n("CPU", 4, p6.ep_device_label);
    p6.calibrated_sweep_speed = 215;
    auto& p4 = p6.p5.p4;
    p4.p2.qc.optical_modality = 1;
    p4.p2.qc.withdrawal_status = 1;
    p4.p2.refinement.nice_type = 2;
    p4.p2.refinement.contour_count = 4;
    const std::array<float, 4> xs{0.30f, 0.50f, 0.50f, 0.30f};
    const std::array<float, 4> ys{0.35f, 0.35f, 0.65f, 0.65f};
    std::copy(xs.begin(), xs.end(), p4.p2.refinement.contour_x);
    std::copy(ys.begin(), ys.end(), p4.p2.refinement.contour_y);
    const std::array<float, 4> coverage{80, 60, 25, 40};
    std::copy(coverage.begin(), coverage.end(), p4.radar.quadrant_coverage);
    p4.radar.blind_spot_mask = 4;
    p6.p5.physical.scale_calibrated = 1;
    p6.p5.physical.scale_mm_per_px = 0.04f;
    p6.p5.physical.physical_diameter_mm = 7.25f;
    return telemetry;
}

void test_osd_pixels_and_isolation() {
    cv::Mat owner(484, 648, CV_8UC3, cv::Scalar(20, 30, 40));
    const auto original = owner.clone();
    const auto source = owner(cv::Rect(3, 2, 640, 480));
    auto telemetry = imaging_telemetry();
    RtTrackInfo track{};
    track.id = 9; track.state = 1;
    track.x1 = 140; track.y1 = 145; track.x2 = 370; track.y2 = 350;
    auto output = rt::OsdCompositor::compose(source, telemetry, std::span(&track, 1));
    require_imaging(output.type() == CV_8UC3 && output.size() == source.size(), "OSD changes the image layout");
    require_imaging(output.data != source.data && cv::norm(owner, original, cv::NORM_INF) == 0,
                    "OSD mutates or aliases a strided source");
    const auto filled = output.at<cv::Vec3b>(240, 256);
    require_imaging(filled[0] > 20 && filled[0] < 110 && filled[1] > 30 && filled[1] < 235,
                    "segmentation interior is missing or is opaque instead of translucent");
    require_imaging(output.at<cv::Vec3b>(145, 140) != source.at<cv::Vec3b>(145, 140),
                    "track corner box did not alter its corner pixel");
    require_imaging(output.at<cv::Vec3b>(380, 40) == source.at<cv::Vec3b>(380, 40),
                    "OSD modifies pixels outside its HUD and annotation ROIs");
    output.at<cv::Vec3b>(380, 40) = cv::Vec3b(255, 255, 255);
    require_imaging(cv::norm(owner, original, cv::NORM_INF) == 0, "returned OSD still aliases source ownership");

    const auto calibrated = rt::OsdCompositor::compose(source, telemetry, {});
    telemetry.p9.p8.p7.p6.p5.physical.physical_diameter_mm = 14.5f;
    const auto larger = rt::OsdCompositor::compose(source, telemetry, {});
    require_imaging(cv::norm(calibrated, larger, cv::NORM_INF) > 0, "calibrated diameter is not rendered");
    telemetry.p9.p8.p7.p6.p5.physical.scale_calibrated = 0;
    const auto uncalibrated = rt::OsdCompositor::compose(source, telemetry, {});
    telemetry.p9.p8.p7.p6.p5.physical.physical_diameter_mm = 99;
    const auto uncalibrated_other = rt::OsdCompositor::compose(source, telemetry, {});
    require_imaging(cv::norm(larger, uncalibrated, cv::NORM_INF) > 0 &&
                    cv::norm(uncalibrated, uncalibrated_other, cv::NORM_INF) == 0,
                    "uncalibrated OSD shows a physical diameter or fails to show calibration status");
    auto radar_changed = telemetry;
    radar_changed.p9.p8.p7.p6.p5.p4.radar.quadrant_coverage[0] = 0;
    require_imaging(cv::norm(uncalibrated, rt::OsdCompositor::compose(source, radar_changed, {}), cv::NORM_INF) > 0,
                    "coverage radar ignores quadrant coverage");
    auto invalid = telemetry;
    invalid.p9.p8.p7.p6.p5.p4.p2.refinement.contour_x[0] = std::numeric_limits<float>::quiet_NaN();
    auto absent = invalid;
    absent.p9.p8.p7.p6.p5.p4.p2.refinement.contour_count = 0;
    require_imaging(cv::norm(rt::OsdCompositor::compose(source, invalid, {}),
                            rt::OsdCompositor::compose(source, absent, {}), cv::NORM_INF) == 0,
                    "invalid contour coordinates produce a spurious annotation");
}

std::uint16_t read16(std::span<const std::uint8_t> bytes, std::size_t offset) {
    require_imaging(offset <= bytes.size() && bytes.size() - offset >= 2, "truncated DICOM uint16");
    return static_cast<std::uint16_t>(bytes[offset] | (std::uint16_t(bytes[offset + 1]) << 8));
}
std::uint32_t read32(std::span<const std::uint8_t> bytes, std::size_t offset) {
    return std::uint32_t(read16(bytes, offset)) | (std::uint32_t(read16(bytes, offset + 2)) << 16);
}
struct Element {
    std::string_view vr;
    std::span<const std::uint8_t> value;
    std::size_t end;
    std::string_view text() const {
        std::size_t size = value.size();
        while (size && (value[size - 1] == 0 || value[size - 1] == ' ')) --size;
        return {reinterpret_cast<const char*>(value.data()), size};
    }
};
using Elements = std::map<std::uint32_t, Element>;

Elements parse_dicom(const std::vector<std::uint8_t>& bytes) {
    require_imaging(bytes.size() >= 144 && std::all_of(bytes.begin(), bytes.begin() + 128,
                    [](auto byte) { return byte == 0; }) &&
                    std::string_view(reinterpret_cast<const char*>(bytes.data() + 128), 4) == "DICM",
                    "missing Part 10 preamble or DICM marker");
    Elements result;
    std::size_t position = 132;
    std::uint32_t previous = 0;
    while (position < bytes.size()) {
        require_imaging(bytes.size() - position >= 8, "truncated DICOM element header");
        const auto group = read16(bytes, position);
        const auto tag = (std::uint32_t(group) << 16) | read16(bytes, position + 2);
        require_imaging(tag > previous, "DICOM tags are duplicated or not ordered");
        previous = tag;
        const std::string_view vr(reinterpret_cast<const char*>(bytes.data() + position + 4), 2);
        const bool long_vr = vr == "OB" || vr == "OW" || vr == "OF" || vr == "SQ" || vr == "UT" ||
            vr == "UN" || vr == "OD" || vr == "OL" || vr == "UC" || vr == "UR" || vr == "OV" ||
            vr == "SV" || vr == "UV";
        const auto length = long_vr ? read32(bytes, position + 8) : read16(bytes, position + 6);
        if (long_vr) require_imaging(read16(bytes, position + 6) == 0, "long VR reserved bytes are nonzero");
        require_imaging(length % 2 == 0, "DICOM value length is odd");
        position += long_vr ? 12 : 8;
        require_imaging(length <= bytes.size() - position, "DICOM element extends beyond file");
        const auto value = std::span(bytes).subspan(position, length);
        position += length;
        const Element field{vr, value, position};
        if (vr != "OB" && vr != "US" && vr != "UL") {
            const auto text = field.text();
            const auto pad = text.size() & 1;
            require_imaging(text.find('\0') == std::string_view::npos && value.size() == text.size() + pad &&
                            (!pad || value.back() == (vr == "UI" ? 0 : ' ')),
                            "DICOM text must have exactly one VR-specific pad byte only when odd");
        }
        result.emplace(tag, field);
    }
    require_imaging(position == bytes.size(), "DICOM has trailing partial bytes");
    const auto& length = result.at(0x00020000);
    const auto dataset_start = result.at(0x00020013).end;
    require_imaging(length.end == 144 && length.vr == "UL" && length.value.size() == 4 &&
                    read32(length.value, 0) == dataset_start - length.end && read16(bytes, dataset_start) == 0x0008,
                    "incorrect File Meta Information Group Length");
    return result;
}

void check_uid(const Element& element) {
    const auto value = element.text();
    require_imaging(element.vr == "UI" && !value.empty() && value.size() <= 64 &&
                    value.front() != '.' && value.back() != '.', "invalid DICOM UID VR or length");
    bool component_start = true;
    for (std::size_t i = 0; i < value.size(); ++i) {
        const char ch = value[i];
        if (ch == '.') { require_imaging(!component_start, "empty UID component"); component_start = true; }
        else {
            require_imaging(ch >= '0' && ch <= '9', "nonnumeric DICOM UID");
            if (component_start && ch == '0')
                require_imaging(i + 1 == value.size() || value[i + 1] == '.', "UID component has a leading zero");
            component_start = false;
        }
    }
}

void test_dicom_metadata_and_rgb() {
    const auto telemetry = imaging_telemetry();
    std::set<std::string> identities;
    for (const auto size : {cv::Size(1, 1), cv::Size(3, 1), cv::Size(3, 2), cv::Size(3, 3)}) {
        cv::Mat owner(size.height + 2, size.width + 4, CV_8UC3, cv::Scalar(0, 0, 0));
        auto image = owner(cv::Rect(1, 1, size.width, size.height));
        for (int y = 0; y < image.rows; ++y)
            for (int x = 0; x < image.cols; ++x)
                image.at<cv::Vec3b>(y, x) = cv::Vec3b(static_cast<unsigned char>(1 + x),
                    static_cast<unsigned char>(31 + y), static_cast<unsigned char>(150 + 3 * y + x));
        const auto original = owner.clone();
        const auto bytes = rt::DicomWriter::encode(image, telemetry);
        const auto tags = parse_dicom(bytes);
        const std::map<std::uint32_t, std::string_view> required{
            {0x00020001, "OB"}, {0x00020002, "UI"}, {0x00020003, "UI"}, {0x00020010, "UI"}, {0x00020012, "UI"},
            {0x00080005, "CS"}, {0x00080008, "CS"}, {0x00080016, "UI"}, {0x00080018, "UI"},
            {0x00080020, "DA"}, {0x00080023, "DA"}, {0x00080030, "TM"}, {0x00080033, "TM"},
            {0x00080050, "SH"}, {0x00080060, "CS"}, {0x00080064, "CS"}, {0x00080070, "LO"}, {0x00080090, "PN"},
            {0x00081030, "LO"}, {0x0008103e, "LO"}, {0x00082111, "ST"},
            {0x00100010, "PN"}, {0x00100020, "LO"}, {0x00100030, "DA"}, {0x00100040, "CS"},
            {0x00120062, "CS"}, {0x00120063, "LO"}, {0x0020000d, "UI"}, {0x0020000e, "UI"},
            {0x00200010, "SH"}, {0x00200011, "IS"}, {0x00200013, "IS"}, {0x00200020, "CS"},
            {0x00280002, "US"}, {0x00280004, "CS"}, {0x00280006, "US"}, {0x00280010, "US"},
            {0x00280011, "US"}, {0x00280100, "US"}, {0x00280101, "US"}, {0x00280102, "US"},
            {0x00280103, "US"}, {0x00280301, "CS"}, {0x00284000, "LT"}, {0x7fe00010, "OB"}};
        for (const auto& [tag, vr] : required)
            require_imaging(tags.contains(tag) && tags.at(tag).vr == vr, "SC module is missing a required tag or uses wrong VR");
        for (const auto& [tag, element] : tags)
            if (element.vr == "UI") check_uid(element);
        require_imaging(tags.at(0x00020001).value.size() == 2 && tags.at(0x00020001).value[0] == 0 &&
                        tags.at(0x00020001).value[1] == 1, "wrong file meta version");
        require_imaging(tags.at(0x00020002).text() == "1.2.840.10008.5.1.4.1.1.7" &&
                        tags.at(0x00080016).text() == tags.at(0x00020002).text() &&
                        tags.at(0x00020003).text() == tags.at(0x00080018).text() &&
                        tags.at(0x00020010).text() == "1.2.840.10008.1.2.1", "SC SOP or transfer syntax mismatch");
        require_imaging(tags.at(0x00080005).text() == "ISO_IR 192" &&
                        tags.at(0x00100010).text() == "ANONYMOUS" && tags.at(0x00100020).text() == "RESEARCH" &&
                        tags.at(0x00120062).text() == "YES" && tags.at(0x00080020).value.empty() &&
                        tags.at(0x00100030).value.empty(), "research export leaks or invents patient metadata");
        require_imaging(tags.at(0x00080060).text() == "OT" && tags.at(0x00080064).text() == "WSD" &&
                        tags.at(0x00080008).text() == "DERIVED\\SECONDARY" && tags.at(0x00280301).text() == "YES",
                        "SC derivation or burned annotation attributes are wrong");
        for (const auto tag : {0x00080018u, 0x0020000du, 0x0020000eu})
            require_imaging(identities.insert(std::string(tags.at(tag).text())).second, "instance/study/series UID reused");
        const std::map<std::uint32_t, std::uint16_t> matrix{
            {0x00280002, 3}, {0x00280006, 0}, {0x00280010, static_cast<std::uint16_t>(image.rows)},
            {0x00280011, static_cast<std::uint16_t>(image.cols)}, {0x00280100, 8}, {0x00280101, 8},
            {0x00280102, 7}, {0x00280103, 0}};
        for (const auto& [tag, value] : matrix)
            require_imaging(tags.at(tag).value.size() == 2 && read16(tags.at(tag).value, 0) == value,
                            "RGB pixel matrix parameters are incomplete or wrong");
        require_imaging(tags.at(0x00280004).text() == "RGB", "wrong SC photometric interpretation");
        const auto pixels = tags.at(0x7fe00010).value;
        const auto count = image.total() * 3;
        require_imaging(pixels.size() == count + (count & 1), "pixel data length or even padding is wrong");
        std::size_t offset = 0;
        for (int y = 0; y < image.rows; ++y)
            for (int x = 0; x < image.cols; ++x) {
                const auto bgr = image.at<cv::Vec3b>(y, x);
                require_imaging(pixels[offset] == bgr[2] && pixels[offset + 1] == bgr[1] && pixels[offset + 2] == bgr[0],
                                "strided BGR input is not encoded as complete interleaved RGB rows");
                offset += 3;
            }
        if (count & 1) require_imaging(pixels.back() == 0, "odd OB pixel data is not zero padded");
        require_imaging(cv::norm(owner, original, cv::NORM_INF) == 0, "DICOM encoding mutates source pixels");
        const auto comments = tags.at(0x00284000).text();
        for (const auto text : {"not a Structured Report", "clinical certification", "1 CAUTION", "Superior=80.00",
                                "Inferior=60.00", "Left=25.00", "Right=40.00", "CALIBRATED diameter 7.250 mm", "NICE=Type 2"})
            require_imaging(comments.find(text) != std::string_view::npos, "research summary omits calibrated/QC information");
    }
    auto uncalibrated = telemetry;
    uncalibrated.p9.p8.p7.p6.p5.physical.scale_calibrated = 0;
    const auto bytes = rt::DicomWriter::encode(cv::Mat(1, 1, CV_8UC3, cv::Scalar(1, 2, 3)), uncalibrated);
    const auto comments = parse_dicom(bytes).at(0x00284000).text();
    require_imaging(comments.find("UNCALIBRATED diameter unavailable") != std::string_view::npos &&
                    comments.find("7.250 mm") == std::string_view::npos,
                    "DICOM summary asserts a physical diameter without calibration");
}

void test_dicom_private_values_and_padding() {
    RtTelemetryP19 telemetry;
    std::memset(&telemetry, 0, sizeof(telemetry));
    telemetry.eqi_coverage_score = std::numeric_limits<double>::max();
    telemetry.eqi_effective_seconds = std::numeric_limits<double>::infinity();
    auto& p6 = telemetry.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6;
    p6.p5.physical.scale_calibrated = 1;
    p6.p5.physical.scale_mm_per_px = std::numeric_limits<float>::quiet_NaN();
    p6.p5.physical.physical_diameter_mm = 12;
    p6.calibrated_sweep_speed = std::numeric_limits<float>::infinity();
    const cv::Mat pixel(1, 1, CV_8UC3, cv::Scalar(9, 8, 7));
    // Changing one digit toggles the private UT's padding independently of the odd OB.
    for (const double score : {std::numeric_limits<double>::quiet_NaN(), 12.0}) {
        telemetry.eqi_score = score;
        const auto bytes = rt::DicomWriter::encode(pixel, telemetry);
        const auto tags = parse_dicom(bytes);
        const auto& field = tags.at(0x00111001);
        const auto json = field.text();
        require_imaging(tags.at(0x00110010).vr == "LO" && tags.at(0x00110010).text() == "RT_RESEARCH_EQI" &&
                        field.vr == "UT" && json.ends_with('}') &&
                        json.starts_with(std::isnan(score) ? "{\"eqi_score\":0," : "{\"eqi_score\":12,") &&
                        json.find("\"eqi_coverage_score\":100,") != std::string_view::npos &&
                        json.find("\"eqi_effective_seconds\":0,") != std::string_view::npos,
                        "P19 private UT must contain finite bounded EQI values");
        const auto comments = tags.at(0x00284000).text();
        require_imaging(comments.find("UNCALIBRATED diameter unavailable") != std::string_view::npos &&
                        comments.find("sweep 0.000 px/s") != std::string_view::npos,
                        "invalid scale or sweep produced a physical measurement or nonfinite summary");
        const auto& pixels = tags.at(0x7fe00010);
        require_imaging(pixels.vr == "OB" && pixels.end == bytes.size() && pixels.value.size() == 4 &&
                        pixels.value[0] == 7 && pixels.value[1] == 8 && pixels.value[2] == 9 && pixels.value[3] == 0,
                        "P19 odd RGB must end the dataset with a single zero pad");
    }
}

void test_imaging_input_validation() {
    const RtTelemetryP10 telemetry{};
    for (const auto& image : {cv::Mat(), cv::Mat(2, 2, CV_8UC1), cv::Mat(2, 2, CV_8UC4), cv::Mat(2, 2, CV_32FC3)}) {
        bool osd_rejected = false, dicom_rejected = false;
        try { (void)rt::OsdCompositor::compose(image, telemetry, {}); }
        catch (const std::invalid_argument&) { osd_rejected = true; }
        try { (void)rt::DicomWriter::encode(image, telemetry); }
        catch (const std::invalid_argument&) { dicom_rejected = true; }
        require_imaging(osd_rejected && dicom_rejected, "invalid image type/empty input was not rejected");
    }
    const int dimensions[]{2, 2, 2};
    const cv::Mat volume(3, dimensions, CV_8UC3);
    bool osd_rejected = false, dicom_rejected = false;
    try { (void)rt::OsdCompositor::compose(volume, telemetry, {}); }
    catch (const std::invalid_argument&) { osd_rejected = true; }
    try { (void)rt::DicomWriter::encode(volume, telemetry); }
    catch (const std::invalid_argument&) { dicom_rejected = true; }
    require_imaging(osd_rejected && dicom_rejected, "3D image was accepted as a 2D capture");
    bool oversized_rejected = false;
    try { (void)rt::DicomWriter::encode(cv::Mat(1, 65536, CV_8UC3), telemetry); }
    catch (const std::invalid_argument&) { oversized_rejected = true; }
    require_imaging(oversized_rejected, "DICOM silently truncates a 16-bit column count");
}
}  // namespace

void run_av4_imaging_tests() {
    test_osd_pixels_and_isolation();
    test_dicom_metadata_and_rgb();
    test_dicom_private_values_and_padding();
    test_imaging_input_validation();
}
