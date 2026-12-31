#include "dicom_writer.hpp"
#include "runtime_health.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>

namespace rt {
namespace {
constexpr std::string_view sc_class = "1.2.840.10008.5.1.4.1.1.7";
constexpr std::string_view explicit_le = "1.2.840.10008.1.2.1";
// UUID-derived implementation identity, stable across files and executions.
constexpr std::string_view implementation_uid = "2.25.302199375853876581044428656319861219044";
using Bytes = std::vector<std::uint8_t>;

void u16(Bytes& out, std::uint16_t value) {
    out.push_back(static_cast<std::uint8_t>(value));
    out.push_back(static_cast<std::uint8_t>(value >> 8));
}
void u32(Bytes& out, std::uint32_t value) {
    u16(out, static_cast<std::uint16_t>(value));
    u16(out, static_cast<std::uint16_t>(value >> 16));
}
void header(Bytes& out, std::uint16_t group, std::uint16_t element,
            std::string_view vr, std::uint32_t length) {
    u16(out, group); u16(out, element);
    out.push_back(static_cast<std::uint8_t>(vr[0]));
    out.push_back(static_cast<std::uint8_t>(vr[1]));
    if (vr == "OB" || vr == "UT") { u16(out, 0); u32(out, length); }
    else {
        if (length > std::numeric_limits<std::uint16_t>::max())
            throw std::length_error("DICOM short VR value exceeds 16-bit length");
        u16(out, static_cast<std::uint16_t>(length));
    }
}
void text(Bytes& out, std::uint16_t group, std::uint16_t element,
          std::string_view vr, std::string_view value) {
    const auto length = value.size() + (value.size() & 1);
    if (length > std::numeric_limits<std::uint32_t>::max())
        throw std::length_error("DICOM text exceeds explicit VR length");
    header(out, group, element, vr, static_cast<std::uint32_t>(length));
    out.insert(out.end(), value.begin(), value.end());
    if (value.size() & 1) out.push_back(vr == "UI" ? 0 : ' ');
}
void us(Bytes& out, std::uint16_t group, std::uint16_t element, std::uint16_t value) {
    header(out, group, element, "US", 2); u16(out, value);
}

std::string unique_uid() {
    // DICOM's 2.25 namespace represents a UUID as one unsigned decimal integer.
    // Bytewise division is portable to MSVC, which has no native uint128_t.
    std::array<std::uint8_t, 16> uuid{};
    std::random_device random;
    std::uniform_int_distribution<std::uint32_t> distribution;
    for (std::size_t i = 0; i < uuid.size(); i += 4) {
        const auto word = distribution(random);
        for (int b = 0; b < 4; ++b) uuid[i + b] = static_cast<std::uint8_t>(word >> (b * 8));
    }
    uuid[6] = (uuid[6] & 0x0f) | 0x40;
    uuid[8] = (uuid[8] & 0x3f) | 0x80;
    std::string digits;
    bool nonzero;
    do {
        unsigned remainder = 0;
        nonzero = false;
        for (auto& byte : uuid) {
            const unsigned dividend = remainder * 256 + byte;
            byte = static_cast<std::uint8_t>(dividend / 10);
            remainder = dividend % 10;
            nonzero = nonzero || byte != 0;
        }
        digits += static_cast<char>('0' + remainder);
    } while (nonzero);
    std::reverse(digits.begin(), digits.end());
    return "2.25." + digits;
}

double bounded(double value, double maximum) {
    return std::isfinite(value) ? std::clamp(value, 0.0, maximum) : 0.0;
}

std::string summary(const RtTelemetryP10& telemetry) {
    const auto& p6 = telemetry.p9.p8.p7.p6;
    const auto& p4 = p6.p5.p4;
    const auto& qc = p4.p2.qc;
    const auto& physical = p6.p5.physical;
    const int score = std::clamp(qc.withdrawal_status, 0, 2);
    const std::array<const char*, 3> states{"NORMAL", "CAUTION", "RAPID"};
    const bool calibrated = physical.scale_calibrated &&
        std::isfinite(physical.scale_mm_per_px) && physical.scale_mm_per_px > 0;
    const bool measured = calibrated && std::isfinite(physical.physical_diameter_mm) &&
        physical.physical_diameter_mm > 0;
    const auto diameter = measured ? std::format("CALIBRATED diameter {:.3f} mm", physical.physical_diameter_mm)
        : std::string(calibrated ? "CALIBRATED diameter unavailable" : "UNCALIBRATED diameter unavailable");
    const auto& radar = p4.radar;
    const int nice = p4.p2.refinement.nice_type;
    return std::format(
        "Research Secondary Capture only; not a Structured Report, diagnosis or clinical certification. "
        "No patient information collected in metadata. "
        "Withdrawal score (ordinal 0 NORMAL/1 CAUTION/2 RAPID): {} {}; "
        "sweep {:.3f} px/s (depth-adjusted image motion, not physical speed). "
        "Coverage percent Superior={:.2f}, Inferior={:.2f}, Left={:.2f}, Right={:.2f}; blind spot mask={}. "
        "{}; optical modality={}; NICE={} (research estimate).",
        score, states[score], bounded(p6.calibrated_sweep_speed, 1e9),
        bounded(radar.quadrant_coverage[0], 100), bounded(radar.quadrant_coverage[1], 100),
        bounded(radar.quadrant_coverage[2], 100), bounded(radar.quadrant_coverage[3], 100),
        radar.blind_spot_mask & 15, diameter, qc.optical_modality == 1 ? "NBI" : "WLI",
        nice == 1 ? "Type 1" : (nice == 2 ? "Type 2" : "N/A"));
}
}  // namespace

static std::vector<std::uint8_t> encode_sc(const cv::Mat& osd_bgr,
    const RtTelemetryP10& telemetry, const RtTelemetryP19* p19, const RtTelemetryP20* p20 = nullptr) {
    if (osd_bgr.empty() || osd_bgr.dims != 2 || osd_bgr.type() != CV_8UC3 ||
        osd_bgr.rows > 65535 || osd_bgr.cols > 65535)
        throw std::invalid_argument("DICOM SC requires nonempty CV_8UC3 with dimensions at most 65535");
    const auto rows = static_cast<std::size_t>(osd_bgr.rows);
    const auto columns = static_cast<std::size_t>(osd_bgr.cols);
    constexpr auto max_pixels_bytes = std::numeric_limits<std::uint32_t>::max() - 1u;
    if (rows > max_pixels_bytes / 3u / columns)
        throw std::length_error("DICOM uncompressed pixel data exceeds explicit VR length");
    const auto pixel_bytes = rows * columns * 3;
    const auto padded_bytes = pixel_bytes + (pixel_bytes & 1);
    Bytes out;
    if (padded_bytes > out.max_size() - 4096)
        throw std::length_error("DICOM output exceeds addressable vector size");
    out.reserve(padded_bytes + 4096);
    out.resize(128, 0);
    out.insert(out.end(), {'D', 'I', 'C', 'M'});
    const auto instance = unique_uid();
    header(out, 0x0002, 0x0000, "UL", 4);
    const auto group_length_offset = out.size();
    u32(out, 0);
    const auto meta_start = out.size();
    header(out, 0x0002, 0x0001, "OB", 2);
    out.push_back(0); out.push_back(1);
    text(out, 0x0002, 0x0002, "UI", sc_class);
    text(out, 0x0002, 0x0003, "UI", instance);
    text(out, 0x0002, 0x0010, "UI", explicit_le);
    text(out, 0x0002, 0x0012, "UI", implementation_uid);
    text(out, 0x0002, 0x0013, "SH", "RT_RESEARCH_P11");
    const auto group_length = static_cast<std::uint32_t>(out.size() - meta_start);
    for (int b = 0; b < 4; ++b)
        out[group_length_offset + b] = static_cast<std::uint8_t>(group_length >> (8 * b));

    text(out, 0x0008, 0x0005, "CS", "ISO_IR 192");
    text(out, 0x0008, 0x0008, "CS", "DERIVED\\SECONDARY");
    text(out, 0x0008, 0x0016, "UI", sc_class);
    text(out, 0x0008, 0x0018, "UI", instance);
    text(out, 0x0008, 0x0020, "DA", "");  // Unknown acquisition/study timing is not fabricated.
    text(out, 0x0008, 0x0023, "DA", "");
    text(out, 0x0008, 0x0030, "TM", "");
    text(out, 0x0008, 0x0033, "TM", "");
    text(out, 0x0008, 0x0050, "SH", "");
    text(out, 0x0008, 0x0060, "CS", "OT");
    text(out, 0x0008, 0x0064, "CS", "WSD");
    text(out, 0x0008, 0x0070, "LO", "Endoscope Research Engine");
    text(out, 0x0008, 0x0090, "PN", "");
    text(out, 0x0008, 0x1030, "LO", "Deidentified research study - not for clinical use");
    text(out, 0x0008, 0x103e, "LO", "Research OSD Secondary Capture");
    text(out, 0x0008, 0x2111, "ST", "BGR research OSD converted to uncompressed RGB; supplied pixels must be PHI-redacted.");
    text(out, 0x0010, 0x0010, "PN", "ANONYMOUS");
    text(out, 0x0010, 0x0020, "LO", "RESEARCH");
    text(out, 0x0010, 0x0030, "DA", "");
    text(out, 0x0010, 0x0040, "CS", "");
    if (p19) {
        // Private creator reserves (0011,10xx); no standard clinical meaning is claimed.
        text(out, 0x0011, 0x0010, "LO", "RT_RESEARCH_EQI");
        text(out, 0x0011, 0x1001, "UT", std::format(
            R"({{"eqi_score":{},"eqi_stability_score":{},"eqi_coverage_score":{},)"
            R"("eqi_duration_score":{},"eqi_modality_score":{},"eqi_measurement_score":{},)"
            R"("eqi_effective_seconds":{},"heuristic":true,"validated_clinical_index":false,)"
            R"("measurement_note":"Neutral and excluded without confirmed lesions; not lesion evidence"}})",
            bounded(p19->eqi_score, 100), bounded(p19->eqi_stability_score, 100),
            bounded(p19->eqi_coverage_score, 100), bounded(p19->eqi_duration_score, 100),
            bounded(p19->eqi_modality_score, 100), bounded(p19->eqi_measurement_score, 100),
            bounded(p19->eqi_effective_seconds, 1e12)));
        text(out, 0x0011, 0x1002, "LO", "Heuristic research EQI; not a validated clinical index");
    }
    if (p20) {
        std::string details = R"({"schema_version":20)";
        append_p20_json(std::back_inserter(details), *p20);
        details += '}';
        text(out, 0x0011, 0x1003, "UT", details);
    }
    text(out, 0x0012, 0x0062, "CS", "YES");
    text(out, 0x0012, 0x0063, "LO", "No patient metadata collected; caller supplies redacted pixels");
    text(out, 0x0020, 0x000d, "UI", unique_uid());
    text(out, 0x0020, 0x000e, "UI", unique_uid());
    text(out, 0x0020, 0x0010, "SH", "RESEARCH");
    text(out, 0x0020, 0x0011, "IS", "1");
    text(out, 0x0020, 0x0013, "IS", "1");
    text(out, 0x0020, 0x0020, "CS", "");
    us(out, 0x0028, 0x0002, 3);
    text(out, 0x0028, 0x0004, "CS", "RGB");
    us(out, 0x0028, 0x0006, 0);
    us(out, 0x0028, 0x0010, static_cast<std::uint16_t>(rows));
    us(out, 0x0028, 0x0011, static_cast<std::uint16_t>(columns));
    us(out, 0x0028, 0x0100, 8);
    us(out, 0x0028, 0x0101, 8);
    us(out, 0x0028, 0x0102, 7);
    us(out, 0x0028, 0x0103, 0);
    text(out, 0x0028, 0x0301, "CS", "YES");
    text(out, 0x0028, 0x4000, "LT", summary(telemetry));
    header(out, 0x7fe0, 0x0010, "OB", static_cast<std::uint32_t>(padded_bytes));
    const auto pixel_offset = out.size();
    out.resize(pixel_offset + padded_bytes, 0);
    auto* destination = out.data() + pixel_offset;
    for (int y = 0; y < osd_bgr.rows; ++y) {
        const auto* source = osd_bgr.ptr<cv::Vec3b>(y);
        for (int x = 0; x < osd_bgr.cols; ++x) {
            *destination++ = source[x][2];
            *destination++ = source[x][1];
            *destination++ = source[x][0];
        }
    }
    return out;
}

std::vector<std::uint8_t> DicomWriter::encode(const cv::Mat& osd_bgr,
                                             const RtTelemetryP10& telemetry) {
    return encode_sc(osd_bgr, telemetry, nullptr);
}

std::vector<std::uint8_t> DicomWriter::encode(const cv::Mat& osd_bgr,
                                             const RtTelemetryP19& telemetry) {
    return encode_sc(osd_bgr, telemetry.p18.p17.p16.p15.p14.p13.p12.p11.p10, &telemetry);
}

std::vector<std::uint8_t> DicomWriter::encode(const cv::Mat& osd_bgr,
                                             const RtTelemetryP20& telemetry) {
    return encode_sc(osd_bgr, telemetry.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10, &telemetry.p19, &telemetry);
}

}  // namespace rt
