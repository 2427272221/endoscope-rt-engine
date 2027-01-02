#include "clinical_interop.hpp"
#include <ctime>
#include <numbers>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace rt {
namespace {

using Bytes = std::vector<std::uint8_t>;
constexpr std::string_view kSrClass = "1.2.840.10008.5.1.4.1.1.88.33";
constexpr std::string_view kExplicitLe = "1.2.840.10008.1.2.1";
constexpr std::string_view kImplementationUid = "2.25.302199375853876581044428656319861219044";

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
    u16(out, group);
    u16(out, element);
    out.push_back(static_cast<std::uint8_t>(vr[0]));
    out.push_back(static_cast<std::uint8_t>(vr[1]));
    const bool long_vr = vr == "OB" || vr == "OW" || vr == "OF" || vr == "SQ" ||
                        vr == "UT" || vr == "UN";
    if (long_vr) {
        u16(out, 0);
        u32(out, length);
    } else {
        if (length > std::numeric_limits<std::uint16_t>::max())
            throw std::length_error("DICOM short VR exceeds 16-bit length");
        u16(out, static_cast<std::uint16_t>(length));
    }
}

void text(Bytes& out, std::uint16_t group, std::uint16_t element,
          std::string_view vr, std::string_view value) {
    const auto length = value.size() + (value.size() & 1u);
    if (length > std::numeric_limits<std::uint32_t>::max())
        throw std::length_error("DICOM text exceeds explicit VR length");
    header(out, group, element, vr, static_cast<std::uint32_t>(length));
    out.insert(out.end(), value.begin(), value.end());
    if (value.size() & 1u) out.push_back(vr == "UI" ? 0 : ' ');
}

Bytes item(const Bytes& body) {
    Bytes out;
    u16(out, 0xfffe);
    u16(out, 0xe000);
    u32(out, static_cast<std::uint32_t>(body.size()));
    out.insert(out.end(), body.begin(), body.end());
    return out;
}

Bytes sequence(std::uint16_t group, std::uint16_t element,
               const std::vector<Bytes>& items) {
    Bytes body;
    for (const auto& value : items) body.insert(body.end(), value.begin(), value.end());
    Bytes out;
    header(out, group, element, "SQ", static_cast<std::uint32_t>(body.size()));
    out.insert(out.end(), body.begin(), body.end());
    return out;
}

void append(Bytes& out, const Bytes& value) {
    out.insert(out.end(), value.begin(), value.end());
}

std::string decimal(double value) {
    if (!std::isfinite(value)) throw std::invalid_argument("non-finite measurement");
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    stream << std::setprecision(8) << value;
    return stream.str();
}

std::string unique_uid() {
    std::array<std::uint8_t, 16> uuid{};
    std::random_device random;
    std::uniform_int_distribution<std::uint32_t> distribution;
    for (std::size_t i = 0; i < uuid.size(); i += 4) {
        const auto word = distribution(random);
        for (int byte = 0; byte < 4; ++byte)
            uuid[i + byte] = static_cast<std::uint8_t>(word >> (byte * 8));
    }
    uuid[6] = static_cast<std::uint8_t>((uuid[6] & 0x0fu) | 0x40u);
    uuid[8] = static_cast<std::uint8_t>((uuid[8] & 0x3fu) | 0x80u);
    std::string digits;
    bool nonzero;
    do {
        unsigned remainder = 0;
        nonzero = false;
        for (auto& byte : uuid) {
            const unsigned dividend = remainder * 256u + byte;
            byte = static_cast<std::uint8_t>(dividend / 10u);
            remainder = dividend % 10u;
            nonzero = nonzero || byte != 0;
        }
        digits += static_cast<char>('0' + remainder);
    } while (nonzero);
    std::reverse(digits.begin(), digits.end());
    return "2.25." + digits;
}

struct Concept {
    std::string_view code, scheme, meaning;
};

Bytes code_sequence(Concept concept_code, std::uint16_t element = 0xa043) {
    Bytes body;
    text(body, 0x0008, 0x0100, "SH", concept_code.code);
    text(body, 0x0008, 0x0102, "SH", concept_code.scheme);
    text(body, 0x0008, 0x0104, "LO", concept_code.meaning);
    return sequence(0x0040, element, {item(body)});
}

Bytes content(Concept name, std::string_view type, std::string_view relation = "CONTAINS") {
    Bytes body;
    if (!relation.empty()) text(body, 0x0040, 0xa010, "CS", relation);
    text(body, 0x0040, 0xa040, "CS", type);
    append(body, code_sequence(name));
    if (type == "CONTAINER") text(body, 0x0040, 0xa050, "CS", "SEPARATE");
    return body;
}

Bytes template_id(std::string_view id) {
    Bytes body;
    text(body, 0x0008, 0x0105, "CS", "DCMR");
    text(body, 0x0040, 0xdb00, "CS", id);
    return sequence(0x0040, 0xa504, {item(body)});
}

Bytes context(Concept name, std::string_view value, bool uid = false) {
    auto body = content(name, uid ? "UIDREF" : "TEXT", "HAS OBS CONTEXT");
    text(body, 0x0040, uid ? 0xa124 : 0xa160, uid ? "UI" : "UT", value);
    return item(body);
}

Bytes coded_context(Concept name, Concept value, std::string_view relation) {
    auto body = content(name, "CODE", relation);
    append(body, code_sequence(value, 0xa168));
    return item(body);
}

struct Measurement {
    Concept name;
    std::string_view id, unit, unit_name;
    double value;
    bool present;
    bool qualify_absence = false;
};

std::array<Measurement, 29> measurements(const ClinicalReport& report) {
    const auto& m = report.morphology;
    const auto events = report.events.value_or(EventMetrics{});
    const auto& optics = report.optics;
    const auto tool = report.instrument.value_or(InstrumentStats{});
    const auto lumen = report.lumen.value_or(LumenStats{});
    const auto& p = lumen.phenotype;
    const auto specular = report.specular.value_or(SpecularStats{});
    const auto boundary = report.boundary.value_or(BoundaryStats{});
    const bool workflow = !report.timeline.empty();
    const double bbps = events.cleanliness.bbps_score;
    return {{
        {{"42798000", "SCT", "Area"}, "lesion-area", "mm2", "square millimeter", m.lesion_area_mm2, m.calibrated},
        {{"81827009", "SCT", "Diameter"}, "lesion-diameter", "mm", "millimeter", m.lesion_diameter_mm, m.calibrated},
        {{"IRREGULARITY", "99RT", "Boundary irregularity index"}, "lesion-irregularity",
         "1", "ratio", m.lesion_irregularity_index, m.calibrated},
        {{"VDI", "99RT", "Vascular density index"}, "vascular-density-index",
         "1", "ratio", report.vessels.vascular_density_index, report.vessels.valid()},
        {{"UNIQUE", "99RT", "Unique lesions"}, "unique-lesion-count", "1", "count",
         static_cast<double>(events.unique_lesion_count), report.events.has_value()},
        {{"REID", "99RT", "Re-identification recalls"}, "reid-recall-count", "1", "count",
         static_cast<double>(events.reid_recall_count), report.events.has_value()},
        {{"BBPS-PROXY", "99RT", "Image cleanliness proxy"}, "bbps-score", "1", "score",
         bbps, bbps >= 0 && bbps <= 3},
        {{"LUMEN-X", "99RT", "Normalized lumen anchor X (2D proxy)"}, "lumen-center-x",
         "1", "ratio", optics.lumen_center_x, optics.enabled},
        {{"LUMEN-Y", "99RT", "Normalized lumen anchor Y (2D proxy)"}, "lumen-center-y",
         "1", "ratio", optics.lumen_center_y, optics.enabled},
        {{"LUMEN-CONF", "99RT", "Lumen proxy confidence"}, "lumen-confidence",
         "1", "ratio", optics.lumen_confidence, optics.enabled},
        {{"OPTICS-MS", "99RT", "Optical processing time"}, "optics-comp-ms",
         "ms", "millisecond", optics.optics_comp_ms, optics.enabled},
        {{"PHASE", "99RT", "Workflow phase proxy"}, "workflow-phase", "1", "index",
         static_cast<double>(report.workflow.phase), workflow},
        {{"WITHDRAWAL", "99RT", "Effective withdrawal time proxy"}, "effective-withdrawal-sec", "s", "second",
         report.workflow.effective_withdrawal_sec, workflow},
        {{"AUTODOC", "99RT", "Auto photo count"}, "autodoc-captured-count", "1", "count",
         static_cast<double>(report.workflow.autodoc_captured_count), workflow},
        {{"TOOL-PRESENT", "99RT", "Instrument present"}, "tool-present", "1", "flag",
         static_cast<double>(tool.tool_present), report.instrument.has_value()},
        {{"TOOL-FROZEN", "99RT", "Instrument interaction morphology freeze"}, "tool-interaction-active", "1", "flag",
         static_cast<double>(tool.tool_interaction_active), report.instrument.has_value()},
        {{"TOOL-X", "99RT", "Normalized tip X"}, "tool-tip-x", "1", "ratio", tool.tool_tip_x, tool.tool_present},
        {{"TOOL-Y", "99RT", "Normalized tip Y"}, "tool-tip-y", "1", "ratio", tool.tool_tip_y, tool.tool_present},
        {{"TOOL-DIST", "99RT", "Tip to contour nominal plane distance"}, "tool-lesion-distance-mm",
         "mm", "millimeter", tool.tool_lesion_distance_mm, tool.tool_present && tool.tool_lesion_distance_mm >= 0},
        {{"LUMEN-COVERAGE", "99RT", "Lumen mosaic grid coverage proxy"}, "lumen-coverage-pct",
         "%", "percent", lumen.lumen_coverage_pct, report.lumen.has_value()},
        {{"LUMEN-KEYFRAMES", "99RT", "Spatial keyframe count"}, "lumen-keyframes-count",
         "1", "count", static_cast<double>(lumen.lumen_keyframes_count), report.lumen.has_value()},
        {{"PARIS-CLASS", "99RT", "Paris research proxy (1 Ip/Is, 2 IIa)"}, "paris-class-code",
         "1", "index", static_cast<double>(p.paris_class_code), p.paris_class_code != 0, report.lumen.has_value()},
        {{"NICE-CLASS", "99RT", "NICE research proxy (1/2/3)"}, "nice-class-code",
         "1", "index", static_cast<double>(p.nice_class_code), p.nice_class_code != 0, report.lumen.has_value()},
        {{"SPEC-ACTIVE", "99RT", "Specular restoration active"}, "specular-restore-active",
         "1", "flag", static_cast<double>(specular.active), report.specular.has_value()},
        {{"SPEC-PIXELS", "99RT", "Interpolated highlight pixel count"}, "specular-restored-pixels",
         "1", "count", static_cast<double>(specular.pixels), report.specular.has_value()},
        {{"SPEC-MS", "99RT", "Specular restoration time"}, "specular-restore-ms",
         "ms", "millisecond", specular.ms, report.specular.has_value()},
        {{"BND-SCORE", "99RT", "Boundary uncertainty proxy"}, "boundary-uncertainty-score",
         "1", "ratio", boundary.boundary_uncertainty_score, boundary.boundary_uncertainty_score >= 0, report.boundary.has_value()},
        {{"BND-HALF", "99RT", "Contour uncertainty half-width proxy"}, "contour-uncertainty-mm",
         "mm", "millimeter", boundary.contour_uncertainty_mm, boundary.contour_uncertainty_mm >= 0, report.boundary.has_value()},
        {{"SIZE-TIER", "99RT", "Equivalent diameter size tier proxy"}, "size-risk-tier",
         "1", "index", static_cast<double>(boundary.size_risk_tier), boundary.size_risk_tier > 0, report.boundary.has_value()}
    }};
}

Bytes numeric_content(const Measurement& m) {
    auto body = content(m.name, "NUM");
    if (!m.present) {
        // Empty Measured Value Sequence and a coded Numeric Value Qualifier.
        append(body, sequence(0x0040, 0xa300, {}));
        const bool boundary = m.id == "boundary-uncertainty-score" || m.id == "contour-uncertainty-mm" || m.id == "size-risk-tier";
        append(body, code_sequence({boundary ? "NO-BOUNDARY" : "NO-PHENOTYPE", "99RT", "dataAbsentReason unknown (no valid paired lesion)"}, 0xa301));
        return item(body);
    }
    auto measured = code_sequence({m.unit, "UCUM", m.unit_name}, 0x08ea);
    text(measured, 0x0040, 0xa30a, "DS", decimal(m.value));
    append(body, sequence(0x0040, 0xa300, {item(measured)}));
    return item(body);
}

std::string conclusion(const ClinicalReport& report) {
    std::string message = "Research only. Frame " + std::to_string(report.frame_index) + ". ";
    if (report.clinical_interlock_active) message += "AI limited. Use original optical image. ";
    if (report.events) {
        message += "Session events. ";
        message += report.events->cleanliness.bbps_score >= 0 ? "BBPS proxy. " : "BBPS unavailable. ";
        if (report.events->cleanliness.low()) message += "Low cleanliness. ";
    }
    if (!report.timeline.empty()) message += "Workflow proxy. ";
    if (report.instrument) {
        message += report.instrument->tool_present ? "Tool present. " : "Tool absent. ";
        if (report.instrument->tool_interaction_active) message += "Morphology frozen. ";
        message += report.instrument->tool_lesion_distance_mm >= 0 ?
            "Nominal tip distance. " : "Tip distance unavailable. ";
    }
    if (report.optics.enabled) message += "2D lumen proxy. ";
    if (report.lumen) {
        message += "2D mosaic proxy. ";
        message += report.lumen->phenotype.paris_class_code ? "Research phenotype. " : "Phenotype unavailable. ";
    }
    if (report.specular) message += "Specular interpolation metrics. ";
    if (report.boundary) {
        message += "Boundary proxy. ";
        if (report.boundary->boundary_uncertainty_score >= 0) message += "Edge measured. ";
        if (report.boundary->size_risk_tier) message += "Size interval available. ";
    }
    if (!report.vessels.valid()) message += "VDI unavailable. ";
    if (!report.morphology.calibrated) {
        return message + (report.vessels.valid() ? "Physical scale unavailable." : "No quantitative lesion measurement available.");
    }
    return message + (report.nominal_distance ? "Nominal working distance estimate." : "Forceps scale estimate.");
}

}  // namespace

bool ClinicalInterlock::observe(bool bypass, double latency_ms, double target_ms,
                                float confidence_scale, AuditLedger& audit) {
    // ArtifactDetector maps severity [0,1] to confidence multipliers [1,0.5].
    severe_frames_ = confidence_scale <= 0.625f ? std::min(3, severe_frames_ + 1) : 0;
    const bool limited = bypass || !std::isfinite(latency_ms) || latency_ms > target_ms || severe_frames_ == 3;
    if (limited != active_) {
        audit.append(limited ? "clinical_interlock_activated" : "clinical_interlock_cleared",
                     !limited ? "recovered" : bypass ? "watchdog_bypass" :
                     severe_frames_ == 3 ? "persistent_optical_artifact" : "latency_target");
        active_ = limited;
    }
    return active_;
}

PhysicalMorphology quantify_morphology(const RtPhysicalSize& physical, const RtRefinement& mask,
                                       int width, int height, const CameraIntrinsics& camera) {
    if (!camera.enabled()) {
        if (!physical.scale_calibrated || !(physical.scale_mm_per_px > 0) ||
            !std::isfinite(physical.scale_mm_per_px) || !std::isfinite(physical.physical_diameter_mm) ||
            !std::isfinite(physical.physical_area_mm2) || !(physical.physical_diameter_mm > 0) ||
            !(physical.physical_area_mm2 > 0) || !std::isfinite(mask.circularity)) return {};
        return {physical.physical_diameter_mm, physical.physical_area_mm2,
                1.0 - std::clamp<double>(mask.circularity, 0, 1), true};
    }
    const int n = mask.contour_count;
    if (n < 3 || n > RT_MAX_CONTOUR_POINTS || width <= 0 || height <= 0) return {};
    // Invert radial distortion on each contour vertex, then project onto the nominal plane.
    double first_x = 0, first_y = 0, prev_x = 0, prev_y = 0, twice_area = 0, perimeter = 0;
    for (int i = 0; i <= n; ++i) {
        double x = first_x, y = first_y;
        if (i < n) {
            const auto point = project_mm({static_cast<double>(mask.contour_x[i]) * width,
                                           static_cast<double>(mask.contour_y[i]) * height}, camera);
            if (!point) return {};
            x = point->x;
            y = point->y;
        }
        if (i == 0) {
            first_x = x;
            first_y = y;
        } else {
            twice_area += prev_x * y - x * prev_y;
            perimeter += std::hypot(x - prev_x, y - prev_y);
        }
        prev_x = x;
        prev_y = y;
    }
    const double area = 0.5 * std::abs(twice_area);
    if (!(area > 0 && perimeter > 0) || !std::isfinite(area) || !std::isfinite(perimeter)) return {};
    const double circularity = 4 * std::numbers::pi * area / (perimeter * perimeter);
    return {2 * std::sqrt(area / std::numbers::pi), area, 1 - std::clamp(circularity, 0.0, 1.0), true};
}

std::vector<std::uint8_t> encode_dicom_sr(const ClinicalReport& report) {
    if (report.frame_index < 0) throw std::invalid_argument("DICOM SR requires a frame");
    const auto instance = unique_uid();
    const auto study = unique_uid();
    const auto series = unique_uid();

    Bytes out(128, 0);
    out.insert(out.end(), {'D', 'I', 'C', 'M'});
    Bytes meta;
    text(meta, 0x0002, 0x0001, "OB", std::string("\0\1", 2));
    text(meta, 0x0002, 0x0002, "UI", kSrClass);
    text(meta, 0x0002, 0x0003, "UI", instance);
    text(meta, 0x0002, 0x0010, "UI", kExplicitLe);
    text(meta, 0x0002, 0x0012, "UI", kImplementationUid);
    text(meta, 0x0002, 0x0013, "SH", "RT_RESEARCH_P32");
    header(out, 0x0002, 0x0000, "UL", 4);
    u32(out, static_cast<std::uint32_t>(meta.size()));
    out.insert(out.end(), meta.begin(), meta.end());

    const auto now = std::time(nullptr);
    std::tm utc{};
#ifdef _WIN32
    if (gmtime_s(&utc, &now) != 0) throw std::runtime_error("invalid UTC clock");
#else
    if (!gmtime_r(&now, &utc)) throw std::runtime_error("invalid UTC clock");
#endif
    char date[9]{}, time[7]{};
    std::strftime(date, sizeof(date), "%Y%m%d", &utc);
    std::strftime(time, sizeof(time), "%H%M%S", &utc);
    text(out, 0x0008, 0x0005, "CS", "ISO_IR 192");
    text(out, 0x0008, 0x0016, "UI", kSrClass);
    text(out, 0x0008, 0x0018, "UI", instance);
    text(out, 0x0008, 0x0020, "DA", date);
    text(out, 0x0008, 0x0023, "DA", date);
    text(out, 0x0008, 0x0030, "TM", time);
    text(out, 0x0008, 0x0033, "TM", time);
    text(out, 0x0008, 0x0050, "SH", "");
    text(out, 0x0008, 0x0060, "CS", "SR");
    text(out, 0x0008, 0x0070, "LO", "Endoscope RT Research");
    text(out, 0x0008, 0x0090, "PN", "");
    text(out, 0x0008, 0x0201, "SH", "+0000");
    text(out, 0x0008, 0x1030, "LO", "Research lesion measurement report");
    append(out, sequence(0x0008, 0x1111, {}));
    text(out, 0x0010, 0x0010, "PN", "ANONYMOUS");
    text(out, 0x0010, 0x0020, "LO", "RESEARCH");
    text(out, 0x0010, 0x0030, "DA", "");
    text(out, 0x0010, 0x0040, "CS", "");
    text(out, 0x0020, 0x000d, "UI", study);
    text(out, 0x0020, 0x000e, "UI", series);
    text(out, 0x0020, 0x0010, "SH", "RESEARCH");
    text(out, 0x0020, 0x0011, "IS", "1");
    text(out, 0x0020, 0x0013, "IS", "1");
    append(out, content({"126000", "DCM", "Imaging Measurement Report"}, "CONTAINER", ""));
    append(out, sequence(0x0040, 0xa372, {}));
    text(out, 0x0040, 0xa491, "CS", "PARTIAL");
    text(out, 0x0040, 0xa493, "CS", "UNVERIFIED");
    text(out, 0x0040, 0xa496, "CS", "PRELIMINARY");
    append(out, template_id("1500"));

    std::vector<Bytes> children{
        coded_context({"121049", "DCM", "Language of Content Item and Descendants"},
                      {"en", "RFC5646", "English"}, "HAS CONCEPT MOD"),
        coded_context({"121005", "DCM", "Observer Type"}, {"121007", "DCM", "Device"}, "HAS OBS CONTEXT"),
        context({"121012", "DCM", "Device Observer UID"}, kImplementationUid, true),
        coded_context({"121058", "DCM", "Procedure reported"},
                      {"ENDOSCOPY", "99RT", "Research endoscopy"}, "HAS CONCEPT MOD")};
    if (report.boundary || report.specular || report.lumen || report.instrument || !report.timeline.empty() || report.optics.enabled || report.events || report.morphology.calibrated || report.vessels.valid()) {
        auto imaging = content({"126010", "DCM", "Imaging Measurements"}, "CONTAINER");
        auto group = content({"125007", "DCM", "Measurement Group"}, "CONTAINER");
        append(group, template_id("1501"));
        std::vector<Bytes> values{
            context({"112039", "DCM", "Tracking Identifier"}, "Frame " + std::to_string(report.frame_index)),
            context({"112040", "DCM", "Tracking Unique Identifier"}, unique_uid(), true)};
        for (const auto& m : measurements(report)) {
            if (m.present || m.qualify_absence) values.push_back(numeric_content(m));
        }
        append(group, sequence(0x0040, 0xa730, values));
        append(imaging, sequence(0x0040, 0xa730, {item(group)}));
        children.push_back(item(imaging));
    }
    auto evaluation = content({"C0034375", "UMLS", "Qualitative Evaluations"}, "CONTAINER");
    auto note = content({"121106", "DCM", "Comment"}, "TEXT");
    text(note, 0x0040, 0xa160, "UT", conclusion(report));
    std::vector<Bytes> notes{item(note)};
    if (report.multi) {
        const auto& s = *report.multi;
        auto metadata = [&](Concept name, std::string_view value) {
            auto entry = content(name, "TEXT");
            text(entry, 0x0040, 0xa160, "UT", value);
            notes.push_back(item(entry));
        };
        metadata({"SAFE-FIRST", "99RT", "Safety-first association"}, s.safety_first_active ? "on" : "off");
        metadata({"LESION-COUNT", "99RT", "Active lesion count"}, std::to_string(s.active_lesion_count));
        metadata({"LESION-RESCUE", "99RT", "Cumulative rescued target-frames"}, std::to_string(s.small_lesion_rescued_count));
    }
    for (const auto& t : report.timeline) {
        auto phase = content({"PHASE-START", "99RT", "Workflow phase start (source time)"}, "TEXT");
        const std::string value = std::string(phase_name(t.phase)) + " frame=" + std::to_string(t.frame_index)
                                + " pts_us=" + std::to_string(t.pts_us);
        text(phase, 0x0040, 0xa160, "UT", value);
        notes.push_back(item(phase));
    }
    append(evaluation, sequence(0x0040, 0xa730, notes));
    children.push_back(item(evaluation));
    append(out, sequence(0x0040, 0xa730, children));
    return out;
}

std::string encode_fhir_bundle(const ClinicalReport& report) {
    if (report.frame_index < 0) throw std::invalid_argument("FHIR export requires a frame");
    const auto patient = "urn:oid:" + unique_uid();
    const auto subject = R"("subject":{"reference":")" + patient + R"("})";
    std::string references, observations;
    for (const auto& m : measurements(report)) {
        const auto url = "urn:oid:" + unique_uid();
        if (!references.empty()) references += ',';
        references += R"({"reference":")" + url + R"("})";
        observations += R"(,{"fullUrl":")" + url + R"(","resource":{"resourceType":"Observation","id":")";
        observations += m.id;
        observations += R"(","status":"preliminary","code":{"coding":[{"system":")";
        observations += m.name.scheme == "SCT" ? "http://snomed.info/sct" : "urn:oid:2.25.302199375853876581044428656319861219044";
        observations += R"(","code":")";
        observations += m.name.code;
        observations += R"(","display":")";
        observations += m.name.meaning;
        observations += R"("}]},)" + subject;
        if (m.present) {
            observations += R"(,"valueQuantity":{"value":)" + decimal(m.value) + R"(,"unit":")";
            observations += m.unit;
            observations += R"(","system":"http://unitsofmeasure.org","code":")";
            observations += m.unit;
            observations += R"("})";
        } else {
            observations += R"(,"dataAbsentReason":{"coding":[{"system":"http://terminology.hl7.org/CodeSystem/data-absent-reason","code":"unknown"}]})";
        }
        observations += "}}";
    }
    std::string result = R"({"resourceType":"Bundle","type":"collection","entry":[{"fullUrl":"urn:oid:)";
    result += unique_uid() + R"(","resource":{"resourceType":"DiagnosticReport","id":"diagnostic-report","status":"preliminary",)";
    result += R"("code":{"text":"Endoscopy research measurements"},)" + subject;
    result += R"(,"result":[)" + references + R"(],"conclusion":")" + conclusion(report) + R"(","extension":[)";
    result += R"({"url":"urn:rt:clinical-interlock-active","valueBoolean":)";
    result += report.clinical_interlock_active ? "true" : "false";
    result += R"(},{"url":"urn:rt:audit-chain-length","valueUnsignedInt":)" + std::to_string(report.audit_chain_length);
    result += R"(},{"url":"urn:rt:frame-index","valueInteger":)" + std::to_string(report.frame_index) + "}";
    if (report.multi) {
        const auto& s = *report.multi;
        result += R"(,{"url":"urn:rt:safety-first-active","valueBoolean":)";
        result += s.safety_first_active ? "true}" : "false}";
        result += R"(,{"url":"urn:rt:active-lesion-count","valueUnsignedInt":)" + std::to_string(s.active_lesion_count) + "}";
        result += R"(,{"url":"urn:rt:small-lesion-rescued-count","valueDecimal":)" +
                  std::to_string(s.small_lesion_rescued_count) + "}";
    }
    for (const auto& t : report.timeline) {
        result += R"(,{"url":"urn:rt:workflow-phase-start","extension":[{"url":"phase","valueCode":")";
        result += phase_name(t.phase);
        result += R"("},{"url":"frame-index","valueInteger":)" + std::to_string(t.frame_index);
        result += R"(},{"url":"pts-us","valueDecimal":)" + std::to_string(t.pts_us) + "}]}";
    }
    result += "]}}";
    result += observations + R"(,{"fullUrl":")" + patient + R"(","resource":{"resourceType":"Patient","id":"RESEARCH"}}]})";
    return result;
}

}  // namespace rt
