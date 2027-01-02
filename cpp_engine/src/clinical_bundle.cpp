#include "clinical_bundle.hpp"
#include "flight_recorder.hpp"

#include <array>
#include <format>
#include <stdexcept>

namespace rt {
namespace {

struct Member {
    std::string_view name, data;
    std::uint32_t crc = 0, offset = 0;
};

// ZIP32, stored, known lengths. All member names are fixed ASCII.
std::vector<std::uint8_t> zip(std::array<Member, 5> files) {
    std::uint64_t size = 22;
    for (const auto& f : files) size += 76 + 2 * f.name.size() + f.data.size();
    if (size > UINT32_MAX) throw std::length_error("bundle exceeds ZIP32");
    std::vector<std::uint8_t> out;
    out.reserve(static_cast<std::size_t>(size));
    auto u16 = [&](std::uint32_t n) {
        out.push_back(static_cast<std::uint8_t>(n));
        out.push_back(static_cast<std::uint8_t>(n >> 8));
    };
    auto u32 = [&](std::uint32_t n) { u16(n); u16(n >> 16); };
    auto bytes = [&](std::string_view s) {
        const auto* data = reinterpret_cast<const std::uint8_t*>(s.data());
        out.insert(out.end(), data, data + s.size());
    };
    auto header = [&](const Member& f) {
        u16(20); u16(0); u16(0); u16(0); u16(33); // DOS date 1980-01-01
        u32(f.crc);
        u32(static_cast<std::uint32_t>(f.data.size()));
        u32(static_cast<std::uint32_t>(f.data.size()));
        u16(static_cast<std::uint32_t>(f.name.size())); u16(0);
    };
    for (auto& f : files) {
        f.offset = static_cast<std::uint32_t>(out.size());
        f.crc = flight_crc32(reinterpret_cast<const std::uint8_t*>(f.data.data()), f.data.size());
        u32(0x04034b50); header(f);
        bytes(f.name); bytes(f.data);
    }
    const auto central = static_cast<std::uint32_t>(out.size());
    for (const auto& f : files) {
        u32(0x02014b50); u16(20); header(f);
        u16(0); u16(0); u16(0); u32(0); u32(f.offset);
        bytes(f.name);
    }
    const auto length = static_cast<std::uint32_t>(out.size()) - central;
    const auto count = static_cast<std::uint32_t>(files.size());
    u32(0x06054b50); u16(0); u16(0); u16(count); u16(count);
    u32(length); u32(central); u16(0);
    return out;
}

std::string summary(const ClinicalReport& r, const PhotoSnapshot& photos, const OdometryStats& o) {
    std::string html = R"(<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline'">
<title>Clinical Summary · P41</title><style>
body{background:#08111d;color:#dce8f5;font:16px/1.7 system-ui;margin:6vh auto;max-width:50rem;padding:0 5vw}
small,summary{color:#70e2d6}summary{cursor:pointer;font-weight:600}details{border-top:1px solid #294059;padding:1rem 0}
b{font-variant-numeric:tabular-nums}h1{line-height:1.2}li{margin:.4rem 0}</style>
<main><small>RESEARCH / P41</small><h1>Clinical Summary</h1>)";
    html += std::format("<p>帧 {} · PTS {} µs · {} × {}</p>", r.frame_index, r.pts_us, r.frame_width, r.frame_height);
    html += std::format("<details open><summary>探头轨迹</summary><p>光度增益 <b>{:.4f}</b> · 径向偏心距 "
                        "<b>{:.3f} mm</b> · 阻尼 {} 次</p><p>横向坐标 ({:.3f}, {:.3f}) mm</p>"
                        "<small>名义管腔几何约束代理，未经真实电磁或光学空间定位仪标定。</small></details>",
                        o.odom_lcc_gain, o.odom_radial_offset_mm, o.odom_damped_steps, o.x_mm, o.y_mm);
    if (r.multi) {
        const auto& s = *r.multi;
        html += std::format("<details open><summary>多病灶追踪</summary><p>安全优先 {} · 活跃病灶 {} · "
                            "累计挽救 {} 目标帧 · 平均 IoU {:.3f}</p></details>",
                            s.safety_first_active ? "开" : "关", s.active_lesion_count,
                            s.small_lesion_rescued_count, s.mean_iou);
    }
    html += "<details open><summary>当前帧测量</summary><p>等效直径 ";
    html += r.morphology.calibrated ? std::format("{:.2f} mm", r.morphology.lesion_diameter_mm) : "缺测";
    if (r.boundary && r.boundary->contour_uncertainty_mm > 0)
        html += std::format(" · 误差半宽 {:.2f} mm", r.boundary->contour_uncertainty_mm);
    html += "</p><small>尺寸为研究代理，不能据此判断病理风险。</small></details>";
    html += std::format("<details><summary>自动留图 · {} 帧</summary><ol>", photos.photos.size());
    for (const auto& photo : photos.photos)
        html += std::format("<li>帧 {} · {} µs · 质量 {:.3f}</li>", photo.source.frame_index,
                            photo.source.pts_us, photo.quality_score);
    html += std::format("</ol></details><details><summary>归档校验</summary><p>导出前的 SHA-256 链已校验，"
                        "共 {} 条。成员摘要见 audit_chain.json。</p></details></main></html>", r.audit_chain_length);
    return html;
}

} // namespace

std::vector<std::uint8_t> encode_clinical_bundle(const ClinicalReport& report, const PhotoSnapshot& photos,
                                                const std::vector<AuditEntry>& audit, const OdometryStats& odom) {
    if (!AuditLedger::verify_entries(audit)) throw std::runtime_error("invalid audit snapshot");
    const auto dicom = encode_dicom_sr(report);
    const auto fhir = encode_fhir_bundle(report);
    const auto manifest = photos.json(report.workflow, report.timeline, false);
    const auto html = summary(report, photos, odom);
    std::array<Member, 5> files{{
        {"report_tid1500.dcm", {reinterpret_cast<const char*>(dicom.data()), dicom.size()}},
        {"fhir_bundle.json", fhir}, {"photodoc_manifest.json", manifest},
        {"clinical_summary.html", html}, {"audit_chain.json", {}}
    }};
    std::string json = std::format(R"({{"algorithm":"SHA-256","valid":true,"chain_length":{},"head_hash":"{}","entries":[)",
        audit.size(), audit.empty() ? std::string(64, '0') : audit.back().entry_hash);
    for (const auto& e : audit) {
        if (e.event_type.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") !=
            std::string::npos) throw std::runtime_error("invalid audit event type");
        if (&e != &audit.front()) json += ',';
        json += std::format(R"({{"timestamp_us":{},"event_type":"{}","payload_digest":"{}","prev_hash":"{}","entry_hash":"{}"}})",
                            e.timestamp_us, e.event_type, e.payload_digest, e.prev_hash, e.entry_hash);
    }
    json += R"(],"members":{)";
    for (const auto& f : files) {
        if (&f == &files.back()) break;
        if (&f != &files.front()) json += ',';
        json += std::format(R"("{}":"{}")", f.name, AuditLedger::sha256_hex(f.data));
    }
    json += "}}";
    files.back().data = json;
    return zip(files);
}

} // namespace rt
