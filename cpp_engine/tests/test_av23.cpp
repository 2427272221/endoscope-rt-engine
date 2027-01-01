#include "clinical_interop.hpp"

#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
}  // namespace

void test_av23_sha256() {
    using rt::AuditLedger;
    check(AuditLedger::sha256_hex("") ==
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "empty input");
    check(AuditLedger::sha256_hex("abc") ==
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "abc vector");
    check(AuditLedger::sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", "two-block padding");
    check(AuditLedger::sha256_hex(std::string(1000000, 'a')) ==
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0", "million a");
}

void test_av23_audit() {
    rt::AuditLedger ledger;
    ledger.append("one", "a", 1);
    ledger.append("two", "b", 2);
    ledger.append("three", "c", 3);
    const auto original = ledger.snapshot();
    check(ledger.verify() && ledger.size() == 3 && original[0].prev_hash == std::string(64, '0') &&
        original[1].prev_hash == original[0].entry_hash, "audit links");
    for (int field = 0; field < 7; ++field) {
        auto copy = original;
        switch (field) {
        case 0: ++copy[1].timestamp_us; break;
        case 1: copy[1].event_type += 'x'; break;
        case 2: copy[1].payload_digest[0] ^= 1; break;
        case 3: copy[1].prev_hash[0] ^= 1; break;
        case 4: copy[2].entry_hash[0] ^= 1; break;
        case 5: copy.erase(copy.begin() + 1); break;
        default: std::swap(copy[0], copy[1]); break;
        }
        check(!rt::AuditLedger::verify_entries(copy), "modified snapshot passed verification");
    }
    check(ledger.verify_json().find(original.back().entry_hash) != std::string::npos, "head changed");
}

void test_av23_camera() {
    rt::CameraIntrinsics camera{100, 100, 50, 50, 0, 0, 20};
    RtRefinement mask{};
    mask.contour_count = 4;
    for (int i = 0; i < 4; ++i) {
        mask.contour_x[i] = i == 0 || i == 3 ? 0.25f : 0.75f;
        mask.contour_y[i] = i < 2 ? 0.25f : 0.75f;
    }
    const auto measure = [&] { return rt::quantify_morphology({}, mask, 100, 100, camera); };
    const auto square = measure();
    check(square.calibrated && std::abs(square.lesion_area_mm2 - 100) < 1e-9 &&
        std::abs(square.lesion_diameter_mm - 20 / std::sqrt(std::numbers::pi)) < 1e-9 &&
        std::abs(square.lesion_irregularity_index - (1 - std::numbers::pi / 4)) < 1e-9, "square projection");
    camera.nominal_working_distance_mm *= 2;
    const auto scaled = measure();
    check(std::abs(scaled.lesion_area_mm2 - 400) < 1e-9 &&
        std::abs(scaled.lesion_diameter_mm - 2 * square.lesion_diameter_mm) < 1e-9 &&
        scaled.lesion_irregularity_index == square.lesion_irregularity_index, "distance scaling");
    // 用已知的正向畸变生成观测顶点，再核对反投影面积。
    camera.k1 = 0.4;
    camera.k2 = 0.2;
    const float factor = 1.0f + 0.125f * (0.4f + 0.125f * 0.2f);
    for (int i = 0; i < 4; ++i) {
        mask.contour_x[i] = 0.5f + (mask.contour_x[i] - 0.5f) * factor;
        mask.contour_y[i] = 0.5f + (mask.contour_y[i] - 0.5f) * factor;
    }
    check(std::abs(measure().lesion_area_mm2 - 400) < 0.001, "radial inverse");
    camera.k1 = -10;
    check(!measure().calibrated, "non-invertible distortion");
    mask.contour_count = 2;
    camera.k1 = 0;
    check(!measure().calibrated && !rt::quantify_morphology({}, mask, 100, 100, {}).calibrated, "missing scale");
    RtPhysicalSize size{};
    size.scale_calibrated = 1;
    size.scale_mm_per_px = 0.25f;
    size.physical_diameter_mm = 2;
    size.physical_area_mm2 = 3;
    mask.circularity = 0.75f;
    const auto fallback = rt::quantify_morphology(size, mask, 100, 100, {});
    check(fallback.calibrated && fallback.lesion_irregularity_index == 0.25 &&
        fallback.lesion_area_mm2 == 3 && fallback.lesion_diameter_mm == 2, "forceps fallback");
}

void test_av23_interlock() {
    rt::AuditLedger audit;
    rt::ClinicalInterlock lock;
    const auto step = [&](bool bypass, double ms, float scale) {
        return lock.observe(bypass, ms, 100, scale, audit);
    };
    check(!step(false, 100, 1) && step(false, 101, 1) && step(false, 102, 1) && audit.size() == 1,
        "latency threshold / duplicate");
    check(!step(false, 0, 1) && step(true, 0, 1) && !step(false, 0, 1), "bypass recovery");
    check(!step(false, 0, 0.5f) && !step(false, 0, 0.5f) && !step(false, 0, 1) &&
        !step(false, 0, 0.625f) && !step(false, 0, 0.625f) && step(false, 0, 0.625f), "artifact hysteresis");
    check(!step(false, 0, 1) && step(false, std::numeric_limits<double>::quiet_NaN(), 1) &&
        audit.size() == 7 && audit.verify(), "invalid latency");
}
