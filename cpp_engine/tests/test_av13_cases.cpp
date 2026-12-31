#include "case_session_store.hpp"
#include "clip_sei_json.hpp"
#include "event_clip_recorder.hpp"
#include "flight_recorder.hpp"
#include "rt_c_api.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
namespace fs = std::filesystem;

void require_case(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct TempCases {
    fs::path root = fs::temp_directory_path() /
        ("rt_av13_cases_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    ~TempCases() { std::error_code ignored; fs::remove_all(root, ignored); }
};

std::string_view case_record(std::string_view json, const std::string& id) {
    const auto root = rt::clip_detail::json_value(json);
    require_case(json.empty(), "trailing case JSON");
    auto cases = rt::clip_detail::json_member(root, "cases");
    require_case(cases.starts_with('[') && cases.ends_with(']'), "missing case list");
    cases.remove_prefix(1);
    while (!cases.starts_with(']')) {
        const auto entry = rt::clip_detail::json_value(cases);
        if (rt::clip_detail::json_member(entry, "id") == "\"" + id + "\"") return entry;
        if (!cases.starts_with(',')) break;
        cases.remove_prefix(1);
    }
    throw std::runtime_error("missing case record");
}

void test_recovery(const fs::path& ledger) {
    const auto path = ledger.string();
    const std::string note = "view \"A\"\n\\\t\x01 \xe6\xa3\x80\xe6\x9f\xa5";
    std::string first, second, snapshot;
    {
        auto owner = rt::CaseSessionStore::open(path);
        rt::CaseSessionStore other((ledger.parent_path() / "." / ledger.filename()).string());
        first = owner->create(note);
        require_case(other.active_id() == first && first.size() == 18 && first.starts_with("CASE-"),
                     "second handle did not see the new case");
        second = other.create("follow-up");
        require_case(second != first && owner->active_id() == second, "case creation did not switch both handles");
        owner->add_clip(first, "clips\\a.mp4");
        other.add_dicom(first, "frames/a.dcm");
        other.add_dicom(first, "frames/a.dcm");
        owner->add_dicom(first, "frames/b.dcm");
        owner->update_quality(first, 42);
        other.update_quality(first, 92.5);
        require_case(owner->select(first), "cannot reactivate prior case");
        other.update_quality(second, 73);
        other.add_clip("", "unowned.mp4");
        snapshot = other.json();
        const auto a = case_record(snapshot, first);
        const auto b = case_record(snapshot, second);
        std::string decoded;
        using rt::clip_detail::json_member;
        require_case(rt::decode_case_string(json_member(a, "note"), decoded) && decoded == note,
                     "escaped note changed in case JSON");
        require_case(json_member(a, "clips") == R"(["clips\\a.mp4"])" &&
                     json_member(a, "dicoms") == R"(["frames/a.dcm","frames/b.dcm"])" &&
                     json_member(a, "keyframe_count") == "2" && json_member(a, "eqi_score") == "92.5",
                     "case assets or last quality score were recorded incorrectly");
        require_case(json_member(b, "clips") == "[]" && json_member(b, "eqi_score") == "73" &&
                     json_member(b, "keyframe_count") == "0", "delayed updates leaked into the active case");
    }
    rt::CaseSessionStore restarted(path);
    require_case(restarted.active_id() == first && restarted.json() == snapshot,
                 "catalog replay lost selection, note escapes, assets or quality");
}

void test_damaged_ledger(const fs::path& ledger) {
    const auto path = ledger.string();
    std::string first, damaged, third;
    {
        rt::CaseSessionStore store(path);
        first = store.create("before");
        damaged = store.create("corrupt-me");
        store.add_dicom(damaged, "orphan.dcm");
        third = store.create("after");
        store.select(first);
    }
    {
        std::fstream rows(ledger, std::ios::binary | std::ios::in | std::ios::out);
        std::string line;
        std::getline(rows, line);
        std::string_view input(line);
        const auto row = rt::clip_detail::json_value(input);
        const auto event = rt::clip_detail::json_member(row, "event");
        const auto crc = rt::flight_crc32(reinterpret_cast<const std::uint8_t*>(event.data()), event.size());
        require_case(!event.empty() && rt::clip_detail::json_member(row, "crc32") == std::to_string(crc),
                     "ledger event checksum is not IEEE CRC32");
        const auto start = rows.tellg();
        std::getline(rows, line);
        const auto offset = line.find("corrupt-me");
        require_case(offset != std::string::npos, "missing second create event");
        rows.seekp(start + static_cast<std::streamoff>(offset));
        rows.put('X'); // Still valid JSON; only the CRC can detect this edit.
    }
    fs::resize_file(ledger, fs::file_size(ledger) - 6); // Tear the last select, including its newline.
    std::string next;
    {
        rt::CaseSessionStore recovered(path);
        require_case(recovered.count() == 2 && recovered.active_id() == third && !recovered.select(damaged),
                     "corrupt create or torn selection survived replay");
        require_case(recovered.json().find("orphan.dcm") == std::string::npos, "orphan asset was reassigned");
        next = recovered.create("post-repair");
        require_case(recovered.select(first), "valid event before corruption was lost");
    }
    rt::CaseSessionStore restarted(path);
    require_case(restarted.count() == 3 && restarted.active_id() == first && restarted.select(next),
                 "first append after a torn line was swallowed");
}

void test_concurrent_handles(const std::string& path) {
    {
        rt::CaseSessionStore first(path), second(path);
        auto writer = std::async(std::launch::async, [&] { return first.create("a"); });
        const auto b = second.create("b");
        const auto a = writer.get();
        require_case(a != b && first.count() == 2 && second.select(a) && first.active_id() == a,
                     "simultaneous handles diverged or allocated duplicate IDs");
    }
    require_case(rt::CaseSessionStore(path).count() == 2, "concurrent writes did not survive replay");
}

void test_case_api(const std::string& path) {
    int32_t status = 0;
    const auto request = [&](const char* action, const char* value, int32_t expected) {
        const std::string json = rt_cases_json(path.c_str(), action, value, &status);
        require_case(status == expected, "case API returned incorrect status");
        return json;
    };
    std::string decoded;
    require_case(rt::decode_case_string(R"("\u68c0\ud840\udc00")", decoded) &&
                 decoded == "\xe6\xa3\x80\xf0\xa0\x80\x80" && !rt::decode_case_string(R"("\ud840")", decoded) &&
                 !rt::decode_case_string(R"("\u0000")", decoded), "invalid JSON Unicode processing");
    request("create", "\xc0\x80", 400);
    request("create", std::string(1025, 'a').c_str(), 400);
    request("select", "malformed", 400);
    request("select", "CASE-19700101-0000", 404);
    const auto empty = request("list", "", 200);
    require_case(rt::clip_detail::json_member(empty, "cases") == "[]", "invalid requests mutated the catalog");
    const auto created = request("create", "first", 200);
    std::string id;
    require_case(rt::decode_case_string(rt::clip_detail::json_member(created, "active_case_id"), id) && !id.empty(),
                 "case API did not activate the new case");
    request("create", "", 200);
    const auto selected = request("select", id.c_str(), 200);
    require_case(rt::clip_detail::json_member(selected, "active_case_id") == "\"" + id + "\"" &&
                 request("list", "", 200) == selected, "case API selection did not persist");
}

void test_clip_owner(const fs::path& root) {
    const auto ledger = (root / "owners.jsonl").string();
    rt::CaseSessionStore store(ledger);
    const auto first = store.create("before trigger");
    rt::EventClipRecorderConfig config;
    config.directory = (root / "clips").string();
    config.width = 64;
    config.height = 48;
    config.fps = 5;
    config.audio_enabled = false;
    int callbacks = 0;
    config.on_saved = [&](const std::string& id, const std::string& file) {
        ++callbacks;
        require_case(id == first && fs::path(file).extension() == ".mp4" && fs::file_size(file) > 0,
                     "callback ran before final rename or lost trigger owner");
        store.add_clip(id, file);
    };
    rt::H264StreamEncoder encoder;
    encoder.open(config.width, config.height, config.fps);
    const cv::Mat image(config.height, config.width, CV_8UC3, cv::Scalar(10, 20, 30));
    const auto initial = encoder.encode(image, 0);
    rt::EventClipRecorder recorder(config);
    recorder.append_video(initial);
    require_case(recorder.trigger(0, false, store.active_id()), "initial owned trigger rejected");
    const auto second = store.create("after trigger");
    recorder.append_video(encoder.encode(image, 200000));
    require_case(!recorder.trigger(200000, true, second) && recorder.trigger(200000, true, first),
                 "post-roll extension did not respect ownership");
    recorder.close();
    const auto json = store.json();
    require_case(recorder.stats().error.empty() && callbacks == 1 &&
                 rt::clip_detail::json_member(case_record(json, first), "clips").find(".mp4") != std::string_view::npos &&
                 rt::clip_detail::json_member(case_record(json, second), "clips") == "[]",
                 "finalized clip was not associated with the original case");
    config.directory = ledger; // A file cannot be a clip directory.
    rt::EventClipRecorder failing(config);
    failing.append_video(initial);
    require_case(failing.trigger(0, false, first), "writer failure fixture did not admit clip");
    failing.close();
    require_case(!failing.stats().error.empty() && callbacks == 1, "failed clip produced an asset callback");
}
}  // namespace

void test_av13_cases() {
    TempCases files;
    test_recovery(files.root / "catalog.jsonl");
    test_damaged_ledger(files.root / "damaged.jsonl");
    test_concurrent_handles((files.root / "concurrent.jsonl").string());
    test_case_api((files.root / "api.jsonl").string());
    test_clip_owner(files.root);
}
