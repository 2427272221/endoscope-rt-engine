#include "case_session_store.hpp"
#include "clip_sei_json.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace rt {
namespace {
namespace fs = std::filesystem;
constexpr std::string_view hex_digits = "0123456789ABCDEF";
constexpr std::size_t max_note_bytes = 1024;
constexpr std::size_t max_path_bytes = 4 * 32768;

bool valid_utf8(std::string_view text) {
    for (std::size_t i = 0; i < text.size();) {
        const auto first = static_cast<unsigned char>(text[i++]);
        if (!first) return false;
        if (first < 0x80) continue;
        if (first < 0xc2 || first > 0xf4) return false;
        const unsigned extra = first < 0xe0 ? 1u : first < 0xf0 ? 2u : 3u;
        if (text.size() - i < extra) return false;
        const auto second = static_cast<unsigned char>(text[i]);
        if ((first == 0xe0 && second < 0xa0) || (first == 0xed && second >= 0xa0) ||
            (first == 0xf0 && second < 0x90) || (first == 0xf4 && second >= 0x90)) return false;
        for (unsigned n = 0; n < extra; ++n) {
            if ((static_cast<unsigned char>(text[i++]) & 0xc0) != 0x80) return false;
        }
    }
    return true;
}

bool read_hex(std::string_view& text, unsigned& code) {
    if (text.size() < 4) return false;
    const auto end = text.data() + 4;
    const auto parsed = std::from_chars(text.data(), end, code, 16);
    if (parsed.ec != std::errc{} || parsed.ptr != end) return false;
    text.remove_prefix(4);
    return true;
}

bool append_unicode(std::string_view& text, std::string& out) {
    unsigned code = 0;
    if (!read_hex(text, code) || !code) return false;
    if (code >= 0xd800 && code <= 0xdfff) {
        if (code > 0xdbff || !text.starts_with("\\u")) return false;
        text.remove_prefix(2);
        unsigned low = 0;
        if (!read_hex(text, low) || low < 0xdc00 || low > 0xdfff) return false;
        code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
    }
    if (code < 0x80) {
        out += static_cast<char>(code);
        return true;
    }
    if (code < 0x800) out += static_cast<char>(0xc0 | (code >> 6));
    else {
        if (code < 0x10000) out += static_cast<char>(0xe0 | (code >> 12));
        else {
            out += static_cast<char>(0xf0 | (code >> 18));
            out += static_cast<char>(0x80 | ((code >> 12) & 63));
        }
        out += static_cast<char>(0x80 | ((code >> 6) & 63));
    }
    out += static_cast<char>(0x80 | (code & 63));
    return true;
}

void append_quoted(std::string& output, std::string_view value) {
    output += '"';
    for (const char c : value) {
        switch (c) {
        case '"': output += "\\\""; break;
        case '\\': output += "\\\\"; break;
        case '\n': output += "\\n"; break;
        case '\r': output += "\\r"; break;
        case '\t': output += "\\t"; break;
        default:
            const auto byte = static_cast<unsigned char>(c);
            if (byte < 32) {
                output += "\\u00";
                output += hex_digits[byte >> 4];
                output += hex_digits[byte & 15];
            } else output += c;
        }
    }
    output += '"';
}

void append_paths(std::string& output, const std::vector<std::string>& paths) {
    output += '[';
    for (std::size_t i = 0; i < paths.size(); ++i) {
        if (i != 0) output += ',';
        append_quoted(output, paths[i]);
    }
    output += ']';
}

std::uint32_t crc32(std::string_view bytes) {
    std::uint32_t crc = 0xffffffffu;
    for (const char byte : bytes) {
        crc ^= static_cast<unsigned char>(byte);
        for (int bit = 0; bit < 8; ++bit) crc = (crc >> 1) ^ ((crc & 1u) ? 0xedb88320u : 0u);
    }
    return ~crc;
}

bool valid_id(std::string_view id) {
    return id.size() == 18 && id.starts_with("CASE-") && id[13] == '-' &&
        id.substr(5, 8).find_first_not_of("0123456789") == std::string_view::npos &&
        id.substr(14).find_first_not_of(hex_digits) == std::string_view::npos;
}

std::string date_prefix() {
    using namespace std::chrono;
    const year_month_day today{floor<days>(system_clock::now())};
    const auto year_number = static_cast<unsigned>(static_cast<int>(today.year()));
    const auto stamp = year_number * 10000u + static_cast<unsigned>(today.month()) * 100u + static_cast<unsigned>(today.day());
    return "CASE-" + std::to_string(stamp) + "-";
}

std::string quality_text(double score) {
    if (!std::isfinite(score) || score < 0 || score > 100) throw std::invalid_argument("invalid EQI");
    char buffer[32];
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer), score);
    return std::string(buffer, result.ptr);
}

fs::path ledger_path(const std::string& path) {
    if (!valid_utf8(path)) throw std::invalid_argument("invalid case catalog path");
    const fs::path file = path.empty() ? fs::path("data/cases_catalog.jsonl") :
        fs::path(std::u8string(path.begin(), path.end()));
    return fs::weakly_canonical(fs::absolute(file));
}
}  // namespace

bool decode_case_string(std::string_view quoted, std::string& value) {
    if (quoted.size() < 2 || quoted.front() != '"' || quoted.back() != '"') return false;
    quoted.remove_prefix(1);
    quoted.remove_suffix(1);
    value.clear();
    value.reserve(quoted.size());
    while (!quoted.empty()) {
        const char c = quoted.front();
        quoted.remove_prefix(1);
        if (static_cast<unsigned char>(c) < 32 || c == '"') return false;
        if (c != '\\') {
            value += c;
            continue;
        }
        if (quoted.empty()) return false;
        const char escape = quoted.front();
        quoted.remove_prefix(1);
        switch (escape) {
        case '"': case '\\': case '/': value += escape; break;
        case 'b': value += '\b'; break;
        case 'f': value += '\f'; break;
        case 'n': value += '\n'; break;
        case 'r': value += '\r'; break;
        case 't': value += '\t'; break;
        case 'u': if (!append_unicode(quoted, value)) return false; break;
        default: return false;
        }
    }
    return valid_utf8(value);
}

struct CaseSessionStore::State {
    struct Entry {
        std::string note;
        std::vector<std::string> clips;
        std::vector<std::string> dicoms;
        std::string eqi = "0";
    };
    fs::path path;
    std::mutex mutex;
    std::map<std::string, Entry> cases;
    std::string active;
    bool needs_separator = false;

    explicit State(const fs::path& file) : path(file) {
        if (!fs::exists(path)) return;
        std::ifstream input(path, std::ios::binary);
        if (!input) throw std::runtime_error("cannot open case catalog");
        std::string line;
        while (std::getline(input, line)) {
            needs_separator = input.eof();
            if (!line.empty() && line.back() == '\r') line.pop_back();
            replay(line);
        }
        if (input.bad() || !input.eof()) throw std::runtime_error("cannot read case catalog");
    }

    // The checksum covers the exact UTF-8 JSON event bytes, independent of line endings.
    void replay(std::string_view line) {
        constexpr std::string_view prefix = "{\"crc32\":";
        constexpr std::string_view marker = ",\"event\":";
        if (!line.starts_with(prefix) || !line.ends_with('}')) return;
        line.remove_prefix(prefix.size());
        line.remove_suffix(1);
        std::uint32_t saved = 0;
        const auto parsed = std::from_chars(line.data(), line.data() + line.size(), saved);
        if (parsed.ec != std::errc{} || (line.front() == '0' && parsed.ptr != line.data() + 1)) return;
        line.remove_prefix(static_cast<std::size_t>(parsed.ptr - line.data()));
        if (!line.starts_with(marker)) return;
        line.remove_prefix(marker.size());
        if (crc32(line) != saved) return;
        try {
            const auto event = clip_detail::json_value(line);
            if (!line.empty()) return;
            std::string id, operation, value;
            if (!decode_case_string(clip_detail::json_member(event, "id"), id) || !valid_id(id) ||
                !decode_case_string(clip_detail::json_member(event, "op"), operation)) return;
            const auto raw = clip_detail::json_member(event, "value");
            if (operation == "eqi") {
                if (raw.empty()) return;
                double score = 0;
                const auto number = std::from_chars(raw.data(), raw.data() + raw.size(), score);
                if (number.ec != std::errc{} || number.ptr != raw.data() + raw.size()) return;
                value = quality_text(score);
            } else if (!decode_case_string(raw, value)) return;
            apply(operation, id, std::move(value), false);
        } catch (const std::invalid_argument&) {
            // Malformed JSON or an invalid score invalidates only this record.
        }
    }

    void append(std::string_view operation, const std::string& id, const std::string& value) {
        std::string event = "{\"op\":\"";
        event += operation;
        event += "\",\"id\":\"" + id + "\",\"value\":";
        if (operation == "eqi") event += value;
        else append_quoted(event, value);
        event += '}';
        fs::create_directories(path.parent_path());
        std::ofstream output(path, std::ios::binary | std::ios::app);
        if (!output) throw std::runtime_error("cannot open case catalog for append");
        if (needs_separator) output.put('\n');
        output << "{\"crc32\":" << std::to_string(crc32(event)) << ",\"event\":" << event << "}\n";
        output.close();
        needs_separator = !output;
        if (!output) throw std::runtime_error("cannot append case catalog");
    }

    // Replay and live writes use the same transitions. Publish mutations only
    // after the complete line has been written and the stream closed.
    bool apply(std::string_view operation, const std::string& id, std::string value, bool persist) {
        const auto found = cases.find(id);
        if (operation == "create") {
            if (found != cases.end() || value.size() > max_note_bytes) return false;
            if (persist) append(operation, id, value);
            cases[id].note = std::move(value);
            active = id;
            return true;
        }
        if (found == cases.end()) return false;
        auto& entry = found->second;
        if (operation == "select") {
            if (!value.empty()) return false;
            if (active == id) return true;
            if (persist) append(operation, id, value);
            active = id;
        } else if (operation == "eqi") {
            if (entry.eqi == value) return true;
            if (persist) append(operation, id, value);
            entry.eqi = std::move(value);
        } else if (operation == "clip" || operation == "dicom") {
            if (value.empty() || value.size() > max_path_bytes) return false;
            auto& paths = operation == "clip" ? entry.clips : entry.dicoms;
            if (std::find(paths.begin(), paths.end(), value) != paths.end()) return true;
            if (persist) append(operation, id, value);
            paths.push_back(std::move(value));
        } else return false;
        return true;
    }

    void asset(std::string_view operation, const std::string& id, const std::string& file) {
        if (id.empty()) return;
        if (file.empty() || file.size() > max_path_bytes || !valid_utf8(file)) throw std::invalid_argument("invalid case asset");
        std::lock_guard lock(mutex);
        if (!apply(operation, id, file, true)) throw std::invalid_argument("unknown case ID");
    }
};

CaseSessionStore::CaseSessionStore(const std::string& path) {
    static std::mutex registry_mutex;
    static std::map<fs::path, std::weak_ptr<State>> registry;
    const auto file = ledger_path(path);
    std::lock_guard lock(registry_mutex);
    std::erase_if(registry, [](const auto& item) { return item.second.expired(); });
    auto& slot = registry[file];
    state_ = slot.lock();
    if (!state_) slot = state_ = std::make_shared<State>(file);
}

std::shared_ptr<CaseSessionStore> CaseSessionStore::open(const std::string& path) {
    return std::make_shared<CaseSessionStore>(path);
}

std::string CaseSessionStore::create(const std::string& note) {
    if (note.size() > max_note_bytes || !valid_utf8(note)) throw std::invalid_argument("invalid case note");
    std::string id = date_prefix() + "0000";
    std::lock_guard lock(state_->mutex);
    for (std::size_t i = 1; i <= 65536; ++i) {
        auto suffix = state_->cases.size() + i;
        for (std::size_t j = 0; j < 4; ++j, suffix >>= 4) id[id.size() - 1 - j] = hex_digits[suffix & 15];
        if (!state_->cases.contains(id) && state_->apply("create", id, note, true)) return id;
    }
    throw std::runtime_error("daily case ID space exhausted");
}

bool CaseSessionStore::select(const std::string& id) {
    if (!valid_id(id)) throw std::invalid_argument("invalid case ID");
    std::lock_guard lock(state_->mutex);
    return state_->apply("select", id, {}, true);
}

std::string CaseSessionStore::active_id() const {
    std::lock_guard lock(state_->mutex);
    return state_->active;
}

std::size_t CaseSessionStore::count() const {
    std::lock_guard lock(state_->mutex);
    return state_->cases.size();
}

void CaseSessionStore::add_clip(const std::string& id, const std::string& path) {
    state_->asset("clip", id, path);
}

void CaseSessionStore::add_dicom(const std::string& id, const std::string& path) {
    state_->asset("dicom", id, path);
}

void CaseSessionStore::update_quality(const std::string& id, double score) {
    if (id.empty()) return;
    std::lock_guard lock(state_->mutex);
    if (!state_->apply("eqi", id, quality_text(score), true)) throw std::invalid_argument("unknown case ID");
}

std::string CaseSessionStore::json() const {
    std::lock_guard lock(state_->mutex);
    std::string result = "{\"active_case_id\":\"" + state_->active + "\",\"cases\":[";
    bool first = true;
    for (const auto& [id, entry] : state_->cases) {
        if (!first) result += ',';
        first = false;
        result += "{\"id\":\"" + id + "\",\"note\":";
        append_quoted(result, entry.note);
        result += ",\"clips\":";
        append_paths(result, entry.clips);
        result += ",\"dicoms\":";
        append_paths(result, entry.dicoms);
        result += ",\"eqi_score\":" + entry.eqi + ",\"keyframe_count\":" + std::to_string(entry.dicoms.size()) + "}";
    }
    result += "]}";
    return result;
}

}  // namespace rt
