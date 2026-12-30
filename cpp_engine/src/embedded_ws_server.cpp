#include "embedded_ws_server.hpp"

#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#include "rt_c_api.h"
#include "ffmpeg_media_io.hpp"
#include "av_sync_controller.hpp"
#include "runtime_health.hpp"
#include "runtime_config.hpp"
#include "native_fault_guard.hpp"
#include "h264_sei_codec.hpp"

extern "C" {
#include <libavformat/avformat.h>
}

#include <opencv2/videoio.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cctype>
#include <cmath>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>

namespace rt {
namespace {

constexpr std::string_view kWebSocketGuid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
constexpr std::size_t kMaxHttpRequest = 32 * 1024;
constexpr std::size_t kMaxWebSocketMessage = 16 * 1024 * 1024;

std::string trim(std::string value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

std::string lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

std::string json_escape(std::string_view value) {
    std::string result;
    result.reserve(value.size() + 8);
    for (const char c : value) {
        switch (c) {
            case '"': result += "\\\""; break;
            case '\\': result += "\\\\"; break;
            case '\n': result += "\\n"; break;
            case '\r': result += "\\r"; break;
            case '\t': result += "\\t"; break;
            default: result += c; break;
        }
    }
    return result;
}

std::string json_string(std::string_view json, std::string_view key,
                        std::string fallback = {}) {
    const std::string needle = "\"" + std::string(key) + "\"";
    const auto key_pos = json.find(needle);
    if (key_pos == std::string_view::npos) return fallback;
    const auto colon = json.find(':', key_pos + needle.size());
    if (colon == std::string_view::npos) return fallback;
    const auto quote = json.find_first_not_of(" \t\r\n", colon + 1);
    if (quote == std::string_view::npos || json[quote] != '"') return fallback;
    std::string result;
    bool escaped = false;
    for (std::size_t index = quote + 1; index < json.size(); ++index) {
        const char c = json[index];
        if (escaped) {
            switch (c) {
                case 'n': result += '\n'; break;
                case 'r': result += '\r'; break;
                case 't': result += '\t'; break;
                default: result += c; break;
            }
            escaped = false;
        } else if (c == '\\') {
            escaped = true;
        } else if (c == '"') {
            return result;
        } else {
            result += c;
        }
    }
    return fallback;
}

bool json_bool(std::string_view json, std::string_view key, bool fallback) {
    const auto at = json.find("\"" + std::string(key) + "\"");
    if (at == std::string_view::npos) return fallback;
    const auto colon = json.find(':', at + key.size() + 2);
    if (colon == std::string_view::npos) throw std::invalid_argument("missing boolean value");
    const auto start = json.find_first_not_of(" \t\r\n", colon + 1);
    if (start == std::string_view::npos) throw std::invalid_argument("missing boolean value");
    const auto end = json.find_first_of(",} \t\r\n", start);
    const auto value = json.substr(start, end == std::string_view::npos ? end : end - start);
    if (value == "true") return true;
    if (value == "false") return false;
    throw std::invalid_argument("muted must be a JSON boolean");
}

std::string content_type(const std::filesystem::path& path) {
    const std::string extension = lower(path.extension().string());
    if (extension == ".html") return "text/html; charset=utf-8";
    if (extension == ".css") return "text/css; charset=utf-8";
    if (extension == ".js") return "text/javascript; charset=utf-8";
    if (extension == ".json") return "application/json; charset=utf-8";
    if (extension == ".svg") return "image/svg+xml";
    if (extension == ".ico") return "image/x-icon";
    return "application/octet-stream";
}

bool send_all(SOCKET socket, const std::uint8_t* data, std::size_t size) {
    while (size != 0) {
        const int count = send(socket, reinterpret_cast<const char*>(data),
                               static_cast<int>(std::min<std::size_t>(size, INT_MAX)), 0);
        if (count == SOCKET_ERROR || count == 0) return false;
        data += count;
        size -= static_cast<std::size_t>(count);
    }
    return true;
}

bool send_text(SOCKET socket, std::string_view text) {
    const auto frame = encode_server_websocket_frame(
        0x1, reinterpret_cast<const std::uint8_t*>(text.data()), text.size());
    return send_all(socket, frame.data(), frame.size());
}

std::uint32_t rotate_left(std::uint32_t value, int count) {
    return (value << count) | (value >> (32 - count));
}

std::array<std::uint8_t, 20> sha1(std::string_view input) {
    std::vector<std::uint8_t> message(input.begin(), input.end());
    const std::uint64_t bit_length = static_cast<std::uint64_t>(message.size()) * 8;
    message.push_back(0x80);
    while ((message.size() % 64) != 56) message.push_back(0);
    for (int index = 7; index >= 0; --index) {
        message.push_back(static_cast<std::uint8_t>(bit_length >> (index * 8)));
    }

    std::uint32_t h0 = 0x67452301u;
    std::uint32_t h1 = 0xefcdab89u;
    std::uint32_t h2 = 0x98badcfeu;
    std::uint32_t h3 = 0x10325476u;
    std::uint32_t h4 = 0xc3d2e1f0u;
    for (std::size_t offset = 0; offset < message.size(); offset += 64) {
        std::array<std::uint32_t, 80> words{};
        for (int index = 0; index < 16; ++index) {
            const std::size_t base = offset + static_cast<std::size_t>(index) * 4;
            words[static_cast<std::size_t>(index)] =
                (static_cast<std::uint32_t>(message[base]) << 24) |
                (static_cast<std::uint32_t>(message[base + 1]) << 16) |
                (static_cast<std::uint32_t>(message[base + 2]) << 8) |
                static_cast<std::uint32_t>(message[base + 3]);
        }
        for (int index = 16; index < 80; ++index) {
            words[static_cast<std::size_t>(index)] = rotate_left(
                words[static_cast<std::size_t>(index - 3)] ^
                words[static_cast<std::size_t>(index - 8)] ^
                words[static_cast<std::size_t>(index - 14)] ^
                words[static_cast<std::size_t>(index - 16)], 1);
        }
        std::uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
        for (int index = 0; index < 80; ++index) {
            std::uint32_t function = 0;
            std::uint32_t constant = 0;
            if (index < 20) {
                function = (b & c) | ((~b) & d);
                constant = 0x5a827999u;
            } else if (index < 40) {
                function = b ^ c ^ d;
                constant = 0x6ed9eba1u;
            } else if (index < 60) {
                function = (b & c) | (b & d) | (c & d);
                constant = 0x8f1bbcdcu;
            } else {
                function = b ^ c ^ d;
                constant = 0xca62c1d6u;
            }
            const std::uint32_t temporary = rotate_left(a, 5) + function + e + constant +
                                            words[static_cast<std::size_t>(index)];
            e = d;
            d = c;
            c = rotate_left(b, 30);
            b = a;
            a = temporary;
        }
        h0 += a; h1 += b; h2 += c; h3 += d; h4 += e;
    }
    const std::array<std::uint32_t, 5> words{h0, h1, h2, h3, h4};
    std::array<std::uint8_t, 20> result{};
    for (int word = 0; word < 5; ++word) {
        for (int byte = 0; byte < 4; ++byte) {
            result[static_cast<std::size_t>(word * 4 + byte)] = static_cast<std::uint8_t>(
                words[static_cast<std::size_t>(word)] >> (24 - byte * 8));
        }
    }
    return result;
}

std::string base64(const std::uint8_t* data, std::size_t size) {
    constexpr char alphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string result;
    result.reserve((size + 2) / 3 * 4);
    for (std::size_t index = 0; index < size; index += 3) {
        const std::uint32_t value = static_cast<std::uint32_t>(data[index]) << 16 |
            (index + 1 < size ? static_cast<std::uint32_t>(data[index + 1]) << 8 : 0) |
            (index + 2 < size ? data[index + 2] : 0);
        result += alphabet[(value >> 18) & 63];
        result += alphabet[(value >> 12) & 63];
        result += index + 1 < size ? alphabet[(value >> 6) & 63] : '=';
        result += index + 2 < size ? alphabet[value & 63] : '=';
    }
    return result;
}

std::string request_header(std::string_view request, std::string_view name) {
    std::size_t line_start = request.find("\r\n");
    line_start = line_start == std::string_view::npos ? 0 : line_start + 2;
    while (line_start < request.size()) {
        const auto line_end = request.find("\r\n", line_start);
        if (line_end == std::string_view::npos) break;
        const auto line = request.substr(line_start, line_end - line_start);
        if (line.empty()) break;
        const auto colon = line.find(':');
        if (colon != std::string_view::npos &&
            lower(std::string(line.substr(0, colon))) == lower(std::string(name))) {
            return trim(std::string(line.substr(colon + 1)));
        }
        line_start = line_end + 2;
    }
    return {};
}

bool has_upgrade_token(std::string_view request) {
    std::istringstream values(lower(request_header(request, "Connection")));
    std::string token;
    while (std::getline(values, token, ',')) {
        if (trim(token) == "upgrade") return true;
    }
    return false;
}

bool valid_utf8(const char* text, std::size_t size) {
    return !size || MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text,
                                        static_cast<int>(size), nullptr, 0) != 0;
}

std::string request_path(std::string_view request) {
    const auto line_end = request.find("\r\n");
    if (line_end == std::string_view::npos) return {};
    std::istringstream line(std::string(request.substr(0, line_end)));
    std::string method, target, version;
    line >> method >> target >> version;
    const auto query = target.find('?');
    if (query != std::string::npos) target.resize(query);
    const bool control = target == "/api/config" || target == "/api/clip/trigger";
    if (control ? method != "POST" : (method != "GET" && method != "HEAD" && !(method == "POST" && target == "/api/webrtc/offer"))) return {};
    return target;
}

std::filesystem::path safe_web_path(const std::filesystem::path& root,
                                    std::string path) {
    if (path.empty() || path == "/") path = "/index.html";
    if (path.front() == '/') path.erase(path.begin());
    std::filesystem::path relative(path);
    // Only one nested asset is served, with an exact URL spelling.
    if (path.find_first_of("/\\") != std::string::npos && path != "vendor/echarts.min.js") return {};
    if (relative.has_root_name() || relative.has_root_directory()) return {};
    for (const auto& component : relative) {
        if (component == "..") return {};
    }
    const auto candidate = (root / relative).lexically_normal();
    auto normalized_root = root.lexically_normal();
    if (!normalized_root.has_filename()) normalized_root = normalized_root.parent_path();
    const auto candidate_text = candidate.generic_string();
    const auto root_text = normalized_root.generic_string();
    if (candidate_text != root_text &&
        (candidate_text.size() <= root_text.size() ||
         candidate_text.compare(0, root_text.size(), root_text) != 0 ||
         candidate_text[root_text.size()] != '/')) return {};
    return candidate;
}

struct HttpConfigPatch {
    RtRuntimeConfig runtime{};
    std::optional<std::string> enhancement;
};

HttpConfigPatch http_config_patch(std::string_view json) {
    HttpConfigPatch patch;
    std::string runtime = "{";
    const auto invalid = [] { throw std::invalid_argument("invalid runtime configuration JSON"); };
    const auto space = [&] { while (!json.empty() && std::string_view(" \r\n\t").find(json.front()) != std::string_view::npos) json.remove_prefix(1); };
    space();
    if (json.empty() || json.front() != '{') invalid();
    json.remove_prefix(1);
    space();
    std::set<std::string> seen;
    if (!json.empty() && json.front() == '}') invalid();
    for (;;) {
        space();
        if (json.empty() || json.front() != '"') invalid();
        json.remove_prefix(1);
        const auto end = json.find('"');
        if (end == std::string_view::npos) invalid();
        const auto key = json.substr(0, end);
        if (key.find('\\') != std::string_view::npos || !seen.insert(std::string(key)).second) invalid();
        json.remove_prefix(end + 1);
        space();
        if (json.empty() || json.front() != ':') invalid();
        json.remove_prefix(1);
        space();
        if (key == "enhance_vascular") {
            if (json.empty() || json.front() != '"') invalid();
            json.remove_prefix(1);
            const auto quote = json.find('"');
            if (quote == std::string_view::npos) invalid();
            const auto mode = json.substr(0, quote);
            if (mode != "auto" && mode != "on" && mode != "off") invalid();
            patch.enhancement = std::string(mode);
            json.remove_prefix(quote + 1);
        } else {
            const auto delimiter = json.find_first_of(",} \t\r\n");
            const auto token = json.substr(0, delimiter);
            if (token.empty()) invalid();
            if (runtime.size() > 1) runtime += ',';
            runtime += '"'; runtime += key; runtime += "\":"; runtime += token;
            json.remove_prefix(token.size());
        }
        space();
        if (json.empty()) invalid();
        const auto delimiter = json.front();
        json.remove_prefix(1);
        if (delimiter == '}') break;
        if (delimiter != ',') invalid();
    }
    space();
    if (!json.empty()) invalid();
    runtime += '}';
    patch.runtime = parse_runtime_config_json(runtime);
    if (!patch.runtime.mask && !patch.enhancement) invalid();
    return patch;
}

std::string url_filename(std::string_view name) {
    constexpr char hex[] = "0123456789ABCDEF";
    std::string result;
    for (unsigned char c : name) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.') result += c;
        else { result += '%'; result += hex[c >> 4]; result += hex[c & 15]; }
    }
    return result;
}

std::string decode_filename(std::string_view name) {
    std::string result;
    for (std::size_t i = 0; i < name.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(name[i]);
        if (c == '%') {
            if (i + 2 >= name.size()) return {};
            unsigned value = 0;
            const auto [ptr, error] = std::from_chars(name.data() + i + 1, name.data() + i + 3, value, 16);
            if (error != std::errc{} || ptr != name.data() + i + 3) return {};
            c = static_cast<unsigned char>(value);
            i += 2;
        }
        if (c < 32 || c == 127 || c == '/' || c == '\\' || c == ':' || c == '%') return {};
        result += c;
    }
    if (result.empty() || result.back() == '.' || result.back() == ' ' ||
        !valid_utf8(result.data(), result.size())) return {};
    return result;
}

struct ByteRange {
    bool partial = false;
    bool unsatisfiable = false;
    std::uint64_t start = 0, length = 0;
};

ByteRange byte_range(std::string value, std::uint64_t size) {
    ByteRange result{false, false, 0, size};
    value = trim(std::move(value));
    if (value.empty() || value.size() > 256 || lower(value.substr(0, 6)) != "bytes=") return result;
    const std::string_view spec(value.data() + 6, value.size() - 6);
    const auto dash = spec.find('-');
    if (dash == std::string_view::npos || spec.find_first_not_of("0123456789-") != std::string_view::npos ||
        spec.find('-', dash + 1) != std::string_view::npos || spec.size() == 1) return result;
    const auto number = [](std::string_view text) {
        std::uint64_t number = 0;
        const auto [ptr, error] = std::from_chars(text.data(), text.data() + text.size(), number);
        return error == std::errc::result_out_of_range ? std::numeric_limits<std::uint64_t>::max() : number;
    };
    const auto first = spec.substr(0, dash), last = spec.substr(dash + 1);
    if (first.empty()) {
        const auto suffix = number(last);
        result.partial = true;
        result.unsatisfiable = !size || !suffix;
        result.length = std::min(size, suffix);
        result.start = size - result.length;
    } else {
        result.start = number(first);
        const auto end = last.empty() ? (size ? size - 1 : 0) : number(last);
        if (!last.empty() && result.start > end) return {false, false, 0, size};
        result.partial = true;
        result.unsatisfiable = result.start >= size;
        result.length = result.unsatisfiable ? 0 : std::min(end, size - 1) - result.start + 1;
    }
    return result;
}

std::string path_utf8(const std::filesystem::path& path) {
    const auto utf8 = path.u8string();
    return {reinterpret_cast<const char*>(utf8.data()), utf8.size()};
}

void json_space(std::string_view& text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    text.remove_prefix(first == std::string_view::npos ? text.size() : first);
}

// Non-owning JSON slices: telemetry contains booleans/null, which OpenCV's
// persistence format does not reliably support as general-purpose JSON.
std::string_view json_value(std::string_view& text, unsigned depth = 0) {
    const auto invalid = [] { throw std::invalid_argument("invalid clip SEI JSON"); };
    json_space(text);
    if (text.empty() || depth > 64) invalid();
    const auto original = text;
    const char kind = text.front();
    if (kind == '"') {
        text.remove_prefix(1);
        for (;;) {
            if (text.empty()) invalid();
            const auto c = static_cast<unsigned char>(text.front());
            text.remove_prefix(1);
            if (c == '"') break;
            if (c < 32) invalid();
            if (c == '\\') {
                if (text.empty()) invalid();
                const char escaped = text.front();
                text.remove_prefix(1);
                if (escaped == 'u') {
                    if (text.size() < 4 || !std::all_of(text.begin(), text.begin() + 4,
                        [](unsigned char digit) { return std::isxdigit(digit) != 0; })) invalid();
                    text.remove_prefix(4);
                } else if (std::string_view("\"\\/bfnrt").find(escaped) == std::string_view::npos) invalid();
            }
        }
    } else if (kind == '{' || kind == '[') {
        const char close = kind == '{' ? '}' : ']';
        text.remove_prefix(1);
        json_space(text);
        if (!text.empty() && text.front() == close) text.remove_prefix(1);
        else for (;;) {
            if (kind == '{') {
                json_space(text);
                if (text.empty() || text.front() != '"') invalid();
                json_value(text, depth + 1);
                json_space(text);
                if (text.empty() || text.front() != ':') invalid();
                text.remove_prefix(1);
            }
            json_value(text, depth + 1);
            json_space(text);
            if (text.empty()) invalid();
            const char delimiter = text.front();
            text.remove_prefix(1);
            if (delimiter == close) break;
            if (delimiter != ',') invalid();
        }
    } else if (kind == 't' || kind == 'f' || kind == 'n') {
        const std::string_view literal = kind == 't' ? "true" : kind == 'f' ? "false" : "null";
        if (!text.starts_with(literal)) invalid();
        text.remove_prefix(literal.size());
    } else {
        if (text.front() == '-') text.remove_prefix(1);
        if (text.empty() || !std::isdigit(static_cast<unsigned char>(text.front()))) invalid();
        if (text.front() == '0') text.remove_prefix(1);
        else while (!text.empty() && std::isdigit(static_cast<unsigned char>(text.front()))) text.remove_prefix(1);
        if (!text.empty() && text.front() == '.') {
            text.remove_prefix(1);
            const auto before = text.size();
            while (!text.empty() && std::isdigit(static_cast<unsigned char>(text.front()))) text.remove_prefix(1);
            if (text.size() == before) invalid();
        }
        if (!text.empty() && (text.front() == 'e' || text.front() == 'E')) {
            text.remove_prefix(1);
            if (!text.empty() && (text.front() == '+' || text.front() == '-')) text.remove_prefix(1);
            const auto before = text.size();
            while (!text.empty() && std::isdigit(static_cast<unsigned char>(text.front()))) text.remove_prefix(1);
            if (text.size() == before) invalid();
        }
    }
    return original.substr(0, original.size() - text.size());
}

std::string_view json_member(std::string_view object, std::string_view key) {
    if (object.empty() || object.front() != '{') return {};
    object.remove_prefix(1);
    for (;;) {
        json_space(object);
        if (object.empty() || object.front() == '}') return {};
        const auto name = json_value(object);
        json_space(object);
        object.remove_prefix(1); // Whole JSON has already been validated.
        const auto value = json_value(object);
        if (name.size() == key.size() + 2 && name.substr(1, key.size()) == key) return value;
        json_space(object);
        if (object.front() == '}') return {};
        object.remove_prefix(1);
    }
}

double json_positive_number(std::string_view text) {
    if (text.empty()) return 0;
    double number = 0;
    const auto [ptr, error] = std::from_chars(text.data(), text.data() + text.size(), number);
    return error == std::errc{} && ptr == text.data() + text.size() && std::isfinite(number) && number > 0 ? number : 0;
}

struct ClipInspection {
    std::uintmax_t size = 0;
    std::filesystem::file_time_type modified{};
    std::string duration = "null";
    std::string metadata = R"({"available":false,"sei_frames":0,"lesion_frames":null,"track_ids":[],"max_diameter_mm":null,"max_area_mm2":null})";
};

ClipInspection inspect_clip(const std::filesystem::path& path) {
    ClipInspection result;
    result.size = std::filesystem::file_size(path);
    result.modified = std::filesystem::last_write_time(path);
    AVFormatContext* format = nullptr;
    const auto filename = path_utf8(path);
    if (avformat_open_input(&format, filename.c_str(), nullptr, nullptr) < 0) return result;
    struct FormatCloser { AVFormatContext*& value; ~FormatCloser() { avformat_close_input(&value); } } closer{format};
    if (avformat_find_stream_info(format, nullptr) < 0) return result;
    const int video = av_find_best_stream(format, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (video < 0) return result;
    auto* stream = format->streams[video];
    unsigned length_size = 4;
    if (stream->codecpar->extradata_size >= 5 && stream->codecpar->extradata[0] == 1)
        length_size = (stream->codecpar->extradata[4] & 3) + 1;
    AVPacket* packet = av_packet_alloc();
    if (!packet) throw std::bad_alloc();
    struct PacketCloser { AVPacket*& value; ~PacketCloser() { av_packet_free(&value); } } packet_closer{packet};
    std::uint64_t frames = 0, lesion_frames = 0;
    std::set<int> tracks;
    double max_diameter = 0, max_area = 0;
    std::int64_t first = AV_NOPTS_VALUE, last = AV_NOPTS_VALUE;
    while (av_read_frame(format, packet) >= 0) {
        if (packet->stream_index == video) {
            if (packet->pts != AV_NOPTS_VALUE) {
                first = first == AV_NOPTS_VALUE ? packet->pts : std::min(first, packet->pts);
                const auto end = packet->pts + std::max<std::int64_t>(packet->duration, 0);
                last = last == AV_NOPTS_VALUE ? end : std::max(last, end);
            }
            try {
                for (const auto& json : H264SeiCodec::extract_sei_from_avcc(
                        {packet->data, static_cast<std::size_t>(packet->size)}, length_size)) {
                    std::string_view remaining(json);
                    const auto document = json_value(remaining);
                    json_space(remaining);
                    if (!remaining.empty()) continue;
                    const auto telemetry = json_member(document, "telemetry");
                    if (telemetry.empty() || telemetry.front() != '{') continue;
                    ++frames;
                    bool lesion = false;
                    auto list = json_member(document, "tracks");
                    if (!list.empty() && list.front() == '[') {
                        list.remove_prefix(1);
                        for (;;) {
                            json_space(list);
                            if (list.empty() || list.front() == ']') break;
                            const auto track = json_value(list);
                            const auto observed = json_member(track, "observed");
                            if (observed == "true" || observed == "1") {
                                lesion = true;
                                const auto id = json_positive_number(json_member(track, "id"));
                                if (id <= INT_MAX && id == std::floor(id) && id > 0) tracks.insert(static_cast<int>(id));
                            }
                            json_space(list);
                            if (list.front() == ']') break;
                            list.remove_prefix(1);
                        }
                    }
                    lesion_frames += lesion;
                    max_diameter = std::max(max_diameter, json_positive_number(json_member(telemetry, "physical_diameter_mm")));
                    max_area = std::max(max_area, json_positive_number(json_member(telemetry, "physical_area_mm2")));
                }
            } catch (const std::invalid_argument&) { /* Non-project/malformed SEI is not a measurement. */ }
        }
        av_packet_unref(packet);
    }
    if (first != AV_NOPTS_VALUE && last > first)
        result.duration = std::to_string((last - first) * av_q2d(stream->time_base));
    else if (format->duration > 0 && format->duration != AV_NOPTS_VALUE)
        result.duration = std::to_string(static_cast<double>(format->duration) / AV_TIME_BASE);
    if (frames) {
        result.metadata = "{\"available\":true,\"sei_frames\":" + std::to_string(frames) +
            ",\"lesion_frames\":" + std::to_string(lesion_frames) + ",\"track_ids\":[";
        for (const auto id : tracks) {
            if (result.metadata.back() != '[') result.metadata += ',';
            result.metadata += std::to_string(id);
        }
        result.metadata += "],\"max_diameter_mm\":" + (max_diameter > 0 ? std::to_string(max_diameter) : "null") +
            ",\"max_area_mm2\":" + (max_area > 0 ? std::to_string(max_area) : "null") + '}';
    }
    return result;
}

bool hls_name(std::string_view name) {
    if (name == "stream.m3u8" || name == "init.mp4") return true;
    if (!name.starts_with("seg_") || !name.ends_with(".m4s") || name.size() <= 8) return false;
    const auto digits = name.substr(4, name.size() - 8);
    return digits.find_first_not_of("0123456789") == std::string_view::npos;
}

void close_socket(SOCKET& socket) noexcept {
    if (socket != INVALID_SOCKET) {
        closesocket(socket);
        socket = INVALID_SOCKET;
    }
}

}  // namespace

std::string websocket_accept_key(const std::string& client_key) {
    const auto digest = sha1(trim(client_key) + std::string(kWebSocketGuid));
    return base64(digest.data(), digest.size());
}

WebSocketFrameDecodeResult decode_client_websocket_frame(
    const std::uint8_t* data, std::size_t size, WebSocketFrame& frame,
    std::size_t& consumed, std::string* error) {
    consumed = 0;
    frame = {};
    auto invalid = [&](const char* message) {
        if (error) *error = message;
        return WebSocketFrameDecodeResult::Invalid;
    };
    if (data == nullptr && size != 0) return invalid("null frame data");
    if (size < 2) return WebSocketFrameDecodeResult::Incomplete;
    const std::uint8_t first = data[0];
    const std::uint8_t second = data[1];
    const bool fin = (first & 0x80u) != 0;
    const std::uint8_t reserved = first & 0x70u;
    const std::uint8_t opcode = first & 0x0fu;
    if (reserved != 0) return invalid("reserved WebSocket bits are not supported");
    if (opcode != 0x0 && opcode != 0x1 && opcode != 0x2 && opcode != 0x8 &&
        opcode != 0x9 && opcode != 0xa) return invalid("unsupported WebSocket opcode");
    const bool masked = (second & 0x80u) != 0;
    if (!masked) return invalid("client WebSocket frames must be masked");
    std::uint64_t payload_size = second & 0x7fu;
    std::size_t header_size = 2;
    if (payload_size == 126) {
        if (size < 4) return WebSocketFrameDecodeResult::Incomplete;
        payload_size = (static_cast<std::uint64_t>(data[2]) << 8) | data[3];
        if (payload_size < 126) return invalid("non-minimal WebSocket length");
        header_size = 4;
    } else if (payload_size == 127) {
        if (size < 10) return WebSocketFrameDecodeResult::Incomplete;
        payload_size = 0;
        for (int index = 0; index < 8; ++index) {
            payload_size = (payload_size << 8) | data[2 + index];
        }
        if (payload_size <= 0xffff || (payload_size >> 63) != 0) return invalid("invalid WebSocket length");
        header_size = 10;
    }
    if (payload_size > kMaxWebSocketMessage) return invalid("WebSocket message is too large");
    if ((opcode & 0x8u) != 0 && (!fin || payload_size > 125)) {
        return invalid("invalid WebSocket control frame");
    }
    if (size < header_size + 4) return WebSocketFrameDecodeResult::Incomplete;
    const std::size_t total = header_size + 4 + static_cast<std::size_t>(payload_size);
    if (size < total) return WebSocketFrameDecodeResult::Incomplete;
    const auto* mask = data + header_size;
    frame.payload.resize(static_cast<std::size_t>(payload_size));
    for (std::size_t index = 0; index < frame.payload.size(); ++index) {
        frame.payload[index] = data[header_size + 4 + index] ^ mask[index % 4];
    }
    frame.fin = fin;
    frame.opcode = opcode;
    consumed = total;
    return WebSocketFrameDecodeResult::Complete;
}

std::vector<std::uint8_t> encode_server_websocket_frame(
    std::uint8_t opcode, const std::uint8_t* payload, std::size_t size) {
    if (size > kMaxWebSocketMessage || (payload == nullptr && size != 0)) {
        throw std::invalid_argument("invalid WebSocket payload");
    }
    std::vector<std::uint8_t> result;
    result.reserve(size + 10);
    result.push_back(static_cast<std::uint8_t>(0x80u | (opcode & 0x0fu)));
    if (size < 126) {
        result.push_back(static_cast<std::uint8_t>(size));
    } else if (size <= 0xffff) {
        result.push_back(126);
        result.push_back(static_cast<std::uint8_t>(size >> 8));
        result.push_back(static_cast<std::uint8_t>(size));
    } else {
        result.push_back(127);
        for (int index = 7; index >= 0; --index) {
            result.push_back(static_cast<std::uint8_t>(size >> (index * 8)));
        }
    }
    if (size) result.insert(result.end(), payload, payload + size);
    return result;
}

struct EmbeddedWsServer::Impl {
    explicit Impl(EmbeddedWsServerConfig value) : config(std::move(value)) {}
    ~Impl() { stop(); }

    EmbeddedWsServerConfig config;
    std::atomic<bool> stop_requested{false};
    std::atomic<bool> running_flag{false};
    SOCKET listener = INVALID_SOCKET;
    SOCKET client = INVALID_SOCKET;
    std::thread thread;
    struct HttpPeer {
        SOCKET socket = INVALID_SOCKET;
        std::string request;
        std::chrono::steady_clock::time_point expires;
        std::shared_ptr<void> clip;
        std::uint64_t remaining = 0;
        std::array<std::uint8_t, 64 * 1024> chunk{};
        std::size_t chunk_size = 0, chunk_sent = 0;
    };
    std::array<HttpPeer, 8> http{};
    void* engine = nullptr;
    std::string engine_video;
    std::string active_model;
    std::string state = "idle";
    int total_frames = 0;
    int width = 0;
    int height = 0;
    std::string modality = "auto";
    std::vector<std::uint8_t> receive_buffer;
    std::string fragments;
    bool fragmented = false;
    int packets_sent = 0;
    bool head_request = false;
    std::map<std::string, ClipInspection> clip_cache;

    static void close_http(HttpPeer& peer) {
        close_socket(peer.socket);
        peer.clip.reset();
    }

    std::filesystem::path clip_path(std::string_view encoded) const {
        if (config.clip_dir.empty()) return {};
        const auto name = decode_filename(encoded);
        if (name.empty()) return {};
        const auto directory = std::filesystem::u8path(config.clip_dir);
        const auto root_attributes = GetFileAttributesW(directory.c_str());
        if (root_attributes == INVALID_FILE_ATTRIBUTES || (root_attributes & FILE_ATTRIBUTE_REPARSE_POINT)) return {};
        const auto candidate = directory / std::filesystem::u8path(name);
        if (lower(candidate.extension().string()) != ".mp4") return {};
        const auto attributes = GetFileAttributesW(candidate.c_str());
        if (attributes == INVALID_FILE_ATTRIBUTES || (attributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY))) return {};
        return candidate;
    }

    std::string clips_json() {
        std::string json = "{\"clips\":[";
        const auto directory = std::filesystem::u8path(config.clip_dir);
        std::set<std::string> found;
        std::error_code error;
        if (!config.clip_dir.empty() && std::filesystem::is_directory(directory, error)) {
            for (const auto& entry : std::filesystem::directory_iterator(directory, error)) {
                const auto name = path_utf8(entry.path().filename());
                const auto path = clip_path(url_filename(name));
                if (path.empty()) continue;
                try {
                    const auto size = std::filesystem::file_size(path);
                    const auto modified = std::filesystem::last_write_time(path);
                    auto it = clip_cache.find(name);
                    if (it == clip_cache.end() || it->second.size != size || it->second.modified != modified)
                        it = clip_cache.insert_or_assign(name, inspect_clip(path)).first;
                    found.insert(name);
                    WIN32_FILE_ATTRIBUTE_DATA attributes{};
                    SYSTEMTIME created{};
                    if (!GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &attributes) ||
                        !FileTimeToSystemTime(&attributes.ftCreationTime, &created)) continue;
                    std::tm utc{};
                    utc.tm_year = created.wYear - 1900;
                    utc.tm_mon = created.wMonth - 1;
                    utc.tm_mday = created.wDay;
                    utc.tm_hour = created.wHour;
                    utc.tm_min = created.wMinute;
                    utc.tm_sec = created.wSecond;
                    std::ostringstream date;
                    date << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ");
                    if (json.back() != '[') json += ',';
                    json += "{\"filename\":\"" + json_escape(name) + "\",\"size_bytes\":" + std::to_string(size) +
                        ",\"created_at\":\"" + date.str() + "\",\"duration_seconds\":" + it->second.duration +
                        ",\"url\":\"/api/clips/" + url_filename(name) + "\",\"metadata\":" + it->second.metadata + '}';
                } catch (const std::filesystem::filesystem_error&) { /* File removed during enumeration. */ }
            }
        }
        for (auto it = clip_cache.begin(); it != clip_cache.end();) {
            if (!found.contains(it->first)) it = clip_cache.erase(it);
            else ++it;
        }
        return json + "]}";
    }

    void write_clip_chunk(HttpPeer& peer) {
        if (peer.chunk_sent == peer.chunk_size) {
            if (!peer.remaining) return close_http(peer);
            DWORD bytes = 0;
            if (!ReadFile(peer.clip.get(), peer.chunk.data(), static_cast<DWORD>(std::min<std::uint64_t>(peer.chunk.size(), peer.remaining)), &bytes, nullptr) || !bytes)
                return close_http(peer);
            peer.chunk_size = bytes;
            peer.chunk_sent = 0;
        }
        const auto count = send(peer.socket, reinterpret_cast<const char*>(peer.chunk.data() + peer.chunk_sent),
            static_cast<int>(peer.chunk_size - peer.chunk_sent), 0);
        if (count == SOCKET_ERROR) {
            if (WSAGetLastError() != WSAEWOULDBLOCK) close_http(peer);
            return;
        }
        if (!count) return close_http(peer);
        peer.chunk_sent += static_cast<std::size_t>(count);
        peer.remaining -= static_cast<std::uint64_t>(count);
        peer.expires = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        if (!peer.remaining) close_http(peer);
    }

    bool serve_clip(SOCKET socket, std::string_view encoded, std::string_view request) {
        const auto path = clip_path(encoded);
        if (path.empty()) return send_http(socket, 404, "text/plain", "Not found\n");
        HANDLE raw = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (raw == INVALID_HANDLE_VALUE) return send_http(socket, 404, "text/plain", "Not found\n");
        std::shared_ptr<void> file(raw, [](void* value) { CloseHandle(value); });
        FILE_ATTRIBUTE_TAG_INFO attributes{};
        LARGE_INTEGER size{};
        if (!GetFileInformationByHandleEx(raw, FileAttributeTagInfo, &attributes, sizeof(attributes)) ||
            (attributes.FileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)) || !GetFileSizeEx(raw, &size))
            return send_http(socket, 404, "text/plain", "Not found\n");
        const auto range = byte_range(head_request || !request_header(request, "If-Range").empty() ? std::string{} :
            request_header(request, "Range"), static_cast<std::uint64_t>(size.QuadPart));
        std::string extra = "Accept-Ranges: bytes\r\n";
        if (range.unsatisfiable) return send_http(socket, 416, "video/mp4", "", extra +
            "Content-Range: bytes */" + std::to_string(size.QuadPart) + "\r\n");
        if (range.partial) extra += "Content-Range: bytes " + std::to_string(range.start) + '-' +
            std::to_string(range.start + range.length - 1) + '/' + std::to_string(size.QuadPart) + "\r\n";
        LARGE_INTEGER start{};
        start.QuadPart = static_cast<LONGLONG>(range.start);
        if (!SetFilePointerEx(raw, start, nullptr, FILE_BEGIN)) return send_http(socket, 500, "text/plain", "Cannot seek clip\n");
        if (!send_http_headers(socket, range.partial ? 206 : 200, "video/mp4", range.length, extra)) return false;
        if (head_request || !range.length) return true;
        for (auto& peer : http) if (peer.socket == socket) {
            peer.clip = std::move(file);
            peer.remaining = range.length;
            peer.chunk_size = peer.chunk_sent = 0;
            u_long nonblocking = 1;
            ioctlsocket(socket, FIONBIO, &nonblocking);
            return true;
        }
        return false;
    }

    bool destroy_engine(std::string* error = nullptr) {
        bool success = true;
        if (engine != nullptr) {
            if (rt_engine_stop(engine) < 0) {
                success = false;
                if (error) *error = rt_engine_last_error(engine);
            }
            rt_engine_destroy(engine);
            engine = nullptr;
        }
        engine_video.clear();
        total_frames = 0;
        packets_sent = 0;
        width = 0;
        height = 0;
        state = "idle";
        return success;
    }

    std::filesystem::path video_path(std::string name) const {
        if (name.empty() || name.find_first_of("/\\:") != std::string::npos || name == "." || name == "..") {
            return {};
        }
        const auto path = (std::filesystem::path(config.video_dir) / name).lexically_normal();
        if (lower(path.extension().string()) != ".mp4") return {};
        return path;
    }

    std::string videos_json() const {
        std::vector<std::string> names;
        const std::filesystem::path directory(config.video_dir);
        if (std::filesystem::is_directory(directory)) {
            for (const auto& item : std::filesystem::directory_iterator(directory)) {
                if (item.is_regular_file() && lower(item.path().extension().string()) == ".mp4") {
                    names.push_back(item.path().filename().string());
                }
            }
        }
        std::sort(names.begin(), names.end());
        std::string result = "{\"videos\":[";
        for (std::size_t index = 0; index < names.size(); ++index) {
            if (index) result += ',';
            result += "\"" + json_escape(names[index]) + "\"";
        }
        result += "]}";
        return result;
    }

    std::string trace_json() const {
        if (engine == nullptr) return "{\"traceEvents\":[],\"displayTimeUnit\":\"ms\"}";
        const char* trace = rt_engine_get_perfetto_trace_json(engine);
        return trace ? trace : "{\"traceEvents\":[],\"displayTimeUnit\":\"ms\"}";
    }

    std::string native_health_json() const {
        std::string json;
        if (state == "error" && !engine) {
            RtTelemetryP16 snapshot;
            std::memset(&snapshot, 0, sizeof(snapshot));
            snapshot.p15.p14.p13.p12.working_set_mb = process_working_set_mb();
            snapshot.p15.p14.p13.p12.bandpass_rms_dbfs = -120;
            snapshot.p15.p14.p13.abr_target_bitrate_kbps = 1200;
            snapshot.p15.active_conf_threshold = 0.15f;
            json = health_json(snapshot, "error");
        } else json = rt_engine_get_health_json(engine);
        json.insert(1, engine ? "\"available\":true,\"native\":true," : "\"available\":false,\"native\":false,");
        return json;
    }

    bool send_http_headers(SOCKET socket, int status, std::string_view type,
                           std::uint64_t length, std::string_view extra = {}) {
        const char* reason = status == 200 ? "OK" : status == 206 ? "Partial Content" : status == 416 ? "Range Not Satisfiable" : status == 202 ? "Accepted" : status == 404 ? "Not Found" :
                             status == 409 ? "Conflict" : status == 422 ? "Unprocessable Entity" :
                             status == 500 ? "Internal Server Error" : status == 503 ? "Service Unavailable" :
                             status == 501 ? "Not Implemented" : "Bad Request";
        std::ostringstream headers;
        headers << "HTTP/1.1 " << status << ' ' << reason << "\r\n"
                << "Content-Type: " << type << "\r\n"
                << "Content-Length: " << length << "\r\n"
                << "Cache-Control: no-store\r\n";
        if (!extra.empty()) headers << extra;
        headers << "Connection: close\r\n\r\n";
        const std::string header = headers.str();
        return send_all(socket, reinterpret_cast<const std::uint8_t*>(header.data()), header.size());
    }

    bool send_http(SOCKET socket, int status, std::string_view type,
                   const std::string& body, std::string_view extra = {}) {
        return send_http_headers(socket, status, type, body.size(), extra) &&
               (head_request || send_all(socket, reinterpret_cast<const std::uint8_t*>(body.data()), body.size()));
    }

    bool handle_http(SOCKET socket, std::string_view request) {
        head_request = request.starts_with("HEAD ");
        const std::string path = request_path(request);
        if (path.empty()) return send_http(socket, 400, "text/plain; charset=utf-8", "Bad request\n");
        const std::string upgrade = lower(request_header(request, "Upgrade"));
        if (path == "/ws/compare" && upgrade == "websocket") {
            if (client != INVALID_SOCKET) return send_http(socket, 409, "text/plain", "Stream in use");
            const std::string key = request_header(request, "Sec-WebSocket-Key");
            if (key.size() != 24 || !key.ends_with("==") ||
                !std::all_of(key.begin(), key.begin() + 22, [](unsigned char c) {
                    return std::isalnum(c) || c == '+' || c == '/';
                }) || request_header(request, "Sec-WebSocket-Version") != "13" ||
                !has_upgrade_token(request) || request_header(request, "Host").empty()) {
                return send_http(socket, 400, "text/plain", "Invalid WebSocket handshake");
            }
            const std::string response =
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " +
                websocket_accept_key(key) + "\r\n\r\n";
            if (!send_all(socket, reinterpret_cast<const std::uint8_t*>(response.data()), response.size())) return false;
            client = socket;
            active_model = default_precision();
            modality = "auto";
            send_text(client, "{\"type\":\"hello\",\"state\":\"idle\",\"fps\":25,\"right_only\":true,\"ws_port\":" +
                              std::to_string(config.port) + "}");
            send_status();
            return true;
        }
        if (path == "/api/config" || path == "/api/clip/trigger") {
            if (!engine || (state != "running" && state != "paused"))
                return send_http(socket, 409, "application/json", R"({"detail":"engine is not active"})");
            int32_t code = RT_RC_ERR_ARGUMENT;
            std::string_view body;
            try {
                if (path == "/api/config") {
                    body = request.substr(request.find("\r\n\r\n") + 4);
                    const auto patch = http_config_patch(body);
                    code = patch.runtime.mask ? rt_engine_update_runtime_config(engine, &patch.runtime) : RT_RC_OK;
                    if (code >= 0 && patch.enhancement) {
                        code = rt_engine_set_vascular_enhancement(engine, patch.enhancement->c_str());
                        if (code >= 0) config.enhance_vascular = *patch.enhancement;
                    }
                } else code = rt_engine_trigger_event_clip(engine);
            } catch (const std::invalid_argument&) {
                return send_http(socket, 422, "application/json", R"({"detail":"invalid runtime configuration JSON"})");
            }
            if (code < 0) return send_http(socket, code == RT_RC_ERR_ARGUMENT ? 422 : code == RT_RC_ERR_STATE ? 409 : 503,
                "application/json", "{\"detail\":\"" + json_escape(rt_engine_last_error(engine)) + "\"}");
            if (path == "/api/clip/trigger")
                return send_http(socket, 202, "application/json", R"({"status":"queued","accepted":true})");
            return send_http(socket, 200, "application/json", "{\"status\":\"applied\",\"updated\":" +
                std::string(body) + ",\"health\":" + native_health_json() + "}");
        }
        if (path == "/api/webrtc/offer") {
            return send_http(socket, 501, "application/json; charset=utf-8",
                R"({"available":false,"webrtc":false,"transport":"websocket","protocols":["RTAV","RTFR"],"rtp_transport":false,"reason":"No local libdatachannel WebRTC transport is installed; use RTAV H264 over WebSocket or MJPEG fallback."})");
        }
        if (path.starts_with("/live/")) {
            const auto name = path.substr(6);
            if (!hls_name(name)) return send_http(socket, 404, "text/plain", "Not found\n");
            if (!engine) return send_http(socket, 503, "text/plain", "HLS is not ready\n");
            RtPacketView resource{};
            const auto code = rt_engine_get_hls_resource(engine, name.c_str(), &resource);
            if (code < 0) return send_http(socket, code == RT_RC_ERR_ARGUMENT && name.starts_with("seg_") ? 404 : 503,
                "text/plain", "HLS resource unavailable\n");
            // The native API retains the immutable resource until the next HLS
            // request. This loop serializes all calls and completes the send first.
            const auto type = name == "stream.m3u8" ? "application/vnd.apple.mpegurl" :
                name == "init.mp4" ? "video/mp4" : "video/iso.segment";
            return send_http_headers(socket, 200, type, resource.size_bytes) &&
                (head_request || send_all(socket, resource.data, resource.size_bytes));
        }
        if (path == "/api/clips") return send_http(socket, 200, "application/json; charset=utf-8", clips_json());
        if (path.starts_with("/api/clips/")) return serve_clip(socket, std::string_view(path).substr(11), request);
        if (path == "/api/videos") return send_http(socket, 200, "application/json; charset=utf-8", videos_json());
        if (path == "/api/health")
            return send_http(socket, 200, "application/json; charset=utf-8", native_health_json());
        if (path == "/api/export/dicom") {
            if (!engine) return send_http(socket, 409, "text/plain", "DICOM export requires a frame\n");
            std::array<wchar_t, MAX_PATH + 1> directory{}, filename{};
            const auto length = GetTempPathW(static_cast<DWORD>(directory.size()), directory.data());
            if (!length || length >= directory.size() ||
                !GetTempFileNameW(directory.data(), L"rts", 0, filename.data()))
                return send_http(socket, 500, "text/plain", "Cannot create DICOM export file\n");
            struct TempFile {
                const wchar_t* path;
                ~TempFile() { DeleteFileW(path); }
            } cleanup{filename.data()};
            const std::filesystem::path temporary(filename.data());
            const auto utf8 = temporary.u8string();
            const std::string export_path(reinterpret_cast<const char*>(utf8.data()), utf8.size());
            const auto result = rt_engine_export_dicom_sc(engine, export_path.c_str());
            if (result < 0) return send_http(socket, result == RT_RC_ERR_STATE ? 409 : 500,
                "text/plain; charset=utf-8", rt_engine_last_error(engine));
            std::ifstream input(temporary, std::ios::binary);
            const std::string body((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
            if (!input || body.empty()) return send_http(socket, 500, "text/plain", "Cannot read DICOM export\n");
            return send_http(socket, 200, "application/dicom", body,
                "Content-Disposition: attachment; filename=\"endoscope_keyframe_sc.dcm\"\r\n");
        }
        if (path == "/api/trace/perfetto") {
            return send_http(socket, 200, "application/json; charset=utf-8", trace_json(),
                             "Content-Disposition: attachment; filename=\"endoscope_perfetto_trace.json\"\r\n");
        }
        const auto file = safe_web_path(std::filesystem::absolute(config.web_dir), path);
        if (file.empty() || !std::filesystem::is_regular_file(file)) {
            return send_http(socket, 404, "text/plain; charset=utf-8", "Not found\n");
        }
        std::ifstream input(file, std::ios::binary);
        const std::string body((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
        return send_http(socket, 200, content_type(file), body);
    }

    std::filesystem::path int8_model() const {
        return std::filesystem::path(config.model).parent_path() / "polyp_best_int8_qdq.onnx";
    }

    std::string default_precision() const {
        return std::filesystem::is_regular_file(int8_model()) ? "int8_qdq" : "fp32";
    }

    void send_status() {
        const char* ep = engine ? rt_engine_active_ep(engine) : nullptr;
        const char* device = engine ? rt_engine_ep_device_label(engine) : nullptr;
        std::string available;
        if (std::filesystem::is_regular_file(int8_model())) available = "\"int8_qdq\"";
        if (std::filesystem::is_regular_file(config.model)) {
            if (!available.empty()) available += ',';
            available += "\"fp32\"";
        }
        const std::string json = "{\"type\":\"status\",\"state\":\"" + state +
            "\",\"ep_device_label\":\"" + json_escape(device ? device : "") +
            "\",\"active_ep\":\"" + json_escape(ep ? ep : "") + "\",\"active_engine\":\"cpp\""
            ",\"requested_engine\":\"cpp\",\"video\":\"" + json_escape(engine_video) +
            "\",\"total_frames\":" + std::to_string(total_frames) +
            ",\"captured_frames\":" + std::to_string(state == "finished" ? total_frames : packets_sent) +
            ",\"right_done\":" + (state == "finished" ? "true" : "false") +
            ",\"available_models\":[" + available + "],\"optical_modality_mode\":\"" + modality +
            "\",\"audio_muted\":" + (config.audio_mute ? "true" : "false") +
            ",\"stream_codec\":\"" + config.stream_codec + "\",\"model_precision\":\"" + active_model + "\"}";
        send_text(client, json);
    }

    bool start_engine(const std::string& video, const std::string& precision,
                      const std::string& mode, std::string& error) {
        if (!destroy_engine(&error)) return false;
        const bool network = AvSyncController::is_live_input(video);
        const auto local_path = network ? std::filesystem::path{} : video_path(video);
        if (!network && (local_path.empty() || !std::filesystem::is_regular_file(local_path))) {
            error = "video is not an available MP4";
            return false;
        }
        if (network && config.demuxer != "ffmpeg") {
            error = "live network input requires ffmpeg";
            return false;
        }
        const std::string path = network ? video : local_path.string();
        cv::VideoCapture probe;
        if (!network) probe.open(path);
        total_frames = probe.isOpened() ?
            static_cast<int>(std::max(0.0, probe.get(cv::CAP_PROP_FRAME_COUNT))) : 0;
        if (config.demuxer == "ffmpeg") {
            try {
                FFmpegVideoReader reader;
                reader.open(path, true, config.io_timeout_ms);
                width = reader.width();
                height = reader.height();
            } catch (const std::exception& e) {
                error = e.what();
                return false;
            }
        } else {
            if (!probe.isOpened()) {
                error = "unable to open video";
                return false;
            }
            width = static_cast<int>(std::lround(probe.get(cv::CAP_PROP_FRAME_WIDTH)));
            height = static_cast<int>(std::lround(probe.get(cv::CAP_PROP_FRAME_HEIGHT)));
        }
        probe.release();
        if (width <= 0 || height <= 0) {
            error = "video dimensions are unavailable";
            return false;
        }
        const auto model = precision == "int8_qdq" ? int8_model() : std::filesystem::path(config.model);
        engine = rt_engine_create_p6(model.string().c_str(), width, height, 4, 0,
                                     config.ep.c_str(), config.gpu_id, config.io_binding,
                                     config.threads, config.depth_model.c_str());
        if (!engine) {
            error = rt_engine_last_error(nullptr);
            return false;
        }
        active_model = precision;
        modality = mode;
        if (rt_engine_set_stream_codec(engine, config.stream_codec.c_str()) < 0 ||
            rt_engine_configure_audio(engine, config.audio_source.c_str(), config.audio_mute) < 0 ||
            rt_engine_configure_p11(engine, config.clock_domain.c_str(), config.burn_osd,
                                    config.live_loop, config.io_timeout_ms) < 0 ||
            rt_engine_configure_p12(engine, config.pip_zoom, config.rtp_dst.c_str(), config.sdp_out.c_str()) < 0 ||
            rt_engine_configure_p13(engine, config.osd_simd, config.async_media, config.rtcp_port) < 0 ||
            rt_engine_configure_p14(engine, config.rtsp_port, config.yuv_simd,
                                   config.aux_video.c_str(), config.log_file.c_str()) < 0 ||
            rt_engine_configure_p15(engine, config.rtsp_auth.c_str(), config.clip_dir.c_str()) < 0 ||
            rt_engine_configure_p16(engine, config.rtsp_timeout_sec, config.shm_sink.c_str()) < 0 ||
            rt_engine_set_vascular_enhancement(engine, config.enhance_vascular.c_str()) < 0 ||
            rt_engine_configure_media(engine, config.demuxer.c_str(), config.record_mp4_path.c_str()) < 0 ||
            rt_engine_configure_p7(engine, config.phi_mask.c_str(), config.mine_dir.c_str()) < 0 ||
            rt_engine_configure_stage2(engine, config.seg_model.c_str(), config.latency_target_ms) < 0 ||
            rt_engine_set_forceps_span_mm(engine, config.forceps_span_mm) < 0 ||
            rt_engine_set_optical_modality_mode(engine, mode.c_str()) < 0) {
            error = rt_engine_last_error(engine);
            destroy_engine();
            return false;
        }
        if (rt_engine_start(engine, path.c_str()) < 0) {
            error = rt_engine_last_error(engine);
            destroy_engine();
            return false;
        }
        if (rt_engine_resume(engine) < 0) {
            error = rt_engine_last_error(engine);
            destroy_engine();
            return false;
        }
        engine_video = video;
        state = "running";
        return true;
    }

    void handle_command(std::string_view json) {
        if (client == INVALID_SOCKET) return;
        const std::string type = json_string(json, "action", json_string(json, "type"));
        auto fail = [&](std::string_view detail) {
            send_text(client, "{\"type\":\"error\",\"action\":\"" + json_escape(type) +
                              "\",\"message\":\"" + json_escape(detail) + "\"}");
        };
        std::string precision = json_string(json, "model_precision", active_model);
        if (precision != "fp32" && precision != "int8_qdq") return fail("unknown precision");
        if (precision == "int8_qdq") precision = default_precision();
        const auto mode = json_string(json, "optical_modality", modality);
        if (mode != "auto" && mode != "wli" && mode != "nbi") return fail("unknown modality");
        const auto stream_codec = json_string(json, "stream_codec", config.stream_codec);
        if (stream_codec != "h264" && stream_codec != "mjpeg") return fail("unknown stream codec");
        int32_t code = RT_RC_OK;
        if (type == "start") {
            config.stream_codec = stream_codec;
            if (json_string(json, "right_engine", "cpp") != "cpp") return fail("native service requires cpp");
            std::string error;
            if (!start_engine(json_string(json, "video"), precision, mode, error)) {
                state = "error";
                fail(error);
                return;
            }
        } else if (type == "reset") {
            std::string error;
            if (!destroy_engine(&error)) {
                state = "error";
                return fail(error);
            }
            active_model = default_precision();
            modality = "auto";
        } else if (type == "modality") {
            if (engine) code = rt_engine_set_optical_modality_mode(engine, mode.c_str());
            if (code >= 0) modality = mode;
        } else if (type == "audio_mute") {
            bool muted;
            try { muted = json_bool(json, "muted", config.audio_mute); }
            catch (const std::invalid_argument& e) { return fail(e.what()); }
            if (engine) code = rt_engine_set_audio_muted(engine, muted);
            if (code >= 0) config.audio_mute = muted;
        } else if (type == "stream_codec") {
            if (engine) code = rt_engine_set_stream_codec(engine, stream_codec.c_str());
            if (code >= 0) config.stream_codec = stream_codec;
        } else if (!engine || (state != "running" && state != "paused")) {
            return fail("engine is not active");
        } else if (type == "keyframe") {
            code = rt_engine_request_keyframe(engine);
        } else if (type == "pause") {
            code = rt_engine_pause(engine);
            if (code >= 0) state = "paused";
        } else if (type == "resume") {
            code = rt_engine_resume(engine);
            if (code >= 0) state = "running";
        } else if (type == "step") {
            if (state != "paused") return fail("pause before stepping");
            code = rt_engine_step(engine);
        } else if (type == "config") {
            code = rt_engine_set_stream_codec(engine, stream_codec.c_str());
            if (code >= 0) config.stream_codec = stream_codec;
            const auto model = precision == "int8_qdq" ? int8_model() : std::filesystem::path(config.model);
            if (state == "running") code = rt_engine_pause(engine);
            if (code >= 0) code = rt_engine_set_model(engine, model.string().c_str());
            if (code >= 0) active_model = precision;
            if (state == "running") {
                const auto resumed = rt_engine_resume(engine);
                if (code >= 0) code = resumed;
            }
        } else {
            return fail("unknown command");
        }
        if (code < 0) return fail(rt_engine_last_error(engine));
        if (code == RT_RC_ENDED) state = "finished";
        send_text(client, "{\"type\":\"ack\",\"action\":\"" + type + "\",\"state\":\"" + state +
                          "\",\"audio_muted\":" + (config.audio_mute ? "true" : "false") +
                          ",\"stream_codec\":\"" + config.stream_codec + "\",\"model_precision\":\"" + active_model + "\",\"optical_modality\":\"" + modality + "\"}");
        send_status();
    }

    bool send_binary_packet(const RtPacketView& packet) {
        std::array<std::uint8_t, 10> header{};
        std::size_t header_size = 2;
        header[0] = 0x82;
        if (static_cast<std::uint64_t>(packet.size_bytes) < 126) {
            header[1] = static_cast<std::uint8_t>(packet.size_bytes);
        } else if (static_cast<std::uint64_t>(packet.size_bytes) <= 0xffff) {
            header[1] = 126;
            header[2] = static_cast<std::uint8_t>(packet.size_bytes >> 8);
            header[3] = static_cast<std::uint8_t>(packet.size_bytes);
            header_size = 4;
        } else {
            header[1] = 127;
            const std::uint64_t size = static_cast<std::uint64_t>(packet.size_bytes);
            for (int index = 0; index < 8; ++index) {
                header[2 + index] = static_cast<std::uint8_t>(size >> (56 - index * 8));
            }
            header_size = 10;
        }
        WSABUF buffers[2]{};
        buffers[0].buf = reinterpret_cast<char*>(header.data());
        buffers[0].len = static_cast<ULONG>(header_size);
        buffers[1].buf = reinterpret_cast<char*>(const_cast<std::uint8_t*>(packet.data));
        buffers[1].len = static_cast<ULONG>(packet.size_bytes);
        DWORD sent = 0;
        const int result = WSASend(client, buffers, 2, &sent, 0, nullptr, nullptr);
        if (result != 0 || !sent) return false;
        if (sent < header_size && !send_all(client, header.data() + sent, header_size - sent)) return false;
        const auto offset = sent > header_size ? sent - header_size : 0;
        return send_all(client, packet.data + offset, packet.size_bytes - offset);
    }

    void disconnect() {
        close_socket(client);
        receive_buffer.clear();
        fragments.clear();
        fragmented = false;
        destroy_engine();
    }

    void close_ws(std::uint16_t code) {
        const std::uint8_t payload[]{static_cast<std::uint8_t>(code >> 8), static_cast<std::uint8_t>(code)};
        const auto frame = encode_server_websocket_frame(8, payload, 2);
        send_all(client, frame.data(), frame.size());
        disconnect();
    }

    void process_frame(const WebSocketFrame& frame) {
        if (frame.opcode == 8 || frame.opcode == 9) {
            if (frame.opcode == 8 && !frame.payload.empty()) {
                if (frame.payload.size() == 1) return close_ws(1002);
                const int code = (frame.payload[0] << 8) | frame.payload[1];
                if (code < 1000 || code == 1004 || code == 1005 || code == 1006 ||
                    (code >= 1015 && code < 3000) || code >= 5000) return close_ws(1002);
                const auto* reason = reinterpret_cast<const char*>(frame.payload.data() + 2);
                if (!valid_utf8(reason, frame.payload.size() - 2)) return close_ws(1007);
            }
            const auto reply = encode_server_websocket_frame(frame.opcode == 8 ? 8 : 10,
                                                             frame.payload.data(), frame.payload.size());
            if (!send_all(client, reply.data(), reply.size()) || frame.opcode == 8) disconnect();
            return;
        }
        if (frame.opcode == 10) return;
        if ((frame.opcode == 0) != fragmented) return close_ws(1002);
        if (frame.opcode == 2) return close_ws(1003);
        if (fragments.size() + frame.payload.size() > kMaxWebSocketMessage) return close_ws(1009);
        fragments.append(frame.payload.begin(), frame.payload.end());
        fragmented = !frame.fin;
        if (fragmented) return;
        if (!valid_utf8(fragments.data(), fragments.size())) return close_ws(1007);
        handle_command(fragments);
        fragments.clear();
    }

    void consume_client_frames() {
        while (!receive_buffer.empty() && client != INVALID_SOCKET) {
            WebSocketFrame frame;
            std::size_t consumed = 0;
            const auto result = decode_client_websocket_frame(
                receive_buffer.data(), receive_buffer.size(), frame, consumed);
            if (result == WebSocketFrameDecodeResult::Incomplete) return;
            if (result == WebSocketFrameDecodeResult::Invalid) return close_ws(1002);
            receive_buffer.erase(receive_buffer.begin(), receive_buffer.begin() +
                                                   static_cast<std::ptrdiff_t>(consumed));
            process_frame(frame);
        }
    }

    void poll_engine() {
        if (client == INVALID_SOCKET || !engine || state == "finished" || state == "error") return;
        RtPacketView packet{};
        const int32_t code = rt_engine_poll_latest_packet(engine, &packet);
        if (code == RT_RC_NEW_FRAME) {
            if (!send_binary_packet(packet)) return disconnect();
            ++packets_sent;
        } else if (code == RT_RC_ENDED) {
            state = "finished";
            send_status();
        } else if (code < 0) {
            state = "error";
            const char* detail = rt_engine_last_error(engine);
            send_text(client, "{\"type\":\"error\",\"message\":\"" +
                json_escape(detail ? detail : "native poll error") + "\"}");
            send_status();
        }
    }

    void accept_http() {
        SOCKET socket = accept(listener, nullptr, nullptr);
        if (socket == INVALID_SOCKET) return;
        // Read only after WSAPoll. Bound synchronous writes, including borrowed RTFR data.
        u_long blocking = 0;
        const DWORD timeout = 1000;
        const BOOL enabled = TRUE;
        ioctlsocket(socket, FIONBIO, &blocking);
        setsockopt(socket, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
        setsockopt(socket, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&enabled), sizeof(enabled));
        for (auto& peer : http) {
            if (peer.socket != INVALID_SOCKET) continue;
            peer.socket = socket;
            peer.request.clear();
            peer.expires = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            peer.remaining = 0;
            peer.chunk_size = peer.chunk_sent = 0;
            return;
        }
        close_socket(socket);
    }

    void read_http(HttpPeer& peer) {
        char data[8192];
        const int n = recv(peer.socket, data, sizeof(data), 0);
        if (n <= 0) return close_http(peer);
        peer.request.append(data, n);
        if (peer.request.size() > kMaxHttpRequest) return close_http(peer);
        const auto end = peer.request.find("\r\n\r\n");
        if (end == std::string::npos) return;
        head_request = peer.request.starts_with("HEAD ");
        std::size_t body_size = 0;
        const auto length = request_header(peer.request, "Content-Length");
        if (!length.empty()) {
            const auto [ptr, error] = std::from_chars(length.data(), length.data() + length.size(), body_size);
            if (error != std::errc{} || ptr != length.data() + length.size() ||
                body_size > kMaxHttpRequest - (end + 4)) {
                send_http(peer.socket, 400, "text/plain", "Invalid Content-Length\n");
                return close_http(peer);
            }
        }
        if (!request_header(peer.request, "Transfer-Encoding").empty()) {
            send_http(peer.socket, 400, "text/plain", "Transfer-Encoding is unsupported\n");
            return close_http(peer);
        }
        if (peer.request.size() < end + 4 + body_size) return;
        handle_http(peer.socket, std::string_view(peer.request).substr(0, end + 4 + body_size));
        if (peer.clip) { peer.request.clear(); return; }
        if (client != peer.socket) return close_http(peer);
        peer.socket = INVALID_SOCKET;
        receive_buffer.assign(peer.request.begin() + end + 4, peer.request.end());
        consume_client_frames();
    }

    void loop() {
        while (!stop_requested.load()) {
            WSAPOLLFD fds[2 + std::tuple_size_v<decltype(http)>]{};
            ULONG count = 0;
            fds[count++] = {listener, POLLRDNORM, 0};
            if (client != INVALID_SOCKET) fds[count++] = {client, POLLRDNORM, 0};
            for (auto& peer : http) {
                if (peer.socket == INVALID_SOCKET) continue;
                if (std::chrono::steady_clock::now() >= peer.expires) close_http(peer);
                else fds[count++] = {peer.socket, static_cast<SHORT>(peer.clip ? POLLWRNORM : POLLRDNORM), 0};
            }
            const int timeout_ms = state == "running" ? 2 : 50;
            if (WSAPoll(fds, count, timeout_ms) == SOCKET_ERROR) break;
            try {
                for (ULONG i = 1; i < count; ++i) {
                    if (!fds[i].revents) continue;
                    if (fds[i].fd == client) {
                        std::uint8_t data[8192];
                        const int n = recv(client, reinterpret_cast<char*>(data), sizeof(data), 0);
                        if (n <= 0) disconnect();
                        else {
                            receive_buffer.insert(receive_buffer.end(), data, data + n);
                            consume_client_frames();
                        }
                    } else {
                        for (auto& peer : http) {
                            if (peer.socket == fds[i].fd) {
                                if (fds[i].revents & (POLLERR | POLLHUP | POLLNVAL)) close_http(peer);
                                else if (peer.clip) write_clip_chunk(peer);
                                else read_http(peer);
                                break;
                            }
                        }
                    }
                }
                if (fds[0].revents & POLLRDNORM) accept_http();
                poll_engine();
            } catch (const std::exception&) {
                if (client != INVALID_SOCKET) close_ws(1011);
            }
        }
        for (auto& peer : http) close_http(peer);
        disconnect();
        close_socket(listener);
        running_flag.store(false);
        WSACleanup();
    }

    bool initialize(std::string& error) {
        if (config.enhance_vascular != "auto" && config.enhance_vascular != "on" && config.enhance_vascular != "off") {
            error = "enhance_vascular must be auto, on or off";
            return false;
        }
        if (config.port < 1 || config.port > 65535) {
            error = "port must be in [1, 65535]";
            return false;
        }
        WSADATA data{};
        if (WSAStartup(MAKEWORD(2, 2), &data) != 0) {
            error = "WSAStartup failed";
            return false;
        }
        listener = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (listener == INVALID_SOCKET) {
            error = "socket creation failed";
            WSACleanup();
            return false;
        }
        BOOL exclusive = TRUE;
        setsockopt(listener, SOL_SOCKET, SO_EXCLUSIVEADDRUSE,
                   reinterpret_cast<const char*>(&exclusive), sizeof(exclusive));
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = htons(static_cast<u_short>(config.port));
        if (bind(listener, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == SOCKET_ERROR ||
            listen(listener, 4) == SOCKET_ERROR) {
            error = "unable to bind or listen on port " + std::to_string(config.port);
            close_socket(listener);
            WSACleanup();
            return false;
        }
        u_long non_blocking = 1;
        ioctlsocket(listener, FIONBIO, &non_blocking);
        return true;
    }

    void stop() noexcept {
        stop_requested.store(true, std::memory_order_release);
        if (thread.joinable() && thread.get_id() != std::this_thread::get_id()) thread.join();
        running_flag.store(false, std::memory_order_release);
    }
};

EmbeddedWsServer::EmbeddedWsServer(EmbeddedWsServerConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}

EmbeddedWsServer::~EmbeddedWsServer() = default;

bool EmbeddedWsServer::start(std::string* error) {
    if (impl_->running_flag.load(std::memory_order_acquire)) return true;
    std::string detail;
    if (!impl_->initialize(detail)) {
        if (error) *error = detail;
        return false;
    }
    impl_->stop_requested.store(false, std::memory_order_release);
    impl_->running_flag.store(true, std::memory_order_release);
    try {
        impl_->thread = std::thread([this] { guard_native_faults([this] { impl_->loop(); }); });
    } catch (const std::exception& exception) {
        close_socket(impl_->listener);
        WSACleanup();
        impl_->stop();
        if (error) *error = exception.what();
        return false;
    }
    return true;
}

void EmbeddedWsServer::wait() {
    if (impl_->thread.joinable()) impl_->thread.join();
}

void EmbeddedWsServer::stop() noexcept { impl_->stop(); }

bool EmbeddedWsServer::running() const noexcept {
    return impl_->running_flag.load(std::memory_order_acquire);
}

}  // namespace rt

#else

#include <stdexcept>

namespace rt {

std::string websocket_accept_key(const std::string&) { return {}; }
WebSocketFrameDecodeResult decode_client_websocket_frame(
    const std::uint8_t*, std::size_t, WebSocketFrame&, std::size_t&, std::string*) {
    return WebSocketFrameDecodeResult::Invalid;
}
std::vector<std::uint8_t> encode_server_websocket_frame(
    std::uint8_t, const std::uint8_t*, std::size_t) { return {}; }

struct EmbeddedWsServer::Impl {};
EmbeddedWsServer::EmbeddedWsServer(EmbeddedWsServerConfig) : impl_(std::make_unique<Impl>()) {}
EmbeddedWsServer::~EmbeddedWsServer() = default;
bool EmbeddedWsServer::start(std::string* error) {
    if (error) *error = "embedded WebSocket server requires Windows Winsock2";
    return false;
}
void EmbeddedWsServer::wait() {}
void EmbeddedWsServer::stop() noexcept {}
bool EmbeddedWsServer::running() const noexcept { return false; }

}  // namespace rt

#endif
