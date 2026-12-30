#pragma once

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cmath>
#include <stdexcept>
#include <string_view>

namespace rt::clip_detail {
inline void json_space(std::string_view& text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    text.remove_prefix(first == std::string_view::npos ? text.size() : first);
}
inline std::string_view json_value(std::string_view& text, unsigned depth = 0) {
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
// Call only after validating the entire object with json_value.
inline std::string_view json_member(std::string_view object, std::string_view key) {
    if (object.empty() || object.front() != '{') return {};
    object.remove_prefix(1);
    for (;;) {
        json_space(object);
        if (object.empty() || object.front() == '}') return {};
        const auto name = json_value(object);
        json_space(object);
        object.remove_prefix(1);
        const auto value = json_value(object);
        if (name.size() == key.size() + 2 && name.substr(1, key.size()) == key) return value;
        json_space(object);
        if (object.front() == '}') return {};
        object.remove_prefix(1);
    }
}
inline double json_positive_number(std::string_view text) {
    if (text.empty()) return 0;
    double number = 0;
    const auto [ptr, error] = std::from_chars(text.data(), text.data() + text.size(), number);
    return error == std::errc{} && ptr == text.data() + text.size() && std::isfinite(number) && number > 0 ? number : 0;
}
}  // namespace rt::clip_detail
