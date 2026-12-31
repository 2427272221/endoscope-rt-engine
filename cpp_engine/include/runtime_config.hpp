#pragma once
#include "rt_c_api.h"
#include <charconv>
#include <cmath>
#include <stdexcept>
#include <string_view>

namespace rt {
inline int parse_privacy_mode(std::string_view value) {
    if (value == "vignette") return RT_PRIVACY_VIGNETTE;
    if (value == "frosted") return RT_PRIVACY_FROSTED;
    if (value == "solid") return RT_PRIVACY_SOLID;
    if (value == "off") return RT_PRIVACY_OFF;
    throw std::invalid_argument("--privacy-mode must be vignette, frosted, solid or off");
}

inline int parse_hud_style(std::string_view value) {
    if (value == "precision") return RT_HUD_PRECISION;
    if (value == "classic") return RT_HUD_CLASSIC;
    throw std::invalid_argument("--hud-style must be precision or classic");
}

inline bool merge_runtime_config(RtRuntimeConfig& current, const RtRuntimeConfig& patch) noexcept {
    if (patch.mask & ~31u) return false;
    auto next = current;
    if (patch.mask & RT_CONFIG_CONF_THRESHOLD) next.conf_threshold = patch.conf_threshold;
    if (patch.mask & RT_CONFIG_ABR_MIN_KBPS) next.abr_min_kbps = patch.abr_min_kbps;
    if (patch.mask & RT_CONFIG_ABR_MAX_KBPS) next.abr_max_kbps = patch.abr_max_kbps;
    if (patch.mask & RT_CONFIG_BURN_OSD) next.burn_osd = patch.burn_osd;
    if (patch.mask & RT_CONFIG_PIP_ENABLED) next.pip_enabled = patch.pip_enabled;
    if (!std::isfinite(next.conf_threshold) || next.conf_threshold < 0 || next.conf_threshold > 1 ||
        next.abr_min_kbps < 64 || next.abr_max_kbps > 100000 || next.abr_min_kbps > next.abr_max_kbps ||
        (next.burn_osd != 0 && next.burn_osd != 1) ||
        (next.pip_enabled < -1 || next.pip_enabled > 1) ||
        ((patch.mask & RT_CONFIG_PIP_ENABLED) && patch.pip_enabled == -1)) return false;
    next.mask = 31u;
    current = next;
    return true;
}
inline bool runtime_pip_enabled(const RtRuntimeConfig& config) noexcept {
    return config.pip_enabled < 0 ? config.burn_osd != 0 : config.pip_enabled != 0;
}

// Strict flat JSON object: reject unknown/duplicate fields and trailing input.
inline RtRuntimeConfig parse_runtime_config_json(std::string_view text) {
    RtRuntimeConfig result{};
    const auto invalid = [] { throw std::invalid_argument("invalid runtime configuration JSON"); };
    const auto space = [&] { while (!text.empty() && (text.front() == ' ' || text.front() == '\r' ||
        text.front() == '\n' || text.front() == '\t')) text.remove_prefix(1); };
    space();
    if (text.empty() || text.front() != '{') invalid();
    text.remove_prefix(1);
    space();
    if (!text.empty() && text.front() == '}') { text.remove_prefix(1); space(); if (!text.empty()) invalid(); return result; }
    for (;;) {
        space();
        if (text.empty() || text.front() != '"') invalid();
        text.remove_prefix(1);
        const auto quote = text.find('"');
        if (quote == std::string_view::npos) invalid();
        const auto key = text.substr(0, quote);
        text.remove_prefix(quote + 1);
        space();
        if (text.empty() || text.front() != ':') invalid();
        text.remove_prefix(1);
        space();
        const auto end = text.find_first_of(",} \t\r\n");
        const auto token = text.substr(0, end);
        if (token.empty()) invalid();
        unsigned bit = 0;
        if (key == "conf_threshold") bit = RT_CONFIG_CONF_THRESHOLD;
        else if (key == "abr_min_kbps") bit = RT_CONFIG_ABR_MIN_KBPS;
        else if (key == "abr_max_kbps") bit = RT_CONFIG_ABR_MAX_KBPS;
        else if (key == "burn_osd") bit = RT_CONFIG_BURN_OSD;
        else if (key == "pip_enabled") bit = RT_CONFIG_PIP_ENABLED;
        else invalid();
        if (result.mask & bit) invalid();
        const bool flag = bit == RT_CONFIG_BURN_OSD || bit == RT_CONFIG_PIP_ENABLED;
        if (!(flag && (token == "true" || token == "false"))) {
            std::size_t i = token.front() == '-' ? 1 : 0;
            const auto digit = [&](std::size_t at) { return at < token.size() && token[at] >= '0' && token[at] <= '9'; };
            if (!digit(i)) invalid();
            if (token[i] == '0') ++i;
            else while (digit(i)) ++i;
            if (i < token.size() && token[i] == '.') {
                if (!digit(++i)) invalid();
                while (digit(i)) ++i;
            }
            if (i < token.size() && (token[i] == 'e' || token[i] == 'E')) {
                ++i;
                if (i < token.size() && (token[i] == '+' || token[i] == '-')) ++i;
                if (!digit(i)) invalid();
                while (digit(i)) ++i;
            }
            if (i != token.size()) invalid();
        }
        if (bit == RT_CONFIG_CONF_THRESHOLD) {
            const auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), result.conf_threshold);
            if (ec != std::errc{} || ptr != token.data() + token.size() || !std::isfinite(result.conf_threshold)) invalid();
        } else {
            int value = 0;
            if ((bit == RT_CONFIG_BURN_OSD || bit == RT_CONFIG_PIP_ENABLED) && (token == "true" || token == "false"))
                value = token == "true";
            else {
                const auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), value);
                if (ec != std::errc{} || ptr != token.data() + token.size()) invalid();
            }
            if (bit == RT_CONFIG_ABR_MIN_KBPS) result.abr_min_kbps = value;
            else if (bit == RT_CONFIG_ABR_MAX_KBPS) result.abr_max_kbps = value;
            else if (bit == RT_CONFIG_BURN_OSD) result.burn_osd = value;
            else result.pip_enabled = value;
        }
        result.mask |= bit;
        text.remove_prefix(token.size());
        space();
        if (text.empty()) invalid();
        const auto delimiter = text.front();
        text.remove_prefix(1);
        if (delimiter == '}') break;
        if (delimiter != ',') invalid();
    }
    space();
    if (!text.empty()) invalid();
    return result;
}
} // namespace rt
