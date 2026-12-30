#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace rt {
inline std::filesystem::path utf8_path(std::string_view text) {
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}
}  // namespace rt
