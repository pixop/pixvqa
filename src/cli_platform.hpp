#pragma once

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

namespace pixvqa::cli {

inline bool regular_file(const std::string& path) {
  std::error_code ec;
  return std::filesystem::is_regular_file(std::filesystem::u8path(path), ec);
}

inline FILE* open_input(const std::string& path) {
#ifdef _WIN32
  return _wfopen(std::filesystem::u8path(path).c_str(), L"rb");
#else
  return std::fopen(path.c_str(), "rb");
#endif
}

inline int set_environment(const char* key, const char* value) {
#ifdef _WIN32
  return _wputenv_s(std::filesystem::u8path(key).c_str(),
                    std::filesystem::u8path(value ? value : "").c_str());
#else
  return value ? setenv(key, value, 1) : unsetenv(key);
#endif
}

inline void extend_search_path(const char* key, const std::string& path, bool prepend) {
  if (path.empty()) return;
#ifdef _WIN32
  const auto* old = _wgetenv(std::filesystem::u8path(key).c_str());
  const std::string existing = old ? std::filesystem::path(old).u8string() : "";
  constexpr char separator = ';';
#else
  const auto* old = std::getenv(key);
  const std::string existing = old ? old : "";
  constexpr char separator = ':';
#endif
  std::string value = path;
  if (!existing.empty()) value = prepend ? path + separator + existing : existing + separator + path;
  set_environment(key, value.c_str());
}

}  // namespace pixvqa::cli
