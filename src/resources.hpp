#pragma once

#include <filesystem>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace pixvqa::resources {
namespace fs = std::filesystem;

// Resolve the executable itself, including when invoked through a symlink.
// Keep Windows paths wide until the boundary with PixVQA's UTF-8 options.
inline fs::path executable_directory() {
  std::error_code ec;
#if defined(_WIN32)
  std::vector<wchar_t> path(512);
  for (;;) {
    const auto len = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (!len) return {};
    if (len < path.size()) return fs::canonical(fs::path(path.data(), path.data() + len), ec).parent_path();
    if (path.size() >= 32768) return {};
    path.resize(path.size() * 2);
  }
#elif defined(__APPLE__)
  uint32_t len = 0;
  _NSGetExecutablePath(nullptr, &len);
  if (!len) return {};
  std::vector<char> path(len);
  if (_NSGetExecutablePath(path.data(), &len) != 0) return {};
  return fs::canonical(path.data(), ec).parent_path();
#else
  return fs::canonical("/proc/self/exe", ec).parent_path();
#endif
}

// Only installed and source-tree locations. Never look for implicit models
// or learned-adapter configuration in the working directory.
inline std::string locate_beside_executable(const std::string& relative) {
  const auto dir = executable_directory();
  if (dir.empty()) return {};
  const auto parent = dir.parent_path();
  const auto rel = fs::u8path(relative);
  std::error_code ec;
  const auto installed = parent / "share" / "pixvqa" / rel;
  if (fs::exists(installed, ec)) return installed.u8string();
  const auto checkout = parent.filename() == "build" ? parent.parent_path() : parent;
  const auto candidate = checkout / rel;
  return fs::exists(candidate, ec) ? candidate.u8string() : std::string{};
}

}  // namespace pixvqa::resources
