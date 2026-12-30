#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace pixvqa {

// Values read from config/learned_metrics.local.toml (see docs/LEARNED_METRICS.md).
struct LearnedConfig {
  std::string path;
  std::string python;
  std::string adapter_path;
  std::string extra_path;
  std::string cvvdp_python;
  std::string cvvdp_executable;
  std::string nr_python;
  std::string nr_repository;
  std::string nr_checkpoint;
  std::string nr_profile;
  std::string simplevqa_python;
  std::string simplevqa_repository;
  std::string simplevqa_checkpoint;
  std::string hdr_chipqa_feature_python;
  std::string hdr_chipqa_inference_python;
  std::string hdr_chipqa_repository;
};

namespace learned_config {

inline void trim_ascii_space(std::string& s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
}

inline bool parse_toml_string(const std::string& line, size_t& i, std::string& out) {
  const char quote = line[i++];
  out.clear();
  while (i < line.size()) {
    const char c = line[i++];
    if (c == quote) return true;
    if (quote == '"' && c == '\\') {
      if (i >= line.size()) return false;
      const char e = line[i++];
      if (e == '"' || e == '\\') out.push_back(e);
      else if (e == 'n') out.push_back('\n');
      else if (e == 't') out.push_back('\t');
      else return false;
    } else {
      out.push_back(c);
    }
  }
  return false;
}

// Values without '/' are commands looked up on PATH. "~/" is $HOME. Other
// relative paths are relative to the configuration file's directory.
inline std::string resolve_config_path(const std::string& value, const std::string& config_dir) {
  namespace fs = std::filesystem;
  const auto path = fs::u8path(value);
  if (!path.has_parent_path() || path.is_absolute()) return value;
  if (value.compare(0, 2, "~/") == 0) {
    const char* home = std::getenv("HOME");
    return home ? std::string(home) + value.substr(1) : value;
  }
  std::string rel = value;
  while (rel.compare(0, 2, "./") == 0) rel.erase(0, 2);
  return rel.empty() ? config_dir : (fs::u8path(config_dir) / fs::u8path(rel)).u8string();
}

// A TOML subset: comments, [section] tables, and key = "string" or 'string'.
inline bool load_learned_config(const std::string& path, LearnedConfig& config) {
  std::ifstream in(std::filesystem::u8path(path));
  if (!in) {
    std::fprintf(stderr, "pixvqa: cannot read learned-metric config %s\n", path.c_str());
    return false;
  }
  config = LearnedConfig();
  config.path = path;
  const auto parent = std::filesystem::u8path(path).parent_path();
  const std::string dir = parent.empty() ? "." : parent.u8string();
  std::string section;
  std::vector<std::string> seen;
  std::string line;
  int line_no = 0;
  auto bad = [&](const std::string& why) {
    std::fprintf(stderr, "pixvqa: %s:%d: %s\n", path.c_str(), line_no, why.c_str());
    return false;
  };
  while (std::getline(in, line)) {
    ++line_no;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    size_t i = 0;
    while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
    if (i >= line.size() || line[i] == '#') continue;
    if (line[i] == '[') {
      const size_t close = line.find(']', i);
      if (close == std::string::npos) return bad("unterminated [section]");
      section = line.substr(i + 1, close - i - 1);
      trim_ascii_space(section);
      std::string rest = line.substr(close + 1);
      trim_ascii_space(rest);
      if (!rest.empty() && rest[0] != '#') return bad("unexpected text after [section]");
      if (section != "learned" && section != "cvvdp" && section != "cvqa-hdr-nr" &&
          section != "simplevqa" && section != "hdr-chipqa")
        return bad(
            "unknown section [" + section +
            "] (expected [learned], [cvvdp], [cvqa-hdr-nr], [simplevqa], or [hdr-chipqa])");
      continue;
    }
    const size_t eq = line.find('=', i);
    if (eq == std::string::npos) return bad("expected key = \"value\"");
    std::string key = line.substr(i, eq - i);
    trim_ascii_space(key);
    size_t v = eq + 1;
    while (v < line.size() && (line[v] == ' ' || line[v] == '\t')) ++v;
    if (v >= line.size() || (line[v] != '"' && line[v] != '\''))
      return bad("only quoted string values are supported");
    std::string value;
    if (!parse_toml_string(line, v, value)) return bad("malformed string value");
    while (v < line.size() && (line[v] == ' ' || line[v] == '\t')) ++v;
    if (v < line.size() && line[v] != '#') return bad("unexpected text after value");
    if (section.empty()) return bad("keys must be inside a section");
    const std::string full = section + "." + key;
    if (std::find(seen.begin(), seen.end(), full) != seen.end()) return bad("duplicate key " + full);
    seen.push_back(full);
    std::string* slot = nullptr;
    if (full == "learned.python") slot = &config.python;
    else if (full == "learned.adapter_path") slot = &config.adapter_path;
    else if (full == "learned.path") slot = &config.extra_path;
    else if (full == "cvvdp.python") slot = &config.cvvdp_python;
    else if (full == "cvvdp.executable") slot = &config.cvvdp_executable;
    else if (full == "cvqa-hdr-nr.python") slot = &config.nr_python;
    else if (full == "cvqa-hdr-nr.repository") slot = &config.nr_repository;
    else if (full == "cvqa-hdr-nr.checkpoint") slot = &config.nr_checkpoint;
    else if (full == "cvqa-hdr-nr.profile") slot = &config.nr_profile;
    else if (full == "simplevqa.python") slot = &config.simplevqa_python;
    else if (full == "simplevqa.repository") slot = &config.simplevqa_repository;
    else if (full == "simplevqa.checkpoint") slot = &config.simplevqa_checkpoint;
    else if (full == "hdr-chipqa.feature_python") slot = &config.hdr_chipqa_feature_python;
    else if (full == "hdr-chipqa.inference_python") slot = &config.hdr_chipqa_inference_python;
    else if (full == "hdr-chipqa.repository") slot = &config.hdr_chipqa_repository;
    else return bad("unknown key " + full);
    *slot = resolve_config_path(value, dir);
  }
  return true;
}

}  // namespace learned_config
}  // namespace pixvqa
