#include "frame_model.hpp"

#include "pixvqa/cpu_dispatch.hpp"
#include "pixvqa/fipc_sequence.hpp"
#include "pixvqa/hdr.hpp"
#include "pixvqa/thread_pool.hpp"
#include "resources.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <optional>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace pixvqa {
namespace {

namespace fs = std::filesystem;
using fipc::Record;
using Kind = FrameModel::Kind;
using fipc::require;
using std::to_string;

const char* model_name(Kind kind) {
  switch (kind) {
    case Kind::Simple: return "simplevqa";
    case Kind::Cvvdp: return "cvvdp";
    case Kind::Chipqa: return "hdr-chipqa";
    default: return "cvqa-hdr-nr";
  }
}

std::string environment(const char* key) {
#ifdef _WIN32
  const auto* value = _wgetenv(fs::u8path(key).c_str());
  return value ? fs::path(value).u8string() : "";
#else
  const char* value = std::getenv(key);
  return value ? value : "";
#endif
}

bool regular(const std::string& path) {
  std::error_code ec;
  return fs::is_regular_file(fs::u8path(path), ec);
}

// Like the CLI, honor an explicitly configured interpreter, then PATH.
// Never let the OS choose Python from the directory containing the videos.
std::string interpreter(const LearnedConfig& config, const char* key, const std::string& configured) {
  std::string name = environment(key);
  if (name.empty()) name = configured;
  if (name.empty()) name = config.python;
#ifdef _WIN32
  constexpr char separator = ';';
  if (name.empty()) name = "python";
  if (!fs::u8path(name).has_extension()) name += ".exe";
#else
  constexpr char separator = ':';
  if (name.empty()) name = "python3";
#endif
  const auto python = fs::u8path(name);
  if (python.has_parent_path()) return fs::absolute(python).u8string();
  std::istringstream paths(config.extra_path + separator + environment("PATH"));
  std::string dir;
  while (std::getline(paths, dir, separator)) {
    if (!fs::u8path(dir).is_absolute()) continue;
    const auto candidate = (fs::u8path(dir) / python).u8string();
    if (!regular(candidate)) continue;
#ifndef _WIN32
    if (access(candidate.c_str(), X_OK)) continue;
#endif
    return candidate;
  }
  return {};
}

std::string configure(std::vector<std::string>& command, Kind kind, const FrameModelConfig& settings) {
  if (!settings.error.empty()) return settings.error;
  const std::string unset = kind == Kind::Cvqa ? "cvqa-not-configured" : std::string(model_name(kind)) + "-not-configured";
  if (settings.adapter.empty()) return unset;
  using resources::locate_beside_executable;
  const auto& config = settings.learned;
  const auto root = fs::u8path(config.path).parent_path();
  const auto launch = [&](const char* package, const char* env, const std::string& configured) -> std::string {
    const auto script = (fs::u8path(settings.adapter) / package / "frame_ipc.py").u8string();
    if (!regular(script)) return "missing-adapter";
    const auto python = interpreter(config, env, configured);
    if (!regular(python)) return "missing-python";
    command = {python, "-E", "-B", script};
    return {};
  };
  if (kind == Kind::Cvvdp) {
    if (config.cvvdp_python.empty() && config.python.empty() && environment("PIXVQA_CVVDP_PYTHON").empty()) return unset;
    return launch("pixvqa_cvvdp", "PIXVQA_CVVDP_PYTHON", config.cvvdp_python);
  }
  if (kind == Kind::Chipqa) {
    auto inference = environment("PIXVQA_HDR_CHIPQA_INFERENCE_PYTHON");
    if (inference.empty()) inference = config.hdr_chipqa_inference_python;
    if (inference.empty()) return unset;
    const auto python = interpreter(config, "PIXVQA_HDR_CHIPQA_INFERENCE_PYTHON", inference);
    if (!regular(python)) return "missing-python";
    const auto repo = config.hdr_chipqa_repository.empty() ? locate_beside_executable("deps/hdr_chipqa")
                                                           : (root / fs::u8path(config.hdr_chipqa_repository)).u8string();
    if (repo.empty() || !regular((fs::u8path(repo) / "hdr_chipqa.py").u8string())) return "missing-repository";
    const auto status = launch("pixvqa_hdr_chipqa", "PIXVQA_HDR_CHIPQA_FEATURE_PYTHON", config.hdr_chipqa_feature_python);
    if (!status.empty()) return status;
    command.insert(command.end(), {"--repository", repo, "--inference", python});
    return {};
  }

  const bool simple = kind == Kind::Simple;
  auto repo = simple ? config.simplevqa_repository : config.nr_repository;
  if (repo.empty()) repo = locate_beside_executable(simple ? "deps/SimpleVQA" : "deps/CompressedVQA-HDR");
  if (repo.empty()) return unset;
  auto relative = [&](const std::string& entry, const char* fallback) {
    return entry.empty() ? (fs::u8path(repo) / fallback).u8string() : (root / fs::u8path(entry)).u8string();
  };
  repo = relative(repo, "");
  const auto checkpoint = simple ? relative(config.simplevqa_checkpoint, "ckpts/UGC_BVQA_model.pth")
                                 : relative(config.nr_checkpoint, "NR_HDR_VQA.pth");
  const auto profile = relative(config.nr_profile, "NR_HDR_VQA.npy");
  const auto source = simple ? "test_demo.py" : "NR/NR_model.py";
  if (!regular((fs::u8path(repo) / source).u8string())) return "missing-repository";
  if (!regular(checkpoint)) return "missing-checkpoint";
  if (!simple && !regular(profile)) return "missing-profile";
  const auto status = simple ? launch("pixvqa_simplevqa", "PIXVQA_SIMPLEVQA_PYTHON", config.simplevqa_python)
                             : launch("pixvqa_cvqahdr", "PIXVQA_CVQAHDR_PYTHON", config.nr_python);
  if (!status.empty()) return status;
  command.insert(command.end(), {"--repository", repo, "--checkpoint", checkpoint});
  if (!simple) command.insert(command.end(), {"--profile", profile});
  return {};
}

Record error(const std::string& reason) { return {"ERROR", {{"reason", reason}}}; }

void memory(const Record& response) {
  response.integer("rss");
  require(response.integer("allocated") <= response.integer("reserved"), "invalid device memory");
}

// The private backend returns bounded batches, then the original pooled
// VALUE. Require a contiguous trace of exactly the precomputed length.
Record read_logits(ModelPipe& pipe, std::vector<float>& logits) {
  size_t next = 0;
  for (;;) {
    auto record = fipc::parse(pipe.line());
    if (record.op == "ERROR") return record;
    if (record.op != "LOGITS") {
      require(next == logits.size(), "incomplete backend trace");
      return record;
    }
    record.check("LOGITS", {"offset", "values"});
    require(record.integer("offset") == next, "unexpected backend batch");
    std::istringstream input(record.get("values"));
    input.imbue(std::locale::classic());
    for (size_t i = 0;; ++i) {
      require(i < 64 && next < logits.size(), "excess backend predictions");
      auto& value = logits[next++];
      input >> std::noskipws >> value;
      require(input && std::isfinite(value), "invalid backend prediction");
      if (input.eof()) break;
      require(input.get() == ',', "invalid backend separator");
    }
  }
}

const char* device_name(FrameDevice device) {
  switch (device) {
    case FrameDevice::Auto: return "auto";
    case FrameDevice::Cpu: return "cpu";
    case FrameDevice::Cuda: return "cuda";
    case FrameDevice::Mps: return "mps";
    case FrameDevice::Unsupported: break;
  }
  throw std::invalid_argument("unsupported device");
}

// MPS is opt-in. Neither auto nor the CUDA alias gpu may bind an MPS session.
bool matches_device(FrameDevice requested, const Record& info) {
  const auto& device = info.get("device");
  if (device == "mps") return requested == FrameDevice::Mps && info.get("fallback") == "none";
  if (device == "cuda") return requested == FrameDevice::Auto || requested == FrameDevice::Cuda;
  return device == "cpu" && (requested == FrameDevice::Auto || requested == FrameDevice::Cpu);
}

bool backend_error(const Record& reply) {
  if (reply.op != "ERROR") return false;
  reply.check("ERROR", {"reason"});
  require(reply.get("reason").size() <= 80, "invalid backend error");
  return true;
}

Record validate_load(Record reply, Kind kind, FrameDevice requested) {
  if (backend_error(reply)) return reply;
  const auto* asset = kind == Kind::Simple ? "backbone" : kind == Kind::Chipqa ? "scaler" : "profile";
  if (kind == Kind::Cvvdp) reply.check("LOADED", {"device", "fallback", "revision", "rss", "allocated", "reserved"});
  else reply.check("LOADED", {"device", "fallback", "revision", "checkpoint", asset, "rss", "allocated", "reserved"});
  require(reply.get("fallback").size() <= 80, "invalid fallback reason");
  require(matches_device(requested, reply), "unexpected learned device");
  for (const auto* key : {"revision", "checkpoint", asset}) {
    if (kind == Kind::Cvvdp && std::string(key) != "revision") continue;
    const auto& hash = reply.get(key);
    require(hash.size() == (std::string(key) == "revision" ? 40 : 64) &&
            hash.find_first_not_of("0123456789abcdef") == std::string::npos, "invalid model identifier");
  }
  memory(reply);
  return reply;
}

Record validate_value(Record reply, Kind kind, uint64_t mos_height = 0) {
  if (backend_error(reply)) return reply;
  if (kind != Kind::Cvqa) reply.check("VALUE", {"value", "rss", "allocated", "reserved"});
  else if (mos_height && reply.fields.count("estimated-mos"))
    reply.check("VALUE", {"raw", "value", "rss", "allocated", "reserved", "estimated-mos", "mos-method", "mos-version"});
  else reply.check("VALUE", {"raw", "value", "rss", "allocated", "reserved"});
  for (const auto* key : {"raw", "value"}) {
    if (kind != Kind::Cvqa && std::string(key) == "raw") continue;
    require(reply.get(key).size() <= 64, "oversized learned value");
    std::istringstream input(reply.get(key));
    input.imbue(std::locale::classic());
    double number;
    input >> std::noskipws >> number;
    require(input && input.eof() && std::isfinite(number), "nonfinite learned result");
  }
  if (reply.fields.count("estimated-mos")) {
    std::istringstream input(reply.get("estimated-mos"));
    input.imbue(std::locale::classic());
    double estimate;
    input >> std::noskipws >> estimate;
    // Preserve a valid CVQA pool if the optional calibration is damaged.
    if (!(input && input.eof() && estimate >= 1 && estimate <= 5 &&
          reply.get("mos-method") == fipc::cvqa_mos_method(mos_height) &&
          reply.get("mos-version") != "none" && reply.get("mos-version").size() <= 96)) {
      for (const auto* key : {"estimated-mos", "mos-method", "mos-version"}) reply.fields.erase(key);
    }
  }
  memory(reply);
  return reply;
}

// Preserve code values, including native PQ. HLG uses the same scene
// luminance OOTF and PQ rendering as the M2 reference vectors.
std::vector<uint8_t> rgb8(const uint8_t* src, size_t stride, const fipc::Picture& p, int threads) {
  const size_t width = p.nr.w, row = width * 3;
  std::vector<uint8_t> result(row * p.nr.h);
  std::optional<HdrRgb48> hlg;
  if (p.transfer == "hlg") hlg.emplace(HdrTransfer::Hlg, p.peak, p.gamma);
  const auto read16 = [](const uint8_t* v) { return static_cast<uint16_t>(v[0] | (v[1] << 8)); };
  PersistentFor::instance().run(threads ? threads : std::min(logical_processors(), 8), 0, p.nr.h, [&](int first, int end) {
    for (int y = first; y < end; ++y) {
      auto* out = result.data() + row * y;
      const auto* in = src + stride * y;
      if (p.rgb_depth == 8) {
        std::copy_n(in, row, out);
        continue;
      }
      for (size_t x = 0; x < width; ++x, in += 6, out += 3) {
        HdrRgb48::Codes rgb{read16(in), read16(in + 2), read16(in + 4)};
        if (hlg) {
          const auto pq = hlg->pq8(rgb);
          std::copy(pq.begin(), pq.end(), out);
        } else {
          for (int c = 0; c < 3; ++c) out[c] = static_cast<uint8_t>((rgb[c] + 128) / 257);
        }
      }
    }
  });
  return result;
}

}  // namespace

FrameModelConfig::FrameModelConfig() {
  using resources::locate_beside_executable;
  try {
    const auto seconds = environment("PIXVQA_FRAME_IDLE_SECONDS");
    if (!seconds.empty()) idle_seconds = static_cast<int>(fipc::number(seconds, 86400));
    auto path = environment("PIXVQA_LEARNED_CONFIG");
    if (path == "none") return;
    if (path.empty()) path = locate_beside_executable("config/learned_metrics.local.toml");
    if (!path.empty() && !learned_config::load_learned_config(fs::absolute(fs::u8path(path)).u8string(), learned)) {
      error = "invalid-learned-config";
      return;
    }
    const auto root = fs::u8path(learned.path).parent_path();
    adapter = learned.adapter_path.empty() ? locate_beside_executable("python")
                                           : (root / fs::u8path(learned.adapter_path)).u8string();
    if (adapter.empty()) error = "missing-adapter";
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pixvqa: %s\n", e.what());
    error = "invalid-learned-config";
  }
}

FrameModel::FrameModel(Kind kind, const FrameModelConfig& config) : kind_(kind), idle_seconds_(config.idle_seconds) {
  try {
    setup_error_ = configure(command_, kind_, config);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pixvqa %s: %s\n", model_name(kind_), e.what());
    setup_error_ = "invalid-learned-config";
  }
}

Record FrameModel::activate(FrameDevice requested, int threads) {
  current_ = nullptr;
  if (requested == FrameDevice::Unsupported) return error("unsupported-device");
  if (!configured()) return error(setup_error_);

  for (auto* candidate : {&cuda_, &cpu_, &mps_}) {
    if (!candidate->pipe || !matches_device(requested, candidate->info)) continue;
    if (requested == FrameDevice::Auto && !candidate->auto_reuse) continue;
    if (!candidate->pipe->deadline(0)) continue;
    const bool changed = candidate->threads != threads;
    if (changed && candidate->thread_control == ThreadControl::LaunchOnly) {
      // A legacy adapter can honor a new budget only on process startup.
      candidate->pipe.reset();
      continue;
    }
    current_ = candidate;
    if (changed && candidate->thread_control == ThreadControl::Reconfigure) {
      const auto ack = request_ack("THREADS " + to_string(threads) + "\n");
      if (ack.op == "ERROR") {
        candidate->pipe.reset();
        current_ = nullptr;
        return ack;
      }
    }
    current_->threads = threads;
    auto reply = current_->info;
    reply.fields["warm"] = "yes";
    if (requested != FrameDevice::Auto) reply.fields["fallback"] = "none";
    return reply;
  }

  std::unique_ptr<ModelPipe> pipe;
  try {
    auto args = command_;
    args.insert(args.end(), {"--device", device_name(requested), "--threads", to_string(threads)});
    pipe = std::make_unique<ModelPipe>(std::move(args), 90);
    auto reply = fipc::parse(pipe->line());
    // Older adapters do not say whether forced CPU is also the auto choice.
    // Ask them to resolve auto afresh. Never infer eligibility from diagnostics.
    // ChipQA takes its side's share of the budget on each START.
    auto control = kind_ == Kind::Chipqa ? ThreadControl::PerJob : ThreadControl::LaunchOnly;
    bool auto_reuse = requested == FrameDevice::Auto;
    if (reply.op == "LOADED") {
      if (const auto option = reply.fields.extract("threads")) {
        require(option.mapped() == "adjustable", "invalid thread control");
        control = ThreadControl::Reconfigure;
      }
      auto_reuse |= reply.get("device") == "cuda";
      if (const auto option = reply.fields.extract("auto-reuse")) {
        require(option.mapped() == "yes" || option.mapped() == "no", "invalid automatic reuse policy");
        auto_reuse = option.mapped() == "yes";
      }
    }
    auto info = validate_load(std::move(reply), kind_, requested);
    if (info.op == "ERROR") return info;
    if (!pipe->deadline(0)) return error("load-timeout");
    info.fields["warm"] = "no";
    const auto& device = info.get("device");
    current_ = device == "mps" ? &mps_ : device == "cuda" ? &cuda_ : &cpu_;
    *current_ = {std::move(pipe), info, auto_reuse, threads, control};
    if (requested != FrameDevice::Auto) info.fields["fallback"] = "none";
    return info;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pixvqa %s: %s\n", model_name(kind_), e.what());
    return error(pipe && pipe->expired() ? "load-timeout" : "backend-start-failed");
  }
}

std::vector<uint8_t> FrameModel::prepare(const uint8_t* src, size_t stride, const fipc::Picture& p, int threads) {
  return rgb8(src, stride, p, threads);
}

Record FrameCvqa::pool(const std::vector<float>& samples, const std::string& transfer, uint64_t mos_height) {
  // Private pipe on one host. Use native-endian FP32 to match the hook.
  static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "CVQA requires binary32");
  const auto route = mos_height ? " " + transfer + " " + to_string(mos_height) : "";
  const Payload payload{reinterpret_cast<const uint8_t*>(samples.data()), samples.size() * sizeof(float)};
  return exchange("POOL " + to_string(samples.size()) + route + "\n", payload, [mos_height](ModelPipe& pipe) {
    return validate_value(fipc::parse(pipe.line()), Kind::Cvqa, mos_height);
  });
}

Record FrameModel::send_rgb(const std::string& prefix, const uint8_t* src, size_t stride, const fipc::Picture& p,
                            int threads, const std::vector<uint8_t>* rendered) {
  if (!current_) return error("backend-exited");
  try {
    const auto row = static_cast<size_t>(p.nr.w) * 3;
    std::vector<uint8_t> converted;
    if (rendered && !rendered->empty()) {
      require(rendered->size() == row * p.nr.h, "invalid RGB8 render size");
      src = rendered->data();
    } else if (p.rgb_depth != 8 || stride != row) {
      converted = rgb8(src, stride, p, threads);
      src = converted.data();
    }
    const auto line = prefix + to_string(p.nr.w) + " " + to_string(p.nr.h) + "\n";
    const Payload pixels{src, row * p.nr.h};
    return kind_ == Kind::Simple ? request_ack(line, pixels) : request_value(line, pixels);
  } catch (const std::bad_alloc&) {
    return error("out-of-memory");
  }
}

// All commands share transport, deadline and recovery. Each operation reads
// and validates its own reply before the session can be reused.
template <class Read>
Record FrameModel::exchange(const std::string& line, Payload payload, Read read) {
  if (!current_) return error("backend-exited");
  auto& pipe = *current_->pipe;
  try {
    pipe.deadline(45);
    pipe.write(reinterpret_cast<const uint8_t*>(line.data()), line.size());
    if (payload.size) pipe.write(payload.data, payload.size);
    auto result = read(pipe);
    require(pipe.deadline(0), "model timed out");
    if (result.op == "VALUE") {
      for (const auto* key : {"rss", "allocated", "reserved"}) current_->info.fields[key] = result.get(key);
    }
    return result;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pixvqa %s: %s\n", model_name(kind_), e.what());
    auto failure = error(pipe.expired() ? "inference-timeout" : "backend-exited");
    current_->pipe.reset();
    current_ = nullptr;
    return failure;
  }
}

Record FrameModel::request_ack(const std::string& line, Payload payload) {
  return exchange(line, payload, [](ModelPipe& pipe) {
    auto reply = fipc::parse(pipe.line());
    if (!backend_error(reply)) reply.check("OK", {});
    return reply;
  });
}

Record FrameModel::request_value(const std::string& line, Payload payload) {
  return exchange(line, payload, [this](ModelPipe& pipe) {
    return validate_value(fipc::parse(pipe.line()), kind_);
  });
}

Record FrameModel::request_trace(const std::string& line, std::vector<float>& scores) {
  return exchange(line, {}, [&](ModelPipe& pipe) {
    return validate_value(read_logits(pipe, scores), kind_);
  });
}

Record FrameSimple::start(FrameDevice device, int threads, uint64_t step, bool fixed) {
  const auto info = activate(device, threads);
  if (info.op == "ERROR") return info;
  const auto started = request_ack("START " + to_string(step) + (fixed ? " fixed\n" : "\n"));
  return started.op == "OK" ? info : started;
}

Record FrameSimple::append(const std::string& side, uint64_t index, const uint8_t* src, size_t stride,
                           const fipc::Picture& p, int threads, const std::vector<uint8_t>* rendered) {
  return send_rgb("RGB " + side + " " + to_string(index) + " ", src, stride, p, threads, rendered);
}

Record FrameSimple::finish(const std::string& side, uint64_t count) {
  return request_value("FINISH " + side + " " + to_string(count) + "\n");
}

Record FrameSimple::trace(const std::string& side, uint64_t count, std::vector<float>& logits) {
  return request_trace("TRACE " + side + " " + to_string(count) + "\n", logits);
}

Record FrameCvvdp::start(const Record& begin, FrameDevice device, const std::string& display, int depth, int threads) {
  const auto info = activate(device, threads);
  if (info.op == "ERROR") return info;
  const auto line = "START " + display + " " + begin.get("width") + " " + begin.get("height") + " " +
                    to_string(depth) + " " + begin.get("fps-num") + " " + begin.get("fps-den") + "\n";
  const auto reply = request_ack(line);
  return reply.op == "OK" ? info : reply;
}

Record FrameChipqa::start(const fipc::Picture& p, int threads) {
  const auto info = activate(FrameDevice::Cpu, threads);
  if (info.op == "ERROR") return info;
  const auto line = "START " + to_string(p.nr.w) + " " + to_string(p.nr.h) +
                    (p.rgb_depth == 16 ? " 10 " : " 8 ") + (p.hdr() ? "BT2020 " : "BT709 ") + to_string(threads) + "\n";
  const auto reply = request_ack(line);
  return reply.op == "OK" ? info : reply;
}

void FrameModel::idle() {
  // Drop per-job history on cancellation as well as normal completion.
  if (kind_ != Kind::Cvqa && current_) request_ack("RESET\n");
  if (current_) current_->pipe->deadline(idle_seconds_);
  current_ = nullptr;
}

}  // namespace pixvqa
