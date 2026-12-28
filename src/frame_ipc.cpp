#include "frame_ipc.hpp"

#include "frame_model.hpp"
#include "frame_metrics.hpp"
#include "frame_sequence.hpp"
#include "frame_temporal.hpp"
#include "pixvqa/cpu_dispatch.hpp"
#include "pixvqa/fipc.hpp"
#include "pixvqa/thread_pool.hpp"

#include <cmath>
#include <csignal>
#include <cstdio>
#include <locale>
#include <limits>
#include <sstream>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace pixvqa {
namespace {

using fipc::Record;
using fipc::require;
using std::to_string;

bool receive(Record& record) {
  std::string line;
  for (;;) {
    const int c = std::fgetc(stdin);
    if (c == EOF) {
      require(line.empty() && std::feof(stdin), "truncated control record");
      return false;
    }
    if (c == '\n') break;
    require(line.size() < fipc::max_line, "oversized control record");
    line.push_back(static_cast<char>(c));
  }
  record = fipc::parse(line);
  return true;
}

void send(const std::string& op, const std::vector<fipc::Field>& fields) {
  const auto line = fipc::encode(op, fields);
  require(std::fwrite(line.data(), 1, line.size(), stdout) == line.size() && std::fflush(stdout) == 0,
          "cannot write reply");
}

void read_picture(std::vector<uint8_t>& rgb, size_t bytes) {
  require(bytes <= rgb.size(), "payload exceeds negotiated buffer");
  if (bytes) require(std::fread(rgb.data(), 1, bytes, stdin) == bytes, "truncated frame payload");
}

int64_t timestamp(const std::string& token) {
  if (token == "unknown") return INT64_MIN;
  const bool negative = token.front() == '-';
  const auto magnitude = fipc::number(token.substr(negative ? 1 : 0), INT64_MAX);
  return negative ? -static_cast<int64_t>(magnitude) : static_cast<int64_t>(magnitude);
}

std::vector<std::string> components(const std::string& value, size_t count) {
  std::vector<std::string> parts;
  size_t start = 0;
  for (;;) {
    const auto end = value.find(':', start);
    require(end != start && start < value.size() && parts.size() < count, "invalid field components");
    parts.push_back(value.substr(start, end - start));
    if (end == std::string::npos) break;
    start = end + 1;
  }
  require(parts.size() == count, "missing field components");
  return parts;
}

double positive(const std::string& text, double upper) {
  std::istringstream input(text);
  input.imbue(std::locale::classic());
  double n = 0;
  input >> std::noskipws >> n;
  require(input && input.eof() && std::isfinite(n) && n > 0 && n <= upper, "invalid reference level");
  return n;
}

fipc::Rect rectangle(const std::string& value) {
  const auto p = components(value, 4);
  return {int(fipc::number(p[0], INT32_MAX)), int(fipc::number(p[1], INT32_MAX)),
          int(fipc::number(p[2], INT32_MAX)), int(fipc::number(p[3], INT32_MAX))};
}

fipc::Picture picture(const Record& request, const std::string& side, fipc::Rect canvas, fipc::Rect roi) {
  fipc::Picture p;
  p.active = rectangle(request.get(side + "-active"));
  p.nr = rectangle(request.get(side + "-nr"));
  require(canvas.contains(p.active) && (roi.empty() || p.active.contains(roi)) && (p.nr.empty() || p.active.contains(p.nr)),
          "picture region outside active content");
  p.transfer = request.get(side + "-trc");
  const auto color = components(request.get(side + "-color"), 6);
  p.primaries = color[0];
  p.matrix = color[1];
  p.source_range = color[2];
  p.source_depth = int(fipc::number(color[3], 64));
  p.rgb_range = color[4];
  p.rgb_depth = int(fipc::number(color[5], 64));
  const auto levels = components(request.get(side + "-levels"), 4);
  p.applied_gain = positive(levels[0], std::numeric_limits<float>::max());
  p.white = positive(levels[1], 10000);
  p.peak = positive(levels[2], 10000);
  p.gamma = positive(levels[3], 10);
  require(p.white >= 1 && p.peak >= 1, "invalid display white or peak");
  return p;
}

const std::string cvqa = "cvqa-hdr-nr";
const std::string simple = "simplevqa";
const std::string chip = "hdr-chipqa";
const std::string cambi = "cambi";

FrameDevice parse_device(const std::string& token) {
  if (token == "auto") return FrameDevice::Auto;
  if (token == "cpu") return FrameDevice::Cpu;
  if (token == "cuda" || token == "gpu") return FrameDevice::Cuda;
  if (token == "mps") return FrameDevice::Mps;
  return FrameDevice::Unsupported;
}

struct JobRequest {
  std::string id, mode, sides;
  FrameDevice device;
  std::vector<std::string> metrics;
  fipc::Rate rate;
  fipc::Rect roi;
  fipc::Picture left, right;
  std::string unsupported;
  uint64_t count;
  int depth = 8, threads = 0;
  bool temporal, deferred, valid_format;
  bool want_cvqa, want_simple, want_chip, want_cambi;

  bool includes(const std::string& side) const { return sides == "both" || sides == side; }
  bool selected(const std::string& name) const {
    return std::find(metrics.begin(), metrics.end(), name) != metrics.end();
  }
};

JobRequest parse_begin(const Record& begin) {
  const bool extended = begin.fields.count("canvas") != 0;
  const std::initializer_list<const char*> extra = {
      "canvas", "roi", "left-active", "right-active", "left-nr", "right-nr",
      "left-color", "right-color", "left-levels", "right-levels"};
  JobRequest job{};
  Record envelope = begin;
  const bool independent = envelope.fields.erase("nr-sides") != 0;
  require(!independent || extended, "nr-sides requires a canvas");
  job.temporal = begin.fields.count("qcs") != 0;
  job.deferred = envelope.fields.erase("deferred") != 0;
  job.id = begin.get("id");
  job.device = parse_device(begin.get("device"));
  job.mode = begin.get("mode");
  if (job.deferred)
    require(extended && begin.get("deferred") == "on" && (job.temporal || job.mode == "frame"), "invalid deferred mode");
  job.metrics = fipc::list(begin.get("metrics"));
  if (envelope.fields.erase("cvvdp-display"))
    require(job.deferred && job.selected("cvvdp"), "unexpected ColorVideoVDP display");
  if (envelope.fields.erase("vmaf-distance"))
    require(job.deferred && job.selected("vmaf"), "unexpected VMAF distance");
  if (job.temporal) {
    envelope.fields.erase("simple-step");
    envelope.fields.erase("mos-left-height");
    envelope.fields.erase("mos-right-height");
    require(independent && (job.mode == "buffer" || job.mode == "capture"), "invalid sequence mode");
    for (const auto* key : {"qcs", "ranges", "tick-us", "cvqa-interval"})
      require(envelope.fields.erase(key) == 1, "incomplete sequence settings");
  }
  envelope.check("BEGIN", {"id", "mode", "count", "metrics", "device", "threads", "width", "height",
                           "format", "left", "right", "left-trc", "right-trc", "reference", "timebase",
                           "fps-num", "fps-den", "fps-confidence"},
                 extended ? extra : std::initializer_list<const char*>{});
  job.count = begin.integer("count", fipc::max_frames);
  require((job.mode == "frame" && job.count == 1) || job.mode == "stream" || job.mode == "buffer" || job.mode == "capture",
          "invalid mode/count");
  if (job.temporal)
    require((job.mode == "buffer") == (job.count > 0), "buffer needs a count and capture needs an open stream");
  require(begin.get("left") != begin.get("right") && begin.get("reference") == "left", "invalid reference order");
  require(begin.get("timebase") == "1:1000000", "timestamps must be microseconds");
  const int width = static_cast<int>(begin.integer("width", fipc::max_dimension));
  const int height = static_cast<int>(begin.integer("height", fipc::max_dimension));
  job.threads = static_cast<int>(begin.integer("threads", 256));
  const uint64_t pixels = static_cast<uint64_t>(width) * height;
  require((pixels && pixels <= fipc::max_pixels) || (independent && !width && !height), "invalid frame size");
  job.rate = {begin.integer("fps-num", INT32_MAX), begin.integer("fps-den", INT32_MAX)};
  const auto& confidence = begin.get("fps-confidence");
  require(job.rate.den > 0 &&
              (job.rate.num ? (confidence == "exact" || confidence == "estimated") : confidence == "unknown"),
          "invalid cadence");

  job.want_cvqa = independent && job.selected(cvqa);
  job.want_simple = job.temporal && job.deferred && job.selected(simple);
  job.want_chip = job.temporal && job.deferred && job.selected(chip);
  job.want_cambi = independent && (job.temporal || job.mode == "frame") && job.selected(cambi);
  if (independent) {
    job.sides = begin.get("nr-sides");
    if (job.want_cvqa || job.want_simple || job.want_chip || job.want_cambi)
      require(job.sides == "left" || job.sides == "right" || job.sides == "both", "invalid nr-sides");
    else
      require(job.temporal && job.sides == "none", "unexpected nr-sides");
  }

  const auto& format = begin.get("format");
  job.valid_format = format == "rgb24" || format == "rgb48le";
  if (!extended) {
    // v3.0 specified only this SDR profile and carries no color metadata.
    if (format != "rgb24" || begin.get("left-trc") != "sdr" || begin.get("right-trc") != "sdr")
      job.unsupported = "requires-sdr-rgb24";
    job.roi = {0, 0, width, height};
    job.left.rgb_depth = job.right.rgb_depth = 8;
    return job;
  }
  const auto dimensions = components(begin.get("canvas"), 2);
  const fipc::Rect canvas{0, 0, int(fipc::number(dimensions[0], INT32_MAX)), int(fipc::number(dimensions[1], INT32_MAX))};
  job.roi = rectangle(begin.get("roi"));
  require(job.roi.w == width && job.roi.h == height, "region and payload dimensions differ");
  job.left = picture(begin, "left", canvas, job.roi);
  job.right = picture(begin, "right", canvas, job.roi);
  job.depth = format == "rgb48le" ? 16 : 8;
  if (!job.valid_format) job.unsupported = "unsupported-wire-format";
  if (job.unsupported.empty()) job.unsupported = job.left.unsupported(job.depth);
  if (job.unsupported.empty()) job.unsupported = job.right.unsupported(job.depth);
  return job;
}

std::string rejection(const std::string& metric, const JobRequest& job) {
  if (fipc::deferred(metric) && !job.deferred) return "unsupported-metric";
  if ((metric == simple || metric == chip) && job.deferred) return "requires-sequence";
  if (!fipc::sequence_metric(metric) || metric == cvqa) return "unsupported-metric";
  if (job.device == FrameDevice::Unsupported) return "unsupported-device";
  if (job.device != FrameDevice::Auto && job.device != FrameDevice::Cpu) {
    const bool learned = job.want_cvqa || job.want_simple || job.want_chip || (job.deferred && job.selected("cvvdp"));
    // VMAF and the native part of a mixed job always run on CPU.
    if (!learned && metric != "vmaf") return "unsupported-device";
  }
  const int width = job.roi.w, height = job.roi.h;
  if (!width || !height) return "no-overlapping-content";
  if (!job.unsupported.empty()) return job.unsupported;
  const auto reason = fipc::domain_error(job.left, job.right, metric);
  if (!reason.empty()) return reason;
  if (metric == "vmaf") return {};
  if (metric == "cvvdp") {
    if (std::min(width, height) < 16) return "cvvdp-needs-16x16";
    if (job.mode != "frame" && !job.rate.num) return "unknown-cadence";
    if (job.rate.num > 1000 * job.rate.den) return "unsupported-cadence";
    return {};
  }
  if (metric == "xpsnr") {
    if (!job.temporal) return "requires-sequence";
    if (job.depth == 8 && ((width % 2) || (height % 2))) return "requires-even-dimensions";
    return {};
  }
  if (job.depth == 8) {
    if ((width % 2) || (height % 2)) return "requires-even-dimensions";
    if (metric != "psnr" && (width < 22 || height < 22)) return "requires-22x22";
  } else if (!fipc::psnr_metric(metric) && (width < 11 || height < 11)) {
    return "requires-11x11";
  }
  return {};
}

std::string score_value(double value, const std::string& metric) {
  if (fipc::psnr_metric(metric) && value == std::numeric_limits<double>::infinity()) return "inf";
  if (!std::isfinite(value)) throw std::runtime_error("nonfinite metric");
  return fipc::decimal(value);
}

void loaded(const std::string& id, const Record& info, const std::string& metric = cvqa) {
  const auto* asset = metric == simple ? "backbone" : metric == chip ? "scaler" : "profile";
  send("LOADED", {{"id", id}, {"metric", metric}, {"device", info.get("device")}, {"warm", info.get("warm")},
                  {"fallback", info.get("fallback")}, {"revision", info.get("revision")},
                  {"checkpoint", info.get("checkpoint")}, {asset, info.get(asset)},
                  {"rss", info.get("rss")}, {"allocated", info.get("allocated")}, {"reserved", info.get("reserved")}});
}

void preload(const Record& request, FrameModel& model) {
  request.check("PRELOAD", {"id", "metric", "device", "threads"});
  const auto& metric = request.get("metric");
  require(request.get("id") == "0" && (metric == cvqa || metric == simple || metric == "cvvdp"), "invalid preload");
  const auto info = model.activate(parse_device(request.get("device")), static_cast<int>(request.integer("threads", 256)));
  if (info.op == "ERROR") {
    send("SKIP", {{"id", "0"}, {"metric", metric}, {"reason", info.get("reason")}});
  } else if (metric == "cvvdp") {
    send("CVVDP", FrameTemporal::cvvdp_metadata("0", "auto", info));
  } else {
    loaded("0", info, metric);
  }
  model.idle();
}

struct Input {
  std::string side;
  const fipc::Picture& picture;
  fipc::Rect region;
  bool estimate = false, simple = false;
  std::string failure{};
  std::vector<uint8_t> pq8{};
  size_t meter = 0;
  std::unique_ptr<FrameCambi> banding{};
  size_t cambi_meter = 0;
  bool cambi_failed = false;
  fipc::Rect current{};
  FrameChipqa* chip_model = nullptr;
  std::vector<uint16_t> chip_planes{};
  Record chip_result{};
  std::string chip_failure{};

  std::string nr_error(const JobRequest& job) const {
    if (job.device == FrameDevice::Unsupported) return "unsupported-device";
    if (!job.valid_format) return "unsupported-wire-format";
    if (!job.temporal && job.mode != "frame") return "requires-frame-mode";
    return fipc::nr_error(picture, job.depth, region);
  }

  void prepare(const std::vector<uint8_t>& pixels, int threads) {
    if (!estimate || !pq8.empty()) return;
    try {
      pq8 = FrameCvqa::prepare(crop(pixels, picture.nr), stride(), picture, threads);
    } catch (const std::bad_alloc&) {
      // An empty midpoint is reported at the end of its interval.
    }
  }

  std::vector<uint8_t>* shared_pq(fipc::Rect roi) {
    if (estimate && picture.transfer == "hlg" && roi.contains(picture.nr) && picture.nr.contains(roi)) return &pq8;
    return nullptr;
  }

  bool every_frame() const { return simple || chip_model || banding; }

  uint64_t bytes() const { return region.pixels() * (picture.rgb_depth == 16 ? 6 : 3); }
  size_t stride() const { return static_cast<size_t>(current.w) * (picture.rgb_depth == 16 ? 6 : 3); }

  const uint8_t* crop(const std::vector<uint8_t>& pixels, fipc::Rect area) const {
    require(current.contains(area), "crop outside payload");
    return pixels.data() + (area.y - current.y) * stride() + (area.x - current.x) * (picture.rgb_depth == 16 ? 6 : 3);
  }
};

bool negotiate_cambi(const JobRequest& job, Input& left, Input& right, bool vmaf, bool& partial) {
  bool accepted = false;
  for (auto* input : {&left, &right}) {
    if (!job.includes(input->side)) continue;
    const auto& p = input->picture;
    auto reason = input->nr_error(job);
    if (reason.empty()) reason = fipc::cambi_error(p);
    if (reason.empty()) {
      // Negotiate before adding any other independent crops to the paired ROI.
      const bool shared = vmaf && input->region.contains(p.nr) && p.nr.contains(input->region);
      input->banding = std::make_unique<FrameCambi>();
      reason = input->banding->start(p, job.threads, shared);
    }
    if (!reason.empty()) {
      input->banding.reset();
      send("SKIP", {{"id", job.id}, {"metric", cambi}, {"side", input->side}, {"reason", reason}});
      partial = true;
      continue;
    }
    if (!accepted) {
      auto& fields = input->banding->metadata;
      fields.insert(fields.begin(), {"id", job.id});
      send("CAMBI", fields);
      accepted = true;
    }
    input->region = input->region.joined(p.nr);
  }
  return accepted;
}

void score_cambi(const std::string& id, uint64_t index, Input& input, const std::vector<uint8_t>& pixels,
                 const Frame* paired, FrameSequence* sequence, bool& partial) {
  if (!input.banding) return;
  const auto& p = input.picture;
  std::vector<fipc::Field> row{{"id", id}, {"index", to_string(index)}, {"metric", cambi}, {"side", input.side}};
  if (!input.cambi_failed) {
    try {
      const auto score = input.banding->score(input.crop(pixels, p.nr), input.stride(), paired);
      row.emplace_back("value", score_value(score, cambi));
      if (sequence) sequence->metrics[input.cambi_meter].add(index, score);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "pixvqa: cambi: %s\n", e.what());
      input.cambi_failed = partial = true;
    }
  }
  if (input.cambi_failed) {
    row.emplace_back("reason", "evaluation-failed");
    send("ERROR", row);
  } else {
    row.emplace_back("source", p.transfer);
    row.emplace_back("effective", fipc::cambi_eotf(p));
    send("SCORE", row);
  }
}

// Each model loads at most once per request. A rejected side must leave the
// other side and the already accepted native crop intact.
template <class Load>
bool negotiate_model(const JobRequest& job, const std::string& metric, Input& left, Input& right,
                     bool& partial, const FrameSequence* sequence, Load load) {
  const bool motion = metric == simple;
  Record info;
  bool accepted = false;
  for (auto* input : {&left, &right}) {
    if (!job.includes(input->side)) continue;
    auto reason = input->nr_error(job);
    if (reason.empty() && motion && input->picture.hdr()) reason = "requires-sdr";
    if (reason.empty() && sequence) reason = motion ? sequence->simple_error(job.count) : sequence->nr_error(job.count);
    if (reason.empty()) {
      if (info.op.empty()) {
        info = load();
        if (info.op == "LOADED") loaded(job.id, info, metric);
      }
      if (info.op == "ERROR") reason = info.get("reason");
    }
    if (reason.empty()) {
      if (motion) input->simple = true;
      else input->estimate = true;
      input->region = input->region.joined(input->picture.nr);
      accepted = true;
    } else {
      send("SKIP", {{"id", job.id}, {"metric", metric}, {"side", input->side}, {"reason", reason}});
      partial = true;
    }
  }
  return accepted;
}

// Keep the two extractors warm, but keep pixels, results and errors local
// to one job. Only the coordinator writes to the public control pipe.
class ChipWorkers {
 public:
  explicit ChipWorkers(const FrameModelConfig& config) : left(config), right(config) {}
  FrameChipqa left, right;

  void idle() {
    left.idle();
    right.idle();
  }

  template <typename Fn>
  void run(bool use_left, bool use_right, int threads, Fn work) {
    const int budget = threads ? threads : std::min(logical_processors(), 8);
    if (!use_left || !use_right || budget <= 1) {
      if (use_left) work(left, budget);
      if (use_right) work(right, budget);
      return;
    }
    if (!helper_) helper_.emplace(1);
    auto pending = helper_->submit([&] { work(left, budget / 2); });
    try {
      work(right, budget - budget / 2);
    } catch (...) {
      pending.wait();
      throw;
    }
    pending.get();
  }

 private:
  std::optional<ThreadPool> helper_;
};

void preload_chip(const Record& request, ChipWorkers& workers) {
  request.check("PRELOAD", {"id", "metric", "device", "threads", "nr-sides"});
  const auto& sides = request.get("nr-sides");
  require(request.get("id") == "0" && parse_device(request.get("device")) == FrameDevice::Cpu &&
          (sides == "both" || sides == "left" || sides == "right"), "invalid HDR-ChipQA preload");
  Record a, b;
  workers.run(sides != "right", sides != "left", static_cast<int>(request.integer("threads", 256)),
              [&](FrameChipqa& model, int budget) {
                (&model == &workers.left ? a : b) = model.activate(FrameDevice::Cpu, budget);
              });
  if (a.op == "ERROR" || b.op == "ERROR") {
    send("SKIP", {{"id", "0"}, {"metric", chip}, {"reason", (a.op == "ERROR" ? a : b).get("reason")}});
  } else {
    loaded("0", sides == "right" || (sides == "both" && b.get("warm") == "no") ? b : a, chip);
  }
  workers.idle();
}

bool negotiate_chip(const JobRequest& job, Input& left, Input& right, ChipWorkers& workers, bool& partial) {
  for (auto* input : {&left, &right}) {
    if (!job.includes(input->side)) continue;
    const auto& p = input->picture;
    auto& reason = input->chip_failure;
    reason = input->nr_error(job);
    if (reason.empty() && job.count && job.count < fipc::chipqa_min_frames) reason = "need-five-frames";
    if (reason.empty()) reason = fipc::chipqa_error(p);
    if (reason.empty()) input->chip_model = input == &left ? &workers.left : &workers.right;
  }
  workers.run(left.chip_model, right.chip_model, job.threads, [&](FrameChipqa& model, int budget) {
    auto& input = &model == &workers.left ? left : right;
    input.chip_result = model.start(input.picture, budget);
    if (input.chip_result.op == "ERROR") {
      input.chip_failure = input.chip_result.get("reason");
      input.chip_model = nullptr;
    } else {
      input.region = input.region.joined(input.picture.nr);
    }
  });
  const Record* info = nullptr;
  for (const auto* input : {&left, &right}) {
    if (!input->chip_failure.empty()) {
      send("SKIP", {{"id", job.id}, {"metric", chip}, {"side", input->side}, {"reason", input->chip_failure}});
      partial = true;
    } else if (input->chip_model && (!info || input->chip_result.get("warm") == "no")) {
      info = &input->chip_result;
    }
  }
  if (info) loaded(job.id, *info, chip);
  return info != nullptr;
}

void push_chip(Input& input, const std::vector<uint8_t>& pixels, int threads) {
  if (!input.chip_failure.empty()) return;
  pack_signal_420(input.crop(pixels, input.picture.nr), input.stride(), input.picture, threads, input.chip_planes);
  const auto result = input.chip_model->append(input.chip_planes);
  if (result.op == "ERROR") input.chip_failure = result.get("reason");
}

void finish_chip(const FrameSequence& sequence, Input& input, uint64_t count) {
  auto& reason = input.chip_failure;
  if (reason.empty()) reason = sequence.cadence();
  if (reason.empty() && count < fipc::chipqa_min_frames) reason = "need-five-frames";
  if (reason.empty()) {
    input.chip_result = input.chip_model->finish(count);
    if (input.chip_result.op == "ERROR") reason = input.chip_result.get("reason");
  }
}

void report_chip(const std::string& id, const Input& input, uint64_t count, bool& partial) {
  if (!input.chip_model) return;
  const auto& result = input.chip_result;
  const auto& reason = input.chip_failure;
  if (!reason.empty()) partial = true;
  send("POOLED", {{"id", id}, {"metric", chip}, {"side", input.side}, {"samples", to_string(count)},
                  {"value", reason.empty() ? result.get("value") : "none"},
                  {"reason", reason.empty() ? "none" : reason},
                  {"rss", reason.empty() ? result.get("rss") : "0"}, {"allocated", "0"}, {"reserved", "0"}});
}

void push_simple(FrameSimple& model, Input& input, const std::vector<uint8_t>& pixels, int threads,
                 uint64_t index, bool midpoint) {
  if (!input.simple || !input.failure.empty()) return;
  const auto& p = input.picture;
  const auto reply = model.append(input.side, index, input.crop(pixels, p.nr), input.stride(), p,
                                  threads, midpoint && input.estimate ? &input.pq8 : nullptr);
  if (reply.op == "ERROR") input.failure = reply.get("reason");
}

void report_summary(const std::string& id, const FrameSequence& sequence, uint64_t count,
                    const FrameSequence::Metric& metric, bool& partial) {
  const auto summary = sequence.summary(id, count, metric);
  if (summary.failed) partial = true;
  send("SUMMARY", summary.fields);
}

void finish_simple(const std::string& id, FrameSequence& sequence, FrameSimple& model,
                   const Input& input, uint64_t count, bool& partial) {
  if (!input.simple) return;
  std::string reason = input.failure.empty() ? sequence.simple_error(count) : input.failure;
  const auto windows = count / sequence.simple.step;
  Record result;
  std::vector<float> logits;
  if (reason.empty()) {
    if (sequence.trace_simple) {
      logits.resize(windows);
      result = model.trace(input.side, count, logits);
    } else {
      result = model.finish(input.side, count);
    }
    if (result.op == "ERROR") reason = result.get("reason");
  }
  if (!reason.empty()) partial = true;
  const auto field = [&](const char* key) { return reason.empty() ? result.get(key) : "0"; };
  if (sequence.trace_simple) {
    auto& metric = sequence.accept(simple, input.side);
    if (reason.empty()) {
      metric.raw = std::move(logits);
      if (!metric.agrees_with_pool(result.get("value"))) reason = "pool-mismatch";
    }
    if (reason.empty()) metric.pool.value = result.get("value");
    else metric.pool.failure = reason;
    for (uint64_t i = 0; i < windows; ++i) {
      const auto index = i * sequence.simple.step;
      std::vector<fipc::Field> row{{"id", id}, {"index", to_string(index)}, {"metric", simple}, {"side", input.side}};
      if (reason.empty()) {
        metric.add(index, metric.raw[i]);
        row.emplace_back("value", fipc::decimal(metric.raw[i]));
        send("SCORE", row);
      } else {
        row.emplace_back("reason", reason);
        send("ERROR", row);
      }
    }
    for (const auto* key : {"rss", "allocated", "reserved"}) metric.pool.metadata.emplace_back(key, field(key));
    report_summary(id, sequence, count, metric, partial);
    return;
  }
  send("POOLED", {{"id", id}, {"metric", simple}, {"side", input.side},
                  {"samples", to_string(windows)},
                  {"value", reason.empty() ? result.get("value") : "none"},
                  {"reason", reason.empty() ? "none" : reason},
                  {"rss", field("rss")}, {"allocated", field("allocated")}, {"reserved", field("reserved")}});
}

void estimate(const std::string& id, uint64_t position, FrameCvqa& model, int threads,
              Input& input, const std::vector<uint8_t>& pixels, bool& partial, FrameSequence* sequence) {
  if (!input.estimate) return;
  const auto index = to_string(position);
  const auto& p = input.picture;
  const auto result = sequence && input.pq8.empty()
      ? Record{"ERROR", {{"reason", "out-of-memory"}}}
      : model.estimate(sequence ? nullptr : input.crop(pixels, p.nr), input.stride(), p, threads, input.pq8);
  input.pq8.clear();
  if (result.op == "ERROR") {
    send("ERROR", {{"id", id}, {"index", index}, {"metric", cvqa}, {"side", input.side}, {"reason", result.get("reason")}});
    partial = true;
    return;
  }
  if (sequence) sequence->metrics[input.meter].sample(position, result);
  send("SCORE", {{"id", id}, {"index", index}, {"metric", cvqa}, {"side", input.side},
                 {"kind", sequence ? "sample" : "single-frame"},
                 {"source", p.transfer}, {"effective", fipc::effective_transfer(p)},
                 {"raw", result.get("raw")}, {"value", result.get("value")},
                 {"rss", result.get("rss")}, {"allocated", result.get("allocated")}, {"reserved", result.get("reserved")}});
}

void finish_cvqa(FrameSequence& sequence, FrameCvqa& model, const Input& input, uint64_t count) {
  if (!input.estimate) return;
  auto& metric = sequence.metrics[input.meter];
  auto& pool = metric.pool;
  const auto expected = count / sequence.schedule.step;
  const auto height = sequence.mos_height(input.side);
  pool.failure = sequence.nr_error(count);
  if (pool.failure.empty() && (metric.samples != expected || metric.raw.size() != expected))
    pool.failure = "incomplete-samples";
  Record result;
  if (pool.failure.empty()) {
    const auto transfer = input.picture.hdr() ? fipc::effective_transfer(input.picture) : "sdr";
    result = model.pool(metric.raw, transfer, height);
    if (result.op == "ERROR") pool.failure = result.get("reason");
    else if (!metric.agrees_with_pool(result.get("raw"))) pool.failure = "pool-mismatch";
    else {
      pool.value = result.get("value");
      pool.raw = result.get("raw");
    }
  }
  if (height) {
    const bool calibrated = pool.failure.empty() && result.fields.count("estimated-mos");
    const auto field = [&](const char* key) { return calibrated ? result.get(key) : "none"; };
    const auto reason = !pool.failure.empty() ? pool.failure : calibrated ? "none" : "calibration-unavailable";
    pool.metadata = {{"estimated-mos", field("estimated-mos")}, {"mos-method", field("mos-method")},
                     {"mos-version", field("mos-version")}, {"mos-height", to_string(height)}, {"mos-reason", reason}};
  }
}

// Stop-and-wait gives the reader a strict bound of one outstanding pair.
// All conversion and kernel buffers are owned by this job, never by the next.
void serve_job(const Record& begin, FrameCvqa& model, FrameSimple& spatial, FrameCvvdp& perceptual,
               ChipWorkers& chips) {
  const auto job = parse_begin(begin);
  const auto& id = job.id;
  const auto count = job.count;
  const int threads = job.threads;
  std::optional<FrameSequence> state;
  if (job.temporal) state.emplace(begin, job.metrics);
  auto* sequence = state ? &*state : nullptr;
  std::string display;
  std::map<std::string, FrameTemporal> meters;
  std::vector<std::string> native;
  bool partial = false;
  for (const auto& metric : job.metrics) {
    if ((job.want_cvqa && metric == cvqa) || (job.want_simple && metric == simple) ||
        (job.want_chip && metric == chip) || (job.want_cambi && metric == cambi)) continue;
    auto reason = rejection(metric, job);
    if (reason.empty() && fipc::deferred(metric)) {
      auto& meter = meters[metric];
      if (metric == "cvvdp") {
        display = fipc::cvvdp_display(job.left, job.right, begin.fields.count("cvvdp-display") ? begin.get("cvvdp-display") : "auto");
        reason = display.empty() ? "incompatible-cvvdp-display" : meter.start_cvvdp(perceptual, begin, job.device, display, job.depth, threads);
        if (reason.empty()) send("CVVDP", meter.metadata);
        else display.clear();
      } else {
        reason = meter.start(metric, begin, job.roi.w, job.roi.h, job.depth, job.left.hdr(), threads);
        if (reason.empty() && !meter.metadata.empty()) send("VMAF", meter.metadata);
      }
    }
    if (reason.empty()) {
      native.push_back(metric);
    } else {
      send("SKIP", {{"id", id}, {"metric", metric}, {"reason", reason}});
      partial = true;
    }
  }
  const auto paired = native.empty() ? fipc::Rect{} : job.roi;
  Input left{"left", job.left, paired}, right{"right", job.right, paired};
  const bool banding = job.want_cambi && negotiate_cambi(job, left, right,
      std::find(native.begin(), native.end(), "vmaf") != native.end(), partial);
  const bool nr = job.want_cvqa && negotiate_model(job, cvqa, left, right, partial, sequence, [&] {
    return model.activate(job.device, threads);
  });
  const bool streaming = job.want_simple && negotiate_model(job, simple, left, right, partial, sequence, [&] {
    return spatial.start(job.device, threads, sequence->simple.step, sequence->simple.fixed);
  });
  const bool chip_stream = job.want_chip && negotiate_chip(job, left, right, chips, partial);
  if (sequence) {
    for (const auto& metric : native) sequence->accept(metric);
    for (auto* input : {&left, &right}) {
      if (!input->banding) continue;
      input->cambi_meter = sequence->metrics.size();
      sequence->accept(cambi, input->side);
    }
    for (auto* input : {&left, &right}) {
      if (!input->estimate) continue;
      input->meter = sequence->metrics.size();
      sequence->accept(cvqa, input->side);
    }
  }
  if (native.empty() && !banding && !nr && !streaming && !chip_stream) {
    send("DONE", {{"id", id}, {"count", "0"}, {"span-us", "0"}, {"status", "unavailable"}});
    return;
  }

  std::optional<FrameMetrics> scorer;
  if (!native.empty()) scorer.emplace(job.roi.w, job.roi.h, threads, job.left, job.right, native, display == "standard_hdr_pq");
  // One reusable buffer for native-only streams. Read both NR payloads
  // before inference so that a slow model cannot stall the sender mid-write.
  std::vector<uint8_t> rgb(left.bytes()), other(nr || banding || streaming || chip_stream ? right.bytes() : 0);
  if (!job.sides.empty()) {
    auto accepted = native;
    if (banding) accepted.push_back(cambi);
    if (nr) accepted.push_back(cvqa);
    if (streaming) accepted.push_back(simple);
    if (chip_stream) accepted.push_back(chip);
    const auto sides = [](bool a, bool b) { return a ? (b ? "both" : "left") : (b ? "right" : "none"); };
    std::vector<fipc::Field> plan{{"id", id}, {"metrics", fipc::join(accepted)}, {"device", native.empty() && !banding ? "none" : "cpu"},
                                 {"nr-sides", sides(left.estimate, right.estimate)},
                                 {"left-region", left.region.str()}, {"right-region", right.region.str()}};
    if (sequence) plan.emplace_back("cvqa-step", nr ? to_string(sequence->schedule.step) : "0");
    if (job.want_simple) {
      if (sequence->trace_simple) plan.emplace_back("simple-step", streaming ? to_string(sequence->simple.step) : "0");
      plan.emplace_back("simple-sides", sides(left.simple, right.simple));
    }
    if (job.want_cambi) plan.emplace_back("cambi-sides", sides(left.banding != nullptr, right.banding != nullptr));
    if (job.want_chip) plan.emplace_back("chip-sides", sides(left.chip_model, right.chip_model));
    send("ACCEPT", plan);
  } else {
    send("ACCEPT", {{"id", id}, {"metrics", fipc::join(native)}, {"device", "cpu"}});
  }
  uint64_t next = 0;
  int64_t first_pts = INT64_MIN, last_pts = INT64_MIN;
  std::string span = "0";
  for (;;) {
    Record request;
    require(receive(request), "EOF in job");
    require(request.get("id") == id, "job id mismatch");
    if (request.op == "CANCEL") {
      request.check("CANCEL", {"id"});
      send("DONE", {{"id", id}, {"count", to_string(next)}, {"span-us", span}, {"status", "cancelled"}});
      return;
    }
    if (request.op == "END") {
      request.check("END", {"id", "count"});
      require(next && request.integer("count") == next && (!count || count == next), "incorrect final count");
      for (size_t i = 0; i < native.size(); ++i) {
        const auto& metric = native[i];
        if (!fipc::deferred(metric)) continue;
        auto& meter = meters.at(metric);
        meter.finish(next, sequence ? sequence->cadence() : "");
        if (!meter.error.empty()) partial = true;
        if (sequence) {
          auto& stats = sequence->metrics[i];
          stats.pool.failure = meter.error;
          if (stats.pool.failure.empty()) stats.pool.value = score_value(meter.pooled, metric);
        }
        for (uint64_t at = 0; at < next; ++at) {
          if (!meter.error.empty()) {
            send("ERROR", {{"id", id}, {"index", to_string(at)}, {"metric", metric}, {"reason", meter.error}});
            continue;
          }
          const double value = meter.score(at);
          if (sequence) sequence->metrics[i].add(at, value);
          send("SCORE", {{"id", id}, {"index", to_string(at)}, {"metric", metric}, {"value", score_value(value, metric)}});
        }
      }
      if (sequence) {
        finish_cvqa(*sequence, model, left, next);
        finish_cvqa(*sequence, model, right, next);
        for (const auto& metric : sequence->metrics) report_summary(id, *sequence, next, metric, partial);
        if (streaming) {
          finish_simple(id, *sequence, spatial, left, next, partial);
          finish_simple(id, *sequence, spatial, right, next, partial);
        }
        if (chip_stream) {
          chips.run(left.chip_model, right.chip_model, threads, [&](FrameChipqa& model, int) {
            finish_chip(*sequence, &model == &chips.left ? left : right, next);
          });
          report_chip(id, left, next, partial);
          report_chip(id, right, next, partial);
        }
      }
      send("DONE", {{"id", id}, {"count", to_string(next)}, {"span-us", span}, {"status", partial ? "partial" : "ok"}});
      return;
    }
    request.check("FRAME", {"id", "index", "pts", "duration", "left-pts", "right-pts", "left-key", "right-key",
                            "left-bytes", "right-bytes"});
    require(request.integer("index") == next && next < (count ? count : fipc::max_frames), "unexpected frame index");
    const bool sample = nr && (!sequence || sequence->schedule.midpoint(next, count));
    left.current = sample || left.every_frame() ? left.region : paired;
    right.current = sample || right.every_frame() ? right.region : paired;
    const auto bytes = [&](const Input& input) { return input.current.pixels() * (job.depth == 16 ? 6 : 3); };
    require(request.integer("left-bytes") == bytes(left) && request.integer("right-bytes") == bytes(right), "bad payload length");
    timestamp(request.get("left-pts"));
    timestamp(request.get("right-pts"));
    const auto pts = timestamp(request.get("pts"));
    const auto duration = request.integer("duration", INT64_MAX);
    if (!next) first_pts = pts;
    if (sequence) sequence->observe(next, first_pts, last_pts, pts, duration);
    if (pts != INT64_MIN) {
      require(pts >= last_pts, "comparison timestamps out of order");
      last_pts = pts;
    }
    span = "unknown";
    if (first_pts != INT64_MIN && pts != INT64_MIN && duration) {
      const auto elapsed = static_cast<uint64_t>(pts) - static_cast<uint64_t>(first_pts);
      require(elapsed <= UINT64_MAX - duration, "comparison span overflow");
      span = to_string(elapsed + duration);
    }
    // Only CVQA can omit pictures between midpoints.
    // Keep the negotiated scratch space across sparse frames. Resizing
    // from zero would clear an entire 4K payload before each read.
    read_picture(rgb, bytes(left));
    if (scorer) scorer->set_reference(left.crop(rgb, job.roi), left.stride(), sample ? left.shared_pq(job.roi) : nullptr);
    auto& test_pixels = sample || banding || streaming || chip_stream ? other : rgb;
    read_picture(test_pixels, bytes(right));
    if (scorer) scorer->set_test(right.crop(test_pixels, job.roi), right.stride(), sample ? right.shared_pq(job.roi) : nullptr);

    const auto index = to_string(next);
    for (size_t i = 0; i < native.size(); ++i) {
      const auto& metric = native[i];
      if (fipc::deferred(metric)) {
        meters.at(metric).push(*scorer);
        continue;
      }
      std::string value;
      try {
        const double score = scorer->score(metric);
        value = score_value(score, metric);
        if (sequence) sequence->metrics[i].add(next, score);
      } catch (const std::exception& e) {
        partial = true;
        std::fprintf(stderr, "pixvqa: %s: %s\n", metric.c_str(), e.what());
        send("ERROR", {{"id", id}, {"index", index}, {"metric", metric}, {"reason", "evaluation-failed"}});
        continue;
      }
      if (fipc::pu21(metric)) {
        send("SCORE", {{"id", id}, {"index", index}, {"metric", metric}, {"value", value}, {"clamp", scorer->clamp()}});
      } else {
        send("SCORE", {{"id", id}, {"index", index}, {"metric", metric}, {"value", value}});
      }
    }
    if (banding) {
      score_cambi(id, next, left, rgb, scorer ? &scorer->reference(TemporalInput::Display420) : nullptr, sequence, partial);
      score_cambi(id, next, right, test_pixels, scorer ? &scorer->test(TemporalInput::Display420) : nullptr, sequence, partial);
    }
    if (sequence && sample) {
      left.prepare(rgb, threads);
      right.prepare(test_pixels, threads);
    }
    if (streaming && (sequence->simple.fixed || sequence->cadence().empty())) {
      push_simple(spatial, left, rgb, threads, next, sample);
      push_simple(spatial, right, test_pixels, threads, next, sample);
    }
    if (chip_stream && sequence->cadence().empty()) {
      chips.run(left.chip_model, right.chip_model, threads, [&](FrameChipqa& model, int budget) {
        if (&model == &chips.left) push_chip(left, rgb, budget);
        else push_chip(right, test_pixels, budget);
      });
    }
    if (nr && (!sequence || sequence->schedule.complete(next))) {
      // Hold at most one RGB8 picture per selected side. An unfinished
      // tail never reaches the model and never generates a sample.
      const auto at = sequence ? sequence->schedule.sample_index(next) : next;
      estimate(id, at, model, threads, left, rgb, partial, sequence);
      estimate(id, at, model, threads, right, test_pixels, partial, sequence);
      if (!sequence) model.idle();
    }
    send("ACK", {{"id", id}, {"index", index}});
    ++next;
  }
}

}  // namespace

int run_frame_worker(const char* version, const char* build) {
#ifdef _WIN32
  if (_setmode(_fileno(stdin), _O_BINARY) < 0 || _setmode(_fileno(stdout), _O_BINARY) < 0) return 1;
#else
  // A backend may fail during a write. Keep native scores available.
  std::signal(SIGPIPE, SIG_IGN);
#endif
  try {
    const FrameModelConfig config;
    FrameCvqa model(config);
    FrameSimple spatial(config);
    FrameCvvdp perceptual(config);
    ChipWorkers chips(config);
    std::vector<std::string> configured;
    if (model.configured()) configured.push_back(cvqa);
    if (spatial.configured()) configured.push_back(simple);
    if (perceptual.configured()) configured.push_back("cvvdp");
    if (chips.left.configured()) configured.push_back(chip);
    const std::vector<std::string> available = {
        "psnr", "ssim", "msssim", "pu21-psnr", "pu21-ssim", "pu21-msssim", cvqa, "xpsnr",
#ifdef PIXVQA_HAS_VMAF
        "vmaf", cambi,
#endif
        simple, "cvvdp", chip};
    std::vector<std::string> eligible;
    for (const auto& name : available)
      if (fipc::supports_qcs(name, true)) eligible.push_back(name);
    send("READY", {{"minor", "4"}, {"version", version}, {"build", build}, {"formats", "rgb24,rgb48le"},
                   {"modes", "frame,stream,buffer,capture,cvqa-mos,vmaf-distance,chipqa-preload"}, {"max-side", to_string(fipc::max_dimension)},
                   {"max-bytes", to_string(fipc::max_frame_bytes)}, {"max-frames", to_string(fipc::max_frames)},
                   {"devices", "cpu"}, {"metrics", fipc::join(available)},
                   {"models", configured.empty() ? "none" : fipc::join(configured)}, {"loaded", "none"}, {"qcs", fipc::join(eligible)},
                   {"transfer", "sdr,pq,hlg"}, {"alignment", "2"}, {"min-psnr", "2"}, {"min-ssim", "22"}, {"min-msssim", "22"},
                   {"max-pixels", to_string(fipc::max_pixels)}, {"alignment48", "1"}, {"min48-psnr", "1"},
                   {"min48-ssim", "11"}, {"min48-msssim", "11"}});
    Record request;
    uint64_t previous_id = 0;
    while (receive(request)) {
      if (request.op == "QUIT") {
        request.check("QUIT", {});
        return 0;
      }
      if (request.op == "PRELOAD") {
        require(previous_id == 0, "preload after job");
        if (request.get("metric") == simple) preload(request, spatial);
        else if (request.get("metric") == "cvvdp") preload(request, perceptual);
        else if (request.get("metric") == chip) preload_chip(request, chips);
        else preload(request, model);
        continue;
      }
      require(request.op == "BEGIN", "expected BEGIN or QUIT");
      const auto id = request.integer("id");
      require(id > previous_id, "job ids must increase from a nonzero value");
      previous_id = id;
      serve_job(request, model, spatial, perceptual, chips);
      chips.idle();
      perceptual.idle();
      spatial.idle();
      model.idle();
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pixvqa frame worker: %s\n", e.what());
    return 2;
  }
}

}  // namespace pixvqa
