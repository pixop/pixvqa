#include "frame_ipc.hpp"

#include "frame_catalog.hpp"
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
  bool temporal, valid_format;
  bool want_cvqa, want_simple, want_chip, want_cambi;

  bool includes(const std::string& side) const { return sides == "both" || sides == side; }
  bool selected(const std::string& name) const {
    return std::find(metrics.begin(), metrics.end(), name) != metrics.end();
  }
};

JobRequest parse_begin(Record& begin) {
  JobRequest job{};
  job.id = begin.get("id");
  job.device = parse_device(begin.get("device"));
  job.mode = begin.get("mode");
  job.temporal = job.mode == "buffer" || job.mode == "capture";
  job.metrics = fipc::list(begin.get("metrics"));
  job.sides = begin.get("nr-sides");

  // Metric options are isolated from the envelope. Reject unadvertised
  // fields and options for metrics outside this request.
  Record envelope = begin;
  for (const auto& option : frame_options()) {
    const auto key = "opt-" + option.name;
    if (envelope.fields.erase(key)) {
      require(job.selected(option.metric) && option.accepts(begin.get(key)), "invalid option " + option.name);
    } else {
      begin.fields.emplace(key, option.initial);
    }
  }
  if (job.temporal) {
    for (const auto* key : {"qcs", "ranges", "tick-us", "left-height", "right-height"})
      require(envelope.fields.erase(key) == 1, "incomplete sequence settings");
  }
  envelope.check("BEGIN", {"id", "mode", "count", "metrics", "device", "threads", "width", "height",
                           "format", "left", "right", "left-trc", "right-trc", "reference", "timebase",
                           "fps-num", "fps-den", "fps-confidence", "nr-sides", "canvas", "roi",
                           "left-active", "right-active", "left-nr", "right-nr",
                           "left-color", "right-color", "left-levels", "right-levels"});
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
  require((pixels && pixels <= fipc::max_pixels) || (!width && !height), "invalid frame size");
  job.rate = {begin.integer("fps-num", INT32_MAX), begin.integer("fps-den", INT32_MAX)};
  const auto& confidence = begin.get("fps-confidence");
  require(job.rate.den > 0 &&
              (job.rate.num ? (confidence == "exact" || confidence == "estimated") : confidence == "unknown"),
          "invalid cadence");

  job.want_cvqa = job.selected(cvqa);
  job.want_simple = job.temporal && job.selected(simple);
  job.want_chip = job.temporal && job.selected(chip);
  job.want_cambi = job.selected(cambi);
  if (job.want_cvqa || job.selected(simple) || job.selected(chip) || job.want_cambi)
    require(job.sides == "left" || job.sides == "right" || job.sides == "both", "invalid nr-sides");
  else
    require(job.sides == "none", "unexpected nr-sides");

  const auto& format = begin.get("format");
  job.valid_format = format == "rgb24" || format == "rgb48le";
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
  const auto* contract = fipc::find_metric(metric);
  if (!contract) return "unsupported-metric";
  if (contract->sequence_only() && !job.temporal) return "requires-sequence";
  if (job.device == FrameDevice::Unsupported) return "unsupported-device";
  if (job.device != FrameDevice::Auto && job.device != FrameDevice::Cpu) {
    const bool learned = job.want_cvqa || job.want_simple || job.want_chip || job.selected("cvvdp");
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
    if (job.depth == 8 && ((width % 2) || (height % 2))) return "requires-even-dimensions";
    return {};
  }
  const bool similarity = contract->scale == fipc::MetricContract::Similarity;
  if (job.depth == 8) {
    if ((width % 2) || (height % 2)) return "requires-even-dimensions";
    if (similarity && (width < 22 || height < 22)) return "requires-22x22";
  } else if (similarity && (width < 11 || height < 11)) {
    return "requires-11x11";
  }
  return {};
}

std::string score_value(double value, const std::string& metric) {
  const auto& contract = fipc::contract(metric);
  if (contract.allows_perfect() && value == std::numeric_limits<double>::infinity()) return "inf";
  if (!contract.accepts(value)) throw std::runtime_error("invalid metric score");
  return fipc::decimal(value);
}

void loaded(const std::string& id, const Record& info, const std::string& metric,
            std::vector<fipc::Field> fields = {}) {
  fields.emplace_back("id", id);
  fields.emplace_back("metric", metric);
  for (const auto* key : {"device", "warm", "fallback", "revision", "rss", "allocated", "reserved"})
    fields.emplace_back(key, info.get(key));
  if (const auto* asset = fipc::model_asset(metric)) {
    fields.emplace_back(metric == chip ? "hash-svr-sha256" : "hash-checkpoint-sha256", info.get("checkpoint"));
    fields.emplace_back("hash-" + std::string(asset) + "-sha256", info.get(asset));
  }
  send("MODEL", fields);
}

void preload(const Record& request, FrameModel& model) {
  request.check("PRELOAD", {"id", "metric", "device", "threads", "nr-sides"});
  const auto& metric = request.get("metric");
  const auto& sides = request.get("nr-sides");
  require(request.get("id") == "0" && (fipc::contract(metric).independent()
              ? sides == "both" || sides == "left" || sides == "right" : sides == "none"), "invalid preload");
  const auto info = model.activate(parse_device(request.get("device")), static_cast<int>(request.integer("threads", 256)));
  if (info.op == "ERROR") {
    send("SKIP", {{"id", "0"}, {"metric", metric}, {"reason", info.get("reason")}});
  } else {
    loaded("0", info, metric);
  }
  model.idle();
}

struct Input {
  std::string side;
  const fipc::Picture& picture;
  fipc::Rect region;
  fipc::Rect current{};
  const uint8_t* pixels = nullptr;

  std::string nr_error(const JobRequest& job) const {
    if (job.device == FrameDevice::Unsupported) return "unsupported-device";
    if (!job.valid_format) return "unsupported-wire-format";
    if (!job.temporal && job.mode != "frame") return "requires-frame-mode";
    return fipc::nr_error(picture, job.depth, region);
  }

  uint64_t bytes(fipc::Rect area) const { return area.pixels() * (picture.rgb_depth == 16 ? 6 : 3); }
  size_t stride() const { return static_cast<size_t>(current.w) * (picture.rgb_depth == 16 ? 6 : 3); }

  void read(std::vector<uint8_t>& buffer) {
    const auto size = bytes(current);
    require(size <= buffer.size(), "payload exceeds negotiated buffer");
    if (size) require(std::fread(buffer.data(), 1, size, stdin) == size, "truncated frame payload");
    pixels = buffer.data();
  }

  const uint8_t* crop(fipc::Rect area) const {
    require(current.contains(area), "crop outside payload");
    return pixels + (area.y - current.y) * stride() + (area.x - current.x) * (picture.rgb_depth == 16 ? 6 : 3);
  }
};

// Only the coordinator knows why a metric is unavailable. Keep stable
// reason codes for exports and supply a short hint for metric-specific cases.
void skip(const JobRequest& job, const std::string& metric, const std::string& side,
          const std::string& reason, const FrameSequence* sequence) {
  static const std::map<std::string, std::string> hints = {
      {"missing-python", "requires_Python._Check_the_PixVQA_configuration"},
      {"invalid-learned-config", "needs_a_valid_PixVQA_configuration"},
      {"backend-start-failed", "could_not_start_the_model"},
      {"load-timeout", "timed_out_loading_the_model"},
      {"unknown-cadence", "requires_a_known_frame_rate"},
      {"unsupported-cadence", "cannot_use_this_frame_rate"},
      {"invalid-sampling-period", "cannot_use_this_sampling_interval"},
      {"unsupported-transfer", "requires_SDR,_PQ_or_HLG"},
      {"unsupported-sdr-matrix", "needs_a_valid_SDR_color_matrix"},
      {"unsupported-sdr-primaries", "needs_valid_SDR_color_primaries"},
      {"unknown-source-range-or-depth", "needs_a_known_source_range_and_bit_depth"},
      {"requires-full-range-rgb-at-wire-depth", "requires_full-range_RGB"},
      {"requires-rgb48le-for-hdr", "requires_16-bit_RGB_for_HDR"},
      {"requires-bt2020-hdr", "requires_BT.2020_for_HDR"},
      {"requires-bt709", "requires_BT.709_for_SDR"},
      {"requires-sdr", "requires_SDR"},
      {"requires-hdr-pair", "requires_two_HDR_inputs"},
      {"different-sample-domains", "requires_matching_color_spaces"},
      {"requires-even-dimensions", "requires_even_width_and_height"},
      {"no-visible-content", "needs_a_visible_picture"},
      {"no-overlapping-content", "needs_overlapping_pictures"},
      {"extreme-aspect-ratio", "needs_a_less_extreme_aspect_ratio"},
      {"nr-region-too-large", "needs_a_smaller_picture"},
      {"missing-vmaf-model", "needs_a_valid_VMAF_model_in_PixVQA"},
      {"invalid-vmaf-model", "needs_a_valid_VMAF_model_in_PixVQA"},
      {"libvmaf-unavailable", "requires_PixVQA_with_libvmaf"},
      {"vmaf-distance-for-resolution", "needs_3h_or_5h_at_1080p,_1.5h_or_3h_at_2160p"},
      {"vmaf-needs-1080p-or-2160p", "requires_1920x1080_or_3840x2160"},
      {"requires-11x11", "needs_at_least_11x11_pixels"},
      {"requires-22x22", "needs_at_least_22x22_pixels"},
      {"cvvdp-needs-16x16", "needs_at_least_16x16_pixels"},
      {"incompatible-cvvdp-display", "cannot_use_this_display._Try_the_automatic_display"},
      {"cambi-needs-216x216", "needs_at_least_216x216_pixels"},
      {"chipqa-needs-52x52", "needs_at_least_52x52_pixels"},
      {"need-five-frames", "needs_at_least_five_frames"},
      {"need-32-frames", "needs_32_frames"},
      {"need-eight-spatial-samples", "needs_eight_full_intervals"},
  };
  const auto it = hints.find(reason);
  std::string hint = "none";
  if (it != hints.end()) hint = it->second;
  else if (reason.find("not-configured") != std::string::npos || reason.find("missing-") == 0)
    hint = "is_not_configured_in_PixVQA";
  else if (sequence && reason == "need-two-complete-intervals")
    hint = "needs_" + to_string(sequence->schedule.step * fipc::contract(metric).side.minimum) + "_frames_at_this_sampling_interval";
  const auto& a = job.left.active;
  const auto& b = job.right.active;
  const bool full = reason == "vmaf-needs-1080p-or-2160p" &&
      vmaf_geometry(std::min(a.x + a.w, b.x + b.w) - std::max(a.x, b.x),
                    std::min(a.y + a.h, b.y + b.h) - std::max(a.y, b.y));
  send("SKIP", {{"id", job.id}, {"metric", metric}, {"side", side}, {"reason", reason},
                {"hint", hint}, {"retry", full ? "full" : "none"}});
}

void plan(const JobRequest& job, const std::string& metric, const std::string& side,
          const FrameSequence* sequence, const std::string& display = {}) {
  using M = fipc::MetricContract;
  const auto& m = fipc::contract(metric);
  const auto& picture = side == "right" ? job.right : job.left;
  const auto effective = m.effective(picture, display);
  const bool experimental = m.side.experimental_transfer && effective == m.side.experimental_transfer;
  const auto samples = sequence ? fipc::sampling(m, sequence->schedule, sequence->simple) : fipc::Sampling{1, 1};
  const bool windows = m.reply == M::Windowed;
  const bool midpoint = sequence && m.reply == M::Calibrated;
  const auto strategy = windows ? (sequence->simple.fixed ? "fixed" : "native") :
                        midpoint ? "interval" : m.reply == M::Pooled ? "sequence" : "frame";
  std::string input = "rgb";
  if (m.signal == M::SampleYuv || m.signal == M::TemporalYuv) {
    input = job.depth == 8 ? "bt709-limited-420p8" :
            std::string(picture.hdr() ? "bt2020nc" : "bt709") + "-limited-444p" + (m.signal == M::SampleYuv ? "16" : "10");
    if (m.signal == M::TemporalYuv)
      input += ":order-" + to_string(xpsnr_temporal_order(xpsnr_integer_rate(job.rate.num, job.rate.den)));
  } else if (m.reply == M::Clamped) {
    input = "bt2020-display-nits";
  } else if (m.signal == M::Display420) {
    input = std::string(picture.hdr() ? "bt2020nc-pq" : "bt709") + "-limited-420p" + to_string(depth_8_or_10(job.depth));
  } else if (m.reply == M::Luma) {
    input = "limited-luma" + to_string(depth_8_or_10(job.depth));
  } else if (m.reply == M::Pooled) {
    input = "signal-420";
  }
  send("PLAN", {{"id", job.id}, {"metric", metric}, {"side", side}, {"input", input}, {"effective", effective},
                {"experimental", experimental ? "yes" : "no"}, {"sampling", strategy}, {"step", to_string(samples.step)},
                {"offset", to_string(midpoint ? samples.step / 2 : 0)}, {"minimum", to_string(samples.minimum)},
                {"window", windows ? to_string(fipc::simple_window) : "0"}});
}

struct CvqaSamples {
  FrameSequence::Metric* stats = nullptr;
  std::vector<uint8_t> pq8;

  void prepare(const Input& input, int threads) {
    if (!pq8.empty()) return;
    try {
      pq8 = FrameCvqa::prepare(input.crop(input.picture.nr), input.stride(), input.picture, threads);
    } catch (const std::bad_alloc&) {
      // An empty midpoint is reported at the end of its interval.
    }
  }

  void estimate(const std::string& id, uint64_t position, FrameCvqa& model, int threads,
                const Input& input, bool& partial);
  void finish(const FrameSequence& sequence, FrameCvqa& model, const Input& input, uint64_t count);
};

struct SimpleStream {
  std::string failure;

  void push(FrameSimple& model, const Input& input, int threads, uint64_t index,
            const std::vector<uint8_t>* rendered) {
    if (!failure.empty()) return;
    const auto& p = input.picture;
    const auto reply = model.append(input.side, index, input.crop(p.nr), input.stride(), p, threads, rendered);
    if (reply.op == "ERROR") failure = reply.get("reason");
  }

  void finish(const std::string& id, FrameSequence& sequence, FrameSimple& model,
              const Input& input, uint64_t count, bool& partial) const;
};

struct CambiScores {
  FrameCambi meter;
  FrameSequence::Metric* stats = nullptr;
  bool failed = false;

  void score(const std::string& id, uint64_t index, const Input& input, const Frame* paired, bool& partial);
};

struct ChipStream {
  explicit ChipStream(const Input& source) : input(source) {}
  const Input& input;
  std::vector<uint16_t> planes;
  Record result;
  std::string failure;

  void push(FrameChipqa& model, int threads);
  void finish(const FrameSequence& sequence, FrameChipqa& model, uint64_t count);
  void report(const std::string& id, FrameSequence& sequence, uint64_t count, bool& partial) const;
};

// Each accepted operation lives for one side of one job. The worker processes
// outlive the job, including when a capture is cancelled.
struct JobSide {
  Input input;
  std::optional<CvqaSamples> samples{};
  std::optional<SimpleStream> motion{};
  std::optional<CambiScores> banding{};
  std::unique_ptr<ChipStream> extractor{};

  bool every_frame() const { return motion || extractor || banding; }

  std::vector<uint8_t>* shared_pq(fipc::Rect roi) {
    const auto& p = input.picture;
    if (samples && p.transfer == "hlg" && roi.contains(p.nr) && p.nr.contains(roi)) return &samples->pq8;
    return nullptr;
  }
};

bool negotiate_cambi(const JobRequest& job, JobSide& left, JobSide& right, bool vmaf,
                     FrameSequence* sequence, bool& partial) {
  bool accepted = false;
  for (auto* side : {&left, &right}) {
    auto& input = side->input;
    if (!job.includes(input.side)) continue;
    const auto& p = input.picture;
    auto reason = input.nr_error(job);
    if (reason.empty()) reason = fipc::contract(cambi).side_error(p);
    if (reason.empty()) {
      // Negotiate before adding any other independent crops to the paired ROI.
      const bool shared = vmaf && input.region.contains(p.nr) && p.nr.contains(input.region);
      reason = side->banding.emplace().meter.start(p, job.threads, shared);
    }
    if (!reason.empty()) {
      side->banding.reset();
      skip(job, cambi, input.side, reason, sequence);
      partial = true;
      continue;
    }
    if (!accepted) {
      auto& fields = side->banding->meter.metadata;
      fields.insert(fields.begin(), {{"id", job.id}, {"metric", cambi}, {"device", "cpu"}});
      send("MODEL", fields);
      accepted = true;
    }
    if (sequence) side->banding->stats = &sequence->accept(cambi, input.side);
    input.region = input.region.joined(p.nr);
    plan(job, cambi, input.side, sequence);
  }
  return accepted;
}

void CambiScores::score(const std::string& id, uint64_t index, const Input& input, const Frame* paired, bool& partial) {
  const auto& p = input.picture;
  std::vector<fipc::Field> row{{"id", id}, {"index", to_string(index)}, {"metric", cambi}, {"side", input.side}};
  if (!failed) {
    try {
      const auto value = meter.score(input.crop(p.nr), input.stride(), paired);
      row.emplace_back("value", score_value(value, cambi));
      if (stats) stats->add(index, value);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "pixvqa: cambi: %s\n", e.what());
      failed = partial = true;
    }
  }
  if (failed) {
    row.emplace_back("reason", "evaluation-failed");
    send("ERROR", row);
  } else {
    send("SCORE", row);
  }
}

std::vector<fipc::Field> mos_notes(const JobRequest& job, const std::string& metric, const FrameSequence* sequence) {
  if (metric != cvqa || !sequence) return {};

  std::vector<fipc::Field> fields;
  for (const std::string side : {"left", "right"}) {
    const auto height = sequence->mos_height(side);
    if (job.includes(side) && !fipc::mos_anchor(height))
      fields.emplace_back("text-mos-note-" + side, to_string(height) + "p,_provisional");
  }
  return fields;
}

// Each model loads at most once per request. A rejected side must leave the
// other side and the already accepted native crop intact.
template <class Load>
bool negotiate_model(const JobRequest& job, const std::string& metric, JobSide& left, JobSide& right,
                     bool& partial, FrameSequence* sequence, Load load) {
  const bool motion = metric == simple;
  Record info;
  bool accepted = false;
  for (auto* side : {&left, &right}) {
    auto& input = side->input;
    if (!job.includes(input.side)) continue;
    auto reason = input.nr_error(job);
    if (reason.empty()) reason = fipc::contract(metric).side_error(input.picture);
    if (reason.empty() && sequence) reason = motion ? sequence->simple_error(job.count) : sequence->nr_error(job.count);
    if (reason.empty()) {
      if (info.op.empty()) {
        info = load();
        if (info.op == "LOADED") loaded(job.id, info, metric, mos_notes(job, metric, sequence));
      }
      if (info.op == "ERROR") reason = info.get("reason");
    }
    if (reason.empty()) {
      if (motion) side->motion.emplace();
      else {
        auto& samples = side->samples.emplace();
        if (sequence) samples.stats = &sequence->accept(cvqa, input.side);
      }
      input.region = input.region.joined(input.picture.nr);
      plan(job, metric, input.side, sequence);
      accepted = true;
    } else {
      skip(job, metric, input.side, reason, sequence);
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

  template <typename State, typename Fn>
  void run(State* a, State* b, int threads, Fn work) {
    const int budget = threads ? threads : std::min(logical_processors(), 8);
    if (!a || !b || budget <= 1) {
      if (a) work(*a, left, budget);
      if (b) work(*b, right, budget);
      return;
    }
    if (!helper_) helper_.emplace(1);
    auto pending = helper_->submit([&] { work(*a, left, budget / 2); });
    try {
      work(*b, right, budget - budget / 2);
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
  workers.run(sides == "right" ? nullptr : &a, sides == "left" ? nullptr : &b,
              static_cast<int>(request.integer("threads", 256)),
              [](Record& info, FrameChipqa& model, int budget) { info = model.activate(FrameDevice::Cpu, budget); });
  if (a.op == "ERROR" || b.op == "ERROR") {
    send("SKIP", {{"id", "0"}, {"metric", chip}, {"reason", (a.op == "ERROR" ? a : b).get("reason")}});
  } else {
    loaded("0", sides == "right" || (sides == "both" && b.get("warm") == "no") ? b : a, chip);
  }
  workers.idle();
}

bool negotiate_chip(const JobRequest& job, JobSide& left, JobSide& right, ChipWorkers& workers, FrameSequence* sequence, bool& partial) {
  const auto prepare = [&](JobSide& side) {
    auto& input = side.input;
    if (!job.includes(input.side)) return std::string{};
    auto reason = input.nr_error(job);
    if (reason.empty() && job.count && job.count < fipc::chipqa_min_frames) reason = "need-five-frames";
    if (reason.empty()) reason = fipc::contract(chip).side_error(input.picture);
    if (reason.empty()) side.extractor = std::make_unique<ChipStream>(input);
    return reason;
  };
  auto left_error = prepare(left);
  auto right_error = prepare(right);
  workers.run(left.extractor.get(), right.extractor.get(), job.threads,
              [](ChipStream& stream, FrameChipqa& model, int budget) {
                stream.result = model.start(stream.input.picture, budget);
              });
  const Record* info = nullptr;
  const auto accept = [&](JobSide& side, std::string reason) {
    auto& stream = side.extractor;
    auto& input = side.input;
    if (stream && stream->result.op == "ERROR") reason = stream->result.get("reason");
    if (!reason.empty()) {
      stream.reset();
      skip(job, chip, input.side, reason, nullptr);
      partial = true;
    } else if (stream) {
      input.region = input.region.joined(input.picture.nr);
      plan(job, chip, input.side, sequence);
      if (!info || stream->result.get("warm") == "no") info = &stream->result;
    }
  };
  accept(left, left_error);
  accept(right, right_error);
  if (info) {
    const bool hlg = (left.extractor && job.left.transfer == "hlg") || (right.extractor && job.right.transfer == "hlg");
    loaded(job.id, *info, chip, {{"bool-experimental-hlg", hlg ? "yes" : "no"}});
  }
  return info != nullptr;
}

void ChipStream::push(FrameChipqa& model, int threads) {
  if (!failure.empty()) return;
  pack_signal_420(input.crop(input.picture.nr), input.stride(), input.picture, threads, planes);
  const auto reply = model.append(planes);
  if (reply.op == "ERROR") failure = reply.get("reason");
}

void ChipStream::finish(const FrameSequence& sequence, FrameChipqa& model, uint64_t count) {
  if (failure.empty()) failure = sequence.cadence();
  if (failure.empty() && count < fipc::chipqa_min_frames) failure = "need-five-frames";
  if (failure.empty()) {
    result = model.finish(count);
    if (result.op == "ERROR") failure = result.get("reason");
  }
}

void report_summary(const std::string& id, const FrameSequence& sequence, uint64_t count,
                    const FrameSequence::Metric& metric, bool& partial) {
  const auto summary = sequence.summary(id, count, metric);
  if (summary.failed) partial = true;
  send("SUMMARY", summary.fields);
}

void ChipStream::report(const std::string& id, FrameSequence& sequence, uint64_t count, bool& partial) const {
  auto& metric = sequence.accept(chip, input.side);
  metric.pool.failure = failure;
  if (failure.empty()) metric.pool.value = result.get("value");
  metric.pool.metadata = {{"rss", failure.empty() ? result.get("rss") : "0"}, {"allocated", "0"}, {"reserved", "0"}};
  report_summary(id, sequence, count, metric, partial);
}

void SimpleStream::finish(const std::string& id, FrameSequence& sequence, FrameSimple& model,
                          const Input& input, uint64_t count, bool& partial) const {
  auto& metric = sequence.accept(simple, input.side);
  auto& reason = metric.pool.failure;
  reason = failure.empty() ? sequence.simple_error(count) : failure;
  const auto windows = count / sequence.simple.step;
  Record result;
  if (reason.empty()) {
    metric.raw.resize(windows);
    result = model.trace(input.side, count, metric.raw);
    if (result.op == "ERROR") reason = result.get("reason");
    else if (!metric.agrees_with_pool(result.get("value"))) reason = "pool-mismatch";
    else metric.pool.value = result.get("value");
  }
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
  for (const auto* key : {"rss", "allocated", "reserved"})
    metric.pool.metadata.emplace_back(key, reason.empty() ? result.get(key) : "0");
  report_summary(id, sequence, count, metric, partial);
}

void CvqaSamples::estimate(const std::string& id, uint64_t position, FrameCvqa& model, int threads,
                           const Input& input, bool& partial) {
  const auto index = to_string(position);
  const auto& p = input.picture;
  const auto result = stats && pq8.empty()
      ? Record{"ERROR", {{"reason", "out-of-memory"}}}
      : model.estimate(stats ? nullptr : input.crop(p.nr), input.stride(), p, threads, pq8);
  pq8.clear();
  if (result.op == "ERROR") {
    send("ERROR", {{"id", id}, {"index", index}, {"metric", cvqa}, {"side", input.side}, {"reason", result.get("reason")}});
    partial = true;
    return;
  }
  if (stats) stats->sample(position, result);
  send("SCORE", {{"id", id}, {"index", index}, {"metric", cvqa}, {"side", input.side},
                 {"raw", result.get("raw")}, {"value", result.get("value")},
                 {"rss", result.get("rss")}, {"allocated", result.get("allocated")}, {"reserved", result.get("reserved")}});
}

void CvqaSamples::finish(const FrameSequence& sequence, FrameCvqa& model, const Input& input, uint64_t count) {
  auto& metric = *stats;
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

struct PairedMetric {
  std::string name;
  std::unique_ptr<FrameTemporal> temporal;
  FrameSequence::Metric* stats;
};

// Stop-and-wait gives the reader a strict bound of one outstanding pair.
// All conversion and kernel buffers are owned by this job, never by the next.
void serve_job(Record& begin, FrameCvqa& model, FrameSimple& spatial, FrameCvvdp& perceptual,
               ChipWorkers& chips) {
  const auto job = parse_begin(begin);
  const auto& id = job.id;
  const auto count = job.count;
  const int threads = job.threads;
  std::optional<FrameSequence> state;
  if (job.temporal) state.emplace(begin, job.metrics);
  auto* sequence = state ? &*state : nullptr;
  std::string display;
  std::vector<PairedMetric> comparisons;
  bool partial = false;
  for (const auto& metric : job.metrics) {
    if ((job.want_cvqa && metric == cvqa) || (job.want_simple && metric == simple) ||
        (job.want_chip && metric == chip) || (job.want_cambi && metric == cambi)) continue;
    auto reason = rejection(metric, job);
    std::unique_ptr<FrameTemporal> temporal;
    if (reason.empty() && fipc::deferred(metric)) {
      temporal = std::make_unique<FrameTemporal>();
      auto& meter = *temporal;
      if (metric == "cvvdp") {
        display = fipc::cvvdp_display(job.left, job.right, begin.get("opt-cvvdp-display"));
        reason = display.empty() ? "incompatible-cvvdp-display" : meter.start_cvvdp(perceptual, begin, job.device, display, job.depth, threads);
        if (reason.empty()) {
          const bool pq = fipc::cvvdp_renders_pq(display);
          loaded(id, meter.model_info, metric, {{"text-display", display},
              {"bool-hlg-to-pq-ref", pq && job.left.transfer == "hlg" ? "yes" : "no"},
              {"bool-hlg-to-pq-dist", pq && job.right.transfer == "hlg" ? "yes" : "no"}});
        } else display.clear();
      } else {
        reason = meter.start(metric, begin, job.roi.w, job.roi.h, job.depth, job.left.hdr(), threads);
        if (reason.empty() && !meter.metadata.empty()) send("MODEL", meter.metadata);
      }
    }
    if (reason.empty()) {
      plan(job, metric, "pair", sequence, display);
      comparisons.push_back({metric, std::move(temporal), sequence ? &sequence->accept(metric) : nullptr});
    } else {
      const auto* spec = fipc::find_metric(metric);
      if (spec && spec->independent()) {
        for (const auto* side : {"left", "right"})
          if (job.includes(side)) skip(job, metric, side, reason, sequence);
      } else {
        skip(job, metric, "pair", reason, sequence);
      }
      partial = true;
    }
  }
  std::vector<std::string> native;
  for (const auto& comparison : comparisons) native.push_back(comparison.name);
  const auto paired = native.empty() ? fipc::Rect{} : job.roi;
  JobSide left{{"left", job.left, paired}}, right{{"right", job.right, paired}};
  const bool banding = job.want_cambi && negotiate_cambi(job, left, right,
      std::find(native.begin(), native.end(), "vmaf") != native.end(), sequence, partial);
  const bool nr = job.want_cvqa && negotiate_model(job, cvqa, left, right, partial, sequence, [&] {
    return model.activate(job.device, threads);
  });
  const bool streaming = job.want_simple && negotiate_model(job, simple, left, right, partial, sequence, [&] {
    return spatial.start(job.device, threads, sequence->simple.step, sequence->simple.fixed);
  });
  const bool chip_stream = job.want_chip && negotiate_chip(job, left, right, chips, sequence, partial);
  if (native.empty() && !banding && !nr && !streaming && !chip_stream) {
    send("DONE", {{"id", id}, {"count", "0"}, {"span-us", "0"}, {"status", "unavailable"}});
    return;
  }

  std::optional<FrameMetrics> scorer;
  if (!native.empty()) scorer.emplace(job.roi.w, job.roi.h, threads, job.left, job.right, native, fipc::cvvdp_renders_pq(display));
  // One reusable buffer for native-only streams. Read both NR payloads
  // before inference so that a slow model cannot stall the sender mid-write.
  auto& lhs = left.input;
  auto& rhs = right.input;
  const bool dense = left.every_frame() || right.every_frame();
  std::vector<uint8_t> rgb(lhs.bytes(lhs.region)), other(nr || dense ? rhs.bytes(rhs.region) : 0);
  // Advertise the independent crops for the next pair on the existing
  // stop-and-wait reply. A paired crop is always needed for active comparisons.
  bool sample = false;
  const auto next_input = [&](uint64_t index) {
    if (count && index == count) return "none";
    sample = nr && (!sequence || sequence->schedule.midpoint(index, count));
    const bool a = left.every_frame() || (sample && left.samples);
    const bool b = right.every_frame() || (sample && right.samples);
    lhs.current = a ? lhs.region : paired;
    rhs.current = b ? rhs.region : paired;
    return a ? (b ? "both" : "left") : (b ? "right" : "none");
  };
  send("ACCEPT", {{"id", id}, {"next", next_input(0)}});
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
      for (auto& comparison : comparisons) {
        if (!comparison.temporal) continue;
        const auto& metric = comparison.name;
        auto& meter = *comparison.temporal;
        meter.finish(next, sequence ? sequence->cadence() : "");
        if (!meter.error.empty()) partial = true;
        if (comparison.stats) {
          auto& pool = comparison.stats->pool;
          pool.failure = meter.error;
          if (pool.failure.empty()) pool.value = score_value(meter.pooled, metric);
        }
        for (uint64_t at = 0; at < next; ++at) {
          if (!meter.error.empty()) {
            send("ERROR", {{"id", id}, {"index", to_string(at)}, {"metric", metric}, {"side", "pair"}, {"reason", meter.error}});
            continue;
          }
          const double value = meter.score(at);
          if (comparison.stats) comparison.stats->add(at, value);
          send("SCORE", {{"id", id}, {"index", to_string(at)}, {"metric", metric}, {"side", "pair"}, {"value", score_value(value, metric)}});
        }
      }
      if (sequence) {
        for (auto* side : {&left, &right})
          if (side->samples) side->samples->finish(*sequence, model, side->input, next);
        for (const auto& metric : sequence->metrics()) report_summary(id, *sequence, next, metric, partial);
        for (auto* side : {&left, &right})
          if (side->motion) side->motion->finish(id, *sequence, spatial, side->input, next, partial);
        if (chip_stream) {
          chips.run(left.extractor.get(), right.extractor.get(), threads,
                    [&](ChipStream& stream, FrameChipqa& worker, int) { stream.finish(*sequence, worker, next); });
          for (auto* side : {&left, &right})
            if (side->extractor) side->extractor->report(id, *sequence, next, partial);
        }
      }
      send("DONE", {{"id", id}, {"count", to_string(next)}, {"span-us", span}, {"status", partial ? "partial" : "ok"}});
      return;
    }
    request.check("FRAME", {"id", "index", "pts", "duration", "left-pts", "right-pts", "left-key", "right-key",
                            "left-bytes", "right-bytes"});
    require(request.integer("index") == next && next < (count ? count : fipc::max_frames), "unexpected frame index");
    require(request.integer("left-bytes") == lhs.bytes(lhs.current) &&
            request.integer("right-bytes") == rhs.bytes(rhs.current), "bad payload length");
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
    // Keep the negotiated scratch space across sparse frames. Resizing
    // from zero would clear an entire 4K payload before each read.
    lhs.read(rgb);
    if (scorer) scorer->set_reference(lhs.crop(job.roi), lhs.stride(), sample ? left.shared_pq(job.roi) : nullptr);
    rhs.read(sample || dense ? other : rgb);
    if (scorer) scorer->set_test(rhs.crop(job.roi), rhs.stride(), sample ? right.shared_pq(job.roi) : nullptr);

    const auto index = to_string(next);
    for (auto& comparison : comparisons) {
      const auto& metric = comparison.name;
      if (comparison.temporal) {
        comparison.temporal->push(*scorer);
        continue;
      }
      std::string value;
      try {
        const double score = scorer->score(metric);
        value = score_value(score, metric);
        if (comparison.stats) comparison.stats->add(next, score);
      } catch (const std::exception& e) {
        partial = true;
        std::fprintf(stderr, "pixvqa: %s: %s\n", metric.c_str(), e.what());
        send("ERROR", {{"id", id}, {"index", index}, {"metric", metric}, {"side", "pair"}, {"reason", "evaluation-failed"}});
        continue;
      }
      if (fipc::contract(metric).reply == fipc::MetricContract::Clamped) {
        send("SCORE", {{"id", id}, {"index", index}, {"metric", metric}, {"side", "pair"}, {"value", value}, {"clamp", scorer->clamp()}});
      } else {
        send("SCORE", {{"id", id}, {"index", index}, {"metric", metric}, {"side", "pair"}, {"value", value}});
      }
    }
    if (left.banding)
      left.banding->score(id, next, lhs, scorer ? &scorer->reference(TemporalInput::Display420) : nullptr, partial);
    if (right.banding)
      right.banding->score(id, next, rhs, scorer ? &scorer->test(TemporalInput::Display420) : nullptr, partial);
    for (auto* side : {&left, &right}) {
      if (sequence && sample && side->samples) side->samples->prepare(side->input, threads);
      if (side->motion && (sequence->simple.fixed || sequence->cadence().empty())) {
        const auto* rendered = sample && side->samples ? &side->samples->pq8 : nullptr;
        side->motion->push(spatial, side->input, threads, next, rendered);
      }
    }
    if (chip_stream && sequence->cadence().empty()) {
      chips.run(left.extractor.get(), right.extractor.get(), threads,
                [](ChipStream& stream, FrameChipqa& worker, int budget) { stream.push(worker, budget); });
    }
    if (nr && (!sequence || sequence->schedule.complete(next))) {
      // Hold at most one RGB8 picture per selected side. An unfinished
      // tail never reaches the model and never generates a sample.
      const auto at = sequence ? sequence->schedule.sample_index(next) : next;
      for (auto* side : {&left, &right})
        if (side->samples) side->samples->estimate(id, at, model, threads, side->input, partial);
      if (!sequence) model.idle();
    }
    send("ACK", {{"id", id}, {"index", index}, {"next", next_input(next + 1)}});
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
    send("READY", {{"minor", fipc::minor_version}, {"version", version}, {"build", build}, {"formats", "rgb24,rgb48le"},
                   {"modes", "frame,stream,buffer,capture"}, {"max-side", to_string(fipc::max_dimension)},
                   {"max-bytes", to_string(fipc::max_frame_bytes)}, {"max-frames", to_string(fipc::max_frames)},
                   {"max-pixels", to_string(fipc::max_pixels)}});
    Record request;
    uint64_t previous_id = 0;
    while (receive(request)) {
      if (request.op == "QUIT") {
        request.check("QUIT", {});
        return 0;
      }
      if (request.op == "DESCRIBE") {
        request.check("DESCRIBE", {});
        describe_catalog(configured, send);
        continue;
      }
      if (request.op == "PRELOAD") {
        require(previous_id == 0, "preload after job");
        const auto& metric = request.get("metric");
        if (metric == cvqa) preload(request, model);
        else if (metric == simple) preload(request, spatial);
        else if (metric == "cvvdp") preload(request, perceptual);
        else if (metric == chip) preload_chip(request, chips);
        else require(false, "invalid preload");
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
