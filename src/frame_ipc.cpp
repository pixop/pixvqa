#include "frame_ipc.hpp"

#include "frame_cvqa.hpp"
#include "frame_metrics.hpp"
#include "frame_sequence.hpp"
#include "pixvqa/fipc.hpp"

#include <cmath>
#include <csignal>
#include <cstdio>
#include <iomanip>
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

struct Pair {
  fipc::Picture left, right;
  std::string unsupported;
  int depth = 8;
};

Pair describe(const Record& begin, bool extended, int width, int height) {
  Pair pair;
  const auto& format = begin.get("format");
  if (!extended) {
    // v3.0 specified only this SDR profile and carries no color metadata.
    if (format != "rgb24" || begin.get("left-trc") != "sdr" || begin.get("right-trc") != "sdr")
      pair.unsupported = "requires-sdr-rgb24";
    pair.left.rgb_depth = pair.right.rgb_depth = 8;
    return pair;
  }
  const auto dimensions = components(begin.get("canvas"), 2);
  const fipc::Rect canvas{0, 0, int(fipc::number(dimensions[0], INT32_MAX)), int(fipc::number(dimensions[1], INT32_MAX))};
  const auto roi = rectangle(begin.get("roi"));
  require(roi.w == width && roi.h == height, "region and payload dimensions differ");
  pair.left = picture(begin, "left", canvas, roi);
  pair.right = picture(begin, "right", canvas, roi);
  pair.depth = format == "rgb48le" ? 16 : 8;
  if (format != "rgb24" && format != "rgb48le") pair.unsupported = "unsupported-wire-format";
  if (pair.unsupported.empty()) pair.unsupported = pair.left.unsupported(pair.depth);
  if (pair.unsupported.empty()) pair.unsupported = pair.right.unsupported(pair.depth);
  return pair;
}

std::string rejection(const std::string& metric, const Record& request, const Pair& pair, int width, int height) {
  if (!fipc::sequence_metric(metric) || metric == "cvqa-hdr-nr") return "unsupported-metric";
  if (request.get("device") != "auto" && request.get("device") != "cpu" &&
      (!request.fields.count("nr-sides") || request.get("nr-sides") == "none"))
    return "unsupported-device";
  if (!width || !height) return "no-overlapping-content";
  if (!pair.unsupported.empty()) return pair.unsupported;
  const auto reason = fipc::domain_error(pair.left, pair.right, metric);
  if (!reason.empty()) return reason;
  if (pair.depth == 8) {
    if ((width % 2) || (height % 2)) return "requires-even-dimensions";
    if (metric != "psnr" && (width < 22 || height < 22)) return "requires-22x22";
  } else if (metric != "psnr" && metric != "pu21-psnr" && (width < 11 || height < 11)) {
    return "requires-11x11";
  }
  return {};
}

std::string score_value(double value, const std::string& metric) {
  if ((metric == "psnr" || metric == "pu21-psnr") && value == std::numeric_limits<double>::infinity()) return "inf";
  if (!std::isfinite(value)) throw std::runtime_error("nonfinite metric");
  std::ostringstream result;
  result.imbue(std::locale::classic());
  result << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
  return result.str();
}

const std::string cvqa = "cvqa-hdr-nr";

void loaded(const std::string& id, const Record& info) {
  send("LOADED", {{"id", id}, {"metric", cvqa}, {"device", info.get("device")}, {"warm", info.get("warm")},
                  {"fallback", info.get("fallback")}, {"revision", info.get("revision")},
                  {"checkpoint", info.get("checkpoint")}, {"profile", info.get("profile")},
                  {"rss", info.get("rss")}, {"allocated", info.get("allocated")}, {"reserved", info.get("reserved")}});
}

void preload(const Record& request, FrameCvqa& model) {
  request.check("PRELOAD", {"id", "metric", "device", "threads"});
  require(request.get("id") == "0" && request.get("metric") == cvqa, "invalid preload");
  const auto info = model.activate(request.get("device"), static_cast<int>(request.integer("threads", 256)));
  if (info.op == "ERROR") {
    send("SKIP", {{"id", "0"}, {"metric", cvqa}, {"reason", info.get("reason")}});
  } else {
    loaded("0", info);
  }
  model.idle();
}

struct Input {
  std::string side;
  const fipc::Picture& picture;
  fipc::Rect region;
  bool estimate = false;
  std::vector<uint8_t> pq8{};
  size_t meter = 0;
  fipc::Rect current{};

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

  uint64_t bytes() const { return region.pixels() * (picture.rgb_depth == 16 ? 6 : 3); }
  size_t stride() const { return static_cast<size_t>(current.w) * (picture.rgb_depth == 16 ? 6 : 3); }

  const uint8_t* crop(const std::vector<uint8_t>& pixels, fipc::Rect area) const {
    require(current.contains(area), "crop outside payload");
    return pixels.data() + (area.y - current.y) * stride() + (area.x - current.x) * (picture.rgb_depth == 16 ? 6 : 3);
  }
};

bool negotiate_nr(const Record& begin, FrameCvqa& model, int depth, int threads,
                  Input& left, Input& right, bool& partial, const FrameSequence* sequence) {
  const auto& id = begin.get("id");
  const auto& sides = begin.get("nr-sides");
  require(sides == "left" || sides == "right" || sides == "both", "invalid nr-sides");
  Record info;
  for (auto* input : {&left, &right}) {
    if (sides != "both" && sides != input->side) continue;
    std::string reason = fipc::nr_error(input->picture, depth, input->region);
    if (reason.empty() && sequence) reason = sequence->nr_error(begin.integer("count"));
    if (!sequence && begin.get("mode") != "frame") reason = "requires-frame-mode";
    if (begin.get("format") != "rgb24" && begin.get("format") != "rgb48le") reason = "unsupported-wire-format";
    if (reason.empty()) {
      if (info.op.empty()) {
        info = model.activate(begin.get("device"), threads);
        if (info.op == "LOADED") loaded(id, info);
      }
      if (info.op == "ERROR") reason = info.get("reason");
    }
    if (reason.empty()) {
      input->estimate = true;
      input->region = input->region.joined(input->picture.nr);
    } else {
      send("SKIP", {{"id", id}, {"metric", cvqa}, {"side", input->side}, {"reason", reason}});
      partial = true;
    }
  }
  return left.estimate || right.estimate;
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

// Stop-and-wait gives the reader a strict bound of one outstanding pair.
// All conversion and kernel buffers are owned by this job, never by the next.
void serve_job(const Record& begin, FrameCvqa& model) {
  const bool extended = begin.fields.count("canvas") != 0;
  const bool independent = begin.fields.count("nr-sides") != 0;
  const std::initializer_list<const char*> extra = {
      "canvas", "roi", "left-active", "right-active", "left-nr", "right-nr",
      "left-color", "right-color", "left-levels", "right-levels"};
  const std::initializer_list<const char*> side_extra = {
      "canvas", "roi", "left-active", "right-active", "left-nr", "right-nr",
      "left-color", "right-color", "left-levels", "right-levels", "nr-sides"};
  const bool temporal = begin.fields.count("qcs") != 0;
  Record envelope = begin;
  if (temporal) {
    require(independent && (begin.get("mode") == "buffer" || begin.get("mode") == "capture"), "invalid sequence mode");
    for (const auto* key : {"qcs", "ranges", "tick-us", "cvqa-interval"})
      require(envelope.fields.erase(key) == 1, "incomplete sequence settings");
  }
  envelope.check("BEGIN", {"id", "mode", "count", "metrics", "device", "threads", "width", "height",
                        "format", "left", "right", "left-trc", "right-trc", "reference", "timebase",
                        "fps-num", "fps-den", "fps-confidence"},
              independent ? side_extra : extended ? extra : std::initializer_list<const char*>{});
  const auto& id = begin.get("id");
  const auto count = begin.integer("count", fipc::max_frames);
  const auto& mode = begin.get("mode");
  require((mode == "frame" && count == 1) || mode == "stream" || mode == "buffer" || mode == "capture",
          "invalid mode/count");
  if (temporal) require((mode == "buffer") == (count > 0), "buffer needs a count and capture needs an open stream");
  require(begin.get("left") != begin.get("right") && begin.get("reference") == "left", "invalid reference order");
  require(begin.get("timebase") == "1:1000000", "timestamps must be microseconds");
  const int width = static_cast<int>(begin.integer("width", fipc::max_dimension));
  const int height = static_cast<int>(begin.integer("height", fipc::max_dimension));
  const int threads = static_cast<int>(begin.integer("threads", 256));
  const uint64_t pixels = static_cast<uint64_t>(width) * height;
  require((pixels && pixels <= fipc::max_pixels) || (independent && !width && !height), "invalid frame size");
  const Pair pair = describe(begin, extended, width, height);
  const auto numerator = begin.integer("fps-num", INT32_MAX);
  const auto& confidence = begin.get("fps-confidence");
  require(begin.integer("fps-den", INT32_MAX) > 0 &&
              (numerator ? (confidence == "exact" || confidence == "estimated") : confidence == "unknown"),
          "invalid cadence");

  const auto selection = fipc::list(begin.get("metrics"));
  std::optional<FrameSequence> job;
  if (temporal) job.emplace(begin, selection);
  auto* sequence = job ? &*job : nullptr;
  std::vector<std::string> native;
  bool partial = false;
  for (const auto& metric : selection) {
    if (independent && metric == cvqa) continue;
    const auto reason = rejection(metric, begin, pair, width, height);
    if (reason.empty()) {
      native.push_back(metric);
    } else {
      send("SKIP", {{"id", id}, {"metric", metric}, {"reason", reason}});
      partial = true;
    }
  }
  const fipc::Rect roi = extended ? rectangle(begin.get("roi")) : fipc::Rect{0, 0, width, height};
  const auto paired = native.empty() ? fipc::Rect{} : roi;
  Input left{"left", pair.left, paired}, right{"right", pair.right, paired};
  bool nr = false;
  if (independent) {
    if (std::find(selection.begin(), selection.end(), cvqa) != selection.end()) {
      nr = negotiate_nr(begin, model, pair.depth, threads, left, right, partial, sequence);
    } else {
      require(sequence && begin.get("nr-sides") == "none", "nr-sides without cvqa-hdr-nr");
    }
  }
  if (sequence) {
    for (const auto& metric : native) sequence->accept(metric);
    for (auto* input : {&left, &right}) {
      if (!input->estimate) continue;
      input->meter = sequence->metrics.size();
      sequence->accept(cvqa, input->side);
    }
  }
  if (native.empty() && !nr) {
    send("DONE", {{"id", id}, {"count", "0"}, {"span-us", "0"}, {"status", "unavailable"}});
    return;
  }

  std::optional<FrameMetrics> scorer;
  if (!native.empty()) scorer.emplace(width, height, threads, pair.left, pair.right, native);
  // One reusable buffer for native-only streams. Read both NR payloads
  // before inference so that a slow model cannot stall the sender mid-write.
  std::vector<uint8_t> rgb(left.bytes()), other(nr ? right.bytes() : 0);
  if (independent) {
    auto accepted = native;
    if (nr) accepted.push_back(cvqa);
    const auto sides = left.estimate ? (right.estimate ? "both" : "left") : (right.estimate ? "right" : "none");
    std::vector<fipc::Field> plan{{"id", id}, {"metrics", fipc::join(accepted)}, {"device", native.empty() ? "none" : "cpu"},
                                 {"nr-sides", sides}, {"left-region", left.region.str()}, {"right-region", right.region.str()}};
    if (sequence) plan.emplace_back("cvqa-step", nr ? to_string(sequence->schedule.step) : "0");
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
      if (sequence) {
        for (const auto& metric : sequence->metrics)
          send("SUMMARY", sequence->summary(id, next, metric, model, partial));
      }
      send("DONE", {{"id", id}, {"count", to_string(next)}, {"span-us", span}, {"status", partial ? "partial" : "ok"}});
      return;
    }
    request.check("FRAME", {"id", "index", "pts", "duration", "left-pts", "right-pts", "left-key", "right-key",
                            "left-bytes", "right-bytes"});
    require(request.integer("index") == next && next < (count ? count : fipc::max_frames), "unexpected frame index");
    const bool sample = nr && (!sequence || sequence->schedule.midpoint(next, count));
    left.current = sample ? left.region : paired;
    right.current = sample ? right.region : paired;
    const auto bytes = [&](const Input& input) { return input.current.pixels() * (pair.depth == 16 ? 6 : 3); };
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
    // On non-midpoints only native crops cross the public pipe. No NR
    // payload is needed then, even if the full valid picture is larger.
    // Keep the negotiated scratch space across sparse frames. Resizing
    // from zero would clear an entire 4K payload before each read.
    read_picture(rgb, bytes(left));
    if (scorer) scorer->set_reference(left.crop(rgb, roi), left.stride(), sample ? left.shared_pq(roi) : nullptr);
    auto& test_pixels = sample ? other : rgb;
    read_picture(test_pixels, bytes(right));
    if (scorer) scorer->set_test(right.crop(test_pixels, roi), right.stride(), sample ? right.shared_pq(roi) : nullptr);

    const auto index = to_string(next);
    for (size_t i = 0; i < native.size(); ++i) {
      const auto& metric = native[i];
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
    if (sequence && sample) {
      left.prepare(rgb, threads);
      right.prepare(test_pixels, threads);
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
    FrameCvqa model;
    send("READY", {{"minor", "3"}, {"version", version}, {"build", build}, {"formats", "rgb24,rgb48le"},
                   {"modes", "frame,stream,buffer,capture"}, {"max-side", to_string(fipc::max_dimension)},
                   {"max-bytes", to_string(fipc::max_frame_bytes)}, {"max-frames", to_string(fipc::max_frames)},
                   {"devices", "cpu"}, {"metrics", "psnr,ssim,msssim,pu21-psnr,pu21-ssim,pu21-msssim,cvqa-hdr-nr"},
                   {"models", model.configured() ? "cvqa-hdr-nr" : "none"}, {"loaded", "none"}, {"qcs", "psnr,ssim,msssim,pu21-psnr,pu21-ssim,pu21-msssim,cvqa-hdr-nr"},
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
        preload(request, model);
        continue;
      }
      require(request.op == "BEGIN", "expected BEGIN or QUIT");
      const auto id = request.integer("id");
      require(id > previous_id, "job ids must increase from a nonzero value");
      previous_id = id;
      serve_job(request, model);
      model.idle();
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pixvqa frame worker: %s\n", e.what());
    return 2;
  }
}

}  // namespace pixvqa
