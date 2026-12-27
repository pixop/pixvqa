#include "frame_ipc.hpp"

#include "frame_metrics.hpp"
#include "pixvqa/fipc.hpp"

#include <cmath>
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

void send(const std::string& op, std::initializer_list<fipc::Field> fields) {
  const auto line = fipc::encode(op, fields);
  require(std::fwrite(line.data(), 1, line.size(), stdout) == line.size() && std::fflush(stdout) == 0,
          "cannot write reply");
}

void read_picture(std::vector<uint8_t>& rgb) {
  require(std::fread(rgb.data(), 1, rgb.size(), stdin) == rgb.size(), "truncated frame payload");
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
  const bool empty = !p.nr.x && !p.nr.y && !p.nr.w && !p.nr.h;
  require(canvas.contains(p.active) && p.active.contains(roi) && (empty || p.active.contains(p.nr)),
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
  if (!fipc::pu21(metric) && metric != "psnr" && metric != "ssim" && metric != "msssim") return "unsupported-metric";
  if (request.get("device") != "auto" && request.get("device") != "cpu") return "unsupported-device";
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

// Stop-and-wait gives the reader a strict bound of one outstanding pair.
// All conversion and kernel buffers are owned by this job, never by the next.
void serve_job(const Record& begin) {
  const bool extended = begin.fields.count("canvas") != 0;
  const std::initializer_list<const char*> extra = {
      "canvas", "roi", "left-active", "right-active", "left-nr", "right-nr",
      "left-color", "right-color", "left-levels", "right-levels"};
  begin.check("BEGIN", {"id", "mode", "count", "metrics", "device", "threads", "width", "height",
                        "format", "left", "right", "left-trc", "right-trc", "reference", "timebase",
                        "fps-num", "fps-den", "fps-confidence"}, extended ? extra : std::initializer_list<const char*>{});
  const auto& id = begin.get("id");
  const auto count = begin.integer("count", fipc::max_frames);
  const auto& mode = begin.get("mode");
  require((mode == "frame" && count == 1) || mode == "stream" || mode == "buffer" || mode == "capture",
          "invalid mode/count");
  require(begin.get("left") != begin.get("right") && begin.get("reference") == "left", "invalid reference order");
  require(begin.get("timebase") == "1:1000000", "timestamps must be microseconds");
  const int width = static_cast<int>(begin.integer("width", fipc::max_dimension));
  const int height = static_cast<int>(begin.integer("height", fipc::max_dimension));
  const int threads = static_cast<int>(begin.integer("threads", 256));
  const uint64_t pixels = static_cast<uint64_t>(width) * height;
  require(pixels && pixels <= fipc::max_pixels, "invalid frame size");
  const Pair pair = describe(begin, extended, width, height);
  const uint64_t bytes = pixels * (pair.depth == 16 ? 6 : 3);
  const auto numerator = begin.integer("fps-num", INT32_MAX);
  const auto& confidence = begin.get("fps-confidence");
  require(begin.integer("fps-den", INT32_MAX) > 0 &&
              (numerator ? (confidence == "exact" || confidence == "estimated") : confidence == "unknown"),
          "invalid cadence");

  std::vector<std::string> accepted;
  bool partial = false;
  for (const auto& metric : fipc::list(begin.get("metrics"))) {
    const auto reason = rejection(metric, begin, pair, width, height);
    if (reason.empty()) {
      accepted.push_back(metric);
    } else {
      send("SKIP", {{"id", id}, {"metric", metric}, {"reason", reason}});
      partial = true;
    }
  }
  if (accepted.empty()) {
    send("DONE", {{"id", id}, {"count", "0"}, {"span-us", "0"}, {"status", "unavailable"}});
    return;
  }

  FrameMetrics scorer(width, height, threads, pair.left, pair.right, accepted);
  std::vector<uint8_t> rgb(static_cast<size_t>(bytes));
  send("ACCEPT", {{"id", id}, {"metrics", fipc::join(accepted)}, {"device", "cpu"}});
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
      send("DONE", {{"id", id}, {"count", to_string(next)}, {"span-us", span}, {"status", partial ? "partial" : "ok"}});
      return;
    }
    request.check("FRAME", {"id", "index", "pts", "duration", "left-pts", "right-pts", "left-key", "right-key",
                            "left-bytes", "right-bytes"});
    require(request.integer("index") == next && next < (count ? count : fipc::max_frames), "unexpected frame index");
    require(request.integer("left-bytes") == bytes && request.integer("right-bytes") == bytes, "bad payload length");
    timestamp(request.get("left-pts"));
    timestamp(request.get("right-pts"));
    const auto pts = timestamp(request.get("pts"));
    const auto duration = request.integer("duration", INT64_MAX);
    if (!next) first_pts = pts;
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
    read_picture(rgb);
    scorer.set_reference(rgb.data());
    read_picture(rgb);
    scorer.set_test(rgb.data());

    const auto index = to_string(next);
    for (const auto& metric : accepted) {
      std::string value;
      try {
        value = score_value(scorer.score(metric), metric);
      } catch (const std::exception& e) {
        partial = true;
        std::fprintf(stderr, "pixvqa: %s: %s\n", metric.c_str(), e.what());
        send("ERROR", {{"id", id}, {"index", index}, {"metric", metric}, {"reason", "evaluation-failed"}});
        continue;
      }
      if (fipc::pu21(metric)) {
        send("SCORE", {{"id", id}, {"index", index}, {"metric", metric}, {"value", value}, {"clamp", scorer.clamp()}});
      } else {
        send("SCORE", {{"id", id}, {"index", index}, {"metric", metric}, {"value", value}});
      }
    }
    send("ACK", {{"id", id}, {"index", index}});
    ++next;
  }
}

}  // namespace

int run_frame_worker(const char* version, const char* build) {
#ifdef _WIN32
  if (_setmode(_fileno(stdin), _O_BINARY) < 0 || _setmode(_fileno(stdout), _O_BINARY) < 0) return 1;
#endif
  try {
    send("READY", {{"minor", "1"}, {"version", version}, {"build", build}, {"formats", "rgb24,rgb48le"},
                   {"modes", "frame,stream,buffer,capture"}, {"max-side", to_string(fipc::max_dimension)},
                   {"max-bytes", to_string(fipc::max_frame_bytes)}, {"max-frames", to_string(fipc::max_frames)},
                   {"devices", "cpu"}, {"metrics", "psnr,ssim,msssim,pu21-psnr,pu21-ssim,pu21-msssim"},
                   {"models", "none"}, {"loaded", "none"}, {"qcs", "none"},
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
      require(request.op == "BEGIN", "expected BEGIN or QUIT");
      const auto id = request.integer("id");
      require(id > previous_id, "job ids must increase from a nonzero value");
      previous_id = id;
      serve_job(request);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pixvqa frame worker: %s\n", e.what());
    return 2;
  }
}

}  // namespace pixvqa
