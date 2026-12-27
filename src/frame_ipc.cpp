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

std::string rejection(const std::string& metric, const Record& request, int width, int height) {
  if (metric != "psnr" && metric != "ssim" && metric != "msssim") return "unsupported-metric";
  if (request.get("device") != "auto" && request.get("device") != "cpu") return "unsupported-device";
  if (request.get("format") != "rgb24" || request.get("left-trc") != "sdr" || request.get("right-trc") != "sdr")
    return "requires-sdr-rgb24";
  if ((width % 2) || (height % 2)) return "requires-even-dimensions";
  if (metric != "psnr" && (width < 22 || height < 22)) return "requires-22x22";
  return {};
}

std::string score_value(double value, const std::string& metric) {
  if (metric == "psnr" && value == std::numeric_limits<double>::infinity()) return "inf";
  if (!std::isfinite(value)) throw std::runtime_error("nonfinite metric");
  std::ostringstream result;
  result.imbue(std::locale::classic());
  result << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
  return result.str();
}

// Stop-and-wait gives the reader a strict bound of one outstanding pair.
// All conversion and kernel buffers are owned by this job, never by the next.
void serve_job(const Record& begin) {
  begin.check("BEGIN", {"id", "mode", "count", "metrics", "device", "threads", "width", "height",
                        "format", "left", "right", "left-trc", "right-trc", "reference", "timebase",
                        "fps-num", "fps-den", "fps-confidence"});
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
  const uint64_t bytes = uint64_t{3} * width * height;
  require(bytes && bytes <= fipc::max_frame_bytes, "invalid frame size");
  const auto numerator = begin.integer("fps-num", INT32_MAX);
  const auto& confidence = begin.get("fps-confidence");
  require(begin.integer("fps-den", INT32_MAX) > 0 &&
              (numerator ? (confidence == "exact" || confidence == "estimated") : confidence == "unknown"),
          "invalid cadence");

  std::vector<std::string> accepted;
  bool partial = false;
  for (const auto& metric : fipc::list(begin.get("metrics"))) {
    const auto reason = rejection(metric, begin, width, height);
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

  SdrFrameMetrics scorer(width, height, threads);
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
      send("SCORE", {{"id", id}, {"index", index}, {"metric", metric}, {"value", value}});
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
    send("READY", {{"minor", "0"}, {"version", version}, {"build", build}, {"formats", "rgb24"},
                   {"modes", "frame,stream,buffer,capture"}, {"max-side", to_string(fipc::max_dimension)},
                   {"max-bytes", to_string(fipc::max_frame_bytes)}, {"max-frames", to_string(fipc::max_frames)},
                   {"devices", "cpu"}, {"metrics", "psnr,ssim,msssim"}, {"models", "none"}, {"loaded", "none"}, {"qcs", "none"},
                   {"transfer", "sdr"}, {"alignment", "2"}, {"min-psnr", "2"}, {"min-ssim", "22"}, {"min-msssim", "22"}});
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
