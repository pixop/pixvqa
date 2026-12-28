#pragma once

#include "pixvqa/fipc_sequence.hpp"
#include "pixvqa/qcs.hpp"

#include <cmath>
#include <deque>
#include <limits>
#include <map>

namespace pixvqa {

// Lifetime is exactly one BEGIN/END. Only the raw FP32 model outputs need
// to survive to END, to reproduce the adapter's torch.mean reduction.
class FrameSequence {
 public:
  // Finalized by the owner of the temporal meter or model before reporting.
  struct Pool {
    std::string value, failure;
    std::string raw = "none";
    std::vector<fipc::Field> metadata;
  };

  struct Summary {
    std::vector<fipc::Field> fields;
    bool failed;
  };

  struct Metric {
    const fipc::MetricContract& contract;
    std::string side;
    Pool pool;
    QcsAccum qcs;
    const bool mean_mse;
    double sum = 0, minimum = 0, maximum = 0;
    uint64_t samples = 0, worst = 0;
    std::vector<float> raw;

    Metric(const std::string& metric, const std::string& role, fipc::Bounds bounds)
        : contract(fipc::contract(metric)), side(role), qcs{bounds.first, bounds.second},
          mean_mse(std::string(contract.pooling) == "mean-mse") {}

    void add(uint64_t index, double score) {
      if (std::isnan(score)) return;
      // Banding increases with CAMBI. Preserve the true numerical minimum
      // and the first worst frame, even when they are different samples.
      if (!samples || (contract.lower_is_better() ? score > maximum : score < minimum)) worst = index;
      if (!samples || score < minimum) minimum = score;
      if (!samples || score > maximum) maximum = score;
      ++samples;
      if (qcs.lower < qcs.upper) qcs.add(score);
      // One geometry and peak for the entire job. Pool normalized MSE
      // before converting back to dB. A perfect frame contributes zero.
      sum += mean_mse ? std::pow(10.0, -score / 10.0) : score;
    }

    bool agrees_with_pool(const std::string& value) const {
      if (raw.empty()) return false;
      const double pooled = real(value);
      // The adapter uses torch.mean in FP32. Check its result against
      // the submitted FP32 predictions, allowing for reduction order.
      double total = 0, magnitude = 0;
      for (float v : raw) {
        total += v;
        magnitude += std::abs(v);
      }
      const auto tolerance = 32 * std::numeric_limits<float>::epsilon() * std::max(1.0, magnitude / raw.size());
      return std::abs(pooled - total / raw.size()) <= tolerance;
    }

    void sample(uint64_t index, const fipc::Record& result) {
      raw.push_back(static_cast<float>(real(result.get("raw"))));
      add(index, real(result.get("value")));
    }
  };

  FrameSequence(const fipc::Record& begin, const std::vector<std::string>& selection) {
    using fipc::require;
    const auto& qcs = begin.get("qcs");
    require(qcs == "on" || qcs == "off", "invalid qcs switch");
    enabled_ = qcs == "on";
    rate_ = {begin.integer("fps-num", INT32_MAX), begin.integer("fps-den", INT32_MAX), begin.integer("tick-us", 1000000)};
    require(rate_.den && rate_.tick_us, "invalid clock");
    const auto interval = real(begin.get("cvqa-interval"));
    require(interval > 0, "invalid CVQA interval");
    schedule.step = rate_.interval(interval);
    if (begin.fields.count("mos-left-height") || begin.fields.count("mos-right-height")) {
      require(std::find(selection.begin(), selection.end(), "cvqa-hdr-nr") != selection.end(), "MOS requires CVQA");
      left_height_ = begin.integer("mos-left-height", INT32_MAX);
      right_height_ = begin.integer("mos-right-height", INT32_MAX);
      require(left_height_ && right_height_, "invalid MOS source height");
    }
    trace_simple = begin.fields.count("simple-step") != 0;
    if (trace_simple) {
      require(begin.fields.count("deferred") && std::find(selection.begin(), selection.end(), "simplevqa") != selection.end(),
              "unexpected SimpleVQA schedule");
      require(begin.get("simple-step") == "32" || begin.get("simple-step") == "native", "invalid SimpleVQA step");
    }
    simple = fipc::SimpleSchedule::make(rate_, trace_simple && begin.get("simple-step") == "32");
    if (!rate_.num) cadence_ = "unknown-cadence";
    const auto& ranges = begin.get("ranges");
    if (ranges == "none") return;
    require(enabled_, "ranges require qcs");
    size_t start = 0;
    for (;;) {
      const auto end = ranges.find(',', start);
      const auto item = ranges.substr(start, end - start);
      const auto lo = item.find(':'), hi = item.rfind(':');
      const auto name = item.substr(0, lo);
      require(lo != hi && fipc::supports_qcs(name, trace_simple) &&
              std::find(selection.begin(), selection.end(), name) != selection.end(), "invalid QCS metric");
      const auto lower = real(item.substr(lo + 1, hi - lo - 1)), upper = real(item.substr(hi + 1));
      require(lower < upper && ranges_.emplace(name, fipc::Bounds{lower, upper}).second, "invalid QCS range");
      if (end == std::string::npos) break;
      start = end + 1;
    }
  }

  const std::string& cadence() const { return cadence_; }

  std::string simple_error(uint64_t count) const {
    // A fixed window needs ordered pairs only. Native steps need a clock.
    if (!simple.fixed && !cadence_.empty()) return cadence_;
    if (!simple.step || simple.step > fipc::max_frames / simple.minimum()) return "invalid-sampling-period";
    if (count && count / simple.step < simple.minimum())
      return simple.fixed ? "need-32-frames" : "need-eight-spatial-samples";
    return {};
  }

  std::string nr_error(uint64_t count) const {
    if (!cadence_.empty()) return cadence_;
    const auto minimum = fipc::contract("cvqa-hdr-nr").side.minimum;
    if (!schedule.step || schedule.step > fipc::max_frames / minimum) return "invalid-sampling-period";
    if (count && count / schedule.step < minimum) return "need-two-complete-intervals";
    return {};
  }

  // A registered accumulator stays valid when later sides or traces join.
  const std::deque<Metric>& metrics() const { return metrics_; }

  Metric& accept(const std::string& metric, const std::string& side = "pair") {
    const auto it = ranges_.find(metric);
    metrics_.emplace_back(metric, side, it == ranges_.end() ? fipc::default_bounds(metric) : it->second);
    return metrics_.back();
  }

  void observe(uint64_t index, int64_t first, int64_t last, int64_t pts, uint64_t duration) {
    if (!cadence_.empty()) return;
    if (pts == INT64_MIN || !duration) cadence_ = "unknown-cadence";
    else if ((index && pts <= last) || !rate_.matches(first, pts, index) ||
             std::abs(static_cast<double>(duration) - rate_.seconds(1) * 1000000.0) > rate_.tick_us + 2)
      cadence_ = "irregular-cadence";
  }

  uint64_t mos_height(const std::string& side) const { return side == "left" ? left_height_ : right_height_; }

  Summary summary(const std::string& id, uint64_t frames, const Metric& m) const {
    const auto sampling = fipc::sampling(m.contract, schedule, simple);
    const auto expected = sampling.count(frames);
    const uint64_t n = m.samples;
    fipc::require(n <= expected, "excess sequence scores");
    std::string reason = "none", value = "none";
    if (m.contract.complete_pool()) {
      if (!m.pool.failure.empty()) {
        fipc::require(!m.contract.complete_trace() || !n, "partial deferred trace");
        reason = m.pool.failure;
      } else {
        fipc::require(n == expected && n >= sampling.minimum && !m.pool.value.empty(), "incomplete deferred scores");
        value = m.pool.value;
      }
    } else if (n) {
      const double mean = m.sum / n;
      value = m.mean_mse ? (mean == 0 ? "inf" : fipc::decimal(-10.0 * std::log10(mean))) : fipc::decimal(mean);
    } else {
      reason = "no-valid-samples";
    }
    const bool applicable = m.contract.supports_qcs(trace_simple);
    const std::string why = !applicable ? "not-applicable" : !enabled_ ? "disabled" : reason != "none" ? reason :
                            !cadence_.empty() ? cadence_ : n < 2 ? "need-two-samples" : "none";
    std::vector<fipc::Field> fields{
        {"id", id}, {"metric", m.contract.name}, {"side", m.side}, {"samples", std::to_string(n)},
        {"excluded", std::to_string(expected - n)}, {"value", value}, {"raw", m.pool.raw}, {"reason", reason},
        {"minimum", n ? fipc::decimal(m.minimum) : "none"}, {"worst-index", n ? std::to_string(m.worst) : "none"},
        {"qcs", why == "none" ? fipc::decimal(m.qcs.percent()) : "none"}, {"qcs-reason", why},
        {"lower", applicable ? fipc::decimal(m.qcs.lower) : "none"}, {"upper", applicable ? fipc::decimal(m.qcs.upper) : "none"}};
    fields.insert(fields.end(), m.pool.metadata.begin(), m.pool.metadata.end());
    return {std::move(fields), reason != "none"};
  }

  fipc::Schedule schedule;
  fipc::SimpleSchedule simple;
  bool trace_simple = false;

 private:
  static double real(const std::string& text) {
    double value;
    std::istringstream input(text);
    input.imbue(std::locale::classic());
    input >> std::noskipws >> value;
    fipc::require(input && input.eof() && std::isfinite(value), "invalid sequence number");
    return value;
  }

  std::deque<Metric> metrics_;
  uint64_t left_height_ = 0, right_height_ = 0;
  bool enabled_ = false;
  std::map<std::string, fipc::Bounds> ranges_;
  fipc::Rate rate_;
  std::string cadence_;
};

}  // namespace pixvqa
