// Copyright (c) 2026 Pixop ApS. SPDX-License-Identifier: MIT
// Private scoring rules. Only the worker converts these to public descriptors.
#pragma once

#include "pixvqa/fipc_catalog.hpp"

#include <cmath>

namespace fipc {

inline std::string nr_error(const Picture& p, int depth, Rect paired) {
  const auto error = p.unsupported(depth);
  if (!error.empty()) return error;
  if (p.nr.empty()) return "no-visible-content";
  if (!p.active.contains(p.nr) || !paired.joined(p.nr).fits()) return "nr-region-too-large";
  // Bound the intermediate image when the model resizes the short edge to 384.
  if (std::max(p.nr.w, p.nr.h) > 32 * std::min(p.nr.w, p.nr.h)) return "extreme-aspect-ratio";
  return {};
}

inline std::string chipqa_error(const Picture& p) {
  if ((p.nr.w | p.nr.h) & 1) return "requires-even-dimensions";
  if (std::min(p.nr.w, p.nr.h) < 52) return "chipqa-needs-52x52";
  if (!p.hdr() && p.primaries != "bt709") return "requires-bt709";
  return {};
}

// CAMBI works on luma only. There is no chroma alignment or frame-rate constraint.
inline std::string cambi_error(const Picture& p) {
  if (std::min(p.nr.w, p.nr.h) < 216) return "cambi-needs-216x216";
  if (!p.hdr() && p.primaries != "bt709") return "requires-bt709";
  return {};
}

inline const char* cambi_eotf(const Picture& p) { return p.hdr() ? "pq" : "bt1886"; }

inline std::string effective_transfer(const Picture& p) {
  return p.transfer == "hlg" ? "pq" : p.transfer;
}

inline bool pu21(const std::string& metric) {
  return metric == "pu21-psnr" || metric == "pu21-ssim" || metric == "pu21-msssim";
}

inline bool cvvdp_renders_pq(const std::string& display) { return display == "standard_hdr_pq"; }

// The standard HLG display defines its own peak and gamma. For custom
// renderings, and for mixed HLG/PQ inputs, use a common PQ display instead.
inline std::string cvvdp_display(const Picture& a, const Picture& b, const std::string& requested) {
  if (a.hdr() != b.hdr()) return {};
  if (!a.hdr()) {
    if (requested == "auto") return "standard_fhd";
    return requested == "standard_fhd" || requested == "standard_4k" ? requested : "";
  }
  const auto native_hlg = [](const Picture& p) {
    return p.transfer == "hlg" && p.peak == 1000 && p.gamma > 1.199999 && p.gamma < 1.200001;
  };
  if (native_hlg(a) && native_hlg(b) && (requested == "auto" || requested == "standard_hdr_hlg"))
    return "standard_hdr_hlg";
  return requested == "auto" || cvvdp_renders_pq(requested) ? "standard_hdr_pq" : "";
}

// Applies after the worker has checked the individual pictures.
inline std::string domain_error(const Picture& a, const Picture& b, const std::string& metric) {
  if (a.hdr() != b.hdr()) return "mixed-sdr-hdr-use-builtin";
  // VMAF consumes PQ on both sides after HLG display conversion.
  if ((metric == "vmaf" || metric == "cvvdp") && a.hdr()) return {};
  if (pu21(metric)) return a.hdr() ? "" : "requires-hdr-pair";
  if (a.transfer != b.transfer || a.primaries != b.primaries) return "different-sample-domains";
  return {};
}

constexpr uint64_t chipqa_min_frames = 5;

// Worker-side result semantics.
// QCS bounds describe the quality scale, never a validity or clipping range.
struct MetricContract {
  enum Input { Pair, DeferredPair, PairSequence, Side, SideSequence };
  enum Scale { Similarity, Psnr, SignedPsnr, Model, Jod, Banding };
  enum Signal { Source, SampleYuv, TemporalYuv, Display420, DisplayRgb };

  enum Reply { Scalar, Clamped, Luma, Calibrated, Windowed, Pooled };

  struct SideFields {
    const char* asset = nullptr;
    uint64_t minimum = 1;
    std::string (*error)(const Picture&) = nullptr;
    const char* experimental_transfer = nullptr;
  };

  enum Preload { None, Requested, Cpu };

  const char* name;
  Input input;
  Scale scale;
  const char* pooling;
  Bounds qcs;
  const char* label;
  Reply reply = Scalar;
  SideFields side = {};

  Signal signal = Source;
  Preload preload = None;
  bool frame_estimate = false;
  const char* short_label = nullptr;

  // The current display-light scores need HDR. Spatial windows use SDR.
  bool supports_picture(bool hdr) const { return hdr ? reply != Windowed : reply != Clamped; }
  bool independent() const { return input == Side || input == SideSequence; }
  bool sequence_only() const { return input == PairSequence || input == SideSequence; }
  bool deferred() const { return input == DeferredPair || input == PairSequence; }
  bool interval_samples() const { return reply == Calibrated || reply == Windowed; }

  // Deferred and windowed traces are delivered in full or withheld.
  // Midpoints already sent survive a failed pool, but cannot form a partial pool.
  bool complete_trace() const { return deferred() || reply == Windowed; }
  bool complete_pool() const { return deferred() || interval_samples(); }

  std::string side_error(const Picture& p) const {
    if (!supports_picture(p.hdr())) return "requires-sdr";
    return side.error ? side.error(p) : std::string{};
  }

  std::string effective(const Picture& p, const std::string& display = {}) const {
    if (reply == Clamped) return "display-light";
    if (reply == Luma) return cambi_eotf(p);
    if (reply == Calibrated || signal == Display420 || (signal == DisplayRgb && cvvdp_renders_pq(display)))
      return effective_transfer(p);
    return p.transfer;
  }

  const char* unit() const { return scale == Jod ? "JOD" : nullptr; }
  bool has_qcs_range() const { return qcs.first < qcs.second; }
  bool lower_is_better() const { return scale == Banding; }
  bool allows_perfect() const { return scale == Psnr || scale == SignedPsnr; }

  // Advertise the same bounds enforced before publishing a score.
  double minimum() const {
    if (scale == Similarity) return -1.00001;
    if (scale == Psnr || scale == Banding) return 0;
    return lowest_score;
  }

  double maximum() const {
    if (scale == Similarity) return 1.00001;
    if (scale == Jod) return 10;
    return highest_score;
  }

  bool accepts(double value) const {
    return std::isfinite(value) && value >= minimum() && value <= maximum();
  }
};

inline const auto& metric_contracts() {
  using M = MetricContract;
  static constexpr M metrics[] = {
      {"psnr",        M::Pair,         M::Psnr,       "mean-mse",            {30, 50},  "PSNR",          M::Scalar, {}, M::SampleYuv},
      {"ssim",        M::Pair,         M::Similarity, "mean",                {0.8, 1},  "SSIM",          M::Scalar, {}, M::SampleYuv},
      {"msssim",      M::Pair,         M::Similarity, "mean",                {0.8, 1},  "MS-SSIM",       M::Scalar, {}, M::SampleYuv},
      {"pu21-psnr",   M::Pair,         M::SignedPsnr, "mean-mse",            {30, 50},  "PU21-PSNR",     M::Clamped},
      {"pu21-ssim",   M::Pair,         M::Similarity, "mean",                {0.8, 1},  "PU21-SSIM",     M::Clamped},
      {"pu21-msssim", M::Pair,         M::Similarity, "mean",                {0.8, 1},  "PU21-MS-SSIM",  M::Clamped},
      {"cvqa-hdr-nr", M::Side,         M::Model,      "calibrated-raw-mean", {0, 10},   "CVQA-HDR-NR",   M::Calibrated,
       {"profile", 2}, M::Source, M::Requested, true, "CVQA"},
      {"xpsnr",       M::PairSequence, M::SignedPsnr, "pooled-distortion",   {30, 50},  "XPSNR",         M::Scalar, {}, M::TemporalYuv},
      {"vmaf",        M::DeferredPair, M::Model,      "mean",                {70, 100}, "VMAF",          M::Scalar, {}, M::Display420, M::None, true},
      {"cambi",       M::Side,         M::Banding,    "mean",                {},        "CAMBI",         M::Luma, {nullptr, 1, cambi_error}},
      {"simplevqa",   M::SideSequence, M::Model,      "mean-fp32",           {1, 5},    "SimpleVQA",     M::Windowed,
       {"backbone"}, M::Source, M::Requested},
      {"cvvdp",       M::DeferredPair, M::Jod,        "cvvdp-jod",           {0, 10},   "ColorVideoVDP", M::Scalar, {}, M::DisplayRgb, M::Requested},
      {"hdr-chipqa",  M::SideSequence, M::Model,      "sequence-regression", {},        "HDR-ChipQA",    M::Pooled,
       {"scaler", chipqa_min_frames, chipqa_error, "hlg"}, M::Source, M::Cpu},
  };
  return metrics;
}

inline const MetricContract* find_metric(const std::string& name) {
  for (const auto& metric : metric_contracts())
    if (name == metric.name) return &metric;
  return nullptr;
}

inline const MetricContract& contract(const std::string& name) {
  const auto* metric = find_metric(name);
  if (!metric) throw std::runtime_error("FIPC/3: unknown metric " + name);
  return *metric;
}

// Returned in metric order at END after validating the complete timeline.
inline bool deferred(const std::string& name) {
  const auto* metric = find_metric(name);
  return metric && metric->deferred();
}

inline bool supports_qcs(const std::string& name) {
  const auto* metric = find_metric(name);
  return metric && metric->has_qcs_range();
}

inline Bounds default_bounds(const std::string& name) { return contract(name).qcs; }

// LOADED carries the checkpoint and one auxiliary asset. CVVDP reports
// its display and revision instead.
inline const char* model_asset(const std::string& name) { return contract(name).side.asset; }

inline void check_model(const Record& info, const std::string& metric, const std::string& requested) {
  const auto& spec = contract(metric);
  const auto* asset = spec.side.asset;
  require(matches_device(spec.preload == MetricContract::Cpu ? "cpu" : requested, info), "unexpected learned device");
  require(info.get("fallback").size() <= 80, "invalid fallback reason");
  require(valid_digest(info.get("revision"), 40), "invalid model revision");
  if (asset) require(valid_digest(info.get("checkpoint")) && valid_digest(info.get(asset)), "invalid model identifier");
}

// The method describes the requested source height, independently of the ROI.
inline bool mos_anchor(uint64_t height) { return height == 1080 || height == 2160; }

inline bool valid_mos(const Record& info, uint64_t height, double estimate) {
  const auto* method = mos_anchor(height) ? "anchor" :
                       height < 1080 || height > 2160 ? "extrapolated" : "interpolated";
  const auto& version = info.get("mos-version");
  return estimate >= 1 && estimate <= 5 && info.get("mos-method") == method &&
         version != "none" && version.size() <= 96;
}

// Mirror adapter.sampling_plan. Python rounds fps ties to even, then
// rounds the interval half up. Zero means no usable schedule.
inline uint64_t interval(Rate rate, double seconds) {
  const auto num = rate.num, den = rate.den;
  if (!num || !den || !(seconds > 0)) return 0;
  const auto whole = num / den, twice = 2 * (num % den);
  const auto rounded = whole + (twice > den || (twice == den && (whole & 1)));
  if (!rounded || seconds > double(max_frames) / rounded) return 0;
  return std::max<uint64_t>(1, static_cast<uint64_t>(std::floor(seconds * rounded + 0.5)));
}

// The standard adapter uses one interval per rounded second. The short
// comparison mode uses complete, non-overlapping SlowFast inputs.
constexpr uint64_t simple_window = 32;
struct SimpleSchedule {
  bool fixed = false;
  uint64_t step = 0;
  uint64_t minimum() const { return fixed ? 1 : 8; }

  static SimpleSchedule make(Rate rate, bool fixed) {
    return {fixed, fixed ? simple_window : interval(rate, 1)};
  }
};

struct Schedule {
  uint64_t step = 0;
  bool midpoint(uint64_t index, uint64_t count) const {
    return step && index % step == step / 2 && (!count || index / step < count / step);
  }
  bool complete(uint64_t index) const { return step && (index + 1) % step == 0; }
  uint64_t sample_index(uint64_t last) const { return last + 1 - step + step / 2; }
};

// Complete input intervals per trace. Pooled-only metrics consume whole frames.
struct Sampling {
  uint64_t step, minimum;

  uint64_t count(uint64_t frames) const {
    require(step != 0, "missing sampling interval");
    return frames / step;
  }
};

inline Sampling sampling(const MetricContract& metric, Schedule schedule, SimpleSchedule simple) {
  if (metric.reply == MetricContract::Windowed) return {simple.step, simple.minimum()};
  if (metric.reply == MetricContract::Calibrated) return {schedule.step, metric.side.minimum};
  return {1, metric.side.minimum};
}

}  // namespace fipc
