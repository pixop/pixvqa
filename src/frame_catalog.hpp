#pragma once

#include "frame_contract.hpp"

namespace pixvqa {

inline const auto& frame_options() {
  static const fipc::Option options[] = {
      {"cvqa-interval", "cvqa-hdr-nr", "positive", "1", {}, "Seconds_between_samples"},
      {"simplevqa-step", "simplevqa", "choice", "32", {"32", "native"}, "Frames_per_score_or_original_timing"},
      {"cvvdp-display", "cvvdp", "choice", "auto", {"auto", "standard_fhd", "standard_4k", "standard_hdr_pq", "standard_hdr_hlg"}, "Display"},
      {"vmaf-distance", "vmaf", "choice", "auto", {"auto", "1.5h", "3h", "5h"}, "Viewing_distance_in_picture_heights"},
  };
  return options;
}

inline std::vector<fipc::Field> describe(const fipc::MetricContract& m, const std::vector<std::string>& configured) {
  using M = fipc::MetricContract;
  const auto model = m.preload == M::Cpu ? "cpu" : m.preload == M::Requested ? "device" :
                     m.signal == M::Display420 || m.reply == M::Luma ? "native" : "none";
  const auto kind = m.reply == M::Windowed ? "window" : m.reply == M::Calibrated ? "sampled" :
                    m.reply == M::Pooled ? "pooled-only" : m.scale == M::Jod ? "jod-equivalent" : "per-frame";
  const auto delivery = m.reply == M::Pooled ? "pooled" : m.complete_trace() ? "deferred" : "live";

  std::vector<std::string> flags;
  if (m.supports_picture(false)) flags.emplace_back("sdr");
  if (m.supports_picture(true)) flags.emplace_back("hdr");
  if (m.independent()) flags.emplace_back("side");
  if (m.sequence_only()) flags.emplace_back("sequence");
  if (m.frame_estimate) flags.emplace_back("estimate");
  if (m.allows_perfect()) flags.emplace_back("perfect");
  if (m.lower_is_better()) flags.emplace_back("lower");
  if (m.reply == M::Calibrated) {
    flags.emplace_back("raw");
    flags.emplace_back("mos");
  }
  if (m.reply == M::Clamped) flags.emplace_back("clamp");
  if (m.signal == M::Display420 || m.signal == M::DisplayRgb) flags.emplace_back("featured");
  if (m.complete_pool()) flags.emplace_back("complete");
  if (m.preload != M::None && !fipc::contains(configured, m.name)) flags.emplace_back("unconfigured");
#ifndef PIXVQA_HAS_VMAF
  if (m.signal == M::Display420 || m.reply == M::Luma) flags.emplace_back("unavailable");
#endif
  return {{"name", m.name}, {"label", m.label}, {"brief", m.short_label ? m.short_label : m.label},
          {"unit", m.unit() ? m.unit() : "none"}, {"decimals", m.scale == M::Similarity ? "5" : m.allows_perfect() ? "3" : "2"},
          {"kind", kind}, {"pooling", m.pooling}, {"delivery", delivery}, {"model", model}, {"flags", fipc::join(flags)},
          {"lower", m.has_qcs_range() ? fipc::decimal(m.qcs.first) : "none"},
          {"upper", m.has_qcs_range() ? fipc::decimal(m.qcs.second) : "none"},
          {"min", m.minimum() == fipc::lowest_score ? "none" : fipc::decimal(m.minimum())},
          {"max", m.maximum() == fipc::highest_score ? "none" : fipc::decimal(m.maximum())}};
}

// Presets are ordered lists. Explicit names remain selectable even when
// the current picture is incompatible, so the caller can report why.
inline std::string all_metrics(bool hdr) {
  std::vector<std::string> pairs, sides, temporal, sampled;
  for (const auto& m : fipc::metric_contracts()) {
    if (!m.supports_picture(hdr)) continue;
    auto& group = m.interval_samples() ? sampled : m.sequence_only() ? temporal : m.independent() ? sides : pairs;
    group.emplace_back(m.name);
  }
  for (const auto* group : {&sides, &temporal, &sampled})
    pairs.insert(pairs.end(), group->begin(), group->end());
  return fipc::join(pairs);
}

template <class Send>
void describe_catalog(const std::vector<std::string>& configured, Send send) {
  for (const auto& metric : fipc::metric_contracts()) send("METRIC", describe(metric, configured));
  const std::string pu = "pu21-psnr,pu21-ssim,pu21-msssim";
  send("PRESET", {{"name", "auto"}, {"sdr", "psnr,ssim,msssim,vmaf"}, {"hdr", pu + ",vmaf"}, {"help", "Choose_metrics_for_the_current_inputs"}});
  send("PRESET", {{"name", "pu21"}, {"sdr", pu}, {"hdr", pu}, {"help", "Compare_HDR_display_light"}});
  send("PRESET", {{"name", "nr"}, {"sdr", "cvqa-hdr-nr,simplevqa"}, {"hdr", "cvqa-hdr-nr"}, {"help", "Estimate_quality_on_each_side"}});
  send("PRESET", {{"name", "all"}, {"sdr", all_metrics(false)}, {"hdr", all_metrics(true)}, {"help", "Run_all_applicable_metrics"}});
  for (const auto& option : frame_options())
    send("OPTION", {{"name", option.name}, {"metric", option.metric}, {"type", option.type}, {"default", option.initial},
                    {"choices", option.choices.empty() ? "none" : fipc::join(option.choices)}, {"help", option.help}});
  send("ENDINFO", {});
}

}  // namespace pixvqa
