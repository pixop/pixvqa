#include "pixvqa/cambi_report.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace pixvqa {
namespace {

int round_half_up_positive(double x) {
  if (!std::isfinite(x)) return 0;
  if (x <= 0.0) return 0;
  return static_cast<int>(std::floor(x + 0.5));
}

void print_score_summary_line(const char* name, const CambiScoreStats& stats) {
  if (stats.harmonic_available) {
    std::printf("[ %s mean:%.6f harmonic:%.6f min:%.6f max:%.6f p50:%.6f p95:%.6f p99:%.6f "
                "frames:%d ]\n",
                name, cambi_normalize_score(stats.mean),
                cambi_normalize_score(stats.harmonic_mean), cambi_normalize_score(stats.min),
                cambi_normalize_score(stats.max), cambi_normalize_score(stats.p50),
                cambi_normalize_score(stats.p95), cambi_normalize_score(stats.p99), stats.frames);
  } else {
    std::printf("[ %s mean:%.6f harmonic:N/A min:%.6f max:%.6f p50:%.6f p95:%.6f p99:%.6f "
                "frames:%d ]\n",
                name, cambi_normalize_score(stats.mean), cambi_normalize_score(stats.min),
                cambi_normalize_score(stats.max), cambi_normalize_score(stats.p50),
                cambi_normalize_score(stats.p95), cambi_normalize_score(stats.p99), stats.frames);
  }
}

}  // namespace

int cambi_severity_ordinal(double cambi_score) {
  if (!std::isfinite(cambi_score) || cambi_score < 0.0) return 0;
  for (int level = kCambiSeverityLevelCount - 1; level >= 0; --level) {
    if (cambi_score >= kCambiSeverityThresholds[level]) return level;
  }
  return 0;
}

const char* cambi_severity_label(int ordinal) {
  if (ordinal < 0) ordinal = 0;
  if (ordinal >= kCambiSeverityLevelCount) ordinal = kCambiSeverityLevelCount - 1;
  return kCambiSeverityLabels[ordinal];
}

double cambi_quantile_type7(const std::vector<double>& sorted_scores, double prob) {
  const int n = static_cast<int>(sorted_scores.size());
  if (n <= 0) return std::numeric_limits<double>::quiet_NaN();
  if (n == 1) return sorted_scores.front();
  double p = prob;
  if (p < 0.0) p = 0.0;
  if (p > 1.0) p = 1.0;
  if (p == 0.0) return sorted_scores.front();
  if (p == 1.0) return sorted_scores.back();
  const double h = static_cast<double>(n - 1) * p;
  const int j = static_cast<int>(std::floor(h));
  const double gamma = h - static_cast<double>(j);
  return (1.0 - gamma) * sorted_scores[static_cast<size_t>(j)] +
         gamma * sorted_scores[static_cast<size_t>(j + 1)];
}

void CambiAggregate::clear() {
  scores_.clear();
  has_upstream_ = false;
}

void CambiAggregate::add_frame(double cambi_score) {
  if (!std::isfinite(cambi_score) || cambi_score < 0.0) {
    throw std::invalid_argument("invalid CAMBI score");
  }
  scores_.push_back(cambi_score);
}

void CambiAggregate::set_upstream_pooled(double mean, double harmonic_mean, double min,
                                         double max) {
  has_upstream_ = true;
  upstream_mean_ = mean;
  upstream_harmonic_ = harmonic_mean;
  upstream_min_ = min;
  upstream_max_ = max;
}

CambiFrameReport CambiAggregate::frame_report(int index) const {
  CambiFrameReport out{};
  out.cambi = scores_.at(static_cast<size_t>(index));
  out.cambi_q = cambi_q_from_score(out.cambi);
  out.severity = cambi_severity_ordinal(out.cambi);
  out.severity_label = cambi_severity_label(out.severity);
  return out;
}

CambiScoreStats CambiAggregate::derived_stats(const std::vector<double>& values,
                                              bool harmonic_available, double harmonic_override) {
  CambiScoreStats out{};
  out.frames = static_cast<int>(values.size());
  if (values.empty()) return out;

  out.min = *std::min_element(values.begin(), values.end());
  out.max = *std::max_element(values.begin(), values.end());
  out.mean = std::accumulate(values.begin(), values.end(), 0.0) /
             static_cast<double>(values.size());

  std::vector<double> sorted = values;
  std::sort(sorted.begin(), sorted.end());
  out.p50 = cambi_quantile_type7(sorted, 0.50);
  out.p95 = cambi_quantile_type7(sorted, 0.95);
  out.p99 = cambi_quantile_type7(sorted, 0.99);

  out.harmonic_available = harmonic_available;
  if (harmonic_available) out.harmonic_mean = harmonic_override;
  return out;
}

CambiScoreStats CambiAggregate::cambi_stats() const {
  if (has_upstream_) {
    CambiScoreStats out = derived_stats(scores_, true, upstream_harmonic_);
    out.mean = upstream_mean_;
    out.min = upstream_min_;
    out.max = upstream_max_;
    return out;
  }
  return derived_stats(scores_, false, 0.0);
}

CambiScoreStats CambiAggregate::cambi_q_stats() const {
  std::vector<double> q_scores;
  q_scores.reserve(scores_.size());
  for (double score : scores_) q_scores.push_back(cambi_q_from_score(score));
  return derived_stats(q_scores, false, 0.0);
}

CambiSeveritySummary CambiAggregate::summarize_severity(const std::vector<double>& scores) {
  CambiSeveritySummary out{};
  if (scores.empty()) return out;

  double sum = 0.0;
  out.min_ordinal = kCambiSeverityLevelCount - 1;
  out.max_ordinal = 0;
  for (double score : scores) {
    const int level = cambi_severity_ordinal(score);
    ++out.dist.count[level];
    sum += static_cast<double>(level);
    out.min_ordinal = std::min(out.min_ordinal, level);
    out.max_ordinal = std::max(out.max_ordinal, level);
  }
  out.mean_ordinal = sum / static_cast<double>(scores.size());
  out.rounded_ordinal = round_half_up_positive(out.mean_ordinal);
  if (out.rounded_ordinal >= kCambiSeverityLevelCount) {
    out.rounded_ordinal = kCambiSeverityLevelCount - 1;
  }
  out.rounded_label = cambi_severity_label(out.rounded_ordinal);
  out.min_label = cambi_severity_label(out.min_ordinal);
  out.max_label = cambi_severity_label(out.max_ordinal);
  for (int i = 0; i < kCambiSeverityLevelCount; ++i) {
    out.dist.percent[i] =
        100.0 * static_cast<double>(out.dist.count[i]) / static_cast<double>(scores.size());
  }
  return out;
}

CambiSeveritySummary CambiAggregate::severity_summary() const {
  return summarize_severity(scores_);
}

void print_cambi_frame(double cambi_score, bool severity) {
  if (!severity) {
    std::printf("[ CAMBI:%.6f CAMBI-Q:%.6f Severity:N/A ] ",
                cambi_normalize_score(cambi_score), cambi_q_from_score(cambi_score));
    return;
  }
  const CambiFrameReport fr{cambi_normalize_score(cambi_score), cambi_q_from_score(cambi_score),
                            cambi_severity_ordinal(cambi_score),
                            cambi_severity_label(cambi_severity_ordinal(cambi_score))};
  std::printf("[ CAMBI:%.6f CAMBI-Q:%.6f Severity:%d (%s) ] ", fr.cambi, fr.cambi_q, fr.severity,
              fr.severity_label);
}

void print_cambi_frame_line(int frame_index, double cambi_score, bool severity) {
  std::printf("%-3d:", frame_index);
  print_cambi_frame(cambi_score, severity);
  std::printf("\n");
}

namespace {

void print_severity_summary(const CambiSeveritySummary& sev) {
  std::printf(
      "[ CAMBI-Severity mean:%.3f label:(%s) min:%d (%s) max:%d (%s) "
      "negligible:%d(%.1f%%) low:%d(%.1f%%) moderate:%d(%.1f%%) high:%d(%.1f%%) "
      "very-high:%d(%.1f%%) ]\n",
      sev.mean_ordinal, sev.rounded_label, sev.min_ordinal, sev.min_label, sev.max_ordinal,
      sev.max_label, sev.dist.count[0], sev.dist.percent[0], sev.dist.count[1],
      sev.dist.percent[1], sev.dist.count[2], sev.dist.percent[2], sev.dist.count[3],
      sev.dist.percent[3], sev.dist.count[4], sev.dist.percent[4]);
}

}  // namespace

void print_cambi_summaries(const CambiAggregate& agg, bool severity) {
  print_score_summary_line("CAMBI", agg.cambi_stats());
  print_score_summary_line("CAMBI-Q", agg.cambi_q_stats());
  if (severity) print_severity_summary(agg.severity_summary());
  else std::printf("[ CAMBI-Severity N/A (HDR-PQ not calibrated) ]\n");
}

void print_cambi_window_summaries(int frame_lo, int frame_hi, bool partial,
                                  const CambiAggregate& agg, bool severity) {
  std::printf("[ CAMBI-Window frames:%d-%d partial:%d ]\n", frame_lo, frame_hi, partial ? 1 : 0);
  print_score_summary_line("CAMBI", agg.cambi_stats());
  print_score_summary_line("CAMBI-Q", agg.cambi_q_stats());
  if (severity) print_severity_summary(agg.severity_summary());
  else std::printf("[ CAMBI-Severity N/A (HDR-PQ not calibrated) ]\n");
}

void print_cambi_profile(const CambiProfileTimings& profile, double wall_sec) {
  const double scored = static_cast<double>(std::max(profile.frames, 1));
  std::fprintf(stderr,
               "pixvqa-cambi-profile: frames=%d wall=%.3fs fps=%.2f decode=%.3fms staging=%.3fms "
               "mode=%s %s=%.3fms drain=%.3fms readout=%.3fms report=%.3fms reset=%.3fms\n",
               profile.frames, wall_sec, profile.frames / std::max(wall_sec, 1e-9),
               1000.0 * profile.decode_sec / scored, 1000.0 * profile.staging_sec / scored,
               profile.device_overlap ? "overlap" : (profile.synchronous ? "sync" : "async"),
               (profile.synchronous || profile.device_overlap) ? "score" : "submit",
               1000.0 * profile.feature_sec / scored, 1000.0 * profile.drain_sec / scored,
               1000.0 * profile.readout_sec / scored, 1000.0 * profile.report_sec / scored,
               1000.0 * profile.reset_sec / scored);
  std::fflush(stderr);
}

}  // namespace pixvqa