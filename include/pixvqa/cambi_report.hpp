#pragma once

#include "pixvqa/cambi.hpp"

#include <cmath>
#include <vector>

namespace pixvqa {

// Provisional banding-severity policy for monitoring dashboards.
// Thresholds are upper-exclusive except the final band, which has no upper bound.
inline constexpr double kCambiSeverityThresholds[] = {0.0, 1.0, 5.0, 10.0, 20.0};
inline constexpr int kCambiSeverityLevelCount = 5;
inline constexpr const char* kCambiSeverityLabels[] = {"Negligible", "Low", "Moderate", "High",
                                                       "Very-high"};
inline constexpr const char* kCambiSeverityDistKeys[] = {"negligible", "low", "moderate", "high",
                                                         "very-high"};

inline double cambi_normalize_score(double v) {
  if (v == 0.0) return 0.0;
  return v;
}

inline double cambi_q_from_score(double cambi) { return cambi_normalize_score(-cambi); }

int cambi_severity_ordinal(double cambi_score);
const char* cambi_severity_label(int ordinal);

// Hyndman & Fan type-7 (R default, linear interpolation of order statistics).
double cambi_quantile_type7(const std::vector<double>& sorted_scores, double prob);

struct CambiScoreStats {
  double mean = 0.0;
  double harmonic_mean = 0.0;
  bool harmonic_available = false;
  double min = 0.0;
  double max = 0.0;
  double p50 = 0.0;
  double p95 = 0.0;
  double p99 = 0.0;
  int frames = 0;
};

struct CambiSeverityDist {
  int count[kCambiSeverityLevelCount] = {};
  double percent[kCambiSeverityLevelCount] = {};
};

struct CambiSeveritySummary {
  double mean_ordinal = 0.0;
  int rounded_ordinal = 0;
  const char* rounded_label = nullptr;
  int min_ordinal = 0;
  int max_ordinal = 0;
  const char* min_label = nullptr;
  const char* max_label = nullptr;
  CambiSeverityDist dist{};
};

struct CambiFrameReport {
  double cambi = 0.0;
  double cambi_q = 0.0;
  int severity = 0;
  const char* severity_label = nullptr;
};

// Reusable frame-score accumulator for clip summaries and future monitoring windows.
class CambiAggregate {
 public:
  void clear();
  void add_frame(double cambi_score);

  int frames() const { return static_cast<int>(scores_.size()); }
  const std::vector<double>& scores() const { return scores_; }

  void set_upstream_pooled(double mean, double harmonic_mean, double min, double max);

  CambiFrameReport frame_report(int index) const;
  CambiScoreStats cambi_stats() const;
  CambiScoreStats cambi_q_stats() const;
  CambiSeveritySummary severity_summary() const;

 private:
  static CambiScoreStats derived_stats(const std::vector<double>& values, bool harmonic_available,
                                       double harmonic_override);
  static CambiSeveritySummary summarize_severity(const std::vector<double>& scores);

  std::vector<double> scores_;
  bool has_upstream_ = false;
  double upstream_mean_ = 0.0;
  double upstream_harmonic_ = 0.0;
  double upstream_min_ = 0.0;
  double upstream_max_ = 0.0;
};

void print_cambi_frame(double cambi_score, bool severity = true);
void print_cambi_frame_line(int frame_index, double cambi_score, bool severity = true);
void print_cambi_summaries(const CambiAggregate& agg, bool severity = true);
// Window summaries include percentiles for the window only (bounded live mode).
void print_cambi_window_summaries(int frame_lo, int frame_hi, bool partial,
                                  const CambiAggregate& agg, bool severity = true);
void print_cambi_profile(const CambiProfileTimings& profile, double wall_sec);

}  // namespace pixvqa