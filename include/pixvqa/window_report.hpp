#pragma once
#include "pixvqa/qcs.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace pixvqa {
// Reporting only: no changes to sampling, temporal context or clip pooling.
class WindowReporter {
 public:
  WindowReporter(int width, const char* metric, const char* basis = "frame-score",
                 bool qcs = false, double lo = 0, double hi = 1)
      : width_(width), metric_(metric), basis_(basis), qcs_(qcs), acc_{lo, hi, 0, 0} {}
  void add(long frame, double score) {
    if (!width_) return;
    while (frame >= start_ + width_) emit(start_ + width_ - 1);
    if (!std::isnan(score)) {
      values_.push_back(score);
      acc_.add(score);
    }
    if (frame == start_ + width_ - 1) emit(frame);
  }
  void finish(long frames) {
    if (!width_) return;
    while (start_ < frames) emit(std::min(start_ + width_, frames) - 1);
  }
 private:
  static double quantile(const std::vector<double>& a, double p) {
    const double h = (a.size() - 1) * p;
    const size_t i = static_cast<size_t>(h);
    const double f = h - i;
    if (f == 0 || a[i] == a[i + 1]) return a[i];
    return (1 - f) * a[i] + f * a[i + 1];
  }
  void emit(long end) {
    std::printf("[ WINDOW metric:%s frames:%ld-%ld partial:%d basis:%s samples:%zu",
                metric_, start_, end, end - start_ + 1 < width_, basis_, values_.size());
    if (values_.empty()) {
      std::printf(" mean:N/A min:N/A max:N/A p50:N/A p95:N/A p99:N/A");
    } else {
      double sum = 0;
      for (double v : values_) sum += v;
      std::sort(values_.begin(), values_.end());
      std::printf(" mean:%.6f min:%.6f max:%.6f p50:%.6f p95:%.6f p99:%.6f",
                  sum / values_.size(), values_.front(), values_.back(),
                  quantile(values_, .50), quantile(values_, .95), quantile(values_, .99));
    }
    if (qcs_) {
      if (acc_.available()) std::printf(" qcs:%.6f", acc_.percent());
      else std::printf(" qcs:N/A");
      std::printf(" qcs-range:[%.6g,%.6g]", acc_.lower, acc_.upper);
    }
    std::printf(" ]\n");
    std::fflush(stdout);
    values_.clear();
    acc_.sum_clamped = 0;
    acc_.finite = 0;
    start_ += width_;
  }
  int width_;
  const char* metric_;
  const char* basis_;
  bool qcs_;
  QcsAccum acc_;
  long start_ = 0;
  std::vector<double> values_;
};
}  // namespace pixvqa
