#pragma once

#include <cmath>

namespace pixvqa {

// Exact integral of the empirical step survival S(x) = P(Q >= x) over [lower, upper],
// normalized by the interval length and reported in percent:
//   100 * mean(clamp((Q - lower) / (upper - lower), 0, 1))
// NaN is an invalid sample and is omitted. +inf clamps to 1 and -inf clamps to 0;
// both are counted. This is not the published Python trapezoidal approximation
// of a linearly interpolated survival curve.
// `finite` counts accepted samples, including infinities.
struct QcsAccum {
  double lower = 0;
  double upper = 1;
  double sum_clamped = 0;
  int finite = 0;

  void add(double q) {
    if (std::isnan(q)) return;
    if (q >= upper) {
      sum_clamped += 1.0;
    } else if (q > lower) {
      const double width = upper - lower;
      // Opposite-sign finite bounds can have a width greater than DBL_MAX.
      sum_clamped += std::isfinite(width) ? (q - lower) / width :
                     (q * 0.5 - lower * 0.5) / (upper * 0.5 - lower * 0.5);
    }
    ++finite;
  }

  bool available() const { return finite > 0; }

  double percent() const { return 100.0 * sum_clamped / static_cast<double>(finite); }
};

}  // namespace pixvqa
