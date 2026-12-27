#pragma once

#include "pixvqa/types.hpp"

#include <string>

namespace pixvqa {

// The first worker profile compares 8-bit, nonlinear SDR comparison pixels.
// Buffer ownership and wire framing are independent of the metric kernels.
class SdrFrameMetrics {
 public:
  SdrFrameMetrics(int width, int height, int requested_threads);
  void set_reference(const uint8_t* rgb) { convert(rgb, ref_); }
  void set_test(const uint8_t* rgb) { convert(rgb, test_); }
  double score(const std::string& metric) const;

 private:
  void convert(const uint8_t* rgb, Frame& output) const;

  VideoFormat format_;
  Frame ref_, test_;
  int threads_;
};

}  // namespace pixvqa
