#pragma once

#include "pixvqa/fipc_frame.hpp"
#include "pixvqa/pu21.hpp"

#include <optional>

namespace pixvqa {

// Own only the planes needed by this job. Every accepted metric consumes the
// same packed samples, with one display transform per side, per pixel.
class FrameMetrics {
 public:
  FrameMetrics(int width, int height, int requested_threads, const fipc::Picture& left,
               const fipc::Picture& right, const std::vector<std::string>& accepted);
  void set_reference(const uint8_t* rgb) {
    similarity_.reset();
    convert(rgb, ref_);
  }
  void set_test(const uint8_t* rgb) { convert(rgb, test_); }
  double score(const std::string& metric);
  const char* clamp() const;

 private:
  struct Side {
    Frame yuv;
    std::optional<HdrRgb48> display;
    Pu21Image pu;
  };
  void convert(const uint8_t* rgb, Side& output) const;
  void convert24(const uint8_t* rgb, Frame& output) const;

  VideoFormat format_;
  Side ref_, test_;
  int threads_;
  bool sample_, hdr_, ssim_, msssim_;
  std::optional<Pu21FrameScore> similarity_;
};

}  // namespace pixvqa
