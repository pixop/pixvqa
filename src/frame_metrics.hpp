#pragma once

#include "pixvqa/fipc_frame.hpp"
#include "pixvqa/pu21.hpp"

#include <optional>

namespace pixvqa {

// Own only the planes needed by this job. With matching HLG crops the
// optional PQ8 output shares the display transform already done for PU21.
class FrameMetrics {
 public:
  FrameMetrics(int width, int height, int requested_threads, const fipc::Picture& left,
               const fipc::Picture& right, const std::vector<std::string>& accepted);
  void set_reference(const uint8_t* rgb, size_t stride, std::vector<uint8_t>* pq8) {
    similarity_.reset();
    convert(rgb, stride, ref_, pq8);
  }
  void set_test(const uint8_t* rgb, size_t stride, std::vector<uint8_t>* pq8) { convert(rgb, stride, test_, pq8); }
  double score(const std::string& metric);
  const char* clamp() const;

 private:
  struct Side {
    Frame yuv;
    std::optional<HdrRgb48> display;
    Pu21Image pu;
  };
  void convert(const uint8_t* rgb, size_t stride, Side& output, std::vector<uint8_t>* pq8) const;
  void convert24(const uint8_t* rgb, size_t stride, Frame& output) const;

  VideoFormat format_;
  Side ref_, test_;
  int threads_;
  bool sample_, hdr_, ssim_, msssim_;
  std::optional<Pu21FrameScore> similarity_;
};

}  // namespace pixvqa
