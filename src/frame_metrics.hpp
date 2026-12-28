#pragma once

#include "pixvqa/cambi.hpp"
#include "pixvqa/fipc_frame.hpp"
#include "pixvqa/metric_inputs.hpp"
#include "pixvqa/pu21.hpp"

#include <optional>

namespace pixvqa {

// RGB24 uses 8-bit 4:2:0 for both. With RGB48, source-domain metrics
// keep 4:4:4 samples, while display-domain 4:2:0 maps HLG to PQ.
enum class TemporalInput { Signal, Display420 };

inline VideoFormat temporal_format(int width, int height, int depth, TemporalInput input) {
  return {width, height, depth_8_or_10(depth),
          input == TemporalInput::Display420 || depth == 8 ? ChromaFormat::YUV420 : ChromaFormat::YUV444};
}

// One independent crop, packed Y then U then V. Preserve the source transfer.
void pack_signal_420(const uint8_t* src, size_t stride, const fipc::Picture& picture, int threads,
                     std::vector<uint16_t>& planes);

// A per-side CPU banding meter. Reuse an identical VMAF crop when available.
// Otherwise retain one luma plane, including for odd-sized visible crops.
class FrameCambi {
 public:
  std::string start(const fipc::Picture& p, int threads, bool shared);
  double score(const uint8_t* src, size_t stride, const Frame* paired);
  std::vector<fipc::Field> metadata;

 private:
#ifdef PIXVQA_HAS_VMAF
  CambiMeter meter_;
  Frame luma_;
  std::optional<HdrRgb48> display_;
  int threads_ = 1;
  bool hdr_ = false, wide_ = false;
#endif
};

// Own only the planes needed by this job. With matching HLG crops the
// optional PQ8 output shares the display transform with PU21 and VMAF.
class FrameMetrics {
 public:
  FrameMetrics(int width, int height, int requested_threads, const fipc::Picture& left,
               const fipc::Picture& right, const std::vector<std::string>& accepted, bool cvvdp_pq = false);
  const std::vector<uint8_t>& cvvdp_pair() const { return cvvdp_; }
  void set_reference(const uint8_t* rgb, size_t stride, std::vector<uint8_t>* pq8) {
    similarity_.reset();
    convert(rgb, stride, ref_, pq8);
  }
  void set_test(const uint8_t* rgb, size_t stride, std::vector<uint8_t>* pq8) { convert(rgb, stride, test_, pq8); }
  double score(const std::string& metric);
  const char* clamp() const;
  const Frame& reference(TemporalInput input) const { return ref_.temporal(input, format_.bit_depth); }
  const Frame& test(TemporalInput input) const { return test_.temporal(input, format_.bit_depth); }

 private:
  struct Side {
    Frame yuv, display420, signal444;
    const Frame& temporal(TemporalInput input, int depth) const {
      if (depth == 8) return yuv;
      return input == TemporalInput::Display420 ? display420 : signal444;
    }
    size_t pair_offset = 0;
    bool hlg = false, render_pq = false;
    std::optional<HdrRgb48> display;
    Pu21Image pu;
  };
  void convert(const uint8_t* rgb, size_t stride, Side& output, std::vector<uint8_t>* pq8);

  VideoFormat format_;
  Side ref_, test_;
  int threads_;
  bool sample_, hdr_, display420_, signal444_, pu_, ssim_, msssim_;
  std::vector<uint8_t> cvvdp_;
  std::optional<Pu21FrameScore> similarity_;
};

}  // namespace pixvqa
