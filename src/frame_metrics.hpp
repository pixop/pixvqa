#pragma once

#include "pixvqa/cambi.hpp"
#include "pixvqa/fipc_frame.hpp"
#include "pixvqa/pu21.hpp"

#include <optional>

namespace pixvqa {

inline VideoFormat temporal_format(int width, int height, int depth, bool vmaf) {
  return {width, height, depth == 16 ? 10 : depth,
          vmaf || depth == 8 ? ChromaFormat::YUV420 : ChromaFormat::YUV444};
}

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
  // One independent signal-domain YUV420 converter for HDR-ChipQA.
  FrameMetrics(const fipc::Picture& picture, int requested_threads);
  void chipqa_planes(const uint8_t* src, size_t stride, std::vector<uint16_t>& planes);
  const std::vector<uint8_t>& cvvdp_pair() const { return cvvdp_; }
  void set_reference(const uint8_t* rgb, size_t stride, std::vector<uint8_t>* pq8) {
    similarity_.reset();
    convert(rgb, stride, ref_, pq8);
  }
  void set_test(const uint8_t* rgb, size_t stride, std::vector<uint8_t>* pq8) { convert(rgb, stride, test_, pq8); }
  double score(const std::string& metric);
  const char* clamp() const;
  const Frame& reference(bool vmaf) const { return ref_.temporal(vmaf); }
  const Frame& test(bool vmaf) const { return test_.temporal(vmaf); }

 private:
  struct Side {
    Frame yuv, vmaf, xpsnr;
    const Frame& temporal(bool for_vmaf) const {
      const auto& wide = for_vmaf ? vmaf : xpsnr;
      return wide.y.storage.empty() ? yuv : wide;
    }
    bool hlg = false, render_pq = false;
    std::optional<HdrRgb48> display;
    Pu21Image pu;
  };
  void convert(const uint8_t* rgb, size_t stride, Side& output, std::vector<uint8_t>* pq8);
  void convert24(const uint8_t* rgb, size_t stride, Frame& output) const;

  VideoFormat format_;
  Side ref_, test_;
  int threads_;
  bool sample_, hdr_, vmaf10_, xpsnr10_, pu_, ssim_, msssim_;
  std::vector<uint8_t> cvvdp_;
  std::optional<Pu21FrameScore> similarity_;
};

}  // namespace pixvqa
