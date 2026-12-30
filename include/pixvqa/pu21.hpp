#pragma once

#include "pixvqa/hdr.hpp"
#include "pixvqa/types.hpp"

#include <string>
#include <vector>

namespace pixvqa {

// banding_glare PU21. IEEE-754 binary64. Input is clamped to [0.005, 10000].
// Coefficients: gfxdisp/pu21 matlab/pu21_encoder.m. See licenses/PU21_BSD.txt.
double pu21_encode(double luminance_cdm2);

// 10 log10(256^2 / mse), or +inf when mse is 0.
double pu21_psnr_from_mse(double mse);

struct Pu21FrameScore {
  double psnr = 0;  // +inf when the RGB mean square error is 0
  double mse = 0;   // pooled over R, G, and B; psnr is derived from this value only
  // Per-component diagnostics. They do not feed psnr or mse.
  double psnr_r = 0, psnr_g = 0, psnr_b = 0;
  double mse_r = 0, mse_g = 0, mse_b = 0;
  double ssim = 0;
  double msssim = 0;
  bool clamped = false;
};

// Shared intermediate for reconstructed files and packed comparison RGB.
// RGB drives pooled PSNR. Photometric luminance drives both SSIM metrics.
struct Pu21Image {
  int width = 0, height = 0;
  std::vector<double> r, g, b, y;
  bool clamped = false;

  void prepare(int w, int h, bool rgb, bool luminance);
  // Independent pixels can be encoded in parallel. OR the returned clipping
  // flags into clamped after the workers join.
  bool encode(size_t index, const HdrRgb48::Nits& nits, bool bt709 = false);
};

std::string pu21_score_images(const Pu21Image& ref, const Pu21Image& test, bool want_psnr,
                              bool want_ssim, bool want_msssim, int threads, Pu21FrameScore& out);

// One reconstruction is shared by every selected PU21 metric.
// SSIM and MS-SSIM run only when requested. A frame smaller than 11x11 cannot
// host those two metrics.
std::string pu21_score_frame(const Frame& ref, const Frame& dist, const VideoFormat& fmt,
                             const HdrEffective& ref_hdr, const HdrEffective& dist_hdr, bool want_psnr,
                             bool want_ssim, bool want_msssim, int threads, Pu21FrameScore& out);

// Reconstructed chroma sample in code units, after siting and upsampling.
void pu21_reconstructed_chroma(const Frame& frame, const VideoFormat& fmt, HdrChromaLoc loc,
                               HdrChromaUp up, int x, int y, double& cb_code, double& cr_code);

}  // namespace pixvqa
