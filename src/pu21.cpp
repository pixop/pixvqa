// PU21 banding_glare encoder.
//
// Coefficients and the encoding formula are taken from the reference
// implementation matlab/pu21_encoder.m (parameters updated 2020-06-02):
//   https://github.com/gfxdisp/pu21
// Copyright (c) 2021, Graphics and Displays group - University of Cambridge.
// That implementation is BSD-3-Clause. The license text is licenses/PU21_BSD.txt.
// This file reimplements the formula. It does not contain the MATLAB sources.
//
// Mantiuk, R. K., and Azimi, M. (2021). "PU21: A Novel Perceptually Uniform
// Encoding for Adapting Existing Quality Metrics for HDR." Picture Coding
// Symposium (PCS). https://doi.org/10.1109/PCS50896.2021.9477471
//
// Intermediate values use IEEE-754 binary64. The quadratic approximation is
// not used. Encoded values are not rescaled to 0-1. The nominal metric peak
// remains 256, the range at which 100 cd/m2 maps to about 256.

#include "pixvqa/pu21.hpp"

#include "pixvqa/msssim.hpp"
#include "pixvqa/ssim.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace pixvqa {
namespace {

constexpr double kLMin = 0.005;
constexpr double kLMax = 10000.0;
constexpr double kPuPeak = 256.0;

double sample_clamp(const uint16_t* data, int stride, int w, int h, int x, int y) {
  if (x < 0) x = 0;
  if (y < 0) y = 0;
  if (x >= w) x = w - 1;
  if (y >= h) y = h - 1;
  return static_cast<double>(data[static_cast<size_t>(y) * stride + x]);
}

double bilinear_code(const uint16_t* data, int stride, int w, int h, double x, double y) {
  if (w <= 0 || h <= 0) return 0.0;
  if (x < 0.0) x = 0.0;
  if (y < 0.0) y = 0.0;
  const double x_max = static_cast<double>(w - 1);
  const double y_max = static_cast<double>(h - 1);
  if (x > x_max) x = x_max;
  if (y > y_max) y = y_max;
  const int x0 = static_cast<int>(std::floor(x));
  const int y0 = static_cast<int>(std::floor(y));
  const int x1 = std::min(x0 + 1, w - 1);
  const int y1 = std::min(y0 + 1, h - 1);
  const double tx = x - static_cast<double>(x0);
  const double ty = y - static_cast<double>(y0);
  const double a = sample_clamp(data, stride, w, h, x0, y0);
  const double b = sample_clamp(data, stride, w, h, x1, y0);
  const double c = sample_clamp(data, stride, w, h, x0, y1);
  const double d = sample_clamp(data, stride, w, h, x1, y1);
  return (1.0 - tx) * (1.0 - ty) * a + tx * (1.0 - ty) * b + (1.0 - tx) * ty * c + tx * ty * d;
}

double nearest_code(const uint16_t* data, int stride, int w, int h, double x, double y) {
  const int ix = static_cast<int>(std::floor(x + 0.5));
  const int iy = static_cast<int>(std::floor(y + 0.5));
  return sample_clamp(data, stride, w, h, ix, iy);
}

void chroma_coord(HdrChromaLoc loc, ChromaFormat fmt, int x, int y, double& cx, double& cy) {
  if (fmt == ChromaFormat::YUV444) {
    cx = static_cast<double>(x);
    cy = static_cast<double>(y);
    return;
  }
  if (fmt == ChromaFormat::YUV422) {
    cy = static_cast<double>(y);
    cx = loc == HdrChromaLoc::Center ? (static_cast<double>(x) - 0.5) / 2.0
                                     : static_cast<double>(x) / 2.0;
    return;
  }
  if (loc == HdrChromaLoc::Center) {
    cx = (static_cast<double>(x) - 0.5) / 2.0;
    cy = (static_cast<double>(y) - 0.5) / 2.0;
  } else if (loc == HdrChromaLoc::TopLeft) {
    cx = static_cast<double>(x) / 2.0;
    cy = static_cast<double>(y) / 2.0;
  } else {
    cx = static_cast<double>(x) / 2.0;
    cy = (static_cast<double>(y) - 0.5) / 2.0;
  }
}

double reconstruct_code(const PlaneBuffer& plane, HdrChromaUp up, double x, double y) {
  if (up == HdrChromaUp::Nearest) {
    return nearest_code(plane.ptr(), plane.stride, plane.width, plane.height, x, y);
  }
  return bilinear_code(plane.ptr(), plane.stride, plane.width, plane.height, x, y);
}

bool encode_frame(const Frame& frame, const VideoFormat& fmt, const HdrEffective& hdr,
                  bool rgb, bool luminance, Pu21Image& out, std::string& err) {
  if (fmt.width < 1 || fmt.height < 1) {
    err = "empty frame";
    return false;
  }
  out.prepare(fmt.width, fmt.height, rgb, luminance);
  for (int y = 0; y < fmt.height; ++y) {
    const uint16_t* yrow = frame.y.ptr() + static_cast<size_t>(y) * frame.y.stride;
    for (int x = 0; x < fmt.width; ++x) {
      double cx = 0, cy = 0;
      chroma_coord(hdr.chroma_loc, fmt.chroma, x, y, cx, cy);
      const double cb_code = reconstruct_code(frame.u, hdr.chroma_up, cx, cy);
      const double cr_code = reconstruct_code(frame.v, hdr.chroma_up, cx, cy);
      double yn = 0, cbn = 0, crn = 0;
      if (!hdr_codes_to_nominal(fmt.bit_depth, hdr.side.range, static_cast<double>(yrow[x]), cb_code,
                                cr_code, yn, cbn, crn)) {
        err = "unsupported bit depth or range";
        return false;
      }
      double rn = 0, gn = 0, bn = 0;
      bool gamut_clamped = false;
      if (!hdr_display_rgb(hdr, yn, cbn, crn, rn, gn, bn, &gamut_clamped)) {
        err = "no valid display transform for this transfer/sample";
        return false;
      }
      const size_t i = static_cast<size_t>(y) * fmt.width + x;
      if (out.encode(i, {rn, gn, bn}, hdr.side.matrix == HdrMatrix::Bt709) || gamut_clamped)
        out.clamped = true;
    }
  }
  return true;
}

}  // namespace

double pu21_encode(double luminance_cdm2) {
  double y = luminance_cdm2;
  if (y < kLMin) y = kLMin;
  if (y > kLMax) y = kLMax;
  // V = max(p7 * (((p1 + p2*Y^p4) / (1 + p3*Y^p4))^p5 - p6), 0)
  constexpr double p1 = 0.353487901;
  constexpr double p2 = 0.3734658629;
  constexpr double p3 = 8.277049286e-05;
  constexpr double p4 = 0.9062562627;
  constexpr double p5 = 0.09150303166;
  constexpr double p6 = 0.9099517204;
  constexpr double p7 = 596.3148142;
  const double yp = std::pow(y, p4);
  const double inner = (p1 + p2 * yp) / (1.0 + p3 * yp);
  const double value = p7 * (std::pow(inner, p5) - p6);
  return value > 0.0 ? value : 0.0;
}

void Pu21Image::prepare(int w, int h, bool rgb, bool luminance) {
  if (w < 1 || h < 1 || static_cast<size_t>(w) > r.max_size() / static_cast<size_t>(h))
    throw std::invalid_argument("invalid PU21 image dimensions");
  width = w;
  height = h;
  const size_t n = static_cast<size_t>(w) * h;
  r.resize(rgb ? n : 0);
  g.resize(rgb ? n : 0);
  b.resize(rgb ? n : 0);
  y.resize(luminance ? n : 0);
  clamped = false;
}

bool Pu21Image::encode(size_t i, const HdrRgb48::Nits& nits, bool bt709) {
  const auto outside = [](double n) { return n < kLMin || n > kLMax; };
  const auto rn = nits[0], gn = nits[1], bn = nits[2];
  if (!r.empty()) {
    r[i] = pu21_encode(rn);
    g[i] = pu21_encode(gn);
    b[i] = pu21_encode(bn);
  }
  const double lum = bt709 ? 0.2126 * rn + 0.7152 * gn + 0.0722 * bn
                           : 0.2627 * rn + 0.6780 * gn + 0.0593 * bn;
  if (!y.empty()) y[i] = pu21_encode(lum);
  return outside(rn) || outside(gn) || outside(bn) || outside(lum);
}

double pu21_psnr_from_mse(double mse) {
  if (mse == 0.0) return std::numeric_limits<double>::infinity();
  return 10.0 * std::log10((kPuPeak * kPuPeak) / mse);
}

void pu21_reconstructed_chroma(const Frame& frame, const VideoFormat& fmt, HdrChromaLoc loc,
                               HdrChromaUp up, int x, int y, double& cb_code, double& cr_code) {
  double cx = 0, cy = 0;
  chroma_coord(loc, fmt.chroma, x, y, cx, cy);
  cb_code = reconstruct_code(frame.u, up, cx, cy);
  cr_code = reconstruct_code(frame.v, up, cx, cy);
}

std::string pu21_score_frame(const Frame& ref, const Frame& dist, const VideoFormat& fmt,
                             const HdrEffective& ref_hdr, const HdrEffective& dist_hdr, bool want_psnr,
                             bool want_ssim, bool want_msssim, int threads, Pu21FrameScore& out) {
  out = Pu21FrameScore{};
  if ((want_ssim || want_msssim) && (fmt.width < 11 || fmt.height < 11)) {
    return "PU21-SSIM and PU21-MS-SSIM need at least 11x11 luma";
  }
  Pu21Image a, b;
  std::string err;
  if (!encode_frame(ref, fmt, ref_hdr, want_psnr, want_ssim || want_msssim, a, err)) return "reference: " + err;
  if (!encode_frame(dist, fmt, dist_hdr, want_psnr, want_ssim || want_msssim, b, err)) return "distorted: " + err;
  return pu21_score_images(a, b, want_psnr, want_ssim, want_msssim, threads, out);
}

std::string pu21_score_images(const Pu21Image& a, const Pu21Image& b, bool want_psnr,
                              bool want_ssim, bool want_msssim, int threads, Pu21FrameScore& out) {
  out = Pu21FrameScore{};
  const int w = a.width, h = a.height;
  const size_t n = static_cast<size_t>(w) * h;
  if (w <= 0 || h <= 0 || w != b.width || h != b.height) return "invalid PU21 image dimensions";
  for (const auto* image : {&a, &b}) {
    if (want_psnr && (image->r.size() != n || image->g.size() != n || image->b.size() != n))
      return "missing PU21 RGB samples";
    if ((want_ssim || want_msssim) && (image->y.size() != n || w < 11 || h < 11))
      return "PU21-SSIM and PU21-MS-SSIM need at least 11x11 luma";
  }
  out.clamped = a.clamped || b.clamped;
  if (want_psnr) {
    long double acc = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const double dr = a.r[i] - b.r[i];
      const double dg = a.g[i] - b.g[i];
      const double db = a.b[i] - b.b[i];
      acc += static_cast<long double>(dr * dr + dg * dg + db * db);
    }
    out.mse = static_cast<double>(acc / static_cast<long double>(n * 3));
    out.psnr = pu21_psnr_from_mse(out.mse);
    // Separate pass: sharing the squares with the pooled loop lets the compiler
    // contract that sum differently, which changes the pooled value in the last bits.
    long double acc_r = 0.0, acc_g = 0.0, acc_b = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const double dr = a.r[i] - b.r[i];
      const double dg = a.g[i] - b.g[i];
      const double db = a.b[i] - b.b[i];
      acc_r += static_cast<long double>(dr * dr);
      acc_g += static_cast<long double>(dg * dg);
      acc_b += static_cast<long double>(db * db);
    }
    out.mse_r = static_cast<double>(acc_r / static_cast<long double>(n));
    out.mse_g = static_cast<double>(acc_g / static_cast<long double>(n));
    out.mse_b = static_cast<double>(acc_b / static_cast<long double>(n));
    out.psnr_r = pu21_psnr_from_mse(out.mse_r);
    out.psnr_g = pu21_psnr_from_mse(out.mse_g);
    out.psnr_b = pu21_psnr_from_mse(out.mse_b);
  }
  if (want_msssim) {
    out.msssim = msssim_plane_doubles(a.y.data(), b.y.data(), w, h, kPuPeak, threads, want_ssim ? &out.ssim : nullptr);
  } else if (want_ssim) {
    out.ssim = ssim_means_doubles(a.y.data(), w, b.y.data(), w, w, h, kPuPeak, threads).ssim;
  }
  return {};
}

}  // namespace pixvqa
