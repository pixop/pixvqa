// Copyright 2016-2020 Netflix, Inc. (upstream CAMBI).
// Derived from libvmaf commit 74f930d17de8c58e7c2ce55e2b897b0030ebd8ef.
// Licensed under the BSD+Patent License: https://opensource.org/licenses/BSDplusPatent
// See THIRD_PARTY_NOTICES.md for upstream provenance and license.
#include "pixvqa/cambi_native_params.hpp"
#include "pixvqa/types.hpp"

#include <cmath>
#include <stdexcept>

namespace pixvqa {
namespace {

constexpr double kBt1886Gamma = 2.4;
constexpr double kBt1886Lw = 300.0;
constexpr double kBt1886Lb = 0.01;
constexpr double kDefaultTvi = 0.019;
constexpr int kDefaultWindow = 65;
constexpr int kMaxLogContrast = 2;
constexpr int kContrastWeights[32] = {
    1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8,
    8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
};

double bt1886_eotf(double v) {
  const double a = std::pow(std::pow(kBt1886Lw, 1.0 / kBt1886Gamma) - std::pow(kBt1886Lb, 1.0 / kBt1886Gamma),
                            kBt1886Gamma);
  const double b =
      std::pow(kBt1886Lb, 1.0 / kBt1886Gamma) /
      (std::pow(kBt1886Lw, 1.0 / kBt1886Gamma) - std::pow(kBt1886Lb, 1.0 / kBt1886Gamma));
  return a * std::pow(std::max(v + b, 0.0), kBt1886Gamma);
}

// ST 2084 EOTF, same constants/operation order as pinned luminance_tools.c.
double pq_eotf(double v) {
  constexpr double m1 = 0.1593017578125, m2 = 78.84375;
  constexpr double c1 = 0.8359375, c2 = 18.8515625, c3 = 18.6875;
  const double num = std::max(std::pow(v, 1.0 / m2) - c1, 0.0);
  const double den = c2 - c3 * std::pow(v, 1.0 / m2);
  return 10000.0 * std::pow(num / den, 1.0 / m1);
}

double sample_luminance(int sample, int foot, int head, CambiEotf eotf) {
  const int clipped = sample < foot ? foot : (sample > head ? head : sample);
  const double normalized = static_cast<double>(clipped - foot) / static_cast<double>(head - foot);
  return eotf == CambiEotf::Pq ? pq_eotf(normalized) : bt1886_eotf(normalized);
}

bool tvi_condition(int sample, int diff, double tvi_threshold, int foot, int head, CambiEotf eotf) {
  const double mean_l = sample_luminance(sample, foot, head, eotf);
  const double diff_l = sample_luminance(sample + diff, foot, head, eotf);
  return (diff_l - mean_l) > tvi_threshold * mean_l;
}

enum class Bisect { TooSmall, Correct, TooBig };

Bisect tvi_hard_threshold(int sample, int diff, double tvi_threshold, int foot, int head, CambiEotf eotf) {
  if (!tvi_condition(sample, diff, tvi_threshold, foot, head, eotf)) return Bisect::TooBig;
  if (tvi_condition(sample + 1, diff, tvi_threshold, foot, head, eotf)) return Bisect::TooSmall;
  return Bisect::Correct;
}

int get_tvi_for_diff(int diff, double tvi_threshold, int foot, int head, CambiEotf eotf) {
  int lo = foot;
  int hi = head - diff - 1;
  Bisect b = tvi_hard_threshold(lo, diff, tvi_threshold, foot, head, eotf);
  if (b == Bisect::TooBig) return 0;
  if (b == Bisect::Correct) return lo;
  b = tvi_hard_threshold(hi, diff, tvi_threshold, foot, head, eotf);
  if (b == Bisect::TooSmall) return (1 << 10) - 1;
  if (b == Bisect::Correct) return hi;
  while (true) {
    const int mid = lo + (hi - lo) / 2;
    b = tvi_hard_threshold(mid, diff, tvi_threshold, foot, head, eotf);
    if (b == Bisect::TooBig)
      hi = mid;
    else if (b == Bisect::TooSmall)
      lo = mid;
    else
      return mid;
  }
}

int get_vlt_luma(double visibility_threshold, int foot, int head, CambiEotf eotf) {
  int sample = foot;
  while (sample_luminance(sample, foot, head, eotf) < visibility_threshold) ++sample;
  return sample == foot ? 0 : sample;
}

void adjust_window_size(uint16_t* window, int width, int height) {
  *window = static_cast<uint16_t>(((*window) * (width + height)) / 375) >> 4;
  *window |= 1;
}

}  // namespace

CambiNativeParams build_cambi_native_params(const VideoFormat& fmt, CambiEotf eotf) {
  if (eotf == CambiEotf::Pq && fmt.bit_depth != 10)
    throw std::runtime_error("CAMBI PQ requires 10-bit native luma");
  if (fmt.bit_depth != 8 && fmt.bit_depth != 10)
    throw std::runtime_error("CAMBI GPU supports 8-bit and 10-bit only");
  if (fmt.chroma != ChromaFormat::YUV420)
    throw std::runtime_error("CAMBI GPU supports YUV420 only");
  if (fmt.width < 216 || fmt.height < 216)
    throw std::runtime_error("CAMBI GPU requires at least 216x216");

  CambiNativeParams p{};
  p.enc_width = fmt.width;
  p.enc_height = fmt.height;
  p.enc_bitdepth = fmt.bit_depth;
  p.window_size = kDefaultWindow;
  adjust_window_size(&p.window_size, p.enc_width, p.enc_height);
  p.num_diffs = 1 << kMaxLogContrast;

  const int foot = 16 * (1 << (10 - 8));
  const int head = 235 * (1 << (10 - 8));

  for (int d = 0; d < p.num_diffs; ++d) {
    p.tvi_for_diff[d] =
        static_cast<uint16_t>(get_tvi_for_diff(d + 1, kDefaultTvi, foot, head, eotf) + p.num_diffs);
    p.diff_weights[d] = kContrastWeights[d];
  }
  for (int d = -p.num_diffs; d <= p.num_diffs; ++d)
    p.all_diffs[d + p.num_diffs] = d;

  p.vlt_luma = static_cast<uint16_t>(get_vlt_luma(0.0, foot, head, eotf));

  const int v_lo_signed = static_cast<int>(p.vlt_luma) - 3 * p.num_diffs + 1;
  p.v_band_base = v_lo_signed > 0 ? static_cast<uint16_t>(v_lo_signed) : 0;
  p.v_band_size = static_cast<uint16_t>(p.tvi_for_diff[p.num_diffs - 1] + 1 - p.v_band_base);

  const int max_window = p.window_size;
  if (max_window * max_window >= 4226)
    throw std::runtime_error("CAMBI window exceeds reciprocal LUT");
  return p;
}

}  // namespace pixvqa