// Copyright 2016-2020 Netflix, Inc. (upstream CAMBI).
// Derived from libvmaf commit 74f930d17de8c58e7c2ce55e2b897b0030ebd8ef.
// Licensed under the BSD+Patent License: https://opensource.org/licenses/BSDplusPatent
// See THIRD_PARTY_NOTICES.md for upstream provenance and license.
// Device-side CAMBI helpers matching pinned libvmaf cambi.c (BSD+Patent upstream).
// Parallel orchestration lives in cuda_cambi.cu; no serial whole-frame kernel.
#pragma once

#include "pixvqa/cambi_native_params.hpp"
#include "pixvqa/cambi_reciprocal_lut.hpp"

namespace pixvqa::cambi_cuda_dev {

constexpr int kNumScales = 5;
constexpr int kMaskFilterSize = 7;
// kCudaScaleWeights / kCudaReciprocalLut are defined in cuda_cambi.cu before this header is included.

__device__ inline int imax(int a, int b) { return a > b ? a : b; }
__device__ inline int imin(int a, int b) { return a < b ? a : b; }

__device__ inline uint16_t min3u(uint16_t a, uint16_t b, uint16_t c) {
  if (a <= b && a <= c) return a;
  if (b <= c) return b;
  return c;
}

__device__ inline uint16_t mode3u(uint16_t a, uint16_t b, uint16_t c) {
  if (a == b || a == c) return a;
  if (b == c) return b;
  return min3u(a, b, c);
}

__host__ __device__ inline uint16_t ceil_log2_u32(uint32_t num) {
  if (num == 0) return 0;
  uint32_t tmp = num - 1;
  uint16_t shift = 0;
  while (tmp > 0) {
    tmp >>= 1;
    ++shift;
  }
  return shift;
}

__host__ __device__ inline uint16_t mask_index_for(unsigned width, unsigned height) {
  const uint32_t shifted_wh = (width >> 6) * (height >> 6);
  return static_cast<uint16_t>(
      (kMaskFilterSize * kMaskFilterSize + 3 * (ceil_log2_u32(shifted_wh) - 11) - 1) >> 1);
}

__device__ inline float c_value_pixel_col(const uint16_t* hcol, uint16_t value, const CambiNativeParams& p,
                                           uint16_t v_band_offset_val, uint16_t v_band_size, int hist_stride) {
  const int compact_v_signed = static_cast<int>(value) - static_cast<int>(v_band_offset_val);
  if (static_cast<unsigned>(compact_v_signed) >= v_band_size) return 0.0f;
  const uint16_t compact_v = static_cast<uint16_t>(compact_v_signed);
  const uint16_t p_0 = hcol[compact_v * hist_stride];
  float c_value = 0.0f;
  for (int d = 0; d < p.num_diffs; ++d) {
    if ((value <= p.tvi_for_diff[d]) &&
        ((value + p.all_diffs[p.num_diffs + d + 1]) > p.vlt_luma)) {
      const int idx1 = compact_v_signed + p.all_diffs[p.num_diffs + d + 1];
      const int idx2 = compact_v_signed + p.all_diffs[p.num_diffs - d - 1];
      const uint16_t p_1 = hcol[idx1 * hist_stride];
      const uint16_t p_2 = (idx2 >= 0) ? hcol[idx2 * hist_stride] : 0;
      float val;
      if (p_1 > p_2)
        val = static_cast<float>(p.diff_weights[d] * p_0 * p_1) * kCudaReciprocalLut[p_1 + p_0];
      else
        val = static_cast<float>(p.diff_weights[d] * p_0 * p_2) * kCudaReciprocalLut[p_2 + p_0];
      if (val > c_value) c_value = val;
    }
  }
  return c_value;
}

}  // namespace pixvqa::cambi_cuda_dev