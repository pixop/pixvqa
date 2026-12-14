#pragma once

#include <cstdint>

namespace pixvqa {

// Host-computed CAMBI constants matching pinned libvmaf defaults (no-reference SDR / PQ).
struct CambiNativeParams {
  int enc_width = 0;
  int enc_height = 0;
  int enc_bitdepth = 10;
  uint16_t window_size = 65;
  double topk = 0.6;
  int num_diffs = 4;  // 1 << max_log_contrast (default 2)
  uint16_t tvi_for_diff[4] = {};
  uint16_t vlt_luma = 0;
  int diff_weights[4] = {};
  int all_diffs[9] = {};  // 2 * num_diffs + 1
  uint16_t v_band_base = 0;
  uint16_t v_band_size = 0;
  double cambi_max_val = 1000.0;
};

}  // namespace pixvqa