#pragma once

#include "pixvqa/cambi_native_params.hpp"
#include "pixvqa/cuda_backend.hpp"
#include "pixvqa/types.hpp"

#include <cstddef>
#include <string>

namespace pixvqa {

struct CambiCudaTimings {
  double h2d_ms = 0.0;
  double score_ms = 0.0;
  double d2h_ms = 0.0;
  // Wall intervals for preprocessing/mask; optional CUDA event timings
  // across all scales (-1 when PIXVQA_CAMBI_CUDA_PROFILE_PHASES is unset).
  double preprocess_ms = 0.0, mask_ms = 0.0;
  double filter_ms = -1.0, contrast_ms = -1.0, pool_ms = -1.0;
};

// Host-side params builder (BT.1886 or PQ limited range, default CAMBI constants).
CambiNativeParams build_cambi_native_params(const VideoFormat& fmt, CambiEotf eotf = CambiEotf::Bt1886);

bool cuda_cambi_device_ready(std::string* why = nullptr);

// Initialize device scratch for fmt. Fails if allocation would exceed ~512 MiB CAMBI budget.
void cuda_cambi_prepare(const VideoFormat& fmt, CambiEotf eotf = CambiEotf::Bt1886);
void cuda_cambi_release();

// Score one frame. Host path uploads luma (pitch in samples). Resident path uses device plane.
// Synchronizes the dedicated CAMBI stream before return. Device input must be
// ready on entry (producer synchronized), low-aligned uint16 samples, and read-only.
// One shared scratch context per process; not a multi-stream production API.
double cuda_cambi_score_host_luma(const uint16_t* y, int pitch_samples, const VideoFormat& fmt,
                                  CambiCudaTimings* timings = nullptr, CambiEotf eotf = CambiEotf::Bt1886);
double cuda_cambi_score_device_luma(const DevicePlane& y_plane, const VideoFormat& fmt,
                                    CambiCudaTimings* timings = nullptr, CambiEotf eotf = CambiEotf::Bt1886);

// Same-video pipeline. One in-flight frame; producer-ready on entry.
// The optional reuse stream waits for the input-consumed event before writing
// the same device plane again. With no reuse stream, keep input alive until collect.
bool cuda_cambi_pipeline_enabled();
void cuda_cambi_submit_device_luma(const DevicePlane& y_plane, const VideoFormat& fmt,
                                   void* reuse_stream, CambiEotf eotf = CambiEotf::Bt1886);
double cuda_cambi_collect(CambiCudaTimings* timings = nullptr);

std::size_t cuda_cambi_tracked_bytes();
void* cuda_cambi_stream_handle();

}  // namespace pixvqa