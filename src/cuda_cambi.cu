// Copyright 2016-2020 Netflix, Inc. (upstream CAMBI).
// Derived from libvmaf commit 74f930d17de8c58e7c2ce55e2b897b0030ebd8ef.
// Licensed under the BSD+Patent License: https://opensource.org/licenses/BSDplusPatent
// See THIRD_PARTY_NOTICES.md for upstream provenance and license.
// Parallel native CUDA no-reference CAMBI (pinned libvmaf parity).
#include "pixvqa/cuda_cambi.hpp"
#include "pixvqa/cambi_reciprocal_lut.hpp"
#include "pixvqa/cambi_mask_sum.hpp"
#include "pixvqa/cambi_cuda_geometry.hpp"

namespace pixvqa::cambi_cuda_dev {
__constant__ int kCudaScaleWeights[5] = {16, 8, 4, 2, 1};
__constant__ float kCudaReciprocalLut[cambi_lut::kSize];
}

#include "cambi_cuda_device.cuh"
#include "cambi_cuda_device_col.cuh"
#include "cambi_cuda_radix.cuh"

#include <cub/cub.cuh>
#include <limits>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace pixvqa {
namespace {

constexpr std::size_t kCambiByteBudget = 512u * 1024u * 1024u;
constexpr int kThreads2d = 16;

#define CAMBI_CUDA(expr)                                                                          \
  do {                                                                                            \
    cudaError_t _e = (expr);                                                                      \
    if (_e != cudaSuccess)                                                                        \
      throw std::runtime_error(std::string("cuda_cambi: ") + #expr + ": " + cudaGetErrorString(_e)); \
  } while (0)

struct CambiCudaPhases {
  double preprocess_ms = 0;
  double mask_ms = 0;
  double scale_ms = 0;
  double d2h_ms = 0;
  double filter_ms = -1, contrast_ms = -1, pool_ms = -1;
};

struct CambiCudaCtx {
  VideoFormat fmt{};
  CambiEotf eotf = CambiEotf::Bt1886;
  CambiNativeParams params{};
  cudaStream_t stream = nullptr;
  std::size_t tracked = 0;
  CambiCudaPhases last_phases{};

  uint16_t* d_src = nullptr;       // owned upload scratch
  uint16_t* d_luma_a = nullptr;    // preprocessed / ping
  uint16_t* d_luma_b = nullptr;    // pong
  uint16_t* d_mask_full = nullptr; // full-res mask (decimated per scale)
  uint16_t* d_mask_a = nullptr;
  uint16_t* d_deriv = nullptr;
  uint16_t* d_filter = nullptr;
  float* d_c_values = nullptr;
  float* d_c_sorted = nullptr;
  uint16_t* d_hist = nullptr;  // bins * width
  double* d_scale_scores = nullptr;
  double* d_final_score = nullptr;
  unsigned* d_invalid = nullptr;
  // Qualified RTX 5080 HD/UHD default; exact rank pooling and integer mask.
  bool radix_pool = true;
  bool separable_mask = true;
  bool phase_profile = false;
  int column_tile_rows = cambi_cuda_geometry::kBaselineTileRows;
  int column_threads = 128;
  bool pipeline = false;
  bool pending = false;
  double* h_score = nullptr; // pinned reusable scalar
  cudaEvent_t prep_begin = nullptr, prep_end = nullptr, mask_end = nullptr;
  cudaEvent_t score_end = nullptr, done = nullptr;
  cudaEvent_t scale_begin[5]{}, contrast_begin[5]{}, pool_begin[5]{}, scale_end[5]{};
  cambi_radix::State* d_radix_state = nullptr;
  unsigned* d_radix_counts = nullptr;
  cambi_cuda_radix::Partial* d_radix_partial = nullptr;
  void* d_cub_sort_tmp = nullptr;
  std::size_t cub_sort_tmp_bytes = 0;
};

std::recursive_mutex g_mu;
CambiCudaCtx* g_ctx = nullptr;

template <typename T>
T* alloc(std::size_t n, std::size_t& tracked) {
  T* p = nullptr;
  CAMBI_CUDA(cudaMalloc(&p, n * sizeof(T)));
  tracked += n * sizeof(T);
  return p;
}

template<typename T>
void free_dev(T*& p) {
  if (!p) return;
  cudaFree(p);
  p = nullptr;
}

template<bool Validate>
__global__ void preprocess_kernel(const uint16_t* __restrict__ src, int src_pitch, uint16_t* __restrict__ dst,
                                  int dst_pitch, int width, int height, int in_bpc,
                                  unsigned max_code, unsigned* invalid) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  uint16_t v = src[y * src_pitch + x];
  if constexpr (Validate) {
    if (v > max_code) {
      atomicExch(invalid,1u);
      // Reject at scalar readback; keep subsequent kernels in-domain.
      v = 0;
    }
  }
  uint16_t out = v;
  if (in_bpc >= 10) {
    const int shift = in_bpc - 10;
    const int round = shift == 0 ? 0 : (1 << (shift - 1));
    out = shift == 0 ? v : static_cast<uint16_t>((v + round) >> shift);
  } else {
    out = static_cast<uint16_t>(v << (10 - in_bpc));
  }
  dst[y * dst_pitch + x] = out;
}

__global__ void anti_dither_kernel(const uint16_t* src, uint16_t* dst, int pitch, int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  unsigned sum = src[y * pitch + x], count = 1;
  if (x + 1 < width) { sum += src[y * pitch + x + 1]; ++count; }
  if (y + 1 < height) {
    sum += src[(y + 1) * pitch + x]; ++count;
    if (x + 1 < width) { sum += src[(y + 1) * pitch + x + 1]; ++count; }
  }
  dst[y * pitch + x] = sum / count;
}

__global__ void validate_kernel(const uint16_t* src, int pitch, int width, int height, unsigned max_code,
                                unsigned* invalid) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  if (src[y * pitch + x] > max_code) atomicExch(invalid, 1u);
}

__global__ void deriv_kernel(const uint16_t* img, int pitch, int width, int height, uint16_t* deriv) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  const bool h_eq = (x == width - 1) || (img[y * pitch + x] == img[y * pitch + x + 1]);
  const bool v_eq = (y == height - 1) || (img[y * pitch + x] == img[(y + 1) * pitch + x]);
  deriv[y * width + x] = static_cast<uint16_t>(h_eq && v_eq);
}

__global__ void spatial_mask_kernel(const uint16_t* deriv, int width, int height, uint32_t mask_index,
                                     uint16_t* mask) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  const int pad = cambi_cuda_dev::kMaskFilterSize >> 1;
  uint32_t sum = 0;
  for (int dy = -pad; dy <= pad; ++dy) {
    const int yy = y + dy;
    if (yy < 0 || yy >= height) continue;
    for (int dx = -pad; dx <= pad; ++dx) {
      const int xx = x + dx;
      if (xx < 0 || xx >= width) continue;
      sum += deriv[yy * width + xx];
    }
  }
  mask[y * width + x] = static_cast<uint16_t>(sum > mask_index);
}

// The binary derivative's clipped 7x7 sum is exactly separable. Use the
// existing filter buffer as temporary row sums; no extra allocation.
__global__ void mask_rows_kernel(const uint16_t* deriv, int w, int h, uint16_t* rows) {
  const int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
  if (x>=w || y>=h) return;
  static_assert(cambi_mask::kPad*2+1 == cambi_cuda_dev::kMaskFilterSize);
  rows[y*w+x]=cambi_mask::row_sum(deriv,w,x,y);
}
__global__ void mask_cols_kernel(const uint16_t* rows, int w, int h, unsigned threshold, uint16_t* mask) {
  const int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
  if (x>=w || y>=h) return;
  mask[y*w+x]=static_cast<uint16_t>(cambi_mask::col_sum(rows,w,h,x,y)>threshold);
}

__global__ void decimate_kernel(const uint16_t* src, int src_pitch, uint16_t* dst, int dst_pitch, int out_w,
                                int out_h) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= out_w || y >= out_h) return;
  dst[y * dst_pitch + x] = src[(y << 1) * src_pitch + (x << 1)];
}

__global__ void filter_h_kernel(const uint16_t* src, uint16_t* dst, int w, int h) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  const int i = y*w+x;
  dst[i] = (x == 0 || x == w-1) ? src[i] : cambi_cuda_dev::mode3u(src[i-1],src[i],src[i+1]);
}
__global__ void filter_v_kernel(const uint16_t* src, uint16_t* dst, int w, int h) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h || y == 0 || y == h-1) return;
  const int i = y*w+x;
  dst[i] = cambi_cuda_dev::mode3u(src[i-w],src[i],src[i+w]);
}

__global__ void store_scale_pool_kernel(const float* sorted, int topk, double* scale_out) {
  double sum = 0.0;
  for (int i = threadIdx.x; i < topk; i += blockDim.x) sum += static_cast<double>(sorted[i]);
  __shared__ double sm[256];
  sm[threadIdx.x] = sum;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (threadIdx.x < off) sm[threadIdx.x] += sm[threadIdx.x + off];
    __syncthreads();
  }
  if (threadIdx.x == 0) *scale_out = sm[0] / static_cast<double>(topk);
}

__global__ void combine_scales_kernel(const double* per_scale, int window_size, double cambi_max_val,
                                       double* out, const unsigned* invalid) {
  if (*invalid) { *out = nan(""); return; }
  double score = 0.0;
  for (int s = 0; s < cambi_cuda_dev::kNumScales; ++s)
    score += per_scale[s] * cambi_cuda_dev::kCudaScaleWeights[s];
  const uint16_t odd = static_cast<uint16_t>(2 * (window_size >> 1) + 1);
  const double pixels = static_cast<double>(odd) * static_cast<double>(odd);
  score /= pixels;
  if (score > cambi_max_val) score = cambi_max_val;
  *out = score;
}

dim3 grid2d(int w, int h) {
  return dim3((w + kThreads2d - 1) / kThreads2d, (h + kThreads2d - 1) / kThreads2d, 1);
}

dim3 block2d() { return dim3(kThreads2d, kThreads2d, 1); }

std::size_t estimate_bytes(const VideoFormat& fmt, const CambiNativeParams& p, int tile_rows) {
  const std::size_t pix = static_cast<std::size_t>(fmt.width) * static_cast<std::size_t>(fmt.height);
  const std::size_t w = static_cast<std::size_t>(fmt.width);
  return pix * sizeof(uint16_t) * 8 + pix * sizeof(float) * 2 + w * p.v_band_size * sizeof(uint16_t) * ((fmt.height + tile_rows - 1) / tile_rows) +
         sizeof(double) * (cambi_cuda_dev::kNumScales + 2) + sizeof(unsigned) + (8u << 20);
}

void destroy_ctx(CambiCudaCtx* ctx) {
  if (!ctx) return;
  // Pending work may reference scratch, pinned scalar or decoder input.
  // Drain even during exception/early EOF teardown before freeing memory.
  if (ctx->stream) cudaStreamSynchronize(ctx->stream);
  if (ctx->prep_begin) cudaEventDestroy(ctx->prep_begin);
  if (ctx->prep_end) cudaEventDestroy(ctx->prep_end);
  if (ctx->mask_end) cudaEventDestroy(ctx->mask_end);
  if (ctx->score_end) cudaEventDestroy(ctx->score_end);
  if (ctx->done) cudaEventDestroy(ctx->done);
  if (ctx->h_score) cudaFreeHost(ctx->h_score);
  if (ctx->stream) cudaStreamDestroy(ctx->stream);
  for(int i=0;i<5;++i) {
    if(ctx->scale_begin[i]) cudaEventDestroy(ctx->scale_begin[i]);
    if(ctx->contrast_begin[i]) cudaEventDestroy(ctx->contrast_begin[i]);
    if(ctx->pool_begin[i]) cudaEventDestroy(ctx->pool_begin[i]);
    if(ctx->scale_end[i]) cudaEventDestroy(ctx->scale_end[i]);
  }
  free_dev(ctx->d_src);
  free_dev(ctx->d_luma_a);
  free_dev(ctx->d_luma_b);
  free_dev(ctx->d_mask_full);
  free_dev(ctx->d_mask_a);
  free_dev(ctx->d_deriv);
  free_dev(ctx->d_filter);
  free_dev(ctx->d_c_values);
  free_dev(ctx->d_c_sorted);
  free_dev(ctx->d_hist);
  free_dev(ctx->d_scale_scores);
  free_dev(ctx->d_final_score);
  free_dev(ctx->d_invalid);
  free_dev(ctx->d_radix_state);
  free_dev(ctx->d_radix_counts);
  free_dev(ctx->d_radix_partial);
  if (ctx->d_cub_sort_tmp) {
    cudaFree(ctx->d_cub_sort_tmp);
    ctx->d_cub_sort_tmp = nullptr;
  }
  delete ctx;
}

CambiCudaCtx& require_ctx(const VideoFormat& fmt, CambiEotf eotf) {
  std::lock_guard<std::recursive_mutex> lock(g_mu);
  if (g_ctx && (g_ctx->fmt.width != fmt.width || g_ctx->fmt.height != fmt.height ||
                g_ctx->fmt.bit_depth != fmt.bit_depth || g_ctx->eotf != eotf)) {
    if (g_ctx->pending) throw std::runtime_error("CAMBI geometry change with pending frame");
    destroy_ctx(g_ctx);
    g_ctx = nullptr;
  }
  if (!g_ctx) {
    g_ctx = new CambiCudaCtx{};
    try {
    g_ctx->fmt = fmt;
    g_ctx->eotf = eotf;
    g_ctx->params = build_cambi_native_params(fmt, eotf);
    // Developer A/B only: explicit override of the qualified defaults.
    const char* experiment = pix_getenv("CAMBI_CUDA_EXPERIMENT");
    if (experiment && *experiment) {
      const std::string mode(experiment);
      if (mode != "baseline" && mode != "radix" && mode != "mask" && mode != "both")
        throw std::runtime_error("invalid CAMBI_CUDA_EXPERIMENT");
      g_ctx->radix_pool = (mode == "radix" || mode == "both");
      g_ctx->separable_mask = (mode == "mask" || mode == "both");
    }
    // 32 rows x 128 threads remain the measured HD/SDR UHD layout.
    // For UHD PQ, use the qualified 64-row intermediate geometry when
    // the 32-row layout exceeds the budget. Keep the conservative fallback.
    if (g_ctx->radix_pool && g_ctx->separable_mask) {
      const std::size_t pq_uhd_bytes =
          eotf == CambiEotf::Pq && fmt.width == 3840 && fmt.height == 2160
              ? estimate_bytes(fmt, g_ctx->params, cambi_cuda_geometry::kPqUhdTileRows)
              : std::numeric_limits<std::size_t>::max();
      g_ctx->column_tile_rows = cambi_cuda_geometry::default_tile_rows(
          fmt.width, fmt.height,
          estimate_bytes(fmt, g_ctx->params, cambi_cuda_geometry::kTunedTileRows),
          kCambiByteBudget, pq_uhd_bytes);
    }
    // Internal A/B overrides only; not exposed as public CLI options.
    if (const char* rows = pix_getenv("CAMBI_CUDA_TILE_ROWS")) {
      const std::string v(rows);
      if (v!="32" && v!="48" && v!="64" && v!="96" && v!="128" && v!="192" && v!="256")
        throw std::runtime_error("invalid CAMBI_CUDA_TILE_ROWS");
      g_ctx->column_tile_rows = std::stoi(v);
    }
    if (const char* threads = pix_getenv("CAMBI_CUDA_COLUMN_THREADS")) {
      const std::string v(threads);
      if (v!="64" && v!="128" && v!="256")
        throw std::runtime_error("invalid CAMBI_CUDA_COLUMN_THREADS");
      g_ctx->column_threads = std::stoi(v);
    }
    const std::size_t need = estimate_bytes(fmt, g_ctx->params, g_ctx->column_tile_rows);
    if (need > kCambiByteBudget)
      throw std::runtime_error("cuda_cambi: allocation exceeds 512 MiB CAMBI budget");
    CAMBI_CUDA(cudaStreamCreateWithFlags(&g_ctx->stream, cudaStreamNonBlocking));
    g_ctx->pipeline = cuda_cambi_pipeline_enabled();
    if (g_ctx->pipeline) {
      CAMBI_CUDA(cudaMallocHost(&g_ctx->h_score, sizeof(double)));
      CAMBI_CUDA(cudaEventCreate(&g_ctx->prep_begin));
      CAMBI_CUDA(cudaEventCreate(&g_ctx->prep_end));
      CAMBI_CUDA(cudaEventCreate(&g_ctx->mask_end));
      CAMBI_CUDA(cudaEventCreate(&g_ctx->score_end));
      CAMBI_CUDA(cudaEventCreate(&g_ctx->done));
    }
    const char* profile = pix_getenv("CAMBI_CUDA_PROFILE_PHASES");
    g_ctx->phase_profile = profile && std::strcmp(profile,"1")==0;
    if(g_ctx->phase_profile) for(int i=0;i<5;++i) {
      CAMBI_CUDA(cudaEventCreate(&g_ctx->scale_begin[i]));
      CAMBI_CUDA(cudaEventCreate(&g_ctx->contrast_begin[i]));
      CAMBI_CUDA(cudaEventCreate(&g_ctx->pool_begin[i]));
      CAMBI_CUDA(cudaEventCreate(&g_ctx->scale_end[i]));
    }
    CAMBI_CUDA(cudaMemcpyToSymbol(cambi_cuda_dev::kCudaReciprocalLut, cambi_lut::kReciprocal,
                                  cambi_lut::kSize * sizeof(float)));
    const int w = fmt.width;
    const int h = fmt.height;
    const std::size_t pix = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    if (!g_ctx->pipeline) g_ctx->d_src = alloc<uint16_t>(pix, g_ctx->tracked);
    g_ctx->d_luma_a = alloc<uint16_t>(pix, g_ctx->tracked);
    g_ctx->d_luma_b = alloc<uint16_t>(pix, g_ctx->tracked);
    g_ctx->d_mask_full = alloc<uint16_t>(pix, g_ctx->tracked);
    g_ctx->d_mask_a = alloc<uint16_t>(pix, g_ctx->tracked);
    if (!g_ctx->pipeline) g_ctx->d_deriv = alloc<uint16_t>(pix, g_ctx->tracked);
    g_ctx->d_filter = alloc<uint16_t>(pix, g_ctx->tracked);
    g_ctx->d_c_values = alloc<float>(pix, g_ctx->tracked);
    if (!g_ctx->radix_pool) g_ctx->d_c_sorted = alloc<float>(pix, g_ctx->tracked);
    g_ctx->d_hist = alloc<uint16_t>(static_cast<std::size_t>(w) * g_ctx->params.v_band_size * ((h + g_ctx->column_tile_rows - 1) / g_ctx->column_tile_rows), g_ctx->tracked);
    g_ctx->d_scale_scores = alloc<double>(cambi_cuda_dev::kNumScales, g_ctx->tracked);
    g_ctx->d_final_score = alloc<double>(1, g_ctx->tracked);
    g_ctx->d_invalid = alloc<unsigned>(1, g_ctx->tracked);
    if (g_ctx->radix_pool) {
      g_ctx->d_radix_state = alloc<cambi_radix::State>(1,g_ctx->tracked);
      g_ctx->d_radix_counts = alloc<unsigned>(256,g_ctx->tracked);
      g_ctx->d_radix_partial = alloc<cambi_cuda_radix::Partial>(cambi_cuda_radix::kMaxBlocks,g_ctx->tracked);
    } else {
    size_t sort_tmp = 0;
    CAMBI_CUDA(cub::DeviceRadixSort::SortKeysDescending(nullptr, sort_tmp, g_ctx->d_c_values, g_ctx->d_c_sorted,
                                            static_cast<int>(pix), 0, sizeof(float) * 8, g_ctx->stream));
    g_ctx->cub_sort_tmp_bytes = sort_tmp;
    if (g_ctx->tracked + sort_tmp > kCambiByteBudget) throw std::runtime_error("cuda_cambi: sort exceeds allocation budget");
    CAMBI_CUDA(cudaMalloc(&g_ctx->d_cub_sort_tmp, sort_tmp));
    g_ctx->tracked += sort_tmp;
    }
    } catch (...) { destroy_ctx(g_ctx); g_ctx = nullptr; throw; }
  }
  return *g_ctx;
}

void enqueue_score_from_preprocessed(CambiCudaCtx& ctx, CambiCudaPhases* phases) {
  const int w = ctx.fmt.width;
  const int h = ctx.fmt.height;
  CambiNativeParams params = ctx.params;
  cudaStream_t stream = ctx.stream;

  const auto t_mask0 = std::chrono::steady_clock::now();
  const uint32_t mask_idx = cambi_cuda_dev::mask_index_for(static_cast<unsigned>(w), static_cast<unsigned>(h));
  // At masking time the decimated-mask ping-pong buffer is dead. On this
  // same stream, it can hold the derivative until the full mask is produced.
  uint16_t* deriv = ctx.pipeline ? ctx.d_mask_a : ctx.d_deriv;
  deriv_kernel<<<grid2d(w, h), block2d(), 0, stream>>>(ctx.d_luma_a, w, w, h, deriv);
  if (ctx.separable_mask) {
    mask_rows_kernel<<<grid2d(w,h),block2d(),0,stream>>>(deriv,w,h,ctx.d_filter);
    mask_cols_kernel<<<grid2d(w,h),block2d(),0,stream>>>(ctx.d_filter,w,h,mask_idx,ctx.d_mask_full);
  } else
    spatial_mask_kernel<<<grid2d(w, h), block2d(), 0, stream>>>(deriv, w, h, mask_idx, ctx.d_mask_full);
  if (ctx.pipeline) {
    CAMBI_CUDA(cudaEventRecord(ctx.mask_end,stream));
  } else {
    CAMBI_CUDA(cudaStreamSynchronize(stream));
    if (phases) phases->mask_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_mask0).count();
  }

  uint16_t* luma = ctx.d_luma_a;
  uint16_t* luma_other = ctx.d_luma_b;
  uint16_t* mask = ctx.d_mask_full;
  uint16_t* mask_other = ctx.d_mask_a;
  int sw = w;
  int sh = h;
  const auto t_scale0 = std::chrono::steady_clock::now();

  for (int scale = 0; scale < cambi_cuda_dev::kNumScales; ++scale) {
    if(ctx.phase_profile) CAMBI_CUDA(cudaEventRecord(ctx.scale_begin[scale],stream));
    if (scale > 0) {
      const int ow = (sw + 1) >> 1;
      const int oh = (sh + 1) >> 1;
      decimate_kernel<<<grid2d(ow, oh), block2d(), 0, stream>>>(luma, sw, luma_other, ow, ow, oh);
      decimate_kernel<<<grid2d(ow, oh), block2d(), 0, stream>>>(mask, sw, mask_other, ow, ow, oh);
      uint16_t* tmp = luma;
      luma = luma_other;
      luma_other = tmp;
      tmp = mask;
      mask = mask_other;
      mask_other = tmp;
      sw = ow;
      sh = oh;
    }
    filter_h_kernel<<<grid2d(sw, sh), block2d(), 0, stream>>>(luma, ctx.d_filter, sw, sh);
    filter_v_kernel<<<grid2d(sw, sh), block2d(), 0, stream>>>(ctx.d_filter, luma, sw, sh);
    if(ctx.phase_profile) CAMBI_CUDA(cudaEventRecord(ctx.contrast_begin[scale],stream));
    // Tile changes only the starting row of each independent rolling
    // histogram, not the window, histogram counts, or contrast arithmetic.
    const int ct = ctx.column_threads;
    const int tr = ctx.column_tile_rows;
    const dim3 cg((sw + ct - 1) / ct, (sh + tr - 1) / tr);
    switch (tr) {
      case 32: cambi_cuda_col::column_scores_kernel<32><<<cg,ct,0,stream>>>(luma,sw,mask,ctx.d_c_values,ctx.d_hist,params,sw,sh); break;
      case 48: cambi_cuda_col::column_scores_kernel<48><<<cg,ct,0,stream>>>(luma,sw,mask,ctx.d_c_values,ctx.d_hist,params,sw,sh); break;
      case 64: cambi_cuda_col::column_scores_kernel<64><<<cg,ct,0,stream>>>(luma,sw,mask,ctx.d_c_values,ctx.d_hist,params,sw,sh); break;
      case 96: cambi_cuda_col::column_scores_kernel<96><<<cg,ct,0,stream>>>(luma,sw,mask,ctx.d_c_values,ctx.d_hist,params,sw,sh); break;
      case 128: cambi_cuda_col::column_scores_kernel<128><<<cg,ct,0,stream>>>(luma,sw,mask,ctx.d_c_values,ctx.d_hist,params,sw,sh); break;
      case 192: cambi_cuda_col::column_scores_kernel<192><<<cg,ct,0,stream>>>(luma,sw,mask,ctx.d_c_values,ctx.d_hist,params,sw,sh); break;
      case 256: cambi_cuda_col::column_scores_kernel<256><<<cg,ct,0,stream>>>(luma,sw,mask,ctx.d_c_values,ctx.d_hist,params,sw,sh); break;
      default: throw std::runtime_error("invalid CAMBI column tile");
    }
    const int n_elem = sw * sh;
    int topk = static_cast<int>(params.topk * n_elem);
    topk = topk < 1 ? 1 : (topk > n_elem ? n_elem : topk);
    if(ctx.phase_profile) CAMBI_CUDA(cudaEventRecord(ctx.pool_begin[scale],stream));
    if (ctx.radix_pool) {
      using namespace cambi_cuda_radix;
      const int blocks = std::min(kMaxBlocks,(n_elem+511)/512);
      init<<<1,1,0,stream>>>(ctx.d_radix_state,topk);
      for (int shift=24;shift>=0;shift-=8) {
        CAMBI_CUDA(cudaMemsetAsync(ctx.d_radix_counts,0,256*sizeof(unsigned),stream));
        histogram<<<blocks,kThreads,0,stream>>>(ctx.d_c_values,n_elem,ctx.d_radix_state,
                                                shift,ctx.d_radix_counts);
        choose<<<1,1,0,stream>>>(ctx.d_radix_state,ctx.d_radix_counts,shift);
      }
      reduce_gt<<<blocks,kThreads,0,stream>>>(ctx.d_c_values,n_elem,ctx.d_radix_state,ctx.d_radix_partial);
      finalize<<<1,kThreads,0,stream>>>(ctx.d_radix_partial,blocks,topk,ctx.d_radix_state,
                                       ctx.d_scale_scores+scale);
    } else {
    CAMBI_CUDA(cub::DeviceRadixSort::SortKeysDescending(
        ctx.d_cub_sort_tmp, ctx.cub_sort_tmp_bytes, ctx.d_c_values, ctx.d_c_sorted, n_elem, 0,
        sizeof(float) * 8, stream));
    store_scale_pool_kernel<<<1, 256, 0, stream>>>(ctx.d_c_sorted, topk, ctx.d_scale_scores + scale);
    }
    if(ctx.phase_profile) CAMBI_CUDA(cudaEventRecord(ctx.scale_end[scale],stream));
  }

  combine_scales_kernel<<<1, 1, 0, stream>>>(ctx.d_scale_scores, params.window_size, params.cambi_max_val,
                                              ctx.d_final_score, ctx.d_invalid);
  CAMBI_CUDA(cudaGetLastError());
  if (ctx.pipeline) {
    CAMBI_CUDA(cudaEventRecord(ctx.score_end,stream));
  } else {
    CAMBI_CUDA(cudaStreamSynchronize(stream));
    if (phases) phases->scale_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now()-t_scale0).count();
  }
}

void collect_scale_phase_timings(CambiCudaCtx& ctx, CambiCudaPhases* phases) {
  if(phases && ctx.phase_profile) {
    phases->filter_ms=phases->contrast_ms=phases->pool_ms=0;
    for(int i=0;i<5;++i) {
      float ms;
      CAMBI_CUDA(cudaEventElapsedTime(&ms,ctx.scale_begin[i],ctx.contrast_begin[i]));
      phases->filter_ms+=ms;
      CAMBI_CUDA(cudaEventElapsedTime(&ms,ctx.contrast_begin[i],ctx.pool_begin[i]));
      phases->contrast_ms+=ms;
      CAMBI_CUDA(cudaEventElapsedTime(&ms,ctx.pool_begin[i],ctx.scale_end[i]));
      phases->pool_ms+=ms;
    }
  }
}

double read_baseline_score(CambiCudaCtx& ctx, CambiCudaPhases* phases) {
  auto stream = ctx.stream;
  collect_scale_phase_timings(ctx, phases);
  const auto t_d2h = std::chrono::steady_clock::now();
  double score = 0.0;
  CAMBI_CUDA(cudaMemcpyAsync(&score, ctx.d_final_score, sizeof(double), cudaMemcpyDeviceToHost, stream));
  CAMBI_CUDA(cudaStreamSynchronize(stream));
  if (phases) phases->d2h_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d2h).count();
  return score;
}

void check_plane(const DevicePlane& y_plane, const VideoFormat& fmt) {
  if (!y_plane.ptr || y_plane.width != fmt.width || y_plane.height != fmt.height ||
      y_plane.pitch_samples < fmt.width)
    throw std::runtime_error("cuda_cambi: invalid device plane");
}

void enqueue_preprocess(CambiCudaCtx& ctx, const DevicePlane& y_plane, const VideoFormat& fmt) {
  const int w = fmt.width, h = fmt.height;
  const unsigned max_code = (1u << fmt.bit_depth) - 1u;
  CAMBI_CUDA(cudaMemsetAsync(ctx.d_invalid, 0, sizeof(unsigned), ctx.stream));
  auto* src=static_cast<const uint16_t*>(y_plane.ptr);
  auto* dst=ctx.params.enc_bitdepth < 10 ? ctx.d_luma_b : ctx.d_luma_a;
  if (ctx.pipeline) {
    // Same code-value conversion and rejection; fuse the independent input
    // validation pass to avoid rereading the entire luma plane.
    preprocess_kernel<true><<<grid2d(w,h),block2d(),0,ctx.stream>>>(
        src,y_plane.pitch_samples,dst,w,w,h,fmt.bit_depth,max_code,ctx.d_invalid);
  } else {
    validate_kernel<<<grid2d(w,h),block2d(),0,ctx.stream>>>(
        src,y_plane.pitch_samples,w,h,max_code,ctx.d_invalid);
    preprocess_kernel<false><<<grid2d(w,h),block2d(),0,ctx.stream>>>(
        src,y_plane.pitch_samples,dst,w,w,h,fmt.bit_depth,max_code,ctx.d_invalid);
  }
  if (ctx.params.enc_bitdepth < 10)
    anti_dither_kernel<<<grid2d(w,h),block2d(),0,ctx.stream>>>(ctx.d_luma_b,ctx.d_luma_a,w,w,h);
  CAMBI_CUDA(cudaGetLastError());
}

void export_timings(const CambiCudaPhases& p, CambiCudaTimings* timings) {
  if (!timings) return;
  timings->h2d_ms = 0;
  timings->score_ms = p.preprocess_ms + p.mask_ms + p.scale_ms;
  timings->d2h_ms = p.d2h_ms;
  timings->preprocess_ms = p.preprocess_ms;
  timings->mask_ms = p.mask_ms;
  timings->filter_ms = p.filter_ms;
  timings->contrast_ms = p.contrast_ms;
  timings->pool_ms = p.pool_ms;
}

double event_ms(cudaEvent_t start, cudaEvent_t end) {
  float ms = 0;
  CAMBI_CUDA(cudaEventElapsedTime(&ms,start,end));
  return ms;
}

}  // namespace

bool cuda_cambi_device_ready(std::string* why) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    if (why) *why = "no CUDA device";
    return false;
  }
  return true;
}

bool cuda_cambi_pipeline_enabled() {
  const char* mode = pix_getenv("CAMBI_CUDA_PIPELINE");
  return !mode || !*mode || std::strcmp(mode,"1")==0;
}

void cuda_cambi_prepare(const VideoFormat& fmt, CambiEotf eotf) { (void)require_ctx(fmt, eotf); }

void cuda_cambi_submit_device_luma(const DevicePlane& y, const VideoFormat& fmt,
                                  void* reuse_stream, CambiEotf eotf) {
  check_plane(y,fmt);
  std::lock_guard<std::recursive_mutex> lock(g_mu);
  CambiCudaCtx& ctx = require_ctx(fmt, eotf);
  if (!ctx.pipeline || ctx.pending)
    throw std::runtime_error("CAMBI pipeline unavailable or already has pending frame");
  // All input reads finish at prep_end. Queue the dependency on the
  // producer's reuse stream *before* the caller can enqueue an overwrite.
  ctx.pending = true;
  CAMBI_CUDA(cudaEventRecord(ctx.prep_begin,ctx.stream));
  enqueue_preprocess(ctx,y,fmt);
  CAMBI_CUDA(cudaEventRecord(ctx.prep_end,ctx.stream));
  if (reuse_stream) {
    CAMBI_CUDA(cudaStreamWaitEvent(static_cast<cudaStream_t>(reuse_stream),ctx.prep_end,0));
  }
  enqueue_score_from_preprocessed(ctx,nullptr);
  CAMBI_CUDA(cudaMemcpyAsync(ctx.h_score,ctx.d_final_score,sizeof(double),cudaMemcpyDeviceToHost,ctx.stream));
  CAMBI_CUDA(cudaEventRecord(ctx.done,ctx.stream));
}

double cuda_cambi_collect(CambiCudaTimings* timings) {
  std::lock_guard<std::recursive_mutex> lock(g_mu);
  if (!g_ctx || !g_ctx->pending) throw std::runtime_error("CAMBI pipeline has no pending frame");
  auto& ctx = *g_ctx;
  CAMBI_CUDA(cudaEventSynchronize(ctx.done));
  const double score = *ctx.h_score;
  ctx.pending = false;
  if (!std::isfinite(score)) throw std::runtime_error("cuda_cambi: invalid input");
  auto& p = ctx.last_phases;
  p.preprocess_ms = event_ms(ctx.prep_begin,ctx.prep_end);
  p.mask_ms = event_ms(ctx.prep_end,ctx.mask_end);
  p.scale_ms = event_ms(ctx.mask_end,ctx.score_end);
  p.d2h_ms = event_ms(ctx.score_end,ctx.done);
  collect_scale_phase_timings(ctx,&p);
  export_timings(p,timings);
  return score;
}

void cuda_cambi_release() {
  std::lock_guard<std::recursive_mutex> lock(g_mu);
  destroy_ctx(g_ctx);
  g_ctx = nullptr;
}

double cuda_cambi_score_host_luma(const uint16_t* y, int pitch_samples, const VideoFormat& fmt,
                                  CambiCudaTimings* timings, CambiEotf eotf) {
  std::lock_guard<std::recursive_mutex> lock(g_mu);
  CambiCudaCtx& ctx = require_ctx(fmt, eotf);
  const int w = fmt.width;
  const int h = fmt.height;
  if (!y || pitch_samples < w) throw std::runtime_error("cuda_cambi: invalid host plane");
  if (ctx.pending) throw std::runtime_error("CAMBI host upload while frame pending");
  if (!ctx.d_src) {
    const size_t count = static_cast<size_t>(w)*h;
    if (ctx.tracked + count*sizeof(uint16_t) > kCambiByteBudget)
      throw std::runtime_error("CAMBI upload exceeds allocation budget");
    ctx.d_src = alloc<uint16_t>(count,ctx.tracked);
  }
  const auto t0 = std::chrono::steady_clock::now();
  CAMBI_CUDA(cudaMemcpy2DAsync(ctx.d_src, w*sizeof(uint16_t), y, pitch_samples*sizeof(uint16_t),
                       w*sizeof(uint16_t), h, cudaMemcpyHostToDevice, ctx.stream));
  CAMBI_CUDA(cudaStreamSynchronize(ctx.stream));
  const double h2d = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-t0).count();
  DevicePlane plane{};
  plane.ptr = ctx.d_src;
  plane.pitch_samples = w;
  plane.width = w;
  plane.height = h;
  const double score = cuda_cambi_score_device_luma(plane, fmt, timings, eotf);
  if (timings) timings->h2d_ms = h2d;
  return score;
}

double cuda_cambi_score_device_luma(const DevicePlane& y_plane, const VideoFormat& fmt,
                                    CambiCudaTimings* timings, CambiEotf eotf) {
  check_plane(y_plane,fmt);
  std::lock_guard<std::recursive_mutex> lock(g_mu);
  CambiCudaCtx& ctx = require_ctx(fmt, eotf);
  if (ctx.pipeline) {
    cuda_cambi_submit_device_luma(y_plane,fmt,nullptr,eotf);
    return cuda_cambi_collect(timings);
  }
  const auto t1 = std::chrono::steady_clock::now();
  enqueue_preprocess(ctx,y_plane,fmt);
  CAMBI_CUDA(cudaStreamSynchronize(ctx.stream));
  ctx.last_phases.preprocess_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-t1).count();
  enqueue_score_from_preprocessed(ctx,&ctx.last_phases);
  const double score = read_baseline_score(ctx,&ctx.last_phases);
  export_timings(ctx.last_phases,timings);
  if (!std::isfinite(score)) throw std::runtime_error("cuda_cambi: invalid input");
  return score;
}

std::size_t cuda_cambi_tracked_bytes() {
  std::lock_guard<std::recursive_mutex> lock(g_mu);
  return g_ctx ? g_ctx->tracked : 0;
}

void* cuda_cambi_stream_handle() {
  std::lock_guard<std::recursive_mutex> lock(g_mu);
  return g_ctx ? static_cast<void*>(g_ctx->stream) : nullptr;
}

}  // namespace pixvqa