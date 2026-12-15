#include "pixvqa/cambi.hpp"
#include "pixvqa/yuv_io.hpp"
#ifdef PIXVQA_HAS_CUDA
#include "pixvqa/cuda_cambi.hpp"
#endif
#include <algorithm>

#ifndef PIXVQA_HAS_VMAF
#error "src/cambi.cpp requires -DPIXVQA_HAS_VMAF=1 and a linked libvmaf"
#endif

#include <libvmaf/libvmaf.h>
#include <libvmaf/picture.h>
#include <libvmaf/version.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace pixvqa {
namespace {

void check_err(int err, const char* what) {
  if (err) {
    throw std::runtime_error(std::string("libvmaf ") + what + " failed (" +
                             std::to_string(err) + ")");
  }
}

void copy_plane_u16(const PlaneBuffer& src, uint16_t* dst, ptrdiff_t stride_bytes, int w, int h) {
  const int stride_samples =
      static_cast<int>(stride_bytes / static_cast<ptrdiff_t>(sizeof(uint16_t)));
  for (int y = 0; y < h; ++y) {
    std::memcpy(dst + static_cast<size_t>(y) * stride_samples,
                src.ptr() + static_cast<size_t>(y) * src.stride,
                static_cast<size_t>(w) * sizeof(uint16_t));
  }
}

void copy_plane_u8_from_u16(const PlaneBuffer& src, uint8_t* dst, ptrdiff_t stride_bytes, int w,
                            int h) {
  for (int y = 0; y < h; ++y) {
    const uint16_t* row = src.ptr() + static_cast<size_t>(y) * src.stride;
    uint8_t* out = dst + static_cast<size_t>(y) * stride_bytes;
    for (int x = 0; x < w; ++x) out[x] = static_cast<uint8_t>(row[x] & 0xff);
  }
}

#define PIXVQA_STR_IMPL(x) #x
#define PIXVQA_STR(x) PIXVQA_STR_IMPL(x)

}  // namespace

bool cambi_profile_enabled() {
  const char* env = pix_getenv("CAMBI_PROFILE");
  return env && env[0] == '1' && env[1] == '\0';
}

CambiMeter::CambiMeter() = default;

CambiMeter::~CambiMeter() { destroy(); }

void CambiMeter::destroy() {
#ifdef PIXVQA_HAS_CUDA
  if (gpu_) cuda_cambi_release();
#endif
  gpu_ = false;
  pending_device_ = false;
  if (vmaf_) {
    vmaf_close(static_cast<VmafContext*>(vmaf_));
    vmaf_ = nullptr;
  }
  // libvmaf can retain reference handles (including on worker threads).
  // Close it before releasing the shared, read-only placeholder allocation.
  if (placeholder_) {
    auto* placeholder = static_cast<VmafPicture*>(placeholder_);
    vmaf_picture_unref(placeholder);
    delete placeholder;
    placeholder_ = nullptr;
  }
  started_ = false;
  finished_ = false;
  submitted_ = 0;
  pooled_mean_ = 0.0;
  pooled_harmonic_ = 0.0;
  pooled_min_ = 0.0;
  pooled_max_ = 0.0;
  frames_.clear();
  meta_ = CambiMeta{};
}

void CambiMeter::ensure_started() const {
  if (!started_) throw std::runtime_error("CambiMeter::start was not called");
}

void CambiMeter::init_context() {
  VmafConfiguration cfg{};
  cfg.log_level = VMAF_LOG_LEVEL_ERROR;
  cfg.n_threads = static_cast<unsigned>(threads_);
  cfg.n_subsample = 0;
  cfg.cpumask = 0;
  cfg.gpumask = 0;

  VmafContext* vmaf = nullptr;
  check_err(vmaf_init(&vmaf, cfg), "vmaf_init");
  vmaf_ = vmaf;
  VmafFeatureDictionary* opts = nullptr;
  if (eotf_ == CambiEotf::Pq) {
    const int err = vmaf_feature_dictionary_set(&opts, "cambi_eotf", "pq");
    if (err) { vmaf_feature_dictionary_free(&opts); check_err(err, "CAMBI PQ options"); }
  }
  // The pinned implementation copies and consumes opts before registering
  // the extractor. A later registration failure still consumes it; freeing
  // it here would double-free. The upstream API cannot distinguish an early
  // dictionary-copy allocation failure from later errors.
  check_err(vmaf_use_feature(vmaf, "cambi", opts), "vmaf_use_feature cambi");
  // CAMBI is the only registered feature in this context and full_ref is off.
  // libvmaf nevertheless requires a same-format reference picture. Reuse
  // one valid monochrome allocation for these never-read placeholder pixels.
  auto* placeholder = new VmafPicture{};
  try { alloc_picture(placeholder); }
  catch (...) { delete placeholder; throw; }
  placeholder_ = placeholder;
}

void CambiMeter::start(const VideoFormat& fmt, int n_threads, CambiMode mode, bool gpu, CambiEotf eotf) {
  destroy();
  eotf_ = eotf;
  if (eotf_ == CambiEotf::Pq && fmt.bit_depth != 10)
    throw std::runtime_error("CAMBI PQ requires 10-bit native luma");
  if (fmt.bit_depth != 8 && fmt.bit_depth != 10) {
    throw std::runtime_error("CAMBI accepts only 8-bit or 10-bit planar YUV");
  }
  if (fmt.width < 216 || fmt.height < 216) {
    throw std::runtime_error("CAMBI requires at least 216x216 luma in PixVQA");
  }

  meta_.libvmaf_version = vmaf_version();
  meta_.backend = "cpu";
  meta_.feature = "cambi";
  meta_.eotf = eotf_ == CambiEotf::Pq ? "pq" : "bt1886";
#ifdef PIXVQA_LIBVMAF_COMMIT
  meta_.libvmaf_commit = PIXVQA_STR(PIXVQA_LIBVMAF_COMMIT);
#else
  meta_.libvmaf_commit = "unrecorded";
#endif
#ifdef PIXVQA_ZIMG_VERSION
  meta_.zimg_version = PIXVQA_STR(PIXVQA_ZIMG_VERSION);
#else
  meta_.zimg_version = "unrecorded";
#endif

  fmt_ = fmt;
  mode_ = mode;
  if (mode == CambiMode::Streaming) {
    threads_ = 0; // immediate readout requires synchronous extraction
  } else {
    threads_ = n_threads < 1 ? 1 : n_threads;
  }

  if (profile_) profile_->synchronous = gpu || (mode_ == CambiMode::Streaming);
  if (gpu) {
#ifdef PIXVQA_HAS_CUDA
    cuda_cambi_prepare(fmt_, eotf_);
    gpu_ = true;
    meta_.backend = "cuda-native";
#else
    throw std::runtime_error("CAMBI CUDA backend unavailable");
#endif
  } else init_context();

  started_ = true;
  finished_ = false;
  submitted_ = 0;
  frames_.clear();
}

void CambiMeter::restart_context() {
  ensure_started();
  if (mode_ != CambiMode::Streaming) {
    throw std::runtime_error("CambiMeter::restart_context requires streaming mode");
  }
  if (gpu_) { frames_.clear(); submitted_ = 0; finished_ = false; return; }
  const VideoFormat fmt = fmt_;
  start(fmt, 0, CambiMode::Streaming, false, eotf_);
}

void CambiMeter::alloc_picture(void* pic_out) {
  auto* pic = static_cast<VmafPicture*>(pic_out);
  const enum VmafPixelFormat pix_fmt = VMAF_PIX_FMT_YUV400P;
  const unsigned bpc = static_cast<unsigned>(fmt_.bit_depth);
  check_err(vmaf_picture_alloc(pic, pix_fmt, bpc, static_cast<unsigned>(fmt_.width),
                               static_cast<unsigned>(fmt_.height)),
            "vmaf_picture_alloc");
  pic->color = {};
}

void CambiMeter::fill_picture(const Frame& src, void* pic_out) {
  auto* pic = static_cast<VmafPicture*>(pic_out);
  if (src.y.width != fmt_.width || src.y.height != fmt_.height || src.y.stride < fmt_.width)
    throw std::runtime_error("CAMBI luma geometry mismatch");
  alloc_picture(pic_out);
  // The pinned extractor only consumes luma. Preserve the owned, aligned
  // allocation for asynchronous worker lifetime; no chroma staging.
  if (fmt_.bit_depth > 8)
    copy_plane_u16(src.y, static_cast<uint16_t*>(pic->data[0]), pic->stride[0], src.y.width, src.y.height);
  else
    copy_plane_u8_from_u16(src.y, static_cast<uint8_t*>(pic->data[0]), pic->stride[0], src.y.width, src.y.height);
}

void CambiMeter::submit_frame(const Frame& distorted, unsigned index) {
#ifdef PIXVQA_HAS_CUDA
  if (gpu_) {
    CambiCudaTimings t{};
    const double score = cuda_cambi_score_host_luma(distorted.y.ptr(), distorted.y.stride, fmt_, &t, eotf_);
    frames_.push_back({score,true});
    if (profile_) {
      profile_->staging_sec += t.h2d_ms / 1000.0;
      profile_->feature_sec += t.score_ms / 1000.0;
      profile_->readout_sec += t.d2h_ms / 1000.0;
      ++profile_->frames;
    }
    return;
  }
#endif
  VmafPicture dist{};
  const auto t_stage0 = std::chrono::steady_clock::now();
  fill_picture(distorted, &dist);
  const double staging = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - t_stage0).count();
  submit_picture(&dist, index, staging);
}

bool CambiMeter::push_raw(YuvReader& reader) {
  ensure_started();
  if (gpu_ || mode_ != CambiMode::Deferred || finished_ || pending_device_)
    throw std::runtime_error("CAMBI direct raw requires active deferred CPU meter");
  VmafPicture dist{};
  const auto t_alloc = std::chrono::steady_clock::now();
  alloc_picture(&dist);
  const auto t_read = std::chrono::steady_clock::now();
  bool ok = false;
  try {
    ok = reader.read_luma(dist.data[0], static_cast<size_t>(dist.stride[0]));
  } catch (...) {
    vmaf_picture_unref(&dist);
    throw;
  }
  if (!ok) {
    vmaf_picture_unref(&dist);
    return false;
  }
  if (profile_) profile_->decode_sec += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - t_read).count();
  submit_picture(&dist, static_cast<unsigned>(submitted_),
                 std::chrono::duration<double>(t_read - t_alloc).count());
  ++submitted_;
  return true;
}

void CambiMeter::submit_picture(void* dist_picture, unsigned index, double staging_sec) {
  auto& dist = *static_cast<VmafPicture*>(dist_picture);
  VmafPicture ref{};
  const auto t_stage0 = std::chrono::steady_clock::now();
  try {
    const auto* placeholder = static_cast<const VmafPicture*>(placeholder_);
    VmafPictureWrapped wrap{};
    wrap.pix_fmt = VMAF_PIX_FMT_YUV400P;
    wrap.bpc = placeholder->bpc;
    wrap.w = placeholder->w[0]; wrap.h = placeholder->h[0];
    wrap.data[0] = placeholder->data[0]; wrap.stride[0] = placeholder->stride[0];
    // Default wrap callback does not free borrowed pixels; the meter retains
    // the owning picture until vmaf_close has joined all workers.
    check_err(vmaf_picture_wrap(&ref, wrap), "vmaf_picture_wrap CAMBI placeholder");
  } catch (...) {
    if (ref.ref) vmaf_picture_unref(&ref);
    vmaf_picture_unref(&dist);
    throw;
  }
  const auto t_stage1 = std::chrono::steady_clock::now();

  const int err = vmaf_read_pictures(static_cast<VmafContext*>(vmaf_), &ref, &dist, index);
  if (err) {
    if (ref.ref) vmaf_picture_unref(&ref);
    if (dist.ref) vmaf_picture_unref(&dist);
    check_err(err, "vmaf_read_pictures");
  }
  const auto t_stage2 = std::chrono::steady_clock::now();

  if (profile_) {
    profile_->staging_sec +=
        staging_sec + std::chrono::duration<double>(t_stage1 - t_stage0).count();
    profile_->feature_sec +=
        std::chrono::duration<double>(t_stage2 - t_stage1).count();
    profile_->frames += 1;
  }
}

double CambiMeter::read_score_at(unsigned index) const {
  if (gpu_) return frames_.at(index).score;
  auto* vmaf = static_cast<VmafContext*>(vmaf_);
  double score = 0.0;
  const auto t0 = std::chrono::steady_clock::now();
  check_err(vmaf_feature_score_at_index(vmaf, feature_key(), &score, index),
            "feature cambi");
  if (profile_) {
    profile_->readout_sec +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  if (!std::isfinite(score) || score < 0.0) {
    throw std::runtime_error("libvmaf returned an invalid CAMBI score");
  }
  return score;
}

bool CambiMeter::pool_range(unsigned lo, unsigned hi, CambiSummary& out) const {
  if (!started_ || submitted_ <= 0 || lo > hi) return false;
  if (gpu_) {
    double total = 0.0, reciprocal = 0.0;
    out.min = out.max = frames_.at(lo).score;
    for (unsigned i = lo; i <= hi; ++i) {
      const double score = frames_.at(i).score;
      total += score; reciprocal += 1.0 / (score + 1.0);
      out.min = std::min(out.min,score); out.max = std::max(out.max,score);
    }
    out.frames = static_cast<int>(hi-lo+1);
    out.mean = total/out.frames; out.harmonic_mean = out.frames/reciprocal-1.0;
    return true;
  }
  auto* vmaf = static_cast<VmafContext*>(vmaf_);
  const auto t_pool = std::chrono::steady_clock::now();
  check_err(vmaf_feature_score_pooled(vmaf, feature_key(), VMAF_POOL_METHOD_MEAN,
                                      &out.mean, lo, hi),
            "vmaf_feature_score_pooled mean");
  check_err(vmaf_feature_score_pooled(vmaf, feature_key(), VMAF_POOL_METHOD_HARMONIC_MEAN,
                                      &out.harmonic_mean, lo, hi),
            "vmaf_feature_score_pooled harmonic_mean");
  check_err(vmaf_feature_score_pooled(vmaf, feature_key(), VMAF_POOL_METHOD_MIN,
                                      &out.min, lo, hi),
            "vmaf_feature_score_pooled min");
  check_err(vmaf_feature_score_pooled(vmaf, feature_key(), VMAF_POOL_METHOD_MAX,
                                      &out.max, lo, hi),
            "vmaf_feature_score_pooled max");
  if (profile_) profile_->readout_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pool).count();
  out.frames = static_cast<int>(hi - lo + 1);
  return std::isfinite(out.mean) && std::isfinite(out.harmonic_mean) && std::isfinite(out.min) &&
         std::isfinite(out.max);
}

void CambiMeter::push(const Frame& distorted) {
  ensure_started();
  if (mode_ != CambiMode::Deferred) {
    throw std::runtime_error("CambiMeter::push requires deferred mode");
  }
  if (finished_ || pending_device_) throw std::runtime_error("CambiMeter::push after finish or with pending device frame");

  const unsigned index = static_cast<unsigned>(submitted_);
  submit_frame(distorted, index);
  ++submitted_;
}

double CambiMeter::push_score(const Frame& distorted) {
  ensure_started();
  if (mode_ != CambiMode::Streaming) {
    throw std::runtime_error("CambiMeter::push_score requires streaming mode");
  }
  if (finished_) throw std::runtime_error("CambiMeter::push_score after finish");

  const unsigned index = static_cast<unsigned>(submitted_);
  submit_frame(distorted, index);
  ++submitted_;
  return read_score_at(index);
}

#ifdef PIXVQA_HAS_CUDA
double CambiMeter::push_device(const DevicePlane& y) {
  ensure_started();
  if (pending_device_) throw std::runtime_error("CAMBI synchronous push with pending frame");
  if (!gpu_ || finished_) throw std::runtime_error("CAMBI device input requires active CUDA meter");
  CambiCudaTimings t{};
  const double score = cuda_cambi_score_device_luma(y,fmt_,&t,eotf_);
  return record_device_score(score,t.score_ms,t.d2h_ms);
}

double CambiMeter::record_device_score(double score, double score_ms, double d2h_ms) {
  frames_.push_back({score,true}); ++submitted_;
  if (profile_) {
    profile_->feature_sec += score_ms/1000.0;
    profile_->readout_sec += d2h_ms/1000.0;
    ++profile_->frames;
  }
  return score;
}

void CambiMeter::drain_device() {
  if (!pending_device_) return;
  CambiCudaTimings t{};
  const double score = cuda_cambi_collect(&t);
  pending_device_ = false;
  record_device_score(score,t.score_ms,t.d2h_ms);
}

void CambiMeter::push_device_async(const DevicePlane& y, void* reuse_stream) {
  ensure_started();
  if (!gpu_ || finished_ || mode_ != CambiMode::Deferred || !reuse_stream)
    throw std::runtime_error("CAMBI async device input requires active deferred CUDA meter and reuse stream");
  drain_device();
  cuda_cambi_submit_device_luma(y,fmt_,reuse_stream,eotf_);
  pending_device_ = true;
}
#endif

bool CambiMeter::pool_submitted(CambiSummary& out) const {
  ensure_started();
  if (pending_device_) throw std::runtime_error("CAMBI pooling with pending frame");
  if (submitted_ <= 0) return false;
  const unsigned hi = static_cast<unsigned>(submitted_ - 1);
  return pool_range(0, hi, out);
}

void CambiMeter::finish() {
  ensure_started();
  if (finished_) return;
#ifdef PIXVQA_HAS_CUDA
  if (gpu_) drain_device();
#endif
  if (submitted_ <= 0) throw std::runtime_error("CambiMeter::finish with no frames");

  if (gpu_) {
    CambiSummary out{};
    if (!pool_submitted(out)) throw std::runtime_error("CAMBI CUDA pooling failed");
    pooled_mean_ = out.mean; pooled_harmonic_ = out.harmonic_mean;
    pooled_min_ = out.min; pooled_max_ = out.max;
    finished_ = true;
    return;
  }
  const auto t_drain = std::chrono::steady_clock::now();
  check_err(vmaf_read_pictures(static_cast<VmafContext*>(vmaf_), nullptr, nullptr, 0),
            "vmaf_read_pictures flush");
  if (profile_) profile_->drain_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_drain).count();

  auto* vmaf = static_cast<VmafContext*>(vmaf_);
  frames_.assign(static_cast<size_t>(submitted_), CambiFrame{});

  for (int i = 0; i < submitted_; ++i) {
    CambiFrame& fr = frames_[static_cast<size_t>(i)];
    const unsigned idx = static_cast<unsigned>(i);
    fr.score = read_score_at(idx);
    fr.valid = true;
  }

  const unsigned lo = 0;
  const unsigned hi = static_cast<unsigned>(submitted_ - 1);
  check_err(vmaf_feature_score_pooled(vmaf, feature_key(), VMAF_POOL_METHOD_MEAN,
                                      &pooled_mean_, lo, hi),
            "vmaf_feature_score_pooled mean");
  check_err(vmaf_feature_score_pooled(vmaf, feature_key(), VMAF_POOL_METHOD_HARMONIC_MEAN,
                                      &pooled_harmonic_, lo, hi),
            "vmaf_feature_score_pooled harmonic_mean");
  check_err(vmaf_feature_score_pooled(vmaf, feature_key(), VMAF_POOL_METHOD_MIN,
                                      &pooled_min_, lo, hi),
            "vmaf_feature_score_pooled min");
  check_err(vmaf_feature_score_pooled(vmaf, feature_key(), VMAF_POOL_METHOD_MAX,
                                      &pooled_max_, lo, hi),
            "vmaf_feature_score_pooled max");
  if (!std::isfinite(pooled_mean_) || !std::isfinite(pooled_harmonic_) ||
      !std::isfinite(pooled_min_) || !std::isfinite(pooled_max_)) {
    throw std::runtime_error("libvmaf returned an invalid pooled CAMBI score");
  }
  finished_ = true;
}

CambiSummary CambiMeter::summary() const {
  ensure_started();
  if (!finished_) throw std::runtime_error("CambiMeter::summary before finish");
  CambiSummary out;
  out.frames = submitted_;
  out.mean = pooled_mean_;
  out.harmonic_mean = pooled_harmonic_;
  out.min = pooled_min_;
  out.max = pooled_max_;
  return out;
}

}  // namespace pixvqa