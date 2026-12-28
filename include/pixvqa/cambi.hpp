#pragma once

#include "pixvqa/types.hpp"

#include <string>
#include <vector>

namespace pixvqa {

struct DevicePlane;
class YuvReader;

// libvmaf collector key for upstream default no-reference CAMBI (BT.1886 EOTF).
inline constexpr const char* kCambiFeatureScoreName = "Cambi_feature_cambi_score";

inline constexpr int kCambiWindowFramesMin = 1;
inline constexpr int kCambiWindowFramesMax = 3000;

struct CambiFrame {
  double score = 0.0;
  bool valid = false;
};

struct CambiSummary {
  double mean = 0.0;
  double harmonic_mean = 0.0;
  double min = 0.0;
  double max = 0.0;
  int frames = 0;
};

struct CambiMeta {
  std::string libvmaf_version;
  std::string backend = "cpu";
  std::string libvmaf_commit;
  std::string zimg_version;
  std::string feature = "cambi";
  std::string eotf = "bt1886";
};

struct CambiProfileTimings {
  double decode_sec = 0.0;
  double staging_sec = 0.0;
  double feature_sec = 0.0; // synchronous score, CPU async submit/backpressure, or GPU events
  double drain_sec = 0.0;
  double reset_sec = 0.0;
  bool synchronous = false;
  bool device_overlap = false;
  double readout_sec = 0.0;
  double report_sec = 0.0;
  int frames = 0;
};

enum class CambiMode {
  // Batch scoring; retain all frame scores until finish().
  Deferred,
  // Score each push immediately; do not grow internal frame storage.
  Streaming,
};

class CambiMeter {
 public:
  CambiMeter();
  ~CambiMeter();

  CambiMeter(const CambiMeter&) = delete;
  CambiMeter& operator=(const CambiMeter&) = delete;

  // Deferred mode clamps n_threads to at least 1. Streaming forces synchronous
  // libvmaf execution (n_threads=0) for immediate readout.
  void start(const VideoFormat& fmt, int n_threads, CambiMode mode = CambiMode::Deferred, bool gpu = false,
             CambiEotf eotf = CambiEotf::Bt1886);
  void push(const Frame& distorted);
  // Deferred CPU raw path: read directly into a worker-owned
  // libvmaf picture, avoiding the intermediate Frame and copy.
  bool push_raw(YuvReader& reader);
  void finish();
#ifdef PIXVQA_HAS_CUDA
  double push_device(const DevicePlane& y);
  // Deferred file-only overlap: collect previous frame, submit this frame.
  // reuse_stream must be the decoder conversion stream that overwrites y.
  void push_device_async(const DevicePlane& y, void* reuse_stream);
#endif

  // Streaming helpers (require CambiMode::Streaming).
  double push_score(const Frame& distorted);
  bool pool_submitted(CambiSummary& out) const;
  void restart_context();

  const CambiMeta& meta() const { return meta_; }
  const std::vector<CambiFrame>& frames() const { return frames_; }
  CambiSummary summary() const;
  bool finished() const { return finished_; }
  int submitted() const { return submitted_; }
  CambiMode mode() const { return mode_; }
  CambiProfileTimings* mutable_profile() { return profile_; }
  void set_profile(CambiProfileTimings* profile) { profile_ = profile; }

 private:
  void ensure_started() const;
#ifdef PIXVQA_HAS_CUDA
  void drain_device();
  double record_device_score(double score, double score_ms, double d2h_ms);
#endif
  void destroy();
  void init_context();
  void alloc_picture(void* pic_out);
  void fill_picture(const Frame& src, void* pic_out);
  void submit_frame(const Frame& distorted, unsigned index);
  // Takes ownership of a populated VmafPicture, including on exception.
  void submit_picture(void* dist_picture, unsigned index, double staging_sec);
  double read_score_at(unsigned index) const;
  bool pool_range(unsigned lo, unsigned hi, CambiSummary& out) const;

  VideoFormat fmt_{};
  CambiMeta meta_{};
  CambiMode mode_ = CambiMode::Deferred;
  int threads_ = 1;
  int submitted_ = 0;
  bool gpu_ = false;
  CambiEotf eotf_ = CambiEotf::Bt1886;
  const char* feature_key() const { return eotf_ == CambiEotf::Pq ? "cambi_ceot_pq" : kCambiFeatureScoreName; }
  bool pending_device_ = false;
  bool started_ = false;
  bool finished_ = false;
  double pooled_mean_ = 0.0;
  double pooled_harmonic_ = 0.0;
  double pooled_min_ = 0.0;
  double pooled_max_ = 0.0;
  std::vector<CambiFrame> frames_;
  void* vmaf_ = nullptr;
  void* placeholder_ = nullptr;  // owned monochrome picture, outlives libvmaf workers
  mutable CambiProfileTimings* profile_ = nullptr;
};

inline bool cambi_profile_enabled() {
  const char* env = pix_getenv("CAMBI_PROFILE");
  return env && env[0] == '1' && env[1] == '\0';
}

}  // namespace pixvqa