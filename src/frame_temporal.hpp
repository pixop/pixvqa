#pragma once

#include "frame_metrics.hpp"
#include "frame_model.hpp"
#include "pixvqa/cpu_dispatch.hpp"
#include "frame_contract.hpp"
#include "pixvqa/xpsnr.hpp"
#include "vmaf_auto.hpp"

#include <cmath>
#include <cstdio>

namespace pixvqa {

// One instance per accepted temporal metric, destroyed on END or CANCEL.
// Keep only scores across pictures, apart from the meters' reference history.
// No trace is publishable until the whole cadence has been checked.
class FrameTemporal {
 public:
  std::string start(const std::string& name, const fipc::Record& begin, int width, int height,
                    int depth, bool hdr, int requested_threads) {
    const int num = static_cast<int>(begin.integer("fps-num", INT32_MAX));
    const int den = static_cast<int>(begin.integer("fps-den", INT32_MAX));
    if (!num) return "unknown-cadence";
    const int threads = requested_threads ? requested_threads : std::min(logical_processors(), 4);
    is_vmaf_ = name == "vmaf";
    const auto fmt = temporal_format(width, height, depth, input());
    try {
      if (!is_vmaf_) {
        const int rate = xpsnr_integer_rate(num, den);
        if (!rate) return "xpsnr-needs-at-least-one-fps";
        if (!xpsnr_geometry_supported(width, height)) return "xpsnr-needs-even-high-resolution";
        xpsnr_.start(fmt, rate, threads);
        return {};
      }
      if (!vmaf_geometry(width, height)) return "vmaf-needs-1080p-or-2160p";
#ifdef PIXVQA_HAS_VMAF
      const auto model = resolve_auto_vmaf_model(hdr, width, height, num, den, begin.get("opt-vmaf-distance"));
      if (!model.error.empty()) return model.error;
      const std::string color = hdr ? vmaf_hdr_color : "";
      vmaf_.start(fmt, model.path, threads, color, color);
      const auto& m = vmaf_.meta();
      if (m.model_id != model.id) return "invalid-vmaf-model";
      metadata = {{"id", begin.get("id")}, {"metric", name}, {"device", "cpu"},
                  {"text-id", m.model_id}, {"hash-sha256", m.model_sha256},
                  {"text-libvmaf", m.libvmaf_version}, {"text-commit", m.libvmaf_commit}, {"text-zimg", m.zimg_version},
                  {"uint-fps-num", std::to_string(num)}, {"uint-fps-den", std::to_string(den)},
                  {"uint-depth", std::to_string(fmt.bit_depth)}, {"text-chroma", "420"},
                  {"text-color-ref", m.color_ref}, {"text-color-dist", m.color_dist},
                  {"bool-hlg-to-pq-ref", begin.get("left-trc") == "hlg" ? "yes" : "no"},
                  {"bool-hlg-to-pq-dist", begin.get("right-trc") == "hlg" ? "yes" : "no"}};
      return {};
#else
      (void)hdr;
      return "libvmaf-unavailable";
#endif
    } catch (const std::exception& e) {
      std::fprintf(stderr, "pixvqa: %s: %s\n", name.c_str(), e.what());
      return "meter-initialization-failed";
    }
  }

  std::string start_cvvdp(FrameCvvdp& model, const fipc::Record& begin, FrameDevice device,
                          const std::string& display, int depth, int threads) {
    auto info = model.start(begin, device, display, depth, threads);
    if (info.op == "ERROR") return info.get("reason");
    cvvdp_ = &model;
    model_info = std::move(info);
    return {};
  }

  void push(const FrameMetrics& frames) {
    if (!error.empty()) return;
    try {
      if (cvvdp_) {
        const auto reply = cvvdp_->append(frames.cvvdp_pair());
        if (reply.op == "ERROR") error = reply.get("reason");
        return;
      }
      const auto& ref = frames.reference(input());
      const auto& dist = frames.test(input());
      if (!is_vmaf_) scores_.push_back(xpsnr_.push(ref, dist).avg);
#ifdef PIXVQA_HAS_VMAF
      else vmaf_.push(ref, dist);
#endif
    } catch (const std::exception& e) {
      fail(e);
    }
  }

  void finish(size_t count, const std::string& cadence) {
    if (!cadence.empty()) error = cadence;
    if (!error.empty()) return;
    try {
      if (cvvdp_) {
        std::vector<float> trace(count);
        const auto result = cvvdp_->finish(trace);
        if (result.op == "ERROR") {
          error = result.get("reason");
          return;
        }
        scores_.assign(trace.begin(), trace.end());
        std::istringstream input(result.get("value"));
        input.imbue(std::locale::classic());
        input >> pooled;
        fipc::require(input && input.eof(), "invalid ColorVideoVDP JOD");
        if (count == 1 && pooled != scores_.front()) error = "pool-mismatch";
      } else if (!is_vmaf_) {
        const auto result = xpsnr_.summary();
        pooled = result.score.avg;
        if (scores_.size() != count || result.frames != static_cast<int>(count)) error = "incomplete-sequence";
      }
#ifdef PIXVQA_HAS_VMAF
      else {
        vmaf_.finish();  // Flush motion features even on a single-picture estimate.
        pooled = vmaf_.summary().mean;
        if (vmaf_.frames().size() != count) error = "incomplete-sequence";
      }
#endif
      if (!valid(pooled)) error = "invalid-pooled-score";
      for (size_t i = 0; i < count && error.empty(); ++i)
        if (!valid(score(i))) error = "invalid-frame-score";
    } catch (const std::exception& e) {
      fail(e);
    }
  }

  double score(size_t index) const {
#ifdef PIXVQA_HAS_VMAF
    if (is_vmaf_) return vmaf_.frames().at(index).score;
#endif
    return scores_.at(index);
  }

  std::vector<fipc::Field> metadata;
  fipc::Record model_info;
  std::string error;
  double pooled = 0;

 private:
  TemporalInput input() const { return is_vmaf_ ? TemporalInput::Display420 : TemporalInput::Signal; }

  bool valid(double value) const {
    if (cvvdp_) return fipc::contract("cvvdp").accepts(value);
#ifdef PIXVQA_HAS_VMAF
    if (is_vmaf_) {
      const auto& m = vmaf_.meta();
      return std::isfinite(value) && (!m.score_clip_known || (value >= m.score_clip_lo && value <= m.score_clip_hi));
    }
#endif
    return std::isfinite(value) || value == std::numeric_limits<double>::infinity();
  }

  void fail(const std::exception& e) {
    std::fprintf(stderr, "pixvqa: %s: %s\n", cvvdp_ ? "cvvdp" : is_vmaf_ ? "vmaf" : "xpsnr", e.what());
    error = "evaluation-failed";
  }

  FrameCvvdp* cvvdp_ = nullptr;
  bool is_vmaf_ = false;
  XpsnrMeter xpsnr_;
  std::vector<double> scores_;
#ifdef PIXVQA_HAS_VMAF
  VmafMeter vmaf_;
#endif
};

}  // namespace pixvqa
