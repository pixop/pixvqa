#include "frame_metrics.hpp"

#include "pixvqa/cpu_dispatch.hpp"
#include "pixvqa/fipc_sequence.hpp"
#include "pixvqa/msssim.hpp"
#include "pixvqa/psnr.hpp"
#include "pixvqa/ssim.hpp"
#include "pixvqa/thread_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <new>
#include <stdexcept>

namespace pixvqa {
namespace {

int round_ratio(int64_t n, int64_t d) {
  return static_cast<int>(n < 0 ? -((-n + d / 2) / d) : (n + d / 2) / d);
}

// Quantize only after forming nonlinear luma. Both CAMBI and VMAF
// consume these same code values, even when their crops differ.
uint16_t limited_y10(int64_t y) { return 64 + round_ratio(876 * y, 65535LL * 10000); }
uint16_t limited_y8(int64_t y) { return 16 + round_ratio(219 * y, 255LL * 10000); }

uint16_t read16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0] | (p[1] << 8));
}

}  // namespace

#ifdef PIXVQA_HAS_VMAF
std::string FrameCambi::start(const fipc::Picture& p, int threads, bool shared) {
  try {
    hdr_ = p.hdr();
    wide_ = p.rgb_depth == 16;
    threads_ = threads ? threads : std::min(logical_processors(), wide_ ? 8 : 4);
    if (!shared) {
      luma_.y.allocate(p.nr.w, p.nr.h);
      if (p.transfer == "hlg") display_.emplace(HdrTransfer::Hlg, p.peak, p.gamma);
    }
    const VideoFormat format{p.nr.w, p.nr.h, wide_ ? 10 : 8, ChromaFormat::YUV444};
    meter_.start(format, 0, CambiMode::Streaming, false, hdr_ ? CambiEotf::Pq : CambiEotf::Bt1886);
    const auto& m = meter_.meta();
    metadata = {{"libvmaf", m.libvmaf_version}, {"commit", m.libvmaf_commit}, {"zimg", m.zimg_version},
                {"depth", std::to_string(format.bit_depth)}};
    return {};
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pixvqa: cambi: %s\n", e.what());
    return "meter-initialization-failed";
  }
}

double FrameCambi::score(const uint8_t* src, size_t stride, const Frame* paired) {
  // The sequence accumulator owns all statistics. Bound libvmaf's
  // internal score history on long captures just as in live file scoring.
  if (meter_.submitted() == kCambiWindowFramesMax) meter_.restart_context();
  if (luma_.y.storage.empty()) {
    if (!paired) throw std::logic_error("missing shared VMAF picture");
    return meter_.push_score(*paired);
  }
  // Same nonlinear BT.709/BT.2020 luma and limited-range quantization as
  // the paired path. Only HLG needs a display transform before the matrix.
  auto& y = luma_.y;
  const int kr = hdr_ ? 2627 : 2126, kb = hdr_ ? 593 : 722, kg = 10000 - kr - kb;
  PersistentFor::instance().run(threads_, 0, y.height, [&](int first, int end) {
    for (int row = first; row < end; ++row) {
      auto* out = y.ptr() + static_cast<size_t>(row) * y.stride;
      const auto* p = src + row * stride;
      for (int x = 0; x < y.width; ++x) {
        if (wide_) {
          HdrRgb48::Codes rgb{read16(p), read16(p + 2), read16(p + 4)};
          if (display_) rgb = display_->pq(rgb);
          const int64_t luma = kr * rgb[0] + kg * rgb[1] + kb * rgb[2];
          out[x] = limited_y10(luma);
          p += 6;
        } else {
          const int luma = kr * p[0] + kg * p[1] + kb * p[2];
          out[x] = limited_y8(luma);
          p += 3;
        }
      }
    }
  });
  return meter_.push_score(luma_);
}
#else
std::string FrameCambi::start(const fipc::Picture&, int, bool) { return "libvmaf-unavailable"; }
double FrameCambi::score(const uint8_t*, size_t, const Frame*) { throw std::logic_error("CAMBI unavailable"); }
#endif

FrameMetrics::FrameMetrics(int width, int height, int requested_threads, const fipc::Picture& left,
                           const fipc::Picture& right, const std::vector<std::string>& accepted, bool cvvdp_pq)
    : threads_(requested_threads ? requested_threads : std::min(logical_processors(), left.rgb_depth == 16 ? 8 : 4)),
      sample_(std::any_of(accepted.begin(), accepted.end(), [&](const auto& m) {
        return m != "cvvdp" && (left.rgb_depth == 8 || (!fipc::pu21(m) && !fipc::deferred(m)));
      })),
      hdr_(left.hdr()) {
  if (width <= 0 || height <= 0 || accepted.empty() || left.rgb_depth != right.rgb_depth ||
      (left.rgb_depth != 8 && left.rgb_depth != 16) ||
      (left.rgb_depth == 8 && sample_ && ((width % 2) || (height % 2)))) {
    throw std::invalid_argument("invalid comparison pixel layout");
  }
  format_ = {width, height, left.rgb_depth, left.rgb_depth == 16 ? ChromaFormat::YUV444 : ChromaFormat::YUV420};
  const auto wants = [&](const char* m) { return std::find(accepted.begin(), accepted.end(), m) != accepted.end(); };
  ssim_ = wants("pu21-ssim");
  msssim_ = wants("pu21-msssim");
  const bool rgb = wants("pu21-psnr"), luminance = ssim_ || msssim_;
  pu_ = rgb || luminance;
  xpsnr10_ = wants("xpsnr") && left.rgb_depth == 16;
  vmaf10_ = wants("vmaf") && left.rgb_depth == 16;
  if (vmaf10_ && ((width % 2) || (height % 2))) throw std::invalid_argument("invalid VMAF geometry");
  if (wants("cvvdp")) cvvdp_.resize(static_cast<size_t>(width) * height * (left.rgb_depth == 16 ? 12 : 6));
  auto setup = [&](Side& side, const fipc::Picture& p) {
    if (sample_) side.yuv.allocate(format_);
    if (xpsnr10_) side.xpsnr.allocate(temporal_format(width, height, p.rgb_depth, false));
    if (vmaf10_) side.vmaf.allocate(temporal_format(width, height, p.rgb_depth, true));
    side.hlg = p.transfer == "hlg";
    side.render_pq = cvvdp_pq && side.hlg;
    if (pu_ || side.render_pq || (vmaf10_ && side.hlg))
      side.display.emplace(side.hlg ? HdrTransfer::Hlg : HdrTransfer::Pq, p.peak, p.gamma);
    if (pu_) side.pu.prepare(width, height, rgb, luminance);
  };
  setup(ref_, left);
  setup(test_, right);
}

FrameMetrics::FrameMetrics(const fipc::Picture& p, int requested_threads)
    : format_{p.nr.w, p.nr.h, p.rgb_depth, ChromaFormat::YUV420},
      threads_(requested_threads ? requested_threads : std::min(logical_processors(), 4)),
      sample_(p.rgb_depth == 8), hdr_(p.hdr()), vmaf10_(!sample_), xpsnr10_(false),
      pu_(false), ssim_(false), msssim_(false) {
  // Reuse the 4:2:0 converter without attaching a display transform.
  // ChipQA's experimental HLG path consumes the original HLG codes.
  if (sample_) ref_.yuv.allocate(format_);
  else ref_.vmaf.allocate(temporal_format(p.nr.w, p.nr.h, p.rgb_depth, true));
}

void FrameMetrics::chipqa_planes(const uint8_t* src, size_t stride, std::vector<uint16_t>& planes) {
  set_reference(src, stride, nullptr);
  const auto& frame = reference(true);
  planes.clear();
  planes.reserve(static_cast<size_t>(format_.width) * format_.height * 3 / 2);
  for (const auto* p : {&frame.y, &frame.u, &frame.v})
    planes.insert(planes.end(), p->storage.begin(), p->storage.end());
}

void FrameMetrics::convert(const uint8_t* rgb, size_t stride, Side& output, std::vector<uint8_t>* pq8) {
  uint8_t* render = nullptr;
  if (!cvvdp_.empty()) {
    const auto row = static_cast<size_t>(format_.width) * (format_.bit_depth == 8 ? 3 : 6);
    auto* out = cvvdp_.data() + (&output == &ref_ ? 0 : cvvdp_.size() / 2);
    if (output.render_pq) render = out;
    else {
      for (int y = 0; y < format_.height; ++y) std::copy_n(rgb + y * stride, row, out + y * row);
      if (!sample_ && !pu_ && !vmaf10_ && !xpsnr10_) return;
    }
  }
  if (format_.bit_depth == 8) return convert24(rgb, stride, output.yuv);
  const int kr = hdr_ ? 2627 : 2126, kb = hdr_ ? 593 : 722, kg = 10000 - kr - kb;
  // When the two crops agree, share the HLG inverse OETF and OOTF with
  // the learned estimate.
  uint8_t* packed = nullptr;
  if (output.display && pq8) {
    try {
      pq8->resize(static_cast<size_t>(format_.width) * format_.height * 3);
      packed = pq8->data();
    } catch (const std::bad_alloc&) {
      // Leave the cache empty and try each side separately after native scoring.
    }
  }
  std::atomic<bool> clipped{false};
  const auto pixel = [&](const uint8_t* p, size_t i, bool& outside) {
    const auto r = read16(p), g = read16(p + 2), b = read16(p + 4);
    if (sample_ || xpsnr10_) {
      // Preserve source-domain nonlinear samples and co-sited 4:4:4 chroma.
      // XPSNR's signed history needs the file backend's validated 10-bit range.
      const int64_t y = kr * r + kg * g + kb * b;
      const auto store = [&](Frame& out, int scale) {
        out.y.storage[i] = 16 * scale + round_ratio(219 * scale * y, 65535LL * 10000);
        out.u.storage[i] = 128 * scale + round_ratio(112 * scale * (10000 * b - y), 65535LL * (10000 - kb));
        out.v.storage[i] = 128 * scale + round_ratio(112 * scale * (10000 * r - y), 65535LL * (10000 - kr));
      };
      if (sample_) store(output.yuv, 256);
      if (xpsnr10_) store(output.xpsnr, 4);
    }

    HdrRgb48::Codes codes{r, g, b};
    if (output.display) {
      // Gain is already applied. PU21 consumes the original display light.
      // VMAF and the PQ display can share an HLG rendering. Native PQ passes through.
      const auto light = output.display->display(codes);
      if (pu_) outside |= output.pu.encode(i, light);
      if ((vmaf10_ || render) && output.hlg) codes = HdrRgb48::encode_pq(light);
      if (render) {
        for (int c = 0; c < 3; ++c) {
          render[i * 6 + c * 2] = static_cast<uint8_t>(codes[c]);
          render[i * 6 + c * 2 + 1] = static_cast<uint8_t>(codes[c] >> 8);
        }
      }
      if (packed) {
        if (vmaf10_) {
          for (int c = 0; c < 3; ++c) packed[i * 3 + c] = static_cast<uint8_t>((codes[c] + 128) / 257);
        } else {
          const auto code = HdrRgb48::encode_pq8(light);
          std::copy(code.begin(), code.end(), packed + i * 3);
        }
      }
    }
    return codes;
  };

  const int w = format_.width;
  PersistentFor::instance().run(threads_, 0, vmaf10_ ? format_.height / 2 : format_.height, [&](int first, int end) {
    bool outside = false;
    for (int row = first; row < end; ++row) {
      if (!vmaf10_) {
        const auto* p = rgb + row * stride;
        size_t i = static_cast<size_t>(row) * w;
        for (int x = 0; x < w; ++x, ++i, p += 6) pixel(p, i, outside);
        continue;
      }
      // A whole 2x2 cell belongs to one thread. Average unrounded chroma,
      // then quantize once to limited-range 10-bit 4:2:0 (ties away).
      for (int x = 0; x < w; x += 2) {
        int64_t cb = 0, cr = 0;
        for (int dy = 0; dy < 2; ++dy) {
          const auto* p = rgb + (2 * row + dy) * stride + 6 * x;
          size_t i = static_cast<size_t>(2 * row + dy) * w + x;
          for (int dx = 0; dx < 2; ++dx, ++i, p += 6) {
            const auto code = pixel(p, i, outside);
            const int64_t y = kr * code[0] + kg * code[1] + kb * code[2];
            output.vmaf.y.storage[i] = limited_y10(y);
            cb += 10000 * code[2] - y;
            cr += 10000 * code[0] - y;
          }
        }
        const size_t j = static_cast<size_t>(row) * (w / 2) + x / 2;
        output.vmaf.u.storage[j] = 512 + round_ratio(448 * cb, 4LL * 65535 * (10000 - kb));
        output.vmaf.v.storage[j] = 512 + round_ratio(448 * cr, 4LL * 65535 * (10000 - kr));
      }
    }
    if (outside) clipped.store(true, std::memory_order_relaxed);
  });
  output.pu.clamped = clipped.load(std::memory_order_relaxed);
}

// Full-range packed RGB24 -> BT.709 limited-range YUV420. Average the
// unquantized chroma over each centered 2x2 cell and round only once.
void FrameMetrics::convert24(const uint8_t* rgb, size_t stride, Frame& output) const {
  for (int y = 0; y < format_.height; y += 2) {
    for (int x = 0; x < format_.width; x += 2) {
      int64_t cb = 0, cr = 0;
      for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
          const size_t pos = static_cast<size_t>(y + dy) * format_.width + x + dx;
          const auto* p = rgb + (y + dy) * stride + 3 * (x + dx);
          const int r = p[0], g = p[1], b = p[2];
          const int luma = 2126 * r + 7152 * g + 722 * b;
          output.y.storage[pos] = limited_y8(luma);
          cb += 10000 * b - luma;
          cr += 10000 * r - luma;
        }
      }
      const size_t chroma = static_cast<size_t>(y / 2) * format_.chroma_width() + x / 2;
      output.u.storage[chroma] = static_cast<uint16_t>(128 + round_ratio(112 * cb, 4LL * 255 * 9278));
      output.v.storage[chroma] = static_cast<uint16_t>(128 + round_ratio(112 * cr, 4LL * 255 * 7874));
    }
  }
}

const char* FrameMetrics::clamp() const {
  if (ref_.pu.clamped) return test_.pu.clamped ? "both" : "left";
  return test_.pu.clamped ? "right" : "none";
}

double FrameMetrics::score(const std::string& metric) {
  if (fipc::pu21(metric)) {
    const bool psnr = metric == "pu21-psnr";
    if (psnr || !similarity_) {
      Pu21FrameScore result;
      const auto error = pu21_score_images(ref_.pu, test_.pu, psnr, !psnr && ssim_, !psnr && msssim_, threads_, result);
      if (!error.empty()) throw std::runtime_error(error);
      if (psnr) return result.psnr;
      similarity_ = result;
    }
    return metric == "pu21-ssim" ? similarity_->ssim : similarity_->msssim;
  }
  const double peak = format_.bit_depth == 16 ? 65535.0 : 255.0;
  if (metric == "psnr") return compute_psnr_frame(ref_.yuv, test_.yuv, format_, peak).psnr.avg;
  if (metric == "ssim") {
    const auto kernel = cpu_has_avx2() ? SsimKernelMode::Avx2 : SsimKernelMode::Scalar;
    return compute_ssim_frame(ref_.yuv, test_.yuv, format_, peak, kernel, threads_).avg;
  }
  if (metric == "msssim") return compute_msssim_frame(ref_.yuv, test_.yuv, format_, peak, threads_).avg;
  throw std::invalid_argument("unsupported frame metric");
}

}  // namespace pixvqa
