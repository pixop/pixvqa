#include "frame_metrics.hpp"

#include "pixvqa/cpu_dispatch.hpp"
#include "frame_contract.hpp"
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

struct Planes420 {
  uint16_t* y;
  uint16_t* u;
  uint16_t* v;
};

Planes420 planes420(Frame& frame) {
  return {frame.y.ptr(), frame.u.ptr(), frame.v.ptr()};
}

// Full-range packed RGB24 -> BT.709 limited-range YUV420. Average the
// unquantized chroma over each centered 2x2 cell and round only once.
void convert24(const uint8_t* rgb, size_t stride, int width, int height, Planes420 output) {
  for (int y = 0; y < height; y += 2) {
    for (int x = 0; x < width; x += 2) {
      int64_t cb = 0, cr = 0;
      for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
          const size_t pos = static_cast<size_t>(y + dy) * width + x + dx;
          const auto* p = rgb + (y + dy) * stride + 3 * (x + dx);
          const int r = p[0], g = p[1], b = p[2];
          const int luma = 2126 * r + 7152 * g + 722 * b;
          output.y[pos] = limited_y8(luma);
          cb += 10000 * b - luma;
          cr += 10000 * r - luma;
        }
      }
      const size_t chroma = static_cast<size_t>(y / 2) * (width / 2) + x / 2;
      output.u[chroma] = static_cast<uint16_t>(128 + round_ratio(112 * cb, 4LL * 255 * 9278));
      output.v[chroma] = static_cast<uint16_t>(128 + round_ratio(112 * cr, 4LL * 255 * 7874));
    }
  }
}

// The caller chooses native signal codes or a display transform. The
// chroma siting, averaging and quantization are identical in both paths.
template <class Pixel>
void convert48_row(const uint8_t* rgb, size_t stride, int w, int row, int kr, int kb,
                   Planes420 output, const Pixel& pixel) {
  const int kg = 10000 - kr - kb;
  // A whole 2x2 cell belongs to one thread. Average unrounded chroma,
  // then quantize once to limited-range 10-bit 4:2:0 (ties away).
  for (int x = 0; x < w; x += 2) {
    int64_t cb = 0, cr = 0;
    for (int dy = 0; dy < 2; ++dy) {
      const auto* p = rgb + (2 * row + dy) * stride + 6 * x;
      size_t i = static_cast<size_t>(2 * row + dy) * w + x;
      for (int dx = 0; dx < 2; ++dx, ++i, p += 6) {
        const auto code = pixel(p, i);
        const int64_t y = kr * code[0] + kg * code[1] + kb * code[2];
        output.y[i] = limited_y10(y);
        cb += 10000 * code[2] - y;
        cr += 10000 * code[0] - y;
      }
    }
    const size_t j = static_cast<size_t>(row) * (w / 2) + x / 2;
    output.u[j] = 512 + round_ratio(448 * cb, 4LL * 65535 * (10000 - kb));
    output.v[j] = 512 + round_ratio(448 * cr, 4LL * 65535 * (10000 - kr));
  }
}

}  // namespace

void pack_signal_420(const uint8_t* src, size_t stride, const fipc::Picture& picture, int threads,
                     std::vector<uint16_t>& planes) {
  const int w = picture.nr.w, h = picture.nr.h;
  if ((w | h) & 1) throw std::invalid_argument("4:2:0 needs even dimensions");
  const auto n = static_cast<size_t>(w) * h;
  planes.resize(n + n / 2);
  const Planes420 output{planes.data(), planes.data() + n, planes.data() + n + n / 4};
  if (picture.rgb_depth == 8) return convert24(src, stride, w, h, output);

  const int kr = picture.hdr() ? 2627 : 2126, kb = picture.hdr() ? 593 : 722;
  const auto signal = [](const uint8_t* p, size_t) {
    return HdrRgb48::Codes{read16(p), read16(p + 2), read16(p + 4)};
  };
  PersistentFor::instance().run(threads, 0, h / 2, [&](int first, int end) {
    for (int row = first; row < end; ++row)
      convert48_row(src, stride, w, row, kr, kb, output, signal);
  });
}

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
    const VideoFormat format{p.nr.w, p.nr.h, depth_8_or_10(p.rgb_depth), ChromaFormat::YUV444};
    meter_.start(format, 0, CambiMode::Streaming, false, hdr_ ? CambiEotf::Pq : CambiEotf::Bt1886);
    const auto& m = meter_.meta();
    metadata = {{"text-libvmaf", m.libvmaf_version}, {"text-commit", m.libvmaf_commit}, {"text-zimg", m.zimg_version},
                {"uint-depth", std::to_string(format.bit_depth)}, {"text-range", "limited"}, {"bool-lower-is-better", "yes"}};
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
  signal444_ = wants("xpsnr") && left.rgb_depth == 16;
  display420_ = wants("vmaf") && left.rgb_depth == 16;
  if (display420_ && ((width % 2) || (height % 2))) throw std::invalid_argument("invalid 4:2:0 geometry");
  if (wants("cvvdp")) cvvdp_.resize(static_cast<size_t>(width) * height * (left.rgb_depth == 16 ? 12 : 6));
  auto setup = [&](Side& side, const fipc::Picture& p) {
    if (sample_) side.yuv.allocate(format_);
    if (signal444_) side.signal444.allocate(temporal_format(width, height, p.rgb_depth, TemporalInput::Signal));
    if (display420_) side.display420.allocate(temporal_format(width, height, p.rgb_depth, TemporalInput::Display420));
    side.hlg = p.transfer == "hlg";
    side.render_pq = cvvdp_pq && side.hlg;
    if (pu_ || side.render_pq || (display420_ && side.hlg))
      side.display.emplace(side.hlg ? HdrTransfer::Hlg : HdrTransfer::Pq, p.peak, p.gamma);
    if (pu_) side.pu.prepare(width, height, rgb, luminance);
  };
  setup(ref_, left);
  setup(test_, right);
  test_.pair_offset = cvvdp_.size() / 2;
}

void FrameMetrics::convert(const uint8_t* rgb, size_t stride, Side& output, std::vector<uint8_t>* pq8) {
  uint8_t* render = nullptr;
  if (!cvvdp_.empty()) {
    const auto row = static_cast<size_t>(format_.width) * (format_.bit_depth == 8 ? 3 : 6);
    auto* out = cvvdp_.data() + output.pair_offset;
    if (output.render_pq) render = out;
    else {
      for (int y = 0; y < format_.height; ++y) std::copy_n(rgb + y * stride, row, out + y * row);
      if (!sample_ && !pu_ && !display420_ && !signal444_) return;
    }
  }
  if (format_.bit_depth == 8) return convert24(rgb, stride, format_.width, format_.height, planes420(output.yuv));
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
    if (sample_ || signal444_) {
      // Preserve source-domain nonlinear samples and co-sited 4:4:4 chroma.
      // XPSNR's signed history needs the file backend's validated 10-bit range.
      const int64_t y = kr * r + kg * g + kb * b;
      const auto store = [&](Frame& out, int scale) {
        out.y.storage[i] = 16 * scale + round_ratio(219 * scale * y, 65535LL * 10000);
        out.u.storage[i] = 128 * scale + round_ratio(112 * scale * (10000 * b - y), 65535LL * (10000 - kb));
        out.v.storage[i] = 128 * scale + round_ratio(112 * scale * (10000 * r - y), 65535LL * (10000 - kr));
      };
      if (sample_) store(output.yuv, 256);
      if (signal444_) store(output.signal444, 4);
    }

    HdrRgb48::Codes codes{r, g, b};
    if (output.display) {
      // Gain is already applied. PU21 consumes the original display light.
      // VMAF and the PQ display can share an HLG rendering. Native PQ passes through.
      const auto light = output.display->display(codes);
      if (pu_) outside |= output.pu.encode(i, light);
      if ((display420_ || render) && output.hlg) codes = HdrRgb48::encode_pq(light);
      if (render) {
        for (int c = 0; c < 3; ++c) {
          render[i * 6 + c * 2] = static_cast<uint8_t>(codes[c]);
          render[i * 6 + c * 2 + 1] = static_cast<uint8_t>(codes[c] >> 8);
        }
      }
      if (packed) {
        if (display420_) {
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
  PersistentFor::instance().run(threads_, 0, display420_ ? format_.height / 2 : format_.height, [&](int first, int end) {
    bool outside = false;
    for (int row = first; row < end; ++row) {
      if (!display420_) {
        const auto* p = rgb + row * stride;
        size_t i = static_cast<size_t>(row) * w;
        for (int x = 0; x < w; ++x, ++i, p += 6) pixel(p, i, outside);
        continue;
      }
      convert48_row(rgb, stride, w, row, kr, kb, planes420(output.display420),
                    [&](const uint8_t* p, size_t i) { return pixel(p, i, outside); });
    }
    if (outside) clipped.store(true, std::memory_order_relaxed);
  });
  output.pu.clamped = clipped.load(std::memory_order_relaxed);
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
