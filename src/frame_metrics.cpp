#include "frame_metrics.hpp"

#include "pixvqa/cpu_dispatch.hpp"
#include "pixvqa/msssim.hpp"
#include "pixvqa/psnr.hpp"
#include "pixvqa/ssim.hpp"
#include "pixvqa/thread_pool.hpp"

#include <algorithm>
#include <atomic>
#include <new>
#include <stdexcept>

namespace pixvqa {
namespace {

int round_ratio(int64_t n, int64_t d) {
  return static_cast<int>(n < 0 ? -((-n + d / 2) / d) : (n + d / 2) / d);
}

}  // namespace

FrameMetrics::FrameMetrics(int width, int height, int requested_threads, const fipc::Picture& left,
                           const fipc::Picture& right, const std::vector<std::string>& accepted)
    : threads_(requested_threads ? requested_threads : std::min(logical_processors(), left.rgb_depth == 16 ? 8 : 4)),
      sample_(std::any_of(accepted.begin(), accepted.end(), [](const auto& m) { return !fipc::pu21(m); })),
      hdr_(left.hdr()) {
  if (width <= 0 || height <= 0 || accepted.empty() || left.rgb_depth != right.rgb_depth ||
      (left.rgb_depth != 8 && left.rgb_depth != 16) ||
      (left.rgb_depth == 8 && (!sample_ || (width % 2) || (height % 2)))) {
    throw std::invalid_argument("invalid comparison pixel layout");
  }
  format_.width = width;
  format_.height = height;
  format_.bit_depth = left.rgb_depth;
  format_.chroma = left.rgb_depth == 16 ? ChromaFormat::YUV444 : ChromaFormat::YUV420;
  const auto wants = [&](const char* m) { return std::find(accepted.begin(), accepted.end(), m) != accepted.end(); };
  ssim_ = wants("pu21-ssim");
  msssim_ = wants("pu21-msssim");
  const bool rgb = wants("pu21-psnr"), luminance = ssim_ || msssim_;
  auto setup = [&](Side& side, const fipc::Picture& p) {
    if (sample_) side.yuv.allocate(format_);
    if (rgb || luminance) {
      side.display.emplace(p.transfer == "hlg" ? HdrTransfer::Hlg : HdrTransfer::Pq, p.peak, p.gamma);
      side.pu.prepare(width, height, rgb, luminance);
    }
  };
  setup(ref_, left);
  setup(test_, right);
}

void FrameMetrics::convert(const uint8_t* rgb, size_t stride, Side& output, std::vector<uint8_t>* pq8) const {
  if (format_.bit_depth == 8) return convert24(rgb, stride, output.yuv);
  const auto read16 = [](const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); };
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
  PersistentFor::instance().run(threads_, 0, format_.height, [&](int first, int end) {
    bool outside = false;
    for (int row = first; row < end; ++row) {
      const auto* p = rgb + row * stride;
      size_t i = static_cast<size_t>(row) * format_.width;
      for (int x = 0; x < format_.width; ++x, ++i, p += 6) {
        const auto r = read16(p), g = read16(p + 2), b = read16(p + 4);
        if (sample_) {
          // Nonlinear BT.2020 NCL (HDR) or BT.709 (SDR), limited 16-bit 4:4:4.
          // Chroma is co-sited. Round each excursion only once, ties away from zero.
          const int64_t y = kr * r + kg * g + kb * b;
          output.yuv.y.storage[i] = 4096 + round_ratio(56064 * y, 65535LL * 10000);
          output.yuv.u.storage[i] = 32768 + round_ratio(28672 * (10000 * b - y), 65535LL * (10000 - kb));
          output.yuv.v.storage[i] = 32768 + round_ratio(28672 * (10000 * r - y), 65535LL * (10000 - kr));
        }
        // Input gain is part of the submitted pixels. Never apply it here.
        if (output.display) {
          const auto light = output.display->display({r, g, b});
          outside |= output.pu.encode(i, light);
          if (packed) {
            const auto code = HdrRgb48::encode_pq8(light);
            std::copy(code.begin(), code.end(), packed + i * 3);
          }
        }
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
          output.y.storage[pos] = static_cast<uint16_t>(16 + round_ratio(219LL * luma, 255LL * 10000));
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
