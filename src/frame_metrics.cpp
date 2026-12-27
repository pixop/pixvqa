#include "frame_metrics.hpp"

#include "pixvqa/cpu_dispatch.hpp"
#include "pixvqa/msssim.hpp"
#include "pixvqa/psnr.hpp"
#include "pixvqa/ssim.hpp"

#include <algorithm>
#include <stdexcept>

namespace pixvqa {
namespace {

int round_ratio(int64_t n, int64_t d) {
  return static_cast<int>(n < 0 ? -((-n + d / 2) / d) : (n + d / 2) / d);
}

}  // namespace

SdrFrameMetrics::SdrFrameMetrics(int width, int height, int requested_threads)
    : threads_(requested_threads ? requested_threads : std::min(logical_processors(), 4)) {
  if (width <= 0 || height <= 0 || (width % 2) || (height % 2))
    throw std::invalid_argument("YUV420 needs positive even dimensions");
  format_.width = width;
  format_.height = height;
  format_.bit_depth = 8;
  format_.chroma = ChromaFormat::YUV420;
  ref_.allocate(format_);
  test_.allocate(format_);
}

// Full-range packed RGB24 -> BT.709 limited-range YUV420. Average the
// unquantized chroma over each centered 2x2 cell and round only once.
void SdrFrameMetrics::convert(const uint8_t* rgb, Frame& output) const {
  for (int y = 0; y < format_.height; y += 2) {
    for (int x = 0; x < format_.width; x += 2) {
      int64_t cb = 0, cr = 0;
      for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
          const size_t pos = static_cast<size_t>(y + dy) * format_.width + x + dx;
          const int r = rgb[3 * pos], g = rgb[3 * pos + 1], b = rgb[3 * pos + 2];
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

double SdrFrameMetrics::score(const std::string& metric) const {
  if (metric == "psnr") return compute_psnr_frame(ref_, test_, format_, 255.0).psnr.avg;
  if (metric == "ssim") {
    const auto kernel = cpu_has_avx2() ? SsimKernelMode::Avx2 : SsimKernelMode::Scalar;
    return compute_ssim_frame(ref_, test_, format_, 255.0, kernel, threads_).avg;
  }
  if (metric == "msssim") return compute_msssim_frame(ref_, test_, format_, 255.0, threads_).avg;
  throw std::invalid_argument("unsupported frame metric");
}

}  // namespace pixvqa
