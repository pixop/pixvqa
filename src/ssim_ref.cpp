#include "pixvqa/ssim.hpp"
#include "pixvqa/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace pixvqa {

namespace {

// Normalized 11-tap Gaussian, sigma=1.5 (matches scipy/numpy reference).
constexpr int kRadius = 5;
constexpr int kTaps = 11;

const double* kernel1d() {
  static double k[kTaps];
  static std::once_flag once;
  std::call_once(once, []() {
    double sum = 0.0;
    for (int i = 0; i < kTaps; ++i) {
      const double x = static_cast<double>(i - kRadius);
      k[i] = std::exp(-(x * x) / (2.0 * 1.5 * 1.5));
      sum += k[i];
    }
    for (int i = 0; i < kTaps; ++i) k[i] /= sum;
  });
  return k;
}

void blur_separable_valid(const double* src, int w, int h, int stride, double* dst_valid) {
  // dst_valid is (h-10) * (w-10), row-major.
  const double* k = kernel1d();
  const int ow = w - 2 * kRadius;
  const int oh = h - 2 * kRadius;
  std::vector<double> tmp(static_cast<size_t>(h) * w);

  // Horizontal, nearest border.
  for (int y = 0; y < h; ++y) {
    const double* row = src + static_cast<size_t>(y) * stride;
    double* out = tmp.data() + static_cast<size_t>(y) * w;
    for (int x = 0; x < w; ++x) {
      double acc = 0.0;
      for (int t = -kRadius; t <= kRadius; ++t) {
        int xx = x + t;
        if (xx < 0) xx = 0;
        if (xx >= w) xx = w - 1;
        acc += k[t + kRadius] * row[xx];
      }
      out[x] = acc;
    }
  }

  // Vertical + crop valid region.
  for (int y = kRadius; y < h - kRadius; ++y) {
    double* out = dst_valid + static_cast<size_t>(y - kRadius) * ow;
    for (int x = kRadius; x < w - kRadius; ++x) {
      double acc = 0.0;
      for (int t = -kRadius; t <= kRadius; ++t) {
        int yy = y + t;
        if (yy < 0) yy = 0;
        if (yy >= h) yy = h - 1;
        acc += k[t + kRadius] * tmp[static_cast<size_t>(yy) * w + x];
      }
      out[x - kRadius] = acc;
    }
  }
  (void)oh;
}

}  // namespace

double ssim_mean_scalar(PlaneView x, PlaneView y, double L, bool full, int /*threads*/) {
  if (x.width != y.width || x.height != y.height) {
    throw std::runtime_error("ssim shape mismatch");
  }
  const int w = x.width;
  const int h = x.height;
  if (w < kTaps || h < kTaps) {
    throw std::runtime_error("plane too small for 11x11 SSIM window");
  }
  const int ow = w - 2 * kRadius;
  const int oh = h - 2 * kRadius;
  const size_t n = static_cast<size_t>(ow) * oh;

  std::vector<double> xf(static_cast<size_t>(h) * w);
  std::vector<double> yf(static_cast<size_t>(h) * w);
  std::vector<double> xx(static_cast<size_t>(h) * w);
  std::vector<double> yy(static_cast<size_t>(h) * w);
  std::vector<double> xy(static_cast<size_t>(h) * w);
  for (int r = 0; r < h; ++r) {
    const uint16_t* px = x.data + static_cast<size_t>(r) * x.stride;
    const uint16_t* py = y.data + static_cast<size_t>(r) * y.stride;
    for (int c = 0; c < w; ++c) {
      const size_t i = static_cast<size_t>(r) * w + c;
      const double a = static_cast<double>(px[c]);
      const double b = static_cast<double>(py[c]);
      xf[i] = a;
      yf[i] = b;
      xx[i] = a * a;
      yy[i] = b * b;
      xy[i] = a * b;
    }
  }

  std::vector<double> mu1(n), mu2(n), s1(n), s2(n), s12(n);
  blur_separable_valid(xf.data(), w, h, w, mu1.data());
  blur_separable_valid(yf.data(), w, h, w, mu2.data());
  blur_separable_valid(xx.data(), w, h, w, s1.data());
  blur_separable_valid(yy.data(), w, h, w, s2.data());
  blur_separable_valid(xy.data(), w, h, w, s12.data());

  const double c1 = (0.01 * L) * (0.01 * L);
  const double c2 = (0.03 * L) * (0.03 * L);

  long double acc = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double m1 = mu1[i];
    const double m2 = mu2[i];
    const double v1 = s1[i] - m1 * m1;
    const double v2 = s2[i] - m2 * m2;
    const double v12 = s12[i] - m1 * m2;
    const double cs = (2.0 * v12 + c2) / (v1 + v2 + c2);
    if (full) {
      const double lum = (2.0 * m1 * m2 + c1) / (m1 * m1 + m2 * m2 + c1);
      acc += lum * cs;
    } else {
      acc += cs;
    }
  }
  return static_cast<double>(acc / static_cast<long double>(n));
}

// PU21 already provides binary64 planes. Stream the five first and second
// moments through an 11-line ring per worker, without copying the inputs or
// storing full-size maps. A fixed per-row reduction keeps thread counts neutral.
SsimMeans ssim_means_doubles(const double* x, int xstride, const double* y, int ystride, int w, int h,
                             double L, int threads) {
  if (w < kTaps || h < kTaps) throw std::runtime_error("plane too small for 11x11 SSIM window");
  struct Moments {
    double a, b, aa, bb, ab;
    void add(double k, const Moments& m) {
      a += k * m.a;
      b += k * m.b;
      aa += k * m.aa;
      bb += k * m.bb;
      ab += k * m.ab;
    }
  };
  struct Sum {
    long double ssim = 0, cs = 0;
  };
  const auto* kernel = kernel1d();
  const int ow = w - 2 * kRadius, oh = h - 2 * kRadius;
  const double c1 = (0.01 * L) * (0.01 * L);
  const double c2 = (0.03 * L) * (0.03 * L);
  std::vector<Sum> sums(oh);
  // Avoid creating more overlapping halos than useful work on small images.
  const int workers = std::min(threads, std::max(1, oh / 16));
  PersistentFor::instance().run(workers, 0, oh, [&](int first, int end) {
    std::vector<Moments> ring(static_cast<size_t>(ow) * kTaps);
    const auto row = [&](int r) { return ring.data() + static_cast<size_t>(r % kTaps) * ow; };
    for (int r = first; r < end + kTaps - 1; ++r) {
      const auto* px = x + static_cast<size_t>(r) * xstride;
      const auto* py = y + static_cast<size_t>(r) * ystride;
      auto* out = row(r);
      for (int c = 0; c < ow; ++c) {
        Moments m{};
        for (int t = 0; t < kTaps; ++t) {
          const double a = px[c + t], b = py[c + t];
          m.add(kernel[t], {a, b, a * a, b * b, a * b});
        }
        out[c] = m;
      }
      const int top = r - kTaps + 1;
      if (top < first) continue;
      const Moments* lines[kTaps];
      for (int t = 0; t < kTaps; ++t) lines[t] = row(top + t);
      Sum sum;
      for (int c = 0; c < ow; ++c) {
        Moments m{};
        for (int t = 0; t < kTaps; ++t) m.add(kernel[t], lines[t][c]);
        const double v1 = m.aa - m.a * m.a;
        const double v2 = m.bb - m.b * m.b;
        const double cov = m.ab - m.a * m.b;
        const double cs = (2 * cov + c2) / (v1 + v2 + c2);
        const double lum = (2 * m.a * m.b + c1) / (m.a * m.a + m.b * m.b + c1);
        sum.ssim += lum * cs;
        sum.cs += cs;
      }
      sums[top] = sum;
    }
  });
  Sum total;
  for (const auto& sum : sums) {
    total.ssim += sum.ssim;
    total.cs += sum.cs;
  }
  const auto n = static_cast<size_t>(ow) * oh;
  return {static_cast<double>(total.ssim / n), static_cast<double>(total.cs / n)};
}

double ssim_mean_doubles(const double* x, int xstride, const double* y, int ystride, int w, int h,
                         double L, bool full) {
  const auto result = ssim_means_doubles(x, xstride, y, ystride, w, h, L, 1);
  return full ? result.ssim : result.cs;
}

PlaneScore compute_ssim_frame(const Frame& ref, const Frame& test, const VideoFormat& fmt,
                              double L, SsimKernelMode mode, int threads) {
  PlaneScore out;
  if (threads < 1) threads = 1;
  out.y = ssim_mean(ref.y.view(), test.y.view(), L, /*full=*/true, mode, threads);
  out.u = ssim_mean(ref.u.view(), test.u.view(), L, /*full=*/true, mode, threads);
  out.v = ssim_mean(ref.v.view(), test.v.view(), L, /*full=*/true, mode, threads);
  out.avg = yuv_sample_weight_avg(out.y, out.u, out.v, fmt.chroma);
  return out;
}

}  // namespace pixvqa
