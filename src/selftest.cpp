#include "cli_platform.hpp"
#include "pixvqa/cambi.hpp"
#include "pixvqa/cambi_report.hpp"
#include "pixvqa/cpu_dispatch.hpp"
#include "pixvqa/qcs.hpp"
#include "pixvqa/hdr.hpp"
#include "pixvqa/psnr.hpp"
#include "pixvqa/pu21.hpp"
#include "pixvqa/ref_rgb_gamut_clamp.hpp"
#include "pixvqa/yuv_io.hpp"
#include "pixvqa/ssim.hpp"
#include "pixvqa/thread_pool.hpp"
#include "pixvqa/msssim.hpp"
#include "pixvqa/xpsnr.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace pixvqa;

static int g_fail = 0;

static void expect_near(const char* name, double got, double exp, double tol) {
  if (std::fabs(got - exp) > tol) {
    std::fprintf(stderr, "FAIL %s: got=%.10f exp=%.10f tol=%.2e\n", name, got, exp, tol);
    ++g_fail;
  } else {
    std::printf("OK   %s: %.10f (err=%.3e)\n", name, got, got - exp);
  }
}

static PlaneBuffer fill(int w, int h, uint16_t v) {
  PlaneBuffer p;
  p.allocate(w, h);
  std::fill(p.storage.begin(), p.storage.end(), v);
  return p;
}

static PlaneBuffer checker(int w, int h, int cell, uint16_t lo, uint16_t hi) {
  PlaneBuffer p;
  p.allocate(w, h);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const bool on = (((x / cell) + (y / cell)) % 2) != 0;
      p.ptr()[static_cast<size_t>(y) * w + x] = on ? hi : lo;
    }
  }
  return p;
}

static double constant_ssim(double a, double b, double peak) {
  const double c1 = (0.01 * peak) * (0.01 * peak);
  return (2.0 * a * b + c1) / (a * a + b * b + c1);
}

static Frame solid(const VideoFormat& fmt, uint16_t y, uint16_t u, uint16_t v) {
  Frame frame;
  frame.allocate(fmt);
  std::fill(frame.y.storage.begin(), frame.y.storage.end(), y);
  std::fill(frame.u.storage.begin(), frame.u.storage.end(), u);
  std::fill(frame.v.storage.begin(), frame.v.storage.end(), v);
  return frame;
}

int main() {
  // PSNR identical → inf / printed 999.99 path
  {
    auto a = fill(64, 64, 512);
    auto b = fill(64, 64, 512);
    const double mse = plane_mse(a.view(), b.view());
    expect_near("mse_identical", mse, 0.0, 0);
  }
  {
    auto a = fill(64, 64, 512);
    auto b = fill(64, 64, 520);
    const double mse = plane_mse(a.view(), b.view());
    expect_near("mse_delta8", mse, 64.0, 1e-12);
  }

  // Classical SSIM. Constant fields have a closed form: variances are zero.
  {
    auto a = fill(32, 32, 512);
    auto b = fill(32, 32, 512);
    expect_near("ssim_identical_scalar", ssim_mean(a.view(), b.view(), 1023.0, true, SsimKernelMode::Scalar), 1.0, 1e-12);
    expect_near("ssim_identical_avx2", ssim_mean(a.view(), b.view(), 1023.0, true, SsimKernelMode::Avx2), 1.0, 1e-9);
    const double dark = constant_ssim(0.0, 1023.0, 1023.0);
    auto z = fill(32, 32, 0);
    auto peak = fill(32, 32, 1023);
    expect_near("ssim_const_10bit", ssim_mean(z.view(), peak.view(), 1023.0, true, SsimKernelMode::Scalar), dark, 1e-12);
    expect_near("ssim_const_10bit_avx2", ssim_mean(z.view(), peak.view(), 1023.0, true, SsimKernelMode::Avx2), dark, 1e-9);
    auto z8 = fill(32, 32, 0);
    auto p8 = fill(32, 32, 255);
    expect_near("ssim_const_8bit", ssim_mean(z8.view(), p8.view(), 255.0, true, SsimKernelMode::Scalar), constant_ssim(0.0, 255.0, 255.0), 1e-12);
  }
  {
    auto a = checker(64, 64, 4, 100, 900);
    auto b = checker(64, 64, 4, 900, 100);
    const double scalar = ssim_mean(a.view(), b.view(), 1023.0, true, SsimKernelMode::Scalar, 1);
    const double tiled = ssim_mean(a.view(), b.view(), 1023.0, true, SsimKernelMode::Avx2, 4);
    const double full = ssim_mean(a.view(), b.view(), 1023.0, true, SsimKernelMode::Avx2Full, 2);
    expect_near("ssim_distorted_below_one", scalar < 1.0 ? 1.0 : 0.0, 1.0, 0);
    expect_near("ssim_scalar_vs_avx2", tiled, scalar, 1e-9);
    expect_near("ssim_tiled_vs_full", full, scalar, 1e-9);
    const double t1 = ssim_mean(a.view(), b.view(), 1023.0, true, SsimKernelMode::Avx2, 1);
    expect_near("ssim_threads_1_vs_4", t1, tiled, 1e-12);
  }
  {
    VideoFormat fmt;
    fmt.width = 32;
    fmt.height = 32;
    fmt.bit_depth = 10;
    fmt.chroma = ChromaFormat::YUV420;
    Frame ref = solid(fmt, 400, 512, 512);
    Frame dist = solid(fmt, 400, 0, 512);
    const PlaneScore s = compute_ssim_frame(ref, dist, fmt, 1023.0, SsimKernelMode::Scalar, 1);
    expect_near("ssim_y_identical", s.y, 1.0, 1e-12);
    expect_near("ssim_u_constant", s.u, constant_ssim(512.0, 0.0, 1023.0), 1e-12);
    expect_near("ssim_v_identical", s.v, 1.0, 1e-12);
    const double avg = (4.0 * s.y + s.u + s.v) / 6.0;
    expect_near("ssim_yuv420_weight", s.avg, avg, 1e-12);
    fmt.chroma = ChromaFormat::YUV444;
    Frame ref4 = solid(fmt, 400, 200, 800);
    Frame dist4 = solid(fmt, 100, 200, 800);
    const PlaneScore s4 = compute_ssim_frame(ref4, dist4, fmt, 1023.0, SsimKernelMode::Scalar, 1);
    expect_near("ssim_yuv444_weight", s4.avg, (s4.y + s4.u + s4.v) / 3.0, 1e-12);
  }
  {
    VideoFormat fmt;
    fmt.width = 64;
    fmt.height = 64;
    fmt.bit_depth = 10;
    fmt.chroma = ChromaFormat::YUV420;
    Frame a = solid(fmt, 400, 512, 512);
    const PlaneScore msssim = compute_msssim_frame(a, a, fmt, 1023.0, 1);
    expect_near("msssim_identical", msssim.y, 1.0, 1e-12);
    expect_near("msssim_identical_avg", msssim.avg, 1.0, 1e-12);
#ifndef PIXVQA_SCALAR_ONLY
    if (cpu_has_avx2()) {
      PlaneBuffer xa = checker(64, 64, 5, 80, 400);
      PlaneBuffer xb = checker(64, 64, 7, 90, 500);
      const double scalar = msssim_plane_scalar(xa.view(), xb.view(), 1023.0, 1, nullptr);
      const double avx2 = msssim_plane_avx2(xa.view(), xb.view(), 1023.0, 1, nullptr);
      expect_near("msssim_scalar_vs_avx2", avx2, scalar, 1e-9);
    }
#endif
    bool too_small = false;
    try {
      auto tiny = fill(8, 8, 10);
      (void)ssim_mean(tiny.view(), tiny.view(), 1023.0, true, SsimKernelMode::Scalar);
    } catch (const std::runtime_error&) {
      too_small = true;
    }
    if (!too_small) {
      std::fprintf(stderr, "FAIL ssim_rejects_small_plane\n");
      ++g_fail;
    } else {
      std::printf("OK   ssim_rejects_small_plane\n");
    }
  }

  // A throwing task must surface and leave the pool usable.
  {
    bool threw = false;
    try {
      parallel_for_ranges(4, 0, 32, [](int lo, int) {
        if (lo == 8) throw std::runtime_error("boom");
      });
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw) {
      std::fprintf(stderr, "FAIL exception_propagates\n");
      ++g_fail;
    } else {
      std::printf("OK   exception_propagates\n");
    }
    auto a = checker(64, 64, 2, 200, 800);
    auto b = checker(64, 64, 2, 800, 200);
    const double after = ssim_mean(a.view(), b.view(), 1023.0, true, SsimKernelMode::Avx2, 2);
    const double full = ssim_mean(a.view(), b.view(), 1023.0, true, SsimKernelMode::Avx2Full, 1);
    expect_near("after_exception", after, full, 1e-12);
  }

  expect_near("xpsnr_block_2160", xpsnr_block_size(3840, 2160), 128, 0);
  expect_near("xpsnr_block_1080", xpsnr_block_size(1920, 1080), 64, 0);
  expect_near("xpsnr_order_30", xpsnr_temporal_order(30), 1, 0);
  expect_near("xpsnr_order_32", xpsnr_temporal_order(32), 2, 0);
  expect_near("xpsnr_rate_ntsc", xpsnr_integer_rate(60000, 1001), 59, 0);
  if (!xpsnr_geometry_supported(3840, 2160) || !xpsnr_geometry_supported(1920, 1080) ||
      !xpsnr_geometry_supported(1921, 1080) || !xpsnr_geometry_supported(2048, 1152) ||
      !xpsnr_geometry_supported(2048, 1154) || !xpsnr_geometry_supported(1600, 1600) ||
      xpsnr_geometry_supported(1600, 1601) || xpsnr_geometry_supported(1601, 1600) ||
      xpsnr_geometry_supported(1601, 1601) || xpsnr_geometry_supported(2048, 1153)) {
    std::fprintf(stderr, "FAIL xpsnr_geometry_supported\n");
    ++g_fail;
  } else {
    std::printf("OK   xpsnr_geometry_supported\n");
  }
  if (!xpsnr_high_resolution(3840, 2160) || xpsnr_high_resolution(1920, 1080)) {
    std::fprintf(stderr, "FAIL xpsnr_high_resolution gate\n");
    ++g_fail;
  } else {
    std::printf("OK   xpsnr_high_resolution\n");
  }

  {
    VideoFormat fmt;
    fmt.width = 64;
    fmt.height = 64;
    fmt.bit_depth = 10;
    fmt.chroma = ChromaFormat::YUV420;
    Frame a, b;
    a.allocate(fmt);
    b.allocate(fmt);
    std::fill(a.y.storage.begin(), a.y.storage.end(), 400);
    std::fill(a.u.storage.begin(), a.u.storage.end(), 512);
    std::fill(a.v.storage.begin(), a.v.storage.end(), 512);
    b = a;
    b.y.ptr()[0] = 408;
    XpsnrMeter meter;
    meter.start(fmt, 60);
    const XpsnrFrame f0 = meter.push(a, b);
    if (!std::isfinite(f0.y) || std::isfinite(f0.u) || std::isfinite(f0.v) || !std::isfinite(f0.avg)) {
      std::fprintf(stderr, "FAIL xpsnr_one_pixel_domains y=%g u=%g v=%g avg=%g\n", f0.y, f0.u, f0.v,
                   f0.avg);
      ++g_fail;
    } else {
      std::printf("OK   xpsnr_one_pixel_domains\n");
    }
    const double n_total =
        static_cast<double>(fmt.plane_samples('y') + fmt.plane_samples('u') + fmt.plane_samples('v'));
    const double d = (static_cast<double>(f0.wsse_y) + f0.wsse_u + f0.wsse_v) / n_total;
    const double expect = 10.0 * std::log10((1023.0 * 1023.0) / d);
    expect_near("xpsnr_avg_from_wsse", f0.avg, expect, 1e-9);
    const double db_mean = (f0.y + f0.u + f0.v) / 3.0;
    if (std::isfinite(db_mean) || std::fabs(f0.avg - f0.y) < 1e-6) {
      std::fprintf(stderr, "FAIL xpsnr_avg_is_not_db_mean avg=%g y=%g\n", f0.avg, f0.y);
      ++g_fail;
    } else {
      std::printf("OK   xpsnr_avg_is_not_db_mean\n");
    }

    XpsnrMeter temporal;
    temporal.start(fmt, 30);
    (void)temporal.push(a, b);
    const XpsnrFrame slow = temporal.push(a, b);
    XpsnrMeter temporal60;
    temporal60.start(fmt, 60);
    (void)temporal60.push(a, b);
    const XpsnrFrame fast = temporal60.push(a, b);
    if (!(std::fabs(slow.y - fast.y) > 1e-6)) {
      std::fprintf(stderr, "FAIL xpsnr_fps_order slow=%g fast=%g\n", slow.y, fast.y);
      ++g_fail;
    } else {
      std::printf("OK   xpsnr_fps_order\n");
    }

    XpsnrMeter again;
    again.start(fmt, 60);
    const XpsnrFrame replay = again.push(a, b);
    expect_near("xpsnr_reset", replay.y, f0.y, 0.0);

    XpsnrMeter adopted;
    adopted.start(fmt, 60);
    const XpsnrFrame via = adopted.adopt_wsse(f0.wsse_y, f0.wsse_u, f0.wsse_v);
    if (via.wsse_y != f0.wsse_y || via.wsse_u != f0.wsse_u || via.wsse_v != f0.wsse_v ||
        std::fabs(via.y - f0.y) > 0.0 || std::fabs(via.avg - f0.avg) > 0.0 ||
        std::isinf(via.u) != std::isinf(f0.u) || std::isinf(via.v) != std::isinf(f0.v)) {
      std::fprintf(stderr, "FAIL xpsnr_adopt_wsse\n");
      ++g_fail;
    } else {
      std::printf("OK   xpsnr_adopt_wsse\n");
    }

    VideoFormat odd;
    odd.width = 1600;
    odd.height = 1601;
    odd.bit_depth = 10;
    odd.chroma = ChromaFormat::YUV444;
    bool rejected = false;
    try {
      XpsnrMeter bad;
      bad.start(odd, 60);
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    if (!rejected) {
      std::fprintf(stderr, "FAIL xpsnr_odd_highres_rejected\n");
      ++g_fail;
    } else {
      std::printf("OK   xpsnr_odd_highres_rejected\n");
    }
  }

  {
    auto fail = [](const char* name) {
      std::fprintf(stderr, "FAIL %s\n", name);
      ++g_fail;
    };
    HdrSide absent;
    if (!hdr_reject_reason(absent, absent, false, 0).empty()) fail("hdr_missing_pair");
    else std::printf("OK   hdr_missing_pair\n");

    HdrSide pq;
    pq.transfer = HdrTransfer::Pq;
    pq.transfer_source = HdrSource::Stream;
    pq.primaries = HdrPrimaries::Bt2020;
    pq.primaries_source = HdrSource::Stream;
    pq.matrix = HdrMatrix::Bt2020Ncl;
    pq.matrix_source = HdrSource::Stream;
    pq.range = HdrRange::Limited;
    pq.range_source = HdrSource::Stream;
    const std::string missing = hdr_reject_reason(pq, absent, false, 0);
    if (!missing.empty()) fail("hdr_pq_vs_missing");
    else std::printf("OK   hdr_pq_vs_missing\n");

    HdrSide hlg = pq;
    hlg.transfer = HdrTransfer::Hlg;
    const std::string clash = hdr_reject_reason(pq, hlg, false, 0);
    if (!clash.empty()) fail("hdr_pq_vs_hlg");
    else std::printf("OK   hdr_pq_vs_hlg\n");

    if (!hdr_reject_reason(pq, pq, false, 0).empty()) fail("hdr_matching_pq");
    else std::printf("OK   hdr_matching_pq\n");

    HdrSide bare = pq;
    bare.range = HdrRange::Unspecified;
    bare.range_source = HdrSource::Absent;
    if (!hdr_reject_reason(bare, bare, false, 0).empty()) {
      fail("hdr_pq_range_missing");
    } else {
      std::printf("OK   hdr_pq_range_missing\n");
    }

    HdrSide full = pq;
    full.range = HdrRange::Full;
    if (!hdr_reject_reason(pq, full, false, 0).empty()) fail("hdr_range_independent");
    else std::printf("OK   hdr_range_independent\n");

    if (!hdr_reject_reason(hlg, hlg, false, 0).empty()) fail("hdr_hlg_peak_optional");
    else std::printf("OK   hdr_hlg_peak_optional\n");
    if (!hdr_reject_reason(hlg, hlg, true, 1000.0).empty()) fail("hdr_hlg_peak_1000");
    else std::printf("OK   hdr_hlg_peak_1000\n");
    if (hdr_reject_reason(pq, pq, true, 1000.0).find("hlg-peak") == std::string::npos) fail("hdr_pq_rejects_hlg_peak");
    else std::printf("OK   hdr_pq_rejects_hlg_peak\n");

    HdrSide bt601 = pq;
    bt601.primaries = HdrPrimaries::Bt601;
    bt601.matrix = HdrMatrix::Bt601;
    if (hdr_reject_reason(bt601, bt601, false, 0).find("not a supported") == std::string::npos) {
      fail("hdr_bt601_pq_rejected");
    } else {
      std::printf("OK   hdr_bt601_pq_rejected\n");
    }

    HdrSide overridden = hlg;
    overridden.transfer_conflict = true;
    const std::string applied = hdr_apply_override(overridden, true, "st2084", true, "bt2020l");
    if (!applied.empty() || overridden.transfer != HdrTransfer::Pq ||
        overridden.transfer_source != HdrSource::Override || overridden.transfer_conflict ||
        overridden.range != HdrRange::Limited || !hdr_reject_reason(overridden, pq, false, 0).empty()) {
      fail("hdr_override_replaces_conflict");
    } else {
      std::printf("OK   hdr_override_replaces_conflict\n");
    }

    HdrSide observed;
    hdr_observe(observed, HdrTransfer::Pq, HdrPrimaries::Bt2020, HdrMatrix::Bt2020Ncl, HdrRange::Limited);
    hdr_observe(observed, HdrTransfer::Hlg, HdrPrimaries::Bt2020, HdrMatrix::Bt2020Ncl, HdrRange::Limited);
    if (!observed.transfer_conflict || observed.transfer != HdrTransfer::Pq) fail("hdr_stream_conflict_keeps_first");
    else std::printf("OK   hdr_stream_conflict_keeps_first\n");
    hdr_observe(observed, HdrTransfer::Unspecified, HdrPrimaries::Unspecified, HdrMatrix::Unspecified,
                HdrRange::Unspecified);
    if (!observed.transfer_conflict) fail("hdr_unspecified_does_not_clear_conflict");
    else std::printf("OK   hdr_unspecified_does_not_clear_conflict\n");

    double yn = 0, cbn = 0, crn = 0, nits = -1;
    if (!hdr_codes_to_nominal(10, HdrRange::Limited, 64, 512, 512, yn, cbn, crn) || yn != 0.0 || cbn != 0.0 ||
        crn != 0.0 || !hdr_display_cdm2(HdrTransfer::Pq, HdrMatrix::Bt2020Ncl, yn, cbn, crn, 0, nits) ||
        nits != 0.0) {
      fail("hdr_pq_limited_black");
    } else {
      std::printf("OK   hdr_pq_limited_black\n");
    }
    if (!hdr_codes_to_nominal(10, HdrRange::Limited, 940, 512, 512, yn, cbn, crn) || yn != 1.0 ||
        !hdr_display_cdm2(HdrTransfer::Pq, HdrMatrix::Bt2020Ncl, yn, cbn, crn, 0, nits) ||
        std::fabs(nits - 10000.0) > 1e-4) {
      fail("hdr_pq_limited_peak");
    } else {
      std::printf("OK   hdr_pq_limited_peak: %.8f\n", nits);
    }
    if (!hdr_codes_to_nominal(8, HdrRange::Limited, 235, 128, 128, yn, cbn, crn) ||
        !hdr_display_cdm2(HdrTransfer::Pq, HdrMatrix::Bt709, yn, cbn, crn, 0, nits) ||
        std::fabs(nits - 10000.0) > 1e-4) {
      fail("hdr_pq_bt709_8bit_peak");
    } else {
      std::printf("OK   hdr_pq_bt709_8bit_peak\n");
    }

    constexpr double m1 = 2610.0 / 16384.0;
    constexpr double m2 = 2523.0 / 32.0;
    constexpr double c1 = 3424.0 / 4096.0;
    constexpr double c2 = 2413.0 / 128.0;
    constexpr double c3 = 2392.0 / 128.0;
    const double y100 = 100.0 / 10000.0;
    const double e100 = std::pow((c1 + c2 * std::pow(y100, m1)) / (1.0 + c3 * std::pow(y100, m1)), m2);
    double grey100 = 0;
    if (!hdr_display_cdm2(HdrTransfer::Pq, HdrMatrix::Bt2020Ncl, e100, 0, 0, 0, grey100) ||
        std::fabs(grey100 - 100.0) > 1e-6) {
      std::fprintf(stderr, "FAIL hdr_pq_100nit_roundtrip got=%.10f e=%.10f\n", grey100, e100);
      ++g_fail;
    } else {
      std::printf("OK   hdr_pq_100nit_roundtrip: %.8f\n", grey100);
    }

    double grey = 0, chroma = 0;
    if (!hdr_display_cdm2(HdrTransfer::Pq, HdrMatrix::Bt2020Ncl, 0.5, 0, 0, 0, grey) ||
        !hdr_display_cdm2(HdrTransfer::Pq, HdrMatrix::Bt2020Ncl, 0.5, 0.08, -0.04, 0, chroma) ||
        !(std::fabs(chroma - grey) > 1.0)) {
      fail("hdr_pq_chroma_uses_rgb_eotf");
    } else {
      std::printf("OK   hdr_pq_chroma_uses_rgb_eotf grey=%.6f chroma=%.6f\n", grey, chroma);
    }

    double hlg_peak = 0, hlg_black = 0, hlg_mid = 0;
    if (!hdr_display_cdm2(HdrTransfer::Hlg, HdrMatrix::Bt2020Ncl, 1, 0, 0, 1000, hlg_peak) ||
        std::fabs(hlg_peak - 1000.0) > 1e-6 ||
        !hdr_display_cdm2(HdrTransfer::Hlg, HdrMatrix::Bt2020Ncl, 0, 0, 0, 1000, hlg_black) ||
        hlg_black != 0.0) {
      fail("hdr_hlg_grey_ends");
    } else {
      std::printf("OK   hdr_hlg_grey_ends\n");
    }
    const double scene_mid = (0.5 * 0.5) / 3.0;
    const double expect_mid = 1000.0 * std::pow(scene_mid, hdr_hlg_system_gamma(1000.0));
    if (!hdr_display_cdm2(HdrTransfer::Hlg, HdrMatrix::Bt2020Ncl, 0.5, 0, 0, 1000, hlg_mid) ||
        std::fabs(hlg_mid - expect_mid) > 1e-8) {
      std::fprintf(stderr, "FAIL hdr_hlg_mid got=%.10f exp=%.10f\n", hlg_mid, expect_mid);
      ++g_fail;
    } else {
      std::printf("OK   hdr_hlg_mid: %.8f\n", hlg_mid);
    }
    double hlg_400 = 0;
    if (!hdr_display_cdm2(HdrTransfer::Hlg, HdrMatrix::Bt2020Ncl, 1, 0, 0, 400, hlg_400) ||
        std::fabs(hlg_400 - 400.0) > 1e-6 ||
        std::fabs(hdr_hlg_system_gamma(400.0) - (1.2 + 0.42 * std::log10(0.4))) > 1e-12) {
      fail("hdr_hlg_peak_400");
    } else {
      std::printf("OK   hdr_hlg_peak_400 gamma=%.9f\n", hdr_hlg_system_gamma(400.0));
    }

    const double kr = 0.2627, kb = 0.0593, kg = 0.6780;
    const double y = 0.75, cb = 0.05, cr = -0.02;
    const double r = y + 2.0 * (1.0 - kr) * cr;
    const double b = y + 2.0 * (1.0 - kb) * cb;
    const double g = (y - kr * r - kb * b) / kg;
    auto hlg_e = [](double e) {
      constexpr double a = 0.17883277;
      const double bb = 1.0 - 4.0 * a;
      const double c = 1.0 - a * std::log(12.0 - bb);
      if (e <= 0.5) return (e * e) / 3.0;
      return (std::exp((e - c) / a) + bb) / 12.0;
    };
    const double ys = kr * hlg_e(r) + kg * hlg_e(g) + kb * hlg_e(b);
    const double rgb_nits = 1000.0 * std::pow(ys, hdr_hlg_system_gamma(1000.0));
    const double luma_only = 1000.0 * std::pow(hlg_e(y), hdr_hlg_system_gamma(1000.0));
    double got_nits = 0;
    if (!hdr_display_cdm2(HdrTransfer::Hlg, HdrMatrix::Bt2020Ncl, y, cb, cr, 1000, got_nits) ||
        std::fabs(got_nits - rgb_nits) > 1e-7 || std::fabs(got_nits - luma_only) < 1e-3) {
      std::fprintf(stderr, "FAIL hdr_hlg_chroma got=%.8f rgb=%.8f luma=%.8f\n", got_nits, rgb_nits, luma_only);
      ++g_fail;
    } else {
      std::printf("OK   hdr_hlg_chroma rgb=%.6f luma_only=%.6f\n", got_nits, luma_only);
    }

    double ignored = 0;
    if (hdr_display_cdm2(HdrTransfer::Bt709, HdrMatrix::Bt2020Ncl, 1, 0, 0, 0, ignored) ||
        hdr_display_cdm2(HdrTransfer::Pq, HdrMatrix::Bt601, 1, 0, 0, 0, ignored)) {
      fail("hdr_unsupported_transform");
    } else {
      std::printf("OK   hdr_unsupported_transform\n");
    }

    const std::string shown = hdr_display_line(pq, 0);
    if (shown.find("peak=10000") == std::string::npos || shown.find("st2084") == std::string::npos ||
        hdr_display_line(hlg, 1000).find("gamma=1.200000000") == std::string::npos) {
      fail("hdr_display_line");
    } else {
      std::printf("OK   hdr_display_line\n");
    }
    if (hdr_side_line("reference", absent).find("transfer=unspecified (absent)") == std::string::npos) {
      fail("hdr_side_line_absent");
    } else {
      std::printf("OK   hdr_side_line_absent\n");
    }

    HdrKnobs knobs;
    HdrEffective resolved;
    HdrSide bare_pq;
    bare_pq.transfer = HdrTransfer::Pq;
    bare_pq.transfer_source = HdrSource::Override;
    if (!hdr_resolve(bare_pq, knobs, resolved).empty() || resolved.side.primaries != HdrPrimaries::Bt2020 ||
        resolved.side.primaries_source != HdrSource::Assumption ||
        resolved.side.matrix != HdrMatrix::Bt2020Ncl || resolved.side.range != HdrRange::Limited ||
        resolved.pq_clip) {
      fail("hdr_pq_defaults");
    } else {
      std::printf("OK   hdr_pq_defaults\n");
    }
    knobs.require_hdr_transfer = true;
    if (hdr_resolve(absent, knobs, resolved).find("unspecified") == std::string::npos) {
      fail("hdr_pu21_requires_transfer");
    } else {
      std::printf("OK   hdr_pu21_requires_transfer\n");
    }
    knobs = HdrKnobs{};
    if (!hdr_resolve(hlg, knobs, resolved).empty() || std::fabs(resolved.peak_nits - 1000.0) > 1e-12 ||
        resolved.peak_source != HdrSource::Assumption || std::fabs(resolved.hlg_gamma - 1.2) > 1e-12) {
      fail("hdr_hlg_default_peak");
    } else {
      std::printf("OK   hdr_hlg_default_peak\n");
    }
    knobs.peak_set = true;
    knobs.peak_nits = 400.0;
    const double gamma_400 = 1.2 + 0.42 * std::log10(0.4);
    if (!hdr_resolve(hlg, knobs, resolved).empty() || std::fabs(resolved.hlg_gamma - gamma_400) > 1e-12 ||
        resolved.peak_source != HdrSource::Override || resolved.gamma_source != HdrSource::Assumption) {
      fail("hdr_hlg_gamma_follows_peak");
    } else {
      std::printf("OK   hdr_hlg_gamma_follows_peak\n");
    }
    knobs.gamma_set = true;
    knobs.gamma = 1.0;
    if (!hdr_resolve(hlg, knobs, resolved).empty() || resolved.hlg_gamma != 1.0 ||
        resolved.gamma_source != HdrSource::Override) {
      fail("hdr_hlg_explicit_gamma");
    } else {
      std::printf("OK   hdr_hlg_explicit_gamma\n");
    }

    expect_near("pu21_encode_0.005", pu21_encode(0.005), 5.4704566540382245e-10, 1e-18);
    expect_near("pu21_encode_clamp_low", pu21_encode(0.001), pu21_encode(0.005), 0.0);
    expect_near("pu21_encode_0.1", pu21_encode(0.1), 5.7170738396694469, 1e-9);
    expect_near("pu21_encode_1", pu21_encode(1.0), 36.543911139419201, 1e-9);
    expect_near("pu21_encode_10", pu21_encode(10.0), 123.64748355384738, 1e-9);
    expect_near("pu21_encode_100", pu21_encode(100.0), 256.38389731270388, 1e-9);
    expect_near("pu21_encode_1000", pu21_encode(1000.0), 420.09692134924433, 1e-9);
    expect_near("pu21_encode_10000", pu21_encode(10000.0), 595.39392002009504, 1e-8);
    expect_near("pu21_encode_clamp_high", pu21_encode(20000.0), pu21_encode(10000.0), 0.0);
    if (!(pu21_encode(0.1) < pu21_encode(1.0) && pu21_encode(1.0) < pu21_encode(100.0) &&
          pu21_encode(100.0) < pu21_encode(1000.0) && pu21_encode(1000.0) < pu21_encode(10000.0))) {
      fail("pu21_encode_monotone");
    } else {
      std::printf("OK   pu21_encode_monotone\n");
    }

    HdrEffective pq_eff;
    knobs = HdrKnobs{};
    if (!hdr_resolve(pq, knobs, pq_eff).empty()) fail("hdr_pq_resolve_for_rgb");
    double rr = 0, gg = 0, bb = 0;
    const double y_c = 0.75, cb_c = 0.05, cr_c = -0.02;
    if (!hdr_display_rgb(pq_eff, y_c, cb_c, cr_c, rr, gg, bb)) fail("hdr_pq_rgb");
    else {
      const double lum = 0.2627 * rr + 0.6780 * gg + 0.0593 * bb;
      double scalar = 0;
      if (!hdr_display_cdm2(HdrTransfer::Pq, HdrMatrix::Bt2020Ncl, y_c, cb_c, cr_c, 0, scalar) ||
          std::fabs(lum - scalar) > 1e-8) {
        fail("hdr_pq_rgb_luminance");
      } else {
        std::printf("OK   hdr_pq_rgb_luminance\n");
      }
    }
    HdrEffective hlg_eff;
    knobs.legacy_hlg_peak = true;
    knobs.legacy_hlg_peak_nits = 1000.0;
    if (!hdr_resolve(hlg, knobs, hlg_eff).empty() ||
        !hdr_display_rgb(hlg_eff, y_c, cb_c, cr_c, rr, gg, bb)) {
      fail("hdr_hlg_rgb");
    } else {
      const double lum = 0.2627 * rr + 0.6780 * gg + 0.0593 * bb;
      double scalar = 0;
      if (!hdr_display_cdm2(HdrTransfer::Hlg, HdrMatrix::Bt2020Ncl, y_c, cb_c, cr_c, 1000, scalar) ||
          std::fabs(lum - scalar) > 1e-7) {
        std::fprintf(stderr, "FAIL hdr_hlg_rgb_luminance lum=%.10f scalar=%.10f\n", lum, scalar);
        ++g_fail;
      } else {
        std::printf("OK   hdr_hlg_rgb_luminance\n");
      }
    }

    // Independent *forward* BT.2020 Yc'CbcCrc analytical vectors. These use
    // transfer OETF equations rather than reconstructing with the SUT inverse;
    // check every chroma branch, saturated primaries, PQ and HLG OOTF.
    {
      auto pq_oetf_ref = [](double l) {
        constexpr double m1 = 2610.0 / 16384.0, m2 = 2523.0 / 32.0;
        constexpr double c1 = 3424.0 / 4096.0, c2 = 2413.0 / 128.0;
        constexpr double c3 = 2392.0 / 128.0;
        const double t = std::pow(l, m1);
        return std::pow((c1 + c2*t) / (1.0 + c3*t), m2);
      };
      auto hlg_oetf_ref = [](double l) {
        constexpr double a = 0.17883277;
        const double b = 1.0 - 4.0*a;
        const double c = 1.0 - a*std::log(12.0-b);
        return l <= (1.0 / 12.0) ? std::sqrt(3.0*l) : a*std::log(12.0*l-b)+c;
      };
      struct Rgb { const char* label; double r, g, b; };
      const Rgb rgb[] = {
          {"black",0,0,0}, {"white",1,1,1}, {"neutral",.25,.25,.25},
          {"red",1,0,0}, {"green",0,1,0}, {"blue",0,0,1},
          {"positive_cr",.8,.1,.2}, {"negative_cr",.1,.7,.2},
          {"positive_cb",.2,.1,.8}, {"negative_cb",.7,.2,.1},
          {"mixed",.3,.8,.4}};
      for (HdrTransfer transfer : {HdrTransfer::Pq, HdrTransfer::Hlg}) {
        for (double peak : {1000.0, 4000.0}) {
          if (transfer == HdrTransfer::Pq && peak == 4000.0) continue;
          HdrSide side = pq;
          side.transfer = transfer;
          side.matrix = HdrMatrix::Bt2020Cl;
          HdrKnobs config;
          if (transfer == HdrTransfer::Hlg) { config.peak_set = true; config.peak_nits = peak; }
          HdrEffective eff;
          if (!hdr_resolve(side, config, eff).empty()) { fail("cl_resolve"); continue; }
          const double gamma = hdr_hlg_system_gamma(peak);
          for (const Rgb& v : rgb) {
            const double yc = 0.2627*v.r + 0.6780*v.g + 0.0593*v.b;
            const double rprime = transfer == HdrTransfer::Pq ? pq_oetf_ref(v.r) : hlg_oetf_ref(v.r);
            const double bprime = transfer == HdrTransfer::Pq ? pq_oetf_ref(v.b) : hlg_oetf_ref(v.b);
            const double yprime = transfer == HdrTransfer::Pq ? pq_oetf_ref(yc) : hlg_oetf_ref(yc);
            const double dr = rprime - yprime, db = bprime - yprime;
            const double cr = dr / (dr <= 0.0 ? 1.7184 : 0.9936);
            const double cb = db / (db <= 0.0 ? 1.9404 : 1.5816);
            double r = 0, g = 0, b = 0;
            bool clipped = false;
            const bool ok = hdr_display_rgb(eff, yprime, cb, cr, r, g, b, &clipped);
            const double gain = transfer == HdrTransfer::Pq ? 10000.0 :
                                (yc <= 0.0 ? 0.0 : peak * std::pow(yc, gamma - 1.0));
            const double tol = transfer == HdrTransfer::Pq ? 2e-4 : 2e-8;
            if (!ok || std::fabs(r - v.r*gain) > tol ||
                std::fabs(g - v.g*gain) > tol || std::fabs(b - v.b*gain) > tol) {
              std::fprintf(stderr, "FAIL cl_%s_%s_%g rgb=(%.12g,%.12g,%.12g) expected=(%.12g,%.12g,%.12g)\n",
                           hdr_transfer_name(transfer), v.label, peak,
                           r,g,b,v.r*gain,v.g*gain,v.b*gain);
              ++g_fail;
            }
            double lum = 0;
            if (!hdr_display_cdm2(transfer, HdrMatrix::Bt2020Cl, yprime, cb, cr,
                                  peak, lum) ||
                std::fabs(lum - yc*gain) > tol) {
              std::fprintf(stderr, "FAIL cl_cdm2_%s_%s: %.12g vs %.12g\n",
                           hdr_transfer_name(transfer), v.label, lum, yc*gain);
              ++g_fail;
            }
          }
        }
      }
      // Negative G is an invalid/out-of-gamut CL combination: it must be
      // signalled to the PU21 caller, not silently discarded.
      HdrSide bad = pq;
      bad.matrix = HdrMatrix::Bt2020Cl;
      HdrEffective eff;
      if (!hdr_resolve(bad, HdrKnobs{}, eff).empty()) fail("cl_bad_resolve");
      double r=0,g=0,b=0;
      bool clipped=false;
      if (!hdr_display_rgb(eff, .2, .3, .3, r, g, b, &clipped) ||
          !clipped || g != 0.0) fail("cl_gamut_clipping_reported");
      else std::printf("OK   cl_gamut_clipping_reported\n");
      // Nominal code conversion must be independent of the CL chroma branch.
      for (int bits : {8, 10, 12, 16}) for (HdrRange range : {HdrRange::Limited, HdrRange::Full}) {
        const double scale = static_cast<double>(1 << (bits-8));
        const double max_code = static_cast<double>((1 << bits)-1);
        const double mid = range == HdrRange::Limited ? 128*scale : .5*max_code;
        const double white = range == HdrRange::Limited ? 235*scale : max_code;
        double y=0, cb=1, cr=1;
        if (!hdr_codes_to_nominal(bits,range,white,mid,mid,y,cb,cr) ||
            std::fabs(y-1.0) > 1e-12 || std::fabs(cb)>1e-12 || std::fabs(cr)>1e-12)
          fail("cl_codes_white_chroma_center");
      }
      std::printf("OK   cl_analytical_vectors_pq_hlg_full_limited\n");
    }

    {
      int y = 0, cb = 0, cr = 0;
      if (!hdr_nominal_to_codes(10, HdrRange::Limited, 1.0, 0.0, 0.0, y, cb, cr) || y != 940 ||
          cb != 512 || cr != 512)
        fail("ref_gamut_codes_white_10_limited");
      else std::printf("OK   ref_gamut_codes_white_10_limited\n");
    }

    {
      VideoFormat fmt_an;
      fmt_an.width = 1;
      fmt_an.height = 1;
      fmt_an.bit_depth = 10;
      fmt_an.chroma = ChromaFormat::YUV444;
      const struct { const char* name; HdrMatrix m; bool smpte240; int ey, eu, ev; } rows[] = {
          {"bt2020nc", HdrMatrix::Bt2020Ncl, false, 113, 485, 478},
          {"bt709", HdrMatrix::Bt709, false, 123, 480, 474},
          {"bt601", HdrMatrix::Bt601, false, 152, 461, 447},
          {"smpte240m", HdrMatrix::Other, true, 134, 473, 467},
      };
      for (const auto& row : rows) {
        Frame extreme;
        extreme.allocate(fmt_an);
        extreme.y.storage[0] = 64;
        extreme.u.storage[0] = 64;
        extreme.v.storage[0] = 512;
        RefRgbGamutClampConfig acfg{};
        acfg.range = HdrRange::Limited;
        acfg.matrix = row.m;
        acfg.smpte240m = row.smpte240;
        if (!ref_gamut_clamp_frame(extreme, fmt_an, acfg).empty() ||
            extreme.y.storage[0] != static_cast<uint16_t>(row.ey) ||
            extreme.u.storage[0] != static_cast<uint16_t>(row.eu) ||
            extreme.v.storage[0] != static_cast<uint16_t>(row.ev)) {
          std::fprintf(stderr, "FAIL ref_gamut_analytic_%s y=%u u=%u v=%u expect %d,%d,%d\n", row.name,
                       extreme.y.storage[0], extreme.u.storage[0], extreme.v.storage[0], row.ey,
                       row.eu, row.ev);
          ++g_fail;
        } else {
          std::printf("OK   ref_gamut_analytic_%s\n", row.name);
        }
      }
    }

    VideoFormat fmt1;
    fmt1.width = 1;
    fmt1.height = 1;
    fmt1.bit_depth = 10;
    fmt1.chroma = ChromaFormat::YUV444;
    Frame in_gamut;
    Frame out_gamut;
    in_gamut.allocate(fmt1);
    out_gamut.allocate(fmt1);
    in_gamut.y.storage[0] = 512;
    in_gamut.u.storage[0] = 512;
    in_gamut.v.storage[0] = 512;
    out_gamut = in_gamut;
    RefRgbGamutClampConfig cfg{};
    cfg.matrix = HdrMatrix::Bt709;
    cfg.range = HdrRange::Full;
    cfg.chroma_loc = HdrChromaLoc::Left;
    if (!ref_gamut_clamp_frame(out_gamut, fmt1, cfg).empty() ||
        out_gamut.y.storage[0] != in_gamut.y.storage[0] ||
        out_gamut.u.storage[0] != in_gamut.u.storage[0] ||
        out_gamut.v.storage[0] != in_gamut.v.storage[0])
      fail("ref_gamut_identity_full_444");
    else std::printf("OK   ref_gamut_identity_full_444\n");

    {
      VideoFormat fmt420;
      fmt420.width = 8;
      fmt420.height = 8;
      fmt420.bit_depth = 10;
      fmt420.chroma = ChromaFormat::YUV420;
      for (HdrChromaLoc loc :
           {HdrChromaLoc::Left, HdrChromaLoc::Center, HdrChromaLoc::TopLeft}) {
        for (HdrChromaUp up : {HdrChromaUp::Bilinear, HdrChromaUp::Nearest}) {
          Frame src;
          Frame dst;
          src.allocate(fmt420);
          dst.allocate(fmt420);
          std::fill(src.y.storage.begin(), src.y.storage.end(), 502);
          std::fill(src.v.storage.begin(), src.v.storage.end(), 512);
          for (int cj = 0; cj < fmt420.chroma_height(); ++cj) {
            for (int ci = 0; ci < fmt420.chroma_width(); ++ci) {
              src.u.ptr()[cj * src.u.stride + ci] = ((ci + cj) % 2 == 0) ? 470 : 554;
            }
          }
          dst = src;
          RefRgbGamutClampConfig sub{};
          sub.matrix = HdrMatrix::Bt709;
          sub.range = HdrRange::Limited;
          sub.chroma_loc = loc;
          sub.chroma_up = up;
          if (!ref_gamut_clamp_frame(dst, fmt420, sub).empty() ||
              dst.y.storage != src.y.storage || dst.u.storage != src.u.storage ||
              dst.v.storage != src.v.storage) {
            std::fprintf(stderr, "FAIL ref_gamut_420_checker_identity loc=%d up=%d\n",
                         static_cast<int>(loc), static_cast<int>(up));
            ++g_fail;
          } else {
            std::printf("OK   ref_gamut_420_checker_identity loc=%s up=%s\n",
                        hdr_chroma_loc_name(loc), hdr_chroma_up_name(up));
          }
        }
      }
    }

    {
      VideoFormat fmt2;
      fmt2.width = 2;
      fmt2.height = 2;
      fmt2.bit_depth = 10;
      fmt2.chroma = ChromaFormat::YUV420;
      Frame dark;
      dark.allocate(fmt2);
      const uint16_t yvals[4] = {64, 502, 502, 502};
      for (int i = 0; i < 4; ++i) dark.y.storage[static_cast<size_t>(i)] = yvals[i];
      dark.u.storage[0] = 300;
      dark.v.storage[0] = 512;
      Frame oracle = dark;
      RefRgbGamutClampConfig clip_cfg{};
      clip_cfg.matrix = HdrMatrix::Bt709;
      clip_cfg.range = HdrRange::Limited;
      clip_cfg.chroma_loc = HdrChromaLoc::Left;
      for (HdrChromaUp up : {HdrChromaUp::Bilinear, HdrChromaUp::Nearest}) {
        Frame trial = dark;
        clip_cfg.chroma_up = up;
        if (!ref_gamut_clamp_frame(trial, fmt2, clip_cfg).empty()) fail("ref_gamut_420_partial_clip_run");
        const int expect_u = 349;
        if (trial.u.storage[0] < expect_u - 2 || trial.u.storage[0] > expect_u + 2) {
          std::fprintf(stderr, "FAIL ref_gamut_420_partial_cb up=%s got=%u expect~%d\n",
                       hdr_chroma_up_name(up), trial.u.storage[0], expect_u);
          ++g_fail;
        } else if (trial.u.storage[0] > 460) {
          fail("ref_gamut_420_partial_cb_4x_bug");
        } else {
          std::printf("OK   ref_gamut_420_partial_cb up=%s u=%u\n", hdr_chroma_up_name(up),
                      trial.u.storage[0]);
        }
      }
      Frame trial = oracle;
      clip_cfg.chroma_up = HdrChromaUp::Bilinear;
      if (!ref_gamut_clamp_frame(trial, fmt2, clip_cfg).empty()) fail("ref_gamut_420_partial_apply");
      if (trial.y.storage[1] != oracle.y.storage[1] || trial.y.storage[2] != oracle.y.storage[2] ||
          trial.y.storage[3] != oracle.y.storage[3])
        fail("ref_gamut_420_partial_unclamped_luma");
      else std::printf("OK   ref_gamut_420_partial_unclamped_luma\n");
    }

    Frame clip_in;
    Frame clip_out;
    clip_in.allocate(fmt1);
    clip_out.allocate(fmt1);
    clip_in.y.storage[0] = 512;
    clip_in.u.storage[0] = 512;
    clip_in.v.storage[0] = 1023;
    clip_out = clip_in;
    cfg.range = HdrRange::Full;
    cfg.matrix = HdrMatrix::Bt709;
    if (!ref_gamut_clamp_frame(clip_out, fmt1, cfg).empty()) fail("ref_gamut_clip_run");
    PsnrFrame exact =
        compute_psnr_frame(clip_out, clip_in, fmt1, static_cast<double>((1 << 10) - 1));
    if (exact.psnr.y >= 1e6) fail("ref_gamut_clip_changed_sample");
    Frame self = clip_out;
    if (!ref_gamut_clamp_frame(self, fmt1, cfg).empty()) fail("ref_gamut_idempotent_run");
    PsnrFrame idem = compute_psnr_frame(self, clip_out, fmt1, static_cast<double>((1 << 10) - 1));
    if (!std::isinf(idem.psnr.y)) fail("ref_gamut_idempotent");
    else std::printf("OK   ref_gamut_clip_and_idempotent\n");

    {
      VideoFormat bad422;
      bad422.width = 1;
      bad422.height = 2;
      bad422.bit_depth = 10;
      bad422.chroma = ChromaFormat::YUV422;
      Frame fr;
      fr.allocate(bad422);
      RefRgbGamutClampConfig gcfg{};
      gcfg.matrix = HdrMatrix::Bt709;
      gcfg.range = HdrRange::Limited;
      const std::string err = ref_gamut_clamp_frame(fr, bad422, gcfg);
      if (err != "422p requires even width") fail("ref_gamut_reject_odd_422w");
      else std::printf("OK   ref_gamut_reject_odd_422w\n");
    }
    {
      VideoFormat bad420;
      bad420.width = 3;
      bad420.height = 2;
      bad420.bit_depth = 10;
      bad420.chroma = ChromaFormat::YUV420;
      Frame fr;
      fr.allocate(bad420);
      RefRgbGamutClampConfig gcfg{};
      gcfg.matrix = HdrMatrix::Bt709;
      gcfg.range = HdrRange::Limited;
      const std::string err = ref_gamut_clamp_frame(fr, bad420, gcfg);
      if (err != "420p requires even width and height") fail("ref_gamut_reject_odd_420");
      else std::printf("OK   ref_gamut_reject_odd_420\n");
    }
    {
      VideoFormat fmt1x1;
      fmt1x1.width = 1;
      fmt1x1.height = 1;
      fmt1x1.bit_depth = 10;
      fmt1x1.chroma = ChromaFormat::YUV444;
      Frame empty;
      RefRgbGamutClampConfig gcfg{};
      gcfg.matrix = HdrMatrix::Bt709;
      gcfg.range = HdrRange::Full;
      const std::string err = ref_gamut_clamp_frame(empty, fmt1x1, gcfg);
      if (err != "luma plane geometry mismatch" && err != "luma plane buffer too small") {
        fail("ref_gamut_reject_empty_frame_buffers");
      } else {
        std::printf("OK   ref_gamut_reject_empty_frame_buffers\n");
      }
    }

    {
      const auto expect_open_fail = [&](const char* name, const VideoFormat& fmt,
                                        const char* needle) {
        YuvReader rd;
        try {
          (void)rd.open("/dev/null", fmt);
          std::fprintf(stderr, "FAIL %s: expected open error\n", name);
          ++g_fail;
        } catch (const std::runtime_error& e) {
          if (std::strstr(e.what(), needle) == nullptr) {
            std::fprintf(stderr, "FAIL %s: %s\n", name, e.what());
            ++g_fail;
          } else {
            std::printf("OK   %s\n", name);
          }
        }
      };
      VideoFormat odd422;
      odd422.width = 1;
      odd422.height = 2;
      odd422.bit_depth = 10;
      odd422.chroma = ChromaFormat::YUV422;
      expect_open_fail("yuv_open_reject_422_odd_w", odd422, "4:2:2 requires even width");
      VideoFormat odd420;
      odd420.width = 3;
      odd420.height = 2;
      odd420.bit_depth = 10;
      odd420.chroma = ChromaFormat::YUV420;
      expect_open_fail("yuv_open_reject_420_odd", odd420, "4:2:0 requires even width and height");
    }

    VideoFormat fmt444;
    fmt444.width = 32;
    fmt444.height = 32;
    fmt444.bit_depth = 10;
    fmt444.chroma = ChromaFormat::YUV444;
    Frame grey_a;
    Frame grey_b;
    grey_a.allocate(fmt444);
    grey_b.allocate(fmt444);
    auto paint = [](Frame& frame, uint16_t ycode, uint16_t chroma) {
      std::fill(frame.y.storage.begin(), frame.y.storage.end(), ycode);
      std::fill(frame.u.storage.begin(), frame.u.storage.end(), chroma);
      std::fill(frame.v.storage.begin(), frame.v.storage.end(), chroma);
    };
    paint(grey_a, 512, 512);
    paint(grey_b, 512, 512);
    Pu21FrameScore same;
    const std::string same_err =
        pu21_score_frame(grey_a, grey_b, fmt444, pq_eff, pq_eff, true, true, true, 1, same);
    if (!same_err.empty() || !std::isinf(same.psnr) || same.mse != 0.0 || std::fabs(same.ssim - 1.0) > 1e-12 ||
        std::fabs(same.msssim - 1.0) > 1e-12) {
      std::fprintf(stderr, "FAIL pu21_identical err=%s psnr=%.6f ssim=%.8f msssim=%.8f\n", same_err.c_str(),
                   same.psnr, same.ssim, same.msssim);
      ++g_fail;
    } else {
      std::printf("OK   pu21_identical\n");
    }
    paint(grey_b, 600, 512);
    double grey_y = 0, grey_cb = 0, grey_cr = 0;
    hdr_codes_to_nominal(10, HdrRange::Limited, 512, 512, 512, grey_y, grey_cb, grey_cr);
    double r0 = 0, g0 = 0, b0 = 0, r1 = 0, g1 = 0, b1 = 0;
    hdr_display_rgb(pq_eff, grey_y, grey_cb, grey_cr, r0, g0, b0);
    hdr_codes_to_nominal(10, HdrRange::Limited, 600, 512, 512, grey_y, grey_cb, grey_cr);
    hdr_display_rgb(pq_eff, grey_y, grey_cb, grey_cr, r1, g1, b1);
    const double pu0 = pu21_encode(0.2627 * r0 + 0.6780 * g0 + 0.0593 * b0);
    const double pu1 = pu21_encode(0.2627 * r1 + 0.6780 * g1 + 0.0593 * b1);
    const double pu_r0 = pu21_encode(r0);
    const double pu_r1 = pu21_encode(r1);
    const double mse = ((pu_r0 - pu_r1) * (pu_r0 - pu_r1)) ;
    const double expect_psnr = 10.0 * std::log10((256.0 * 256.0) / mse);
    const double ssim_c1 = (0.01 * 256.0) * (0.01 * 256.0);
    const double expect_ssim = (2.0 * pu0 * pu1 + ssim_c1) / (pu0 * pu0 + pu1 * pu1 + ssim_c1);
    const int scales = msssim_scales(32, 32);
    double expect_msssim = std::pow(expect_ssim, kMsssimWeight[scales - 1]);
    Pu21FrameScore diff;
    const std::string diff_err =
        pu21_score_frame(grey_a, grey_b, fmt444, pq_eff, pq_eff, true, true, true, 1, diff);
    if (!diff_err.empty()) {
      std::fprintf(stderr, "FAIL pu21_grey_diff %s\n", diff_err.c_str());
      ++g_fail;
    } else {
      expect_near("pu21_psnr_grey", diff.psnr, expect_psnr, 1e-8);
      expect_near("pu21_ssim_grey", diff.ssim, expect_ssim, 1e-10);
      expect_near("pu21_msssim_grey", diff.msssim, expect_msssim, 1e-10);
      expect_near("pu21_psnr_grey_r", diff.psnr_r, expect_psnr, 1e-8);
    }
    {
      Frame tint;
      tint.allocate(fmt444);
      std::fill(tint.y.storage.begin(), tint.y.storage.end(), 560);
      std::fill(tint.u.storage.begin(), tint.u.storage.end(), 470);
      std::fill(tint.v.storage.begin(), tint.v.storage.end(), 590);
      double ty = 0, tcb = 0, tcr = 0, tr = 0, tg = 0, tb = 0;
      hdr_codes_to_nominal(10, HdrRange::Limited, 560, 470, 590, ty, tcb, tcr);
      hdr_display_rgb(pq_eff, ty, tcb, tcr, tr, tg, tb);
      const double er = pu21_encode(r0) - pu21_encode(tr);
      const double eg = pu21_encode(g0) - pu21_encode(tg);
      const double eb = pu21_encode(b0) - pu21_encode(tb);
      Pu21FrameScore chan;
      const std::string chan_err =
          pu21_score_frame(grey_a, tint, fmt444, pq_eff, pq_eff, true, false, false, 1, chan);
      const double pooled = (er * er + eg * eg + eb * eb) / 3.0;
      const double mean_component_psnr = (pu21_psnr_from_mse(er * er) + pu21_psnr_from_mse(eg * eg) +
                                          pu21_psnr_from_mse(eb * eb)) / 3.0;
      if (!chan_err.empty()) {
        std::fprintf(stderr, "FAIL pu21_rgb_components %s\n", chan_err.c_str());
        ++g_fail;
      } else {
        expect_near("pu21_mse_r", chan.mse_r, er * er, 1e-9);
        expect_near("pu21_mse_g", chan.mse_g, eg * eg, 1e-9);
        expect_near("pu21_mse_b", chan.mse_b, eb * eb, 1e-9);
        expect_near("pu21_psnr_r", chan.psnr_r, pu21_psnr_from_mse(er * er), 1e-8);
        expect_near("pu21_psnr_g", chan.psnr_g, pu21_psnr_from_mse(eg * eg), 1e-8);
        expect_near("pu21_psnr_b", chan.psnr_b, pu21_psnr_from_mse(eb * eb), 1e-8);
        expect_near("pu21_psnr_pooled_rgb", chan.psnr, pu21_psnr_from_mse(pooled), 1e-8);
        if (std::fabs(chan.psnr - mean_component_psnr) < 1e-3) {
          fail("pu21_psnr_pooled_not_component_mean");
        } else {
          std::printf("OK   pu21_psnr_pooled_not_component_mean: %.6f vs %.6f\n", chan.psnr,
                      mean_component_psnr);
        }
      }
    }
    HdrEffective hlg_score;
    knobs = HdrKnobs{};
    knobs.peak_set = true;
    knobs.peak_nits = 1000.0;
    hdr_resolve(hlg, knobs, hlg_score);
    Pu21FrameScore hlg_diff;
    if (!pu21_score_frame(grey_a, grey_b, fmt444, hlg_score, hlg_score, true, true, true, 1, hlg_diff).empty() ||
        !(hlg_diff.psnr > 0.0) || std::fabs(hlg_diff.psnr - diff.psnr) < 1e-3) {
      fail("pu21_hlg_differs_from_pq");
    } else {
      std::printf("OK   pu21_hlg_differs_from_pq: %.6f vs %.6f\n", hlg_diff.psnr, diff.psnr);
    }
    Pu21FrameScore crossed;
    if (!pu21_score_frame(grey_a, grey_b, fmt444, pq_eff, hlg_score, true, false, false, 1, crossed).empty() ||
        !(crossed.psnr > 0.0)) {
      fail("pu21_independent_transfers");
    } else {
      std::printf("OK   pu21_independent_transfers: %.6f\n", crossed.psnr);
    }

    VideoFormat fmt420 = fmt444;
    fmt420.chroma = ChromaFormat::YUV420;
    Frame ramp;
    ramp.allocate(fmt420);
    std::fill(ramp.y.storage.begin(), ramp.y.storage.end(), 400);
    std::fill(ramp.v.storage.begin(), ramp.v.storage.end(), 512);
    ramp.u.storage[0] = 100;
    if (ramp.u.storage.size() > 1) ramp.u.storage[1] = 300;
    double cb_left = 0, cr_left = 0, cb_mid = 0, cr_mid = 0;
    pu21_reconstructed_chroma(ramp, fmt420, HdrChromaLoc::Left, HdrChromaUp::Bilinear, 0, 0, cb_left, cr_left);
    pu21_reconstructed_chroma(ramp, fmt420, HdrChromaLoc::Center, HdrChromaUp::Bilinear, 1, 0, cb_mid, cr_mid);
    if (std::fabs(cb_left - 100.0) > 1e-9 || std::fabs(cb_mid - 150.0) > 1e-6) {
      std::fprintf(stderr, "FAIL pu21_chroma_siting left=%.6f mid=%.6f\n", cb_left, cb_mid);
      ++g_fail;
    } else {
      std::printf("OK   pu21_chroma_siting\n");
    }

    PlaneBuffer ssim_a = fill(16, 16, 40);
    PlaneBuffer ssim_b = checker(16, 16, 4, 40, 90);
    std::vector<double> ssim_da(static_cast<size_t>(16) * 16);
    std::vector<double> ssim_db(static_cast<size_t>(16) * 16);
    for (int i = 0; i < 16 * 16; ++i) {
      ssim_da[static_cast<size_t>(i)] = static_cast<double>(ssim_a.storage[static_cast<size_t>(i)]);
      ssim_db[static_cast<size_t>(i)] = static_cast<double>(ssim_b.storage[static_cast<size_t>(i)]);
    }
    const double ssim_int = ssim_mean_scalar(ssim_a.view(), ssim_b.view(), 1023.0, true, 1);
    const double ssim_f = ssim_mean_doubles(ssim_da.data(), 16, ssim_db.data(), 16, 16, 16, 1023.0, true);
    expect_near("pu21_ssim_kernel_matches_scalar", ssim_f, ssim_int, 1e-12);
    PlaneBuffer ms_a = fill(32, 32, 80);
    PlaneBuffer ms_b = checker(32, 32, 3, 80, 140);
    std::vector<double> ms_da(ms_a.storage.begin(), ms_a.storage.end());
    std::vector<double> ms_db(ms_b.storage.begin(), ms_b.storage.end());
    const double ms_int = msssim_plane_scalar(ms_a.view(), ms_b.view(), 1023.0, 1, nullptr);
    const double ms_f = msssim_plane_doubles(ms_da.data(), ms_db.data(), 32, 32, 1023.0, 1);
    expect_near("pu21_msssim_kernel_matches_scalar", ms_f, ms_int, 1e-12);

    Frame psnr_a;
    Frame psnr_b;
    psnr_a.allocate(fmt444);
    psnr_b.allocate(fmt444);
    paint(psnr_a, 400, 512);
    paint(psnr_b, 420, 512);
    const PsnrFrame ordinary = compute_psnr_frame(psnr_a, psnr_b, fmt444, 1023.0);
    Pu21FrameScore alongside;
    pu21_score_frame(psnr_a, psnr_b, fmt444, pq_eff, pq_eff, true, false, false, 1, alongside);
    const PsnrFrame again = compute_psnr_frame(psnr_a, psnr_b, fmt444, 1023.0);
    if (ordinary.psnr.avg != again.psnr.avg || ordinary.mse.avg != again.mse.avg) {
      fail("pu21_does_not_change_psnr");
    } else {
      std::printf("OK   pu21_does_not_change_psnr\n");
    }
  }

  {
    const char* old = std::getenv("PIXVQA_CAMBI_PROFILE");
    const std::string saved = old ? old : "";
    if (pixvqa::cli::set_environment("PIXVQA_CAMBI_PROFILE", "1") == 0) {
      if (!cambi_profile_enabled()) {
        std::fprintf(stderr, "FAIL cambi_profile_enabled with PIXVQA_CAMBI_PROFILE=1\n");
        ++g_fail;
      } else {
        std::printf("OK   cambi_profile_enabled\n");
      }
      pixvqa::cli::set_environment("PIXVQA_CAMBI_PROFILE", old ? saved.c_str() : nullptr);
    }
  }

  // CAMBI reporting: thresholds, type-7 quantiles, severity pooling, CAMBI-Q sign.
  {
    auto check_ord = [&](const char* name, double score, int exp) {
      const int got = cambi_severity_ordinal(score);
      if (got != exp) {
        std::fprintf(stderr, "FAIL %s: got=%d exp=%d\n", name, got, exp);
        ++g_fail;
      } else {
        std::printf("OK   %s: %d\n", name, got);
      }
    };
    check_ord("cambi_sev_boundary_0", 0.0, 0);
    check_ord("cambi_sev_below_1", 0.999999, 0);
    check_ord("cambi_sev_at_1", 1.0, 1);
    check_ord("cambi_sev_at_5", 5.0, 2);
    check_ord("cambi_sev_at_10", 10.0, 3);
    check_ord("cambi_sev_at_20", 20.0, 4);
    expect_near("cambi_q_zero", cambi_q_from_score(0.0), 0.0, 0.0);
    expect_near("cambi_neg_zero_norm", cambi_normalize_score(-0.0), 0.0, 0.0);

    std::vector<double> sorted = {1.0, 2.0, 3.0, 4.0};
    expect_near("cambi_q50_type7", cambi_quantile_type7(sorted, 0.5), 2.5, 1e-12);
    expect_near("cambi_q95_type7", cambi_quantile_type7(sorted, 0.95), 3.85, 1e-12);

    CambiAggregate agg;
    agg.add_frame(0.0);
    agg.add_frame(1.0);
    agg.add_frame(9.0);
    agg.add_frame(20.0);
    agg.set_upstream_pooled(7.5, 4.2, 0.0, 20.0);
    const CambiSeveritySummary sev = agg.severity_summary();
    expect_near("cambi_sev_mean_ord", sev.mean_ordinal, 1.75, 1e-12);
    if (sev.rounded_ordinal != 2 || std::strcmp(sev.rounded_label, "Moderate") != 0 ||
        sev.min_ordinal != 0 || sev.max_ordinal != 4 || std::strcmp(sev.min_label, "Negligible") != 0 ||
        std::strcmp(sev.max_label, "Very-high") != 0) {
      std::fprintf(stderr, "FAIL cambi_sev_rounded: ord=%d label=%s min=%d max=%d\n",
                   sev.rounded_ordinal, sev.rounded_label ? sev.rounded_label : "null",
                   sev.min_ordinal, sev.max_ordinal);
      ++g_fail;
    } else {
      std::printf("OK   cambi_sev_rounded: %d %s min=%d max=%d\n", sev.rounded_ordinal,
                  sev.rounded_label, sev.min_ordinal, sev.max_ordinal);
    }
    const CambiScoreStats qstats = agg.cambi_q_stats();
    expect_near("cambi_q_max_is_neg_min", qstats.max, 0.0, 1e-12);
    expect_near("cambi_q_min_is_neg_max", qstats.min, -20.0, 1e-12);
    if (qstats.harmonic_available) {
      std::fprintf(stderr, "FAIL cambi_q_harmonic_disabled\n");
      ++g_fail;
    } else {
      std::printf("OK   cambi_q_harmonic_disabled\n");
    }
  }

  // QCS on [30, 50]. Expected values are the closed form, not a second call
  // into QcsAccum. +inf contributes 100%, -inf contributes 0%, NaN is omitted.
  {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    auto check = [&](const char* name, std::initializer_list<double> qs, bool want, double exp) {
      QcsAccum acc{30.0, 50.0, 0.0, 0};
      for (double q : qs) acc.add(q);
      if (!want) {
        if (acc.available()) {
          std::fprintf(stderr, "FAIL %s: expected unavailable\n", name);
          ++g_fail;
        } else {
          std::printf("OK   %s: unavailable\n", name);
        }
        return;
      }
      expect_near(name, acc.percent(), exp, 1e-12);
    };
    check("qcs_finite_25", {25.0}, true, 0.0);
    check("qcs_finite_30", {30.0}, true, 0.0);
    check("qcs_finite_35", {35.0}, true, 25.0);
    check("qcs_finite_40", {40.0}, true, 50.0);
    check("qcs_finite_45", {45.0}, true, 75.0);
    check("qcs_finite_50", {50.0}, true, 100.0);
    check("qcs_finite_55", {55.0}, true, 100.0);
    check("qcs_finite_70", {70.0}, true, 100.0);
    check("qcs_A_35_posinf", {35.0, inf}, true, 62.5);
    check("qcs_B_all_posinf", {inf, inf, inf}, true, 100.0);
    check("qcs_C_35_55", {35.0, 55.0}, true, 62.5);
    check("qcs_D_mixed_posinf", {25.0, 40.0, 70.0, inf}, true, 62.5);
    check("qcs_E_40_neginf", {40.0, -inf}, true, 25.0);
    check("qcs_F_perm_D", {inf, 70.0, 25.0, 40.0}, true, 62.5);
    check("qcs_G_all_nan", {nan, nan}, false, 0.0);
    check("qcs_nan_mixed", {40.0, nan}, true, 50.0);
  }

  // VMAF default band [70, 100]. A score above 100 is kept and contributes
  // 100% at this upper bound. The same closed form, not a second formula.
  {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    auto check = [&](const char* name, std::initializer_list<double> qs, bool want, double exp) {
      QcsAccum acc{70.0, 100.0, 0.0, 0};
      for (double q : qs) acc.add(q);
      if (!want) {
        if (acc.available()) {
          std::fprintf(stderr, "FAIL %s: expected unavailable\n", name);
          ++g_fail;
        } else {
          std::printf("OK   %s: unavailable\n", name);
        }
        return;
      }
      expect_near(name, acc.percent(), exp, 1e-12);
    };
    check("qcs_vmaf_60", {60.0}, true, 0.0);
    check("qcs_vmaf_70", {70.0}, true, 0.0);
    check("qcs_vmaf_85", {85.0}, true, 50.0);
    check("qcs_vmaf_100", {100.0}, true, 100.0);
    check("qcs_vmaf_105", {105.0}, true, 100.0);
    check("qcs_vmaf_110", {110.0}, true, 100.0);
    check("qcs_vmaf_above_posinf", {110.0, inf}, true, 100.0);
    check("qcs_vmaf_mixed_above", {60.0, 85.0, 110.0}, true, 50.0);
    check("qcs_vmaf_nan_above", {110.0, nan}, true, 100.0);
    // Upper bound past the score: 110 is not clipped to 100 before the formula.
    QcsAccum wide{70.0, 120.0, 0.0, 0};
    wide.add(110.0);
    expect_near("qcs_vmaf_110_on_70_120", wide.percent(), 80.0, 1e-12);
  }

  if (g_fail) {
    std::fprintf(stderr, "%d selftests failed\n", g_fail);
    return 1;
  }
  std::printf("All selftests passed\n");
  return 0;
}
