#include "frame_sequence.hpp"
#include "pixvqa/metric_inputs.hpp"

static void test_metric_contracts() {
  using fipc::contract;
  using fipc::require;
  for (const auto& metric : fipc::metric_contracts()) {
    require(fipc::find_metric(metric.name) == &metric, "duplicate metric");
    require(metric.independent() == (metric.side.key != nullptr), "incomplete side negotiation");
    require(metric.side.minimum > 0, "missing sample minimum");
    if (metric.input == fipc::MetricContract::Pair) {
      const std::string key = metric.size_key;
      require(key == "psnr" || key == "ssim" || key == "msssim", "unknown READY geometry profile");
    }
    require(metric.label && *metric.label, "missing display name");
    if (metric.preload.minor) {
      require(metric.side.asset || metric.signal == fipc::MetricContract::DisplayRgb, "missing preload reply");
      require(!metric.preload.per_side || metric.independent(), "paired model requested individual sides");
    }
    require((metric.reply == fipc::MetricContract::Clamped) == fipc::pu21(metric.name), "wrong clamp layout");
    require(!metric.accepts(NAN) && !metric.accepts(INFINITY), "nonfinite numeric score");
  }
  fipc::Picture picture;
  picture.transfer = "hlg";
  require(contract("psnr").effective(picture) == "hlg" && contract("xpsnr").effective(picture) == "hlg", "source transfer");
  require(contract("vmaf").effective(picture) == "pq" && contract("cambi").effective(picture) == "pq" &&
          contract("cvqa-hdr-nr").effective(picture) == "pq", "HLG rendering");
  require(contract("cvvdp").effective(picture, "standard_hdr_hlg") == "hlg" &&
          contract("cvvdp").effective(picture, "standard_hdr_pq") == "pq", "display transfer");
  require(contract("hdr-chipqa").effective(picture) == "hlg" &&
          picture.transfer == contract("hdr-chipqa").side.experimental_transfer, "experimental HLG");
  require(contract("vmaf").frame_estimate && contract("cvqa-hdr-nr").frame_estimate &&
          !contract("cvvdp").frame_estimate && !contract("cambi").frame_estimate, "single-frame semantics");
  const auto* unit = contract("cvvdp").unit();
  require(unit && std::string(unit) == "JOD" && !contract("vmaf").unit(), "score units");
  require(pixvqa::vmaf_geometry(1920, 1080) && pixvqa::vmaf_geometry(3840, 2160) &&
          !pixvqa::vmaf_geometry(1920, 1079), "scoring dimensions");

  require(pixvqa::depth_8_or_10(8) == 8 && pixvqa::depth_8_or_10(16) == 10, "wire depth conversion");
  const auto frames = fipc::sampling(contract("hdr-chipqa"), {}, {});
  const auto windows = fipc::sampling(contract("simplevqa"), {}, {true, 32});
  const auto samples = fipc::sampling(contract("cvqa-hdr-nr"), {30}, {});
  require(frames.count(65) == 65 && frames.minimum == 5, "pooled frame count");
  require(windows.count(65) == 2 && windows.minimum == 1, "window count");
  require(samples.count(65) == 2 && samples.minimum == 2, "calibrated sample count");
  require(!fipc::find_metric("unknown") && !fipc::supports_qcs("unknown", true), "unknown metric");
  require(contract("psnr").allows_perfect() && !contract("psnr").accepts(-1) &&
          contract("pu21-psnr").accepts(-1), "PSNR domains");
  require(!contract("ssim").accepts(1.01) && !contract("cvvdp").accepts(10.01), "score limits");
  require(contract("vmaf").accepts(105) && contract("simplevqa").accepts(0.9), "QCS bounds clipped a score");
  require(contract("cambi").lower_is_better() && !contract("cambi").accepts(-1) &&
          !fipc::supports_qcs("cambi", true), "banding semantics");
}

// Deliberately link without a model or transport. Formatting a finalized
// CVQA result must leave the result intact, even on a second read.
int main() {
  test_metric_contracts();

  const fipc::Record begin{"BEGIN", {{"qcs", "on"}, {"ranges", "none"}, {"fps-num", "30"},
                                     {"fps-den", "1"}, {"tick-us", "1"}, {"cvqa-interval", "1"}}};
  pixvqa::FrameSequence sequence(begin, {"cvqa-hdr-nr"});
  auto& metric = sequence.accept("cvqa-hdr-nr", "left");
  // Register another metric before using the first accumulator.
  auto& partial = sequence.accept("cvqa-hdr-nr", "right");
  metric.add(15, 4);
  metric.add(45, 6);
  metric.pool.value = "5";
  metric.pool.raw = "0.5";
  metric.pool.metadata = {{"estimated-mos", "3.25"}};

  const auto first = sequence.summary("1", 60, metric);
  const auto second = sequence.summary("1", 60, metric);
  fipc::require(!first.failed && !second.failed && first.fields == second.fields, "unstable summary");
  const fipc::Record result{"SUMMARY", {second.fields.begin(), second.fields.end()}};
  fipc::require(result.get("raw") == "0.5" && result.get("value") == "5" &&
                result.get("estimated-mos") == "3.25", "missing pool data");

  // A midpoint may already have reached the client when pooling fails.
  partial.add(15, 4);
  partial.pool.failure = "irregular-cadence";
  const auto failed = sequence.summary("1", 60, partial);
  const fipc::Record info{"SUMMARY", {failed.fields.begin(), failed.fields.end()}};
  fipc::require(failed.failed && info.get("samples") == "1" && info.get("excluded") == "1" &&
                info.get("value") == "none", "lost valid midpoint");

  // A deferred metric has the entire trace available before sending it.
  for (const auto* name : {"vmaf", "xpsnr", "cvvdp"}) {
    auto& delayed = sequence.accept(name);
    delayed.pool.failure = "irregular-cadence";
    fipc::require(sequence.summary("1", 2, delayed).failed, "missing failure");
    delayed.add(0, 4);
    try {
      sequence.summary("1", 2, delayed);
    } catch (const std::runtime_error&) {
      continue;
    }
    throw std::runtime_error("partial deferred trace accepted");
  }
}
