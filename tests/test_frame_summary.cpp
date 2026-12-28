#include "frame_sequence.hpp"

static void test_metric_contracts() {
  using fipc::contract;
  using fipc::require;
  for (const auto& metric : fipc::metric_contracts()) {
    require(fipc::find_metric(metric.name) == &metric, "duplicate metric");
    require(!metric.accepts(NAN) && !metric.accepts(INFINITY), "nonfinite numeric score");
  }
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
  sequence.accept("cvqa-hdr-nr", "right");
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
}
