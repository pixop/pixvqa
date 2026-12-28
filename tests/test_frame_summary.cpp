#include "frame_sequence.hpp"

// Deliberately link without a model or transport. Formatting a finalized
// CVQA result must leave the result intact, even on a second read.
int main() {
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
