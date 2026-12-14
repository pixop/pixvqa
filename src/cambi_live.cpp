#include "pixvqa/cambi_live.hpp"

#include <chrono>
#include <stdexcept>

namespace pixvqa {

void CambiWindowCollector::begin_window(int global_index) {
  frame_lo = global_index;
  window_count = 0;
  scores.clear();
}

void CambiWindowCollector::add_score(double score) {
  scores.push_back(score);
  ++window_count;
}

void CambiWindowCollector::clear_window() { window_count = 0; scores.clear(); }

void cambi_window_summarize(CambiMeter& meter, const CambiWindowCollector& window,
                            CambiAggregate& agg_out) {
  agg_out.clear();
  for (double score : window.scores) agg_out.add_frame(score);
  CambiSummary pooled{};
  if (!meter.pool_submitted(pooled)) {
    throw std::runtime_error("CAMBI window pooling failed");
  }
  agg_out.set_upstream_pooled(pooled.mean, pooled.harmonic_mean, pooled.min, pooled.max);
}

void cambi_emit_window(CambiMeter& meter, CambiWindowCollector& window, int frame_hi,
                       bool partial, CambiProfileTimings* profile) {
  if (window.window_count <= 0) return;
  CambiAggregate agg;
  cambi_window_summarize(meter, window, agg);
  const auto t_print = std::chrono::steady_clock::now();
  print_cambi_window_summaries(window.frame_lo, frame_hi, partial, agg, meter.meta().eotf == "bt1886");
  std::fflush(stdout);
  if (profile) {
    profile->report_sec +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_print).count();
  }
  const auto t_reset = std::chrono::steady_clock::now();
  meter.restart_context();
  if (profile) profile->reset_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_reset).count();
  window.clear_window();
}

}  // namespace pixvqa