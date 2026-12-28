#pragma once

#include "pixvqa/cambi.hpp"
#include "pixvqa/cambi_report.hpp"

#include <vector>

namespace pixvqa {

struct CambiWindowCollector {
  int window_frames = 0;
  int frame_lo = 0;
  int window_count = 0;
  std::vector<double> scores;

  void begin_window(int global_index);
  void add_score(double score);
  bool full() const { return window_count >= window_frames; }
  void clear_window();
};

// Build aggregate from bounded window scores and libvmaf pooled stats.
void cambi_window_summarize(CambiMeter& meter, const CambiWindowCollector& window,
                            CambiAggregate& agg_out);

void cambi_emit_window(CambiMeter& meter, CambiWindowCollector& window, int frame_hi, bool partial,
                       CambiProfileTimings* profile);

}  // namespace pixvqa