#pragma once

#include "resources.hpp"
#ifdef PIXVQA_HAS_VMAF
#include "pixvqa/vmaf.hpp"
#endif

#include <cstdint>
#include <string>

namespace pixvqa {

struct AutoVmafModel {
  std::string id, relative, path, error;
};

inline bool vmaf_geometry(int w, int h) {
  return (w == 1920 && h == 1080) || (w == 3840 && h == 2160);
}

// Both callers resolve input metadata first. PQ here describes actual PQ
// samples. An HLG stream qualifies only after the frame worker transforms it.
inline AutoVmafModel resolve_auto_vmaf_model(bool pq, int w, int h, int num, int den,
                                               const std::string& distance = "auto") {
  AutoVmafModel model;
  if (!vmaf_geometry(w, h)) {
    model.error = "vmaf-needs-1080p-or-2160p";
    return model;
  }
  if (num <= 0 || den <= 0) {
    model.error = "unknown-cadence";
    return model;
  }
  const bool hfr = static_cast<int64_t>(num) > 30LL * den;
  std::string family = pq ? "hdr_vmaf_v1.1.8" : "vmaf_v1.0.16";
  if (hfr) family += "_hfr";
  if (distance != "auto" && distance != "3h" && distance != (h == 2160 ? "1.5h" : "5h")) {
    model.error = "vmaf-distance-for-resolution";
    return model;
  }
  if (h == 2160) model.id = family + (distance == "3h" ? "_3d0h_2160" : "_1d5h_2160");
  else model.id = family + (distance == "5h" ? "_5d0h" : "_3d0h");
  model.relative = (pq ? "model/" + family + "/" : "model/") + model.id + ".json";
  model.path = resources::locate_beside_executable(model.relative);
  if (model.path.empty()) {
    model.error = "missing-vmaf-model";
    return model;
  }
#ifdef PIXVQA_HAS_VMAF
  try {
    if (!vmaf_model_matches(model.path, model.id)) model.error = "invalid-vmaf-model";
  } catch (const std::exception&) {
    model.error = "invalid-vmaf-model";
  }
#endif
  return model;
}

}  // namespace pixvqa
