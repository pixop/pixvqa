// Fault injection after the pinned libvmaf registration consumed the caller's
// options. Use the real pinned API; GNU ld wraps only the call boundary.
#include "pixvqa/cambi.hpp"
#include <libvmaf/libvmaf.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace {
bool injected = false;
bool after_transfer = false;
int stale_frees = 0;
}

extern "C" int __real_vmaf_use_feature(VmafContext*, const char*, VmafFeatureDictionary*);
extern "C" int __real_vmaf_feature_dictionary_free(VmafFeatureDictionary**);

extern "C" int __wrap_vmaf_use_feature(VmafContext* ctx, const char* name,
                                       VmafFeatureDictionary* opts) {
  const int rc = __real_vmaf_use_feature(ctx, name, opts);
  if (!injected) {
    if (rc != 0 || !opts || std::string(name) != "cambi") std::abort();
    injected = after_transfer = true;
    return -EIO;  // Simulate an error at the post-consumption registration boundary.
  }
  return rc;
}

extern "C" int __wrap_vmaf_feature_dictionary_free(VmafFeatureDictionary** opts) {
  if (after_transfer) {
    // Detect rather than actually dereference the stale pointer.
    ++stale_frees;
    return 0;
  }
  return __real_vmaf_feature_dictionary_free(opts);
}

int main() {
  using namespace pixvqa;
  VideoFormat fmt{216, 216, 10, ChromaFormat::YUV420};
  bool expected_error = false;
  {
    CambiMeter meter;
    try {
      meter.start(fmt, 1, CambiMode::Deferred, false, CambiEotf::Pq);
    } catch (const std::runtime_error& ex) {
      expected_error = std::string(ex.what()).find("vmaf_use_feature cambi failed") != std::string::npos;
    }
  }  // Real context with registered feature is safely destroyed.
  after_transfer = false;
  if (!injected || !expected_error || stale_frees) {
    std::fprintf(stderr, "post-transfer failure: injected=%d error=%d stale frees=%d\n",
                 injected, expected_error, stale_frees);
    return 1;
  }
  // Real successful PQ registration after the injected failure.
  CambiMeter next;
  next.start(fmt, 1, CambiMode::Deferred, false, CambiEotf::Pq);
  std::puts("PASS CAMBI PQ post-transfer registration failure and clean retry");
}
