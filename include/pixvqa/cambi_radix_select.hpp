#pragma once
#include <cstdint>

// Exact descending radix selection of non-negative finite IEEE-754 float keys.
// Each histogram covers only the current prefix, excluding exact zero keys.
// The first pass can finish immediately when K exceeds the positive count.
// rank is 1-based within the chosen bin; after the last digit it is the
// required multiplicity of the threshold value, including exact ties.
namespace pixvqa::cambi_radix {
struct State {
  std::uint32_t prefix;
  std::uint32_t rank;
  std::uint32_t done;
  std::uint32_t error;
};

#ifdef __CUDACC__
#define CAMBI_RADIX_HD __host__ __device__
#else
#define CAMBI_RADIX_HD
#endif

CAMBI_RADIX_HD inline bool matches(std::uint32_t key, State state, unsigned shift) {
  return key != 0u && (shift == 24u || (key >> (shift+8u)) == (state.prefix >> (shift+8u)));
}

CAMBI_RADIX_HD inline void select_digit(State& s, const std::uint32_t* histogram, unsigned shift) {
  if (s.done) return;
  for (int b=255;b>=0;--b) {
    const auto count = histogram[b];
    if (s.rank <= count) {
      s.prefix |= static_cast<std::uint32_t>(b) << shift;
      if (shift == 0) s.done = 1;
      return;
    }
    s.rank -= count;
  }
  // Only the initial pass excludes values that could still be required:
  // exact zeros. Subsequent missing ranks signal an invariant failure.
  s.done = 1;
  if (shift != 24) s.error = 1;
  else s.prefix = 0;
}

#undef CAMBI_RADIX_HD
} // namespace pixvqa::cambi_radix
