#pragma once

#include <cstddef>
#include <limits>

namespace pixvqa::cambi_cuda_geometry {

constexpr int kBaselineTileRows = 128;
constexpr int kTunedTileRows = 32;
constexpr int kPqUhdTileRows = 64;

// Prime's measured HD/UHD geometries only. Keep existing behavior elsewhere
// and never make a format ineligible solely due to the faster scratch layout.
constexpr int default_tile_rows(int width, int height, std::size_t tuned_bytes,
                                std::size_t budget,
                                std::size_t pq_uhd_bytes = std::numeric_limits<std::size_t>::max()) {
  const bool measured = (width == 1920 && height == 1080) ||
                        (width == 3840 && height == 2160);
  if (measured && tuned_bytes <= budget) return kTunedTileRows;
  // UHD PQ's wider histogram can exceed the 32-row scratch budget.
  // Use the qualified intermediate geometry only if it fits the budget.
  if (width == 3840 && height == 2160 && pq_uhd_bytes <= budget)
    return kPqUhdTileRows;
  return kBaselineTileRows;
}

}  // namespace pixvqa::cambi_cuda_geometry
