#include "pixvqa/hdr.hpp"
#include "hlg_validation.hpp"

namespace {
using namespace pixvqa;
struct Hlg : HdrRgb48 {
  Hlg(int peak, double gamma) : HdrRgb48(HdrTransfer::Hlg, peak, gamma) {}
};
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  const HdrRgb48 pq(HdrTransfer::Pq, 600, 1.0);
  for (int i = 0; i <= 65535; ++i) {
    const HdrRgb48::Codes pixel{{uint16_t(i), uint16_t(65535 - i), uint16_t(i * 8191)}};
    if (pq.pq(pixel) != pixel ||
        std::abs(pq.display(pixel)[0] - hlg_validation::pq_light(i / 65535.0)) > 1e-8) {
      throw std::runtime_error("native PQ must survive exactly");
    }
  }
  const auto custom = Hlg(1000, 1.0).display({0, 32768, 0});
  if (std::abs(custom[1] - 1000 * hlg_validation::scene(32768)) > 1e-5) {
    throw std::runtime_error("explicit gamma ignored");
  }
  // An overridden gamma can produce out-of-range color components. The
  // display-light interface preserves these until the PQ encoding boundary.
  const Hlg bright(10000, 0.5);
  const HdrRgb48::Codes red{{65535, 0, 0}};
  if (bright.display(red)[0] <= 10000 || bright.pq(red) != red) {
    throw std::runtime_error("HLG highlight should saturate only at PQ output");
  }
  return hlg_validation::run<Hlg>(argv[1], 1.e-7);
}
