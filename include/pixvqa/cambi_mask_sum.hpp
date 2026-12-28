#pragma once
#include <cstdint>

namespace pixvqa::cambi_mask {
#ifdef __CUDACC__
#define CAMBI_MASK_HD __host__ __device__
#else
#define CAMBI_MASK_HD
#endif
constexpr int kPad=3;
CAMBI_MASK_HD inline uint16_t row_sum(const uint16_t* src,int w,int x,int y) {
  unsigned sum=0;
  for(int dx=-kPad;dx<=kPad;++dx) if(x+dx>=0 && x+dx<w) sum+=src[y*w+x+dx];
  return static_cast<uint16_t>(sum);
}
CAMBI_MASK_HD inline uint16_t col_sum(const uint16_t* rows,int w,int h,int x,int y) {
  unsigned sum=0;
  for(int dy=-kPad;dy<=kPad;++dy) if(y+dy>=0 && y+dy<h) sum+=rows[(y+dy)*w+x];
  return static_cast<uint16_t>(sum);
}
#undef CAMBI_MASK_HD
} // namespace pixvqa::cambi_mask
