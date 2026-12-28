// CPU-only tests for the pure rank-state logic shared by the CUDA candidate.
#include "pixvqa/cambi_radix_select.hpp"
#include "pixvqa/cambi_mask_sum.hpp"
#include "pixvqa/cambi_cuda_geometry.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using pixvqa::cambi_radix::State;
using pixvqa::cambi_radix::matches;
using pixvqa::cambi_radix::select_digit;

static size_t cases=0;

static void check(const std::vector<uint32_t>& keys, unsigned k) {
  State state{0,k,0,0};
  for (int shift=24;shift>=0;shift-=8) {
    std::array<uint32_t,256> hist{};
    if (!state.done)
      for (auto key:keys) if (matches(key,state,shift)) ++hist[(key>>shift)&255];
    select_digit(state,hist.data(),shift);
  }
  auto sorted=keys;
  std::sort(sorted.begin(),sorted.end(),std::greater<uint32_t>());
  assert(state.done && !state.error);
  assert(state.prefix==sorted[k-1]);
  const auto greater=std::count_if(keys.begin(),keys.end(),[&](auto x){return x>state.prefix;});
  const auto equal=std::count(keys.begin(),keys.end(),state.prefix);
  assert(greater+state.rank==k && state.rank<=equal && state.rank>0);
  // Reconstruct exactly the multiset selected by the GPU reduction.
  std::vector<uint32_t> selected;
  for(auto key:keys) if(key>state.prefix) selected.push_back(key);
  selected.insert(selected.end(),state.rank,state.prefix);
  std::sort(selected.begin(),selected.end(),std::greater<uint32_t>());
  assert(std::equal(selected.begin(),selected.end(),sorted.begin(),sorted.begin()+k));
  ++cases;
}
int main() {
  using pixvqa::cambi_cuda_geometry::default_tile_rows;
  constexpr size_t budget = 512u * 1024u * 1024u;
  static_assert(default_tile_rows(1920,1080,budget-1,budget)==32);
  static_assert(default_tile_rows(3840,2160,budget,budget)==32);
  static_assert(default_tile_rows(3840,2160,budget+1,budget)==128);
  static_assert(default_tile_rows(3840,2160,budget+1,budget,budget)==64);
  static_assert(default_tile_rows(3840,2160,budget+1,budget,budget+1)==128);
  static_assert(default_tile_rows(3840,2160,budget,budget,budget)==32);
  static_assert(default_tile_rows(1920,1080,budget+1,budget,budget)==128);
  static_assert(default_tile_rows(1920,1080,budget+1,budget)==128);
  static_assert(default_tile_rows(1280,720,0,budget)==128);
  static_assert(default_tile_rows(4096,2160,0,budget)==128);
  static_assert(default_tile_rows(7680,4320,0,budget)==128);
  static_assert(default_tile_rows(1080,1920,0,budget)==128);
  std::cout<<"PASS measured HD/UHD tile defaults and memory-budget fallback\n";
  std::mt19937 rng(20261213);
  for (auto keys:std::vector<std::vector<uint32_t>>{{0},{0,0,0},{1,0,1,0,1},
      {0x3f800000,0x3f800000,0x40000000,0,0,0},
      {0x00000001,0x007fffff,0x00800000,0x7f7fffff,0,0x3f000000}}) {
    for(unsigned k=1;k<=keys.size();++k) check(keys,k);
  }
  for(unsigned rep=0;rep<500;++rep) {
    unsigned n=1+rng()%500;
    std::vector<uint32_t> keys(n);
    for(auto& key:keys) {
      switch(rep%4) {
      case 0:key=(rng()%3)?0:0x3f800000;break;
      case 1:key=rng()%0x7f800000;break; // all finite positive bit patterns
      case 2:key=(rng()%4096)*0x10000u;break; // ties / repeated prefixes
      default:key=(rng()%2)?0:0x40000000u+(rng()%32);break;
      }
    }
    for(unsigned k:{1u,n,std::max(1u,unsigned(.6*n)),unsigned(1+rng()%n)}) check(keys,k);
  }
  unsigned mask_cases=0;
  for(int h:{1,2,6,7,8,19,128}) for(int w:{1,2,6,7,8,21,137}) {
    std::vector<uint16_t> deriv(w*h), rows(w*h);
    for(auto& x:deriv) x=rng()%2;
    for(int y=0;y<h;++y) for(int x=0;x<w;++x)
      rows[y*w+x]=pixvqa::cambi_mask::row_sum(deriv.data(),w,x,y);
    for(int y=0;y<h;++y) for(int x=0;x<w;++x) {
      unsigned expected=0;
      for(int yy=std::max(0,y-3);yy<std::min(h,y+4);++yy)
        for(int xx=std::max(0,x-3);xx<std::min(w,x+4);++xx) expected+=deriv[yy*w+xx];
      assert(pixvqa::cambi_mask::col_sum(rows.data(),w,h,x,y)==expected);
      ++mask_cases;
    }
  }
  std::cout<<"PASS clipped spatial sum across "<<mask_cases<<" CPU mask pixels\n";
  std::cout<<"PASS exact threshold and tie multiset across "<<cases<<" CPU rank cases\n";
}
