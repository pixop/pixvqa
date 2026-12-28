// Copyright 2016-2020 Netflix, Inc. (upstream CAMBI).
// Derived from libvmaf commit 74f930d17de8c58e7c2ce55e2b897b0030ebd8ef.
// Licensed under the BSD+Patent License: https://opensource.org/licenses/BSDplusPatent
// See THIRD_PARTY_NOTICES.md for upstream provenance and license.
// CUDA port of pinned libvmaf histogram updates, parallel over column and row tile.
#pragma once
#include "cambi_cuda_device.cuh"

namespace pixvqa::cambi_cuda_col {

__device__ inline void change(uint16_t* hist, int w, int base, int bins, uint16_t v, int diff) {
  const int b = int(v) - base;
  if (b >= 0 && b < bins) hist[b*w] += diff;
}
__device__ inline void window_change(uint16_t* hist, int w, int base, int bins,
                                     const uint16_t* image, const uint16_t* mask,
                                     int left, int right, int row, int diff) {
  for(int x=left; x<right; ++x) {
    const int i=row*w+x;
    if(mask[i]) change(hist,w,base,bins,image[i],diff);
  }
}
template<int TileRows>
__global__ void column_scores_kernel(const uint16_t* image, int stride, const uint16_t* mask,
                                    float* c_values, uint16_t* hist_cols, CambiNativeParams params,
                                    int width, int height) {
  const int col=blockIdx.x*blockDim.x+threadIdx.x;
  const int row0=blockIdx.y*TileRows;
  if(col>=width || row0>=height) return;
  const int pad=params.window_size>>1;
  const int base=params.v_band_base, bins=params.v_band_size;
  const int left=cambi_cuda_dev::imax(col-pad,0), right=cambi_cuda_dev::imin(col+pad+1,width);
  const int end=cambi_cuda_dev::imin(row0+TileRows,height);
  uint16_t* hist=hist_cols+(size_t(blockIdx.y)*bins*width)+col;
  for(int b=0;b<bins;++b) hist[b*width]=0;
  for(int row=cambi_cuda_dev::imax(row0-pad,0); row<height && row<=row0+pad; ++row)
    window_change(hist,width,base,bins,image,mask,left,right,row,+1);
  for(int row=row0;row<end;++row){
    if(row>row0){
      const int sub=row-pad-1, add=row+pad;
      if(sub>=0 && add<height){
        // Only skip a pair when both samples and mask values match.
        for(int x=left;x<right;++x){
          const int i=sub*stride+x,j=add*stride+x;
          if(mask[i]==mask[j] && (!mask[i] || image[i]==image[j])) continue;
          if(mask[i]) change(hist,width,base,bins,image[i],-1);
          if(mask[j]) change(hist,width,base,bins,image[j],+1);
        }
      }else{
        if(sub>=0) window_change(hist,width,base,bins,image,mask,left,right,sub,-1);
        if(add<height) window_change(hist,width,base,bins,image,mask,left,right,add,+1);
      }
    }
    const int i=row*stride+col;
    c_values[row*width+col]=mask[i] ? cambi_cuda_dev::c_value_pixel_col(
        hist, static_cast<uint16_t>(image[i]+params.num_diffs), params,
        static_cast<uint16_t>(base+params.num_diffs), bins, width) : 0.0f;
  }
}
} // namespace pixvqa::cambi_cuda_col
