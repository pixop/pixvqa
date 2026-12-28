#pragma once
#include "pixvqa/cambi_radix_select.hpp"
#include <cub/block/block_reduce.cuh>

namespace pixvqa::cambi_cuda_radix {
constexpr int kThreads=256;
constexpr int kMaxBlocks=512;
struct Partial { double sum; unsigned greater; };
struct Add {
  __device__ Partial operator()(Partial a, Partial b) const {
    return {a.sum+b.sum,a.greater+b.greater};
  }
};

__global__ void init(cambi_radix::State* state, unsigned topk) {
  *state = {0u,topk,0u,0u};
}

__global__ void histogram(const float* values, int n, const cambi_radix::State* state,
                          unsigned shift, unsigned* counts) {
  const auto s = *state;
  if (s.done) return;
  __shared__ unsigned local[256];
  local[threadIdx.x]=0;
  __syncthreads();
  // Positive float bit patterns are monotonically ordered. Each active
  // lane contributes exactly one count; group equal digits per warp.
  for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=gridDim.x*blockDim.x) {
    const unsigned key=__float_as_uint(values[i]);
    if (cambi_radix::matches(key,s,shift)) {
      const unsigned d=(key>>shift)&255u;
      const unsigned group=__match_any_sync(__activemask(),d);
      if ((threadIdx.x&31)==__ffs(group)-1) atomicAdd(local+d,__popc(group));
    }
  }
  __syncthreads();
  const unsigned count=local[threadIdx.x];
  if (count) atomicAdd(counts+threadIdx.x,count);
}

__global__ void choose(cambi_radix::State* state, const unsigned* counts, unsigned shift) {
  cambi_radix::select_digit(*state,counts,shift);
}

__global__ void reduce_gt(const float* values, int n, const cambi_radix::State* state,
                          Partial* partial) {
  const auto threshold=state->prefix;
  Partial value{0.0,0u};
  for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=gridDim.x*blockDim.x) {
    const auto key=__float_as_uint(values[i]);
    if (key>threshold) {
      value.sum+=static_cast<double>(values[i]);
      ++value.greater;
    }
  }
  using Reduce=cub::BlockReduce<Partial,kThreads>;
  __shared__ typename Reduce::TempStorage tmp;
  const Partial result=Reduce(tmp).Reduce(value,Add{});
  if (threadIdx.x==0) partial[blockIdx.x]=result;
}

__global__ void finalize(const Partial* partial, int blocks, int topk,
                         const cambi_radix::State* state, double* pool) {
  Partial value{0.0,0u};
  for (int i=threadIdx.x; i<blocks; i+=blockDim.x) {
    value.sum+=partial[i].sum;
    value.greater+=partial[i].greater;
  }
  using Reduce=cub::BlockReduce<Partial,kThreads>;
  __shared__ typename Reduce::TempStorage tmp;
  const Partial result=Reduce(tmp).Reduce(value,Add{});
  if (threadIdx.x==0) {
    if (state->error || !state->done || result.greater + state->rank != unsigned(topk)) {
      *pool=nan("");
    } else {
      // Include only the necessary number of threshold ties.
      *pool=(result.sum + double(state->rank)*double(__uint_as_float(state->prefix)))/double(topk);
    }
  }
}
} // namespace pixvqa::cambi_cuda_radix
