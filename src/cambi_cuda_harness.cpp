// Opt-in CUDA CAMBI qualification harness, not a public metric backend.
#include "pixvqa/cuda_cambi.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <cmath>

static void ck(cudaError_t r) {
  if (r != cudaSuccess) throw std::runtime_error(cudaGetErrorString(r));
}
int main(int argc, char** argv) {
  if (argc != 6 && argc != 7) {
    std::fprintf(stderr, "usage: %s raw.yuv width height bits frame_count [bt1886|pq]\n", argv[0]); return 2;
  }
  try {
    const std::string tf = argc == 7 ? argv[6] : "bt1886";
    if (tf != "bt1886" && tf != "pq") throw std::runtime_error("invalid EOTF");
    const auto eotf = tf == "pq" ? pixvqa::CambiEotf::Pq : pixvqa::CambiEotf::Bt1886;
    pixvqa::VideoFormat fmt{};
    fmt.width=std::stoi(argv[2]); fmt.height=std::stoi(argv[3]);
    fmt.bit_depth=std::stoi(argv[4]); fmt.chroma=pixvqa::ChromaFormat::YUV420;
    int n=std::stoi(argv[5]);
    if (n<1 || n>3 || fmt.width%2 || fmt.height%2) throw std::runtime_error("bounded even-size fixture only");
    const size_t pix=size_t(fmt.width)*fmt.height;
    std::ifstream f(argv[1],std::ios::binary);
    if(!f) throw std::runtime_error("cannot open fixture");
    std::vector<uint16_t> y(pix), got(pix);
    std::vector<uint8_t> bytes(pix);
    size_t free_mem,total_mem;
    ck(cudaMemGetInfo(&free_mem,&total_mem));
    if(free_mem < (5ull<<30)) throw std::runtime_error("need at least 5 GiB free");
    pixvqa::cuda_cambi_prepare(fmt,eotf);
    const bool pipeline=pixvqa::cuda_cambi_pipeline_enabled();
    const size_t resident_scratch=pixvqa::cuda_cambi_tracked_bytes();
    cudaStream_t producer=nullptr;
    if(pipeline) ck(cudaStreamCreateWithFlags(&producer,cudaStreamNonBlocking));
    uint16_t* d=nullptr; size_t pitch=0;
    ck(cudaMallocPitch(&d,&pitch,fmt.width*2,fmt.height));
    pixvqa::DevicePlane p{d,fmt.width,fmt.height,int(pitch/2)};
    for(int i=0;i<n;++i){
      if(fmt.bit_depth==10) f.read(reinterpret_cast<char*>(y.data()),pix*2);
      else { f.read(reinterpret_cast<char*>(bytes.data()),pix); for(size_t j=0;j<pix;++j)y[j]=bytes[j]; }
      f.seekg(pix/2*(fmt.bit_depth==10?2:1),std::ios::cur);
      if(!f) throw std::runtime_error("short fixture");
      pixvqa::CambiCudaTimings th{},td{};
      double a=pixvqa::cuda_cambi_score_host_luma(y.data(),fmt.width,fmt,&th,eotf);
      auto stream=static_cast<cudaStream_t>(pixvqa::cuda_cambi_stream_handle());
      ck(cudaMemcpy2DAsync(d,pitch,y.data(),fmt.width*2,fmt.width*2,fmt.height,cudaMemcpyHostToDevice,stream));
      ck(cudaStreamSynchronize(stream));
      double b=pixvqa::cuda_cambi_score_device_luma(p,fmt,&td,eotf);
      ck(cudaMemcpy2D(got.data(),fmt.width*2,d,pitch,fmt.width*2,fmt.height,cudaMemcpyDeviceToHost));
      if(y!=got || std::abs(a-b)>1e-10) { std::fprintf(stderr, "mismatch frame=%d host=%.17g resident=%.17g mutated=%d\n", i,a,b,int(y!=got)); throw std::runtime_error("resident path mismatch or input mutation"); }
      if(pipeline) {
        // Simulate the NVDEC conversion overwriting a pitched luma allocation
        // on a distinct stream immediately after submit. The event dependency
        // must protect all reads of the original frame.
        pixvqa::cuda_cambi_submit_device_luma(p,fmt,producer,eotf);
        bool rejected=false;
        try { pixvqa::cuda_cambi_submit_device_luma(p,fmt,producer,eotf); }
        catch(const std::runtime_error&) { rejected=true; }
        if(!rejected) throw std::runtime_error("accepted second pending frame");
        ck(cudaMemset2DAsync(d,pitch,0,fmt.width*2,fmt.height,producer));
        ck(cudaStreamSynchronize(producer));
        double overlapped=pixvqa::cuda_cambi_collect();
        if(std::abs(b-overlapped)>1e-10) throw std::runtime_error("overwritten input or score mismatch");
        rejected=false;
        try { (void)pixvqa::cuda_cambi_collect(); }
        catch(const std::runtime_error&) { rejected=true; }
        if(!rejected) throw std::runtime_error("collect without pending frame");
        // One all-ones word is invalid for both supported depths.
        ck(cudaMemsetAsync(d,0xff,sizeof(uint16_t),producer));
        ck(cudaStreamSynchronize(producer));
        pixvqa::cuda_cambi_submit_device_luma(p,fmt,producer,eotf);
        rejected=false;
        try { (void)pixvqa::cuda_cambi_collect(); }
        catch(const std::runtime_error&) { rejected=true; }
        if(!rejected) throw std::runtime_error("accepted invalid input");
        if(pixvqa::cuda_cambi_tracked_bytes()!=resident_scratch+pix*2)
          throw std::runtime_error("unexpected scratch growth");
      }
      std::printf("frame=%d host=%.9f resident=%.9f h2d_ms=%.3f host_score_ms=%.3f resident_score_ms=%.3f d2h_ms=%.3f scratch=%zu pitch=%zu preprocess_ms=%.3f mask_ms=%.3f filter_ms=%.3f contrast_ms=%.3f pool_ms=%.3f\n",i,a,b,th.h2d_ms,th.score_ms,td.score_ms,td.d2h_ms,pixvqa::cuda_cambi_tracked_bytes(),pitch,td.preprocess_ms,td.mask_ms,td.filter_ms,td.contrast_ms,td.pool_ms); std::fflush(stdout);
    }
    if(pipeline) {
      // Destruction must safely drain an outstanding frame before freeing
      // decoder input or the reusable pinned scalar.
      ck(cudaMemcpy2D(d,pitch,y.data(),fmt.width*2,fmt.width*2,fmt.height,cudaMemcpyHostToDevice));
      pixvqa::cuda_cambi_submit_device_luma(p,fmt,producer,eotf);
      pixvqa::cuda_cambi_release();
      ck(cudaStreamSynchronize(producer)); ck(cudaStreamDestroy(producer));
      std::printf("PASS pipeline: overwrite dependency, pending guards, invalid samples, teardown; resident_scratch=%zu\n",resident_scratch);
    } else pixvqa::cuda_cambi_release();
    ck(cudaFree(d)); return 0;
  } catch(const std::exception& e) { std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
}
