# Shared C++ sources for the Make and shell builds. Source after
# pixvqa_detect_libvmaf. Decoder and CUDA-specific objects are added by
# each variant. The full build recompiles metric_resolve with FFmpeg.
PIXVQA_SHARED_SRCS=(
  src/yuv_io.cpp src/psnr.cpp src/ssim_ref.cpp src/msssim.cpp
  src/thread_pool.cpp src/xpsnr.cpp src/hdr.cpp src/ref_rgb_gamut_clamp.cpp src/pu21.cpp
  src/cambi_report.cpp src/cambi_live.cpp
  src/frame_ipc.cpp src/frame_metrics.cpp src/frame_model.cpp src/model_pipe.cpp
)
if [[ "$PIXVQA_HAS_VMAF" == "1" ]]; then
  PIXVQA_SHARED_SRCS+=(src/vmaf.cpp src/cambi.cpp)
fi
