cmake_minimum_required(VERSION 3.16)
project(pixvqa LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(PIXVQA_NATIVE "Enable -march=native" ON)
option(PIXVQA_VMAF "Link pinned static libvmaf and zimg for VMAF and CAMBI (SDR and HDR)" OFF)
if(PIXVQA_VMAF)
  include(cmake/PinnedVmaf.cmake)
endif()

set(FRAME_SOURCES src/frame_ipc.cpp src/frame_metrics.cpp src/frame_model.cpp src/model_pipe.cpp)
find_package(Threads REQUIRED)
find_package(Python3 QUIET COMPONENTS Interpreter)
enable_testing()
add_executable(test_frame_summary tests/test_frame_summary.cpp)
target_include_directories(test_frame_summary PRIVATE include src)
add_test(NAME frame_summary COMMAND test_frame_summary)
add_executable(test_rgb48 tests/test_rgb48.cpp src/hdr.cpp)
target_include_directories(test_rgb48 PRIVATE include)
add_test(NAME rgb48 COMMAND test_rgb48 ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/hlg_pq.tsv)
if(Python3_Interpreter_FOUND)
  add_test(NAME hlg_reference COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/hlg_reference.py)
  foreach(test IN ITEMS frame_ipc frame_ipc_cvqa frame_devices frame_simplevqa frame_perceptual
                        frame_temporal frame_sequence frame_cambi)
    add_test(NAME ${test} COMMAND ${CMAKE_COMMAND} -E env "PIXVQA_BIN=$<TARGET_FILE:pixvqa>"
             ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_${test}.py)
  endforeach()
endif()

set_source_files_properties(src/ssim_simd.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
set_source_files_properties(src/msssim_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-ffp-contract=off;-fno-fast-math")

# CPU-only library. CUDA and FFmpeg builds use build_cuda.sh and build_decode.sh.
add_library(pixvqa_core
  src/yuv_io.cpp
  src/psnr.cpp
  src/ssim_ref.cpp
  src/ssim_simd.cpp
  src/msssim.cpp
  src/msssim_avx2.cpp
  src/thread_pool.cpp
  src/xpsnr.cpp
  src/hdr.cpp
  src/ref_rgb_gamut_clamp.cpp
  src/pu21.cpp
  src/metric_resolve.cpp
  src/cambi_report.cpp
)

target_include_directories(pixvqa_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(pixvqa_core PRIVATE -O3 -Wall -Wextra)
if(PIXVQA_NATIVE)
  target_compile_options(pixvqa_core PRIVATE -march=native)
endif()

target_link_libraries(pixvqa_core PUBLIC Threads::Threads)

add_executable(pixvqa src/main.cpp ${FRAME_SOURCES})
target_link_libraries(pixvqa PRIVATE pixvqa_core)
if(PIXVQA_VMAF)
  target_sources(pixvqa PRIVATE src/cambi_live.cpp)
  pixvqa_enable_vmaf(pixvqa)
endif()
target_compile_definitions(pixvqa PRIVATE PIXVQA_BUILD_KIND="cpu")
target_compile_options(pixvqa PRIVATE -O3 -Wall -Wextra)

add_executable(selftest src/selftest.cpp)
target_link_libraries(selftest PRIVATE pixvqa_core)
target_compile_options(selftest PRIVATE -O3 -Wall -Wextra)

add_test(NAME selftest COMMAND selftest)
