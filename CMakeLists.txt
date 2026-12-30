cmake_minimum_required(VERSION 3.16)
project(pixvqa LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(PIXVQA_NATIVE "Enable -march=native" ON)
option(PIXVQA_FRAME_WORKER_ONLY "Build just the portable frame worker without the file CLI" OFF)

option(PIXVQA_PORTABLE_CPU "Package the CPU CLI and frame worker with FFmpeg and VMAF" OFF)
if(PIXVQA_PORTABLE_CPU)
  if(PIXVQA_FRAME_WORKER_ONLY)
    message(FATAL_ERROR "Choose either PIXVQA_PORTABLE_CPU or PIXVQA_FRAME_WORKER_ONLY")
  endif()
  set(PIXVQA_NATIVE OFF)
  set(PIXVQA_VMAF ON)
endif()

option(PIXVQA_FRAME_SIMD "Include runtime-dispatched SSIM kernels in the Linux x86-64 worker" ON)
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
             "PIXVQA_FRAME_WORKER_ONLY=$<IF:$<BOOL:${PIXVQA_FRAME_WORKER_ONLY}>,ON,OFF>"
             ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_${test}.py)
  endforeach()
endif()

set_source_files_properties(src/ssim_simd.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
set_source_files_properties(src/msssim_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-ffp-contract=off;-fno-fast-math")

if(PIXVQA_FRAME_WORKER_ONLY)
  add_executable(pixvqa src/frame_worker_main.cpp ${FRAME_SOURCES}
                 src/hdr.cpp src/pu21.cpp src/xpsnr.cpp
                 src/psnr.cpp src/ssim_ref.cpp src/msssim.cpp src/thread_pool.cpp)
  target_include_directories(pixvqa PRIVATE include)
  target_link_libraries(pixvqa PRIVATE Threads::Threads)
  target_compile_definitions(pixvqa PRIVATE PIXVQA_FRAME_WORKER_ONLY)
  if(PIXVQA_FRAME_SIMD AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND
     CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$" AND CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
    # Keep the executable baseline portable. Only these two files use AVX2.
    target_sources(pixvqa PRIVATE src/ssim_simd.cpp src/msssim_avx2.cpp)
    target_compile_definitions(pixvqa PRIVATE PIXVQA_BUILD_KIND="cpu-dispatch")
  else()
    target_compile_definitions(pixvqa PRIVATE PIXVQA_SCALAR_ONLY PIXVQA_BUILD_KIND="cpu-scalar")
  endif()
else()
  add_library(pixvqa_core
    src/metric_resolve.cpp
    src/yuv_io.cpp
    src/psnr.cpp
    src/ssim_ref.cpp
    src/msssim.cpp
    src/thread_pool.cpp
    src/xpsnr.cpp
    src/hdr.cpp
    src/ref_rgb_gamut_clamp.cpp
    src/pu21.cpp
    src/cambi_report.cpp
  )

  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$" AND CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
    target_sources(pixvqa_core PRIVATE src/ssim_simd.cpp src/msssim_avx2.cpp)
  else()
    target_compile_definitions(pixvqa_core PUBLIC PIXVQA_SCALAR_ONLY)
  endif()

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
  endif()
  target_compile_definitions(pixvqa PRIVATE PIXVQA_BUILD_KIND="cpu")
  target_compile_options(pixvqa PRIVATE -O3 -Wall -Wextra)

  if(MINGW)
    target_link_options(pixvqa PRIVATE -municode)
  endif()
  if(PIXVQA_PORTABLE_CPU)
    target_compile_definitions(pixvqa PRIVATE PIXVQA_PORTABLE_CPU)
    include(cmake/PortableFFmpeg.cmake)
    install(FILES packaging/run_adapter.py DESTINATION share/pixvqa)
    install(DIRECTORY python/pixvqa_scheduler DESTINATION share/pixvqa/python
            FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)
  endif()

  add_executable(selftest src/selftest.cpp)
  target_link_libraries(selftest PRIVATE pixvqa_core)
  target_compile_options(selftest PRIVATE -O3 -Wall -Wextra)

  add_test(NAME selftest COMMAND selftest)
  if(Python3_Interpreter_FOUND)
    add_test(NAME cli_options COMMAND ${CMAKE_COMMAND} -E env "PIXVQA_BIN=$<TARGET_FILE:pixvqa>"
             ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli_options.py)
    add_test(NAME cli_frame_counts COMMAND ${Python3_EXECUTABLE} -B -m unittest
             test_ffmpeg_bgr_capture.CountContracts test_ffmpeg_bgr_capture.TrackContracts
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/scripts)
  endif()
endif()

if(PIXVQA_VMAF)
  pixvqa_enable_vmaf(pixvqa)
endif()

if(PIXVQA_FRAME_WORKER_ONLY OR PIXVQA_PORTABLE_CPU)
  include(cmake/FramePackage.cmake)
  include(cmake/PortableAI.cmake)
  install(TARGETS pixvqa RUNTIME DESTINATION bin)
  install(FILES python/pixvqa_device.py python/pixvqa_frame.py python/pixvqa_sources.py DESTINATION share/pixvqa/python)
  install(DIRECTORY python/pixvqa_video python/pixvqa_cvqahdr python/pixvqa_simplevqa
                    python/pixvqa_cvvdp python/pixvqa_hdr_chipqa DESTINATION share/pixvqa/python
          FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)
  install(FILES LICENSE THIRD_PARTY_NOTICES.md licenses/PU21_BSD.txt DESTINATION share/licenses/pixvqa)
  install(FILES config/learned_metrics.example.toml DESTINATION share/pixvqa/config)
  install(FILES examples/fipc_demo.py DESTINATION examples)
  if(PIXVQA_PORTABLE_CPU)
    install(FILES docs/PORTABLE_CPU.md DESTINATION . RENAME README.md)
    install(FILES docs/FRAME_WORKER.md docs/FRAME_IPC.md docs/CLI_USAGE.md docs/QCS.md docs/PU21.md
                  docs/LEARNED_METRICS.md docs/METRICS_AND_FORMATS.md docs/REFERENCE_RGB_GAMUT_CLAMP.md
                  docs/PORTABLE_CPU.md docs/INSTALL.md docs/GETTING_STARTED.md DESTINATION docs)
    install(FILES docs/dev/METRIC_SCHEDULER.md DESTINATION docs/dev)
    if(launcher)
      target_compile_definitions(pixvqa PRIVATE PIXVQA_AI_INSTALLER="${launcher}")
    endif()
  else()
    install(FILES docs/FRAME_WORKER.md DESTINATION . RENAME README.md)
  endif()
  if(Python3_Interpreter_FOUND)
    add_executable(resource_probe tests/resource_probe.cpp)
    target_include_directories(resource_probe PRIVATE src)
    add_test(NAME installed_worker COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_frame_install.py
             "$<TARGET_FILE:pixvqa>" "$<TARGET_FILE:resource_probe>" "${CMAKE_COMMAND}"
             "${CMAKE_BINARY_DIR}" "$<CONFIG>" "$<IF:$<BOOL:${PIXVQA_VMAF}>,ON,OFF>")
  endif()
  include(CPack)
endif()
