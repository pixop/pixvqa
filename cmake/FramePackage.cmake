# This is a separate, relocatable worker. Never bundle a development
# configuration, Python environment, or third-party learned checkpoints.
set(PIXVQA_WORKER_VERSION "0.3.0-dev" CACHE STRING "Worker release or Git build version")
if(NOT PIXVQA_WORKER_VERSION MATCHES "^[0-9]+[.][0-9]+[.][0-9]+([.-][A-Za-z0-9][A-Za-z0-9.+-]*)?$")
  message(FATAL_ERROR "Invalid PIXVQA_WORKER_VERSION")
endif()
target_compile_definitions(pixvqa PRIVATE PIXVQA_VERSION="${PIXVQA_WORKER_VERSION}")
set(CPACK_PACKAGE_NAME "pixvqa-worker")
set(CPACK_PACKAGE_VERSION "${PIXVQA_WORKER_VERSION}")
set(CPACK_PACKAGE_VENDOR "Pixop")
set(CPACK_PACKAGE_CHECKSUM SHA256)
set(CPACK_GENERATOR TGZ)
if(WIN32)
  set(CPACK_GENERATOR ZIP)
  # The standalone worker must start on machines without Visual Studio
  # or the redistributable, even before the optional Python setup.
  if(MSVC AND NOT PIXVQA_VMAF)
    set_property(TARGET pixvqa PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
  elseif(MINGW)
    # libvmaf uses pthreads. Keep winpthreads and the GCC runtimes in the
    # executable so the worker also works without MSYS2 on PATH.
    target_link_options(pixvqa PRIVATE -static "$<$<CONFIG:Release>:-s>")
    get_filename_component(compiler_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
    foreach(component IN ITEMS crt gcc winpthreads)
      install(DIRECTORY "${compiler_bin}/../share/licenses/${component}"
              DESTINATION share/licenses/pixvqa OPTIONAL FILES_MATCHING PATTERN "COPYING*")
    endforeach()
  endif()
endif()
set(CPACK_SYSTEM_NAME "${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")
if(PIXVQA_VMAF)
  install(FILES "${ZIMG_PREFIX}/share/doc/zimg/COPYING" DESTINATION share/licenses/pixvqa/zimg)
  install(FILES model/README.md DESTINATION share/pixvqa/model)
else()
  string(APPEND CPACK_SYSTEM_NAME "-no-vmaf")
endif()
