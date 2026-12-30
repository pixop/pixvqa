# The CPU package is relocatable. Never bundle a development
# configuration, Python environment, or third-party learned checkpoints.
set(PIXVQA_PACKAGE_VERSION "0.3.0-dev" CACHE STRING "CPU release or Git build version")
if(NOT PIXVQA_PACKAGE_VERSION MATCHES "^[0-9]+[.][0-9]+[.][0-9]+([.-][A-Za-z0-9][A-Za-z0-9.+-]*)?$")
  message(FATAL_ERROR "Invalid PIXVQA_PACKAGE_VERSION")
endif()
target_compile_definitions(pixvqa PRIVATE PIXVQA_VERSION="${PIXVQA_PACKAGE_VERSION}")
set(CPACK_PACKAGE_NAME "pixvqa-cpu")
set(CPACK_PACKAGE_VERSION "${PIXVQA_PACKAGE_VERSION}")
set(CPACK_PACKAGE_VENDOR "Pixop")
set(CPACK_PACKAGE_CHECKSUM SHA256)
set(CPACK_GENERATOR TGZ)
if(WIN32)
  set(CPACK_GENERATOR ZIP)
  if(MINGW)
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
install(FILES "${ZIMG_PREFIX}/share/doc/zimg/COPYING" DESTINATION share/licenses/pixvqa/zimg)
install(FILES model/README.md DESTINATION share/pixvqa/model)
