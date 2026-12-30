# Opt in only with the same HDR-capable static builds used by Make.
# Never pick up an unrelated libvmaf or zimg from system search paths.
function(pixvqa_static_archive target prefix name)
  foreach(dir lib lib64 "lib/${CMAKE_LIBRARY_ARCHITECTURE}")
    set(archive "${prefix}/${dir}/${CMAKE_STATIC_LIBRARY_PREFIX}${name}${CMAKE_STATIC_LIBRARY_SUFFIX}")
    if(EXISTS "${archive}")
      target_link_libraries(${target} PRIVATE "${archive}")
      return()
    endif()
  endforeach()
  message(FATAL_ERROR "Missing static ${name} archive under ${prefix}")
endfunction()

function(pixvqa_enable_vmaf target)
  set(LIBVMAF_PREFIX "${PROJECT_SOURCE_DIR}/deps/libvmaf-74f930d" CACHE PATH "Pinned libvmaf prefix")
  set(ZIMG_PREFIX "${PROJECT_SOURCE_DIR}/deps/zimg-3.0.6" CACHE PATH "Pinned zimg prefix")
  set(commit "74f930d17de8c58e7c2ce55e2b897b0030ebd8ef")
  set(zimg_version "3.0.6")
  file(STRINGS "${LIBVMAF_PREFIX}/pixvqa-libvmaf-stamp.txt" vmaf)
  file(STRINGS "${ZIMG_PREFIX}/pixvqa-zimg-stamp.txt" zimg)
  if(NOT "libvmaf_commit=${commit}" IN_LIST vmaf OR
     NOT "zimg_version=${zimg_version}" IN_LIST vmaf OR
     NOT "zimg_version=${zimg_version}" IN_LIST zimg OR
     NOT "meson_enable_zimg=true" IN_LIST vmaf)
    message(FATAL_ERROR "PIXVQA_VMAF needs the pinned HDR libvmaf and zimg builds")
  endif()
  target_sources(${target} PRIVATE src/vmaf.cpp src/cambi.cpp)
  target_include_directories(${target} PRIVATE "${LIBVMAF_PREFIX}/include")
  target_compile_definitions(${target} PRIVATE PIXVQA_HAS_VMAF
      PIXVQA_LIBVMAF_COMMIT=${commit} PIXVQA_ZIMG_VERSION=${zimg_version})
  pixvqa_static_archive(${target} "${LIBVMAF_PREFIX}" vmaf)
  pixvqa_static_archive(${target} "${ZIMG_PREFIX}" zimg)
  # Keep local experiments out of the distribution.
  foreach(suffix IN ITEMS "" "_hfr")
    set(hdr "hdr_vmaf_v1.1.8${suffix}")
    foreach(view IN ITEMS 3d0h 5d0h 1d5h_2160 3d0h_2160)
      install(FILES "model/vmaf_v1.0.16${suffix}_${view}.json" DESTINATION share/pixvqa/model)
      install(FILES "model/${hdr}/${hdr}_${view}.json" DESTINATION "share/pixvqa/model/${hdr}")
    endforeach()
  endforeach()
  install(FILES third_party/netflix-vmaf/LICENSE third_party/netflix-vmaf/NOTICE
          DESTINATION share/licenses/pixvqa/netflix-vmaf)
endfunction()
