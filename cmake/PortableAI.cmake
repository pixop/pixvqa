# Only the small launcher ships in the worker archive. The optional runtime
# is fetched and verified on the user's machine when they choose Install AI.
set(UV_VERSION 0.14.0)
if(WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64)$")
  set(UV_PLATFORM x86_64-pc-windows-msvc)
  set(UV_SHA256 4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f)
  set(launcher install-ai.cmd)
  configure_file(packaging/install-ai.cmd ${launcher} @ONLY NEWLINE_STYLE CRLF)
elseif(APPLE AND CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
  set(UV_PLATFORM aarch64-apple-darwin)
  set(UV_SHA256 9f29a3f22aff771cb5695eb5e3f77e359177e6d09ea0278b0aa3928ec6b63fb1)
  set(UV_HASH "shasum -a 256")
  set(launcher install-ai.command)
  configure_file(packaging/install-ai.sh ${launcher} @ONLY)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
  set(UV_PLATFORM x86_64-unknown-linux-gnu)
  set(UV_SHA256 5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9)
  set(UV_HASH sha256sum)
  set(launcher install-ai.sh)
  configure_file(packaging/install-ai.sh ${launcher} @ONLY)
else()
  return()
endif()

install(PROGRAMS "${CMAKE_CURRENT_BINARY_DIR}/${launcher}" DESTINATION .)
install(FILES packaging/install_ai.py DESTINATION share/pixvqa)
install(FILES python/pixvqa_learned_install/__init__.py
              python/pixvqa_learned_install/download.py
              python/pixvqa_learned_install/registry.py
        DESTINATION share/pixvqa/python/pixvqa_learned_install)
install(FILES python/requirements/learned-common.txt python/requirements/learned-cpu.txt
              python/requirements/learned-macos.txt DESTINATION share/pixvqa/python/requirements)

if(Python3_Interpreter_FOUND AND Python3_VERSION VERSION_GREATER_EQUAL 3.10)
  add_test(NAME portable_setup COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_portable_setup.py)
endif()
