# CMAKE_CUDA_ARCHITECTURES is validated once by the top-level CMakeLists.txt.
find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)
set(HDLAB_PROFILE "" CACHE STRING "Card under profiles/ (default from features.toml)")
set(_tool "${PROJECT_SOURCE_DIR}/tools/build.py")
set(_defaults "${CMAKE_CURRENT_BINARY_DIR}/profile.cmake")
execute_process(COMMAND "${Python3_EXECUTABLE}" "${_tool}" --cmake-defaults --profile "${HDLAB_PROFILE}"
  OUTPUT_FILE "${_defaults}" COMMAND_ERROR_IS_FATAL ANY)
include("${_defaults}")
file(GLOB_RECURSE _cards CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/profiles/*.toml")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${_tool}" "${PROJECT_SOURCE_DIR}/features.toml" ${_cards})
