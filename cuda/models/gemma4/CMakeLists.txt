set(src gemma4_driver.cu)
add_library(hdlab_gemma4 STATIC ${src})
find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)
target_link_libraries(hdlab_gemma4 PUBLIC hdlab::core hdlab::quant_safetensors
  PRIVATE Threads::Threads CUDA::cudart)
target_compile_definitions(hdlab_gemma4 PUBLIC HDLAB_ENABLE_MODEL_GEMMA4=1)
set_target_properties(hdlab_gemma4 PROPERTIES POSITION_INDEPENDENT_CODE ON)
cmake_language(DEFER DIRECTORY "${PROJECT_SOURCE_DIR}/cuda"
  CALL target_link_libraries hdlab_registry PUBLIC hdlab_gemma4)

# Host-only oracle and benchmark harness. Keep STL code out of cudafe++.
if(BUILD_TESTING)
  set(parity_source "${PROJECT_SOURCE_DIR}/tests/models/test_gemma4_parity.cu")
  set_source_files_properties("${parity_source}" PROPERTIES LANGUAGE CXX)
  add_executable(test_gemma4_parity "${parity_source}" ${hdlab_exe_manifest})
  target_link_libraries(test_gemma4_parity PRIVATE hdlab_gemma4 hdlab_abi_shim
    hdlab_core hdlab::headers CUDA::cudart)
  set_target_properties(test_gemma4_parity PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools")
endif()
