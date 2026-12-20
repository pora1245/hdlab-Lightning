set(src glimmer15_driver.cu)
add_library(hdlab_glimmer15 STATIC ${src})
find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)
target_link_libraries(hdlab_glimmer15 PUBLIC hdlab::core hdlab::quant_safetensors hdlab::quant_fractional_q4 hdlab::quant_fitq10
  PRIVATE Threads::Threads CUDA::cudart CUDA::cublasLt)
target_compile_definitions(hdlab_glimmer15 PUBLIC HDLAB_ENABLE_MODEL_MUSE_GLIMMER15=1)
set_target_properties(hdlab_glimmer15 PROPERTIES POSITION_INDEPENDENT_CODE ON)
cmake_language(DEFER DIRECTORY "${PROJECT_SOURCE_DIR}/cuda"
  CALL target_link_libraries hdlab_registry PUBLIC hdlab_glimmer15)

# Host-only oracle and benchmark harness. Keep STL code out of cudafe++.
set(e1_source "${PROJECT_SOURCE_DIR}/tests/models/test_glimmer15_e1.cu")
set_source_files_properties("${e1_source}" PROPERTIES LANGUAGE CXX)
add_executable(test_glimmer15_e1 "${e1_source}")
target_link_libraries(test_glimmer15_e1 PRIVATE hdlab_glimmer15 hdlab_backend hdlab::headers CUDA::cudart CUDA::cublasLt)
set_target_properties(test_glimmer15_e1 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools")
