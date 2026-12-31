set(src glimmer15_driver.cu)
add_library(hdlab_glimmer15 STATIC ${src})
find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)
set(_glimmer_quant_libs "")
if(TARGET hdlab::quant_fitq10)
  list(APPEND _glimmer_quant_libs hdlab::quant_fitq10)
endif()
if(TARGET hdlab::quant_fitq20)
  list(APPEND _glimmer_quant_libs hdlab::quant_fitq20)
endif()
if(TARGET hdlab::quant_fractional_q4)
  list(APPEND _glimmer_quant_libs hdlab::quant_fractional_q4)
endif()
target_link_libraries(hdlab_glimmer15 PUBLIC hdlab::core hdlab::quant_safetensors ${_glimmer_quant_libs}
  PRIVATE Threads::Threads CUDA::cudart)
target_compile_definitions(hdlab_glimmer15 PUBLIC HDLAB_ENABLE_MODEL_MUSE_GLIMMER15=1
  HDLAB_ENABLE_DRAFTER=$<BOOL:${HDLAB_ENABLE_DRAFTER}>)
set_target_properties(hdlab_glimmer15 PROPERTIES POSITION_INDEPENDENT_CODE ON)
cmake_language(DEFER DIRECTORY "${PROJECT_SOURCE_DIR}/cuda"
  CALL target_link_libraries hdlab_registry PUBLIC hdlab_glimmer15)

# Host-only oracle and benchmark harness. Keep STL code out of cudafe++.
if(BUILD_TESTING)
  set(e1_source "${PROJECT_SOURCE_DIR}/tests/models/test_glimmer15_e1.cu")
  set_source_files_properties("${e1_source}" PROPERTIES LANGUAGE CXX)
  add_executable(test_glimmer15_e1 "${e1_source}" ${hdlab_exe_manifest})
  target_link_libraries(test_glimmer15_e1 PRIVATE hdlab_glimmer15 hdlab_abi_shim
    ${_glimmer_quant_libs} hdlab_core hdlab::headers CUDA::cudart)
  set_target_properties(test_glimmer15_e1 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools")
endif()

if(BUILD_TESTING)
  add_executable(test_glimmer15_top16_gpu "${PROJECT_SOURCE_DIR}/tests/models/test_glimmer15_top16_gpu.cu" ${hdlab_exe_manifest})
  target_link_libraries(test_glimmer15_top16_gpu PRIVATE hdlab_glimmer15 hdlab_abi_shim ${_glimmer_quant_libs} hdlab_core)
  add_executable(test_glimmer15_reject_sampling_gpu "${PROJECT_SOURCE_DIR}/tests/models/test_glimmer15_reject_sampling_gpu.cu"
    ${hdlab_exe_manifest})
  target_link_libraries(test_glimmer15_reject_sampling_gpu PRIVATE hdlab_glimmer15 hdlab_abi_shim ${_glimmer_quant_libs} hdlab_core)
  add_executable(test_glimmer15_phase1_gpu "${PROJECT_SOURCE_DIR}/tests/models/test_glimmer15_phase1_gpu.cu"
    ${hdlab_exe_manifest})
  target_link_libraries(test_glimmer15_phase1_gpu PRIVATE hdlab_glimmer15 hdlab_abi_shim ${_glimmer_quant_libs} hdlab_core)
  add_executable(test_glimmer15_ingest_gpu "${PROJECT_SOURCE_DIR}/tests/models/test_glimmer15_ingest_gpu.cu"
    ${hdlab_exe_manifest})
  target_link_libraries(test_glimmer15_ingest_gpu PRIVATE hdlab_glimmer15 ${_glimmer_quant_libs} hdlab_core)
endif()

if(HDLAB_ENABLE_VISION AND (TARGET hdlab::quant_fitq10 OR TARGET hdlab::quant_fitq20))
  target_compile_definitions(hdlab_glimmer15 PRIVATE HDLAB_ENABLE_VISION=1)
  if(BUILD_TESTING AND TARGET hdlab::quant_fitq10)
    add_executable(test_glimmer15_vision_gpu "${PROJECT_SOURCE_DIR}/tests/models/test_glimmer15_vision_gpu.cu"
      ${hdlab_exe_manifest})
    target_link_libraries(test_glimmer15_vision_gpu PRIVATE hdlab_glimmer15 hdlab_abi_shim ${_glimmer_quant_libs} hdlab_core)
  endif()
  if(BUILD_TESTING AND TARGET hdlab::quant_fitq20)
    add_executable(test_glimmer15_vision_fitq20_gpu "${PROJECT_SOURCE_DIR}/tests/models/test_glimmer15_vision_fitq20_gpu.cu"
      ${hdlab_exe_manifest})
    target_link_libraries(test_glimmer15_vision_fitq20_gpu PRIVATE hdlab_glimmer15 hdlab_abi_shim ${_glimmer_quant_libs} hdlab_core)
  endif()
endif()
