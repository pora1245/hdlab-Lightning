add_library(hdlab_comm STATIC topology_probe.cpp collective.cpp collective_sm80.cu)
add_library(hdlab::comm ALIAS hdlab_comm)
target_link_libraries(hdlab_comm PUBLIC hdlab::headers)
set_target_properties(hdlab_comm PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(HDLAB_WITH_CUDA)
  target_sources(hdlab_comm PRIVATE tp_fused.cu)
  if(HDLAB_ENABLE_QUANT_FITQ20)
    target_compile_definitions(hdlab_comm PRIVATE HDLAB_ENABLE_QUANT_FITQ20=1)
  endif()
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(hdlab_comm PRIVATE CUDA::cuda_driver)
  set_source_files_properties(topology_probe.cpp collective.cpp PROPERTIES LANGUAGE CUDA)
else()
  set_source_files_properties(collective_sm80.cu PROPERTIES LANGUAGE CXX)
endif()

if(BUILD_TESTING AND HDLAB_WITH_CUDA)
  # Opt in manually. This test requires a specific masked PCIe group.
  find_package(Threads REQUIRED)
  add_executable(test_comm_tp3_soak ../../tests/comm/test_comm_tp3_soak.cu)
  target_link_libraries(test_comm_tp3_soak PRIVATE hdlab::comm Threads::Threads)
endif()

if(BUILD_TESTING AND NOT WIN32)
  # Separate directory scope keeps the CPU reference sources in C++ mode.
  add_subdirectory(../../tests/comm host)
endif()
