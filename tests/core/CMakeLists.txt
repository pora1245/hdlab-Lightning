foreach(module static_arena staging_ring verify_rollback sampling_ops tap_vision_hooks packed_decode)
  add_executable(test_${module} test_${module}.cpp ${hdlab_exe_manifest})
  target_link_libraries(test_${module} PRIVATE hdlab::core)
  add_test(NAME core.${module} COMMAND test_${module})
endforeach()

if(HDLAB_WITH_CUDA)
  # Certification is opt-in. The default CTest suite stays host-only.
  add_executable(test_sampling_parallel_gpu test_sampling_parallel_gpu.cu ${hdlab_exe_manifest})
  target_link_libraries(test_sampling_parallel_gpu PRIVATE hdlab::core)
  add_executable(test_bf16_tc_gemm test_bf16_tc_gemm.cu ${hdlab_exe_manifest})
  target_link_libraries(test_bf16_tc_gemm PRIVATE hdlab::core)
endif()
