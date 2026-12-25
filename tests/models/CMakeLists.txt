# Match run_host.sh. Compile the host implementations of the CUDA translation
# units so synthetic driver tests never depend on a device or CUDA runtime.
set(cuda_root "${PROJECT_SOURCE_DIR}/cuda")
set(model "${cuda_root}/models/qwen38_fn")
set(host_units
  "${cuda_root}/quant/fitq10/fitq10_kernels.cu"
  "${model}/qwen38_kernels.cu" "${model}/qwen38_forward.cu")
set_source_files_properties(${host_units} PROPERTIES LANGUAGE CXX)
add_library(qwen38_host STATIC ${host_units}
  "${cuda_root}/core/platform_os.cpp" "${cuda_root}/core/timetable.cpp"
  "${cuda_root}/core/static_arena.cpp" "${cuda_root}/core/staging_ring.cpp"
  "${cuda_root}/core/sampling_ops.cpp" "${cuda_root}/core/verify_rollback.cpp"
  "${cuda_root}/core/tap_vision_hooks.cpp" "${cuda_root}/abi/abi_shim.cpp"
  "${cuda_root}/table_store/tiered_table_store.cpp" "${cuda_root}/table_store/io_uring_reader.cpp"
  "${cuda_root}/quant/fitq10/fitq10_loader.cpp" "${cuda_root}/quant/fitq10/fitq10_decode.cpp"
  "${cuda_root}/capabilities/vision/vision_encoder.cpp"
  "${cuda_root}/capabilities/drafter/drafter_suite.cpp" "${cuda_root}/models/registry.cpp"
  "${model}/qwen38_descriptor.cpp" "${model}/qwen38_ops.cpp"
  "${model}/qwen38_driver.cpp" "${model}/qwen38_weights.cpp")
target_link_libraries(qwen38_host PUBLIC hdlab::headers Threads::Threads)
target_include_directories(qwen38_host PRIVATE fitq_host)
target_compile_definitions(qwen38_host PUBLIC HDLAB_QWEN38_HOST_TEST=1 HDLAB_ENABLE_QUANT_FITQ10=1
  HDLAB_ENABLE_MODEL_QWEN38=1 HDLAB_ENABLE_VISION=1 HDLAB_ENABLE_DRAFTER=1)
# The synthetic checkpoint fixtures exercise strict math.
set_property(DIRECTORY PROPERTY COMPILE_DEFINITIONS HDLAB_FAST_FMAD=0)
foreach(name driver model dspark_weights)
  add_executable(test_${name} test_${name}.cpp)
  target_link_libraries(test_${name} PRIVATE qwen38_host)
  add_test(NAME qwen38.${name} COMMAND test_${name})
endforeach()
