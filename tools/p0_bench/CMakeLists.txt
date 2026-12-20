cmake_minimum_required(VERSION 3.21)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(hdlab_p0_bench LANGUAGES CXX CUDA)
endif()
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
add_executable(p0g_sm80_probe p0g_sm80_probe.cu)
set_target_properties(p0g_sm80_probe PROPERTIES CUDA_ARCHITECTURES 80-real
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
target_compile_options(p0g_sm80_probe PRIVATE --fmad=false --ftz=false -Xptxas=-v
  -Xcompiler=-Wall,-Wextra,-Werror)
target_link_libraries(p0g_sm80_probe PRIVATE CUDA::cublasLt Threads::Threads)
target_include_directories(p0g_sm80_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
