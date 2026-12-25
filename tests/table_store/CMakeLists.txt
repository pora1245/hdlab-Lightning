# Compile the C++ host implementation even when the production store uses
# CUDA events. These tests must never initialize a CUDA runtime.
find_package(Threads REQUIRED)
set(store "${PROJECT_SOURCE_DIR}/cuda/table_store")
add_library(table_store_host STATIC "${store}/tiered_table_store.cpp" "${store}/io_uring_reader.cpp")
target_link_libraries(table_store_host PUBLIC hdlab::headers Threads::Threads)
add_executable(test_table_store test_table_store.cpp "${PROJECT_SOURCE_DIR}/cuda/core/static_arena.cpp")
add_executable(test_ring test_ring.cpp)
target_link_options(test_ring PRIVATE "LINKER:--wrap=syscall")
foreach(name table_store ring)
  target_compile_options(test_${name} PRIVATE -UNDEBUG)
  target_link_libraries(test_${name} PRIVATE table_store_host)
  add_test(NAME table_store.${name} COMMAND test_${name})
endforeach()
