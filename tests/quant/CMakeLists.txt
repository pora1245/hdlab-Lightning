add_executable(test_fitq_repack test_fitq_repack.cpp ${hdlab_exe_manifest})
target_link_libraries(test_fitq_repack PRIVATE fitq_host)
add_dependencies(test_fitq_repack fitq_repack)
if(WIN32)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(fixture_python "${Python3_EXECUTABLE}")
endif()
add_test(NAME quant.fitq_repack COMMAND test_fitq_repack $<TARGET_FILE:fitq_repack> "${CMAKE_CURRENT_SOURCE_DIR}/fixtures.py"
  ${fixture_python})
