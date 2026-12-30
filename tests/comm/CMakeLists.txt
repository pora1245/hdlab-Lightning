find_package(Threads REQUIRED)
add_executable(test_comm test_comm.cpp
  ../../cuda/comm/collective.cpp ../../cuda/comm/topology_probe.cpp)
target_link_libraries(test_comm PRIVATE hdlab::headers Threads::Threads)
add_test(NAME comm.host COMMAND test_comm)
add_test(NAME comm.legacy COMMAND test_comm 6 0 0)
set_tests_properties(comm.legacy PROPERTIES ENVIRONMENT
  "HDLAB_COMM_LOCAL_MAILBOX=0;HDLAB_COMM_PEER_PUSH=0;HDLAB_COMM_BF16_STAGED_MIN_ROWS=6")
add_test(NAME comm.invalid_env COMMAND test_comm 6 0 1)
set_tests_properties(comm.invalid_env PROPERTIES ENVIRONMENT
  "HDLAB_COMM_LOCAL_MAILBOX=bad;HDLAB_COMM_PEER_PUSH=bad;HDLAB_COMM_BF16_STAGED_MIN_ROWS=0")
foreach(mail RANGE 0 1)
  foreach(push RANGE 0 1)
    set(case_name comm.mail${mail}_push${push})
    add_test(NAME ${case_name} COMMAND test_comm 9 ${push} ${mail})
    set_tests_properties(${case_name} PROPERTIES ENVIRONMENT
      "HDLAB_COMM_LOCAL_MAILBOX=${mail};HDLAB_COMM_PEER_PUSH=${push};HDLAB_COMM_BF16_STAGED_MIN_ROWS=9")
  endforeach()
endforeach()
