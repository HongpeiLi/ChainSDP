# cmake -DEXPECTED=<status> -DCOMMAND=<list> -P expect_status.cmake: fails unless the command exits with it.
execute_process(COMMAND ${COMMAND} RESULT_VARIABLE status)
if(NOT status EQUAL EXPECTED)
    message(FATAL_ERROR "exit status ${status}, expected ${EXPECTED}")
endif()
