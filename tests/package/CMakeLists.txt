cmake_minimum_required(VERSION 3.20)

project(ChainSDPInstalledConsumer LANGUAGES C)

include(CTest)
option(CHAINSDP_CONSUMER_USE_CUDA "Link the installed CUDA component" OFF)

if(CHAINSDP_CONSUMER_USE_CUDA)
    find_package(ChainSDP CONFIG REQUIRED COMPONENTS Core CUDA)
else()
    find_package(ChainSDP CONFIG REQUIRED COMPONENTS Core)
endif()

add_executable(chainsdp_installed_consumer main.c)
target_link_libraries(chainsdp_installed_consumer PRIVATE ChainSDP::Core)
if(CHAINSDP_CONSUMER_USE_CUDA)
    target_compile_definitions(chainsdp_installed_consumer PRIVATE
        CHAINSDP_CONSUMER_USE_CUDA)
    target_link_libraries(chainsdp_installed_consumer PRIVATE ChainSDP::CUDA)
endif()

add_test(NAME chainsdp_installed_consumer_runs
    COMMAND $<TARGET_FILE:chainsdp_installed_consumer>)
set_tests_properties(chainsdp_installed_consumer_runs PROPERTIES
    SKIP_REGULAR_EXPRESSION "error: no CUDA device")
