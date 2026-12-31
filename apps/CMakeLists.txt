add_executable(chainsdp main.c)
target_link_libraries(chainsdp PRIVATE chainsdp_core chainsdp_internal_headers)
target_compile_definitions(chainsdp PRIVATE
    _POSIX_C_SOURCE=200809L
    CHAINSDP_VERSION="${PROJECT_VERSION}")
if(CHAINSDP_WARNINGS_AS_ERRORS)
    if(MSVC)
        target_compile_options(chainsdp PRIVATE /W4 /WX)
    elseif(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(chainsdp PRIVATE -Wall -Wextra -Werror)
    endif()
endif()
set_target_properties(chainsdp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    INSTALL_RPATH "${CHAINSDP_INSTALL_RPATH}"
    INSTALL_RPATH_USE_LINK_PATH FALSE)

if(TARGET chainsdp_cuda)
    target_link_libraries(chainsdp PRIVATE chainsdp_cuda)
    if(DEFINED CMAKE_CUDA_ARCHITECTURES)
        set_target_properties(chainsdp PROPERTIES
            CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
    endif()
endif()

install(TARGETS chainsdp
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
