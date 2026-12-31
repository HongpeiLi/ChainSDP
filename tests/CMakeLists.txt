# A test program tests/<dir>/test_<name>.<ext> builds the target test_<name>
# and registers the CTest test <name>.

# chainsdp_add_test(<name> <source> <timeout> <libraries...>)
function(chainsdp_add_test name source timeout)
    add_executable(test_${name} ${source})
    target_link_libraries(test_${name} PRIVATE ${ARGN})
    target_include_directories(test_${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/support")
    add_test(NAME ${name} COMMAND $<TARGET_FILE:test_${name}>)
    set_tests_properties(${name} PROPERTIES TIMEOUT ${timeout})
endfunction()

# chainsdp_add_cxx_test(<name> <timeout> <libraries...>): unit/test_<name>.cpp
function(chainsdp_add_cxx_test name timeout)
    chainsdp_add_test(${name} unit/test_${name}.cpp ${timeout} ${ARGN})
    target_compile_features(test_${name} PRIVATE cxx_std_17)
    target_compile_options(test_${name} PRIVATE -O2 -Wall -Wextra)
endfunction()

# ---- CPU and library tests ----

chainsdp_add_test(cpu_cone_cholesky_contract unit/test_cpu_cone_cholesky_contract.c 60
    chainsdp_core chainsdp_internal_headers)
chainsdp_add_test(cpu_newton_krylov_contract unit/test_cpu_newton_krylov_contract.c 30
    chainsdp_core chainsdp_internal_headers)

chainsdp_add_test(input_validation_contract unit/test_input_validation_contract.c 30
    chainsdp_core chainsdp_internal_headers ZLIB::ZLIB)
chainsdp_add_test(env_contract unit/test_env_contract.c 30
    chainsdp_core chainsdp_internal_headers)
chainsdp_add_test(options_contract unit/test_options_contract.c 30
    chainsdp_core chainsdp_internal_headers)
chainsdp_add_test(ipm_operator_contract unit/test_ipm_operator_contract.c 30
    chainsdp_core chainsdp_internal_headers)
chainsdp_add_test(npz_reader_contract unit/test_npz_reader_contract.c 30
    chainsdp_core chainsdp_internal_headers)
chainsdp_add_test(problem_contract unit/test_problem_contract.c 30
    chainsdp_core chainsdp_internal_headers)
chainsdp_add_test(route_contract unit/test_route_contract.c 30
    chainsdp_core chainsdp_internal_headers)
chainsdp_add_test(solve_contract unit/test_solve_contract.c 60
    chainsdp_core chainsdp_internal_headers)
chainsdp_add_test(schur_pattern_contract unit/test_schur_pattern_contract.c 30
    chainsdp_core chainsdp_internal_headers)
if(CHAINSDP_WITH_SPRUCE)
    target_compile_definitions(test_solve_contract PRIVATE CHAINSDP_WITH_SPRUCE)
    chainsdp_add_test(presolve_contract unit/test_presolve_contract.c 60
        chainsdp_core chainsdp_internal_headers)
endif()

# Only the installed public headers: no private include directories.
add_executable(test_public_api_contract unit/test_public_api_contract.c)
target_link_libraries(test_public_api_contract PRIVATE chainsdp_core)
add_test(NAME public_api_contract COMMAND $<TARGET_FILE:test_public_api_contract>)
set_tests_properties(public_api_contract PROPERTIES TIMEOUT 30)

# Solve the fixtures through the public API and through the CLI, and check the optimum.
# lp_block holds nonnegative variables (SDPA LP blocks, SeDuMi K.l, SDPT3 'l'); its MAT versions
# also a free one. fixtures/lp_block.py writes them and computes the optimum with Clarabel.
set(_fixtures "${PROJECT_SOURCE_DIR}/tests/fixtures")
add_executable(test_end_to_end unit/test_end_to_end.c)
target_link_libraries(test_end_to_end PRIVATE chainsdp_core)
add_test(NAME end_to_end
    COMMAND $<TARGET_FILE:test_end_to_end>
        "${_fixtures}/tiny_identity.dat-s" "${CMAKE_CURRENT_BINARY_DIR}/tiny_identity_solution.npz" 1.0)
add_test(NAME end_to_end_lp_block
    COMMAND $<TARGET_FILE:test_end_to_end>
        "${_fixtures}/lp_block.dat-s" "${CMAKE_CURRENT_BINARY_DIR}/lp_block_solution.npz" -0.65)
set_tests_properties(end_to_end end_to_end_lp_block PROPERTIES
    LABELS "integration"
    TIMEOUT 60)
if(CHAINSDP_HAVE_MATIO)
    foreach(_format sedumi sdpt3)
        add_test(NAME end_to_end_lp_block_${_format}
            COMMAND $<TARGET_FILE:test_end_to_end>
                "${_fixtures}/lp_block_${_format}.mat"
                "${CMAKE_CURRENT_BINARY_DIR}/lp_block_${_format}_solution.npz" -0.65)
        set_tests_properties(end_to_end_lp_block_${_format} PROPERTIES
            LABELS "integration"
            TIMEOUT 60)
    endforeach()
endif()

add_test(NAME cli_end_to_end
    COMMAND $<TARGET_FILE:chainsdp>
        --file "${_fixtures}/tiny_identity.dat-s" --eps 1e-8 --verbose 1)
set_tests_properties(cli_end_to_end PROPERTIES
    PASS_REGULAR_EXPRESSION "Status[ ]*: OPTIMAL"
    LABELS "integration"
    TIMEOUT 60)
add_test(NAME cli_lp_block
    COMMAND $<TARGET_FILE:chainsdp>
        -f "${_fixtures}/lp_block.dat-s" -o "${CMAKE_CURRENT_BINARY_DIR}/cli_lp_block.npz" -e 1e-8 -v 1)
set_tests_properties(cli_lp_block PROPERTIES
    PASS_REGULAR_EXPRESSION "Status[ ]*: OPTIMAL.*Primal obj[ ]*: -6\\.500000e-01"
    LABELS "integration"
    TIMEOUT 60)

# Install the package, then build and run a consumer of the Core component and,
# in a GPU build, of the CUDA component.
configure_file(
    package/run_install_consumer.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/run_install_consumer.cmake"
    @ONLY)
add_test(NAME installed_package_consumer
    COMMAND "${CMAKE_COMMAND}"
        -DTEST_CONFIG=$<CONFIG>
        -P "${CMAKE_CURRENT_BINARY_DIR}/run_install_consumer.cmake")
set_tests_properties(installed_package_consumer PROPERTIES
    RESOURCE_LOCK chainsdp_gpu
    LABELS "package;install"
    TIMEOUT 300)

# Fixed choices on the command line, and exit status 2 for a point short of the tolerance.
add_test(NAME cli_fixed_choices
    COMMAND $<TARGET_FILE:chainsdp>
        -f "${_fixtures}/lp_block.dat-s" --cpu --presolve off -e 1e-8 -v 1)
set_tests_properties(cli_fixed_choices PROPERTIES
    PASS_REGULAR_EXPRESSION "Route[ ]*: cpu, direct Schur solver, presolve off"
    LABELS "integration"
    TIMEOUT 60)
add_test(NAME cli_tolerance_not_met
    COMMAND "${CMAKE_COMMAND}" -DEXPECTED=2
        "-DCOMMAND=$<TARGET_FILE:chainsdp>;-f;${_fixtures}/lp_block.dat-s;-i;1;-v;0"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/support/expect_status.cmake")
set_tests_properties(cli_tolerance_not_met PROPERTIES TIMEOUT 60)
add_test(NAME cli_help_contract
    COMMAND $<TARGET_FILE:chainsdp> --help)
set_tests_properties(cli_help_contract PROPERTIES
    PASS_REGULAR_EXPRESSION "--presolve <mode>"
    TIMEOUT 10)
add_test(NAME cli_version COMMAND $<TARGET_FILE:chainsdp> --version)
set_tests_properties(cli_version PROPERTIES
    PASS_REGULAR_EXPRESSION "^ChainSDP ${PROJECT_VERSION}\n$"
    TIMEOUT 10)

# Invalid numeric arguments are rejected before the input path is opened.
add_test(NAME cli_rejects_invalid_numeric
    COMMAND $<TARGET_FILE:chainsdp>
        -f ${CMAKE_CURRENT_BINARY_DIR}/unused.npz --eps nan)
set_tests_properties(cli_rejects_invalid_numeric PROPERTIES
    WILL_FAIL TRUE
    TIMEOUT 10)

chainsdp_add_cxx_test(psd_groups_contract 30
    chainsdp_core chainsdp_internal_headers)
chainsdp_add_cxx_test(schur_edge_ports_contract 60
    chainsdp_core chainsdp_internal_headers)
chainsdp_add_cxx_test(schur_component_layout_contract 60
    chainsdp_core chainsdp_internal_headers)
chainsdp_add_cxx_test(schur_panel_batch_schedule_contract 30
    chainsdp_internal_headers)

if(CHAINSDP_HAVE_CHOLMOD)
    chainsdp_add_cxx_test(schur_parallel_setup_contract 60
        chainsdp_structured_symbolic chainsdp_internal_headers)
    if(CHAINSDP_WARNINGS_AS_ERRORS)
        target_compile_options(test_schur_parallel_setup_contract PRIVATE -Werror)
    endif()
    chainsdp_add_cxx_test(schur_supernodal_plan_contract 60
        chainsdp_structured_symbolic chainsdp_internal_headers)
endif()

# ---- GPU tests ----

if(CHAINSDP_USE_GPU)
    include(ChainSDPCudaTarget)

    # A GPU test skips (exit code 77) without a CUDA device and holds the GPU lock.
    set(_gpu_test_properties
        RESOURCE_LOCK chainsdp_gpu
        SKIP_RETURN_CODE 77
        TIMEOUT 120)

    # chainsdp_add_gpu_test(<name> [<libraries...>]): gpu/test_<name>.cu, linked
    # with the CUDA backend unless libraries are given.
    function(chainsdp_add_gpu_test name)
        set(libraries ${ARGN})
        if(NOT libraries)
            set(libraries chainsdp_cuda chainsdp_internal_headers chainsdp_cuda_internal_headers)
        endif()
        add_executable(test_${name} "gpu/test_${name}.cu")
        target_link_libraries(test_${name} PRIVATE ${libraries})
        target_include_directories(test_${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/support")
        chainsdp_configure_cuda_target(test_${name})
        add_test(NAME ${name} COMMAND $<TARGET_FILE:test_${name}>)
        set_tests_properties(${name} PROPERTIES
            ENVIRONMENT "CUDA_MODULE_LOADING=EAGER"
            ${_gpu_test_properties})
    endfunction()

    chainsdp_add_gpu_test(solve_gpu_contract)
    # The message with which the stage solver leaves a problem to cuDSS.
    set_tests_properties(solve_gpu_contract PROPERTIES FAIL_REGULAR_EXPRESSION "using cuDSS")
    if(CHAINSDP_WITH_SPRUCE)
        target_compile_definitions(test_solve_gpu_contract PRIVATE CHAINSDP_WITH_SPRUCE)
    endif()
    # The command line, which refers to no function of the GPU library, reaches it.
    add_test(NAME cli_gpu
        COMMAND $<TARGET_FILE:chainsdp> -g -f "${_fixtures}/lp_block.dat-s" -e 1e-8 -v 1)
    set_tests_properties(cli_gpu PROPERTIES
        PASS_REGULAR_EXPRESSION "Status[ ]*: OPTIMAL.*Route[ ]*: gpu"
        SKIP_REGULAR_EXPRESSION "error: no CUDA device"
        RESOURCE_LOCK chainsdp_gpu
        LABELS "integration"
        TIMEOUT 120)
    chainsdp_add_gpu_test(gpu_operator_contract)
    chainsdp_add_gpu_test(schur_operator_contract)
    chainsdp_add_gpu_test(sos_free_solution_contract)
    add_test(NAME sos_free_solution_contract_cpu
        COMMAND $<TARGET_FILE:test_sos_free_solution_contract> --cpu)
    set_tests_properties(sos_free_solution_contract_cpu PROPERTIES TIMEOUT 60)
    chainsdp_add_gpu_test(pcr_contract)
    chainsdp_add_gpu_test(stage_pcr_contract)
    chainsdp_add_gpu_test(schur_assembly_integration)
    chainsdp_add_gpu_test(cone_algebra_contract)
    chainsdp_add_gpu_test(cone_finite_contract)
    chainsdp_add_gpu_test(cudss_solve_contract)
    chainsdp_add_gpu_test(newton_krylov_contract)
    chainsdp_add_gpu_test(cudss_deterministic_contract)
    chainsdp_add_gpu_test(second_order_contract)
endif()
