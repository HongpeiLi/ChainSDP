set(CHAINSDP_CUDA_SOURCES
    core/ipm_gpu_problem.cu
    core/ipm_gpu_solver.cu
    cones/ipm_gpu_cone.cu
    linear/ipm_gpu_chol.cu
    linear/ipm_gpu_component_supernodal.cu
    linear/ipm_gpu_pcr.cu
    linear/ipm_gpu_schur.cu
    linear/ipm_gpu_stage_pcr.cu)

set(CHAINSDP_CUDA_INTERNAL_INCLUDE_DIRS
    "${CMAKE_CURRENT_SOURCE_DIR}/core"
    "${CMAKE_CURRENT_SOURCE_DIR}/cones"
    "${CMAKE_CURRENT_SOURCE_DIR}/linear")
add_library(chainsdp_cuda_internal_headers INTERFACE)
target_include_directories(chainsdp_cuda_internal_headers INTERFACE
    ${CHAINSDP_CUDA_INTERNAL_INCLUDE_DIRS})
target_link_libraries(chainsdp_cuda_internal_headers INTERFACE chainsdp_internal_headers cuDSS::cuDSS)

add_library(chainsdp_cuda STATIC ${CHAINSDP_CUDA_SOURCES})
add_library(ChainSDP::CUDA ALIAS chainsdp_cuda)
set_target_properties(chainsdp_cuda PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_SEPARABLE_COMPILATION OFF
    EXPORT_NAME CUDA)
target_include_directories(chainsdp_cuda
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CHAINSDP_INTERNAL_INCLUDE_DIRS}
        ${CHAINSDP_CUDA_INTERNAL_INCLUDE_DIRS})
target_link_libraries(chainsdp_cuda
    PRIVATE
        chainsdp_core
        Threads::Threads
        CUDA::cublas
        CUDA::cusolver
        CUDA::cusparse
        CUDA::cudart
        cuDSS::cuDSS)
# chainsdp_solve, in chainsdp_core, refers to the GPU solver weakly: linking this
# library is what brings it in.
target_link_options(chainsdp_cuda INTERFACE "LINKER:-u,ipm_solve_gpu")
# The archive holds C++ code. CMake brings the C++ runtime only to projects that
# enable C++, and an application in C need not.
target_link_libraries(chainsdp_cuda INTERFACE $<INSTALL_INTERFACE:stdc++>)
if(CHAINSDP_HAVE_CHOLMOD)
    # Bundle the internal plan constructor into the installed CUDA archive;
    # do not leave an unexported static-library dependency behind.
    target_sources(chainsdp_cuda PRIVATE
        $<TARGET_OBJECTS:chainsdp_structured_symbolic>)
    target_link_libraries(chainsdp_cuda PRIVATE ChainSDPDeps::CHOLMOD)
    target_compile_definitions(chainsdp_cuda PRIVATE CHAINSDP_CUDA_HAVE_CHOLMOD_PLAN=1)
endif()
chainsdp_configure_cuda_target(chainsdp_cuda)
