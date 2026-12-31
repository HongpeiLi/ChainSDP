include_guard(GLOBAL)

# CHAINSDP_USE_GPU=AUTO becomes ON where a CUDA compiler, the toolkit and cuDSS are found, and else OFF.
# The cache keeps AUTO, so that every configuration looks again.
if(CHAINSDP_USE_GPU STREQUAL "AUTO")
    set(CHAINSDP_USE_GPU OFF)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        find_package(CUDAToolkit 12.6 QUIET)
        find_package(cuDSS QUIET)
    endif()
    if(NOT CMAKE_CUDA_COMPILER)
        message(STATUS "GPU backend: off, no CUDA compiler was found")
    elseif(NOT CUDAToolkit_FOUND)
        message(STATUS "GPU backend: off, CUDA 12.6.2 or newer was not found")
    elseif(NOT cuDSS_FOUND)
        message(STATUS "GPU backend: off, cuDSS was not found (set CUDSS_ROOT)")
    else()
        set(CHAINSDP_USE_GPU ON)
        message(STATUS "GPU backend: on, with CUDA ${CUDAToolkit_VERSION} and ${cuDSS_LIBRARY}")
    endif()
endif()

# Without CMAKE_CUDA_ARCHITECTURES or CUDAARCHS the code is for the GPUs of this machine, or, when it has
# none, for the A100, the H100 and what is newer.
if(CHAINSDP_USE_GPU AND NOT CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES "")
    find_program(CHAINSDP_NVIDIA_SMI nvidia-smi)
    if(CHAINSDP_NVIDIA_SMI)
        execute_process(
            COMMAND "${CHAINSDP_NVIDIA_SMI}" --query-gpu=compute_cap --format=csv,noheader
            OUTPUT_VARIABLE _chainsdp_capabilities ERROR_QUIET)
        string(REGEX MATCHALL "[0-9]+[.][0-9]+" CMAKE_CUDA_ARCHITECTURES "${_chainsdp_capabilities}")
        list(TRANSFORM CMAKE_CUDA_ARCHITECTURES REPLACE "[.]" "")
        list(REMOVE_DUPLICATES CMAKE_CUDA_ARCHITECTURES)
    endif()
    if(NOT CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 80 90)
    endif()
    message(STATUS "GPU backend: for the CUDA architectures ${CMAKE_CUDA_ARCHITECTURES}")
endif()
