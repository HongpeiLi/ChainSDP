cmake_minimum_required(VERSION 3.20)

if(POLICY CMP0074)
    cmake_policy(SET CMP0074 NEW)
endif()
if(POLICY CMP0144)
    cmake_policy(SET CMP0144 NEW)
endif()

project(ChainSDP VERSION 0.1.0 LANGUAGES C)

include(CTest)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE BOOL
    "Export compile_commands.json for IDEs")
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CHAINSDP_USE_GPU OFF CACHE STRING "The CUDA backend: ON, OFF, or AUTO, on where CUDA and cuDSS are found")
option(CHAINSDP_BUILD_PYTHON "Build the Python module" OFF)
option(CHAINSDP_WARNINGS_AS_ERRORS "Treat project C/C++ warnings as errors" OFF)
option(CHAINSDP_ENABLE_SANITIZERS "Enable CPU AddressSanitizer and UBSan" OFF)
option(CHAINSDP_WITH_SPRUCE "Build the Spruce presolve; fetches Spruce" ON)
set(CHAINSDP_SPRUCE_REPOSITORY "https://github.com/HongpeiLi/spruce.git" CACHE STRING "Spruce repository")
set(CHAINSDP_SPRUCE_TAG "v0.1.2" CACHE STRING "Spruce release to build")
set(CHAINSDP_INSTALL_RPATH "" CACHE STRING
    "Semicolon-separated RPATH for installed ChainSDP executables (empty is relocatable and relies on the system loader or HPC modules)")
set(CHAINSDP_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/ChainSDP"
    CACHE STRING "Directory for the ChainSDP CMake package")
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# The source distribution for PyPI carries Spruce, so that building it needs neither git nor the network.
# scikit-build-core configures the project once to make one, only to fetch it.
set(_chainsdp_bundled_spruce "${CMAKE_CURRENT_SOURCE_DIR}/third_party/spruce")
if(SKBUILD_STATE STREQUAL "sdist")
    include(FetchContent)
    FetchContent_Populate(bundled_spruce
        GIT_REPOSITORY "${CHAINSDP_SPRUCE_REPOSITORY}"
        GIT_TAG "${CHAINSDP_SPRUCE_TAG}"
        SOURCE_DIR "${_chainsdp_bundled_spruce}")
    return()
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/PKG-INFO" AND NOT FETCHCONTENT_SOURCE_DIR_SPRUCE)
    set(FETCHCONTENT_SOURCE_DIR_SPRUCE "${_chainsdp_bundled_spruce}")
endif()

if(CHAINSDP_BUILD_PYTHON)
    enable_language(CXX)
    find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)
    # Where pip puts the cuDSS of nvidia-cudss-cu12 and nvidia-cudss-cu13, for FindcuDSS.cmake
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c "import sysconfig; print(sysconfig.get_path('platlib'))"
        OUTPUT_VARIABLE CHAINSDP_PYTHON_PACKAGES OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()
if(CHAINSDP_BUILD_PYTHON OR CHAINSDP_USE_GPU STREQUAL "AUTO")
    include(ChainSDPDetectGPU)
endif()

if(CHAINSDP_ENABLE_SANITIZERS)
    if(CHAINSDP_USE_GPU)
        message(FATAL_ERROR
            "CHAINSDP_ENABLE_SANITIZERS currently supports CPU builds only; use "
            "compute-sanitizer for CUDA targets")
    endif()
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
        add_link_options(-fsanitize=address,undefined)
    else()
        message(FATAL_ERROR
            "CHAINSDP_ENABLE_SANITIZERS requires GCC or Clang")
    endif()
endif()

include(ChainSDPDependencies)

if(CHAINSDP_HAVE_CHOLMOD OR BUILD_TESTING)
    # The supernodal symbolic-plan module and the structured Schur tests are
    # C++17, also in CPU-only builds.
    enable_language(CXX)
endif()

if(CHAINSDP_USE_GPU)
    if((NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR
        "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "") AND
       DEFINED ENV{CUDAARCHS} AND NOT "$ENV{CUDAARCHS}" STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES "$ENV{CUDAARCHS}" CACHE STRING
            "CUDA architectures" FORCE)
    endif()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR
       "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "" OR
       "${CMAKE_CUDA_ARCHITECTURES}" MATCHES "^(OFF|FALSE|NO|0)$")
        message(FATAL_ERROR
            "CHAINSDP_USE_GPU=ON requires an explicit CMAKE_CUDA_ARCHITECTURES "
            "(for example 80 for A100 or 90 for H100). The nvcc default is "
            "not safe for HPC deployment or cross-compilation.")
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit 12.6 REQUIRED)
    find_package(cuDSS REQUIRED)
    include(ChainSDPCudaTarget)
    if(CHAINSDP_INSTALL_RPATH)
        message(STATUS "Installed CUDA runtime search path: ${CHAINSDP_INSTALL_RPATH}")
    else()
        message(STATUS
            "Installed CUDA executables will use the system loader/HPC module "
            "environment for CUDA and cuDSS (set CHAINSDP_INSTALL_RPATH to embed a path)")
    endif()
endif()

if(CHAINSDP_WITH_SPRUCE)
    # Spruce, a dependency-free C presolver, whose objects go into chainsdp_core;
    # -DFETCHCONTENT_SOURCE_DIR_SPRUCE=<path> uses a local checkout instead.
    include(FetchContent)
    set(SPRUCE_BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(CHAINSDP_SAVED_BUILD_SHARED_LIBS "${BUILD_SHARED_LIBS}")
    set(BUILD_SHARED_LIBS OFF)
    FetchContent_Declare(spruce GIT_REPOSITORY "${CHAINSDP_SPRUCE_REPOSITORY}" GIT_TAG "${CHAINSDP_SPRUCE_TAG}")
    FetchContent_MakeAvailable(spruce)
    set(BUILD_SHARED_LIBS "${CHAINSDP_SAVED_BUILD_SHARED_LIBS}")
endif()
add_subdirectory(src)
add_subdirectory(apps)
if(CHAINSDP_BUILD_PYTHON)
    add_subdirectory(python_bindings)
endif()

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()

install(TARGETS chainsdp_core
    EXPORT ChainSDPCoreTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
if(TARGET chainsdp_cuda)
    install(TARGETS chainsdp_cuda
        EXPORT ChainSDPCUDATargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
endif()
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")

set(CHAINSDP_CONFIG_WITH_CHOLMOD "${CHAINSDP_HAVE_CHOLMOD}")
set(CHAINSDP_CONFIG_WITH_MATIO "${CHAINSDP_HAVE_MATIO}")
set(CHAINSDP_CONFIG_WITH_PARDISO "${CHAINSDP_USE_PARDISO}")
# Remember where mkl_rt was at build time so an installed consumer finds it
# without MKLROOT; MKLROOT and CMAKE_PREFIX_PATH still take precedence.
set(CHAINSDP_CONFIG_MKL_RT_HINT "")
foreach(_chainsdp_mkl_candidate IN ITEMS "${CHAINSDP_BLAS_LIB}" "${CHAINSDP_LAPACK_LIB}")
    if(_chainsdp_mkl_candidate MATCHES "mkl_rt" AND EXISTS "${_chainsdp_mkl_candidate}")
        get_filename_component(CHAINSDP_CONFIG_MKL_RT_HINT "${_chainsdp_mkl_candidate}" DIRECTORY)
        break()
    endif()
endforeach()
set(CHAINSDP_CONFIG_WITH_CUDA "${CHAINSDP_USE_GPU}")
# The same for cuDSS; cuDSS_ROOT and CUDSS_ROOT take precedence.
set(CHAINSDP_CONFIG_CUDSS_HINTS "")
if(CHAINSDP_USE_GPU)
    get_filename_component(_chainsdp_cudss_library_dir "${cuDSS_LIBRARY}" DIRECTORY)
    set(CHAINSDP_CONFIG_CUDSS_HINTS "${cuDSS_INCLUDE_DIR};${_chainsdp_cudss_library_dir}")
endif()
configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ChainSDPConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/ChainSDPConfig.cmake"
    INSTALL_DESTINATION "${CHAINSDP_INSTALL_CMAKEDIR}")
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/ChainSDPConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMinorVersion)

install(EXPORT ChainSDPCoreTargets
    FILE ChainSDPCoreTargets.cmake
    NAMESPACE ChainSDP::
    DESTINATION "${CHAINSDP_INSTALL_CMAKEDIR}")
if(TARGET chainsdp_cuda)
    install(EXPORT ChainSDPCUDATargets
        FILE ChainSDPCUDATargets.cmake
        NAMESPACE ChainSDP::
        DESTINATION "${CHAINSDP_INSTALL_CMAKEDIR}")
endif()
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/ChainSDPConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/ChainSDPConfigVersion.cmake"
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/FindcuDSS.cmake"
    DESTINATION "${CHAINSDP_INSTALL_CMAKEDIR}")
