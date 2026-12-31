include_guard(GLOBAL)

# BLAS/LAPACK ---------------------------------------------------------------
# Explicit paths select one BLAS/LAPACK where several vendor implementations
# coexist (common on HPC systems); cpu_cone_cholesky_contract checks the choice.
set(CHAINSDP_LAPACK_DIR "" CACHE PATH
    "Optional directory hint containing liblapack")
set(CHAINSDP_BLAS_DIR "" CACHE PATH
    "Optional directory hint containing libblas")
set(CHAINSDP_LAPACK_LIB "" CACHE FILEPATH "Explicit LAPACK library")
set(CHAINSDP_BLAS_LIB "" CACHE FILEPATH "Explicit BLAS library")

# MKL, where MKLROOT or the loader's path has it, as the one library libmkl_rt with BLAS, LAPACK and PARDISO.
# FindBLAS would take MKL's layered libraries, which fail in a module that Python loads.
if(NOT CHAINSDP_LAPACK_LIB AND NOT CHAINSDP_BLAS_LIB AND
   NOT CHAINSDP_LAPACK_DIR AND NOT CHAINSDP_BLAS_DIR AND NOT BLA_VENDOR)
    find_library(CHAINSDP_MKL_RT NAMES mkl_rt libmkl_rt.so.2 libmkl_rt.so.1
        HINTS ENV MKLROOT ENV LD_LIBRARY_PATH
        PATH_SUFFIXES lib lib/intel64 lib/intel64_lin)
    if(CHAINSDP_MKL_RT)
        set(CHAINSDP_LAPACK_LIB "${CHAINSDP_MKL_RT}")
        set(CHAINSDP_BLAS_LIB "${CHAINSDP_MKL_RT}")
    endif()
endif()

set(_chainsdp_explicit_linalg OFF)
if(CHAINSDP_LAPACK_LIB AND CHAINSDP_BLAS_LIB)
    set(_chainsdp_explicit_linalg ON)
    message(STATUS "Using explicit LAPACK: ${CHAINSDP_LAPACK_LIB}")
    message(STATUS "Using explicit BLAS: ${CHAINSDP_BLAS_LIB}")
else()
    if(CHAINSDP_LAPACK_DIR)
        find_library(CHAINSDP_LAPACK_LIB_FOUND NAMES lapack liblapack.so.3
            HINTS "${CHAINSDP_LAPACK_DIR}" NO_DEFAULT_PATH)
    endif()
    if(CHAINSDP_BLAS_DIR)
        find_library(CHAINSDP_BLAS_LIB_FOUND NAMES blas libblas.so.3
            HINTS "${CHAINSDP_BLAS_DIR}" NO_DEFAULT_PATH)
    endif()
    if(CHAINSDP_LAPACK_LIB_FOUND AND CHAINSDP_BLAS_LIB_FOUND)
        set(CHAINSDP_LAPACK_LIB "${CHAINSDP_LAPACK_LIB_FOUND}")
        set(CHAINSDP_BLAS_LIB "${CHAINSDP_BLAS_LIB_FOUND}")
        message(STATUS "Using reference netlib LAPACK: ${CHAINSDP_LAPACK_LIB}")
        message(STATUS "Using reference netlib BLAS: ${CHAINSDP_BLAS_LIB}")
    else()
        find_package(BLAS REQUIRED)
        find_package(LAPACK REQUIRED)
        set(CHAINSDP_LAPACK_LIB ${LAPACK_LIBRARIES})
        set(CHAINSDP_BLAS_LIB ${BLAS_LIBRARIES})
    endif()
endif()

# The exported solver target refers to stable imported dependency names rather
# than embedding build-machine absolute paths. ChainSDPConfig.cmake
# recreates these targets after discovery in the consumer environment.
add_library(ChainSDPDeps::LAPACK INTERFACE IMPORTED GLOBAL)
set_property(TARGET ChainSDPDeps::LAPACK PROPERTY
    INTERFACE_LINK_LIBRARIES "${CHAINSDP_LAPACK_LIB}")
add_library(ChainSDPDeps::BLAS INTERFACE IMPORTED GLOBAL)
set_property(TARGET ChainSDPDeps::BLAS PROPERTY
    INTERFACE_LINK_LIBRARIES "${CHAINSDP_BLAS_LIB}")

find_package(ZLIB REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS C)

# Sparse CPU linear solvers -------------------------------------------------
find_library(CHAINSDP_AMD_LIB NAMES amd libamd.so.2 REQUIRED)
message(STATUS "Using AMD: ${CHAINSDP_AMD_LIB}")
add_library(ChainSDPDeps::AMD UNKNOWN IMPORTED GLOBAL)
set_target_properties(ChainSDPDeps::AMD PROPERTIES
    IMPORTED_LOCATION "${CHAINSDP_AMD_LIB}")

find_path(CHAINSDP_CHOLMOD_INC NAMES cholmod.h PATH_SUFFIXES suitesparse)
find_library(CHAINSDP_CHOLMOD_LIB NAMES cholmod libcholmod.so.3)
set(CHAINSDP_CHOLMOD_EXTRA_LIBS "")
if(CHAINSDP_CHOLMOD_INC AND CHAINSDP_CHOLMOD_LIB)
    set(CHAINSDP_HAVE_CHOLMOD ON)
    foreach(dependency colamd camd ccolamd suitesparseconfig metis)
        find_library(CHAINSDP_DEP_${dependency} NAMES ${dependency})
        if(CHAINSDP_DEP_${dependency})
            list(APPEND CHAINSDP_CHOLMOD_EXTRA_LIBS ${CHAINSDP_DEP_${dependency}})
        endif()
    endforeach()
    add_library(ChainSDPDeps::CHOLMOD INTERFACE IMPORTED GLOBAL)
    set_property(TARGET ChainSDPDeps::CHOLMOD PROPERTY
        INTERFACE_LINK_LIBRARIES
        "${CHAINSDP_CHOLMOD_LIB};${CHAINSDP_CHOLMOD_EXTRA_LIBS}")
    message(STATUS "Using CHOLMOD: ${CHAINSDP_CHOLMOD_LIB}")
else()
    set(CHAINSDP_HAVE_CHOLMOD OFF)
    message(STATUS "CHOLMOD not found; using built-in scalar Cholesky")
endif()

set(_chainsdp_pardiso_default OFF)
if(_chainsdp_explicit_linalg AND
   (CHAINSDP_BLAS_LIB MATCHES "mkl_rt" OR CHAINSDP_LAPACK_LIB MATCHES "mkl_rt"))
    set(_chainsdp_pardiso_default ON)
endif()
option(CHAINSDP_USE_PARDISO "Use MKL PARDISO for sparse Schur factorization"
    ${_chainsdp_pardiso_default})

set(CHAINSDP_CORE_LINK_LIBS
    ZLIB::ZLIB
    ChainSDPDeps::LAPACK
    ChainSDPDeps::BLAS)
if(CHAINSDP_HAVE_CHOLMOD)
    list(APPEND CHAINSDP_CORE_LINK_LIBS ChainSDPDeps::CHOLMOD)
endif()
list(APPEND CHAINSDP_CORE_LINK_LIBS ChainSDPDeps::AMD)
if(UNIX)
    list(APPEND CHAINSDP_CORE_LINK_LIBS m)
endif()

# Optional MAT parser -------------------------------------------------------
option(CHAINSDP_WITH_MATIO "Enable MAT file parsing via libmatio" ON)
option(CHAINSDP_FETCH_MATIO "Fetch matio when no system installation is found" OFF)
set(CHAINSDP_MATIO_TARGET "")
set(CHAINSDP_MATIO_INCLUDE_DIRS "")
set(CHAINSDP_HAVE_MATIO OFF)
if(CHAINSDP_WITH_MATIO)
    find_path(MATIO_INCLUDE_DIR NAMES matio.h)
    find_library(MATIO_LIBRARY NAMES matio)
    if(MATIO_INCLUDE_DIR AND MATIO_LIBRARY)
        set(CHAINSDP_MATIO_TARGET "${MATIO_LIBRARY}")
        set(CHAINSDP_MATIO_INCLUDE_DIRS "${MATIO_INCLUDE_DIR}")
        set(CHAINSDP_HAVE_MATIO ON)
        message(STATUS "Using system matio: ${MATIO_LIBRARY}")
    elseif(CHAINSDP_FETCH_MATIO)
        include(FetchContent)
        set(MATIO_SHARED OFF CACHE BOOL "Build static libmatio" FORCE)
        set(MATIO_MAT73 OFF CACHE BOOL "Disable MAT73" FORCE)
        set(MATIO_WITH_ZLIB ON CACHE BOOL "Enable ZLIB" FORCE)
        set(MATIO_PIC ON CACHE BOOL "Enable PIC" FORCE)
        # matio 1.5.x uses strdup/mkdtemp and expects GNU C extensions. Keep
        # the solver itself on strict C11 while configuring the dependency in
        # its supported dialect.
        set(_chainsdp_saved_c_extensions "${CMAKE_C_EXTENSIONS}")
        set(CMAKE_C_EXTENSIONS ON)
        FetchContent_Declare(matio
            GIT_REPOSITORY https://github.com/tbeu/matio.git
            GIT_TAG v1.5.23
            GIT_SHALLOW TRUE
            GIT_SUBMODULES ""
            GIT_SUBMODULES_RECURSE FALSE)
        FetchContent_MakeAvailable(matio)
        set(CMAKE_C_EXTENSIONS "${_chainsdp_saved_c_extensions}")
        set(CHAINSDP_MATIO_TARGET matio)
        set(CHAINSDP_MATIO_INCLUDE_DIRS
            "${matio_SOURCE_DIR}/src" "${matio_BINARY_DIR}")
        set(CHAINSDP_HAVE_MATIO ON)
    else()
        message(STATUS
            "matio not found; MAT input disabled (set CHAINSDP_FETCH_MATIO=ON to fetch it)")
    endif()
endif()

if(CHAINSDP_HAVE_MATIO)
    set(_chainsdp_matio_backend "${CHAINSDP_MATIO_TARGET}")
    add_library(ChainSDPDeps::Matio INTERFACE IMPORTED GLOBAL)
    set_property(TARGET ChainSDPDeps::Matio PROPERTY
        INTERFACE_LINK_LIBRARIES "${_chainsdp_matio_backend}")
    set(CHAINSDP_MATIO_TARGET ChainSDPDeps::Matio)
endif()
