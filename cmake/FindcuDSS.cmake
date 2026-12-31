include(FindPackageHandleStandardArgs)

set(CHAINSDP_CUDSS_INC "" CACHE PATH "Directory containing cudss.h")
set(CHAINSDP_CUDSS_LIB "" CACHE FILEPATH "Path to the cuDSS library")
set(cuDSS_ROOT "" CACHE PATH "cuDSS installation prefix")

if(CHAINSDP_CUDSS_INC AND EXISTS "${CHAINSDP_CUDSS_INC}/cudss.h")
    set(cuDSS_INCLUDE_DIR "${CHAINSDP_CUDSS_INC}")
else()
    find_path(cuDSS_INCLUDE_DIR NAMES cudss.h
        HINTS "${cuDSS_ROOT}" ENV CUDSS_ROOT "${CHAINSDP_PYTHON_PACKAGES}/nvidia/cu${CUDAToolkit_VERSION_MAJOR}"
        PATHS ${_chainsdp_cudss_hints}
        PATH_SUFFIXES include)
endif()

if(CHAINSDP_CUDSS_LIB AND EXISTS "${CHAINSDP_CUDSS_LIB}")
    set(cuDSS_LIBRARY "${CHAINSDP_CUDSS_LIB}")
else()
    find_library(cuDSS_LIBRARY NAMES cudss libcudss.so.1 libcudss.so.0
        HINTS "${cuDSS_ROOT}" ENV CUDSS_ROOT "${CHAINSDP_PYTHON_PACKAGES}/nvidia/cu${CUDAToolkit_VERSION_MAJOR}"
        PATHS ${_chainsdp_cudss_hints}
        PATH_SUFFIXES lib lib64)
endif()

find_package_handle_standard_args(cuDSS
    REQUIRED_VARS cuDSS_LIBRARY cuDSS_INCLUDE_DIR)

if(cuDSS_FOUND AND NOT TARGET cuDSS::cuDSS)
    add_library(cuDSS::cuDSS UNKNOWN IMPORTED GLOBAL)
    set_target_properties(cuDSS::cuDSS PROPERTIES
        IMPORTED_LOCATION "${cuDSS_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${cuDSS_INCLUDE_DIR}")
endif()

mark_as_advanced(cuDSS_INCLUDE_DIR cuDSS_LIBRARY)
