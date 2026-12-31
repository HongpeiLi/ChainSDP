set(CHAINSDP_CORE_SOURCES
    common/blas_runtime.c
    common/env.c
    common/options.c
    common/utils.c
    model/ipm_problem.c
    model/problem.c
    io/mat_parser.c
    io/model_parser.c
    io/npz_reader.c
    io/npz_writer.c
    io/parser.c
    io/sdpa_parser.c
    ipm/ipm_solver.c
    cones/ipm_cone.c
    linear/cpu/ipm_chol.c
    linear/schur/ipm_schur.c
    linear/schur/schur_pattern.c
    route/check.c
    route/route.c
    route/solve.c
    route/structure.c)

# Private headers are shared with in-tree apps/tests, but never installed or
# exposed through ChainSDP::Core.
set(CHAINSDP_INTERNAL_INCLUDE_DIRS
    "${CMAKE_CURRENT_SOURCE_DIR}/common"
    "${CMAKE_CURRENT_SOURCE_DIR}/model"
    "${CMAKE_CURRENT_SOURCE_DIR}/io"
    "${CMAKE_CURRENT_SOURCE_DIR}/ipm"
    "${CMAKE_CURRENT_SOURCE_DIR}/cones"
    "${CMAKE_CURRENT_SOURCE_DIR}/linear/cpu"
    "${CMAKE_CURRENT_SOURCE_DIR}/linear/schur"
    "${CMAKE_CURRENT_SOURCE_DIR}/linear/structured"
    "${CMAKE_CURRENT_SOURCE_DIR}/presolve"
    "${CMAKE_CURRENT_SOURCE_DIR}/route")
add_library(chainsdp_internal_headers INTERFACE)
target_include_directories(chainsdp_internal_headers INTERFACE
    ${CHAINSDP_INTERNAL_INCLUDE_DIRS})
find_package(Threads REQUIRED)
target_link_libraries(chainsdp_internal_headers INTERFACE Threads::Threads)

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(linear/schur/ipm_schur.c PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
add_library(chainsdp_core STATIC ${CHAINSDP_CORE_SOURCES})
add_library(ChainSDP::Core ALIAS chainsdp_core)

target_include_directories(chainsdp_core
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CHAINSDP_INTERNAL_INCLUDE_DIRS})
target_link_libraries(chainsdp_core
    PRIVATE
        OpenMP::OpenMP_C
        Threads::Threads
        ${CHAINSDP_CORE_LINK_LIBS})
if(MSVC)
    target_compile_options(chainsdp_core PRIVATE /W4)
elseif(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(chainsdp_core PRIVATE -Wall -Wextra)
endif()
if(CHAINSDP_WARNINGS_AS_ERRORS)
    if(MSVC)
        target_compile_options(chainsdp_core PRIVATE /WX)
    elseif(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(chainsdp_core PRIVATE -Werror)
    endif()
endif()
target_compile_definitions(chainsdp_core PRIVATE
    _GNU_SOURCE
    CHAINSDP_VERSION="${PROJECT_VERSION}")
set_target_properties(chainsdp_core PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    EXPORT_NAME Core)

if(CHAINSDP_HAVE_CHOLMOD)
    target_compile_definitions(chainsdp_core PRIVATE CHAINSDP_HAVE_CHOLMOD)
    target_include_directories(chainsdp_core PRIVATE "${CHAINSDP_CHOLMOD_INC}")
endif()
if(CHAINSDP_USE_PARDISO)
    target_compile_definitions(chainsdp_core PRIVATE CHAINSDP_HAVE_PARDISO)
endif()
if(CHAINSDP_HAVE_MATIO)
    target_compile_definitions(chainsdp_core PRIVATE CHAINSDP_HAVE_MATIO)
    target_include_directories(chainsdp_core PRIVATE ${CHAINSDP_MATIO_INCLUDE_DIRS})
    target_link_libraries(chainsdp_core PRIVATE ${CHAINSDP_MATIO_TARGET})
endif()

if(CHAINSDP_WITH_SPRUCE)
    # Spruce's objects are bundled, so that an installed ChainSDP needs no other archive.
    target_sources(chainsdp_core PRIVATE
        presolve/spruce_presolve.c
        $<TARGET_OBJECTS:spruce_objects>)
    target_include_directories(chainsdp_core PRIVATE "${spruce_SOURCE_DIR}/include")
    target_compile_definitions(chainsdp_core PRIVATE CHAINSDP_WITH_SPRUCE)
endif()

# CHOLMOD is confined to construction of implementation-owned supernodal
# plans. Numeric CUDA code consumes plain arrays from this internal library.
if(CHAINSDP_HAVE_CHOLMOD)
    add_library(chainsdp_structured_symbolic OBJECT
        linear/structured/schur_supernodal_plan.cpp)
    target_include_directories(chainsdp_structured_symbolic PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/linear/structured")
    target_include_directories(chainsdp_structured_symbolic PRIVATE
        "${CHAINSDP_CHOLMOD_INC}")
    target_link_libraries(chainsdp_structured_symbolic PRIVATE
        ChainSDPDeps::CHOLMOD)
    target_compile_features(chainsdp_structured_symbolic PUBLIC cxx_std_17)
    target_compile_options(chainsdp_structured_symbolic PRIVATE -Wall -Wextra)
    if(CHAINSDP_WARNINGS_AS_ERRORS)
        target_compile_options(chainsdp_structured_symbolic PRIVATE -Werror)
    endif()
    set_target_properties(chainsdp_structured_symbolic PROPERTIES
        POSITION_INDEPENDENT_CODE ON)
endif()

if(CHAINSDP_USE_GPU)
    add_subdirectory(backends/cuda)
endif()
