pybind11_add_module(_chainsdp_core MODULE _core_bindings.cpp)
target_compile_features(_chainsdp_core PRIVATE cxx_std_17)
target_compile_options(_chainsdp_core PRIVATE -Wall -Wextra)
target_compile_definitions(_chainsdp_core PRIVATE CHAINSDP_VERSION="${PROJECT_VERSION}")
target_link_libraries(_chainsdp_core PRIVATE chainsdp_core)
if(TARGET chainsdp_cuda)
    target_link_libraries(_chainsdp_core PRIVATE chainsdp_cuda)
    target_compile_definitions(_chainsdp_core PRIVATE CHAINSDP_HAS_GPU)
endif()
# The symbols of the bundled archives stay apart from those of other modules in the process.
target_link_options(_chainsdp_core PRIVATE "LINKER:--exclude-libs,ALL")
# Python may have loaded a libstdc++ older than that of the compiler, as on clusters: the module brings its own
# where the static library is installed.
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_LINK_OPTIONS -static-libstdc++ -static-libgcc)
check_cxx_source_compiles("#include <string>
int main(int argc, char **) { return std::string(argc, 'x').size() > 9; }" CHAINSDP_HAVE_STATIC_LIBSTDCXX)
unset(CMAKE_REQUIRED_LINK_OPTIONS)
if(CHAINSDP_HAVE_STATIC_LIBSTDCXX)
    target_link_options(_chainsdp_core PRIVATE -static-libstdc++ -static-libgcc)
endif()
# The module is built where it is used: it finds MKL, SuiteSparse and cuDSS again where they were at the build.
set_target_properties(_chainsdp_core PROPERTIES INSTALL_RPATH_USE_LINK_PATH TRUE)
install(TARGETS _chainsdp_core LIBRARY DESTINATION chainsdp COMPONENT python)
