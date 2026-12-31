include_guard(GLOBAL)

function(chainsdp_configure_cuda_target target)
    target_compile_features(${target} PRIVATE cuda_std_17)
    target_compile_options(${target} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    if(CMAKE_CUDA_ARCHITECTURES)
        set_target_properties(${target} PROPERTIES
            CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
    endif()
endfunction()
