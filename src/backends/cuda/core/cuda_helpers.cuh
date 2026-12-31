/*
Copyright 2026 Hongpei Li

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

#pragma once

/* Error-check macros and small device helpers of the GPU solver. */

#include "parameters.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudss.h>
#include <cusolverDn.h>
#include <cusparse.h>
#include <stdio.h>

#if CUSOLVER_VERSION < 11701
#error "ChainSDP needs CUDA 12.6.2 or newer, whose cuSOLVER has batched eigenvalue problems (cusolverDnXsyevBatched)"
#endif

/* ----------- error checks: a failed CUDA call ends the solve --------------- */

/* Thrown by the checks below once they have reported the call; ipm_solve_gpu catches it. What the solve had
 * allocated on the device is not released. */
struct gpu_error_t
{
};

#define CUDA_CHECK(stmt)                                                                                               \
    do                                                                                                                 \
    {                                                                                                                  \
        cudaError_t _e = (stmt);                                                                                       \
        if (_e != cudaSuccess)                                                                                         \
        {                                                                                                              \
            fprintf(stderr, "[gpu] error: %s:%d: %s: %s\n", __FILE__, __LINE__, #stmt, cudaGetErrorString(_e));        \
            throw gpu_error_t();                                                                                       \
        }                                                                                                              \
    } while (0)

#define CUBLAS_CHECK(stmt)                                                                                             \
    do                                                                                                                 \
    {                                                                                                                  \
        cublasStatus_t _s = (stmt);                                                                                    \
        if (_s != CUBLAS_STATUS_SUCCESS)                                                                               \
        {                                                                                                              \
            fprintf(stderr, "[gpu] error: %s:%d: %s: cuBLAS status %d\n", __FILE__, __LINE__, #stmt, (int)_s);         \
            throw gpu_error_t();                                                                                       \
        }                                                                                                              \
    } while (0)

#define CUSOLVER_CHECK(stmt)                                                                                           \
    do                                                                                                                 \
    {                                                                                                                  \
        cusolverStatus_t _s = (stmt);                                                                                  \
        if (_s != CUSOLVER_STATUS_SUCCESS)                                                                             \
        {                                                                                                              \
            fprintf(stderr, "[gpu] error: %s:%d: %s: cuSOLVER status %d\n", __FILE__, __LINE__, #stmt, (int)_s);       \
            throw gpu_error_t();                                                                                       \
        }                                                                                                              \
    } while (0)

#define CUSPARSE_CHECK(stmt)                                                                                           \
    do                                                                                                                 \
    {                                                                                                                  \
        cusparseStatus_t _s = (stmt);                                                                                  \
        if (_s != CUSPARSE_STATUS_SUCCESS)                                                                             \
        {                                                                                                              \
            fprintf(stderr, "[gpu] error: %s:%d: %s: cuSPARSE status %d\n", __FILE__, __LINE__, #stmt, (int)_s);       \
            throw gpu_error_t();                                                                                       \
        }                                                                                                              \
    } while (0)

/* ----------- library handles ----------------------------------------------- */

/* A lack of GPU memory must not reach the create functions of these libraries. Those of cuBLAS 12 and cuDSS 0.7.1 can
 * then free a pointer that is not theirs, which ends the process. That of cuSOLVER 12 keeps the memory it did get and
 * leaves the error in a CUDA runtime of its own, where the next call, on whatever handle, finds it and fails too. */
inline bool gpu_memory_for_handle(size_t bytes)
{
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && free_bytes >= bytes)
        return true;
    fprintf(stderr, "[gpu] error: %zu MiB of GPU memory free, too little for a library handle\n", free_bytes >> 20);
    return false;
}

inline cublasStatus_t create_handle(cublasHandle_t *handle)
{
    return gpu_memory_for_handle(CHAINSDP_GPU_HANDLE_BYTES) ? cublasCreate(handle) : CUBLAS_STATUS_ALLOC_FAILED;
}

inline cusolverStatus_t create_handle(cusolverDnHandle_t *handle)
{
    return gpu_memory_for_handle(CHAINSDP_GPU_SOLVER_HANDLE_BYTES) ? cusolverDnCreate(handle)
                                                                   : CUSOLVER_STATUS_ALLOC_FAILED;
}

inline cudssStatus_t create_handle(cudssHandle_t *handle)
{
    return gpu_memory_for_handle(CHAINSDP_GPU_HANDLE_BYTES) ? cudssCreate(handle) : CUDSS_STATUS_ALLOC_FAILED;
}

/* ----------- launch helpers ------------------------------------------------ */

static inline int ceil_div(int a, int b)
{
    return a <= 0 ? 0 : 1 + (a - 1) / b;
}

/* The vector of a symmetric n x n matrix M holds its lower triangle by columns: M(i,j), i >= j, at
 * j*n - j*(j-1)/2 + (i-j), times sqrt(2) off the diagonal, so that <A,X> = svec(A) . svec(X). */
#define CHAINSDP_SQRT2 1.4142135623730950488
#define CHAINSDP_INV_SQRT2 0.7071067811865475244
