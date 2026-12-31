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

/* Helpers shared by the GPU linear backends: vendor-status reporting,
 * overflow-checked sizes, sums with twice the working precision and validation
 * of a stage-chain Schur pattern. */

#pragma once

#include "cuda_helpers.cuh"
#include "parameters.h"
#include "schur_edge_ports.hpp"
#include "utils.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudss.h>
#include <cusolverDn.h>

#include <cstddef>
#include <cstdio>
#include <limits>
#include <type_traits>
#include <vector>

namespace chainsdp_gpu_linear
{

/* A symmetric matrix of order n for cuDSS, one triangle by rows, and a vector whose values are set later. From
 * version 0.8 on, cuDSS has names of its own for the data types and takes a type of the row offsets as well. */
inline cudssStatus_t create_symmetric(
    cudssMatrix_t *matrix, int n, int nnz, int *row_ptr, int *col_ind, double *val, cudssMatrixViewType_t view)
{
    return cudssMatrixCreateCsr(matrix,
                                n,
                                n,
                                nnz,
                                row_ptr,
                                nullptr,
                                col_ind,
                                val,
#if CUDSS_VERSION >= 800
                                CUDSS_R_32I,
                                CUDSS_R_32I,
                                CUDSS_R_64F,
#else
                                CUDA_R_32I,
                                CUDA_R_64F,
#endif
                                CUDSS_MTYPE_SYMMETRIC,
                                view,
                                CUDSS_BASE_ZERO);
}

inline cudssStatus_t create_vector(cudssMatrix_t *matrix, int n)
{
#if CUDSS_VERSION >= 800
    const auto type = CUDSS_R_64F;
#else
    const auto type = CUDA_R_64F;
#endif
    return cudssMatrixCreateDn(matrix, n, 1, n, nullptr, type, CUDSS_LAYOUT_COL_MAJOR);
}

/* The parameter of the mode that keeps a part of the factor in host memory. */
#if CUDSS_VERSION >= 800
constexpr cudssConfigParam_t hybrid_memory_mode = CUDSS_CONFIG_HYBRID_MEMORY_MODE;
#else
constexpr cudssConfigParam_t hybrid_memory_mode = CUDSS_CONFIG_HYBRID_MODE;
#endif

/* Sets up the LDL' factorization of a matrix that must be positive definite, given as CUDSS_MTYPE_SYMMETRIC: pivots
 * are neither searched for nor perturbed, and count_bad_pivots tells how it went. CUDSS_MTYPE_SPD would not do: near
 * convergence rounding can give a Schur matrix clearly negative pivots, on which the Cholesky factorization of cuDSS
 * 0.7.1 may never return, and a failure that it does report stays for the matrices after it. */
inline cudssStatus_t configure_definite(cudssConfig_t config)
{
    double epsilon = CHAINSDP_GPU_CUDSS_PIVOT_EPS;
    cudssPivotType_t type = CUDSS_PIVOT_NONE;
    cudssStatus_t status = cudssConfigSet(config, CUDSS_CONFIG_PIVOT_EPSILON, &epsilon, sizeof(epsilon));
    if (status == CUDSS_STATUS_SUCCESS)
        status = cudssConfigSet(config, CUDSS_CONFIG_PIVOT_TYPE, &type, sizeof(type));
#if CUDSS_VERSION >= 800
    /* From 1.0 on, cuDSS permutes and scales a symmetric matrix by default, after the values it has at the analysis.
     * A Schur matrix has none by then, and a definite one needs neither. */
    cudssMatchingAlg_t matching = CUDSS_MATCHING_ALG_NONE;
    if (status == CUDSS_STATUS_SUCCESS)
        status = cudssConfigSet(config, CUDSS_CONFIG_MATCHING_ALG, &matching, sizeof(matching));
#endif
    return status;
}

/* The pivots of such a factorization, of order n, that are not positive. A zero pivot is replaced by the epsilon and
 * then taken for a positive one. */
inline cudssStatus_t count_bad_pivots(cudssHandle_t handle, cudssData_t data, int n, int *count)
{
    int inertia[2] = {0, 0}; /* positive and negative pivots */
    int replaced = 0;
    cudssStatus_t status = cudssDataGet(handle, data, CUDSS_DATA_INERTIA, inertia, sizeof(inertia), NULL);
    if (status == CUDSS_STATUS_SUCCESS)
        status = cudssDataGet(handle, data, CUDSS_DATA_NPIVOTS, &replaced, sizeof(replaced), NULL);
    *count = n - inertia[0] + replaced;
    return status;
}

/* Each returns true on success and otherwise prints
 * "<tag> error: <operation> failed: ..." to stderr. */
inline bool status_ok(const char *tag, cudaError_t status, const char *operation)
{
    if (status == cudaSuccess)
        return true;
    std::fprintf(stderr, "%s error: %s failed: %s\n", tag, operation, cudaGetErrorString(status));
    return false;
}

inline bool status_ok(const char *tag, cudssStatus_t status, const char *operation)
{
    if (status == CUDSS_STATUS_SUCCESS)
        return true;
    std::fprintf(stderr, "%s error: %s failed: cuDSS status %d\n", tag, operation, static_cast<int>(status));
    return false;
}

inline bool status_ok(const char *tag, cublasStatus_t status, const char *operation)
{
    if (status == CUBLAS_STATUS_SUCCESS)
        return true;
    std::fprintf(stderr, "%s error: %s failed: cuBLAS status %d\n", tag, operation, static_cast<int>(status));
    return false;
}

inline bool status_ok(const char *tag, cusolverStatus_t status, const char *operation)
{
    if (status == CUSOLVER_STATUS_SUCCESS)
        return true;
    std::fprintf(stderr, "%s error: %s failed: cuSOLVER status %d\n", tag, operation, static_cast<int>(status));
    return false;
}

/* Overflow-checked unsigned arithmetic in the type of the result (size_t or
 * uint64_t); false, with the result unchanged, on overflow. */
template <typename T> struct result_type
{
    using type = T;
};

template <typename T>
inline bool checked_add(typename result_type<T>::type lhs, typename result_type<T>::type rhs, T *out)
{
    static_assert(std::is_unsigned<T>::value, "checked arithmetic needs an unsigned type");
    if (!out || rhs > std::numeric_limits<T>::max() - lhs)
        return false;
    *out = lhs + rhs;
    return true;
}

template <typename T>
inline bool checked_product(typename result_type<T>::type lhs, typename result_type<T>::type rhs, T *out)
{
    static_assert(std::is_unsigned<T>::value, "checked arithmetic needs an unsigned type");
    if (!out || (lhs != 0 && rhs > std::numeric_limits<T>::max() / lhs))
        return false;
    *out = lhs * rhs;
    return true;
}

/* *total += count * width. */
template <typename T>
inline bool checked_add_product(typename result_type<T>::type count, typename result_type<T>::type width, T *total)
{
    T bytes = 0;
    return checked_product(count, width, &bytes) && checked_add(*total, bytes, total);
}

/* Sums with twice the working precision: high + low += lhs * rhs, and value - (high + low). */
__device__ __forceinline__ void accumulate_product_dd(double lhs, double rhs, double *high, double *low)
{
    const double product = lhs * rhs;
    const double product_error = fma(lhs, rhs, -product);
    const double sum = *high + product;
    const double virtual_product = sum - *high;
    const double sum_error = (*high - (sum - virtual_product)) + (product - virtual_product);
    const double combined_low = *low + sum_error + product_error;
    const double normalized = sum + combined_low;
    *low = combined_low - (normalized - sum);
    *high = normalized;
}

__device__ __forceinline__ double subtract_dd(double value, double high, double low)
{
    const double sum = value - high;
    const double virtual_high = sum - value;
    const double error = (value - (sum - virtual_high)) + (-high - virtual_high);
    return sum + (error - low);
}

/* Validate a host copy of the upper-CSR Schur pattern and its stage map
 * (-1 marks a border row), then select the adjacent-stage edge ports.  Fails
 * with one "<tag> error:" line unless every row is sorted and holds its
 * diagonal, no non-border entry couples non-adjacent stages, and every stage
 * edge has a left port. */
inline bool select_stage_chain_ports(const char *tag,
                                     int n,
                                     int nnz,
                                     int stages,
                                     const std::vector<int> &stage_of_row,
                                     const std::vector<int> &row_ptr,
                                     const std::vector<int> &col_ind,
                                     chainsdp::SchurEdgePorts *ports)
{
    if (row_ptr.front() != 0 || row_ptr.back() != nnz)
    {
        std::fprintf(stderr, "%s error: invalid H CSR endpoints\n", tag);
        return false;
    }
    for (int row = 0; row < n; ++row)
    {
        if (stage_of_row[row] < -1 || stage_of_row[row] >= stages || row_ptr[row] < 0 ||
            row_ptr[row] > row_ptr[row + 1] || row_ptr[row + 1] > nnz)
        {
            std::fprintf(stderr, "%s error: invalid stage map or H row pointer\n", tag);
            return false;
        }
        int previous = row - 1;
        bool diagonal = false;
        for (int p = row_ptr[row]; p < row_ptr[row + 1]; ++p)
        {
            const int column = col_ind[p];
            if (column < row || column >= n || column <= previous)
            {
                std::fprintf(stderr, "%s error: H pattern is not sorted upper CSR\n", tag);
                return false;
            }
            diagonal = diagonal || column == row;
            previous = column;
        }
        if (!diagonal)
        {
            std::fprintf(stderr, "%s error: an H row has no diagonal\n", tag);
            return false;
        }
    }

    chainsdp::SchurEdgePortError port_error;
    const auto port_status = chainsdp::select_schur_edge_ports(
        n, stages, stage_of_row.data(), nnz, row_ptr.data(), col_ind.data(), ports, &port_error);
    if (port_status != chainsdp::SchurEdgePortStatus::kOk)
    {
        std::fprintf(stderr,
                     "%s error: edge-port selection failed (%s row=%d position=%d column=%d)\n",
                     tag,
                     chainsdp::schur_edge_port_status_string(port_status),
                     port_error.row,
                     port_error.position,
                     port_error.column);
        return false;
    }
    if (!ports->exact_stage_chain())
    {
        std::fprintf(stderr,
                     "%s error: %zu non-border entries couple non-adjacent stages; first (%d,%d) in stages (%d,%d)\n",
                     tag,
                     ports->long_range_nnz,
                     ports->first_long_range.row,
                     ports->first_long_range.col,
                     ports->first_long_range.row_stage,
                     ports->first_long_range.col_stage);
        return false;
    }
    for (int edge = 0; edge < ports->num_edges(); ++edge)
    {
        if (ports->left_port_count(edge) == 0)
        {
            std::fprintf(stderr, "%s error: a stage edge has no left port\n", tag);
            return false;
        }
    }
    return true;
}

} // namespace chainsdp_gpu_linear
