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

/* GPU Schur complement assembly (CPU counterpart: src/linear/schur/ipm_schur.c).
 * Setup stores each PSD cone's sparse restriction of A (the constraints that
 * touch it, by svec entry), the pattern of a triangle of H over all clique pairs
 * and a pair -> H position scatter map; SOC coordinates get a CSC restriction.
 * Per iteration the generic path gathers a chunk of dense A_b, forms W A_b W
 * with two batched GEMMs and scatters <A_a, W A_b W> into H, atomically or in
 * a fixed order.  Cones of order <= 4, sparse moment/localizing rows and
 * skinny supports use dedicated kernels; the SOC adds a diagonal and a rank-1
 * Sherman-Morrison term; cuDSS factors the regularized H. */

#include "cuda_helpers.cuh"
#include "ipm_gpu_internal.cuh"
#include "ipm_gpu_linear_common.cuh"
#include "options.h"
#include "parameters.h"
#include "schur_pattern.h"
#include "ipm_types.h"
#include "utils.h"
#include "wall_clock.h"
#include <cub/device/device_radix_sort.cuh>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <limits.h>
#include <stdint.h>
#include <unistd.h>
#include <vector>

extern "C"
{
    extern ipm_problem_t *build_ipm_problem(const chainsdp_problem_t *prob);
    extern void free_ipm_problem(ipm_problem_t *p);
}

using chainsdp_gpu_linear::checked_add;
using chainsdp_gpu_linear::checked_add_product;

static uint64_t host_available_bytes(void)
{
    long pages = sysconf(_SC_AVPHYS_PAGES);
    long page_size = sysconf(_SC_PAGESIZE);
    if (pages <= 0 || page_size <= 0)
        return 0;
    uint64_t upages = (uint64_t)pages;
    uint64_t usize = (uint64_t)page_size;
    if (upages > UINT64_MAX / usize)
        return UINT64_MAX;
    return upages * usize;
}

/* ============== custom kernels =========================================== */

typedef struct gpu_soc_diag_record_s
{
    int target; /* Hx index */
    int lhs;    /* index in fv_val */
    int rhs;    /* index in fv_val */
} gpu_soc_diag_record_t;

typedef struct gpu_soc_u_record_s
{
    int target; /* constraint row / u index */
    int coord;  /* wbar coordinate */
    int fv_pos; /* index in fv_val */
} gpu_soc_u_record_t;

/* Records are stably sorted by target during setup.  Only a target group's
 * first thread runs; it sums the group in fixed record order and performs one
 * ordinary write.  Defensive range checks turn malformed records into no-ops
 * without permitting an out-of-bounds read or write. */
__global__ void k_soc_diag_grouped(const gpu_soc_diag_record_t *__restrict__ records,
                                   int nrecords,
                                   const double *__restrict__ fv_val,
                                   int fv_nnz,
                                   const double *__restrict__ scale,
                                   double *__restrict__ Hx,
                                   int Hx_count)
{
    size_t q = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (q >= (size_t)nrecords)
        return;
    int target = records[q].target;
    if ((unsigned)target >= (unsigned)Hx_count)
        return;
    if (q > 0 && records[q - 1].target == target)
        return;

    double sc = *scale;
    double sum = 0.0;
    bool have_valid_record = false;
    for (int r = (int)q; r < nrecords; ++r)
    {
        gpu_soc_diag_record_t rec = records[r];
        if (rec.target != target)
            break;
        if ((unsigned)rec.lhs >= (unsigned)fv_nnz || (unsigned)rec.rhs >= (unsigned)fv_nnz)
        {
            continue;
        }
        sum += (sc * fv_val[rec.lhs]) * fv_val[rec.rhs];
        have_valid_record = true;
    }
    if (have_valid_record)
        Hx[target] += sum;
}

__device__ static inline void gather_schur_item(const int *rowptr_cone, /* [cone_c_k + 1] cone-local CSR rowptr */
                                                const int *idx_i_cone,  /* [cone_nnz] */
                                                const int *idx_j_cone,
                                                const double *val_scaled_cone,
                                                int b,
                                                double *M,
                                                int n)
{
    int r0 = rowptr_cone[b];
    int r1 = rowptr_cone[b + 1];
    for (int e = r0 + threadIdx.x; e < r1; e += blockDim.x)
    {
        int ii = idx_i_cone[e];
        int jj = idx_j_cone[e];
        double v = val_scaled_cone[e];
        if (ii == jj)
        {
            M[ii + ii * n] = v;
        }
        else
        {
            double h = v * 0.5; /* val_scaled[off] = 2 * matrix_value */
            M[ii + jj * n] = h;
            M[jj + ii * n] = h;
        }
    }
}

__global__ void k_gather_cone_chunk(
    const int *rowptr, const int *i, const int *j, const double *values, int b_start, int chunk, double *mat, int n)
{
    const int item = blockIdx.x;
    if (item < chunk)
        gather_schur_item(rowptr, i, j, values, b_start + item, mat + (size_t)item * n * n, n);
}

constexpr int kSparseCongruenceMaxOrder = 256;
constexpr int kSparseCongruenceMaxEntries = 128;
constexpr int kSparseCongruenceMaxSupport = kSparseCongruenceMaxOrder / 2;

/* For a sparse symmetric A_b supported on vertex set T,
 *   W A_b W = W[:,T] (A_b[T,:] W).
 * Store both skinny operands in one existing dense scratch slot; cuBLAS
 * reads the second transposed because that gives contiguous gather writes.
 */
__global__ void k_gather_sparse_congruence(const int *rowptr,
                                           const int *row_idx,
                                           const int *col_idx,
                                           const double *value,
                                           const double *W,
                                           int b_start,
                                           double *scratch,
                                           int n,
                                           int inner)
{
    constexpr int mask_words = kSparseCongruenceMaxOrder / 32;
    constexpr int max_entries = kSparseCongruenceMaxEntries;
    constexpr int max_support = kSparseCongruenceMaxSupport;
    __shared__ unsigned mask[mask_words];
    __shared__ int vertices[max_support], degree[max_support], offsets[max_support];
    __shared__ int row[max_entries], col[max_entries], other[2 * max_entries];
    __shared__ double weight[max_entries], coeff[2 * max_entries];
    __shared__ int active;
    const int tid = threadIdx.x;
    const int b = b_start + blockIdx.x;
    const int begin = rowptr[b];
    const int size = rowptr[b + 1] - begin;
    if (tid < mask_words)
        mask[tid] = 0;
    __syncthreads();
    for (int e = tid; e < size; e += blockDim.x)
    {
        int i = row_idx[begin + e], j = col_idx[begin + e];
        row[e] = i;
        col[e] = j;
        weight[e] = value[begin + e] * (i == j ? 1.0 : 0.5);
        atomicOr(&mask[i / 32], 1u << (i % 32));
        if (i != j)
            atomicOr(&mask[j / 32], 1u << (j % 32));
    }
    __syncthreads();
    if (tid == 0)
    {
        int out = 0;
        for (int word = 0; word < mask_words; ++word)
        {
            unsigned remaining = mask[word];
            while (remaining)
            {
                vertices[out++] = word * 32 + __ffs(remaining) - 1;
                remaining &= remaining - 1;
            }
        }
        active = out;
    }
    __syncthreads();
    if (tid < active)
    {
        const int v = vertices[tid];
        int count = 0;
        for (int e = 0; e < size; ++e)
            count += (row[e] == v || col[e] == v);
        degree[tid] = count;
    }
    __syncthreads();
    if (tid == 0)
    {
        int cursor = 0;
        for (int k = 0; k < active; ++k)
        {
            offsets[k] = cursor;
            cursor += degree[k];
        }
    }
    __syncthreads();
    if (tid < active)
    {
        const int v = vertices[tid];
        int cursor = offsets[tid];
        for (int e = 0; e < size; ++e)
        {
            if (row[e] == v || col[e] == v)
            {
                other[cursor] = (row[e] == v ? col[e] : row[e]);
                coeff[cursor++] = weight[e];
            }
        }
    }
    __syncthreads();
    double *left = scratch + (size_t)blockIdx.x * n * n;
    double *right = left + (size_t)n * inner;
    for (int item = tid; item < n * inner; item += blockDim.x)
    {
        const int k = item / n;
        const int j = item - k * n;
        double l = 0.0, r = 0.0;
        if (k < active)
        {
            l = W[j + vertices[k] * n];
            int stop = offsets[k] + degree[k];
            for (int e = offsets[k]; e < stop; ++e)
                r += coeff[e] * W[other[e] + j * n];
        }
        left[item] = l;
        right[item] = r;
    }
}

__host__ __device__ static inline int schur_pair_column(int b, int c)
{
    return (int)((int64_t)b * c - (int64_t)b * (b - 1) / 2);
}

/* Each assembled W A_b W is paired with the coefficient rows in its own cone. */
__device__ static inline double schur_pair_dot(const int *rowptr_cone,
                                               const int *idx_i_cone,
                                               const int *idx_j_cone,
                                               const double *val_scaled_cone,
                                               int a,
                                               const double *Bj,
                                               int n)
{
    int r0 = rowptr_cone[a];
    int r1 = rowptr_cone[a + 1];
    double s = 0.0;
    for (int e = r0; e < r1; e++)
    {
        int ii = idx_i_cone[e];
        int jj = idx_j_cone[e];
        s += val_scaled_cone[e] * Bj[ii + jj * n];
    }
    return s;
}

/* Adds the pairs a >= b of one cone to H, for the items b of its part of a chunk. */
__global__ void k_scatter_cone_chunk(const int *rowptr,
                                     const int *i,
                                     const int *j,
                                     const double *values,
                                     int c,
                                     int b_start,
                                     int chunk,
                                     const int *scatter,
                                     const double *mat,
                                     int n,
                                     double *Hx)
{
    const int item = blockIdx.x;
    const int a = blockIdx.y * blockDim.x + threadIdx.x;
    const int b = b_start + item;
    if (item >= chunk || a >= c || a < b)
        return;
    const double s = schur_pair_dot(rowptr, i, j, values, a, mat + (size_t)item * n * n, n);
    const int position = scatter[schur_pair_column(b, c) + (a - b)];
    if (position >= 0)
        atomicAdd(&Hx[position], s);
}

/* The cone of each item of a group; con_offset holds the first item of each cone, and cones without items repeat an
 * offset. */
__global__ void k_item_cones(const int *con_offset, int cones, int items, int *item_cones)
{
    const int item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= items)
        return;
    int lo = 0, hi = cones;
    while (lo + 1 < hi)
    {
        const int mid = lo + (hi - lo) / 2;
        if (con_offset[mid] <= item)
            lo = mid;
        else
            hi = mid;
    }
    item_cones[item] = lo;
}

/* A chunk is a contiguous slice of the group item order used by batched
 * GEMM. The item-to-cone map lets a single launch visit all slices of the
 * cone-local CSR. */
__global__ void k_gather_schur_group(const int *rowptr,
                                     const int *i,
                                     const int *j,
                                     const double *values,
                                     const int *row_offset,
                                     const int *nz_offset,
                                     const int *con_offset,
                                     const int *item_cones,
                                     int first_item,
                                     double *mat,
                                     int n)
{
    const int item = blockIdx.x;
    const int n2 = n * n;
    const int cone = item_cones[first_item + item];
    const int nz = nz_offset[cone];
    gather_schur_item(rowptr + row_offset[cone],
                      i + nz,
                      j + nz,
                      values + nz,
                      first_item + item - con_offset[cone],
                      mat + (size_t)item * n2,
                      n);
}

static int ordered_row_bits(int max_rows)
{
    int bits = 0;
    for (int value = max_rows - 1; value > 0; value >>= 1)
        ++bits;
    return bits;
}

__global__ void k_ordered_pack_pairs(const int *item_cones,
                                     const int *con_offset,
                                     const int *scatter_offset,
                                     const int *row_count,
                                     int first_item,
                                     int first_pair,
                                     int row_bits,
                                     uint32_t *packed)
{
    const int item = first_item + blockIdx.x;
    const int cone = item_cones[item];
    const int b = item - con_offset[cone];
    const int c = row_count[cone];
    const int a = b + blockIdx.y * blockDim.x + threadIdx.x;
    if (a >= c)
        return;
    const int pair = scatter_offset[cone] + schur_pair_column(b, c) + (a - b);
    packed[pair - first_pair] = (uint32_t(blockIdx.x) << row_bits) | uint32_t(a);
}

__global__ void k_scatter_schur_ordered(const uint32_t *targets,
                                        const uint32_t *packed,
                                        unsigned pairs,
                                        uint32_t limit,
                                        int first_item,
                                        int row_bits,
                                        const int *item_cones,
                                        const int *rowptr,
                                        const int *i,
                                        const int *j,
                                        const double *values,
                                        const int *row_offset,
                                        const int *nz_offset,
                                        const double *mat,
                                        int n,
                                        double *Hx)
{
    const unsigned first = blockIdx.x * blockDim.x + threadIdx.x;
    if (first >= pairs)
        return;
    const uint32_t target = targets[first];
    if (target >= limit || (first > 0 && targets[first - 1] == target))
        return;
    const uint32_t row_mask = (uint32_t(1) << row_bits) - 1;
    double accum = Hx[target];
    unsigned p = first;
    do
    {
        const uint32_t where = packed[p];
        const int slot = where >> row_bits;
        const int a = where & row_mask;
        const int cone = item_cones[first_item + slot];
        const int nz = nz_offset[cone];
        const double *Bj = mat + (size_t)slot * n * n;
        const double dot = schur_pair_dot(rowptr + row_offset[cone], i + nz, j + nz, values + nz, a, Bj, n);
        accum = __dadd_rn(accum, dot);
        ++p;
    } while (p < pairs && targets[p] == target);
    Hx[target] = accum;
}

static cudaError_t build_ordered_scatter(gpu_schur_group_t *group, int h_nnz, int order, size_t *remaining)
{
    const int *chunk_pair = group->h_chunk_pair;
    const int last_pair = chunk_pair[group->n_chunks];
    const int row_bits = ordered_row_bits(group->selector_max_c);
    const int radix_bits = ordered_row_bits(h_nnz) + 1; /* include out-of-pattern -1 */
    int max_pairs = 0;
    int max_items = 0;
    for (int chunk = 0; chunk < group->n_chunks; ++chunk)
    {
        max_pairs = std::max(max_pairs, chunk_pair[chunk + 1] - chunk_pair[chunk]);
        max_items = std::max(max_items, group->h_chunk_size[chunk]);
    }
    if (max_pairs == 0 || (uint64_t(max_items - 1) << row_bits) > UINT32_MAX)
        return cudaSuccess;
    const double start = chainsdp_wall_seconds();
    const uint32_t *input_targets = reinterpret_cast<const uint32_t *>(group->d_scatter_idx);
    cub::DoubleBuffer<uint32_t> query_keys(nullptr, nullptr);
    cub::DoubleBuffer<uint32_t> query_records(nullptr, nullptr);
    size_t temporary_bytes = 0;
    cudaError_t status = cub::DeviceRadixSort::SortPairs(
        nullptr, temporary_bytes, query_keys, query_records, max_pairs, 0, radix_bits, g_gpu.stream);
    if (status != cudaSuccess)
        return status;
    const size_t array_bytes = size_t(last_pair) * sizeof(uint32_t);
    const size_t payload_bytes = size_t(max_pairs) * sizeof(uint32_t);
    const size_t peak_bytes = 2 * array_bytes + 2 * payload_bytes + temporary_bytes;
    size_t available = 0, capacity = 0;
    status = cudaMemGetInfo(&available, &capacity);
    if (status != cudaSuccess)
        return status;
    if (peak_bytes > *remaining || peak_bytes > available - available / CHAINSDP_GPU_SCHUR_FREE_MEMORY_RESERVE_DIVISOR)
    {
        if (LOG_V(1))
            fprintf(stderr,
                    "[schur] warning: ordered scatter for order %d skipped: needs %zu bytes, %zu available\n",
                    order,
                    peak_bytes,
                    *remaining);
        return cudaSuccess;
    }

    uint32_t *targets = nullptr;
    uint32_t *packed = nullptr;
    uint32_t *alternate_targets = nullptr;
    uint32_t *alternate_records = nullptr;
    void *temporary = nullptr;
    status = cudaMalloc(&targets, array_bytes);
    if (status == cudaSuccess)
        status = cudaMalloc(&packed, array_bytes);
    if (status == cudaSuccess)
        status = cudaMalloc(&alternate_targets, payload_bytes);
    if (status == cudaSuccess)
        status = cudaMalloc(&alternate_records, payload_bytes);
    if (status == cudaSuccess)
        status = cudaMalloc(&temporary, std::max(size_t(1), temporary_bytes));
    for (int chunk = 0; status == cudaSuccess && chunk < group->n_chunks; ++chunk)
    {
        const int first = chunk_pair[chunk], count = chunk_pair[chunk + 1] - first;
        const size_t bytes = size_t(count) * sizeof(uint32_t);
        status = cudaMemcpyAsync(targets + first, input_targets + first, bytes, cudaMemcpyDeviceToDevice, g_gpu.stream);
        if (status != cudaSuccess)
            break;
        const dim3 grid(group->h_chunk_size[chunk], ceil_div(group->selector_max_c, 64));
        k_ordered_pack_pairs<<<grid, 64, 0, g_gpu.stream>>>(group->d_item_cones,
                                                            group->d_con_off,
                                                            group->d_scatter_off,
                                                            group->d_c_k,
                                                            group->h_chunk_start[chunk],
                                                            first,
                                                            row_bits,
                                                            packed + first);
        status = cudaPeekAtLastError();
        if (status != cudaSuccess)
            break;
        cub::DoubleBuffer<uint32_t> keys(targets + first, alternate_targets);
        cub::DoubleBuffer<uint32_t> records(packed + first, alternate_records);
        size_t available_work = temporary_bytes;
        /* Stable sorting retains the (cone, b, a) order within each target. */
        status = cub::DeviceRadixSort::SortPairs(
            temporary, available_work, keys, records, count, 0, radix_bits, g_gpu.stream);
        if (status == cudaSuccess && keys.Current() != targets + first)
            status = cudaMemcpyAsync(targets + first, keys.Current(), bytes, cudaMemcpyDeviceToDevice, g_gpu.stream);
        if (status == cudaSuccess && records.Current() != packed + first)
            status = cudaMemcpyAsync(packed + first, records.Current(), bytes, cudaMemcpyDeviceToDevice, g_gpu.stream);
    }
    if (status == cudaSuccess)
        status = cudaStreamSynchronize(g_gpu.stream);
    cudaFree(temporary);
    cudaFree(alternate_targets);
    cudaFree(alternate_records);
    if (status != cudaSuccess)
    {
        cudaFree(targets);
        cudaFree(packed);
        return status;
    }
    group->d_ordered_scatter_targets = targets;
    group->d_ordered_scatter_items = packed;
    *remaining -= 2 * array_bytes;
    if (LOG_V(3))
        fprintf(stderr,
                "[schur] ordered scatter for order %d: chunks=%d pairs=%d resident=%zu bytes peak=%zu bytes setup=%.3f "
                "ms\n",
                order,
                group->n_chunks,
                last_pair,
                2 * array_bytes,
                peak_bytes,
                1000.0 * (chainsdp_wall_seconds() - start));
    return cudaSuccess;
}

/* Whether one launch for a whole group pays: with many cones, or with small ones, whose own launches would cost more than
 * their work. The packing of the pairs has a grid of at most 65535 rows. */
static bool assembled_at_once(const gpu_schur_group_t *group)
{
    const int cones = group->ncones;
    return ceil_div(group->selector_max_c, 64) <= 65535 &&
        (cones >= CHAINSDP_GPU_SCHUR_ORDERED_MIN_CONES ||
         (cones > 1 && group->h_scatter_off[cones] / cones <= CHAINSDP_GPU_SCHUR_ORDERED_SMALL_PAIRS));
}

/* The maps for it. When their memory is missing the cones have launches of their own. */
static void map_group(gpu_schur_group_t *group, int h_nnz, int order, size_t *remaining)
{
    cudaError_t status = cudaMalloc(&group->d_item_cones, (size_t)group->total_c * sizeof(int));
    if (status != cudaSuccess)
        group->d_item_cones = nullptr;
    else
    {
        k_item_cones<<<ceil_div(group->total_c, 128), 128, 0, g_gpu.stream>>>(
            group->d_con_off, group->ncones, group->total_c, group->d_item_cones);
        status = cudaPeekAtLastError();
    }
    if (status == cudaSuccess)
        status = build_ordered_scatter(group, h_nnz, order, remaining);
    if (status == cudaErrorMemoryAllocation)
    {
        (void)cudaGetLastError();
        if (LOG_V(1))
            fprintf(stderr, "[schur] warning: ordered scatter for order %d skipped: allocation failed\n", order);
        return;
    }
    CUDA_CHECK(status);
}

/* Exact selector-aware local Schur assembly for one PSD cone.  Moment and
 * localizing rows own only a few lower-triangular coordinates, so each Schur
 * entry is evaluated directly instead of forming dense W A_b W.
 *
 * d_acone_val_scaled stores a diagonal value unchanged and twice an
 * off-diagonal one.  For lower-triangular records e=(i,j,ve) in A_a and
 * f=(p,q,vf) in A_b the contribution to the generic path's dot product is
 *   f diagonal:     ve*vf*W(i,p)*W(p,j)
 *   f off-diagonal: ve*vf/2 * (W(i,p)W(q,j) + W(i,q)W(p,j)),
 * which does not assume the two stored triangles of W (column-major) are
 * bitwise symmetric.
 *
 * For one cone a CTA owns one b and strides over a >= b; cones run one after
 * another and a cone's constraints are distinct, so every target has one writer
 * and a plain add is deterministic. */
__device__ static inline double selector_pair(const int *__restrict__ rowptr,
                                              const int *__restrict__ idx_i,
                                              const int *__restrict__ idx_j,
                                              const double *__restrict__ val_scaled,
                                              int a,
                                              int b,
                                              const double *__restrict__ W,
                                              int n)
{
    double sum = 0.0;
    for (int ea = rowptr[a]; ea < rowptr[a + 1]; ++ea)
    {
        const int i = idx_i[ea];
        const int j = idx_j[ea];
        const double va = val_scaled[ea];
        for (int eb = rowptr[b]; eb < rowptr[b + 1]; ++eb)
        {
            const int p = idx_i[eb];
            const int q = idx_j[eb];
            const double scale = va * val_scaled[eb];
            const double w_ip = W[i + p * n];
            if (p == q)
            {
                sum += scale * w_ip * W[p + j * n];
            }
            else
            {
                sum += 0.5 * scale * (w_ip * W[q + j * n] + W[i + q * n] * W[p + j * n]);
            }
        }
    }
    return sum;
}

__global__ void k_selector_schur_cone(const int *rowptr,
                                      const int *idx_i,
                                      const int *idx_j,
                                      const double *val_scaled,
                                      int c,
                                      const int *scatter,
                                      const double *W,
                                      int n,
                                      double *Hx)
{
    const int b = (int)blockIdx.x;
    if (b >= c)
        return;
    for (int a = b + threadIdx.x; a < c; a += blockDim.x)
    {
        const double sum = selector_pair(rowptr, idx_i, idx_j, val_scaled, a, b, W, n);
        const int target = scatter[schur_pair_column(b, c) + (a - b)];
        if (target >= 0)
            Hx[target] += sum;
    }
}

/* The same for all cones of a group, which add to a target in their order. */
__global__ void k_selector_schur_group(const uint32_t *targets,
                                       const uint32_t *packed,
                                       unsigned pairs,
                                       uint32_t limit,
                                       int row_bits,
                                       const int *item_cones,
                                       const int *con_offset,
                                       const int *rowptr,
                                       const int *idx_i,
                                       const int *idx_j,
                                       const double *val_scaled,
                                       const int *row_offset,
                                       const int *nz_offset,
                                       const double *W,
                                       int n,
                                       double *Hx)
{
    const unsigned first = blockIdx.x * blockDim.x + threadIdx.x;
    if (first >= pairs)
        return;
    const uint32_t target = targets[first];
    if (target >= limit || (first > 0 && targets[first - 1] == target))
        return;
    double accum = Hx[target];
    for (unsigned p = first; p < pairs && targets[p] == target; ++p)
    {
        const int item = packed[p] >> row_bits;
        const int a = packed[p] & ((uint32_t(1) << row_bits) - 1);
        const int cone = item_cones[item];
        const int nz = nz_offset[cone];
        const double sum = selector_pair(rowptr + row_offset[cone],
                                         idx_i + nz,
                                         idx_j + nz,
                                         val_scaled + nz,
                                         a,
                                         item - con_offset[cone],
                                         W + (size_t)cone * n * n,
                                         n);
        accum = __dadd_rn(accum, sum);
    }
    Hx[target] = accum;
}

/* The row and the column of a pair of constraints in the stored triangle. */
__host__ __device__ static inline int pair_row(bool upper, int i, int j)
{
    return (i < j) == upper ? i : j;
}

__host__ __device__ static inline int pair_column(bool upper, int i, int j)
{
    return (i < j) == upper ? j : i;
}

/* Build the complete cone-pair -> global CSR position map on the GPU.
 * One CTA owns one (cone,b) row and its threads binary-search every a >= b. */
__global__ void k_build_scatter_group(const int *__restrict__ acone_con,
                                      const int *__restrict__ con_off,
                                      const int *__restrict__ cone_c,
                                      const int *__restrict__ scatter_off,
                                      int cone_base,
                                      int ncones,
                                      bool upper,
                                      const int *__restrict__ Hp,
                                      const int *__restrict__ Hi,
                                      int *__restrict__ scatter_idx)
{
    const int k = cone_base + (int)blockIdx.y;
    if (k >= ncones)
        return;
    const int c = cone_c[k];
    const int b = (int)blockIdx.x;
    if (b >= c)
        return;
    const int *con = acone_con + con_off[k];
    int *out = scatter_idx + scatter_off[k];
    for (int a = b + threadIdx.x; a < c; a += blockDim.x)
    {
        const int row = pair_row(upper, con[a], con[b]);
        const int col = pair_column(upper, con[a], con[b]);
        int lo = Hp[row];
        int hi = Hp[row + 1] - 1;
        int target = -1;
        while (lo <= hi)
        {
            const int mid = lo + (hi - lo) / 2;
            const int candidate = Hi[mid];
            if (candidate == col)
            {
                target = mid;
                break;
            }
            if (candidate < col)
                lo = mid + 1;
            else
                hi = mid - 1;
        }
        const int pair = (int)((long long)b * c - ((long long)b * (b - 1)) / 2 + (a - b));
        out[pair] = target;
    }
}

/* y += diag(H) x. */
__global__ void k_add_diag_product(const double *Hx, const int *diagpos, const double *x, double *y, int m)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m)
        return;
    int p = diagpos[i];
    if (p >= 0)
        y[i] += Hx[p] * x[i];
}

/* SOC rank-1 vector u = sqrt(2*scale) * A_soc * wbar.  As above, one
 * group-head thread owns each output row and evaluates coordinates in a fixed
 * order.  u is zeroed by the caller, so the unique owner may assign directly. */
__global__ void k_soc_rank1_u_grouped(const gpu_soc_u_record_t *__restrict__ records,
                                      int nrecords,
                                      const double *__restrict__ fv_val,
                                      int fv_nnz,
                                      const double *__restrict__ wbar,
                                      int coord_count,
                                      const double *__restrict__ scale,
                                      double *__restrict__ u,
                                      int u_count)
{
    size_t q = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (q >= (size_t)nrecords)
        return;
    int target = records[q].target;
    if ((unsigned)target >= (unsigned)u_count)
        return;
    if (q > 0 && records[q - 1].target == target)
        return;

    double rscale = sqrt(2.0 * (*scale));
    double sum = 0.0;
    bool have_valid_record = false;
    for (int r = (int)q; r < nrecords; ++r)
    {
        gpu_soc_u_record_t rec = records[r];
        if (rec.target != target)
            break;
        if ((unsigned)rec.coord >= (unsigned)coord_count || (unsigned)rec.fv_pos >= (unsigned)fv_nnz)
        {
            continue;
        }
        sum += (wbar[rec.coord] * rscale) * fv_val[rec.fv_pos];
        have_valid_record = true;
    }
    if (have_valid_record)
        u[target] = sum;
}

__global__ void k_capture_diag(const double *Hx, const int *diagpos, int m, double *base_diag)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= m)
        return;
    int p = diagpos[c];
    base_diag[c] = p >= 0 ? Hx[p] : 0.0;
}

/* The shift is reg, or `relative` times the entry if that is more. It is added to the assembled diagonal, whatever shift
 * Hx holds. */
__global__ void
k_set_diag_shift(double *Hx, const int *diagpos, int m, const double *base_diag, double reg, double relative)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= m)
        return;
    int p = diagpos[c];
    if (p >= 0)
        Hx[p] = base_diag[c] + fmax(reg, relative * fabs(base_diag[c]));
}

__global__ void k_subtract_soc_pair(int m, const double *u, const double *dots, double *residual0, double *residual1)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m)
        return;
    const double value = u[row];
    residual0[row] -= dots[0] * value;
    residual1[row] -= dots[1] * value;
}

__global__ void k_dot(const double *a, const double *b, int n, double *out)
{
    __shared__ double sm[1024];
    int tid = threadIdx.x;
    double s = 0.0;
    for (int i = tid; i < n; i += blockDim.x)
        s += a[i] * b[i];
    sm[tid] = s;
    __syncthreads();
    for (int sh = blockDim.x / 2; sh > 0; sh >>= 1)
    {
        if (tid < sh)
            sm[tid] += sm[tid + sh];
        __syncthreads();
    }
    if (tid == 0)
        *out = sm[0];
}

__global__ void k_set_denom_h(double *out, const double *dot)
{
    if (threadIdx.x == 0)
        out[0] = 1.0 + dot[0];
}

/* ============== schur_setup ============================================== */

/* The entries of A by cone. The constraints that touch a PSD cone are the rows of its part of A, a CSR matrix in the
 * coordinates of the cone (cone_restr_t in ipm_schur.c); the storage is proportional to nnz(A), unlike that of a dense
 * [svec_len x c_k] block. The part of the SOC goes by coordinates instead. */
struct cone_restrictions_t
{
    int n_psd = 0;
    std::vector<int> psd_slot; /* [n_cones] the place among the PSD cones, -1 for the SOC */
    /* [n_psd] the constraints of a cone and its CSR matrix, in the arrays below */
    std::vector<int> ncon;
    std::vector<const int *> con, rowptr, lcol;
    std::vector<const double *> val;
    std::vector<int> all_con, all_rowptr, all_lcol;
    std::vector<double> all_val;
    /* the SOC, if there is one: CSC over its coordinates */
    int soc_idx = -1, soc_offset = 0, soc_n = 0, soc_nnz = 0;
    std::vector<int> fv_colptr, fv_row;
    std::vector<double> fv_val;
};

/* Whether the cones cover the coordinates one after another and A is a valid CSR matrix over them. */
static bool valid_cones_and_matrix(const ipm_problem_t *P)
{
    const chainsdp_csr_matrix_t *A = P->A;
    if (!A || P->n_cones <= 0 || P->m <= 0 || P->total_dim <= 0)
        return false;
    int64_t next = 0;
    for (int k = 0; k < P->n_cones; k++)
    {
        const int64_t n = P->cones[k].n;
        if (n <= 0 || P->cones[k].offset != next)
            return false;
        next += P->cones[k].kind == IPM_CONE_PSD ? n * (n + 1) / 2 : n;
        if (next > P->total_dim)
            return false;
    }
    if (next != P->total_dim || !A->row_ptr || A->num_rows != P->m || A->num_cols != P->total_dim ||
        A->num_nonzeros < 0 || A->row_ptr[0] != 0 || A->row_ptr[P->m] != A->num_nonzeros ||
        (A->num_nonzeros > 0 && (!A->col_ind || !A->val)))
        return false;
    for (int i = 0; i < P->m; i++)
        if (A->row_ptr[i] > A->row_ptr[i + 1])
            return false;
    for (int p = 0; p < A->num_nonzeros; p++)
        if (A->col_ind[p] < 0 || A->col_ind[p] >= P->total_dim || !isfinite(A->val[p]))
            return false;
    return true;
}

static bool restrict_to_cones(const ipm_problem_t *P, cone_restrictions_t *R)
{
    if (!valid_cones_and_matrix(P))
        return false;
    const chainsdp_csr_matrix_t *A = P->A;
    const int ncones = P->n_cones;
    std::vector<int> cone_of((size_t)P->total_dim);
    R->psd_slot.resize((size_t)ncones);
    for (int k = 0; k < ncones; k++)
    {
        const bool psd = P->cones[k].kind == IPM_CONE_PSD;
        const int stop = k + 1 < ncones ? P->cones[k + 1].offset : P->total_dim;
        std::fill(cone_of.begin() + P->cones[k].offset, cone_of.begin() + stop, k);
        R->psd_slot[k] = psd ? R->n_psd++ : -1;
        if (!psd && R->soc_idx < 0)
        {
            R->soc_idx = k;
            R->soc_offset = P->cones[k].offset;
            R->soc_n = P->cones[k].n;
        }
    }

    /* The sizes. The entries of a row that lie in one cone follow each other in the part of the cone. */
    std::vector<int> entries((size_t)ncones + 1, 0), last_row((size_t)ncones, -1);
    R->ncon.assign((size_t)R->n_psd, 0);
    R->fv_colptr.assign((size_t)R->soc_n + 1, 0);
    for (int i = 0; i < P->m; i++)
        for (int p = A->row_ptr[i]; p < A->row_ptr[i + 1]; p++)
        {
            const int k = cone_of[A->col_ind[p]], slot = R->psd_slot[k];
            if (slot < 0)
            {
                R->fv_colptr[A->col_ind[p] - R->soc_offset + 1]++;
                continue;
            }
            entries[k]++;
            R->ncon[slot] += last_row[k] != i;
            last_row[k] = i;
        }

    /* Where the part of each cone starts. */
    std::vector<int> next_entry((size_t)ncones), next_con((size_t)ncones);
    int entry = 0, con = 0;
    for (int k = 0; k < ncones; k++)
    {
        next_entry[k] = entry;
        next_con[k] = con;
        if (R->psd_slot[k] < 0)
            continue;
        entry += entries[k];
        con += R->ncon[R->psd_slot[k]];
    }
    R->all_con.resize((size_t)con);
    R->all_rowptr.resize((size_t)con + R->n_psd);
    R->all_lcol.resize((size_t)entry);
    R->all_val.resize((size_t)entry);
    for (int k = 0; k < ncones; k++)
    {
        const int slot = R->psd_slot[k];
        if (slot < 0)
            continue;
        const int row = next_con[k] + slot;
        R->all_rowptr[row + R->ncon[slot]] = entries[k];
        R->con.push_back(R->all_con.data() + next_con[k]);
        R->rowptr.push_back(R->all_rowptr.data() + row);
        R->lcol.push_back(R->all_lcol.data() + next_entry[k]);
        R->val.push_back(R->all_val.data() + next_entry[k]);
    }
    for (int c = 0; c < R->soc_n; c++)
        R->fv_colptr[c + 1] += R->fv_colptr[c];
    R->soc_nnz = R->fv_colptr[R->soc_n];
    R->fv_row.resize((size_t)R->soc_nnz);
    R->fv_val.resize((size_t)R->soc_nnz);
    std::vector<int> next_fv(R->fv_colptr);

    std::fill(last_row.begin(), last_row.end(), -1);
    for (int i = 0; i < P->m; i++)
        for (int p = A->row_ptr[i]; p < A->row_ptr[i + 1]; p++)
        {
            const int column = A->col_ind[p], k = cone_of[column], slot = R->psd_slot[k];
            if (slot < 0)
            {
                const int at = next_fv[column - R->soc_offset]++;
                R->fv_row[at] = i;
                R->fv_val[at] = A->val[p];
                continue;
            }
            const int at = next_entry[k]++;
            if (last_row[k] != i)
            {
                const int row = next_con[k]++;
                R->all_con[row] = i;
                R->all_rowptr[row + slot] = (int)(at - (R->lcol[slot] - R->all_lcol.data()));
                last_row[k] = i;
            }
            R->all_lcol[at] = column - P->cones[k].offset;
            R->all_val[at] = A->val[p];
        }
    return true;
}

/* The descriptors of the triangle T of H for cuSPARSE, with a workspace for each operation; they share the values,
 * which the assembly updates in place. */
static void create_product(gpu_schur_t *S)
{
    const int m = S->m;
    CUSPARSE_CHECK(cusparseCreateCsr(&S->H_desc,
                                     m,
                                     m,
                                     S->Hnnz,
                                     S->d_Hp,
                                     S->d_Hi,
                                     S->d_Hx,
                                     CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO,
                                     CUDA_R_64F));
    CUSPARSE_CHECK(cusparseCreateCsr(&S->H_transpose_desc,
                                     m,
                                     m,
                                     S->Hnnz,
                                     S->d_Hp,
                                     S->d_Hi,
                                     S->d_Hx,
                                     CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO,
                                     CUDA_R_64F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&S->H_x_desc, m, S->d_w1, CUDA_R_64F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&S->H_y_desc, m, S->d_w1, CUDA_R_64F));
    double spmv_alpha = 1.0, spmv_beta = 0.0;
    size_t need_nt = 0, need_t = 0;
    CUSPARSE_CHECK(cusparseSpMV_bufferSize(g_gpu.cusparse,
                                           CUSPARSE_OPERATION_NON_TRANSPOSE,
                                           &spmv_alpha,
                                           S->H_desc,
                                           S->H_x_desc,
                                           &spmv_beta,
                                           S->H_y_desc,
                                           CUDA_R_64F,
                                           CUSPARSE_SPMV_CSR_ALG2,
                                           &need_nt));
    CUSPARSE_CHECK(cusparseSpMV_bufferSize(g_gpu.cusparse,
                                           CUSPARSE_OPERATION_TRANSPOSE,
                                           &spmv_alpha,
                                           S->H_transpose_desc,
                                           S->H_x_desc,
                                           &spmv_beta,
                                           S->H_y_desc,
                                           CUDA_R_64F,
                                           CUSPARSE_SPMV_CSR_ALG2,
                                           &need_t));
    if (need_nt > 0)
        CUDA_CHECK(cudaMalloc(&S->d_spmv_buf_h, need_nt));
    if (need_t > 0)
        CUDA_CHECK(cudaMalloc(&S->d_spmv_buf_ht, need_t));
}

/* ============== gpu_schur_setup ========================================== */

gpu_schur_t *gpu_schur_setup(gpu_problem_t *P, schur_triangle_t triangle)
{
    const bool upper = triangle == SCHUR_UPPER;
    const bool sparse_congruence = chainsdp_option_bool(CHAINSDP_OPT_GPU_SPARSE_CONGRUENCE) != 0;
    /* Reconstruct a minimal ipm_problem_t view over the host metadata retained
     * by gpu_problem_t, for cone-restriction extraction. */
    int m = P->m;
    int total_dim = P->total_dim;
    /* Declared and initialized before every early return: declared next to its
     * allocation, nvcc -O3 can return an uninitialized register from an earlier
     * `return nullptr`. */
    gpu_schur_t *S = nullptr;

    /* Reuse the host CSR copy of A owned by gpu_problem_t. */
    int A_nnz = P->A_nnz;
    int *A_rp = P->h_A_rowptr;
    int *A_ci = P->h_A_colind;
    double *A_val = P->h_A_val;

    /* Wrap into a minimal ipm_problem_t for the restriction-builder. */
    ipm_problem_t Pcpu;
    memset(&Pcpu, 0, sizeof(Pcpu));
    Pcpu.m = m;
    Pcpu.total_dim = total_dim;
    Pcpu.n_cones = P->n_cones;
    Pcpu.cones = P->h_cones;
    chainsdp_csr_matrix_t Acsr = {A_rp, A_ci, A_val, m, total_dim, A_nnz};
    Pcpu.A = &Acsr;

    cone_restrictions_t R;
    if (!restrict_to_cones(&Pcpu, &R))
    {
        fprintf(stderr, "[schur] error: invalid cone offsets or A CSR structure\n");
        return nullptr;
    }

    /* ---- Build the pattern of H's triangle: union of clique pairs + diagonal ---- */
    /* Every downstream CSR/scatter index is int.  Check the exact pre-dedup
     * pair counts before allocating/sorting keys: a large clique collection can
     * otherwise silently wrap the scatter offsets, or first try to allocate
     * tens of GiB of host memory. */
    uint64_t npairs_u64 = (m >= 0) ? (uint64_t)m : 0;
    uint64_t total_scatter_u64 = 0;
    uint64_t soc_pairs_u64 = 0;
    bool count_overflow = (m < 0);
    for (int sl = 0; sl < R.n_psd; sl++)
    {
        uint64_t c = (R.ncon[sl] >= 0) ? (uint64_t)R.ncon[sl] : 0;
        uint64_t pairs = c * (c + 1) / 2;
        if (R.ncon[sl] < 0 || pairs > (uint64_t)INT_MAX)
        {
            fprintf(stderr,
                    "[schur] error: PSD cone slot %d has c=%llu and %llu lower-triangle pairs; the scatter map has "
                    "32-bit indices (limit %d)\n",
                    sl,
                    (unsigned long long)c,
                    (unsigned long long)pairs,
                    INT_MAX);
            return nullptr;
        }
        count_overflow |= !checked_add(npairs_u64, pairs, &npairs_u64);
        count_overflow |= !checked_add(total_scatter_u64, pairs, &total_scatter_u64);
    }
    if (R.soc_idx >= 0)
    {
        for (int c = 0; c < R.soc_n; c++)
        {
            int nz_i = R.fv_colptr[c + 1] - R.fv_colptr[c];
            uint64_t nz = (nz_i >= 0) ? (uint64_t)nz_i : 0;
            uint64_t pairs = nz * (nz + 1) / 2;
            if (nz_i < 0 || pairs > (uint64_t)INT_MAX)
            {
                fprintf(stderr,
                        "[schur] error: SOC coordinate %d has nz=%llu and %llu lower-triangle pairs; the scatter map "
                        "has 32-bit indices (limit %d)\n",
                        c,
                        (unsigned long long)nz,
                        (unsigned long long)pairs,
                        INT_MAX);
                return nullptr;
            }
            count_overflow |= !checked_add(npairs_u64, pairs, &npairs_u64);
            count_overflow |= !checked_add(total_scatter_u64, pairs, &total_scatter_u64);
            count_overflow |= !checked_add(soc_pairs_u64, pairs, &soc_pairs_u64);
        }
    }
    if (count_overflow || npairs_u64 > (uint64_t)INT_MAX || total_scatter_u64 > (uint64_t)INT_MAX)
    {
        fprintf(stderr,
                "[schur] error: m=%d gives %llu candidate pairs and %llu scatter pairs; the Schur storage has 32-bit "
                "indices (limit %d)\n",
                m,
                (unsigned long long)npairs_u64,
                (unsigned long long)total_scatter_u64,
                INT_MAX);
        return nullptr;
    }

    /* Check every per-group cumulative offset that is materialized as int, and
     * collect conservative memory-size inputs while the sparse restrictions are
     * available. */
    uint64_t total_c_u64 = 0;
    uint64_t total_rowptr_u64 = 0;
    uint64_t total_nnz_u64 = 0;
    uint64_t peak_col_mats_u64 = 0;
    uint64_t group_meta_u64 = 0;
    for (int gi = 0; gi < P->n_groups; gi++)
    {
        const gpu_psd_group_t *Pg = &P->groups[gi];
        uint64_t gc = 0, growptr = 0, gnnz = 0;
        uint64_t gacone = 0, ghloc = 0, gscatter = 0;
        const int64_t group_n = Pg->n;
        bool group_overflow = (group_n <= 0 || Pg->n2 != group_n * group_n || Pg->len != group_n * (group_n + 1) / 2);
        for (int k = 0; k < P->n_cones; k++)
        {
            if (P->cone_group[k] != gi)
                continue;
            int sl = R.psd_slot[k];
            if (sl < 0 || sl >= R.n_psd)
            {
                group_overflow = true;
                continue;
            }
            uint64_t c = (uint64_t)R.ncon[sl];
            int nnz_i = R.rowptr[sl][R.ncon[sl]];
            if (nnz_i < 0)
                group_overflow = true;
            uint64_t nnz = nnz_i >= 0 ? (uint64_t)nnz_i : 0;
            uint64_t pairs = c * (c + 1) / 2;
            group_overflow |= !checked_add(gc, c, &gc);
            group_overflow |= !checked_add(growptr, c + 1, &growptr);
            group_overflow |= !checked_add(gnnz, nnz, &gnnz);
            group_overflow |= !checked_add(gacone, c * (uint64_t)Pg->len, &gacone);
            group_overflow |= !checked_add(ghloc, c * c, &ghloc);
            group_overflow |= !checked_add(gscatter, pairs, &gscatter);
        }
        if (group_overflow || gc > (uint64_t)INT_MAX || growptr > (uint64_t)INT_MAX || gnnz > (uint64_t)INT_MAX ||
            gacone > (uint64_t)INT_MAX || ghloc > (uint64_t)INT_MAX || gscatter > (uint64_t)INT_MAX)
        {
            fprintf(stderr,
                    "[schur] error: PSD size group %d (n=%d) exceeds a 32-bit offset: total_c=%llu rowptr=%llu "
                    "nnz=%llu dense_offset=%llu hloc_offset=%llu scatter=%llu (limit %d)\n",
                    gi,
                    Pg->n,
                    (unsigned long long)gc,
                    (unsigned long long)growptr,
                    (unsigned long long)gnnz,
                    (unsigned long long)gacone,
                    (unsigned long long)ghloc,
                    (unsigned long long)gscatter,
                    INT_MAX);
            return nullptr;
        }
        uint64_t col_mats = gc * (uint64_t)Pg->n2;
        if (col_mats > peak_col_mats_u64)
            peak_col_mats_u64 = col_mats;
        count_overflow |= !checked_add(total_c_u64, gc, &total_c_u64);
        count_overflow |= !checked_add(total_rowptr_u64, growptr, &total_rowptr_u64);
        count_overflow |= !checked_add(total_nnz_u64, gnnz, &total_nnz_u64);
        count_overflow |= !checked_add(group_meta_u64, (uint64_t)Pg->ncones + 1, &group_meta_u64);
    }
    if (count_overflow)
    {
        fprintf(stderr, "[schur] error: the setup size overflows 64-bit accounting\n");
        return nullptr;
    }

    /* Conservative upper bounds for allocations that follow.  Hnnz is bounded
     * by npairs before de-duplication.  The host estimate deliberately sums
     * temporaries from multiple setup phases; rejecting near the limit is much
     * better than invoking the OOM killer in qsort. */
    uint64_t host_est = 0, gpu_est = 0;
    bool bytes_ok = true;
    bytes_ok &= checked_add_product(npairs_u64, 8, &host_est); /* the pattern, and its parts by task */
    bytes_ok &= checked_add_product((uint64_t)m + 1, 4, &host_est);
    bytes_ok &= checked_add_product((uint64_t)m, 8, &host_est); /* fp + diag */
    bytes_ok &= checked_add_product(total_scatter_u64, 8, &host_est);
    bytes_ok &= checked_add_product(total_nnz_u64, 16, &host_est);
    bytes_ok &= checked_add_product(total_rowptr_u64, 4, &host_est);
    bytes_ok &= checked_add_product(total_c_u64, 12, &host_est);
    bytes_ok &= checked_add_product(group_meta_u64, 32, &host_est);
    bytes_ok &= checked_add_product((uint64_t)R.soc_n + 1, 8, &host_est);
    /* Input plus sorting scratch for deterministic SOC schedules. */
    bytes_ok &= checked_add_product(soc_pairs_u64, 24, &host_est);
    bytes_ok &= checked_add_product((uint64_t)R.soc_nnz, 24, &host_est);

    bytes_ok &= checked_add_product(npairs_u64, upper ? 20 : 16, &gpu_est); /* H, and its columns or SpMV workspace */
    bytes_ok &= checked_add_product((uint64_t)m + 1, 4, &gpu_est);
    bytes_ok &= checked_add_product((uint64_t)m, 44, &gpu_est);
    bytes_ok &= checked_add_product(total_scatter_u64, 4, &gpu_est);
    bytes_ok &= checked_add_product(total_nnz_u64, 16, &gpu_est);
    bytes_ok &= checked_add_product(total_rowptr_u64, 4, &gpu_est);
    bytes_ok &= checked_add_product(total_c_u64, 16, &gpu_est);
    if (sparse_congruence)
        bytes_ok &= checked_add_product(total_c_u64, sizeof(double *), &gpu_est);
    bytes_ok &= checked_add_product(group_meta_u64, 32, &gpu_est);
    bytes_ok &= checked_add_product((uint64_t)R.soc_nnz, 8, &gpu_est);
    bytes_ok &= checked_add_product(soc_pairs_u64, 12, &gpu_est);
    bytes_ok &= checked_add_product((uint64_t)R.soc_nnz, 12, &gpu_est);
    /* Bytes of one generic-assembly scratch slab. */
    uint64_t scratch_bytes =
        peak_col_mats_u64 > UINT64_MAX / sizeof(double) ? UINT64_MAX : peak_col_mats_u64 * sizeof(double);
    if (scratch_bytes > CHAINSDP_GPU_SCHUR_ASSEMBLY_CHUNK_BYTES)
        scratch_bytes = CHAINSDP_GPU_SCHUR_ASSEMBLY_CHUNK_BYTES;
    bytes_ok &= checked_add_product(scratch_bytes, 2, &gpu_est);

    size_t gpu_free_sz = 0, gpu_total_sz = 0;
    cudaError_t mem_status = cudaMemGetInfo(&gpu_free_sz, &gpu_total_sz);
    /* Budgets: a share of the available host memory and of the free GPU memory
     * (parameters.h). */
    const uint64_t host_avail = host_available_bytes();
    const uint64_t host_budget = host_avail ? host_avail / CHAINSDP_GPU_SCHUR_HOST_MEMORY_DIVISOR
                                            : CHAINSDP_GPU_SCHUR_HOST_BUDGET_FALLBACK_BYTES;
    const uint64_t gpu_free = mem_status == cudaSuccess ? (uint64_t)gpu_free_sz : 0;
    const uint64_t gpu_budget = gpu_free ? gpu_free - gpu_free / CHAINSDP_GPU_SCHUR_FREE_MEMORY_RESERVE_DIVISOR : 0;

    if (!bytes_ok || mem_status != cudaSuccess || host_est > host_budget || gpu_est > gpu_budget)
    {
        fprintf(stderr,
                "[schur] error: Schur setup for m=%d (npairs=%llu, scatter=%llu) needs %.2f GiB of host memory (budget "
                "%.2f GiB) and %.2f GiB of GPU memory (budget %.2f GiB, free %.2f GiB)%s\n",
                m,
                (unsigned long long)npairs_u64,
                (unsigned long long)total_scatter_u64,
                (double)host_est / (1024.0 * 1024.0 * 1024.0),
                (double)host_budget / (1024.0 * 1024.0 * 1024.0),
                (double)gpu_est / (1024.0 * 1024.0 * 1024.0),
                (double)gpu_budget / (1024.0 * 1024.0 * 1024.0),
                (double)gpu_free / (1024.0 * 1024.0 * 1024.0),
                mem_status == cudaSuccess ? "" : "; cudaMemGetInfo failed");
        return nullptr;
    }

    /* What the ordered scatter maps may use; without them each cone has launches of its own. */
    size_t ordered_remaining = (size_t)(gpu_budget - gpu_est);

    int *Hp_csr = nullptr;
    int *Hi_csr = nullptr;
    int Hnnz = 0;
    {
        std::vector<schur_clique_t> cliques;
        cliques.reserve((size_t)R.n_psd + (size_t)R.soc_n);
        for (int sl = 0; sl < R.n_psd; sl++)
            cliques.push_back({R.con[sl], R.ncon[sl]});
        if (R.soc_idx >= 0)
            for (int c = 0; c < R.soc_n; c++)
                cliques.push_back({R.fv_row.data() + R.fv_colptr[c], R.fv_colptr[c + 1] - R.fv_colptr[c]});
        Hnnz = schur_pattern(m, cliques.data(), (int)cliques.size(), triangle, &Hp_csr, &Hi_csr);
        if (Hnnz < 0)
        {
            fprintf(stderr, "[schur] error: out of host memory for the pattern of the Schur matrix\n");
            return nullptr;
        }
    }

    /* Every row contains its explicitly inserted diagonal, the first entry of a
     * row of the upper triangle and the last one of the lower. */
    int *diagpos = (int *)malloc((size_t)m * sizeof(int));
    if (!diagpos)
    {
        fprintf(stderr, "[schur] error: allocating the Schur diagonal positions failed\n");
        free(Hp_csr);
        free(Hi_csr);
        return nullptr;
    }
    for (int r = 0; r < m; r++)
    {
        diagpos[r] = upper ? Hp_csr[r] : Hp_csr[r + 1] - 1;
        if (Hp_csr[r] == Hp_csr[r + 1] || Hi_csr[diagpos[r]] != r)
        {
            fprintf(stderr, "[schur] error: Schur row %d has no diagonal\n", r);
            free(Hp_csr);
            free(Hi_csr);
            free(diagpos);
            return nullptr;
        }
    }

    /* Host lookup remains useful for the much smaller deterministic SOC and
     * n<=4 fused schedules.  The full PSD scatter map is generated in parallel
     * on the GPU after each size group's constraint lists are uploaded. */
    auto Hpos_lookup = [&](int i, int j) -> int
    {
        const int r = pair_row(upper, i, j), c = pair_column(upper, i, j);
        int lo = Hp_csr[r], hi = Hp_csr[r + 1] - 1;
        while (lo <= hi)
        {
            int mid = lo + (hi - lo) / 2;
            if (Hi_csr[mid] == c)
                return mid;
            if (Hi_csr[mid] < c)
                lo = mid + 1;
            else
                hi = mid - 1;
        }
        return -1;
    };

    auto sort_schedule = [](auto *records, int count)
    {
        std::stable_sort(
            records, records + count, [](const auto &lhs, const auto &rhs) { return lhs.target < rhs.target; });
    };

    /* Deterministic SOC schedules: records are built in coordinate-major order
     * and stable-sorted by destination, so that order is the fixed
     * floating-point tie-break. */
    gpu_soc_diag_record_t *soc_diag_records = nullptr;
    gpu_soc_u_record_t *soc_u_records = nullptr;
    int total_soc_pairs = 0;
    if (R.soc_idx >= 0)
    {
        uint64_t pair_count = 0;
        for (int c = 0; c < R.soc_n; c++)
        {
            int nz = R.fv_colptr[c + 1] - R.fv_colptr[c];
            pair_count += (uint64_t)nz * ((uint64_t)nz + 1) / 2;
        }
        total_soc_pairs = (int)pair_count; /* preflight proved <= INT_MAX */
        soc_diag_records = (gpu_soc_diag_record_t *)malloc((size_t)(total_soc_pairs > 0 ? total_soc_pairs : 1) *
                                                           sizeof(gpu_soc_diag_record_t));
        soc_u_records =
            (gpu_soc_u_record_t *)malloc((size_t)(R.soc_nnz > 0 ? R.soc_nnz : 1) * sizeof(gpu_soc_u_record_t));
        int diag_fill = 0;
        int u_fill = 0;
        for (int c = 0; c < R.soc_n; c++)
        {
            int s0 = R.fv_colptr[c], s1 = R.fv_colptr[c + 1];
            int nz = s1 - s0;
            for (int j = 0; j < nz; j++)
                for (int i = 0; i <= j; i++)
                {
                    gpu_soc_diag_record_t rec;
                    rec.target = Hpos_lookup(R.fv_row[s0 + i], R.fv_row[s0 + j]);
                    rec.lhs = s0 + i;
                    rec.rhs = s0 + j;
                    soc_diag_records[diag_fill++] = rec;
                }
            for (int p = s0; p < s1; ++p)
            {
                gpu_soc_u_record_t rec;
                rec.target = R.fv_row[p];
                rec.coord = c;
                rec.fv_pos = p;
                soc_u_records[u_fill++] = rec;
            }
        }
        if (diag_fill != total_soc_pairs || u_fill != R.soc_nnz)
        {
            fprintf(stderr,
                    "[schur] error: internal SOC schedule mismatch (diag=%d/%d u=%d/%d)\n",
                    diag_fill,
                    total_soc_pairs,
                    u_fill,
                    R.soc_nnz);
            free(soc_diag_records);
            free(soc_u_records);
            free(Hp_csr);
            free(Hi_csr);
            free(diagpos);
            return nullptr;
        }
        sort_schedule(soc_diag_records, total_soc_pairs);
        sort_schedule(soc_u_records, R.soc_nnz);
    }

    /* ---- allocate gpu_schur_t ---- */
    S = (gpu_schur_t *)calloc(1, sizeof(gpu_schur_t));
    if (!S)
    {
        fprintf(stderr, "[schur] error: allocating the Schur state failed\n");
        free(Hp_csr);
        free(Hi_csr);
        free(diagpos);
        free(soc_diag_records);
        free(soc_u_records);
        return nullptr;
    }
    S->m = m;
    S->Hnnz = Hnnz;
    S->triangle = triangle;
    S->d_Hp = nullptr;
    CUDA_CHECK(cudaMalloc(&S->d_Hp, (size_t)(m + 1) * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(S->d_Hp, Hp_csr, (size_t)(m + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&S->d_Hi, (size_t)(Hnnz > 0 ? Hnnz : 1) * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(S->d_Hi, Hi_csr, (size_t)(Hnnz > 0 ? Hnnz : 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&S->d_Hx, (size_t)(Hnnz > 0 ? Hnnz : 1) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&S->d_diagpos, (size_t)m * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(S->d_diagpos, diagpos, (size_t)m * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&S->d_unregularized_diag, (size_t)m * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&S->d_w1, (size_t)m * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&S->d_ir_r, (size_t)m * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&S->d_ir_delta, (size_t)m * sizeof(double)));
    if (upper)
        CUDA_CHECK(gpu_schur_index_columns(S));
    else
        create_product(S);

    /* ---- per-group Schur context ---- */
    S->groups = (gpu_schur_group_t *)calloc((size_t)(P->n_groups > 0 ? P->n_groups : 1), sizeof(gpu_schur_group_t));
    if (!S->groups)
    {
        fprintf(stderr, "[schur] error: allocating %d group descriptors failed\n", P->n_groups);
        gpu_schur_free(S);
        free(Hp_csr);
        free(Hi_csr);
        free(diagpos);
        free(soc_diag_records);
        free(soc_u_records);
        return nullptr;
    }
    S->ngroups = P->n_groups;
    auto reject_group_setup = [&]() -> gpu_schur_t *
    {
        gpu_schur_free(S);
        free(Hp_csr);
        free(Hi_csr);
        free(diagpos);
        free(soc_diag_records);
        free(soc_u_records);
        return nullptr;
    };
    /* The selector assembly is an exact path for the smallest blocks and for
     * moment/localizing matrices whose individual constraint rows contain only a
     * handful of matrix coordinates.  Its support/work guards
     * (CHAINSDP_GPU_SCHUR_SELECTOR_*) prevent an accidental quadratic-in-support
     * slowdown on ordinary dense SDP coefficient matrices. */
    int selector_direct_groups = 0;
    int selector_direct_cones = 0;
    /* Pass 1: build per-group offsets + sizes, allocate per-group PERMANENT data
     * (d_acone_con, scatter map), accumulate peak scratch sizes. */
    size_t peak_col_mats = 0;
    for (int gi = 0; gi < S->ngroups; gi++)
    {
        gpu_schur_group_t *Sg = &S->groups[gi];
        gpu_psd_group_t *Pg = &P->groups[gi];
        int B = Pg->ncones;
        Sg->ncones = B;
        Sg->h_c_k = (int *)malloc((size_t)B * sizeof(int));
        Sg->h_acone_off = (int *)malloc((size_t)(B + 1) * sizeof(int));
        Sg->h_con_off = (int *)malloc((size_t)(B + 1) * sizeof(int));
        Sg->h_scatter_off = (int *)malloc((size_t)(B + 1) * sizeof(int));
        Sg->h_acone_off[0] = 0;
        Sg->h_con_off[0] = 0;
        Sg->h_scatter_off[0] = 0;
        int total_c = 0;
        int max_c_group = 0;
        int max_row_nnz_group = 0;
        long double selector_products_group = 0.0L;
        long double generic_gemm_flops_group = 0.0L;
        std::vector<unsigned char> selector_diag_mask((size_t)Pg->len, 0);
        for (int jj = 0, off = 0; jj < Pg->n; ++jj)
        {
            selector_diag_mask[(size_t)off] = 1;
            off += Pg->n - jj;
        }
        /* The cones of the group by slot. */
        int *h_cone_idx = (int *)malloc((size_t)B * sizeof(int));
        std::fill(h_cone_idx, h_cone_idx + B, -1);
        for (int kglobal = 0; kglobal < P->n_cones; kglobal++)
        {
            if (P->cone_group[kglobal] != gi)
                continue;
            int slot = P->cone_slot[kglobal];
            if ((unsigned)slot >= (unsigned)B || h_cone_idx[slot] != -1)
            {
                fprintf(stderr,
                        "[schur] error: invalid PSD group map (group=%d cone=%d slot=%d size=%d)\n",
                        gi,
                        kglobal,
                        slot,
                        B);
                free(h_cone_idx);
                return reject_group_setup();
            }
            h_cone_idx[slot] = kglobal;
        }
        for (int slot = 0; slot < B; slot++)
        {
            if (h_cone_idx[slot] < 0)
            {
                fprintf(stderr, "[schur] error: incomplete PSD group map (group=%d slot=%d size=%d)\n", gi, slot, B);
                free(h_cone_idx);
                return reject_group_setup();
            }
        }
        for (int k = 0; k < B; k++)
        {
            int kglobal = h_cone_idx[k];
            int sl = R.psd_slot[kglobal]; /* slot in the global PSD ordering */
            int c = R.ncon[sl];
            if (c > max_c_group)
                max_c_group = c;
            long long suffix_row_nnz = 0;
            for (int a = c - 1; a >= 0; --a)
            {
                const int r0 = R.rowptr[sl][a];
                const int r1 = R.rowptr[sl][a + 1];
                int row_nnz = r1 - r0;
                if (row_nnz > max_row_nnz_group)
                    max_row_nnz_group = row_nnz;
                suffix_row_nnz += row_nnz;
                int diagonal_nnz = 0;
                for (int e = r0; e < r1; ++e)
                    diagonal_nnz += selector_diag_mask[(size_t)R.lcol[sl][e]] != 0;
                const int weighted_b_nnz = diagonal_nnz + 2 * (row_nnz - diagonal_nnz);
                selector_products_group += (long double)suffix_row_nnz * weighted_b_nnz;
            }
            generic_gemm_flops_group += 4.0L * c * Pg->n * Pg->n * Pg->n;
            Sg->h_c_k[k] = c;
            Sg->h_acone_off[k + 1] = Sg->h_acone_off[k] + c * Pg->len;
            Sg->h_con_off[k + 1] = Sg->h_con_off[k] + c;
            int pairs = (int)(((long long)c * (c + 1)) / 2);
            Sg->h_scatter_off[k + 1] = Sg->h_scatter_off[k] + pairs;
            total_c += c;
        }
        Sg->total_c = total_c;
        Sg->selector_max_c = max_c_group;
        const double selector_work_ratio =
            generic_gemm_flops_group > 0.0L ? (double)(selector_products_group / generic_gemm_flops_group) : HUGE_VAL;
        /* The smallest blocks have at most ten entries in a row, and dense products of them cost a launch as well. */
        Sg->use_selector_direct = total_c > 0 &&
            (Pg->n < CHAINSDP_GPU_SCHUR_SELECTOR_MIN_ORDER ||
             (max_row_nnz_group <= CHAINSDP_GPU_SCHUR_SELECTOR_MAX_ROW_NNZ &&
              selector_work_ratio <= CHAINSDP_GPU_SCHUR_SELECTOR_MAX_WORK_RATIO));
        if (Sg->use_selector_direct)
        {
            ++selector_direct_groups;
            selector_direct_cones += B;
        }
        if (LOG_V(3))
        {
            fprintf(stderr,
                    "[schur] selector group=%d n=%d cones=%d max-c=%d max-row-nnz=%d work-ratio=%.5f selected=%d\n",
                    gi,
                    Pg->n,
                    B,
                    max_c_group,
                    max_row_nnz_group,
                    selector_work_ratio,
                    Sg->use_selector_direct);
        }

        /* Compute per-cone CSR nnz totals + rowptr layout for THIS group. */
        Sg->h_rowptr_off = (int *)malloc((size_t)(B + 1) * sizeof(int));
        Sg->h_nnz_off = (int *)malloc((size_t)(B + 1) * sizeof(int));
        Sg->h_rowptr_off[0] = 0;
        Sg->h_nnz_off[0] = 0;
        for (int k = 0; k < B; k++)
        {
            int kglobal = h_cone_idx[k];
            int sl = R.psd_slot[kglobal];
            int c = R.ncon[sl];
            int nnz_k = R.rowptr[sl][c];
            Sg->h_rowptr_off[k + 1] = Sg->h_rowptr_off[k] + (c + 1);
            Sg->h_nnz_off[k + 1] = Sg->h_nnz_off[k] + nnz_k;
        }
        size_t total_rowptr = (size_t)Sg->h_rowptr_off[B];
        size_t total_nnz = (size_t)Sg->h_nnz_off[B];
        size_t scatter_total = (size_t)Sg->h_scatter_off[B];
        Sg->col_mats_total = (size_t)total_c * (size_t)Pg->n2;
        if (!Sg->use_selector_direct && Sg->col_mats_total > peak_col_mats)
            peak_col_mats = Sg->col_mats_total;

        /* PERMANENT per-group state. The sparse CSR is the only permanent storage. */
        Sg->d_acone_con = nullptr;
        if (total_c > 0)
            CUDA_CHECK(cudaMalloc(&Sg->d_acone_con, (size_t)total_c * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&Sg->d_acone_rowptr, total_rowptr * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&Sg->d_acone_i, (total_nnz > 0 ? total_nnz : 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&Sg->d_acone_j, (total_nnz > 0 ? total_nnz : 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&Sg->d_acone_val_scaled, (total_nnz > 0 ? total_nnz : 1) * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&Sg->d_rowptr_off, (size_t)(B + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&Sg->d_nnz_off, (size_t)(B + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&Sg->d_scatter_idx, (size_t)(scatter_total > 0 ? scatter_total : 1) * sizeof(int)));
        CUDA_CHECK(
            cudaMemcpy(Sg->d_rowptr_off, Sg->h_rowptr_off, (size_t)(B + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(Sg->d_nnz_off, Sg->h_nnz_off, (size_t)(B + 1) * sizeof(int), cudaMemcpyHostToDevice));
        Sg->d_ordered_scatter_targets = Sg->d_ordered_scatter_items = nullptr;
        Sg->d_W_ptrs = nullptr;
        Sg->n_chunks = 0;
        Sg->h_chunk_start = Sg->h_chunk_size = Sg->h_chunk_pair = Sg->h_chunk_seg_off = nullptr;
        Sg->h_seg_cone = Sg->h_seg_b_start = Sg->h_seg_chunk = Sg->h_seg_slot = nullptr;
        Sg->d_scratch_in_ptrs = Sg->d_scratch_mid_ptrs = nullptr;
        Sg->sparse_congruence_inner = 0;
        Sg->d_scratch_mid_right_ptrs = nullptr;
        CUDA_CHECK(cudaMalloc(&Sg->d_acone_off, (size_t)(B + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&Sg->d_con_off, (size_t)(B + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&Sg->d_scatter_off, (size_t)(B + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&Sg->d_c_k, (size_t)B * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(Sg->d_acone_off, Sg->h_acone_off, (size_t)(B + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(Sg->d_con_off, Sg->h_con_off, (size_t)(B + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(
            cudaMemcpy(Sg->d_scatter_off, Sg->h_scatter_off, (size_t)(B + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(Sg->d_c_k, Sg->h_c_k, (size_t)B * sizeof(int), cudaMemcpyHostToDevice));

        /* Pack per-group sparse CSR: rowptr (per cone), i/j (svec→matrix coords),
         * val_scaled (× √2 off-diag, so the pair kernels need no scaling). */
        int *h_rowptr_pack = (int *)malloc(total_rowptr * sizeof(int));
        int *h_i_pack = (int *)malloc((total_nnz > 0 ? total_nnz : 1) * sizeof(int));
        int *h_j_pack = (int *)malloc((total_nnz > 0 ? total_nnz : 1) * sizeof(int));
        double *h_v_pack = (double *)malloc((total_nnz > 0 ? total_nnz : 1) * sizeof(double));
        int *h_con = (int *)malloc((size_t)(total_c > 0 ? total_c : 1) * sizeof(int));
        int n_g = Pg->n;
        for (int k = 0; k < B; k++)
        {
            int kglobal = h_cone_idx[k];
            int sl = R.psd_slot[kglobal];
            int c = R.ncon[sl];
            int nnz_k = R.rowptr[sl][c];
            memcpy(h_rowptr_pack + Sg->h_rowptr_off[k], R.rowptr[sl], (size_t)(c + 1) * sizeof(int));
            memcpy(h_con + Sg->h_con_off[k], R.con[sl], (size_t)c * sizeof(int));
            /* decode lcol (svec idx) → (i, j) and pre-scale value by √2 off-diag */
            int base = Sg->h_nnz_off[k];
            for (int e = 0; e < nnz_k; e++)
            {
                int sv = R.lcol[sl][e];
                /* invert column-major lower-tri svec index */
                int jj = 0;
                int off = 0;
                while (off + (n_g - jj) <= sv)
                {
                    off += (n_g - jj);
                    jj++;
                }
                int ii = jj + (sv - off);
                h_i_pack[base + e] = ii;
                h_j_pack[base + e] = jj;
                h_v_pack[base + e] = (ii == jj) ? R.val[sl][e] : R.val[sl][e] * CHAINSDP_SQRT2;
            }
        }

        if (sparse_congruence && !Sg->use_selector_direct && Pg->n >= CHAINSDP_GPU_SCHUR_SPARSE_CONGRUENCE_MIN_ORDER &&
            Pg->n <= kSparseCongruenceMaxOrder && max_row_nnz_group <= kSparseCongruenceMaxEntries)
        {
            std::vector<int> stamp((size_t)Pg->n, -1);
            int row_id = 0;
            int max_support = 0;
            for (int k = 0; k < B; ++k)
            {
                const int *ptr = h_rowptr_pack + Sg->h_rowptr_off[k];
                for (int b = 0; b < Sg->h_c_k[k]; ++b, ++row_id)
                {
                    int support = 0;
                    for (int p = ptr[b]; p < ptr[b + 1]; ++p)
                    {
                        const int e = Sg->h_nnz_off[k] + p;
                        for (const int v : {h_i_pack[e], h_j_pack[e]})
                        {
                            if (stamp[v] != row_id)
                            {
                                stamp[v] = row_id;
                                ++support;
                            }
                        }
                    }
                    max_support = std::max(max_support, support);
                }
            }
            const int inner = ceil_div(max_support, 8) * 8;
            /* Fit both skinny operands into one n-by-n scratch slot. */
            Sg->sparse_congruence_inner = (2 * inner <= Pg->n ? inner : 0);
            if (LOG_V(3))
                fprintf(stderr,
                        "[schur] order %d: skinny congruence width %d (maximum %d)\n",
                        Pg->n,
                        Sg->sparse_congruence_inner,
                        max_support);
        }
        CUDA_CHECK(cudaMemcpy(Sg->d_acone_rowptr, h_rowptr_pack, total_rowptr * sizeof(int), cudaMemcpyHostToDevice));
        if (total_nnz > 0)
        {
            CUDA_CHECK(cudaMemcpy(Sg->d_acone_i, h_i_pack, total_nnz * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(Sg->d_acone_j, h_j_pack, total_nnz * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(
                cudaMemcpy(Sg->d_acone_val_scaled, h_v_pack, total_nnz * sizeof(double), cudaMemcpyHostToDevice));
        }
        if (total_c > 0)
            CUDA_CHECK(cudaMemcpy(Sg->d_acone_con, h_con, (size_t)total_c * sizeof(int), cudaMemcpyHostToDevice));
        if (scatter_total > 0)
        {
            /* CUDA grid.y is limited to 65535; chunk only the cone dimension. */
            for (int cone_base = 0; cone_base < B; cone_base += 65535)
            {
                const int cone_chunk = (B - cone_base < 65535) ? (B - cone_base) : 65535;
                const dim3 grid((unsigned int)max_c_group, (unsigned int)cone_chunk);
                k_build_scatter_group<<<grid, 128, 0, g_gpu.stream>>>(Sg->d_acone_con,
                                                                      Sg->d_con_off,
                                                                      Sg->d_c_k,
                                                                      Sg->d_scatter_off,
                                                                      cone_base,
                                                                      B,
                                                                      upper,
                                                                      S->d_Hp,
                                                                      S->d_Hi,
                                                                      Sg->d_scatter_idx);
                CUDA_CHECK(cudaPeekAtLastError());
            }
        }

        free(h_rowptr_pack);
        free(h_i_pack);
        free(h_j_pack);
        free(h_v_pack);
        free(h_con);
        free(h_cone_idx);

        /* Pointer arrays for the cuBLAS *Batched APIs are built in the SECOND
         * pass below, after the global scratch is allocated (their targets are the
         * global scratch slabs, not per-group memory). */
    }

    /* ---- Global scratch, capped by both the chunk target and the largest
     * live per-group data. */
    size_t target_chunk_bytes = CHAINSDP_GPU_SCHUR_ASSEMBLY_CHUNK_BYTES > (uint64_t)SIZE_MAX
        ? SIZE_MAX
        : (size_t)CHAINSDP_GPU_SCHUR_ASSEMBLY_CHUNK_BYTES;
    /* find max n² across PSD groups */
    int max_n2 = 0;
    for (int gi = 0; gi < S->ngroups; gi++)
        if (P->groups[gi].n2 > max_n2)
            max_n2 = P->groups[gi].n2;
    size_t target_elems = target_chunk_bytes / sizeof(double);
    if (target_elems == 0)
        target_elems = 1;
    /* One dense item must fit even when it exceeds the chunk target. */
    if (max_n2 > 0 && target_elems < (size_t)max_n2)
        target_elems = (size_t)max_n2;
    size_t scratch_elems = peak_col_mats;
    if (scratch_elems == 0)
        scratch_elems = 1;
    if (scratch_elems > target_elems)
        scratch_elems = target_elems;
    S->scratch_in_n = scratch_elems;
    CUDA_CHECK(cudaMalloc(&S->d_scratch_in, (S->scratch_in_n > 0 ? S->scratch_in_n : 1) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&S->d_scratch_mid, (S->scratch_in_n > 0 ? S->scratch_in_n : 1) * sizeof(double)));

    /* ---- Second pass: per-group pointer arrays pointing into the global scratch ---- */
    for (int gi = 0; gi < S->ngroups; gi++)
    {
        gpu_schur_group_t *Sg = &S->groups[gi];
        gpu_psd_group_t *Pg = &P->groups[gi];
        int B = Pg->ncones, n2 = Pg->n2;
        int total_c = Sg->total_c;
        if (total_c == 0)
            continue;
        if (Sg->use_selector_direct)
        {
            if (!assembled_at_once(Sg))
                continue;
            /* One chunk, without scratch. */
            Sg->n_chunks = 1;
            Sg->h_chunk_start = (int *)calloc(2, sizeof(int));
            Sg->h_chunk_size = (int *)malloc(sizeof(int));
            Sg->h_chunk_pair = (int *)calloc(2, sizeof(int));
            Sg->h_chunk_start[1] = Sg->h_chunk_size[0] = total_c;
            Sg->h_chunk_pair[1] = Sg->h_scatter_off[B];
            map_group(Sg, S->Hnnz, Pg->n, &ordered_remaining);
            continue;
        }
        double **h_Wptrs = (double **)malloc((size_t)total_c * sizeof(double *));
        for (int k = 0; k < B; k++)
        {
            int c = Sg->h_c_k[k];
            for (int j = 0; j < c; j++)
            {
                int col_idx = Sg->h_con_off[k] + j;
                h_Wptrs[col_idx] = Pg->d_W + (size_t)k * n2;
            }
        }
        CUDA_CHECK(cudaMalloc(&Sg->d_W_ptrs, (size_t)total_c * sizeof(double *)));
        CUDA_CHECK(cudaMemcpy(Sg->d_W_ptrs, h_Wptrs, (size_t)total_c * sizeof(double *), cudaMemcpyHostToDevice));
        free(h_Wptrs);

        /* ----- Cross-cone chunk schedule -----
         * Walk items in (cone, b) order, greedy-pack into chunks of size chunk_c.
         * Each cone contributes a contiguous segment to (typically) 1 chunk; large
         * cones (c_k > chunk_c) split across consecutive chunks. Items in a chunk
         * occupy scratch slots 0..chunk_size-1; their W ptrs are at
         *   Sg->d_W_ptrs[h_chunk_start[c] .. h_chunk_start[c] + h_chunk_size[c]).
         */
        size_t group_capacity = S->scratch_in_n / (size_t)n2;
        if (group_capacity < 1)
            group_capacity = 1;
        if (group_capacity > (size_t)total_c)
            group_capacity = (size_t)total_c;
        if (group_capacity > (size_t)INT_MAX)
            group_capacity = INT_MAX;
        int chunk_c = (int)group_capacity;
        /* Upper bound on segments: each cone splits into at most ceil(c_k/chunk_c)+1
         * segments. Conservative: total_c (one item per segment in the worst case). */
        int max_segs = total_c > 0 ? total_c : 1;
        int *tmp_chunk_start = (int *)malloc((size_t)(total_c / chunk_c + 2) * sizeof(int));
        int *tmp_chunk_size = (int *)malloc((size_t)(total_c / chunk_c + 2) * sizeof(int));
        int *tmp_chunk_segoff = (int *)malloc((size_t)(total_c / chunk_c + 2) * sizeof(int));
        int *tmp_seg_cone = (int *)malloc((size_t)max_segs * sizeof(int));
        int *tmp_seg_b = (int *)malloc((size_t)max_segs * sizeof(int));
        int *tmp_seg_chunk = (int *)malloc((size_t)max_segs * sizeof(int));
        int *tmp_seg_slot = (int *)malloc((size_t)max_segs * sizeof(int));
        int n_chunks = 0, n_segs = 0;
        int chunk_used = 0, chunk_start_item = 0;
        tmp_chunk_start[0] = 0;
        tmp_chunk_segoff[0] = 0;
        for (int k = 0; k < B; k++)
        {
            int c_k = Sg->h_c_k[k];
            int b_remaining = 0;
            while (b_remaining < c_k)
            {
                int free_slots = chunk_c - chunk_used;
                int take = (c_k - b_remaining < free_slots) ? (c_k - b_remaining) : free_slots;
                if (take > 0)
                {
                    tmp_seg_cone[n_segs] = k;
                    tmp_seg_b[n_segs] = b_remaining;
                    tmp_seg_chunk[n_segs] = take;
                    tmp_seg_slot[n_segs] = chunk_used;
                    n_segs++;
                    chunk_used += take;
                    b_remaining += take;
                }
                if (chunk_used == chunk_c)
                {
                    tmp_chunk_size[n_chunks] = chunk_used;
                    n_chunks++;
                    tmp_chunk_start[n_chunks] = chunk_start_item + chunk_used;
                    tmp_chunk_segoff[n_chunks] = n_segs;
                    chunk_start_item += chunk_used;
                    chunk_used = 0;
                }
            }
        }
        if (chunk_used > 0)
        {
            tmp_chunk_size[n_chunks] = chunk_used;
            n_chunks++;
            tmp_chunk_start[n_chunks] = chunk_start_item + chunk_used;
            tmp_chunk_segoff[n_chunks] = n_segs;
        }
        Sg->n_chunks = n_chunks;
        Sg->h_chunk_start = (int *)malloc((size_t)(n_chunks + 1) * sizeof(int));
        Sg->h_chunk_size = (int *)malloc((size_t)n_chunks * sizeof(int));
        Sg->h_chunk_seg_off = (int *)malloc((size_t)(n_chunks + 1) * sizeof(int));
        Sg->h_seg_cone = (int *)malloc((size_t)(n_segs > 0 ? n_segs : 1) * sizeof(int));
        Sg->h_seg_b_start = (int *)malloc((size_t)(n_segs > 0 ? n_segs : 1) * sizeof(int));
        Sg->h_seg_chunk = (int *)malloc((size_t)(n_segs > 0 ? n_segs : 1) * sizeof(int));
        Sg->h_seg_slot = (int *)malloc((size_t)(n_segs > 0 ? n_segs : 1) * sizeof(int));
        memcpy(Sg->h_chunk_start, tmp_chunk_start, (size_t)(n_chunks + 1) * sizeof(int));
        memcpy(Sg->h_chunk_size, tmp_chunk_size, (size_t)n_chunks * sizeof(int));
        memcpy(Sg->h_chunk_seg_off, tmp_chunk_segoff, (size_t)(n_chunks + 1) * sizeof(int));
        if (n_segs > 0)
        {
            memcpy(Sg->h_seg_cone, tmp_seg_cone, (size_t)n_segs * sizeof(int));
            memcpy(Sg->h_seg_b_start, tmp_seg_b, (size_t)n_segs * sizeof(int));
            memcpy(Sg->h_seg_chunk, tmp_seg_chunk, (size_t)n_segs * sizeof(int));
            memcpy(Sg->h_seg_slot, tmp_seg_slot, (size_t)n_segs * sizeof(int));
        }
        free(tmp_chunk_start);
        free(tmp_chunk_size);
        free(tmp_chunk_segoff);
        free(tmp_seg_cone);
        free(tmp_seg_b);
        free(tmp_seg_chunk);
        free(tmp_seg_slot);

        /* A chunk is an interval of the (cone, b, a) order of the pairs. */
        Sg->h_chunk_pair = (int *)malloc((size_t)(n_chunks + 1) * sizeof(int));
        for (int chunk = 0; chunk < n_chunks; ++chunk)
        {
            const int segment = Sg->h_chunk_seg_off[chunk], cone = Sg->h_seg_cone[segment];
            Sg->h_chunk_pair[chunk] =
                Sg->h_scatter_off[cone] + schur_pair_column(Sg->h_seg_b_start[segment], Sg->h_c_k[cone]);
        }
        Sg->h_chunk_pair[n_chunks] = Sg->h_scatter_off[B];
        if (assembled_at_once(Sg))
            map_group(Sg, S->Hnnz, Pg->n, &ordered_remaining);

        /* Per-group scratch pointer arrays (same for every chunk: items at slots
         * 0..chunk_c-1 of scratch_in/scratch_mid). cublasDgemmBatched only reads
         * the first chunk_size entries of these, so over-allocating to chunk_c
         * is harmless. */
        double **h_sin = (double **)malloc((size_t)chunk_c * sizeof(double *));
        double **h_smid = (double **)malloc((size_t)chunk_c * sizeof(double *));
        for (int i = 0; i < chunk_c; i++)
        {
            h_sin[i] = S->d_scratch_in + (size_t)i * n2;
            h_smid[i] = S->d_scratch_mid + (size_t)i * n2;
        }
        CUDA_CHECK(cudaMalloc(&Sg->d_scratch_in_ptrs, (size_t)chunk_c * sizeof(double *)));
        CUDA_CHECK(cudaMalloc(&Sg->d_scratch_mid_ptrs, (size_t)chunk_c * sizeof(double *)));
        CUDA_CHECK(
            cudaMemcpy(Sg->d_scratch_in_ptrs, h_sin, (size_t)chunk_c * sizeof(double *), cudaMemcpyHostToDevice));
        CUDA_CHECK(
            cudaMemcpy(Sg->d_scratch_mid_ptrs, h_smid, (size_t)chunk_c * sizeof(double *), cudaMemcpyHostToDevice));

        if (Sg->sparse_congruence_inner)
        {
            std::vector<double *> right((size_t)chunk_c);
            const size_t offset = (size_t)Pg->n * Sg->sparse_congruence_inner;
            for (int i = 0; i < chunk_c; ++i)
                right[i] = h_smid[i] + offset;
            CUDA_CHECK(cudaMalloc(&Sg->d_scratch_mid_right_ptrs, (size_t)chunk_c * sizeof(double *)));
            CUDA_CHECK(cudaMemcpy(Sg->d_scratch_mid_right_ptrs,
                                  right.data(),
                                  (size_t)chunk_c * sizeof(double *),
                                  cudaMemcpyHostToDevice));
        }
        free(h_sin);
        free(h_smid);
    }
    if (LOG_V(3))
    {
        fprintf(stderr,
                "[schur] selector-direct groups=%d cones=%d (min-n=%d max-row-nnz=%d max-work-ratio=%.3f)\n",
                selector_direct_groups,
                selector_direct_cones,
                CHAINSDP_GPU_SCHUR_SELECTOR_MIN_ORDER,
                CHAINSDP_GPU_SCHUR_SELECTOR_MAX_ROW_NNZ,
                CHAINSDP_GPU_SCHUR_SELECTOR_MAX_WORK_RATIO);
    }

    /* ---- SOC ---- */
    S->soc_present = (R.soc_idx >= 0);
    if (S->soc_present)
    {
        S->soc_n = R.soc_n;
        CUDA_CHECK(cudaMalloc(&S->d_fv_val, (size_t)(R.soc_nnz > 0 ? R.soc_nnz : 1) * sizeof(double)));
        if (R.soc_nnz > 0)
            CUDA_CHECK(
                cudaMemcpy(S->d_fv_val, R.fv_val.data(), R.fv_val.size() * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&S->d_soc_diag_records,
                              (size_t)(total_soc_pairs > 0 ? total_soc_pairs : 1) * sizeof(gpu_soc_diag_record_t)));
        CUDA_CHECK(
            cudaMalloc(&S->d_soc_u_records, (size_t)(R.soc_nnz > 0 ? R.soc_nnz : 1) * sizeof(gpu_soc_u_record_t)));
        if (total_soc_pairs > 0)
        {
            CUDA_CHECK(cudaMemcpy(S->d_soc_diag_records,
                                  soc_diag_records,
                                  (size_t)total_soc_pairs * sizeof(gpu_soc_diag_record_t),
                                  cudaMemcpyHostToDevice));
        }
        if (R.soc_nnz > 0)
        {
            CUDA_CHECK(cudaMemcpy(S->d_soc_u_records,
                                  soc_u_records,
                                  (size_t)R.soc_nnz * sizeof(gpu_soc_u_record_t),
                                  cudaMemcpyHostToDevice));
        }
        S->soc_diag_nrecords = total_soc_pairs;
        S->soc_u_nrecords = R.soc_nnz;
        CUDA_CHECK(cudaMalloc(&S->d_u, (size_t)m * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&S->d_Hinv_u, (size_t)m * sizeof(double)));
        /* Persistent SMW correction scratch, produced and consumed on the
         * stream without host round trips. */
        CUDA_CHECK(cudaMalloc(&S->d_smw_dot, sizeof(double)));
        CUDA_CHECK(cudaMalloc(&S->d_smw_coef, sizeof(double)));
        CUDA_CHECK(cudaMalloc(&S->d_denom_h, sizeof(double)));
        CUDA_CHECK(cudaMallocHost(&S->h_smw_dot, sizeof(double)));
        /* references to per-iter SOC scaling values (owned by gpu_problem) */
        S->d_soc_scale_ref = P->soc.d_soc_scale;
        S->d_wbar_ref = P->soc.d_wbar;
        S->soc_nnz = R.soc_nnz;
    }

    /* free host scratch */
    free(Hp_csr);
    free(Hi_csr);
    free(diagpos);
    free(soc_diag_records);
    free(soc_u_records);

    S->nfac = 0;
    S->skip_chol = 0;
    S->min_reg = CHAINSDP_SCHUR_REG_START;
    S->applied_reg = 0.0;
    S->use_assemble_graph = 1;
    S->assemble_graph_built = 0;
    S->assemble_graph = nullptr;
    S->assemble_exec = nullptr;
    return S;
}

/* ============== gpu_schur_factor ========================================= */

int gpu_schur_factor(gpu_schur_t *S, gpu_problem_t *P, gpu_chol_t *C)
{
    if (!S || !P)
        return GPU_SCHUR_INVALID_STATE;
    if (!S->skip_chol && !C)
        return GPU_SCHUR_FACTOR_UNAVAILABLE;
    cudaStream_t st = g_gpu.stream;
    /* The assembly is captured into a CUDA graph on the first call and replayed
     * afterwards (see gpu_schur_t).  A failed capture or replay disables the
     * graph and assembles live. */
    auto destroy_assemble_graph = [&]()
    {
        if (S->assemble_exec)
        {
            cudaError_t rc = cudaGraphExecDestroy(S->assemble_exec);
            if (rc != cudaSuccess && LOG_V(1))
                fprintf(stderr,
                        "[schur] warning: cudaGraphExecDestroy after a graph failure: %s\n",
                        cudaGetErrorString(rc));
            S->assemble_exec = nullptr;
        }
        if (S->assemble_graph)
        {
            cudaError_t rc = cudaGraphDestroy(S->assemble_graph);
            if (rc != cudaSuccess && LOG_V(1))
                fprintf(
                    stderr, "[schur] warning: cudaGraphDestroy after a graph failure: %s\n", cudaGetErrorString(rc));
            S->assemble_graph = nullptr;
        }
        S->assemble_graph_built = 0;
    };
    auto disable_assemble_graph = [&](const char *stage, cudaError_t rc)
    {
        if (LOG_V(1))
            fprintf(stderr,
                    "[schur] warning: assembly graph failed at %s: %s; assembling without graphs\n",
                    stage,
                    cudaGetErrorString(rc));
        destroy_assemble_graph();
        S->use_assemble_graph = 0;
        /* Clear recoverable launch/configuration state before the live retry. */
        (void)cudaGetLastError();
    };

    /* During capture, turn synchronous assembly API/launch errors into a false
     * return so EndCapture can unwind the stream and the whole assembly can be
     * rerun live exactly once. On the normal live path preserve the project's
     * strict CUDA/cuBLAS failure policy. */
#define ASSEMBLY_CUDA(call)                                                                                            \
    do                                                                                                                 \
    {                                                                                                                  \
        cudaError_t _assembly_cuda_rc = (call);                                                                        \
        if (_assembly_cuda_rc != cudaSuccess)                                                                          \
        {                                                                                                              \
            if (!recoverable)                                                                                          \
                CUDA_CHECK(_assembly_cuda_rc);                                                                         \
            return false;                                                                                              \
        }                                                                                                              \
    } while (0)
#define ASSEMBLY_CUBLAS(call)                                                                                          \
    do                                                                                                                 \
    {                                                                                                                  \
        cublasStatus_t _assembly_cublas_rc = (call);                                                                   \
        if (_assembly_cublas_rc != CUBLAS_STATUS_SUCCESS)                                                              \
        {                                                                                                              \
            if (!recoverable)                                                                                          \
                CUBLAS_CHECK(_assembly_cublas_rc);                                                                     \
            return false;                                                                                              \
        }                                                                                                              \
    } while (0)

    auto run_assembly = [&](bool recoverable) -> bool
    {
        /* zero H */
        ASSEMBLY_CUDA(cudaMemsetAsync(S->d_Hx, 0, (size_t)S->Hnnz * sizeof(double), st));

        /* Generic path, per group, in chunks of (cone, b) items that may span
         * several cones:
         *   A: zero the chunk slots and gather each sparse A_b densely;
         *   B: scratch_mid = W_k A_b, C: scratch_in = scratch_mid W_k
         *      (pointer-array batched GEMMs);
         *   D: add <A_a, W_k A_b W_k> for every a >= b of the cone (sparse A_a)
         *      into H through the scatter map.
         * Two n x n slabs per item are live; CHAINSDP_GPU_SCHUR_ASSEMBLY_CHUNK_BYTES
         * caps the chunk. */
        double one = 1.0, zero = 0.0;
        for (int gi = 0; gi < S->ngroups; gi++)
        {
            gpu_schur_group_t *Sg = &S->groups[gi];
            gpu_psd_group_t *Pg = &P->groups[gi];
            int n = Pg->n, n2 = Pg->n2;
            if (Sg->total_c == 0)
                continue;
            if (Sg->use_selector_direct)
            {
                /* Moment-selector path: evaluate each cone's local lower triangle
                 * directly from its sparse coordinate rows.  No dense A_b, W*A_b, or
                 * W*A_b*W slabs are materialized. */
                if (Sg->d_ordered_scatter_targets)
                {
                    const unsigned count = Sg->h_chunk_pair[1];
                    k_selector_schur_group<<<1 + (count - 1) / 256, 256, 0, st>>>(Sg->d_ordered_scatter_targets,
                                                                                  Sg->d_ordered_scatter_items,
                                                                                  count,
                                                                                  S->Hnnz,
                                                                                  ordered_row_bits(Sg->selector_max_c),
                                                                                  Sg->d_item_cones,
                                                                                  Sg->d_con_off,
                                                                                  Sg->d_acone_rowptr,
                                                                                  Sg->d_acone_i,
                                                                                  Sg->d_acone_j,
                                                                                  Sg->d_acone_val_scaled,
                                                                                  Sg->d_rowptr_off,
                                                                                  Sg->d_nnz_off,
                                                                                  Pg->d_W,
                                                                                  n,
                                                                                  S->d_Hx);
                    ASSEMBLY_CUDA(cudaPeekAtLastError());
                    continue;
                }
                for (int k = 0; k < Sg->ncones; ++k)
                {
                    const int c_k = Sg->h_c_k[k];
                    if (c_k == 0)
                        continue;
                    k_selector_schur_cone<<<c_k, 128, 0, st>>>(Sg->d_acone_rowptr + Sg->h_rowptr_off[k],
                                                               Sg->d_acone_i + Sg->h_nnz_off[k],
                                                               Sg->d_acone_j + Sg->h_nnz_off[k],
                                                               Sg->d_acone_val_scaled + Sg->h_nnz_off[k],
                                                               c_k,
                                                               Sg->d_scatter_idx + Sg->h_scatter_off[k],
                                                               Pg->d_W + (size_t)k * n2,
                                                               n,
                                                               S->d_Hx);
                    ASSEMBLY_CUDA(cudaPeekAtLastError());
                }
                continue;
            }

            /* Each chunk batches W A_b W products, possibly across several cones. */
            for (int cidx = 0; cidx < Sg->n_chunks; cidx++)
            {
                int chunk_size = Sg->h_chunk_size[cidx];
                int item_global0 = Sg->h_chunk_start[cidx]; /* W_ptrs slice base */
                int seg0 = Sg->h_chunk_seg_off[cidx];
                int seg1 = Sg->h_chunk_seg_off[cidx + 1];

                if (Sg->sparse_congruence_inner)
                {
                    for (int s = seg0; s < seg1; ++s)
                    {
                        const int k = Sg->h_seg_cone[s];
                        const int nnz_offset = Sg->h_nnz_off[k];
                        k_gather_sparse_congruence<<<Sg->h_seg_chunk[s], 128, 0, st>>>(
                            Sg->d_acone_rowptr + Sg->h_rowptr_off[k],
                            Sg->d_acone_i + nnz_offset,
                            Sg->d_acone_j + nnz_offset,
                            Sg->d_acone_val_scaled + nnz_offset,
                            Pg->d_W + (size_t)k * n2,
                            Sg->h_seg_b_start[s],
                            S->d_scratch_mid + (size_t)Sg->h_seg_slot[s] * n2,
                            n,
                            Sg->sparse_congruence_inner);
                        ASSEMBLY_CUDA(cudaPeekAtLastError());
                    }
                    ASSEMBLY_CUBLAS(cublasDgemmBatched(g_gpu.cublas,
                                                       CUBLAS_OP_N,
                                                       CUBLAS_OP_T,
                                                       n,
                                                       n,
                                                       Sg->sparse_congruence_inner,
                                                       &one,
                                                       (const double **)Sg->d_scratch_mid_ptrs,
                                                       n,
                                                       (const double **)Sg->d_scratch_mid_right_ptrs,
                                                       n,
                                                       &zero,
                                                       Sg->d_scratch_in_ptrs,
                                                       n,
                                                       chunk_size));
                }
                else
                {
                    /* Zero only the slots of this chunk. */
                    ASSEMBLY_CUDA(cudaMemsetAsync(S->d_scratch_in, 0, (size_t)chunk_size * n2 * sizeof(double), st));

                    /* Gather into the chunk slots, in one launch when the cone of each item is known. */
                    if (Sg->d_item_cones)
                    {
                        k_gather_schur_group<<<chunk_size, 64, 0, st>>>(Sg->d_acone_rowptr,
                                                                        Sg->d_acone_i,
                                                                        Sg->d_acone_j,
                                                                        Sg->d_acone_val_scaled,
                                                                        Sg->d_rowptr_off,
                                                                        Sg->d_nnz_off,
                                                                        Sg->d_con_off,
                                                                        Sg->d_item_cones,
                                                                        item_global0,
                                                                        S->d_scratch_in,
                                                                        n);
                        ASSEMBLY_CUDA(cudaPeekAtLastError());
                    }
                    else
                        for (int s = seg0; s < seg1; s++)
                        {
                            int k = Sg->h_seg_cone[s];
                            int bstart = Sg->h_seg_b_start[s];
                            int seg_chunk = Sg->h_seg_chunk[s];
                            int slot = Sg->h_seg_slot[s];
                            const int *rowptr_cone = Sg->d_acone_rowptr + Sg->h_rowptr_off[k];
                            const int *idx_i_cone = Sg->d_acone_i + Sg->h_nnz_off[k];
                            const int *idx_j_cone = Sg->d_acone_j + Sg->h_nnz_off[k];
                            const double *val_cone = Sg->d_acone_val_scaled + Sg->h_nnz_off[k];
                            k_gather_cone_chunk<<<seg_chunk, 64, 0, st>>>(rowptr_cone,
                                                                          idx_i_cone,
                                                                          idx_j_cone,
                                                                          val_cone,
                                                                          bstart,
                                                                          seg_chunk,
                                                                          S->d_scratch_in + (size_t)slot * n2,
                                                                          n);
                            ASSEMBLY_CUDA(cudaPeekAtLastError());
                        }

                    /* Step B: scratch_mid[i] = W_ptr[i] * scratch_in[i] for i=0..chunk_size.
                     * W_ptr[i] varies per item (different cones) → use the pointer-array
                     * variant. The d_W_ptrs base array is pre-built in setup as one entry
                     * per global item index in this group; slice it from item_global0. */
                    const double **W_ptrs = (const double **)(Sg->d_W_ptrs + item_global0);
                    ASSEMBLY_CUBLAS(cublasDgemmBatched(g_gpu.cublas,
                                                       CUBLAS_OP_N,
                                                       CUBLAS_OP_N,
                                                       n,
                                                       n,
                                                       n,
                                                       &one,
                                                       W_ptrs,
                                                       n,
                                                       (const double **)Sg->d_scratch_in_ptrs,
                                                       n,
                                                       &zero,
                                                       Sg->d_scratch_mid_ptrs,
                                                       n,
                                                       chunk_size));

                    /* Step C: scratch_in[i] = scratch_mid[i] * W_ptr[i] */
                    ASSEMBLY_CUBLAS(cublasDgemmBatched(g_gpu.cublas,
                                                       CUBLAS_OP_N,
                                                       CUBLAS_OP_N,
                                                       n,
                                                       n,
                                                       n,
                                                       &one,
                                                       (const double **)Sg->d_scratch_mid_ptrs,
                                                       n,
                                                       W_ptrs,
                                                       n,
                                                       &zero,
                                                       Sg->d_scratch_in_ptrs,
                                                       n,
                                                       chunk_size));
                }

                /* Each slot contains W A_b W. Scatter can read A_a outside this chunk. */
                if (Sg->d_ordered_scatter_targets)
                {
                    const int first = Sg->h_chunk_pair[cidx];
                    const unsigned count = Sg->h_chunk_pair[cidx + 1] - first;
                    k_scatter_schur_ordered<<<1 + (count - 1) / 256, 256, 0, st>>>(Sg->d_ordered_scatter_targets +
                                                                                       first,
                                                                                   Sg->d_ordered_scatter_items + first,
                                                                                   count,
                                                                                   S->Hnnz,
                                                                                   item_global0,
                                                                                   ordered_row_bits(Sg->selector_max_c),
                                                                                   Sg->d_item_cones,
                                                                                   Sg->d_acone_rowptr,
                                                                                   Sg->d_acone_i,
                                                                                   Sg->d_acone_j,
                                                                                   Sg->d_acone_val_scaled,
                                                                                   Sg->d_rowptr_off,
                                                                                   Sg->d_nnz_off,
                                                                                   S->d_scratch_in,
                                                                                   n,
                                                                                   S->d_Hx);
                    ASSEMBLY_CUDA(cudaPeekAtLastError());
                }
                else
                    for (int s = seg0; s < seg1; s++)
                    {
                        int k = Sg->h_seg_cone[s];
                        int c_k = Sg->h_c_k[k];
                        int bstart = Sg->h_seg_b_start[s];
                        int seg_chunk = Sg->h_seg_chunk[s];
                        int slot = Sg->h_seg_slot[s];
                        const int *rowptr_cone = Sg->d_acone_rowptr + Sg->h_rowptr_off[k];
                        const int *idx_i_cone = Sg->d_acone_i + Sg->h_nnz_off[k];
                        const int *idx_j_cone = Sg->d_acone_j + Sg->h_nnz_off[k];
                        const double *val_cone = Sg->d_acone_val_scaled + Sg->h_nnz_off[k];
                        const int *scatter_idx_cone = Sg->d_scatter_idx + Sg->h_scatter_off[k];
                        dim3 grid(seg_chunk, ceil_div(c_k, 64));
                        k_scatter_cone_chunk<<<grid, 64, 0, st>>>(rowptr_cone,
                                                                  idx_i_cone,
                                                                  idx_j_cone,
                                                                  val_cone,
                                                                  c_k,
                                                                  bstart,
                                                                  seg_chunk,
                                                                  scatter_idx_cone,
                                                                  S->d_scratch_in + (size_t)slot * n2,
                                                                  n,
                                                                  S->d_Hx);
                        ASSEMBLY_CUDA(cudaPeekAtLastError());
                    }
            }
        }

        /* SOC: deterministic target-grouped diagonal + rank-1 u. */
        if (S->soc_present)
        {
            if (S->soc_diag_nrecords > 0)
            {
                k_soc_diag_grouped<<<ceil_div(S->soc_diag_nrecords, 256), 256, 0, st>>>(S->d_soc_diag_records,
                                                                                        S->soc_diag_nrecords,
                                                                                        S->d_fv_val,
                                                                                        S->soc_nnz,
                                                                                        S->d_soc_scale_ref,
                                                                                        S->d_Hx,
                                                                                        S->Hnnz);
                ASSEMBLY_CUDA(cudaPeekAtLastError());
            }
            ASSEMBLY_CUDA(cudaMemsetAsync(S->d_u, 0, (size_t)S->m * sizeof(double), st));
            if (S->soc_u_nrecords > 0)
            {
                k_soc_rank1_u_grouped<<<ceil_div(S->soc_u_nrecords, 256), 256, 0, st>>>(S->d_soc_u_records,
                                                                                        S->soc_u_nrecords,
                                                                                        S->d_fv_val,
                                                                                        S->soc_nnz,
                                                                                        S->d_wbar_ref,
                                                                                        S->soc_n,
                                                                                        S->d_soc_scale_ref,
                                                                                        S->d_u,
                                                                                        S->m);
                ASSEMBLY_CUDA(cudaPeekAtLastError());
            }
        }
        return true;
    };

#undef ASSEMBLY_CUDA
#undef ASSEMBLY_CUBLAS

    bool assembly_done = false;
    if (S->use_assemble_graph && S->assemble_graph_built)
    {
        /* Replay path. A synchronous launch failure means the graph was not
         * enqueued, so the live fallback below performs the assembly once. */
        cudaError_t replay_rc = cudaGraphLaunch(S->assemble_exec, st);
        if (replay_rc == cudaSuccess)
        {
            assembly_done = true;
        }
        else
        {
            disable_assemble_graph("replay launch", replay_rc);
            (void)run_assembly(false);
            assembly_done = true;
        }
    }

    if (!assembly_done && !S->use_assemble_graph)
    {
        (void)run_assembly(false);
        assembly_done = true;
    }

    if (!assembly_done)
    {
        cudaError_t begin_rc = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
        if (begin_rc != cudaSuccess)
        {
            /* Defensively unwind a stream if a runtime reports Begin failure after
             * changing its capture state. */
            cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(st, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone)
            {
                cudaGraph_t abandoned = nullptr;
                (void)cudaStreamEndCapture(st, &abandoned);
                if (abandoned)
                    (void)cudaGraphDestroy(abandoned);
            }
            disable_assemble_graph("begin capture", begin_rc);
            (void)run_assembly(false);
            assembly_done = true;
        }
        else
        {
            bool body_ok = run_assembly(true);
            cudaError_t body_rc = !body_ok ? cudaErrorUnknown : cudaPeekAtLastError();

            /* Always end an active capture, even when its body failed/invalidated. */
            cudaGraph_t captured = nullptr;
            cudaError_t end_rc = cudaStreamEndCapture(st, &captured);
            if (body_rc != cudaSuccess || end_rc != cudaSuccess || !captured)
            {
                if (captured)
                    (void)cudaGraphDestroy(captured);
                disable_assemble_graph(body_rc != cudaSuccess ? "capture body" : "end capture",
                                       body_rc != cudaSuccess ? body_rc
                                                              : (end_rc != cudaSuccess ? end_rc : cudaErrorUnknown));
                (void)run_assembly(false);
                assembly_done = true;
            }
            else
            {
                S->assemble_graph = captured;
                cudaError_t instantiate_rc =
                    cudaGraphInstantiate(&S->assemble_exec, S->assemble_graph, nullptr, nullptr, 0);
                if (instantiate_rc != cudaSuccess || !S->assemble_exec)
                {
                    disable_assemble_graph("instantiate",
                                           instantiate_rc != cudaSuccess ? instantiate_rc : cudaErrorUnknown);
                    (void)run_assembly(false);
                    assembly_done = true;
                }
                else
                {
                    cudaError_t first_launch_rc = cudaGraphLaunch(S->assemble_exec, st);
                    if (first_launch_rc != cudaSuccess)
                    {
                        disable_assemble_graph("first launch", first_launch_rc);
                        (void)run_assembly(false);
                    }
                    else
                    {
                        S->assemble_graph_built = 1;
                    }
                    assembly_done = true;
                }
            }
        }
    }

    k_capture_diag<<<ceil_div(S->m, 256), 256, 0, st>>>(S->d_Hx, S->d_diagpos, S->m, S->d_unregularized_diag);

    /* With skip_chol the stage backend factors the shifted matrix, and prepares
     * the SOC column and denom_h from its own solution. */
    if (S->skip_chol)
    {
        k_set_diag_shift<<<ceil_div(S->m, 256), 256, 0, st>>>(
            S->d_Hx, S->d_diagpos, S->m, S->d_unregularized_diag, S->min_reg, CHAINSDP_GPU_STAGE_REG_RELATIVE);
        S->applied_reg = S->min_reg;
        S->denom_h = 0.0;
        return 0;
    }

    /* H is positive definite, but close to a solution its smallest pivots drown in
     * the rounding. The shift grows until all of them are positive, as on the CPU,
     * and the next factorization starts from it: the iterates that need a shift
     * also gain from it, since it keeps the steps in y short where H is almost
     * singular. For that it must be the same in all rows: a shift in proportion to
     * the entries makes the pivots positive too, but it leaves the rows with small
     * entries without one. */
    for (double reg = S->min_reg;; reg = fmin(reg * CHAINSDP_SCHUR_REG_GROWTH, CHAINSDP_GPU_FACTOR_REG_MAX))
    {
        k_set_diag_shift<<<ceil_div(S->m, 256), 256, 0, st>>>(
            S->d_Hx, S->d_diagpos, S->m, S->d_unregularized_diag, reg, 0.0);
        S->applied_reg = S->min_reg = reg;
        const int rc = gpu_chol_factor(C);
        S->nfac++;
        if (rc == 0)
            break;
        if (rc < 0 && !C->has_factored)
        {
            size_t free_bytes = 0, total_bytes = 0;
            (void)cudaMemGetInfo(&free_bytes, &total_bytes);
            fprintf(stderr,
                    "[cudss] error: the first factorization failed (cuDSS status %d, %.1f GiB of GPU memory "
                    "free); the matrix is probably too large for the GPU\n",
                    -rc % 1000,
                    (double)free_bytes / (1024.0 * 1024.0 * 1024.0));
            return GPU_SCHUR_FACTOR_UNAVAILABLE;
        }
        if (reg >= CHAINSDP_GPU_FACTOR_REG_MAX)
            return rc;
    }

    if (S->soc_present)
    {
        const int rc = gpu_chol_solve(C, S->d_u, S->d_Hinv_u);
        if (rc != 0)
        {
            if (LOG_V(1))
                fprintf(stderr, "[schur] error: cuDSS solve of H x = u failed (rc %d)\n", rc);
            return GPU_SCHUR_SOC_BASE_SOLVE_FAILED;
        }
    }
    return gpu_schur_prepare_smw_from_base(S);
}

/* ============== gpu_schur_solve ========================================== */

/* Apply SMW correction:  dy = H^{-1} rhs - (u' H^{-1} rhs / denom) * H^{-1} u
 * On-device coef = d_smw_dot / d_denom_h to avoid host sync. */
__global__ void k_smw_correct_dev(double *dy, const double *Hinv_u, const double *d_coef, int n)
{
    double coef = *d_coef;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dy[i] -= coef * Hinv_u[i];
}

__global__ void k_compute_smw_coef(double *out_coef, const double *dot, const double *denom)
{
    if (threadIdx.x == 0)
        out_coef[0] = dot[0] / denom[0];
}

int gpu_schur_solve(gpu_schur_t *S, gpu_chol_t *C, const double *d_rhs, double *d_dy)
{
    const int solve_rc = gpu_chol_solve(C, d_rhs, S->d_w1);
    if (solve_rc != 0)
        return solve_rc;
    if (S->soc_present && S->denom_h != 0.0)
    {
        /* Compute dot + coef on stream — no malloc, no host sync. */
        k_dot<<<1, 1024, 0, g_gpu.stream>>>(S->d_u, S->d_w1, S->m, S->d_smw_dot);
        k_compute_smw_coef<<<1, 1, 0, g_gpu.stream>>>(S->d_smw_coef, S->d_smw_dot, S->d_denom_h);
        CUDA_CHECK(
            cudaMemcpyAsync(d_dy, S->d_w1, (size_t)S->m * sizeof(double), cudaMemcpyDeviceToDevice, g_gpu.stream));
        k_smw_correct_dev<<<ceil_div(S->m, 256), 256, 0, g_gpu.stream>>>(d_dy, S->d_Hinv_u, S->d_smw_coef, S->m);
    }
    else
    {
        CUDA_CHECK(
            cudaMemcpyAsync(d_dy, S->d_w1, (size_t)S->m * sizeof(double), cudaMemcpyDeviceToDevice, g_gpu.stream));
    }
    return 0;
}

/* ============== r = b - H x ==============================================
 * One triangle T of H is stored. The stage backend refines its solutions with the residual, so that one must be the same
 * every time: it reads the other triangle through an index of the columns of T, and every row of H adds its products in
 * a fixed order, with twice the working precision. cuDSS alone, whose H can be too large for the index, takes
 *   H x = T x + T' x - diag x
 * by cuSPARSE, which adds the products of T' in no fixed order. */

__global__ void k_positions(int *positions, int count)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < count)
        positions[p] = p;
}

/* The first of count ascending values that is not below the given one. */
__device__ static inline int first_not_below(const int *values, int count, int value)
{
    int lo = 0, hi = count;
    while (lo < hi)
    {
        const int mid = lo + (hi - lo) / 2;
        if (values[mid] < value)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

__global__ void k_column_start(const int *columns, int count, int m, int *start)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c <= m)
        start[c] = first_not_below(columns, count, c);
}

__global__ void k_column_entry(const int *row_ptr, int m, const int *positions, int count, int2 *entry)
{
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q < count)
        entry[q] = make_int2(first_not_below(row_ptr, m + 1, positions[q] + 1) - 1, positions[q]);
}

/* The index of the columns of an upper triangle: the entries sorted by column, by row within one. */
cudaError_t gpu_schur_index_columns(gpu_schur_t *S)
{
    const int count = S->Hnnz, threads = 256;
    const size_t bytes = (size_t)count * sizeof(int);
    int bits = 1;
    while (bits < 31 && (S->m >> bits) != 0)
        ++bits;
    cub::DoubleBuffer<int> columns(nullptr, nullptr), positions(nullptr, nullptr);
    void *temporary = nullptr;
    size_t temporary_bytes = 0;
    cudaError_t status =
        cub::DeviceRadixSort::SortPairs(nullptr, temporary_bytes, columns, positions, count, 0, bits, g_gpu.stream);
    for (int **buffer :
         {&columns.d_buffers[0], &columns.d_buffers[1], &positions.d_buffers[0], &positions.d_buffers[1]})
        if (status == cudaSuccess)
            status = cudaMalloc(buffer, bytes);
    if (status == cudaSuccess)
        status = cudaMalloc(&temporary, std::max(size_t(1), temporary_bytes));
    if (status == cudaSuccess)
        status = cudaMalloc(&S->d_column_start, ((size_t)S->m + 1) * sizeof(int));
    if (status == cudaSuccess)
        status = cudaMalloc(&S->d_column_entry, (size_t)count * sizeof(int2));
    if (status == cudaSuccess)
        status = cudaMemcpyAsync(columns.Current(), S->d_Hi, bytes, cudaMemcpyDeviceToDevice, g_gpu.stream);
    if (status == cudaSuccess)
    {
        k_positions<<<ceil_div(count, threads), threads, 0, g_gpu.stream>>>(positions.Current(), count);
        status = cudaPeekAtLastError();
    }
    if (status == cudaSuccess)
        status = cub::DeviceRadixSort::SortPairs(
            temporary, temporary_bytes, columns, positions, count, 0, bits, g_gpu.stream);
    if (status == cudaSuccess)
    {
        k_column_start<<<ceil_div(S->m + 1, threads), threads, 0, g_gpu.stream>>>(
            columns.Current(), count, S->m, S->d_column_start);
        k_column_entry<<<ceil_div(count, threads), threads, 0, g_gpu.stream>>>(
            S->d_Hp, S->m, positions.Current(), count, S->d_column_entry);
        status = cudaPeekAtLastError();
    }
    if (status == cudaSuccess)
        status = cudaStreamSynchronize(g_gpu.stream);
    cudaFree(temporary);
    for (int k = 0; k < 2; ++k)
    {
        cudaFree(columns.d_buffers[k]);
        cudaFree(positions.d_buffers[k]);
    }
    return status;
}

struct schur_columns_t
{
    const double *b[2], *x[2];
    double *r[2];
};

/* One warp for a row: its lanes share the entries and then add their sums in a fixed tree. The entries of a column of the
 * upper triangle end with the diagonal one, which its row has already. */
__global__ void k_schur_residual(int m,
                                 int columns,
                                 const int *Hp,
                                 const int *Hi,
                                 const double *Hx,
                                 const int *column_start,
                                 const int2 *column_entry,
                                 schur_columns_t v)
{
    using chainsdp_gpu_linear::accumulate_product_dd;
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= m)
        return;
    double high[2] = {0.0, 0.0}, low[2] = {0.0, 0.0};
    for (int p = Hp[row] + lane; p < Hp[row + 1]; p += 32)
        for (int c = 0; c < columns; ++c)
            accumulate_product_dd(Hx[p], v.x[c][Hi[p]], &high[c], &low[c]);
    for (int q = column_start[row] + lane; q < column_start[row + 1] - 1; q += 32)
    {
        const int2 entry = column_entry[q];
        for (int c = 0; c < columns; ++c)
            accumulate_product_dd(Hx[entry.y], v.x[c][entry.x], &high[c], &low[c]);
    }
    for (int c = 0; c < columns; ++c)
    {
        for (int stride = 16; stride > 0; stride >>= 1)
        {
            const double other_high = __shfl_down_sync(0xffffffffu, high[c], stride);
            const double other_low = __shfl_down_sync(0xffffffffu, low[c], stride);
            if (lane < stride)
            {
                accumulate_product_dd(other_high, 1.0, &high[c], &low[c]);
                accumulate_product_dd(other_low, 1.0, &high[c], &low[c]);
            }
        }
        if (lane == 0)
            v.r[c][row] = chainsdp_gpu_linear::subtract_dd(v.b[c][row], high[c], low[c]);
    }
}

/* d_y -= H d_x by cuSPARSE. */
static void subtract_product(gpu_schur_t *S, const double *d_x, double *d_y)
{
    const double minus_one = -1.0, one = 1.0;
    CUSPARSE_CHECK(cusparseDnVecSetValues(S->H_x_desc, (void *)d_x));
    CUSPARSE_CHECK(cusparseDnVecSetValues(S->H_y_desc, (void *)d_y));
    CUSPARSE_CHECK(cusparseSpMV(g_gpu.cusparse,
                                CUSPARSE_OPERATION_NON_TRANSPOSE,
                                &minus_one,
                                S->H_desc,
                                S->H_x_desc,
                                &one,
                                S->H_y_desc,
                                CUDA_R_64F,
                                CUSPARSE_SPMV_CSR_ALG2,
                                S->d_spmv_buf_h));
    CUSPARSE_CHECK(cusparseSpMV(g_gpu.cusparse,
                                CUSPARSE_OPERATION_TRANSPOSE,
                                &minus_one,
                                S->H_transpose_desc,
                                S->H_x_desc,
                                &one,
                                S->H_y_desc,
                                CUDA_R_64F,
                                CUSPARSE_SPMV_CSR_ALG2,
                                S->d_spmv_buf_ht));
    /* The diagonal was in both. */
    k_add_diag_product<<<ceil_div(S->m, 256), 256, 0, g_gpu.stream>>>(S->d_Hx, S->d_diagpos, d_x, d_y, S->m);
}

/* d_r = d_b - H d_x for one or two columns. */
static void
schur_residual(gpu_schur_t *S, int columns, const double *const *d_b, const double *const *d_x, double *const *d_r)
{
    if (S->d_column_start)
    {
        schur_columns_t v = {};
        for (int c = 0; c < columns; ++c)
        {
            v.b[c] = d_b[c];
            v.x[c] = d_x[c];
            v.r[c] = d_r[c];
        }
        constexpr int rows = 8; /* of a block of 256 threads */
        k_schur_residual<<<ceil_div(S->m, rows), 32 * rows, 0, g_gpu.stream>>>(
            S->m, columns, S->d_Hp, S->d_Hi, S->d_Hx, S->d_column_start, S->d_column_entry, v);
        CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    for (int c = 0; c < columns; ++c)
    {
        CUDA_CHECK(
            cudaMemcpyAsync(d_r[c], d_b[c], (size_t)S->m * sizeof(double), cudaMemcpyDeviceToDevice, g_gpu.stream));
        subtract_product(S, d_x[c], d_r[c]);
    }
}

int gpu_schur_prepare_smw_from_base(gpu_schur_t *S)
{
    if (!S)
        return GPU_SCHUR_INVALID_STATE;
    if (!S->soc_present)
    {
        S->denom_h = 0.0;
        return 0;
    }
    if (!S->d_u || !S->d_Hinv_u || !S->d_smw_dot || !S->d_denom_h || !S->h_smw_dot)
    {
        return GPU_SCHUR_INVALID_SMW_STATE;
    }

    k_dot<<<1, 1024, 0, g_gpu.stream>>>(S->d_u, S->d_Hinv_u, S->m, S->d_smw_dot);
    k_set_denom_h<<<1, 1, 0, g_gpu.stream>>>(S->d_denom_h, S->d_smw_dot);
    CUDA_CHECK(cudaMemcpyAsync(S->h_smw_dot, S->d_smw_dot, sizeof(double), cudaMemcpyDeviceToHost, g_gpu.stream));
    CUDA_CHECK(cudaStreamSynchronize(g_gpu.stream));
    S->denom_h = 1.0 + *S->h_smw_dot;
    return (S->denom_h > 0.0 && isfinite(S->denom_h)) ? GPU_SCHUR_OK : GPU_SCHUR_SMW_NONFINITE;
}

void gpu_schur_apply_smw_inplace(gpu_schur_t *S, double *d_solution)
{
    if (!S || !d_solution || !(S->soc_present && S->denom_h != 0.0))
    {
        return;
    }
    k_dot<<<1, 1024, 0, g_gpu.stream>>>(S->d_u, d_solution, S->m, S->d_smw_dot);
    k_compute_smw_coef<<<1, 1, 0, g_gpu.stream>>>(S->d_smw_coef, S->d_smw_dot, S->d_denom_h);
    k_smw_correct_dev<<<ceil_div(S->m, 256), 256, 0, g_gpu.stream>>>(d_solution, S->d_Hinv_u, S->d_smw_coef, S->m);
}

static int gpu_schur_check_solution_impl(gpu_schur_t *S,
                                         const double *d_rhs,
                                         const double *d_solution,
                                         double tolerance,
                                         double *out_relative_residual,
                                         bool include_soc)
{
    if (out_relative_residual)
        *out_relative_residual = INFINITY;
    if (!S || !d_rhs || !d_solution || !S->d_ir_r)
        return GPU_SCHUR_RHS_NORM_NONFINITE;
    if (!(tolerance > 0.0) || !isfinite(tolerance))
        tolerance = CHAINSDP_GPU_SCHUR_DEFAULT_TOL;

    schur_residual(S, 1, &d_rhs, &d_solution, &S->d_ir_r);
    if (include_soc && S->soc_present)
    {
        double u_dot_solution = 0.0;
        CUBLAS_CHECK(cublasDdot(g_gpu.cublas, S->m, S->d_u, 1, d_solution, 1, &u_dot_solution));
        if (!isfinite(u_dot_solution))
            return GPU_SCHUR_SMW_DOT_NONFINITE;
        const double negative_dot = -u_dot_solution;
        CUBLAS_CHECK(cublasDaxpy(g_gpu.cublas, S->m, &negative_dot, S->d_u, 1, S->d_ir_r, 1));
    }

    double rhs_norm = 0.0;
    double residual_norm = 0.0;
    CUBLAS_CHECK(cublasDnrm2(g_gpu.cublas, S->m, d_rhs, 1, &rhs_norm));
    CUBLAS_CHECK(cublasDnrm2(g_gpu.cublas, S->m, S->d_ir_r, 1, &residual_norm));
    if (!isfinite(rhs_norm) || !isfinite(residual_norm))
        return GPU_SCHUR_RESIDUAL_NORM_NONFINITE;
    const double relative_residual = rhs_norm < 1e-300 ? residual_norm : residual_norm / rhs_norm;
    if (out_relative_residual)
        *out_relative_residual = relative_residual;
    return relative_residual <= tolerance ? GPU_SCHUR_OK : GPU_SCHUR_IR_BUDGET_EXHAUSTED;
}

int gpu_schur_check_base_solution(
    gpu_schur_t *S, const double *d_rhs, const double *d_solution, double tolerance, double *out_relative_residual)
{
    return gpu_schur_check_solution_impl(S, d_rhs, d_solution, tolerance, out_relative_residual, false);
}

int gpu_schur_check_solution(
    gpu_schur_t *S, const double *d_rhs, const double *d_solution, double tolerance, double *out_relative_residual)
{
    return gpu_schur_check_solution_impl(S, d_rhs, d_solution, tolerance, out_relative_residual, true);
}

int gpu_schur_prepare_pair_check(gpu_schur_t *S)
{
    if (!S || S->m <= 0)
        return GPU_SCHUR_INVALID_STATE;
    if (S->d_ir_pair_r && S->d_ir_pair_metrics && S->h_ir_pair_metrics)
        return GPU_SCHUR_OK;
    cudaFree(S->d_ir_pair_r);
    cudaFree(S->d_ir_pair_metrics);
    if (S->h_ir_pair_metrics)
        cudaFreeHost(S->h_ir_pair_metrics);
    S->d_ir_pair_r = nullptr;
    S->d_ir_pair_metrics = nullptr;
    S->h_ir_pair_metrics = nullptr;
    cudaError_t status = cudaMalloc(&S->d_ir_pair_r, (size_t)S->m * 2 * sizeof(double));
    if (status == cudaSuccess)
        status = cudaMalloc(&S->d_ir_pair_metrics, 6 * sizeof(double));
    if (status == cudaSuccess)
        status = cudaMallocHost(&S->h_ir_pair_metrics, 6 * sizeof(double));
    if (status == cudaSuccess)
        return GPU_SCHUR_OK;
    cudaFree(S->d_ir_pair_r);
    cudaFree(S->d_ir_pair_metrics);
    if (S->h_ir_pair_metrics)
        cudaFreeHost(S->h_ir_pair_metrics);
    S->d_ir_pair_r = nullptr;
    S->d_ir_pair_metrics = nullptr;
    S->h_ir_pair_metrics = nullptr;
    (void)cudaGetLastError();
    return GPU_SCHUR_INVALID_STATE;
}

int gpu_schur_check_solution_pair(gpu_schur_t *S,
                                  const double *d_rhs0,
                                  const double *d_solution0,
                                  const double *d_rhs1,
                                  const double *d_solution1,
                                  double tolerance,
                                  double *out_relative_residual0,
                                  double *out_relative_residual1)
{
    if (out_relative_residual0)
        *out_relative_residual0 = INFINITY;
    if (out_relative_residual1)
        *out_relative_residual1 = INFINITY;
    if (!S || !d_rhs0 || !d_solution0 || !d_rhs1 || !d_solution1)
        return GPU_SCHUR_RHS_NORM_NONFINITE;
    if (!(tolerance > 0.0) || !isfinite(tolerance))
        tolerance = CHAINSDP_GPU_SCHUR_DEFAULT_TOL;
    /* The stage backend allocates the pair scratch with an SOC only; without it
     * the two columns are checked one after the other. */
    if (!S->d_ir_pair_r || !S->d_ir_pair_metrics || !S->h_ir_pair_metrics)
    {
        const int status0 = gpu_schur_check_solution(S, d_rhs0, d_solution0, tolerance, out_relative_residual0);
        const int status1 = gpu_schur_check_solution(S, d_rhs1, d_solution1, tolerance, out_relative_residual1);
        return status0 == 0 && status1 == 0 ? GPU_SCHUR_OK : (status0 != 0 ? status0 : status1);
    }

    double *const d_residual0 = S->d_ir_pair_r, *const d_residual1 = S->d_ir_pair_r + S->m;
    const double *const d_b[] = {d_rhs0, d_rhs1}, *const d_x[] = {d_solution0, d_solution1};
    double *const d_r[] = {d_residual0, d_residual1};
    schur_residual(S, 2, d_b, d_x, d_r);
    cublasPointerMode_t saved_pointer_mode = CUBLAS_POINTER_MODE_HOST;
    CUBLAS_CHECK(cublasGetPointerMode(g_gpu.cublas, &saved_pointer_mode));
    CUBLAS_CHECK(cublasSetPointerMode(g_gpu.cublas, CUBLAS_POINTER_MODE_DEVICE));
    if (S->soc_present)
    {
        CUBLAS_CHECK(cublasDdot(g_gpu.cublas, S->m, S->d_u, 1, d_solution0, 1, S->d_ir_pair_metrics));
        CUBLAS_CHECK(cublasDdot(g_gpu.cublas, S->m, S->d_u, 1, d_solution1, 1, S->d_ir_pair_metrics + 1));
        k_subtract_soc_pair<<<ceil_div(S->m, 256), 256, 0, g_gpu.stream>>>(
            S->m, S->d_u, S->d_ir_pair_metrics, d_residual0, d_residual1);
    }
    CUBLAS_CHECK(cublasDnrm2(g_gpu.cublas, S->m, d_rhs0, 1, S->d_ir_pair_metrics + 2));
    CUBLAS_CHECK(cublasDnrm2(g_gpu.cublas, S->m, d_residual0, 1, S->d_ir_pair_metrics + 3));
    CUBLAS_CHECK(cublasDnrm2(g_gpu.cublas, S->m, d_rhs1, 1, S->d_ir_pair_metrics + 4));
    CUBLAS_CHECK(cublasDnrm2(g_gpu.cublas, S->m, d_residual1, 1, S->d_ir_pair_metrics + 5));
    CUBLAS_CHECK(cublasSetPointerMode(g_gpu.cublas, saved_pointer_mode));
    CUDA_CHECK(cudaMemcpyAsync(
        S->h_ir_pair_metrics, S->d_ir_pair_metrics, 6 * sizeof(double), cudaMemcpyDeviceToHost, g_gpu.stream));
    CUDA_CHECK(cudaStreamSynchronize(g_gpu.stream));

    const double rhs_norm0 = S->h_ir_pair_metrics[2];
    const double residual_norm0 = S->h_ir_pair_metrics[3];
    const double rhs_norm1 = S->h_ir_pair_metrics[4];
    const double residual_norm1 = S->h_ir_pair_metrics[5];
    if (!isfinite(rhs_norm0) || !isfinite(residual_norm0) || !isfinite(rhs_norm1) || !isfinite(residual_norm1))
        return GPU_SCHUR_RESIDUAL_NORM_NONFINITE;
    const double relative0 = rhs_norm0 < 1e-300 ? residual_norm0 : residual_norm0 / rhs_norm0;
    const double relative1 = rhs_norm1 < 1e-300 ? residual_norm1 : residual_norm1 / rhs_norm1;
    if (out_relative_residual0)
        *out_relative_residual0 = relative0;
    if (out_relative_residual1)
        *out_relative_residual1 = relative1;
    return relative0 <= tolerance && relative1 <= tolerance ? GPU_SCHUR_OK : GPU_SCHUR_IR_BUDGET_EXHAUSTED;
}

void gpu_schur_free(gpu_schur_t *S)
{
    gpu_schur_free_on_stream(S, g_gpu.stream);
}

void gpu_schur_free_on_stream(gpu_schur_t *S, cudaStream_t cleanup_stream)
{
    if (!S)
        return;
    cudaStreamSynchronize(cleanup_stream);
    if (S->assemble_exec)
        cudaGraphExecDestroy(S->assemble_exec);
    if (S->assemble_graph)
        cudaGraphDestroy(S->assemble_graph);
    if (S->H_desc)
        cusparseDestroySpMat(S->H_desc);
    if (S->H_transpose_desc)
        cusparseDestroySpMat(S->H_transpose_desc);
    if (S->H_x_desc)
        cusparseDestroyDnVec(S->H_x_desc);
    if (S->H_y_desc)
        cusparseDestroyDnVec(S->H_y_desc);
    cudaFree(S->d_spmv_buf_h);
    cudaFree(S->d_spmv_buf_ht);
    cudaFree(S->d_column_start);
    cudaFree(S->d_column_entry);
    cudaFree(S->d_Hp);
    cudaFree(S->d_Hi);
    cudaFree(S->d_Hx);
    cudaFree(S->d_diagpos);
    cudaFree(S->d_unregularized_diag);
    cudaFree(S->d_w1);
    cudaFree(S->d_ir_r);
    cudaFree(S->d_ir_delta);
    cudaFree(S->d_ir_pair_r);
    cudaFree(S->d_ir_pair_metrics);
    if (S->h_ir_pair_metrics)
        cudaFreeHost(S->h_ir_pair_metrics);
    if (S->soc_present)
    {
        cudaFree(S->d_fv_val);
        cudaFree(S->d_u);
        cudaFree(S->d_Hinv_u);
        cudaFree(S->d_smw_dot);
        cudaFree(S->d_smw_coef);
        cudaFree(S->d_denom_h);
        cudaFreeHost(S->h_smw_dot);
        cudaFree(S->d_soc_diag_records);
        cudaFree(S->d_soc_u_records);
    }
    for (int gi = 0; S->groups && gi < S->ngroups; gi++)
    {
        gpu_schur_group_t *Sg = &S->groups[gi];
        cudaFree(Sg->d_acone_con);
        cudaFree(Sg->d_acone_rowptr);
        cudaFree(Sg->d_acone_i);
        cudaFree(Sg->d_acone_j);
        cudaFree(Sg->d_acone_val_scaled);
        cudaFree(Sg->d_rowptr_off);
        cudaFree(Sg->d_nnz_off);
        cudaFree(Sg->d_scatter_idx);
        cudaFree(Sg->d_acone_off);
        cudaFree(Sg->d_con_off);
        cudaFree(Sg->d_scatter_off);
        cudaFree(Sg->d_c_k);
        cudaFree(Sg->d_W_ptrs);
        cudaFree(Sg->d_ordered_scatter_targets);
        cudaFree(Sg->d_ordered_scatter_items);
        cudaFree(Sg->d_scratch_in_ptrs);
        cudaFree(Sg->d_scratch_mid_ptrs);
        cudaFree(Sg->d_scratch_mid_right_ptrs);
        cudaFree(Sg->d_item_cones);
        free(Sg->h_chunk_start);
        free(Sg->h_chunk_size);
        free(Sg->h_chunk_pair);
        free(Sg->h_chunk_seg_off);
        free(Sg->h_seg_cone);
        free(Sg->h_seg_b_start);
        free(Sg->h_seg_chunk);
        free(Sg->h_seg_slot);
        free(Sg->h_c_k);
        free(Sg->h_acone_off);
        free(Sg->h_con_off);
        free(Sg->h_scatter_off);
        free(Sg->h_rowptr_off);
        free(Sg->h_nnz_off);
    }
    free(S->groups);
    if (S->d_scratch_in)
        cudaFree(S->d_scratch_in);
    if (S->d_scratch_mid)
        cudaFree(S->d_scratch_mid);
    free(S);
}
