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

/* The cone algebra of the PSD blocks of small order. The batched libraries take a launch for every factorization, product
 * and eigendecomposition of every group; with thousands of blocks of order 1 to 4 those launches were most of the work.
 * Here an operation is one kernel for the blocks of all orders up to 4, where a thread takes a block and keeps its
 * matrices in registers and local memory, and one for the larger ones, where each of n lanes of a warp takes a row and a
 * column of a block and the matrices are in shared memory. The code of both is the same.
 *
 * Matrices are column-major, with n columns of length n. */

#pragma once

#include "ipm_gpu_block_math.cuh"
#include "ipm_gpu_internal.cuh"
#include "parameters.h"

#include <algorithm>
#include <vector>

namespace chainsdp_cone
{

constexpr int kAloneOrder = 4; /* a thread works alone on blocks up to this order */

/* ---- The operations ---- */

/* The groups of small blocks as the kernels see them. */
struct group_t
{
    int n, cones;
    const int *offset; /* [cones], of the vectors in the stacked ones */
    double *W, *G, *H; /* [cones * n * n], see scale_t */
    double *lambda;    /* [cones * n] */
};

/* The scaling of one block, and the place of its vectors. */
struct block_t
{
    int at;
    double *W, *G, *H, *lambda;
};

/* An operation works on one block with `memory`, that many doubles; false when the block is not in the interior of the
 * cone or a result is not finite. */

/* The NT scaling of a pair. With X = L L', S = R R' and R' L = U D V', the columns of G = L V D^-1/2 and
 * H = R U D^-1/2 = G^-T give W = G G' and W^-1 = H H', for which W S W = X; the scaling point is
 * lambda = G' S G = H' X H = D. No product of X and S is formed, and nothing is inverted, so blocks with eigenvalues far
 * apart keep their accuracy. */
struct scale_t
{
    const double *x, *s;
    static __host__ __device__ constexpr int memory(int n)
    {
        return 3 * n * n + 3 * n + 1;
    }

    template <int ORDER>
    __device__ __forceinline__ bool
    operator()(const team_t<ORDER> &me, const block_t &b, double *memory, double *) const
    {
        const int n = me.n;
        double *L = memory, *R = L + n * n, *M = R + n * n;
        me.unpack(x + b.at, L);
        me.unpack(s + b.at, R);
        bool valid = me.cholesky(L);
        valid = me.cholesky(R) && valid;
        /* M = R' L, and L without the rest above its diagonal. */
        for (int j = me.first(0); j < n; j = me.next(j))
            for (int i = 0; i < n; ++i)
            {
                double sum = 0.0;
                for (int k = i > j ? i : j; k < n; ++k)
                    sum += R[k + i * n] * L[k + j * n];
                M[i + j * n] = sum;
            }
        me.meet();
        for (int j = me.first(0); j < n; j = me.next(j))
            for (int i = 0; i < j; ++i)
                L[i + j * n] = 0.0;
        me.meet();
        valid = me.orthogonalize(M, L, M + n * n) && valid;
        for (int j = me.first(0); j < n; j = me.next(j))
        {
            double square = 0.0;
            for (int i = 0; i < n; ++i)
                square += M[i + j * n] * M[i + j * n];
            const double value = sqrt(square), root = sqrt(value);
            valid = valid && value > 0.0 && isfinite(value);
            b.lambda[j] = value;
            for (int i = 0; i < n; ++i)
            {
                double sum = 0.0;
                for (int k = 0; k <= i; ++k)
                    sum += R[i + k * n] * M[k + j * n];
                L[i + j * n] /= root;
                b.G[i + j * n] = L[i + j * n];
                b.H[i + j * n] = sum / value / root;
                valid = valid && isfinite(b.G[i + j * n]) && isfinite(b.H[i + j * n]);
            }
        }
        me.meet();
        for (int j = me.first(0); j < n; j = me.next(j))
            for (int i = j; i < n; ++i)
            {
                double sum = 0.0;
                for (int k = 0; k < n; ++k)
                    sum += L[i + k * n] * L[j + k * n];
                b.W[i + j * n] = b.W[j + i * n] = sum;
                valid = valid && isfinite(sum);
            }
        return valid;
    }
};

/* out = W V W. */
struct apply_t
{
    const double *v;
    double *out;
    static __host__ __device__ constexpr int memory(int n)
    {
        return 2 * n * n;
    }

    template <int ORDER>
    __device__ __forceinline__ bool
    operator()(const team_t<ORDER> &me, const block_t &b, double *memory, double *) const
    {
        double *V = memory, *WV = V + me.n * me.n;
        me.unpack(v + b.at, V);
        me.multiply(b.W, V, WV);
        me.pack_product(WV, b.W, out + b.at);
        return true;
    }
};

/* The second-order term of the corrector: out = G Z G', where Z solves lambda o Z = P o Q for the scaled directions
 * P = H' DX H and Q = G' DS G; with the diagonal lambda, Z_ij = (P Q + Q P)_ij / (lambda_i + lambda_j). */
struct second_order_t
{
    const double *dx, *ds;
    double *out;
    static __host__ __device__ constexpr int memory(int n)
    {
        return 3 * n * n;
    }

    template <int ORDER>
    __device__ __forceinline__ bool
    operator()(const team_t<ORDER> &me, const block_t &b, double *memory, double *) const
    {
        const int n = me.n;
        double *A = memory, *P = A + n * n, *T = P + n * n;
        me.unpack(dx + b.at, A);
        me.multiply(A, b.H, T);
        me.multiply_symmetric(b.H, T, P);
        me.unpack(ds + b.at, A);
        me.multiply(A, b.G, T);
        me.multiply_symmetric(b.G, T, A);
        for (int j = me.first(0); j < n; j = me.next(j))
            for (int i = j; i < n; ++i)
            {
                double sum = 0.0;
                for (int k = 0; k < n; ++k)
                    sum += P[i + k * n] * A[k + j * n] + A[i + k * n] * P[k + j * n];
                T[i + j * n] = T[j + i * n] = sum / (b.lambda[i] + b.lambda[j]);
            }
        me.meet();
        me.multiply(b.G, T, A);
        return me.pack_product(A, b.G, out + b.at);
    }
};

/* out = V^-1. */
struct inverse_t
{
    const double *v;
    double *out;
    static __host__ __device__ constexpr int memory(int n)
    {
        return 2 * n * n;
    }

    template <int ORDER>
    __device__ __forceinline__ bool
    operator()(const team_t<ORDER> &me, const block_t &b, double *memory, double *) const
    {
        const int n = me.n;
        double *L = memory, *Z = L + n * n;
        me.unpack(v + b.at, L);
        bool valid = me.cholesky(L);
        /* A column of L^-1, then of L^-T L^-1. */
        for (int j = me.first(0); j < n; j = me.next(j))
        {
            double *z = Z + j * n, *column = out + b.at + me.diagonal(j) - j;
            for (int i = j; i < n; ++i)
            {
                double sum = i == j ? 1.0 : 0.0;
                for (int k = j; k < i; ++k)
                    sum -= L[i + k * n] * z[k];
                z[i] = sum / L[i + i * n];
            }
            for (int i = n - 1; i >= j; --i)
            {
                double sum = z[i];
                for (int k = i + 1; k < n; ++k)
                    sum -= L[k + i * n] * z[k];
                z[i] = sum / L[i + i * n];
                column[i] = i == j ? z[i] : CHAINSDP_SQRT2 * z[i];
                valid = valid && isfinite(column[i]);
            }
        }
        return valid;
    }
};

/* The largest a with X + a D positive semidefinite, where X = L L': the step of L^-1 D L^-T. */
struct max_step_t
{
    const double *x, *dx;
    static __host__ __device__ constexpr int memory(int n)
    {
        return 2 * n * n + 3 * n;
    }

    template <int ORDER>
    __device__ __forceinline__ bool
    operator()(const team_t<ORDER> &me, const block_t &b, double *memory, double *step) const
    {
        const int n = me.n;
        double *L = memory, *T = L + n * n;
        me.unpack(x + b.at, L);
        me.unpack(dx + b.at, T);
        const bool valid = me.cholesky(L);
        for (int j = me.first(0); j < n; j = me.next(j))
            for (int i = 0; i < n; ++i)
            {
                double sum = T[i + j * n];
                for (int k = 0; k < i; ++k)
                    sum -= L[i + k * n] * T[k + j * n];
                T[i + j * n] = sum / L[i + i * n];
            }
        me.meet();
        for (int i = me.first(0); i < n; i = me.next(i))
            for (int j = 0; j <= i; ++j)
            {
                double sum = T[i + j * n];
                for (int k = 0; k < j; ++k)
                    sum -= T[i + k * n] * L[j + k * n];
                T[i + j * n] = sum / L[j + j * n];
            }
        me.meet();
        for (int i = me.first(0); i < n; i = me.next(i))
            for (int j = 0; j < i; ++j)
                T[j + i * n] = T[i + j * n];
        me.meet();
        *step = step_length(me.smallest_eigenvalue(T, T + n * n));
        return valid;
    }
};

/* ---- The kernels ---- */

/* The blocks of a warp: from `first` of a group on, one for each lane or kWarp / n. */
struct task_t
{
    int group, first;
};

struct tasks_t
{
    const task_t *task;
    const group_t *group;
    int count;
};

__device__ __forceinline__ block_t block_of(const group_t &g, int cone)
{
    const size_t matrix = (size_t)cone * g.n * g.n;
    return {g.offset[cone], g.W + matrix, g.G + matrix, g.H + matrix, g.lambda + (size_t)cone * g.n};
}

template <int ORDER, typename Operation>
__device__ __forceinline__ bool work_alone(const Operation &operation, const block_t &b, double *step)
{
    double memory[Operation::memory(ORDER)];
    return operation(team_t<ORDER>{ORDER, 0, 0}, b, memory, step);
}

/* Lowers *lowest to the smallest step in the warp. The bits of doubles that are not negative compare like the doubles. */
__device__ __forceinline__ void lower(double step, double *lowest)
{
    for (int distance = kWarp / 2; distance > 0; distance /= 2)
        step = fmin(step, __shfl_xor_sync(kAllLanes, step, distance));
    if (threadIdx.x % kWarp == 0)
        atomicMin((unsigned long long *)lowest, (unsigned long long)__double_as_longlong(step));
}

template <typename Operation> __global__ void k_alone(tasks_t tasks, Operation operation, double *lowest, int *invalid)
{
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / kWarp;
    if (warp >= tasks.count)
        return;
    const task_t task = tasks.task[warp];
    const group_t g = tasks.group[task.group];
    const int cone = task.first + threadIdx.x % kWarp;
    double step = 1e30;
    bool valid = true;
    if (cone < g.cones)
    {
        const block_t b = block_of(g, cone);
        switch (g.n)
        {
            case 1:
                valid = work_alone<1>(operation, b, &step);
                break;
            case 2:
                valid = work_alone<2>(operation, b, &step);
                break;
            case 3:
                valid = work_alone<3>(operation, b, &step);
                break;
            case 4:
                valid = work_alone<4>(operation, b, &step);
                break;
        }
    }
    if (lowest)
        lower(step, lowest);
    if (!valid)
        atomicExch(invalid, 1);
}

template <typename Operation> __global__ void k_warp(tasks_t tasks, Operation operation, double *lowest, int *invalid)
{
    extern __shared__ double shared_memory[];
    const task_t task = tasks.task[blockIdx.x];
    const group_t g = tasks.group[task.group];
    const int blocks = min(kWarp / g.n, g.cones - task.first), lane = threadIdx.x;
    const int slot = lane < blocks * g.n ? lane / g.n : 0;
    const team_t<kLanes> me = {g.n, lane < blocks * g.n ? lane % g.n : kWarp, slot * g.n};
    double step = 1e30;
    const bool valid =
        operation(me, block_of(g, task.first + slot), shared_memory + (size_t)slot * Operation::memory(g.n), &step);
    if (lowest)
        lower(step, lowest);
    if (!valid)
        atomicExch(invalid, 1);
}

} // namespace chainsdp_cone

/* The work of the small groups by warps: first the tasks of blocks that a thread takes, then the others, each from the
 * largest order down. */
struct gpu_small_blocks_s
{
    chainsdp_cone::task_t *d_tasks;
    chainsdp_cone::group_t *d_groups;
    int alone, warps;        /* tasks of the two kinds */
    std::vector<int> orders; /* of the blocks in the second kind */
};

namespace chainsdp_cone
{

inline gpu_small_blocks_s *create(const gpu_psd_group_t *groups, int count)
{
    static_assert(CHAINSDP_GPU_SMALL_CONE_MAX_ORDER <= kWarp, "a lane has one column at most");
    auto *small = new gpu_small_blocks_s{};
    std::vector<task_t> tasks;
    std::vector<group_t> records;
    for (int i = 0; i < count; i++)
        records.push_back({groups[i].n,
                           groups[i].ncones,
                           groups[i].d_offset_x,
                           groups[i].d_W,
                           groups[i].d_G,
                           groups[i].d_H,
                           groups[i].d_lambda});
    for (bool alone : {true, false})
        for (int n = CHAINSDP_GPU_SMALL_CONE_MAX_ORDER; n > 0; n--)
            for (int i = 0; i < count; i++)
            {
                if (groups[i].n != n || (n <= kAloneOrder) != alone)
                    continue;
                for (int first = 0; first < groups[i].ncones; first += alone ? kWarp : kWarp / n)
                    tasks.push_back({i, first});
                if (!alone)
                    small->orders.push_back(n);
                (alone ? small->alone : small->warps) = (int)tasks.size() - (alone ? 0 : small->alone);
            }
    CUDA_CHECK(cudaMalloc(&small->d_tasks, (tasks.size() + 1) * sizeof(task_t)));
    CUDA_CHECK(cudaMalloc(&small->d_groups, (records.size() + 1) * sizeof(group_t)));
    CUDA_CHECK(cudaMemcpy(small->d_tasks, tasks.data(), tasks.size() * sizeof(task_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(small->d_groups, records.data(), records.size() * sizeof(group_t), cudaMemcpyHostToDevice));
    return small;
}

inline void destroy(gpu_small_blocks_s *small)
{
    if (!small)
        return;
    cudaFree(small->d_tasks);
    cudaFree(small->d_groups);
    delete small;
}

/* Enqueues an operation on all small blocks. It sets *invalid when it fails on one; a step length lowers *lowest. */
template <typename Operation>
void launch(const gpu_small_blocks_s *small, const Operation &operation, double *lowest, int *invalid)
{
    constexpr int warps = 8;
    if (small->alone > 0)
        k_alone<Operation><<<ceil_div(small->alone, warps), warps * kWarp, 0, g_gpu.stream>>>(
            {small->d_tasks, small->d_groups, small->alone}, operation, lowest, invalid);
    size_t doubles = 0; /* of shared memory */
    for (int n : small->orders)
        doubles = std::max(doubles, (size_t)(kWarp / n) * Operation::memory(n));
    if (small->warps > 0)
        k_warp<Operation><<<small->warps, kWarp, doubles * sizeof(double), g_gpu.stream>>>(
            {small->d_tasks + small->alone, small->d_groups, small->warps}, operation, lowest, invalid);
}

} // namespace chainsdp_cone
