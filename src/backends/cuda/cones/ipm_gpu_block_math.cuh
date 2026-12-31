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

/* Dense linear algebra on one PSD block, by a thread or by a team of them. Matrices are column-major, with n columns of
 * length n. */

#pragma once

#include "parameters.h"

#include <cfloat>
#include <cmath>
#include <cuda_runtime.h>

namespace chainsdp_cone
{

constexpr int kWarp = 32;
constexpr unsigned kAllLanes = 0xffffffffu;
constexpr int kLanes = 0;        /* the team is n lanes of a warp */
constexpr int kThreadBlock = -1; /* the team is a thread block */

/* The pair k of m / 2 disjoint pairs in a round; after m - 1 rounds each two of m columns (m even) have met. */
__device__ __forceinline__ void pair_of(int m, int round, int k, int *p, int *q)
{
    const int others = m - 1;
    *p = k == 0 ? others : round + k < others ? round + k : round + k - others;
    *q = round >= k ? round - k : round - k + others;
}

__device__ __forceinline__ void rotate(double c, double s, double *x, double *y)
{
    const double a = *x, b = *y;
    *x = c * a - s * b;
    *y = s * a + c * b;
}

/* A member of the team that works on a block of order n: a thread alone (ORDER = n), n lanes of a warp (kLanes) or the
 * threads of a thread block (kThreadBlock). It has the rows and columns first(0), next(first(0)), ...: all of them, the
 * one of its lane, or every size-th. All lanes of a warp take the same steps, even when their blocks differ, so nobody
 * leaves early; a lane without a block looks at the first one and has no row. */
template <int ORDER> struct team_t
{
    static constexpr bool alone = ORDER > 0, lanes = ORDER == kLanes;
    int n;
    int lane;  /* kWarp for a lane without a block */
    int start; /* the lane in the warp that has row 0 */

    __device__ __forceinline__ int size() const
    {
        return alone ? 1 : lanes ? n : blockDim.x;
    }
    __device__ __forceinline__ int first(int from) const
    {
        if (alone)
            return from;
        if (lanes)
            return lane >= from ? lane : n;
        const int turn = (from - lane + size() - 1) / size(); /* zero for the lanes from `from` on */
        return lane + (from > lane ? turn : 0) * size();
    }
    __device__ __forceinline__ int next(int i) const
    {
        return i + size();
    }

    /* After it, everybody sees what the others wrote. */
    __device__ __forceinline__ void meet() const
    {
        if (lanes)
            __syncwarp();
        else if (!alone)
            __syncthreads();
    }
    /* Whether it holds for anybody in the warp or the thread block. */
    __device__ __forceinline__ bool any(bool here) const
    {
        return alone ? here : lanes ? __any_sync(kAllLanes, here) != 0 : __syncthreads_or(here) != 0;
    }
    /* How many of the first members it holds for, up to the first where it does not. */
    __device__ __forceinline__ int leading(bool here) const
    {
        if (alone)
            return here;
        if (!lanes)
            return __syncthreads_count(here); /* it holds for the first ones only */
        return __ffsll((__ballot_sync(kAllLanes, !here) >> start) | (1ull << n)) - 1;
    }

    /* The place of the entry (j, j) in the vector of a symmetric matrix, its lower triangle by columns. */
    __device__ __forceinline__ int diagonal(int j) const
    {
        return j * n - (j * (j - 1)) / 2;
    }

    __device__ __forceinline__ void unpack(const double *v, double *M) const
    {
        for (int j = first(0); j < n; j = next(j))
        {
            const double *column = v + diagonal(j) - j;
            M[j + j * n] = column[j];
            for (int i = j + 1; i < n; ++i)
                M[i + j * n] = M[j + i * n] = column[i] * CHAINSDP_INV_SQRT2;
        }
        meet();
    }

    /* v = A B', of which only the lower triangle is needed. */
    __device__ __forceinline__ bool pack_product(const double *A, const double *B, double *v) const
    {
        bool finite = true;
        for (int j = first(0); j < n; j = next(j))
        {
            double *column = v + diagonal(j) - j;
            for (int i = j; i < n; ++i)
            {
                double sum = 0.0;
                for (int k = 0; k < n; ++k)
                    sum += A[i + k * n] * B[j + k * n];
                column[i] = i == j ? sum : CHAINSDP_SQRT2 * sum;
                finite = finite && isfinite(column[i]);
            }
        }
        return finite;
    }

    /* C = A B. */
    __device__ __forceinline__ void multiply(const double *A, const double *B, double *C) const
    {
        for (int j = first(0); j < n; j = next(j))
            for (int i = 0; i < n; ++i)
            {
                double sum = 0.0;
                for (int k = 0; k < n; ++k)
                    sum += A[i + k * n] * B[k + j * n];
                C[i + j * n] = sum;
            }
        meet();
    }

    /* C = A' B, which is symmetric. */
    __device__ __forceinline__ void multiply_symmetric(const double *A, const double *B, double *C) const
    {
        for (int j = first(0); j < n; j = next(j))
            for (int i = j; i < n; ++i)
            {
                double sum = 0.0;
                for (int k = 0; k < n; ++k)
                    sum += A[k + i * n] * B[k + j * n];
                C[i + j * n] = C[j + i * n] = sum;
            }
        meet();
    }

    /* The Cholesky factor in the lower triangle; the upper one keeps what it had. False when a pivot is not positive. */
    __device__ __forceinline__ bool cholesky(double *A) const
    {
        bool valid = true;
        for (int j = 0; j < n; ++j)
        {
            for (int i = first(j); i < n; i = next(i))
            {
                double sum = A[i + j * n];
                for (int k = 0; k < j; ++k)
                    sum -= A[i + k * n] * A[j + k * n];
                A[i + j * n] = i == j ? sqrt(sum) : sum;
            }
            meet();
            const double root = A[j + j * n];
            valid = valid && root > 0.0 && isfinite(root);
            for (int i = first(j + 1); i < n; i = next(i))
                A[i + j * n] /= root;
            meet();
        }
        return valid;
    }

    /* Rotates the columns of M until they are orthogonal, and those of L with them (Jacobi's method on one side): for
     * M = U D V' it leaves U D, and L V. Small singular values come out with the relative accuracy of the large ones.
     * work: [3 n + 1]. */
    __device__ __forceinline__ bool orthogonalize(double *M, double *L, double *work) const
    {
        const int m = n + (n & 1), pairs = m / 2;
        double *cosine = work, *sine = work + pairs, *square = work + m, *length = square + n;
        const double tolerance = n * DBL_EPSILON;
        for (int sweep = 0; sweep < CHAINSDP_GPU_SMALL_CONE_MAX_SWEEPS; ++sweep)
        {
            for (int j = first(0); j < n; j = next(j))
            {
                double sum = 0.0;
                for (int i = 0; i < n; ++i)
                    sum += M[i + j * n] * M[i + j * n];
                square[j] = sum;
                length[j] = sqrt(sum);
            }
            meet();
            bool moved = false;
            for (int round = 0; round < m - 1; ++round)
            {
                bool turned = false;
                for (int k = first(0); k < pairs; k = next(k))
                {
                    int p, q;
                    pair_of(m, round, k, &p, &q);
                    cosine[k] = 1.0;
                    sine[k] = 0.0;
                    if (p >= n || q >= n) /* an odd column rests */
                        continue;
                    double product = 0.0;
                    for (int i = 0; i < n; ++i)
                        product += M[i + p * n] * M[i + q * n];
                    if (!(fabs(product) > tolerance * length[p] * length[q]))
                        continue;
                    const double zeta = 0.5 * (square[q] - square[p]) / product;
                    const double t = copysign(1.0, zeta) / (fabs(zeta) + sqrt(1.0 + zeta * zeta));
                    cosine[k] = 1.0 / sqrt(1.0 + t * t);
                    sine[k] = cosine[k] * t;
                    square[p] -= t * product;
                    square[q] += t * product;
                    turned = true;
                }
                meet();
                if (!any(turned))
                    continue;
                moved = true;
                for (int i = first(0); i < n; i = next(i))
                    for (int k = 0; k < pairs; ++k)
                    {
                        const double c = cosine[k], s = sine[k];
                        if (s == 0.0)
                            continue;
                        int p, q;
                        pair_of(m, round, k, &p, &q);
                        rotate(c, s, &M[i + p * n], &M[i + q * n]);
                        rotate(c, s, &L[i + p * n], &L[i + q * n]);
                    }
                meet();
            }
            if (!moved)
                return true;
        }
        return false;
    }

    /* The smallest eigenvalue of a symmetric matrix, which is lost; NaN when an entry is not finite. Householder's
     * reflections make the matrix tridiagonal. Then each member takes a point of the interval around the eigenvalue,
     * which is below all eigenvalues when T - x I has positive pivots, and the interval shrinks to one of the parts.
     * work: [3 n]. */
    __device__ __forceinline__ double smallest_eigenvalue(double *T, double *work) const
    {
        double *v = work, *w = v + n, *beside = w + n;
        bool finite = true;
        for (int k = 0; k + 1 < n; ++k)
        {
            /* I - tau v v' takes the column k below the diagonal to beta e_1. */
            double square = 0.0;
            for (int i = k + 2; i < n; ++i)
                square += T[i + (size_t)k * n] * T[i + (size_t)k * n];
            finite = finite && isfinite(square);
            const double alpha = T[k + 1 + (size_t)k * n];
            const double beta = square > 0.0 ? -copysign(sqrt(alpha * alpha + square), alpha) : alpha;
            const double tau = square > 0.0 ? (beta - alpha) / beta : 0.0, scale = 1.0 / (alpha - beta);
            if (lane == 0)
                beside[k] = beta;
            for (int i = first(k + 1); i < n; i = next(i))
                v[i] = i == k + 1 ? 1.0 : square > 0.0 ? T[i + (size_t)k * n] * scale : 0.0;
            meet();
            for (int i = first(k + 1); i < n; i = next(i))
            {
                double sum = 0.0;
                for (int j = k + 1; j < n; ++j)
                    sum += T[i + (size_t)j * n] * v[j];
                w[i] = tau * sum;
            }
            meet();
            double dot = 0.0;
            for (int j = k + 1; j < n; ++j)
                dot += v[j] * w[j];
            dot *= tau;
            for (int i = first(k + 1); i < n; i = next(i))
            {
                const double v_i = v[i], w_i = w[i];
                for (int j = k + 1; j < n; ++j)
                    T[i + (size_t)j * n] -= v_i * (w[j] - dot * v[j]) + w_i * v[j];
            }
            meet();
        }
        /* Between Gershgorin's bound and the smallest entry of the diagonal. */
        double low = INFINITY, high = INFINITY;
        for (int i = 0; i < n; ++i)
        {
            const double here = T[i + (size_t)i * n];
            const double around = (i > 0 ? fabs(beside[i - 1]) : 0.0) + (i + 1 < n ? fabs(beside[i]) : 0.0);
            finite = finite && isfinite(here) && isfinite(around);
            low = fmin(low, here - around);
            high = fmin(high, here);
        }
        if (!finite)
            low = high = 0.0;
        const double tolerance = DBL_EPSILON * fmax(fabs(low), fabs(high));
        for (int pass = 0; pass < 2 * DBL_MANT_DIG && any(high - low > tolerance); ++pass)
        {
            const double part = (high - low) / (size() + 1), x = low + part * (lane + 1);
            double pivot = T[0] - x;
            bool below = pivot > 0.0;
            for (int i = 1; i < n; ++i)
            {
                pivot = T[i + (size_t)i * n] - x - beside[i - 1] * beside[i - 1] / pivot;
                below = below && pivot > 0.0;
            }
            const int count = leading(below);
            const double bottom = low;
            low = bottom + part * count;
            high = count < size() ? bottom + part * (count + 1) : high;
        }
        return finite ? 0.5 * (low + high) : NAN;
    }
};

/* The largest a with I + a M positive semidefinite, for the smallest eigenvalue of M: 1e30 when there is none, and zero
 * when the eigenvalue is not finite. */
__device__ __forceinline__ double step_length(double smallest_eigenvalue)
{
    return !isfinite(smallest_eigenvalue) ? 0.0 : smallest_eigenvalue >= 0.0 ? 1e30 : -1.0 / smallest_eigenvalue;
}

} // namespace chainsdp_cone
