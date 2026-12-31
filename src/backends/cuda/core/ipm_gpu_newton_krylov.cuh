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
#include "ipm_gpu_internal.cuh"
#include "parameters.h"
#include "utils.h"
#include "wall_clock.h"

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdio>
#include <vector>

/* Right-preconditioned flexible GMRES for the full current NT/HSD Newton
 * linearization. Residual layout is (ep[m],ed[n],ec[n],eg,et). Unknown layout
 * in owned Z/base/best buffers is (dy[m],ds[n],dx[n],dt,dk).
 * K uses A/At/W directly and never uses the assembled Schur for acceptance. */

/* The Newton equations of an iteration, the direction (dx, ds, dy) that is refined, and work vectors.
 * The buffers are the caller's and distinct. */
struct gpu_newton_kr_context_t
{
    gpu_problem_t *P;
    const double *x, *rp, *rd, *sinv, *corr, *tau_column, *pv;
    double *dx, *ds, *dy;
    double *ep, *wed, *at, *awed, *aec, *rhs, *sol;
    double tau, kappa, rg, complementarity_rhs, smu, denominator;
};
struct gpu_newton_kr_scale_t
{
    double p, d, c, g, t;
};
/* The residual of a direction: the largest and the norm of the five scaled ones, the primal one in the units of the
 * problem, and the largest ratio of the first and the last to what they may be. That is at most 1 for a direction that
 * is accurate enough. All are infinite when a residual is not finite. */
struct gpu_newton_kr_measure_t
{
    double score = INFINITY, norm = INFINITY, primal = INFINITY, excess = INFINITY;
};
struct gpu_newton_kr_workspace_t
{
    double *storage = nullptr;
    int m = 0, n = 0, N = 0, steps = 0;
    unsigned long long allocations = 0, reuses = 0, calls = 0, triggered = 0;
    unsigned long long total_steps = 0, improved = 0, certified = 0, preconditioner_failures = 0;
    unsigned long long resource_rejections = 0, metric_readbacks = 0;
    unsigned long long forcing_checks = 0, forcing_skips = 0;
    double forcing_seconds = 0.;
    size_t bytes = 0;
    double seconds = 0;
    ~gpu_newton_kr_workspace_t()
    {
        release();
    }
    void release()
    {
        if (storage)
        {
            cudaFree(storage);
            storage = nullptr;
        }
    }
    double *v(int j)
    {
        return storage + (size_t)j * N;
    }
    double *z(int j)
    {
        return storage + (size_t)(steps + 1 + j) * N;
    }
    double *extra(int j)
    {
        return storage + (size_t)(2 * steps + 1 + j) * N;
    }
    double *base()
    {
        return extra(0);
    }
    double *best()
    {
        return extra(1);
    }
    double *work()
    {
        return extra(2);
    }
    double *rhs()
    {
        return extra(3);
    }
    double *residual()
    {
        return extra(4);
    }
    double *candidate()
    {
        return extra(5);
    }
    double *tau_column()
    {
        return storage + (size_t)(2 * steps + 7) * N;
    }
    double *metrics()
    {
        return tau_column() + m;
    }
    bool ensure(int rows, int cols, int budget)
    {
        if (storage && m == rows && n == cols && steps == budget)
        {
            ++reuses;
            return true;
        }
        if (storage || rows <= 0 || cols <= 0 || (long long)rows + 2LL * cols + 2 > INT_MAX)
            return false;
        m = rows;
        n = cols;
        N = m + 2 * n + 2;
        steps = budget;
        const size_t count = (size_t)(2 * steps + 7) * N + m + 5;
        if (count > SIZE_MAX / sizeof(double))
            return false;
        bytes = count * sizeof(double);
        size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess ||
            bytes > free_bytes / CHAINSDP_GPU_NEWTON_KRYLOV_FREE_MEMORY_DIVISOR ||
            bytes > CHAINSDP_GPU_NEWTON_KRYLOV_MAX_BYTES)
        {
            ++resource_rejections;
            return false;
        }
        const cudaError_t rc = cudaMalloc(&storage, bytes);
        if (rc != cudaSuccess)
        {
            if (rc == cudaErrorMemoryAllocation)
                (void)cudaGetLastError();
            storage = nullptr;
            ++resource_rejections;
            return false;
        }
        ++allocations;
        return true;
    }
};

static double newton_norm(const double *data, int count)
{
    double result = 0.0;
    CUBLAS_CHECK(cublasDnrm2(g_gpu.cublas, count, data, 1, &result));
    return result;
}
static double newton_dot(const double *a, const double *b, int count)
{
    double result = 0.0;
    CUBLAS_CHECK(cublasDdot(g_gpu.cublas, count, a, 1, b, 1, &result));
    return result;
}
static void newton_copy(double *dst, const double *src, int count)
{
    CUDA_CHECK(cudaMemcpyAsync(dst, src, (size_t)count * sizeof(double), cudaMemcpyDeviceToDevice, g_gpu.stream));
}
static void newton_axpy(double a, const double *x, double *y, int count)
{
    CUBLAS_CHECK(cublasDaxpy(g_gpu.cublas, count, &a, x, 1, y, 1));
}

__global__ static void
kr_primal_defect(int m, const double *rp, const double *b, double dtau, const double *adx, double *out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m)
        out[i] = rp[i] + b[i] * dtau - adx[i];
}
__global__ static void
kr_pack_direction(int m, int n, const double *dy, const double *ds, const double *dx, double dt, double dk, double *out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m)
        out[i] = dy[i];
    if (i < n)
    {
        out[m + i] = ds[i];
        out[m + n + i] = dx[i];
    }
    if (i == 0)
    {
        out[m + 2 * n] = dt;
        out[m + 2 * n + 1] = dk;
    }
}
__global__ static void kr_unpack_direction(int m, int n, const double *in, double *dy, double *ds, double *dx)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m)
        dy[i] = in[i];
    if (i < n)
    {
        ds[i] = in[m + i];
        dx[i] = in[m + n + i];
    }
}
__global__ static void kr_make_rhs(int m,
                                   int n,
                                   const double *rp,
                                   const double *rd,
                                   const double *x,
                                   const double *sinv,
                                   const double *corr,
                                   double smu,
                                   double eg,
                                   double et,
                                   double *out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m)
        out[i] = rp[i];
    if (i < n)
    {
        out[m + i] = rd[i];
        out[m + n + i] = -x[i] + smu * sinv[i] - corr[i];
    }
    if (i == 0)
    {
        out[m + 2 * n] = eg;
        out[m + 2 * n + 1] = et;
    }
}
__global__ static void
kr_scale_blocks(int m, int n, const double *in, gpu_newton_kr_scale_t s, int inverse, double *out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x, N = m + 2 * n + 2;
    if (i >= N)
        return;
    const double scale = i < m ? s.p : i < m + n ? s.d : i < m + 2 * n ? s.c : i == m + 2 * n ? s.g : s.t;
    out[i] = inverse ? in[i] * scale : in[i] / scale;
}
__global__ static void kr_operator_vectors(
    int m, int n, const double *in, const double *b, const double *c, gpu_newton_kr_scale_t s, double *out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const double dt = in[m + 2 * n];
    if (i < m)
        out[i] = (out[i] - b[i] * dt) / s.p;
    if (i < n)
    {
        out[m + i] = (out[m + i] + in[m + i] - c[i] * dt) / s.d;
        out[m + n + i] = (in[m + n + i] + out[m + n + i]) / s.c;
    }
}
__device__ static void kr_compensated_add(double value, double &sum, double &correction)
{
    const double next = sum + value;
    correction += fabs(sum) >= fabs(value) ? (sum - next) + value : (value - next) + sum;
    sum = next;
}
__global__ static void kr_operator_scalars(int m,
                                           int n,
                                           const double *in,
                                           const double *b,
                                           const double *c,
                                           double tau,
                                           double kappa,
                                           gpu_newton_kr_scale_t s,
                                           double *out)
{
    __shared__ double partial[256];
    const int tid = threadIdx.x;
    double sum = 0., correction = 0.;
    for (int i = tid; i < n; i += 256)
        kr_compensated_add(c[i] * in[m + n + i], sum, correction);
    for (int i = tid; i < m; i += 256)
        kr_compensated_add(-b[i] * in[i], sum, correction);
    partial[tid] = sum + correction;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1)
    {
        if (tid < stride)
            partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0)
    {
        out[m + 2 * n] = (partial[0] + in[m + 2 * n + 1]) / s.g;
        out[m + 2 * n + 1] = (kappa * in[m + 2 * n] + tau * in[m + 2 * n + 1]) / s.t;
    }
}
__global__ static void kr_difference(int N, const double *rhs, const double *value, double *out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N)
        out[i] = rhs[i] - value[i];
}
__device__ static void kr_lassq(double value, double &scale, double &sum)
{
    value = fabs(value);
    if (!isfinite(value))
    {
        scale = INFINITY;
        sum = 1.;
        return;
    }
    if (!isfinite(scale) || value == 0.)
        return;
    if (value > scale)
    {
        const double r = scale / value;
        sum = 1. + sum * r * r;
        scale = value;
    }
    else
    {
        const double r = value / scale;
        sum += r * r;
    }
}
__global__ static void kr_block_norms(int m, int n, const double *values, double *out)
{
    __shared__ double scales[256], sums[256];
    const int k = blockIdx.x, tid = threadIdx.x;
    const int offset = k == 0 ? 0 : k == 1 ? m : k == 2 ? m + n : k == 3 ? m + 2 * n : m + 2 * n + 1;
    const int count = k == 0 ? m : k < 3 ? n : 1;
    double scale = 0., sum = 1.;
    for (int i = tid; i < count; i += 256)
        kr_lassq(values[offset + i], scale, sum);
    scales[tid] = scale;
    sums[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1)
    {
        if (tid < stride)
        {
            const double a = scales[tid], b = scales[tid + stride];
            if (!isfinite(a) || !isfinite(b))
            {
                scales[tid] = INFINITY;
                sums[tid] = 1.;
            }
            else if (b > a)
            {
                const double r = a / b;
                sums[tid] = sums[tid + stride] + sums[tid] * r * r;
                scales[tid] = b;
            }
            else if (a > 0.)
            {
                const double r = b / a;
                sums[tid] += sums[tid + stride] * r * r;
            }
        }
        __syncthreads();
    }
    if (tid == 0)
        out[k] = scales[0] * sqrt(sums[0]);
}
static void kr_apply_operator(gpu_newton_kr_context_t &q, const double *in, gpu_newton_kr_scale_t scale, double *out)
{
    const int m = q.P->m, n = q.P->total_dim;
    gpu_A_mul(q.P, 1., in + m + n, 0., out);
    gpu_At_mul(q.P, 1., in, 0., out + m);
    gpu_apply_WtW(q.P, in + m, out + m + n);
    kr_operator_vectors<<<ceil_div(std::max(m, n), 256), 256, 0, g_gpu.stream>>>(
        m, n, in, q.P->d_b, q.P->d_c, scale, out);
    kr_operator_scalars<<<1, 256, 0, g_gpu.stream>>>(m, n, in, q.P->d_b, q.P->d_c, q.tau, q.kappa, scale, out);
}
static void kr_true_residual(gpu_newton_kr_context_t &q,
                             gpu_newton_kr_workspace_t &w,
                             const double *direction,
                             gpu_newton_kr_scale_t scale)
{
    const gpu_newton_kr_scale_t unscaled{1., 1., 1., 1., 1.};
    kr_apply_operator(q, direction, unscaled, w.work());
    /* Subtract in original coordinates first; scaling is only a fixed weight. */
    kr_difference<<<ceil_div(w.N, 256), 256, 0, g_gpu.stream>>>(w.N, w.rhs(), w.work(), w.residual());
    kr_scale_blocks<<<ceil_div(w.N, 256), 256, 0, g_gpu.stream>>>(w.m, w.n, w.residual(), scale, 0, w.residual());
}
static gpu_newton_kr_measure_t
kr_measure(gpu_newton_kr_workspace_t &w, gpu_newton_kr_scale_t scale, double tolerance, double primal_budget)
{
    kr_block_norms<<<5, 256, 0, g_gpu.stream>>>(w.m, w.n, w.residual(), w.metrics());
    double blocks[5];
    CUDA_CHECK(cudaMemcpyAsync(blocks, w.metrics(), 5 * sizeof(double), cudaMemcpyDeviceToHost, g_gpu.stream));
    CUDA_CHECK(cudaStreamSynchronize(g_gpu.stream));
    ++w.metric_readbacks;
    gpu_newton_kr_measure_t a;
    double largest = 0., squares = 0.;
    for (double value : blocks)
    {
        if (!isfinite(value))
            return a;
        largest = fmax(largest, value);
        squares += value * value;
    }
    a.score = largest;
    a.norm = sqrt(squares);
    a.primal = blocks[0] * scale.p;
    a.excess = fmax(a.score / tolerance, a.primal / primal_budget);
    return a;
}
__global__ static void kr_precondition_rhs(int m, const double *ep, const double *aec, const double *awed, double *out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m)
        out[i] = ep[i] - aec[i] + awed[i];
}
__global__ static void
kr_precondition_y(int m, int n, const double *u, const double *tau_column, double dt, double dk, double *out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m)
        out[i] = u[i] + dt * tau_column[i];
    if (i == 0)
    {
        out[m + 2 * n] = dt;
        out[m + 2 * n + 1] = dk;
    }
}
__global__ static void
kr_precondition_s(int m, int n, const double *rhs, const double *at, const double *c, double dt, double *out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[m + i] = rhs[m + i] - at[i] + c[i] * dt;
}
__global__ static void kr_precondition_x(int m, int n, const double *rhs, const double *wds, double *out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[m + n + i] = rhs[m + n + i] - wds[i];
}
template <class Solve>
static int kr_precondition(gpu_newton_kr_context_t &q,
                           gpu_newton_kr_workspace_t &w,
                           const double *in,
                           double *out,
                           gpu_newton_kr_scale_t scale,
                           Solve solve)
{
    const int m = w.m, n = w.n, N = w.N;
    if (!(q.tau > 0.) || isnan(q.denominator) || q.denominator == 0.) /* infinite: tau stays */
        return -1;
    kr_scale_blocks<<<ceil_div(N, 256), 256, 0, g_gpu.stream>>>(m, n, in, scale, 1, w.work());
    const double *rhs = w.work();
    double scalars[2];
    CUDA_CHECK(cudaMemcpyAsync(scalars, rhs + m + 2 * n, 2 * sizeof(double), cudaMemcpyDeviceToHost, g_gpu.stream));
    CUDA_CHECK(cudaStreamSynchronize(g_gpu.stream));
    gpu_apply_WtW(q.P, rhs + m, q.wed);
    gpu_A_mul(q.P, 1., rhs + m + n, 0., q.aec);
    gpu_A_mul(q.P, 1., q.wed, 0., q.awed);
    kr_precondition_rhs<<<ceil_div(m, 256), 256, 0, g_gpu.stream>>>(m, rhs, q.aec, q.awed, q.rhs);
    const double h =
        scalars[0] - newton_dot(q.P->d_c, rhs + m + n, n) + newton_dot(q.P->d_c, q.wed, n) - scalars[1] / q.tau;
    const int rc = solve(q.rhs, q.sol);
    if (rc)
        return rc;
    const double dt = (h - newton_dot(q.pv, q.sol, m)) / q.denominator;
    const double dk = scalars[1] / q.tau - (q.kappa / q.tau) * dt;
    if (!isfinite(dt) || !isfinite(dk))
        return -2;
    kr_precondition_y<<<ceil_div(m, 256), 256, 0, g_gpu.stream>>>(m, n, q.sol, w.tau_column(), dt, dk, out);
    gpu_At_mul(q.P, 1., out, 0., q.at);
    kr_precondition_s<<<ceil_div(n, 256), 256, 0, g_gpu.stream>>>(m, n, rhs, q.at, q.P->d_c, dt, out);
    gpu_apply_WtW(q.P, out + m, q.wed);
    kr_precondition_x<<<ceil_div(n, 256), 256, 0, g_gpu.stream>>>(m, n, rhs, q.wed, out);
    return isfinite(newton_norm(out, N)) ? 0 : -3;
}

template <class Solve>
static void gpu_refine_newton_fgmres(gpu_newton_kr_context_t &q,
                                     Solve solve,
                                     gpu_newton_kr_workspace_t &w,
                                     int budget,
                                     double tolerance,
                                     double eps_feasible,
                                     double norm_b,
                                     double known_primal_norm,
                                     double *dtau,
                                     double *dkappa,
                                     int iteration,
                                     double primal_weight)
{
    const double started = chainsdp_wall_seconds();
    /* The primal defect that a direction may have; with less it is left as it is. */
    const double primal_budget = fmax(CHAINSDP_GPU_NEWTON_KRYLOV_FORCING * known_primal_norm,
                                      CHAINSDP_GPU_NEWTON_KRYLOV_TOL_SHARE * eps_feasible * q.tau * norm_b);
    {
        ++w.forcing_checks;
        const double gate_started = chainsdp_wall_seconds();
        gpu_A_mul(q.P, 1., q.dx, 0., q.ep);
        kr_primal_defect<<<ceil_div(q.P->m, 256), 256, 0, g_gpu.stream>>>(q.P->m, q.rp, q.P->d_b, *dtau, q.ep, q.ep);
        const double raw_E1 = newton_norm(q.ep, q.P->m);
        const bool skip = isfinite(raw_E1) && isfinite(primal_budget) && primal_budget >= 0. && raw_E1 <= primal_budget;
        const double gate_seconds = chainsdp_wall_seconds() - gate_started;
        w.forcing_seconds += gate_seconds;
        if (LOG_V(3))
            fprintf(stderr,
                    "[gpu] Newton FGMRES gate: iter=%d E1=%.9e B=%.9e raw-rp=%.9e skip=%d workspace=%d "
                    "seconds=%.3g\n",
                    iteration,
                    raw_E1,
                    primal_budget,
                    known_primal_norm,
                    skip ? 1 : 0,
                    w.storage ? 1 : 0,
                    gate_seconds);
        if (skip)
        {
            ++w.forcing_skips;
            w.seconds += chainsdp_wall_seconds() - started;
            return;
        }
    }
    ++w.calls;
    if (!w.ensure(q.P->m, q.P->total_dim, budget))
    {
        w.seconds += chainsdp_wall_seconds() - started;
        if (LOG_V(3))
            fprintf(stderr, "[gpu] Newton FGMRES: iter=%d skipped, workspace unavailable\n", iteration);
        return;
    }
    const int m = w.m, n = w.n, N = w.N;
    const int vector_grid = ceil_div(std::max(m, n), 256);
    kr_pack_direction<<<vector_grid, 256, 0, g_gpu.stream>>>(m, n, q.dy, q.ds, q.dx, *dtau, *dkappa, w.base());
    kr_make_rhs<<<vector_grid, 256, 0, g_gpu.stream>>>(
        m, n, q.rp, q.rd, q.x, q.sinv, q.corr, q.smu, -q.rg, q.complementarity_rhs, w.rhs());
    const gpu_newton_kr_scale_t scale{(1. + known_primal_norm) / primal_weight,
                                      1. + newton_norm(q.rd, n),
                                      1. + newton_norm(w.rhs() + m + n, n),
                                      1. + fabs(q.rg),
                                      1. + fabs(q.complementarity_rhs)};
    kr_true_residual(q, w, w.base(), scale);
    const gpu_newton_kr_measure_t baseline = kr_measure(w, scale, tolerance, primal_budget);
    if (!isfinite(baseline.excess) || baseline.excess <= 1.)
    {
        w.seconds += chainsdp_wall_seconds() - started;
        if (LOG_V(3))
            fprintf(stderr,
                    "[gpu] Newton FGMRES check: iter=%d score=%.9e E1=%.9e B1=%.9e excess=%.3g\n",
                    iteration,
                    baseline.score,
                    baseline.primal,
                    primal_budget,
                    baseline.excess);
        return;
    }
    ++w.triggered;
    CUDA_CHECK(cudaMemcpyAsync(
        w.tau_column(), q.tau_column, (size_t)m * sizeof(double), cudaMemcpyDeviceToDevice, g_gpu.stream));
    newton_copy(w.best(), w.base(), N);
    gpu_newton_kr_measure_t best = baseline;
    const double beta = newton_norm(w.residual(), N);
    int count = 0, rounded_steps = 0, preconditioner_status = 0;
    bool breakdown = false;
    std::vector<double> H((budget + 1) * budget, 0.), g(budget + 1, 0.), cs(budget, 0.), sn(budget, 0.), y(budget, 0.);
    auto h = [&](int i, int j) -> double & { return H[(budget + 1) * j + i]; };
    g[0] = beta;
    if (isfinite(beta) && beta > 0.)
    {
        newton_copy(w.v(0), w.residual(), N);
        const double inverse = 1. / beta;
        CUBLAS_CHECK(cublasDscal(g_gpu.cublas, N, &inverse, w.v(0), 1));
        for (int j = 0; j < budget; ++j)
        {
            preconditioner_status = kr_precondition(q, w, w.v(j), w.z(j), scale, solve);
            if (preconditioner_status)
            {
                ++w.preconditioner_failures;
                break;
            }
            kr_apply_operator(q, w.z(j), scale, w.work());
            const double column_norm = newton_norm(w.work(), N);
            if (!isfinite(column_norm))
                break;
            /* MGS twice; Z is owned separately, so inexact/flexible inverses are valid. */
            for (int pass = 0; pass < 2; ++pass)
                for (int i = 0; i <= j; ++i)
                {
                    const double projection = newton_dot(w.v(i), w.work(), N);
                    h(i, j) += projection;
                    newton_axpy(-projection, w.v(i), w.work(), N);
                }
            h(j + 1, j) = newton_norm(w.work(), N);
            if (!isfinite(h(j + 1, j)))
                break;
            breakdown = h(j + 1, j) <= CHAINSDP_GPU_KRYLOV_BREAKDOWN_EPS_MULTIPLE * DBL_EPSILON * column_norm;
            if (!breakdown && h(j + 1, j) > 0.)
            {
                newton_copy(w.v(j + 1), w.work(), N);
                const double inverse_next = 1. / h(j + 1, j);
                CUBLAS_CHECK(cublasDscal(g_gpu.cublas, N, &inverse_next, w.v(j + 1), 1));
            }
            for (int i = 0; i < j; ++i)
            {
                const double first = cs[i] * h(i, j) + sn[i] * h(i + 1, j);
                h(i + 1, j) = -sn[i] * h(i, j) + cs[i] * h(i + 1, j);
                h(i, j) = first;
            }
            const double rho = std::hypot(h(j, j), h(j + 1, j));
            if (!isfinite(rho) || !(rho > CHAINSDP_GPU_KRYLOV_BREAKDOWN_EPS_MULTIPLE * DBL_EPSILON * column_norm))
                break;
            cs[j] = h(j, j) / rho;
            sn[j] = h(j + 1, j) / rho;
            h(j, j) = rho;
            h(j + 1, j) = 0.;
            g[j + 1] = -sn[j] * g[j];
            g[j] *= cs[j];
            count = j + 1;
            ++w.total_steps;
            bool least_squares_ok = true;
            for (int i = j; i >= 0; --i)
            {
                double value = g[i], reference = 0.;
                for (int k = 0; k <= i; ++k)
                    reference = fmax(reference, fabs(h(k, i)));
                if (!(fabs(h(i, i)) > CHAINSDP_GPU_KRYLOV_BREAKDOWN_EPS_MULTIPLE * DBL_EPSILON * reference))
                {
                    least_squares_ok = false;
                    break;
                }
                for (int k = i + 1; k <= j; ++k)
                    value -= h(i, k) * y[k];
                y[i] = value / h(i, i);
                if (!isfinite(y[i]))
                {
                    least_squares_ok = false;
                    break;
                }
            }
            if (!least_squares_ok)
                break;
            newton_copy(w.candidate(), w.base(), N);
            for (int i = 0; i <= j; ++i)
                newton_axpy(y[i], w.z(i), w.candidate(), N);
            kr_true_residual(q, w, w.candidate(), scale);
            const gpu_newton_kr_measure_t candidate = kr_measure(w, scale, tolerance, primal_budget);
            const bool better = candidate.excess < best.excess;
            /* The residual that the recurrence does not have is rounding. When that is most of it, further steps add
             * little but rounding to the direction: they end at once with an equation above the tolerance, and else
             * after one more, which may still help the primal equations. A plateau of the residual does not end them. */
            rounded_steps = fabs(g[j + 1]) < CHAINSDP_IPM_KRYLOV_ROUNDING * candidate.norm ? rounded_steps + 1 : 0;
            const bool rounded = rounded_steps > (candidate.score > tolerance ? 0 : 1);
            if (better)
            {
                best = candidate;
                newton_copy(w.best(), w.candidate(), N);
            }
            if (LOG_V(3))
                fprintf(stderr,
                        "[gpu] Newton FGMRES step: iter=%d step=%d score=%.9e E1=%.9e "
                        "B1=%.9e excess=%.3g recurrence=%.3e improved=%d breakdown=%d rounded=%d\n",
                        iteration,
                        count,
                        candidate.score,
                        candidate.primal,
                        primal_budget,
                        candidate.excess,
                        fabs(g[j + 1]),
                        better ? 1 : 0,
                        breakdown ? 1 : 0,
                        rounded ? 1 : 0);
            if (best.excess <= 1. || breakdown || rounded)
                break;
        }
    }
    const bool improved = best.excess < baseline.excess;
    if (improved)
    {
        kr_unpack_direction<<<vector_grid, 256, 0, g_gpu.stream>>>(m, n, w.best(), q.dy, q.ds, q.dx);
        double scalars[2];
        CUDA_CHECK(
            cudaMemcpyAsync(scalars, w.best() + m + 2 * n, 2 * sizeof(double), cudaMemcpyDeviceToHost, g_gpu.stream));
        CUDA_CHECK(cudaStreamSynchronize(g_gpu.stream));
        *dtau = scalars[0];
        *dkappa = scalars[1];
        ++w.improved;
        if (best.excess <= 1.)
            ++w.certified;
    }
    const double elapsed = chainsdp_wall_seconds() - started;
    w.seconds += elapsed;
    if (LOG_V(3))
        fprintf(stderr,
                "[gpu] Newton FGMRES: iter=%d steps=%d budget=%d "
                "before=%.9e after=%.9e E1-before=%.9e E1-after=%.9e B1=%.9e "
                "tol=%.3e improved=%d certified=%d rollback=%d preconditioner-status=%d "
                "seconds=%.3g scales=%.9e %.9e %.9e %.9e %.9e\n",
                iteration,
                count,
                budget,
                baseline.score,
                best.score,
                baseline.primal,
                best.primal,
                primal_budget,
                tolerance,
                improved ? 1 : 0,
                best.excess <= 1. ? 1 : 0,
                improved ? 0 : 1,
                preconditioner_status,
                elapsed,
                scale.p,
                scale.d,
                scale.c,
                scale.g,
                scale.t);
}
