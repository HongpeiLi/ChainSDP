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

/* The cone algebra on the GPU (the counterpart of src/cones/ipm_cone.c): the NT
 * scaling and every per-cone operator. The PSD blocks of small order have kernels
 * for all of them at once (ipm_gpu_cone_small.cuh); larger ones are grouped by
 * order, and each group uses the batched cuBLAS/cuSOLVER routines; the SOC (at
 * most one) has its own kernels, which take the vectors of the cone alone. svec
 * <-> dense conversion is done by batched kernels with the sqrt(2) scaling built
 * in. The main costs per iteration are the scaling (a Cholesky factorization and
 * an eigendecomposition per cone), W V W products and the max-step eigenvalue
 * problems. */

#include "cuda_helpers.cuh"
#include "ipm_gpu_block_math.cuh"
#include "ipm_gpu_cone_small.cuh"
#include "ipm_gpu_internal.cuh"
#include "ipm_gpu_soc_step_math.cuh"
#include "parameters.h"
#include <algorithm>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdexcept>
#include <vector>

/* ============== custom kernels =========================================== */

/* For each cone slot k in a group: gather svec slice from stacked v at
 *   v[d_offset_x[k] + svec_index] and write the n*n dense symmetric matrix to
 *   d_mat[k * n*n + ...] with off-diagonals UNscaled by 1/sqrt(2).
 *
 * Launch with: blocks = (ncones, ceil_div(n*(n+1)/2, TPB)), 1 block per cone.
 *              tpb    = something like 256.
 * Each thread handles one (i,j) pair, i >= j (lower triangle).  */
__global__ void k_gather_svec_to_mat(const double *v, const int *offset_x, double *mat, int n, int len)
{
    int k = blockIdx.x; /* cone slot */
    int t = blockIdx.y * blockDim.x + threadIdx.x;
    if (t >= len)
        return;
    /* Invert svec_index: find (i, j) of the linear position t in the lower
     * triangle by columns, t = j*n - j*(j-1)/2 + (i-j), stepping over columns
     * (n is small). */
    int j = 0, off = 0;
    while (off + (n - j) <= t)
    {
        off += (n - j);
        j++;
    }
    int i = j + (t - off);
    double val = v[offset_x[k] + t];
    double *M = mat + (size_t)k * n * n;
    if (i == j)
    {
        M[i + i * n] = val;
    }
    else
    {
        double h = val * CHAINSDP_INV_SQRT2;
        M[i + j * n] = h;
        M[j + i * n] = h;
    }
}

/* Inverse: pack n*n dense symmetric matrix into svec slice with sqrt(2)
 * off-diagonal scaling, scatter to v[d_offset_x[k] + idx]. */
__global__ void k_scatter_mat_to_svec(const double *mat, const int *offset_x, double *v, int n, int len)
{
    int k = blockIdx.x;
    int t = blockIdx.y * blockDim.x + threadIdx.x;
    if (t >= len)
        return;
    int j = 0, off = 0;
    while (off + (n - j) <= t)
    {
        off += (n - j);
        j++;
    }
    int i = j + (t - off);
    const double *M = mat + (size_t)k * n * n;
    double val = M[i + j * n];
    if (i != j)
        val *= CHAINSDP_SQRT2;
    v[offset_x[k] + t] = val;
}

/* Checked variant used by fail-closed operations.  A dense off-diagonal can
 * be finite while its sqrt(2)-scaled svec representation overflows. */
__global__ void
k_scatter_mat_to_svec_checked(const double *mat, const int *offset_x, double *v, int n, int len, int *flag)
{
    int k = blockIdx.x;
    int t = blockIdx.y * blockDim.x + threadIdx.x;
    if (t >= len)
        return;
    int j = 0, off = 0;
    while (off + (n - j) <= t)
    {
        off += n - j;
        j++;
    }
    int i = j + (t - off);
    const double *M = mat + (size_t)k * n * n;
    double val = M[i + j * n];
    if (i != j)
        val *= CHAINSDP_SQRT2;
    if (!isfinite(val))
    {
        atomicExch(flag, 1);
        return;
    }
    v[offset_x[k] + t] = val;
}

/* Zero the strict upper triangle of each (n,n) matrix in a batch: batched potrf
 * leaves junk there, and the GEMMs that follow need a clean L. */
__global__ void k_zero_upper_tri(double *mat, int n)
{
    int k = blockIdx.x;
    int j = blockIdx.y * blockDim.x + threadIdx.x;
    if (j >= n)
        return;
    double *M = mat + (size_t)k * n * n;
    for (int i = 0; i < j; i++)
        M[i + j * n] = 0.0;
}

/* Multiplies the column col of matrix k by the square root of lam[k * n + col]. */
__global__ void k_scale_cols_by_sqrt_lam(double *mat, const double *lam, int n)
{
    int k = blockIdx.x;
    int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n)
        return;
    double s = sqrt(lam[k * n + col]);
    double *M = mat + (size_t)k * n * n;
    for (int i = 0; i < n; i++)
        M[i + col * n] *= s;
}

/* Divides it by the square root. */
__global__ void k_scale_cols_by_invsqrt_lam(double *mat, const double *lam, int n)
{
    int k = blockIdx.x;
    int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n)
        return;
    double s = 1.0 / sqrt(lam[k * n + col]);
    double *M = mat + (size_t)k * n * n;
    for (int i = 0; i < n; i++)
        M[i + col * n] *= s;
}

__global__ void k_sqrt_eigenvalues(const double *source, double *destination, int count, int *flag)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    const double input = source[index];
    const double output = sqrt(input);
    if (!(input > 0.0) || !(output > 0.0) || !isfinite(output))
    {
        atomicExch(flag, 1);
        destination[index] = 1.0;
        return;
    }
    destination[index] = output;
}

/* Set identity diagonal for each (n,n) matrix in a batch. */
__global__ void k_set_batched_identity(double *mat, int n)
{
    int k = blockIdx.x;
    int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i < n)
        (mat + (size_t)k * n * n)[i + i * n] = 1.0;
}

/* Collapse a batched cuSolver info array to one device-side status flag. */
__global__ void k_check_solver_info(const int *info, int n, int *d_flag)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n && info[k] != 0)
        atomicExch(d_flag, 1);
}

/* cuSOLVER info only describes the vendor call that produced it.  Later
 * TRSM/GEMM operations can still overflow, so validate the dense results
 * consumed by subsequent IPM phases before reporting success. */
__global__ void
k_check_finite_matrices3(const double *a, const double *b, const double *c, int n2, int nmat, int *d_flag)
{
    int k = blockIdx.x;
    if (k >= nmat)
        return;
    for (int i = threadIdx.x; i < n2; i += blockDim.x)
    {
        size_t at = (size_t)k * n2 + i;
        if ((a && !isfinite(a[at])) || (b && !isfinite(b[at])) || (c && !isfinite(c[at])))
        {
            atomicExch(d_flag, 1);
            return;
        }
    }
}

/* Minimum of an array in a single block (the arrays here are short). */
__global__ void k_min_reduce(const double *v, int n, double *out)
{
    __shared__ double sm[1024];
    int tid = threadIdx.x;
    double mn = 1e300;
    for (int i = tid; i < n; i += blockDim.x)
    {
        double vi = v[i];
        /* A non-finite spectral step is a hard numerical failure, not +infinity.
         * Mapping it to zero lets the host recovery path reject the direction. */
        if (!isfinite(vi))
            mn = 0.0;
        else if (vi < mn)
            mn = vi;
    }
    sm[tid] = mn;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (tid < s && sm[tid + s] < sm[tid])
            sm[tid] = sm[tid + s];
        __syncthreads();
    }
    if (tid == 0)
        *out = sm[0];
}

/* The step of each cone from the matrix L^{-1} ΔX L^{-T}, X = L L', which is lost. A thread block for each cone. */
__global__ void k_step_from_matrix(double *matrices, int n, double *step)
{
    extern __shared__ double work[]; /* [3 n] */
    const chainsdp_cone::team_t<chainsdp_cone::kThreadBlock> team = {n, (int)threadIdx.x, 0};
    const double smallest = team.smallest_eigenvalue(matrices + (size_t)blockIdx.x * n * n, work);
    if (threadIdx.x == 0)
        step[blockIdx.x] = chainsdp_cone::step_length(smallest);
}

/* The same from the eigenvalues of the matrix, in ascending order. */
__global__ void k_step_from_lam(const double *lam, int n, int ncones, double *step)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < ncones)
        step[k] = chainsdp_cone::step_length(lam[(size_t)k * n]);
}

/* ============== gpu_cone_identity ======================================== */

__global__ void k_set_psd_identity(double *x, const int *offset_x, int n)
{
    int k = blockIdx.x;
    int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int idx = i * n - (i * (i - 1)) / 2; /* of the diagonal entry i */
    x[offset_x[k] + idx] = 1.0;
}

__global__ void k_set_soc_identity(double *x)
{
    if (threadIdx.x == 0)
        x[0] = 1.0;
}

void gpu_cone_identity(gpu_problem_t *P, double *d_x)
{
    CUDA_CHECK(cudaMemsetAsync(d_x, 0, (size_t)P->total_dim * sizeof(double), g_gpu.stream));
    for (int gi = 0; gi < P->n_groups; gi++)
    {
        gpu_psd_group_t *g = &P->groups[gi];
        int n = g->n;
        dim3 grid(g->ncones, ceil_div(n, 64));
        k_set_psd_identity<<<grid, 64, 0, g_gpu.stream>>>(d_x, g->d_offset_x, n);
    }
    if (P->soc.present)
        k_set_soc_identity<<<1, 1, 0, g_gpu.stream>>>(d_x + P->soc.offset);
}

double gpu_cone_degree(gpu_problem_t *P)
{
    double deg = 0.0;
    for (int k = 0; k < P->n_cones; k++)
        deg += (P->h_cones[k].kind == IPM_CONE_PSD) ? P->h_cones[k].n : 2.0;
    return deg;
}

/* ============== status of an operation ==================================== */

/* An operation has a status flag for each group of the batched routines, then one for the SOC and one for the small PSD
 * blocks (soc_slot and small_slot); all start at zero. */
static void clear_status(gpu_problem_t *P)
{
    CUDA_CHECK(cudaMemsetAsync(P->d_status, 0, (size_t)P->n_slots * sizeof(int), g_gpu.stream));
}

/* Waits for the device; whether a flag is set. */
static bool failed(gpu_problem_t *P)
{
    CUDA_CHECK(cudaMemcpyAsync(
        P->h_status, P->d_status, (size_t)P->n_slots * sizeof(int), cudaMemcpyDeviceToHost, g_gpu.stream));
    CUDA_CHECK(cudaStreamSynchronize(g_gpu.stream));
    for (int slot = 0; slot < P->n_slots; slot++)
        if (P->h_status[slot] != 0)
            return true;
    return false;
}

/* ============== batched PSD scaling ====================================== */

/* C = op(A) op(B) in every cone of a group. */
static void psd_group_multiply(const gpu_psd_group_t *g,
                               cublasOperation_t op_a,
                               const double *d_A,
                               cublasOperation_t op_b,
                               const double *d_B,
                               double *d_C)
{
    const int n = g->n, n2 = g->n2;
    const double one = 1.0, zero = 0.0;
    CUBLAS_CHECK(cublasDgemmStridedBatched(
        g_gpu.cublas, op_a, op_b, n, n, n, &one, d_A, n, n2, d_B, n, n2, &zero, d_C, n, n2, g->ncones));
}

/* The eigenvalues of every matrix of a group in d_eig, ascending, and its
 * eigenvectors in its place if the mode asks for them. */
static void psd_group_eigen(gpu_psd_group_t *g, cusolverEigMode_t mode, double *d_matrices, int *flag)
{
    CUSOLVER_CHECK(cusolverDnXsyevBatched(g_gpu.cusolver,
                                          g->eig_params,
                                          mode,
                                          CUBLAS_FILL_MODE_LOWER,
                                          g->n,
                                          CUDA_R_64F,
                                          d_matrices,
                                          g->n,
                                          CUDA_R_64F,
                                          g->d_eig,
                                          CUDA_R_64F,
                                          g->d_eig_work,
                                          g->d_eig_bytes,
                                          g->h_eig_work,
                                          g->h_eig_bytes,
                                          g->d_info,
                                          g->ncones));
    k_check_solver_info<<<ceil_div(g->ncones, 256), 256, 0, g_gpu.stream>>>(g->d_info, g->ncones, flag);
}

/* Enqueue the scaling of one group: with S = L L' and L' X L = Q diag(d) Q',
 * G = L^-T Q d^(1/4) and H = L Q d^(-1/4) = G^-T give W = G G', for which
 * W S W = X, and the scaling point G' S G = H' X H = diag(d^(1/2)) = lambda.
 *
 * The device flag is cumulative across the pipeline: the caller reads the flags
 * of all groups with one synchronization. On an invalid cone the remaining
 * operations may propagate NaNs, but they stay within this group, and the flag
 * makes the public operation fail before any result is consumed. */
static void psd_group_scale_async(gpu_psd_group_t *g, const double *d_x, const double *d_s, int *flag)
{
    const int n = g->n, B = g->ncones, n2 = g->n2;
    const size_t matrices_bytes = (size_t)B * n2 * sizeof(double);
    cudaStream_t st = g_gpu.stream;
    const dim3 packed_grid(B, ceil_div(g->len, 256)), columns_grid(B, ceil_div(n, 64));
    const int cone_blocks = ceil_div(B, 256);
    k_gather_svec_to_mat<<<packed_grid, 256, 0, st>>>(d_x, g->d_offset_x, g->d_wa, n, g->len);
    k_gather_svec_to_mat<<<packed_grid, 256, 0, st>>>(d_s, g->d_offset_x, g->d_wb, n, g->len);

    /* L in d_wb. */
    CUSOLVER_CHECK(cusolverDnDpotrfBatched(g_gpu.cusolver, CUBLAS_FILL_MODE_LOWER, n, g->d_wb_ptrs, n, g->d_info, B));
    k_check_solver_info<<<cone_blocks, 256, 0, st>>>(g->d_info, B, flag);
    k_zero_upper_tri<<<columns_grid, 64, 0, st>>>(g->d_wb, n);

    /* L' X L, then Q in d_wd and d in d_eig. */
    psd_group_multiply(g, CUBLAS_OP_N, g->d_wa, CUBLAS_OP_N, g->d_wb, g->d_wc);
    psd_group_multiply(g, CUBLAS_OP_T, g->d_wb, CUBLAS_OP_N, g->d_wc, g->d_wd);
    psd_group_eigen(g, CUSOLVER_EIG_MODE_VECTOR, g->d_wd, flag);
    k_sqrt_eigenvalues<<<ceil_div(B * n, 256), 256, 0, st>>>(g->d_eig, g->d_lambda, B * n, flag);

    psd_group_multiply(g, CUBLAS_OP_N, g->d_wb, CUBLAS_OP_N, g->d_wd, g->d_H);
    k_scale_cols_by_invsqrt_lam<<<columns_grid, 64, 0, st>>>(g->d_H, g->d_lambda, n);
    CUDA_CHECK(cudaMemcpyAsync(g->d_G, g->d_wd, matrices_bytes, cudaMemcpyDeviceToDevice, st));
    k_scale_cols_by_sqrt_lam<<<columns_grid, 64, 0, st>>>(g->d_G, g->d_lambda, n);
    const double one = 1.0;
    CUBLAS_CHECK(cublasDtrsmBatched(g_gpu.cublas,
                                    CUBLAS_SIDE_LEFT,
                                    CUBLAS_FILL_MODE_LOWER,
                                    CUBLAS_OP_T,
                                    CUBLAS_DIAG_NON_UNIT,
                                    n,
                                    n,
                                    &one,
                                    g->d_wb_ptrs,
                                    n,
                                    g->d_G_ptrs,
                                    n,
                                    B));
    psd_group_multiply(g, CUBLAS_OP_N, g->d_G, CUBLAS_OP_T, g->d_G, g->d_W);
    k_check_finite_matrices3<<<B, 256, 0, st>>>(g->d_W, g->d_G, g->d_H, n2, B, flag);
}

/* ============== SOC scaling ============================================== */
/* The SOC can be long (one entry per free variable), so no kernel uses an
 * n-sized shared buffer.  One fixed-size block computes the three scalar
 * reductions and parameters on device; a grid fills wbar/wbar_h and folds
 * every finite check into the same device status.  Only that status crosses
 * to the host, with one synchronization for the complete SOC scaling step. */

/* Compute all SOC scaling reductions and scalar parameters in one device
 * block. This replaces three host-result cuBLAS dots plus two scalar D2H/H2D
 * round trips. params = {inv_sjx, inv_sjs, inv_2gamma, inv_denom, w0+1}. */
__global__ void
k_soc_scaling_params(const double *x, const double *s, int n, double *params, double *soc_scale, int *info)
{
    __shared__ double rxx[256], rss[256], rxs[256];
    int tid = threadIdx.x;
    double xx = 0.0, ss = 0.0, xs = 0.0;
    for (int i = tid; i < n; i += blockDim.x)
    {
        double xv = x[i];
        double sv = s[i];
        xx += xv * xv;
        ss += sv * sv;
        xs += xv * sv;
    }
    rxx[tid] = xx;
    rss[tid] = ss;
    rxs[tid] = xs;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            rxx[tid] += rxx[tid + stride];
            rss[tid] += rss[tid + stride];
            rxs[tid] += rxs[tid + stride];
        }
        __syncthreads();
    }
    if (tid != 0)
        return;
    double x0 = x[0], s0 = s[0];
    /* Fail closed: the fill kernel only runs when every scalar below is valid. */
    *info = 1;
    if (!isfinite(x0) || !isfinite(s0) || !(x0 > 0.0) || !(s0 > 0.0) || !isfinite(rxx[0]) || !isfinite(rss[0]) ||
        !isfinite(rxs[0]))
        return;
    double jx = 2.0 * x0 * x0 - rxx[0];
    double js = 2.0 * s0 * s0 - rss[0];
    if (!(jx > 0.0) || !(js > 0.0) || !isfinite(jx) || !isfinite(js))
        return;
    double sjx = sqrt(jx), sjs = sqrt(js);
    double gamma_arg = (1.0 + rxs[0] / (sjx * sjs)) * 0.5;
    if (!(sjx > 0.0) || !(sjs > 0.0) || !isfinite(sjx) || !isfinite(sjs) || !(gamma_arg > 0.0) || !isfinite(gamma_arg))
        return;
    double inv_sjx = 1.0 / sjx;
    double inv_sjs = 1.0 / sjs;
    double inv_2gamma = 0.5 / sqrt(gamma_arg);
    double wbar0 = (x0 * inv_sjx + s0 * inv_sjs) * inv_2gamma;
    double denom_arg = 2.0 * (wbar0 + 1.0);
    double inv_denom = 1.0 / sqrt(denom_arg);
    double scale = sjx / sjs;
    if (!isfinite(inv_sjx) || !isfinite(inv_sjs) || !isfinite(inv_2gamma) || !isfinite(wbar0) || !(denom_arg > 0.0) ||
        !isfinite(denom_arg) || !(inv_denom > 0.0) || !isfinite(inv_denom) || !(scale > 0.0) || !isfinite(scale))
        return;
    params[0] = inv_sjx;
    params[1] = inv_sjs;
    params[2] = inv_2gamma;
    params[3] = inv_denom;
    params[4] = wbar0 + 1.0;
    *soc_scale = scale;
    *info = 0;
}

__global__ void k_soc_fill_scaling(
    const double *x, const double *s, int n, const double *params, int *info, double *wbar, double *wbar_h)
{
    if (*info != 0)
        return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    double xb = x[i] * params[0];
    double sb = s[i] * params[1];
    double wi = (i == 0 ? xb + sb : xb - sb) * params[2];
    double whi = (i == 0 ? params[4] : wi) * params[3];
    if (!isfinite(xb) || !isfinite(sb) || !isfinite(wi) || !isfinite(whi))
    {
        atomicExch(info, 1);
        return;
    }
    wbar[i] = wi;
    wbar_h[i] = whi;
}

/* SOC: S v = sqrt(soc_scale) * Q_{wbar_h} v = sqrt(soc_scale) * (2 (p.v) p - J v) */
__global__ void k_soc_apply_S(const double *v, int n, const double *wbar_h, const double *soc_scale, double *out)
{
    __shared__ double red[256];
    double fac = sqrt(*soc_scale);
    double partial = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        partial += wbar_h[i] * v[i];
    red[threadIdx.x] = partial;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
            red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    double pv = red[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x)
    {
        double vi = v[i];
        double res;
        if (i == 0)
            res = fac * (2.0 * pv * wbar_h[0] - vi);
        else
            res = fac * (2.0 * pv * wbar_h[i] + vi);
        out[i] = res;
    }
}

int gpu_compute_scaling(gpu_problem_t *P, const double *d_x, const double *d_s)
{
    clear_status(P);
    chainsdp_cone::launch(P->small, chainsdp_cone::scale_t{d_x, d_s}, nullptr, P->d_status + small_slot(P));
    for (int gi = 0; gi < P->n_groups; gi++)
        if (!P->groups[gi].small)
            psd_group_scale_async(&P->groups[gi], d_x, d_s, P->d_status + gi);
    if (P->soc.present)
    {
        const gpu_soc_t *soc = &P->soc;
        int *status = P->d_status + soc_slot(P);
        const double *x = d_x + soc->offset, *s = d_s + soc->offset;
        k_soc_scaling_params<<<1, 256, 0, g_gpu.stream>>>(x, s, soc->n, soc->d_scale_params, soc->d_soc_scale, status);
        k_soc_fill_scaling<<<ceil_div(soc->n, 256), 256, 0, g_gpu.stream>>>(
            x, s, soc->n, soc->d_scale_params, status, soc->d_wbar, soc->d_wbar_h);
        k_soc_apply_S<<<1, 256, 0, g_gpu.stream>>>(s, soc->n, soc->d_wbar_h, soc->d_soc_scale, soc->d_lambda);
    }
    return failed(P);
}

/* ============== apply W^2 ================================================ */

/* out = W V W in every cone of a group. */
static void psd_group_apply_async(gpu_psd_group_t *g, const double *d_v, double *d_out)
{
    const int n = g->n;
    cudaStream_t st = g_gpu.stream;
    const dim3 grid(g->ncones, ceil_div(g->len, 256));
    k_gather_svec_to_mat<<<grid, 256, 0, st>>>(d_v, g->d_offset_x, g->d_wa, n, g->len);
    psd_group_multiply(g, CUBLAS_OP_N, g->d_W, CUBLAS_OP_N, g->d_wa, g->d_wc);
    psd_group_multiply(g, CUBLAS_OP_N, g->d_wc, CUBLAS_OP_N, g->d_W, g->d_wa);
    k_scatter_mat_to_svec<<<grid, 256, 0, st>>>(g->d_wa, g->d_offset_x, d_out, n, g->len);
}

/* SOC: W² v = soc_scale (2 (wbar.v) wbar - J v) where J = diag(1,-I). */
__global__ void k_soc_apply_W2(const double *v, int n, const double *wbar, const double *soc_scale, double *out)
{
    __shared__ double red[256];
    double sc = *soc_scale;
    double partial = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        partial += wbar[i] * v[i];
    red[threadIdx.x] = partial;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
            red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    double wv = red[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x)
    {
        double vi = v[i];
        double res;
        if (i == 0)
            res = sc * (2.0 * wv * wbar[0] - vi);
        else
            res = sc * (2.0 * wv * wbar[i] + vi);
        out[i] = res;
    }
}

void gpu_apply_WtW(gpu_problem_t *P, const double *d_v, double *d_out)
{
    chainsdp_cone::launch(P->small, chainsdp_cone::apply_t{d_v, d_out}, nullptr, nullptr);
    for (int gi = 0; gi < P->n_groups; gi++)
        if (!P->groups[gi].small)
            psd_group_apply_async(&P->groups[gi], d_v, d_out);
    if (P->soc.present)
        k_soc_apply_W2<<<1, 256, 0, g_gpu.stream>>>(
            d_v + P->soc.offset, P->soc.n, P->soc.d_wbar, P->soc.d_soc_scale, d_out + P->soc.offset);
}

/* ============== second-order term ======================================== */

/* C becomes Z with (diag(lambda) Z + Z diag(lambda)) = C + C'. One thread owns
 * each symmetric pair, so that Z is symmetric to the last bit. */
__global__ void k_spectral_divide(double *matrix, const double *eig, int n, int B, int *flag)
{
    int k = blockIdx.x;
    if (k >= B)
        return;
    int t = blockIdx.y * blockDim.x + threadIdx.x;
    if (t >= n * n)
        return;
    int i = t % n;
    int j = t / n;
    if (i < j)
        return;
    double *M = matrix + (size_t)k * n * n;
    const double *ev = eig + (size_t)k * n;
    double cij = M[i + j * n] + M[j + i * n];
    double denom = ev[i] + ev[j];
    double zij = cij / denom;
    if (!(denom > 0.0) || !isfinite(denom) || !isfinite(cij) || !isfinite(zij))
    {
        atomicExch(flag, 1);
        return;
    }
    M[i + j * n] = zij;
    M[j + i * n] = zij;
}

/* Enqueue out = G Z G' for one group, where lambda o Z = P o Q for the scaled
 * directions P = H' DX H and Q = G' DS G. */
static void
psd_group_second_order_async(gpu_psd_group_t *g, const double *d_dx, const double *d_ds, double *d_out, int *flag)
{
    const int n = g->n, B = g->ncones, n2 = g->n2;
    cudaStream_t st = g_gpu.stream;
    const dim3 packed_grid(B, ceil_div(g->len, 256)), dense_grid(B, ceil_div(n2, 256));
    k_gather_svec_to_mat<<<packed_grid, 256, 0, st>>>(d_dx, g->d_offset_x, g->d_wa, n, g->len);
    psd_group_multiply(g, CUBLAS_OP_N, g->d_wa, CUBLAS_OP_N, g->d_H, g->d_wc);
    psd_group_multiply(g, CUBLAS_OP_T, g->d_H, CUBLAS_OP_N, g->d_wc, g->d_wd);
    k_gather_svec_to_mat<<<packed_grid, 256, 0, st>>>(d_ds, g->d_offset_x, g->d_wb, n, g->len);
    psd_group_multiply(g, CUBLAS_OP_N, g->d_wb, CUBLAS_OP_N, g->d_G, g->d_wc);
    psd_group_multiply(g, CUBLAS_OP_T, g->d_G, CUBLAS_OP_N, g->d_wc, g->d_we);
    psd_group_multiply(g, CUBLAS_OP_N, g->d_wd, CUBLAS_OP_N, g->d_we, g->d_wa);
    k_spectral_divide<<<dense_grid, 256, 0, st>>>(g->d_wa, g->d_lambda, n, B, flag);
    psd_group_multiply(g, CUBLAS_OP_N, g->d_G, CUBLAS_OP_N, g->d_wa, g->d_wb);
    psd_group_multiply(g, CUBLAS_OP_N, g->d_wb, CUBLAS_OP_T, g->d_G, g->d_wc);
    k_check_finite_matrices3<<<B, 256, 0, st>>>(g->d_wc, nullptr, nullptr, n2, B, flag);
    k_scatter_mat_to_svec_checked<<<packed_grid, 256, 0, st>>>(g->d_wc, g->d_offset_x, d_out, n, g->len, flag);
}

/* SOC: S^{-1} v = (1/sqrt(soc_scale)) * Q_{J wbar_h} v
 *  with J wbar_h = (wbar_h[0], -wbar_h[1..]). */
__global__ void k_soc_apply_Si(const double *v, int n, const double *wbar_h, const double *soc_scale, double *out)
{
    __shared__ double red[256];
    double fac = 1.0 / sqrt(*soc_scale);
    double partial = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
    {
        double term = wbar_h[i] * v[i];
        partial += (i == 0) ? term : -term;
    }
    red[threadIdx.x] = partial;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
            red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    double jpv = red[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x)
    {
        double vi = v[i];
        double pi = (i == 0) ? wbar_h[0] : -wbar_h[i];
        double res;
        if (i == 0)
            res = fac * (2.0 * jpv * pi - vi);
        else
            res = fac * (2.0 * jpv * pi + vi);
        out[i] = res;
    }
}

__global__ void k_soc_jordan(const double *a, const double *b, int n, double *out)
{
    __shared__ double red[256];
    double partial = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        partial += a[i] * b[i];
    red[threadIdx.x] = partial;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
            red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        out[0] = red[0];
    double a0 = a[0], b0 = b[0];
    for (int i = 1 + threadIdx.x; i < n; i += blockDim.x)
        out[i] = a0 * b[i] + b0 * a[i];
}

__device__ static inline double
scaled_ratio_product_device(double value, double numerator_scale, double denominator_scale)
{
    if (value == 0.0 || numerator_scale == 0.0)
        return 0.0;
    int ev = 0, en = 0, ed = 0;
    double mv = frexp(value, &ev);
    double mn = frexp(numerator_scale, &en);
    double md = frexp(denominator_scale, &ed);
    return scalbn((mv * mn) / md, ev + en - ed);
}

/* SOC arrowhead solve for lambda=(a,u), rhs=(b,v), each of n entries.  Both vectors are first
 * normalized independently; this avoids overflow/underflow in a*a, u'u,
 * a*b, and u'v. */
__global__ void k_soc_jordan_inverse(const double *lambda, const double *rhs, int n, double *out, int *info)
{
    __shared__ double red_a[256], red_b[256];
    __shared__ double lambda_scale, rhs_scale, z0_scaled;
    __shared__ int input_invalid, params_valid, solve_valid, output_invalid;
    int tid = threadIdx.x;
    if (tid == 0)
        input_invalid = 0;
    __syncthreads();

    int local_valid = 1;
    double lmax = 0.0, rmax = 0.0;
    for (int i = tid; i < n; i += blockDim.x)
    {
        double li = lambda[i], ri = rhs[i];
        if (!isfinite(li) || !isfinite(ri))
        {
            local_valid = 0;
        }
        else
        {
            lmax = fmax(lmax, fabs(li));
            rmax = fmax(rmax, fabs(ri));
        }
    }
    if (!local_valid)
        atomicExch(&input_invalid, 1);
    red_a[tid] = lmax;
    red_b[tid] = rmax;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            red_a[tid] = fmax(red_a[tid], red_a[tid + stride]);
            red_b[tid] = fmax(red_b[tid], red_b[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0)
    {
        lambda_scale = red_a[0];
        rhs_scale = red_b[0];
        params_valid = input_invalid == 0 && lambda_scale > 0.0 && isfinite(lambda_scale) && isfinite(rhs_scale);
    }
    __syncthreads();

    double u2 = 0.0, uv = 0.0;
    if (params_valid)
    {
        for (int i = 1 + tid; i < n; i += blockDim.x)
        {
            double ui = lambda[i] / lambda_scale;
            double vi = rhs_scale > 0.0 ? rhs[i] / rhs_scale : 0.0;
            u2 += ui * ui;
            uv += ui * vi;
        }
    }
    red_a[tid] = u2;
    red_b[tid] = uv;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            red_a[tid] += red_a[tid + stride];
            red_b[tid] += red_b[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0)
    {
        solve_valid = 0;
        output_invalid = 0;
        if (params_valid)
        {
            double a = lambda[0] / lambda_scale;
            double b = rhs_scale > 0.0 ? rhs[0] / rhs_scale : 0.0;
            double unorm = sqrt(red_a[0]);
            double det = (a - unorm) * (a + unorm);
            double numer = a * b - red_b[0];
            double z0 = numer / det;
            if (a > unorm && det > 0.0 && isfinite(red_a[0]) && isfinite(red_b[0]) && isfinite(unorm) &&
                isfinite(det) && isfinite(numer) && isfinite(z0))
            {
                z0_scaled = z0;
                solve_valid = 1;
            }
        }
    }
    __syncthreads();

    if (solve_valid)
    {
        double a = lambda[0] / lambda_scale;
        if (tid == 0)
        {
            double z0 = scaled_ratio_product_device(z0_scaled, rhs_scale, lambda_scale);
            if (!isfinite(z0))
                atomicExch(&output_invalid, 1);
            else
                out[0] = z0;
        }
        for (int i = 1 + tid; i < n; i += blockDim.x)
        {
            double ui = lambda[i] / lambda_scale;
            double vi = rhs_scale > 0.0 ? rhs[i] / rhs_scale : 0.0;
            double zi_scaled = (vi - ui * z0_scaled) / a;
            double zi = scaled_ratio_product_device(zi_scaled, rhs_scale, lambda_scale);
            if (!isfinite(zi))
                atomicExch(&output_invalid, 1);
            else
                out[i] = zi;
        }
    }
    __syncthreads();
    if (tid == 0)
        *info = solve_valid && !output_invalid ? 0 : 1;
}

int gpu_second_order_term(gpu_problem_t *P, const double *d_dx, const double *d_ds, double *d_out)
{
    clear_status(P);
    chainsdp_cone::launch(
        P->small, chainsdp_cone::second_order_t{d_dx, d_ds, d_out}, nullptr, P->d_status + small_slot(P));
    for (int gi = 0; gi < P->n_groups; gi++)
        if (!P->groups[gi].small)
            psd_group_second_order_async(&P->groups[gi], d_dx, d_ds, d_out, P->d_status + gi);
    if (P->soc.present)
    {
        const gpu_soc_t *soc = &P->soc;
        const int n = soc->n;
        double *p = soc->d_work, *q = p + n, *product = q + n, *z = product + n;
        k_soc_apply_Si<<<1, 256, 0, g_gpu.stream>>>(d_dx + soc->offset, n, soc->d_wbar_h, soc->d_soc_scale, p);
        k_soc_apply_S<<<1, 256, 0, g_gpu.stream>>>(d_ds + soc->offset, n, soc->d_wbar_h, soc->d_soc_scale, q);
        k_soc_jordan<<<1, 256, 0, g_gpu.stream>>>(p, q, n, product);
        k_soc_jordan_inverse<<<1, 256, 0, g_gpu.stream>>>(soc->d_lambda, product, n, z, P->d_status + soc_slot(P));
        k_soc_apply_S<<<1, 256, 0, g_gpu.stream>>>(z, n, soc->d_wbar_h, soc->d_soc_scale, d_out + soc->offset);
    }
    return failed(P);
}

/* ============== cone inverse ============================================= */

/* PSD: M = unsvec(v). M_inv = chol⁻¹  (potrf then potri). Then svec. */
/* Enqueue the inverse for one PSD size group.  As with scaling, the flag is the
 * cumulative device-side contract for the complete pipeline; the public cone
 * operation reads every group flag with one host synchronization. */
static void psd_group_inverse_async(gpu_psd_group_t *g, const double *d_v, double *d_out, int *flag)
{
    int n = g->n, B = g->ncones, n2 = g->n2;
    cudaStream_t st = g_gpu.stream;
    dim3 grid(B, ceil_div(g->len, 256));
    k_gather_svec_to_mat<<<grid, 256, 0, st>>>(d_v, g->d_offset_x, g->d_wa, n, g->len);
    CUSOLVER_CHECK(cusolverDnDpotrfBatched(g_gpu.cusolver, CUBLAS_FILL_MODE_LOWER, n, g->d_wa_ptrs, n, g->d_info, B));
    k_check_solver_info<<<ceil_div(B, 256), 256, 0, st>>>(g->d_info, B, flag);
    /* potriBatched isn't exposed; instead solve A X = I via two batched trsms.
     * Set d_wb = I (batched). X = solve(A^T, solve(A, I))  with A = L. */
    CUDA_CHECK(cudaMemsetAsync(g->d_wb, 0, (size_t)B * n2 * sizeof(double), st));
    {
        dim3 grid2(B, ceil_div(n, 64));
        k_set_batched_identity<<<grid2, 64, 0, st>>>(g->d_wb, n);
    }
    /* d_wb = L^{-1} I (left, lower, no_trans) */
    double one = 1.0;
    CUBLAS_CHECK(cublasDtrsmBatched(g_gpu.cublas,
                                    CUBLAS_SIDE_LEFT,
                                    CUBLAS_FILL_MODE_LOWER,
                                    CUBLAS_OP_N,
                                    CUBLAS_DIAG_NON_UNIT,
                                    n,
                                    n,
                                    &one,
                                    g->d_wa_ptrs,
                                    n,
                                    g->d_wb_ptrs,
                                    n,
                                    B));
    /* d_wb = L^{-T} (L^{-1} I) (left, lower, trans) */
    CUBLAS_CHECK(cublasDtrsmBatched(g_gpu.cublas,
                                    CUBLAS_SIDE_LEFT,
                                    CUBLAS_FILL_MODE_LOWER,
                                    CUBLAS_OP_T,
                                    CUBLAS_DIAG_NON_UNIT,
                                    n,
                                    n,
                                    &one,
                                    g->d_wa_ptrs,
                                    n,
                                    g->d_wb_ptrs,
                                    n,
                                    B));
    k_check_finite_matrices3<<<B, 256, 0, st>>>(g->d_wb, nullptr, nullptr, n2, B, flag);
    /* d_wb is the inverse — symmetric. Pack to svec. */
    k_scatter_mat_to_svec<<<grid, 256, 0, st>>>(g->d_wb, g->d_offset_x, d_out, n, g->len);
}

/* SOC inverse: one full block reduces the Jordan determinant and writes the
 * result; the SOC can have tens of thousands of entries. */
__global__ void k_soc_inverse(const double *v, int n, double *out, int *info)
{
    __shared__ double reduction[256];
    __shared__ double determinant;
    __shared__ int valid;
    int tid = threadIdx.x;
    if (tid == 0)
        *info = 0;
    /* Block-parallel reduction: jd = v[0]^2 - sum_{i>=1} v[i]^2. */
    double partial = 0;
    if (tid == 0)
        partial = v[0] * v[0];
    for (int i = 1 + tid; i < n; i += blockDim.x)
    {
        partial -= v[i] * v[i];
    }
    reduction[tid] = partial;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
            reduction[tid] += reduction[tid + stride];
        __syncthreads();
    }
    if (tid == 0)
    {
        determinant = reduction[0];
        valid = determinant > 0.0 && isfinite(determinant);
        if (!valid)
            *info = 1;
    }
    __syncthreads();
    if (!valid)
        return;
    const double jd = determinant;
    /* Parallel write */
    if (tid == 0)
    {
        double value = v[0] / jd;
        if (!isfinite(value))
            atomicExch(info, 1);
        else
            out[0] = value;
    }
    for (int i = 1 + tid; i < n; i += blockDim.x)
    {
        double value = -v[i] / jd;
        if (!isfinite(value))
            atomicExch(info, 1);
        else
            out[i] = value;
    }
}

int gpu_cone_inverse(gpu_problem_t *P, const double *d_v, double *d_out)
{
    clear_status(P);
    chainsdp_cone::launch(P->small, chainsdp_cone::inverse_t{d_v, d_out}, nullptr, P->d_status + small_slot(P));
    for (int gi = 0; gi < P->n_groups; gi++)
        if (!P->groups[gi].small)
            psd_group_inverse_async(&P->groups[gi], d_v, d_out, P->d_status + gi);
    if (P->soc.present)
        k_soc_inverse<<<1, 256, 0, g_gpu.stream>>>(
            d_v + P->soc.offset, P->soc.n, d_out + P->soc.offset, P->d_status + soc_slot(P));
    return failed(P);
}

/* ============== max step ================================================= */

/* PSD max step (per cone): potrf(X) then T = Lx^{-1} ΔX Lx^{-T}; smallest eig.
 * Step = -1/min(eig) if min<0 else +inf, with batched routines per group and a
 * minimum over the cones. */
static void psd_group_max_step_async(gpu_psd_group_t *g, const double *d_x, const double *d_dx, double *step, int *flag)
{
    int n = g->n, B = g->ncones;
    cudaStream_t st = g_gpu.stream;
    double *base = g->d_wa;
    double **base_ptrs = g->d_wa_ptrs;
    dim3 grid(B, ceil_div(g->len, 256));
    k_gather_svec_to_mat<<<grid, 256, 0, st>>>(d_x, g->d_offset_x, base, n, g->len);
    CUSOLVER_CHECK(cusolverDnDpotrfBatched(g_gpu.cusolver, CUBLAS_FILL_MODE_LOWER, n, base_ptrs, n, g->d_info, B));
    k_check_solver_info<<<ceil_div(B, 256), 256, 0, st>>>(g->d_info, B, flag);
    dim3 g2(B, ceil_div(n, 64));
    k_zero_upper_tri<<<g2, 64, 0, st>>>(base, n);
    k_gather_svec_to_mat<<<grid, 256, 0, st>>>(d_dx, g->d_offset_x, g->d_wb, n, g->len);
    /* d_wb := Lx^{-1} * d_wb  (left, lower, no_trans) */
    double one = 1.0;
    CUBLAS_CHECK(cublasDtrsmBatched(g_gpu.cublas,
                                    CUBLAS_SIDE_LEFT,
                                    CUBLAS_FILL_MODE_LOWER,
                                    CUBLAS_OP_N,
                                    CUBLAS_DIAG_NON_UNIT,
                                    n,
                                    n,
                                    &one,
                                    base_ptrs,
                                    n,
                                    g->d_wb_ptrs,
                                    n,
                                    B));
    /* d_wb := d_wb * Lx^{-T}  (right, lower, trans) */
    CUBLAS_CHECK(cublasDtrsmBatched(g_gpu.cublas,
                                    CUBLAS_SIDE_RIGHT,
                                    CUBLAS_FILL_MODE_LOWER,
                                    CUBLAS_OP_T,
                                    CUBLAS_DIAG_NON_UNIT,
                                    n,
                                    n,
                                    &one,
                                    base_ptrs,
                                    n,
                                    g->d_wb_ptrs,
                                    n,
                                    B));
    if (n <= CHAINSDP_GPU_TRIDIAGONAL_STEP_MAX_ORDER)
    {
        const int threads = std::min(ceil_div(n, 32) * 32, 256);
        k_step_from_matrix<<<B, threads, 3 * n * sizeof(double), st>>>(g->d_wb, n, g->d_step);
    }
    else
    {
        psd_group_eigen(g, CUSOLVER_EIG_MODE_NOVECTOR, g->d_wb, flag);
        k_step_from_lam<<<ceil_div(B, 256), 256, 0, st>>>(g->d_eig, n, B, g->d_step);
    }
    k_min_reduce<<<1, 1024, 0, st>>>(g->d_step, B, step);
}

/* SOC max step (closed-form). A full block performs the three reductions; the
 * scalar quadratic is solved by thread zero. */
__global__ void k_soc_max_step(const double *x, const double *dx, int n, double *out)
{
    __shared__ double normalizers[256], ra[256], rb[256], rc[256];
    const int tid = threadIdx.x;
    double maximum = 0.0;
    for (int i = tid; i < n; i += 256)
    {
        const double xv = x[i], dv = dx[i];
        if (!isfinite(xv) || !isfinite(dv))
            maximum = INFINITY;
        else
            maximum = fmax(maximum, fmax(fabs(xv), fabs(dv)));
    }
    normalizers[tid] = maximum;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1)
    {
        if (tid < stride)
            normalizers[tid] = fmax(normalizers[tid], normalizers[tid + stride]);
        __syncthreads();
    }
    const double scale = normalizers[0];
    if (!(scale > 0.0) || !isfinite(scale))
    {
        if (tid == 0)
            *out = 0.0;
        return;
    }
    const double x0 = x[0] / scale, d0 = dx[0] / scale;
    double pa = tid == 0 ? d0 * d0 : 0.0;
    double pb = tid == 0 ? x0 * d0 : 0.0;
    double pc = tid == 0 ? x0 * x0 : 0.0;
    for (int i = 1 + tid; i < n; i += 256)
    {
        const double xv = x[i] / scale, dv = dx[i] / scale;
        pa -= dv * dv;
        pb -= xv * dv;
        pc -= xv * xv;
    }
    ra[tid] = pa;
    rb[tid] = pb;
    rc[tid] = pc;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1)
    {
        if (tid < stride)
        {
            ra[tid] += ra[tid + stride];
            rb[tid] += rb[tid + stride];
            rc[tid] += rc[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0)
        *out = chainsdp_gpu_soc_step_boundary_v1(ra[0], 2.0 * rb[0], rc[0], x0, d0) * CHAINSDP_GPU_SOC_STEP_MARGIN;
}

double gpu_max_step(gpu_problem_t *P, const double *d_x, const double *d_dx)
{
    const size_t steps_bytes = (size_t)P->n_slots * sizeof(double);
    clear_status(P);
    /* 1e306 in every slot: the kernels of the small blocks lower theirs, and some slots have no cone. */
    CUDA_CHECK(cudaMemsetAsync(P->d_step, 0x7f, steps_bytes, g_gpu.stream));
    chainsdp_cone::launch(
        P->small, chainsdp_cone::max_step_t{d_x, d_dx}, P->d_step + small_slot(P), P->d_status + small_slot(P));
    for (int gi = 0; gi < P->n_groups; gi++)
        if (!P->groups[gi].small)
            psd_group_max_step_async(&P->groups[gi], d_x, d_dx, P->d_step + gi, P->d_status + gi);
    if (P->soc.present)
        k_soc_max_step<<<1, 256, 0, g_gpu.stream>>>(
            d_x + P->soc.offset, d_dx + P->soc.offset, P->soc.n, P->d_step + soc_slot(P));
    CUDA_CHECK(cudaMemcpyAsync(P->h_step, P->d_step, steps_bytes, cudaMemcpyDeviceToHost, g_gpu.stream));
    if (failed(P))
        return 0.0;
    double smallest = 1e30;
    for (int slot = 0; slot < P->n_slots; slot++)
    {
        const double step = P->h_step[slot];
        if (!isfinite(step) || step < 0.0)
            return 0.0;
        smallest = fmin(smallest, step);
    }
    return smallest;
}
