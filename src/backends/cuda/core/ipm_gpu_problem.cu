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

/* The GPU problem, built from the host ipm_problem_t of build_ipm_problem()
 * (src/model/ipm_problem.c): it groups the PSD cones by order (ipm_psd_groups.hpp),
 * for the kernels of the small ones (ipm_gpu_cone_small.cuh) and the batched
 * cuBLAS/cuSOLVER routines, uploads A and A^T in CSR (for cuSPARSE), b, c and
 * the cone metadata, and allocates each group's scaling matrices and scratch,
 * which gpu_compute_scaling fills. It also owns the global CUDA handles. */

#include "cuda_helpers.cuh"
#include "ipm_gpu_cone_small.cuh"
#include "ipm_gpu_internal.cuh"
#include "ipm_psd_groups.hpp"
#include "ipm_solve.h"
#include "ipm_types.h"
#include "parameters.h"
#include <algorithm>
#include <mutex>
#include <vector>
#include <stdlib.h>
#include <string.h>

/* ============== global handles =========================================== */

gpu_handles_t g_gpu = {0, 0, 0, 0, -1};

static std::recursive_mutex &gpu_context_mutex(void)
{
    static std::recursive_mutex mutex;
    return mutex;
}

void gpu_context_lock(void)
{
    gpu_context_mutex().lock();
}
void gpu_context_unlock(void)
{
    gpu_context_mutex().unlock();
}

static int gpu_handles_any_locked(void)
{
    return g_gpu.cublas || g_gpu.cusolver || g_gpu.cusparse || g_gpu.stream;
}

static int gpu_handles_ready_locked(void)
{
    return g_gpu.cublas && g_gpu.cusolver && g_gpu.cusparse && g_gpu.stream && g_gpu.device >= 0;
}

/* Caller holds gpu_context_mutex().  Restore the caller's current device after
 * destroying a context bound to another device so gpu_handles_init() can
 * immediately rebuild there. */
static void gpu_handles_destroy_locked(void)
{
    int restore_device = -1;
    CUDA_CHECK(cudaGetDevice(&restore_device));
    const int context_device = g_gpu.device;

    if (context_device >= 0 && restore_device != context_device)
        CUDA_CHECK(cudaSetDevice(context_device));
    if (g_gpu.stream)
        CUDA_CHECK(cudaStreamSynchronize(g_gpu.stream));
    if (g_gpu.cusparse)
        CUSPARSE_CHECK(cusparseDestroy(g_gpu.cusparse));
    if (g_gpu.cusolver)
        CUSOLVER_CHECK(cusolverDnDestroy(g_gpu.cusolver));
    if (g_gpu.cublas)
        CUBLAS_CHECK(cublasDestroy(g_gpu.cublas));
    if (g_gpu.stream)
        CUDA_CHECK(cudaStreamDestroy(g_gpu.stream));

    g_gpu.cublas = 0;
    g_gpu.cusolver = 0;
    g_gpu.cusparse = 0;
    g_gpu.stream = 0;
    g_gpu.device = -1;

    if (context_device >= 0 && restore_device != context_device)
        CUDA_CHECK(cudaSetDevice(restore_device));
}

void gpu_handles_init(void)
{
    gpu_context_guard_t context_guard;
    int current_device = -1;
    CUDA_CHECK(cudaGetDevice(&current_device));
    if (gpu_handles_ready_locked() && g_gpu.device == current_device)
        return;

    /* Top-level solve calls retain the same recursive lock for
     * the full lifetime of their device objects, so a device mismatch here means
     * the previous operation is complete and only the cached handles remain.
     * Tear those down on their owning device, restore current_device, and rebuild
     * instead of terminating the embedding process.  The same path also cleans
     * up any partially initialized handle set. */
    if (gpu_handles_any_locked() || g_gpu.device >= 0)
        gpu_handles_destroy_locked();

    CUDA_CHECK(cudaStreamCreate(&g_gpu.stream));
    CUBLAS_CHECK(create_handle(&g_gpu.cublas));
    CUBLAS_CHECK(cublasSetStream(g_gpu.cublas, g_gpu.stream));
    CUSOLVER_CHECK(create_handle(&g_gpu.cusolver));
    CUSOLVER_CHECK(cusolverDnSetStream(g_gpu.cusolver, g_gpu.stream));
    CUSPARSE_CHECK(cusparseCreate(&g_gpu.cusparse));
    CUSPARSE_CHECK(cusparseSetStream(g_gpu.cusparse, g_gpu.stream));
    g_gpu.device = current_device;
}

void gpu_handles_destroy(void)
{
    gpu_context_guard_t context_guard;
    if (gpu_handles_any_locked() || g_gpu.device >= 0)
        gpu_handles_destroy_locked();
}

/* ============== upload helpers =========================================== */

template <typename T> static T *upload(const T *src, size_t n)
{
    T *d = nullptr;
    /* cudaMalloc(ptr, 0) is an error.  Empty sparse matrices are valid input, so
     * keep descriptors backed by a one-element allocation and skip the copy. */
    size_t alloc_n = n > 0 ? n : 1;
    CUDA_CHECK(cudaMalloc(&d, alloc_n * sizeof(T)));
    if (n > 0)
    {
        CUDA_CHECK(cudaMemcpy(d, src, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    return d;
}

/* ============== build gpu_problem ======================================== */

static void psd_group_alloc(gpu_psd_group_t *g)
{
    const int B = g->ncones, n2 = g->n2;
    const size_t matrix_elems = (size_t)B * n2;
    const size_t eig_elems = (size_t)B * g->n;
    const size_t scaling_elems = 3 * matrix_elems + eig_elems;
    const size_t work_elems = g->small ? 0 : 5 * matrix_elems + eig_elems;
    CUDA_CHECK(cudaMalloc(&g->d_W, (scaling_elems + work_elems) * sizeof(double)));
    g->d_G = g->d_W + matrix_elems;
    g->d_H = g->d_G + matrix_elems;
    g->d_lambda = g->d_H + matrix_elems;
    if (g->small)
        return;
    g->d_wa = g->d_lambda + eig_elems;
    g->d_wb = g->d_wa + matrix_elems;
    g->d_wc = g->d_wb + matrix_elems;
    g->d_wd = g->d_wc + matrix_elems;
    g->d_we = g->d_wd + matrix_elems;
    g->d_eig = g->d_we + matrix_elems;
    CUDA_CHECK(cudaMalloc(&g->d_info, (size_t)B * sizeof(int)));
    /* build batched pointer arrays */
    std::vector<double *> pointers;
    for (double *matrices : {g->d_G, g->d_wa, g->d_wb})
        for (int k = 0; k < B; k++)
            pointers.push_back(matrices + (size_t)k * n2);
    g->d_G_ptrs = upload(pointers.data(), pointers.size());
    g->d_wa_ptrs = g->d_G_ptrs + B;
    g->d_wb_ptrs = g->d_wa_ptrs + B;
    CUSOLVER_CHECK(cusolverDnCreateParams(&g->eig_params));
    for (cusolverEigMode_t mode : {CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_MODE_NOVECTOR})
    {
        size_t d_bytes = 0, h_bytes = 0;
        CUSOLVER_CHECK(cusolverDnXsyevBatched_bufferSize(g_gpu.cusolver,
                                                         g->eig_params,
                                                         mode,
                                                         CUBLAS_FILL_MODE_LOWER,
                                                         g->n,
                                                         CUDA_R_64F,
                                                         g->d_wd,
                                                         g->n,
                                                         CUDA_R_64F,
                                                         g->d_eig,
                                                         CUDA_R_64F,
                                                         &d_bytes,
                                                         &h_bytes,
                                                         B));
        g->d_eig_bytes = std::max(g->d_eig_bytes, d_bytes);
        g->h_eig_bytes = std::max(g->h_eig_bytes, h_bytes);
    }
    CUDA_CHECK(cudaMalloc(&g->d_eig_work, std::max(g->d_eig_bytes, (size_t)1)));
    g->h_eig_work = malloc(std::max(g->h_eig_bytes, (size_t)1));
    CUDA_CHECK(cudaMalloc(&g->d_step, (size_t)B * sizeof(double)));
}

static void psd_group_free(gpu_psd_group_t *g)
{
    cudaFree(g->d_offset_x);
    cudaFree(g->d_W);
    if (g->small)
        return;
    cudaFree(g->d_info);
    cudaFree(g->d_G_ptrs);
    cudaFree(g->d_eig_work);
    cudaFree(g->d_step);
    free(g->h_eig_work);
    cusolverDnDestroyParams(g->eig_params);
}

gpu_problem_t *gpu_problem_build(const chainsdp_problem_t *prob)
{
    gpu_handles_init();
    ipm_problem_t *P = build_ipm_problem(prob);
    if (!P)
        return nullptr;
    if (P->m <= 0 || P->total_dim <= 0 || P->n_cones <= 0)
    {
        fprintf(stderr,
                "[gpu] error: empty or invalid problem (m=%d, cone dimension %d, %d cones)\n",
                P->m,
                P->total_dim,
                P->n_cones);
        free_ipm_problem(P);
        return nullptr;
    }

    gpu_problem_t *G = (gpu_problem_t *)calloc(1, sizeof(gpu_problem_t));
    G->m = P->m;
    G->total_dim = P->total_dim;
    G->n_cones = P->n_cones;
    /* The CPU container is temporary, while the GPU problem needs cone metadata
     * for its full lifetime.  Move the allocation instead of copying it only to
     * free the original at the end of this function. */
    G->h_cones = P->cones;
    G->norm_b = P->norm_b;
    G->norm_c = P->norm_c;

    /* ---- PSD cones in groups of one order ---- */
    const chainsdp::PsdGroups psd_groups = chainsdp::group_psd_cones(*P);
    const int ngroups = psd_groups.count();
    G->n_groups = ngroups;
    G->groups = (gpu_psd_group_t *)calloc((size_t)(ngroups > 0 ? ngroups : 1), sizeof(gpu_psd_group_t));
    G->cone_group = (int *)malloc((size_t)P->n_cones * sizeof(int));
    G->cone_slot = (int *)malloc((size_t)P->n_cones * sizeof(int));
    for (int gi = 0; gi < ngroups; gi++)
    {
        const int *members = psd_groups.members.data() + psd_groups.start[gi];
        gpu_psd_group_t *g = &G->groups[gi];
        g->n = P->cones[members[0]].n;
        g->len = ipm_svec_len(g->n);
        g->n2 = g->n * g->n;
        g->small = g->n <= CHAINSDP_GPU_SMALL_CONE_MAX_ORDER;
        g->ncones = psd_groups.start[gi + 1] - psd_groups.start[gi];
        std::vector<int> offsets(g->ncones);
        for (int slot = 0; slot < g->ncones; slot++)
        {
            offsets[slot] = P->cones[members[slot]].offset;
            G->cone_group[members[slot]] = gi;
            G->cone_slot[members[slot]] = slot;
        }
        g->d_offset_x = upload(offsets.data(), g->ncones);
        psd_group_alloc(g);
    }

    /* ---- SOC cone (at most one) ---- */
    G->soc.present = 0;
    for (int k = 0; k < P->n_cones; k++)
    {
        if (P->cones[k].kind == IPM_CONE_SOC)
        {
            G->soc.present = 1;
            G->soc.offset = P->cones[k].offset;
            G->soc.n = P->cones[k].n;
            CUDA_CHECK(cudaMalloc(&G->soc.d_wbar, (size_t)G->soc.n * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&G->soc.d_wbar_h, (size_t)G->soc.n * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&G->soc.d_soc_scale, sizeof(double)));
            CUDA_CHECK(cudaMalloc(&G->soc.d_lambda, (size_t)G->soc.n * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&G->soc.d_work, 4 * (size_t)G->soc.n * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&G->soc.d_scale_params, 5 * sizeof(double)));
            G->cone_group[k] = -1;
            G->cone_slot[k] = 0;
            break;
        }
    }
    G->small = chainsdp_cone::create(G->groups, G->n_groups);
    G->n_slots = small_slot(G) + 1;
    CUDA_CHECK(cudaMalloc(&G->d_status, (size_t)G->n_slots * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&G->d_step, (size_t)G->n_slots * sizeof(double)));
    CUDA_CHECK(cudaHostAlloc(&G->h_status, (size_t)G->n_slots * sizeof(int), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&G->h_step, (size_t)G->n_slots * sizeof(double), cudaHostAllocDefault));

    /* ---- upload A (CSR), A^T (CSR), b, c ---- */
    const chainsdp_csr_matrix_t *A = P->A;
    G->A_nnz = A->num_nonzeros;
    /* The Schur setup needs a host copy of A: take over the one
     * build_ipm_problem() made instead of copying it. */
    G->h_A_rowptr = A->row_ptr;
    G->h_A_colind = A->col_ind;
    G->h_A_val = A->val;
    G->d_A_rowptr = upload(A->row_ptr, A->num_rows + 1);
    G->d_A_colind = upload(A->col_ind, A->num_nonzeros);
    G->d_A_val = upload(A->val, A->num_nonzeros);
    /* build_ipm_problem() also built A^T in CSR; upload it directly (P owns it
     * until free_ipm_problem(P) below). */
    const chainsdp_csr_matrix_t *At = P->At;
    G->d_At_rowptr = upload(At->row_ptr, At->num_rows + 1);
    G->d_At_colind = upload(At->col_ind, At->num_nonzeros);
    G->d_At_val = upload(At->val, At->num_nonzeros);
    G->d_b = upload(P->b, P->m);
    G->d_c = upload(P->c, P->total_dim);

    /* ---- cuSPARSE descriptors for matvec ---- */
    CUSPARSE_CHECK(cusparseCreateCsr(&G->A_desc,
                                     P->m,
                                     P->total_dim,
                                     A->num_nonzeros,
                                     G->d_A_rowptr,
                                     G->d_A_colind,
                                     G->d_A_val,
                                     CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO,
                                     CUDA_R_64F));
    CUSPARSE_CHECK(cusparseCreateCsr(&G->At_desc,
                                     P->total_dim,
                                     P->m,
                                     At->num_nonzeros,
                                     G->d_At_rowptr,
                                     G->d_At_colind,
                                     G->d_At_val,
                                     CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO,
                                     CUDA_R_64F));
    /* Dense-vector descriptors only store a pointer; update it before each SpMV.
     * Buffer size depends on matrix/algorithm, not on the vector values, so query
     * once. Keep a persistent workspace per sparse descriptor: cuSPARSE CSR
     * SpMV retains analysis state in that storage, and interleaving A/At with
     * one shared buffer can silently invalidate the other matrix's matvec. */
    CUSPARSE_CHECK(cusparseCreateDnVec(&G->A_x_desc, P->total_dim, G->d_c, CUDA_R_64F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&G->A_y_desc, P->m, G->d_b, CUDA_R_64F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&G->At_y_desc, P->m, G->d_b, CUDA_R_64F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&G->At_x_desc, P->total_dim, G->d_c, CUDA_R_64F));
    double alpha = 1.0, beta = 0.0;
    size_t need_A = 0, need_At = 0;
    CUSPARSE_CHECK(cusparseSpMV_bufferSize(g_gpu.cusparse,
                                           CUSPARSE_OPERATION_NON_TRANSPOSE,
                                           &alpha,
                                           G->A_desc,
                                           G->A_x_desc,
                                           &beta,
                                           G->A_y_desc,
                                           CUDA_R_64F,
                                           CUSPARSE_SPMV_CSR_ALG2,
                                           &need_A));
    CUSPARSE_CHECK(cusparseSpMV_bufferSize(g_gpu.cusparse,
                                           CUSPARSE_OPERATION_NON_TRANSPOSE,
                                           &alpha,
                                           G->At_desc,
                                           G->At_y_desc,
                                           &beta,
                                           G->At_x_desc,
                                           CUDA_R_64F,
                                           CUSPARSE_SPMV_CSR_ALG2,
                                           &need_At));
    if (need_A > 0)
        CUDA_CHECK(cudaMalloc(&G->d_spmv_buf_A, need_A));
    if (need_At > 0)
        CUDA_CHECK(cudaMalloc(&G->d_spmv_buf_At, need_At));

    /* G now owns these allocations; prevent free_ipm_problem() from releasing
     * them with the rest of the temporary CPU representation. */
    P->cones = nullptr;
    P->A->row_ptr = nullptr;
    P->A->col_ind = nullptr;
    P->A->val = nullptr;
    free_ipm_problem(P);
    return G;
}

void gpu_problem_release_host_csr(gpu_problem_t *G)
{
    if (!G)
        return;
    free(G->h_A_rowptr);
    free(G->h_A_colind);
    free(G->h_A_val);
    G->h_A_rowptr = nullptr;
    G->h_A_colind = nullptr;
    G->h_A_val = nullptr;
}

void gpu_problem_free(gpu_problem_t *G)
{
    if (!G)
        return;
    cusparseDestroySpMat(G->A_desc);
    cusparseDestroySpMat(G->At_desc);
    cusparseDestroyDnVec(G->A_x_desc);
    cusparseDestroyDnVec(G->A_y_desc);
    cusparseDestroyDnVec(G->At_y_desc);
    cusparseDestroyDnVec(G->At_x_desc);
    cudaFree(G->d_spmv_buf_A);
    cudaFree(G->d_spmv_buf_At);
    cudaFree(G->d_A_rowptr);
    cudaFree(G->d_A_colind);
    cudaFree(G->d_A_val);
    cudaFree(G->d_At_rowptr);
    cudaFree(G->d_At_colind);
    cudaFree(G->d_At_val);
    cudaFree(G->d_b);
    cudaFree(G->d_c);
    if (G->soc.present)
    {
        cudaFree(G->soc.d_wbar);
        cudaFree(G->soc.d_wbar_h);
        cudaFree(G->soc.d_soc_scale);
        cudaFree(G->soc.d_lambda);
        cudaFree(G->soc.d_work);
        cudaFree(G->soc.d_scale_params);
    }
    cudaFree(G->d_status);
    cudaFree(G->d_step);
    cudaFreeHost(G->h_status);
    cudaFreeHost(G->h_step);
    chainsdp_cone::destroy(G->small);
    for (int gi = 0; gi < G->n_groups; gi++)
        psd_group_free(&G->groups[gi]);
    free(G->groups);
    free(G->cone_group);
    free(G->cone_slot);
    gpu_problem_release_host_csr(G);
    free(G->h_cones);
    free(G);
}

/* ============== matvec ==================================================== */

void gpu_A_mul(gpu_problem_t *P, double a, const double *d_x, double b, double *d_y)
{
    CUSPARSE_CHECK(cusparseDnVecSetValues(P->A_x_desc, (void *)d_x));
    CUSPARSE_CHECK(cusparseDnVecSetValues(P->A_y_desc, (void *)d_y));
    CUSPARSE_CHECK(cusparseSpMV(g_gpu.cusparse,
                                CUSPARSE_OPERATION_NON_TRANSPOSE,
                                &a,
                                P->A_desc,
                                P->A_x_desc,
                                &b,
                                P->A_y_desc,
                                CUDA_R_64F,
                                CUSPARSE_SPMV_CSR_ALG2,
                                P->d_spmv_buf_A));
}

void gpu_At_mul(gpu_problem_t *P, double a, const double *d_y, double b, double *d_x)
{
    CUSPARSE_CHECK(cusparseDnVecSetValues(P->At_y_desc, (void *)d_y));
    CUSPARSE_CHECK(cusparseDnVecSetValues(P->At_x_desc, (void *)d_x));
    CUSPARSE_CHECK(cusparseSpMV(g_gpu.cusparse,
                                CUSPARSE_OPERATION_NON_TRANSPOSE,
                                &a,
                                P->At_desc,
                                P->At_y_desc,
                                &b,
                                P->At_x_desc,
                                CUDA_R_64F,
                                CUSPARSE_SPMV_CSR_ALG2,
                                P->d_spmv_buf_At));
}

/* ---- the device, and the handles above created ahead of the first solve (ipm_solve.h) ---- */

extern "C" int ipm_gpu_device(void)
{
    int count = 0, device = -1;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1 || cudaGetDevice(&device) != cudaSuccess)
        return -1;
    return device;
}

extern "C" int ipm_gpu_warmup(int device)
{
    gpu_context_guard_t context_guard;
    if (cudaSetDevice(device) != cudaSuccess)
        return 1;
    /* Live handles, of this device or of another, stay: gpu_handles_init() switches devices. */
    if (gpu_handles_any_locked() || g_gpu.device >= 0)
        return 0;
    gpu_handles_t h = {0, 0, 0, 0, device};
    if (cudaStreamCreate(&h.stream) == cudaSuccess && create_handle(&h.cublas) == CUBLAS_STATUS_SUCCESS &&
        cublasSetStream(h.cublas, h.stream) == CUBLAS_STATUS_SUCCESS &&
        create_handle(&h.cusolver) == CUSOLVER_STATUS_SUCCESS &&
        cusolverDnSetStream(h.cusolver, h.stream) == CUSOLVER_STATUS_SUCCESS &&
        cusparseCreate(&h.cusparse) == CUSPARSE_STATUS_SUCCESS &&
        cusparseSetStream(h.cusparse, h.stream) == CUSPARSE_STATUS_SUCCESS)
    {
        g_gpu = h;
        return 0;
    }
    if (h.cusparse)
        (void)cusparseDestroy(h.cusparse);
    if (h.cusolver)
        (void)cusolverDnDestroy(h.cusolver);
    if (h.cublas)
        (void)cublasDestroy(h.cublas);
    if (h.stream)
        (void)cudaStreamDestroy(h.stream);
    return 1;
}
