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

/* cuDSS sparse LDL' factorization of the Schur matrix H, the GPU counterpart of
 * src/linear/cpu/ipm_chol.c.  H is one triangle in zero-based CSR.
 * ANALYSIS runs at creation, FACTORIZATION in every IPM iteration and SOLVE for
 * each right-hand side.  H must be positive definite: the factorization does not
 * pivot, and it counts the pivots that are not positive. */

#include "cuda_helpers.cuh"
#include "ipm_gpu_internal.cuh"
#include "ipm_gpu_linear_common.cuh"
#include "options.h"
#include "parameters.h"
#include <cudss.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int cudss_status(cudssStatus_t status, const char *operation)
{
    return chainsdp_gpu_linear::status_ok("[cudss]", status, operation) ? 0 : -4000 - (int)status;
}

/* CUDSS_DATA_INFO is sticky across numeric phases: a later successful host
 * call does not necessarily overwrite an earlier device error.  Clear it
 * transactionally before every factor/solve so each status belongs to the
 * operator generation being checked. */
static int gpu_chol_clear_info(gpu_chol_t *C, int error_base)
{
    int info = 0;
    const cudssStatus_t status = cudssDataSet(C->handle, C->data, CUDSS_DATA_INFO, &info, sizeof(info));
    return status == CUDSS_STATUS_SUCCESS ? 0 : error_base - (int)status;
}

static void gpu_chol_destroy_cudss_state(gpu_chol_t *C)
{
    if (!C)
        return;
    if (C->Amat)
        cudssMatrixDestroy(C->Amat);
    if (C->bmat)
        cudssMatrixDestroy(C->bmat);
    if (C->xmat)
        cudssMatrixDestroy(C->xmat);
    if (C->handle && C->data)
        cudssDataDestroy(C->handle, C->data);
    if (C->config)
        cudssConfigDestroy(C->config);
    if (C->handle)
        cudssDestroy(C->handle);
    C->Amat = nullptr;
    C->bmat = nullptr;
    C->xmat = nullptr;
    C->data = nullptr;
    C->config = nullptr;
    C->handle = nullptr;
}

static int gpu_chol_build_cudss_state(gpu_chol_t *C)
{
    int rc = cudss_status(create_handle(&C->handle), "cudssCreate");
    if (rc != 0)
        return rc;
    rc = cudss_status(cudssSetStream(C->handle, g_gpu.stream), "cudssSetStream");
    if (rc != 0)
        return rc;
    rc = cudss_status(cudssConfigCreate(&C->config), "cudssConfigCreate");
    if (rc != 0)
        return rc;
    rc = cudss_status(cudssDataCreate(C->handle, &C->data), "cudssDataCreate");
    if (rc != 0)
        return rc;

    if (C->deterministic_mode)
    {
        int enabled = 1, disabled = 0;
        rc = cudss_status(cudssConfigSet(C->config, CUDSS_CONFIG_DETERMINISTIC_MODE, &enabled, sizeof(enabled)),
                          "cudssConfigSet(DETERMINISTIC_MODE)");
        if (rc != 0)
            return rc;
        /* These unsupported combinations are explicitly disabled before ANALYSIS. */
        rc = cudss_status(cudssConfigSet(C->config, CUDSS_CONFIG_IR_N_STEPS, &disabled, sizeof(disabled)),
                          "cudssConfigSet(deterministic IR_N_STEPS=0)");
        if (rc != 0)
            return rc;
        rc = cudss_status(
            cudssConfigSet(C->config, chainsdp_gpu_linear::hybrid_memory_mode, &disabled, sizeof(disabled)),
            "cudssConfigSet(deterministic HYBRID_MEMORY_MODE=0)");
        if (rc != 0)
            return rc;
        rc = cudss_status(cudssConfigSet(C->config, CUDSS_CONFIG_HYBRID_EXECUTE_MODE, &disabled, sizeof(disabled)),
                          "cudssConfigSet(deterministic HYBRID_EXECUTE_MODE=0)");
        if (rc != 0)
            return rc;
    }

    rc = cudss_status(chainsdp_gpu_linear::configure_definite(C->config), "cudssConfigSet(no pivoting)");
    if (rc != 0)
        return rc;

    const cudssMatrixViewType_t view = C->triangle == SCHUR_UPPER ? CUDSS_MVIEW_UPPER : CUDSS_MVIEW_LOWER;
    rc = cudss_status(chainsdp_gpu_linear::create_symmetric(&C->Amat, C->n, C->Hnnz, C->d_Hp, C->d_Hi, C->d_Hx, view),
                      "cudssMatrixCreateCsr");
    if (rc != 0)
        return rc;
    rc = cudss_status(chainsdp_gpu_linear::create_vector(&C->bmat, C->n), "cudssMatrixCreateDn(rhs)");
    if (rc != 0)
        return rc;
    rc = cudss_status(chainsdp_gpu_linear::create_vector(&C->xmat, C->n), "cudssMatrixCreateDn(solution)");
    if (rc != 0)
        return rc;
    return cudss_status(cudssExecute(C->handle, CUDSS_PHASE_ANALYSIS, C->config, C->data, C->Amat, C->xmat, C->bmat),
                        "cudssExecute(ANALYSIS)");
}

gpu_chol_t *gpu_chol_create(int n, int Hnnz, int *d_Hp, int *d_Hi, double *d_Hx, schur_triangle_t triangle)
{
    if (n <= 0 || Hnnz <= 0 || !d_Hp || !d_Hi || !d_Hx)
    {
        fprintf(stderr, "[cudss] error: invalid sparse factor input (n=%d nnz=%d)\n", n, Hnnz);
        return nullptr;
    }
    gpu_chol_t *C = (gpu_chol_t *)calloc(1, sizeof(gpu_chol_t));
    if (!C)
    {
        fprintf(stderr, "[cudss] error: factor state allocation failed\n");
        return nullptr;
    }
    C->n = n;
    C->Hnnz = Hnnz;
    C->d_Hp = d_Hp;
    C->d_Hi = d_Hi;
    C->d_Hx = d_Hx;
    C->triangle = triangle;
    C->deterministic_mode = chainsdp_option_bool(CHAINSDP_OPT_GPU_CUDSS_DETERMINISTIC);
    const int build_rc = gpu_chol_build_cudss_state(C);
    if (build_rc != 0)
    {
        gpu_chol_free(C);
        return nullptr;
    }
    return C;
}

int gpu_chol_factor(gpu_chol_t *C)
{
    const int clear_rc = gpu_chol_clear_info(C, -8000);
    if (clear_rc != 0)
        return clear_rc;
    cudssStatus_t s = cudssExecute(C->handle, CUDSS_PHASE_FACTORIZATION, C->config, C->data, C->Amat, C->xmat, C->bmat);
    /* cuDSS returns SUCCESS for a numerically singular matrix; CUDSS_DATA_INFO
     * reports the pivot failure. */
    if (s != CUDSS_STATUS_SUCCESS)
        return -1000 - (int)s;
    int info = 0;
    size_t info_size = sizeof(info);
    s = cudssDataGet(C->handle, C->data, CUDSS_DATA_INFO, &info, info_size, NULL);
    if (s != CUDSS_STATUS_SUCCESS)
        return -2000 - (int)s;
    if (info == 0)
    {
        s = chainsdp_gpu_linear::count_bad_pivots(C->handle, C->data, C->n, &info);
        if (s != CUDSS_STATUS_SUCCESS)
            return -3000 - (int)s;
        C->has_factored = 1;
    }
    return info;
}

int gpu_chol_solve(gpu_chol_t *C, const double *d_b, double *d_x)
{
    const int clear_rc = gpu_chol_clear_info(C, -9000);
    if (clear_rc != 0)
        return clear_rc;
    /* rebind b and x */
    cudssStatus_t status = cudssMatrixSetValues(C->bmat, (void *)d_b);
    if (status != CUDSS_STATUS_SUCCESS)
        return -3000 - (int)status;
    status = cudssMatrixSetValues(C->xmat, d_x);
    if (status != CUDSS_STATUS_SUCCESS)
        return -4000 - (int)status;
    status = cudssExecute(C->handle, CUDSS_PHASE_SOLVE, C->config, C->data, C->Amat, C->xmat, C->bmat);
    if (status != CUDSS_STATUS_SUCCESS)
        return -5000 - (int)status;
    /* A successful host return does not exclude an asynchronous device-side
     * numerical failure.  cuDSS reports that independently through DATA_INFO. */
    int info = 0;
    size_t info_size = sizeof(info);
    status = cudssDataGet(C->handle, C->data, CUDSS_DATA_INFO, &info, info_size, NULL);
    if (status != CUDSS_STATUS_SUCCESS)
        return -6000 - (int)status;
    if (info != 0)
    {
        fprintf(stderr, "[cudss] error: solve reported info %d\n", info);
        /* Keep vendor INFO disjoint from the gpu_schur_status_t namespace. */
        return -7000;
    }
    return 0;
}

void gpu_chol_free(gpu_chol_t *C)
{
    if (!C)
        return;
    gpu_chol_destroy_cudss_state(C);
    free(C);
}
