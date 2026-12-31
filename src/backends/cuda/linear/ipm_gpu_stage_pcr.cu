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

/*
 * Stage backend: exact condensation of the stage interiors onto a fixed reduced
 * chain.  The independent interior components are factored and eliminated in
 * batches; the block-tridiagonal-plus-border separator that they leave is
 * assembled in upper CSR and factored with dense Cholesky or PCR.
 */

#include "ipm_gpu_component_supernodal.cuh"
#include "ipm_gpu_internal.cuh"
#include "ipm_gpu_linear_common.cuh"
#include "ipm_gpu_stage_pcr.cuh"
#include "parameters.h"
#include "schur_component_groups.hpp"
#include "schur_component_layout.hpp"
#include "schur_setup_parallel.hpp"
#include "schur_stage_separator.hpp"
#include "schur_supernodal_plan.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <new>
#include <utility>
#include <vector>

struct gpu_stage_pcr_s
{
    gpu_schur_t *source = nullptr; /* borrowed, as are its CSR arrays and the stream */
    int *source_row_ptr = nullptr;
    int *source_col_ind = nullptr;
    double *source_values = nullptr;
    cudaStream_t stream = nullptr;
    int n = 0;
    int nnz = 0;
    int nrhs = 0; /* most columns of a solve: a pair, and with an SOC its base solve */
    int active = 0;
    int factored = 0;
    int smw_prepared = 0;
    gpu_stage_pcr_stats_t stats{};

    gpu_component_supernodal_t *components = nullptr;
    gpu_pcr_t *pcr = nullptr; /* the reduced solver, unless it is dense */

    /* The dense factor of the reduced matrix, and a pinned copy of the status of its last solve. */
    double *d_dense_factor = nullptr;
    double *d_dense_work = nullptr;
    int *d_dense_info = nullptr;
    int *h_dense_info = nullptr;
    int dense_lwork = 0;
    int dense_info_pending = 0;

    double *d_full_b = nullptr; /* [n, nrhs]: the right-hand sides of a solve side by side */
    int *d_reduced_row_ptr = nullptr;
    int *d_reduced_col_ind = nullptr;
    double *d_reduced_values = nullptr;
    double *d_reduced_b = nullptr; /* [reduced_dimension, nrhs] */
    double *d_reduced_x = nullptr; /* [reduced_dimension, nrhs] */
};

namespace
{

using chainsdp_gpu_linear::checked_product;

static void stage_pcr_log(const char *operation, const char *detail)
{
    std::fprintf(stderr, "[stage] error: %s: %s\n", operation, detail);
}

/* Drop the current factorization; `deactivate` also disables the backend. */
static void stage_pcr_drop_factor(gpu_stage_pcr_t *backend, bool deactivate)
{
    if (deactivate)
        backend->active = 0;
    backend->factored = 0;
    backend->smw_prepared = 0;
}

/* Vendor-call checks.  A CUDA failure disables the backend only when asked, a
 * cuBLAS failure always does, and a cuSOLVER failure drops only the
 * factorization. */
static int stage_pcr_cuda(gpu_stage_pcr_t *backend, cudaError_t status, const char *operation, bool deactivate)
{
    if (chainsdp_gpu_linear::status_ok("[stage]", status, operation))
        return GPU_STAGE_PCR_OK;
    if (deactivate)
        stage_pcr_drop_factor(backend, true);
    return GPU_STAGE_PCR_VENDOR;
}

static int stage_pcr_cublas(gpu_stage_pcr_t *backend, cublasStatus_t status, const char *operation)
{
    if (chainsdp_gpu_linear::status_ok("[stage]", status, operation))
        return GPU_STAGE_PCR_OK;
    stage_pcr_drop_factor(backend, true);
    return GPU_STAGE_PCR_VENDOR;
}

static int stage_pcr_cusolver(gpu_stage_pcr_t *backend, cusolverStatus_t status, const char *operation)
{
    if (chainsdp_gpu_linear::status_ok("[stage]", status, operation))
        return GPU_STAGE_PCR_OK;
    stage_pcr_drop_factor(backend, false);
    return GPU_STAGE_PCR_VENDOR;
}

/* A failure of the component solver: a numerical one keeps the backend. */
static int stage_pcr_components(gpu_stage_pcr_t *backend, int status, const char *operation)
{
    if (status == GPU_COMPONENT_SUPERNODAL_OK)
        return GPU_STAGE_PCR_OK;
    std::fprintf(stderr, "[stage] error: component %s failed (rc %d)\n", operation, status);
    return status == GPU_COMPONENT_SUPERNODAL_NUMERIC ? GPU_STAGE_PCR_NUMERIC : GPU_STAGE_PCR_VENDOR;
}

static void destroy_unlocked(gpu_stage_pcr_t *backend)
{
    if (backend->stream != nullptr)
        (void)chainsdp_gpu_linear::status_ok("[stage]", cudaStreamSynchronize(backend->stream), "free synchronization");
    gpu_component_supernodal_free(backend->components);
    if (backend->pcr != nullptr) /* it borrows the reduced matrix */
        gpu_pcr_free(backend->pcr);
    cudaFree(backend->d_dense_factor);
    cudaFree(backend->d_dense_work);
    cudaFree(backend->d_dense_info);
    if (backend->h_dense_info != nullptr)
        cudaFreeHost(backend->h_dense_info);
    cudaFree(backend->d_full_b);
    cudaFree(backend->d_reduced_row_ptr);
    cudaFree(backend->d_reduced_col_ind);
    cudaFree(backend->d_reduced_values);
    cudaFree(backend->d_reduced_b);
    cudaFree(backend->d_reduced_x);
    delete backend;
}

/* ---- Dense solver of the reduced matrix ---- */

/* Expand the canonical upper-CSR separator into a symmetric column-major
 * dense matrix.  Each off-diagonal pair has exactly one owner in the sorted
 * upper pattern, so the two writes are deterministic and conflict-free. */
__global__ void
k_expand_reduced_upper_dense(int n, const int *row_ptr, const int *col_ind, const double *values, double *dense)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n)
        return;
    for (int position = row_ptr[row]; position < row_ptr[row + 1]; ++position)
    {
        const int column = col_ind[position];
        const double value = values[position];
        dense[static_cast<size_t>(row) + static_cast<size_t>(column) * n] = value;
        if (column != row)
        {
            dense[static_cast<size_t>(column) + static_cast<size_t>(row) * n] = value;
        }
    }
}

static int factor_reduced_dense(gpu_stage_pcr_t *backend)
{
    const int reduced_n = backend->stats.reduced_dimension;
    int status = stage_pcr_cuda(
        backend,
        cudaMemsetAsync(
            backend->d_dense_factor, 0, static_cast<size_t>(reduced_n) * reduced_n * sizeof(double), backend->stream),
        "clear reduced dense factor",
        /*deactivate=*/true);
    if (status != GPU_STAGE_PCR_OK)
        return status;
    constexpr int threads = 256;
    k_expand_reduced_upper_dense<<<(reduced_n + threads - 1) / threads, threads, 0, backend->stream>>>(
        reduced_n,
        backend->d_reduced_row_ptr,
        backend->d_reduced_col_ind,
        backend->d_reduced_values,
        backend->d_dense_factor);
    status = stage_pcr_cuda(backend, cudaGetLastError(), "expand reduced dense factor", /*deactivate=*/true);
    if (status == GPU_STAGE_PCR_OK)
    {
        status = stage_pcr_cusolver(backend,
                                    cusolverDnDpotrf(g_gpu.cusolver,
                                                     CUBLAS_FILL_MODE_LOWER,
                                                     reduced_n,
                                                     backend->d_dense_factor,
                                                     reduced_n,
                                                     backend->d_dense_work,
                                                     backend->dense_lwork,
                                                     backend->d_dense_info),
                                    "factor reduced dense separator");
    }
    int factor_info = -1;
    if (status == GPU_STAGE_PCR_OK)
    {
        status = stage_pcr_cuda(
            backend,
            cudaMemcpyAsync(&factor_info, backend->d_dense_info, sizeof(int), cudaMemcpyDeviceToHost, backend->stream),
            "copy reduced dense factor info",
            /*deactivate=*/true);
    }
    if (status == GPU_STAGE_PCR_OK)
    {
        status = stage_pcr_cuda(backend,
                                cudaStreamSynchronize(backend->stream),
                                "synchronize reduced dense factor",
                                /*deactivate=*/true);
    }
    if (status == GPU_STAGE_PCR_OK && factor_info != 0)
    {
        std::fprintf(stderr, "[stage] error: reduced dense Cholesky reported info %d\n", factor_info);
        return GPU_STAGE_PCR_NUMERIC;
    }
    return status;
}

static int solve_reduced_dense(gpu_stage_pcr_t *backend, int columns)
{
    const int reduced_n = backend->stats.reduced_dimension;
    int status = stage_pcr_cuda(backend,
                                cudaMemcpyAsync(backend->d_reduced_x,
                                                backend->d_reduced_b,
                                                static_cast<size_t>(columns) * reduced_n * sizeof(double),
                                                cudaMemcpyDeviceToDevice,
                                                backend->stream),
                                "copy reduced dense RHS",
                                /*deactivate=*/true);
    if (status != GPU_STAGE_PCR_OK)
        return status;
    status = stage_pcr_cusolver(backend,
                                cusolverDnDpotrs(g_gpu.cusolver,
                                                 CUBLAS_FILL_MODE_LOWER,
                                                 reduced_n,
                                                 columns,
                                                 backend->d_dense_factor,
                                                 reduced_n,
                                                 backend->d_reduced_x,
                                                 reduced_n,
                                                 backend->d_dense_info),
                                "solve reduced dense separator");
    if (status != GPU_STAGE_PCR_OK)
        return status;
    *backend->h_dense_info = -1;
    status = stage_pcr_cuda(
        backend,
        cudaMemcpyAsync(
            backend->h_dense_info, backend->d_dense_info, sizeof(int), cudaMemcpyDeviceToHost, backend->stream),
        "copy reduced dense solve info",
        /*deactivate=*/true);
    if (status == GPU_STAGE_PCR_OK)
        backend->dense_info_pending = 1;
    return status;
}

/* ---- Solves ---- */

static bool source_unchanged(const gpu_stage_pcr_t *backend)
{
    return backend->source->m == backend->n && backend->source->Hnnz == backend->nnz &&
        backend->source->d_Hp == backend->source_row_ptr && backend->source->d_Hi == backend->source_col_ind &&
        backend->source->d_Hx == backend->source_values;
}

static int solve_reduced(gpu_stage_pcr_t *backend, int columns)
{
    if (backend->pcr == nullptr)
        return solve_reduced_dense(backend, columns);
    if (!gpu_pcr_is_active(backend->pcr))
        return GPU_STAGE_PCR_INACTIVE;
    const int reduced_n = backend->stats.reduced_dimension;
    const int status = columns == 1 ? gpu_pcr_solve_checked(backend->pcr, backend->d_reduced_b, backend->d_reduced_x)
                                    : gpu_pcr_solve_pair_checked(backend->pcr,
                                                                 backend->d_reduced_b,
                                                                 backend->d_reduced_b + reduced_n,
                                                                 backend->d_reduced_x,
                                                                 backend->d_reduced_x + reduced_n);
    return status == 0 ? GPU_STAGE_PCR_OK : GPU_STAGE_PCR_NUMERIC;
}

/* The status of the last solve, once the stream is synchronized. */
static int consume_solve_status(gpu_stage_pcr_t *backend)
{
    if (backend->dense_info_pending)
    {
        backend->dense_info_pending = 0;
        if (*backend->h_dense_info != 0)
        {
            std::fprintf(stderr, "[stage] error: reduced dense solve reported info %d\n", *backend->h_dense_info);
            return GPU_STAGE_PCR_NUMERIC;
        }
    }
    const int status =
        stage_pcr_components(backend, gpu_component_supernodal_consume_solve_status(backend->components), "solve");
    if (status != GPU_STAGE_PCR_OK)
        backend->active = 0;
    return status;
}

/* Rank-0 solves of one to three columns, three only with the dense reduced solver.  They are queued on the stream; the
 * caller reads their status with consume_solve_status after its own synchronization. */
static int solve_columns(gpu_stage_pcr_t *backend, int columns, const double *const *d_rhs, double *const *d_solutions)
{
    if (backend == nullptr || !backend->active || !backend->factored)
        return GPU_STAGE_PCR_INACTIVE;
    if (!source_unchanged(backend))
    {
        stage_pcr_log("solve", "borrowed Schur CSR identity changed");
        stage_pcr_drop_factor(backend, true);
        return GPU_STAGE_PCR_CONTRACT;
    }
    for (int column = 0; column < columns; ++column)
    {
        if (d_rhs[column] == nullptr || d_solutions[column] == nullptr)
            return GPU_STAGE_PCR_INVALID;
        const int status = stage_pcr_cuda(backend,
                                          cudaMemcpyAsync(backend->d_full_b + static_cast<size_t>(column) * backend->n,
                                                          d_rhs[column],
                                                          static_cast<size_t>(backend->n) * sizeof(double),
                                                          cudaMemcpyDeviceToDevice,
                                                          backend->stream),
                                          "copy full RHS",
                                          /*deactivate=*/true);
        if (status != GPU_STAGE_PCR_OK)
            return status;
    }
    int status = stage_pcr_components(
        backend,
        gpu_component_supernodal_forward(backend->components, backend->d_full_b, columns, backend->d_reduced_b),
        "forward solve");
    if (status != GPU_STAGE_PCR_OK)
    {
        backend->active = 0;
        return status;
    }
    status = solve_reduced(backend, columns);
    if (status != GPU_STAGE_PCR_OK)
        return status;
    status = stage_pcr_components(
        backend,
        gpu_component_supernodal_backward(backend->components, backend->d_reduced_x, columns, d_solutions),
        "backward solve");
    if (status != GPU_STAGE_PCR_OK)
        backend->active = 0;
    return status;
}

static int solve_column(gpu_stage_pcr_t *backend, const double *d_rhs, double *d_solution)
{
    return solve_columns(backend, 1, &d_rhs, &d_solution);
}

/* The SOC base solve can share the first solve of a factor with the tau+affine pair: a third column, which PCR does not
 * take. */
static bool fused_smw_pair_supported(const gpu_stage_pcr_t *backend)
{
    return backend != nullptr && backend->active && backend->factored && backend->source->soc_present &&
        backend->pcr == nullptr && backend->nrhs == 3;
}

static int validate_and_refine_unlocked(gpu_stage_pcr_t *backend,
                                        const double *d_rhs,
                                        double *d_solution,
                                        bool base_only,
                                        int max_refinement_steps,
                                        double residual_tolerance,
                                        double *out_relative_residual)
{
    if (out_relative_residual != nullptr)
        *out_relative_residual = INFINITY;
    if (d_rhs == nullptr || d_solution == nullptr || backend->source->d_ir_r == nullptr ||
        backend->source->d_ir_delta == nullptr)
    {
        return GPU_STAGE_PCR_CONTRACT;
    }
    if (max_refinement_steps < 0)
        max_refinement_steps = 0;
    if (!(residual_tolerance > 0.0) || !std::isfinite(residual_tolerance))
    {
        residual_tolerance = CHAINSDP_GPU_SCHUR_DEFAULT_TOL;
    }

    double relative_residual = INFINITY;
    for (int step = 0; step <= max_refinement_steps; ++step)
    {
        const int check_status = base_only
            ? gpu_schur_check_base_solution(backend->source, d_rhs, d_solution, residual_tolerance, &relative_residual)
            : gpu_schur_check_solution(backend->source, d_rhs, d_solution, residual_tolerance, &relative_residual);

        /* The residual check ends in host-pointer cuBLAS reductions, which
         * complete all preceding work on this stream, so the status of the
         * solve can be read here without another synchronization. */
        const int info_status = consume_solve_status(backend);
        if (info_status != GPU_STAGE_PCR_OK)
            return info_status;
        if (check_status == 0)
        {
            if (out_relative_residual != nullptr)
                *out_relative_residual = relative_residual;
            return GPU_STAGE_PCR_OK;
        }
        if (step == max_refinement_steps || !std::isfinite(relative_residual) || !backend->active)
        {
            if (out_relative_residual != nullptr)
                *out_relative_residual = relative_residual;
            return GPU_STAGE_PCR_CONTRACT;
        }

        int correction_status = solve_column(backend, backend->source->d_ir_r, backend->source->d_ir_delta);
        if (correction_status != GPU_STAGE_PCR_OK)
            return correction_status;
        if (!base_only)
            gpu_schur_apply_smw_inplace(backend->source, backend->source->d_ir_delta);
        const double one = 1.0;
        correction_status =
            stage_pcr_cublas(backend,
                             cublasDaxpy(g_gpu.cublas, backend->n, &one, backend->source->d_ir_delta, 1, d_solution, 1),
                             "accumulate refinement correction");
        if (correction_status != GPU_STAGE_PCR_OK)
            return correction_status;
    }
    return GPU_STAGE_PCR_CONTRACT;
}

static int validate_and_refine_pair_unlocked(gpu_stage_pcr_t *backend,
                                             const double *d_rhs0,
                                             double *d_solution0,
                                             const double *d_rhs1,
                                             double *d_solution1,
                                             int max_refinement_steps,
                                             double residual_tolerance,
                                             double *out_relative_residual0,
                                             double *out_relative_residual1)
{
    double relative0 = INFINITY;
    double relative1 = INFINITY;
    const int check_status = gpu_schur_check_solution_pair(
        backend->source, d_rhs0, d_solution0, d_rhs1, d_solution1, residual_tolerance, &relative0, &relative1);
    const int info_status = consume_solve_status(backend);
    if (info_status != GPU_STAGE_PCR_OK)
        return info_status;
    if (out_relative_residual0)
        *out_relative_residual0 = relative0;
    if (out_relative_residual1)
        *out_relative_residual1 = relative1;
    if (check_status == 0)
        return GPU_STAGE_PCR_OK;
    if (check_status != GPU_SCHUR_IR_BUDGET_EXHAUSTED || max_refinement_steps <= 0 || !std::isfinite(relative0) ||
        !std::isfinite(relative1))
        return GPU_STAGE_PCR_CONTRACT;

    if (backend->source->d_ir_pair_r == nullptr)
    {
        auto resolve_without_pair_scratch =
            [&](const double *d_rhs, double *d_solution, double relative, double *out_residual) -> int
        {
            if (relative <= residual_tolerance)
                return GPU_STAGE_PCR_OK;
            const int status = solve_column(backend, d_rhs, d_solution);
            if (status != GPU_STAGE_PCR_OK)
                return status;
            gpu_schur_apply_smw_inplace(backend->source, d_solution);
            return validate_and_refine_unlocked(backend,
                                                d_rhs,
                                                d_solution,
                                                /*base_only=*/false,
                                                max_refinement_steps,
                                                residual_tolerance,
                                                out_residual);
        };
        int status = resolve_without_pair_scratch(d_rhs0, d_solution0, relative0, out_relative_residual0);
        if (status != GPU_STAGE_PCR_OK)
            return status;
        return resolve_without_pair_scratch(d_rhs1, d_solution1, relative1, out_relative_residual1);
    }

    auto refine_failed_column = [&](int column, const double *d_rhs, double *d_solution, double *out_residual) -> int
    {
        const double relative = column == 0 ? relative0 : relative1;
        if (relative <= residual_tolerance)
            return GPU_STAGE_PCR_OK;
        const size_t column_bytes = static_cast<size_t>(backend->n) * sizeof(double);
        int status =
            stage_pcr_cuda(backend,
                           cudaMemcpyAsync(backend->source->d_ir_r,
                                           backend->source->d_ir_pair_r + static_cast<size_t>(column) * backend->n,
                                           column_bytes,
                                           cudaMemcpyDeviceToDevice,
                                           backend->stream),
                           "restore paired residual for refinement",
                           /*deactivate=*/true);
        if (status != GPU_STAGE_PCR_OK)
            return status;
        status = solve_column(backend, backend->source->d_ir_r, backend->source->d_ir_delta);
        if (status != GPU_STAGE_PCR_OK)
            return status;
        gpu_schur_apply_smw_inplace(backend->source, backend->source->d_ir_delta);
        const double one = 1.0;
        status =
            stage_pcr_cublas(backend,
                             cublasDaxpy(g_gpu.cublas, backend->n, &one, backend->source->d_ir_delta, 1, d_solution, 1),
                             "accumulate paired refinement correction");
        if (status != GPU_STAGE_PCR_OK)
            return status;
        return validate_and_refine_unlocked(backend,
                                            d_rhs,
                                            d_solution,
                                            /*base_only=*/false,
                                            max_refinement_steps - 1,
                                            residual_tolerance,
                                            out_residual);
    };

    int status = refine_failed_column(0, d_rhs0, d_solution0, out_relative_residual0);
    if (status != GPU_STAGE_PCR_OK)
        return status;
    return refine_failed_column(1, d_rhs1, d_solution1, out_relative_residual1);
}

/* ---- Setup ---- */

/* The pattern of H and the stages of its rows, on the host for the time of the setup. */
struct HostPattern
{
    std::vector<int> row_ptr;
    std::vector<int> col_ind;
    std::vector<int> stage;
};

/* The rows of the reduced chain, ascending, and the stages they come from. */
struct Separator
{
    std::vector<int> rows;
    int first_stage = 0;
    int stages = 0;
};

static bool download_pattern(gpu_stage_pcr_t *backend, const int *host_stage, HostPattern *pattern)
{
    pattern->stage.assign(host_stage, host_stage + backend->n);
    pattern->row_ptr.resize(static_cast<size_t>(backend->n) + 1);
    pattern->col_ind.resize(static_cast<size_t>(backend->nnz));
    return stage_pcr_cuda(backend,
                          cudaMemcpyAsync(pattern->row_ptr.data(),
                                          backend->source_row_ptr,
                                          pattern->row_ptr.size() * sizeof(int),
                                          cudaMemcpyDeviceToHost,
                                          backend->stream),
                          "download H row pointers",
                          /*deactivate=*/false) == GPU_STAGE_PCR_OK &&
        stage_pcr_cuda(backend,
                       cudaMemcpyAsync(pattern->col_ind.data(),
                                       backend->source_col_ind,
                                       pattern->col_ind.size() * sizeof(int),
                                       cudaMemcpyDeviceToHost,
                                       backend->stream),
                       "download H column indices",
                       /*deactivate=*/false) == GPU_STAGE_PCR_OK &&
        stage_pcr_cuda(backend,
                       cudaStreamSynchronize(backend->stream),
                       "synchronize H pattern download",
                       /*deactivate=*/false) == GPU_STAGE_PCR_OK;
}

/* The rows that the reduced chain keeps: the cut within each stage, unless the ports of the stages are fewer, and the
 * border rows. Between two cuts lies one stage, so the interiors stay small and most of them are alike. */
static bool choose_separator(gpu_stage_pcr_t *backend,
                             const HostPattern &pattern,
                             int physical_stages,
                             gpu_stage_pcr_reduced_solver_t solver,
                             Separator *separator)
{
    using chainsdp::SchurStageSeparatorStatus;
    gpu_stage_pcr_stats_t &stats = backend->stats;
    chainsdp::SchurEdgePorts ports;
    if (!chainsdp_gpu_linear::select_stage_chain_ports("[stage]",
                                                       backend->n,
                                                       backend->nnz,
                                                       physical_stages,
                                                       pattern.stage,
                                                       pattern.row_ptr,
                                                       pattern.col_ind,
                                                       &ports))
        return false;
    chainsdp::SchurStageSeparator minimum_cut, carry_cut;
    SchurStageSeparatorStatus carry_status = SchurStageSeparatorStatus::kNoSeparator;
    const SchurStageSeparatorStatus minimum_status = chainsdp::select_stage_separators(backend->n,
                                                                                       physical_stages,
                                                                                       pattern.stage.data(),
                                                                                       backend->nnz,
                                                                                       pattern.row_ptr.data(),
                                                                                       pattern.col_ind.data(),
                                                                                       ports,
                                                                                       &minimum_cut,
                                                                                       &carry_cut,
                                                                                       &carry_status);
    stats.left_port_rows = static_cast<int>(ports.edge_left_rows.size());
    stats.minimum_cut_rows = static_cast<int>(minimum_cut.rows.size());
    stats.carry_cut_rows = static_cast<int>(carry_cut.rows.size());
    stats.border_rows = static_cast<int>(ports.border_rows.size());

    const bool use_carry =
        carry_status == SchurStageSeparatorStatus::kOk && carry_cut.rows.size() < minimum_cut.rows.size();
    const chainsdp::SchurStageSeparator &cut = use_carry ? carry_cut : minimum_cut;
    if (minimum_status == SchurStageSeparatorStatus::kOk && cut.rows.size() < ports.edge_left_rows.size())
    {
        stats.separator_kind = use_carry ? GPU_STAGE_PCR_SEPARATOR_CARRY_CUT : GPU_STAGE_PCR_SEPARATOR_MINIMUM_CUT;
        *separator = {cut.rows, cut.physical_stage_offset, cut.reduced_stages};
    }
    else
    {
        stats.separator_kind = GPU_STAGE_PCR_SEPARATOR_LEFT_PORT;
        *separator = {ports.edge_left_rows, 0, physical_stages - 1};
    }
    std::vector<int> sizes(static_cast<size_t>(separator->stages), 0);
    for (int row : separator->rows)
        ++sizes[pattern.stage[row] - separator->first_stage];
    const int largest = *std::max_element(sizes.begin(), sizes.end());
    separator->rows.insert(separator->rows.end(), ports.border_rows.begin(), ports.border_rows.end());
    std::sort(separator->rows.begin(), separator->rows.end());

    stats.reduced_dimension = static_cast<int>(separator->rows.size());
    stats.reduced_stages = separator->stages;
    stats.separator_physical_stage_offset = separator->first_stage;
    if (LOG_V(3))
        std::fprintf(stderr,
                     "[stage] separator: %d rows (%d ports, %d in the minimum cut (%s), %d carried on (%s)), %d stages "
                     "from %d\n",
                     stats.reduced_dimension,
                     stats.left_port_rows,
                     stats.minimum_cut_rows,
                     chainsdp::schur_stage_separator_status_string(minimum_status),
                     stats.carry_cut_rows,
                     chainsdp::schur_stage_separator_status_string(carry_status),
                     stats.reduced_stages,
                     stats.separator_physical_stage_offset);
    if (separator->rows.empty() || stats.reduced_dimension >= backend->n)
    {
        stage_pcr_log("create", "selected stage separator is degenerate");
        return false;
    }
    stats.reduced_solver = solver != GPU_STAGE_PCR_REDUCED_AUTO           ? solver
        : stats.reduced_dimension <= CHAINSDP_GPU_STAGE_DENSE_MAX_REDUCED ? GPU_STAGE_PCR_REDUCED_DENSE
                                                                          : GPU_STAGE_PCR_REDUCED_PCR;
    if (stats.reduced_solver == GPU_STAGE_PCR_REDUCED_PCR &&
        (largest > CHAINSDP_GPU_PCR_MAX_BLOCK || stats.border_rows > CHAINSDP_GPU_PCR_MAX_DENSE_BORDER))
    {
        std::fprintf(stderr,
                     "[stage] error: the chain left has up to %d rows in a stage and %d border rows; cyclic reduction "
                     "takes %d and %d\n",
                     largest,
                     stats.border_rows,
                     CHAINSDP_GPU_PCR_MAX_BLOCK,
                     CHAINSDP_GPU_PCR_MAX_DENSE_BORDER);
        return false;
    }
    return true;
}

#if defined(CHAINSDP_CUDA_HAVE_CHOLMOD_PLAN)
/* The supernodal plan of each group. */
static bool build_plans(const std::vector<chainsdp::SchurComponentPatternGroup> &groups,
                        std::vector<chainsdp::SchurSupernodalPlan> *plans)
{
    struct Result
    {
        chainsdp::SchurComponentGroupStatus augmented_status = chainsdp::SchurComponentGroupStatus::kOk;
        chainsdp::SchurSupernodalPlanStatus plan_status = chainsdp::SchurSupernodalPlanStatus::kOk;
    };
    std::vector<Result> results(groups.size());
    plans->resize(groups.size());
    chainsdp::setup_parallel_detail::for_each(
        groups.size(),
        [&](int, size_t index)
        {
            chainsdp::SchurAugmentedPattern augmented;
            Result &result = results[index];
            result.augmented_status = chainsdp::build_schur_augmented_pattern(groups[index].pattern, &augmented);
            if (result.augmented_status != chainsdp::SchurComponentGroupStatus::kOk)
                return;
            const chainsdp::SchurSupernodalPatternView view{augmented.n,
                                                            static_cast<int>(augmented.rows.size()),
                                                            augmented.interior_n,
                                                            augmented.columns.data(),
                                                            augmented.rows.data()};
            result.plan_status = chainsdp::build_schur_supernodal_plan(view, &(*plans)[index]);
        });
    for (size_t index = 0; index < groups.size(); ++index)
    {
        const Result &result = results[index];
        if (result.augmented_status == chainsdp::SchurComponentGroupStatus::kOk &&
            result.plan_status == chainsdp::SchurSupernodalPlanStatus::kOk)
            continue;
        std::fprintf(stderr,
                     "[stage] error: no supernodal plan for group %zu (%s, %s)\n",
                     index,
                     chainsdp::schur_component_group_status_string(result.augmented_status),
                     chainsdp::schur_supernodal_plan_status_string(result.plan_status));
        return false;
    }
    return true;
}

/* Lays the interiors out as independent components, groups those of equal pattern and hands them to the component
 * solver. The layout also gives the reduced matrix: the complete envelope of the chain, explicit zeros included. */
static bool build_components(gpu_stage_pcr_t *backend,
                             const HostPattern &pattern,
                             int physical_stages,
                             const Separator &separator,
                             chainsdp::SchurComponentLayout *layout)
{
    std::vector<int> retained_stage;
    retained_stage.reserve(separator.rows.size());
    for (int row : separator.rows)
    {
        const int stage = pattern.stage[row];
        retained_stage.push_back(stage < 0 ? -1 : stage - separator.first_stage);
    }
    const chainsdp::SchurComponentLayoutInput input{backend->n,
                                                    backend->nnz,
                                                    backend->nrhs,
                                                    physical_stages,
                                                    pattern.row_ptr.data(),
                                                    pattern.col_ind.data(),
                                                    pattern.stage.data(),
                                                    separator.rows.data(),
                                                    retained_stage.data(),
                                                    static_cast<int>(separator.rows.size()),
                                                    separator.stages};
    chainsdp::SchurComponentLayoutError layout_error;
    const auto layout_status = chainsdp::build_schur_component_layout(input, layout, &layout_error);
    if (layout_status != chainsdp::SchurComponentLayoutStatus::kOk)
    {
        std::fprintf(stderr,
                     "[stage] error: component layout rejected the separator (%s: %s row=%d column=%d component=%d)\n",
                     chainsdp::schur_component_layout_status_string(layout_status),
                     layout_error.message.c_str(),
                     layout_error.row,
                     layout_error.column,
                     layout_error.component);
        return false;
    }

    std::vector<chainsdp::SchurComponentPatternGroup> groups;
    std::vector<chainsdp::SchurSupernodalPlan> plans;
    std::vector<chainsdp::SchurSupernodalNumericSchedule> schedules;
    chainsdp::SchurComponentGroupError group_error;
    auto group_status = chainsdp::build_schur_component_groups(*layout, &groups, &group_error);
    if (group_status == chainsdp::SchurComponentGroupStatus::kOk)
    {
        if (!build_plans(groups, &plans))
            return false;
        group_status =
            chainsdp::build_schur_supernodal_numeric_schedules(*layout, groups, plans, &schedules, &group_error);
    }
    if (group_status != chainsdp::SchurComponentGroupStatus::kOk)
    {
        std::fprintf(stderr,
                     "[stage] error: component groups or schedules failed (%s: %s component=%d index=%d)\n",
                     chainsdp::schur_component_group_status_string(group_status),
                     group_error.message.c_str(),
                     group_error.component,
                     group_error.index);
        return false;
    }

    std::vector<int> batches;
    for (const chainsdp::SchurComponentPatternGroup &group : groups)
        batches.push_back(static_cast<int>(group.components.size()));
    std::vector<chainsdp::SchurSupernodalScaleEntry> reduced_entries, retained_entries;
    for (size_t entry = 0; entry < layout->d_sources.size(); ++entry)
        reduced_entries.push_back({layout->d_sources[entry], layout->d_destinations[entry]});
    for (int rhs = 0; rhs < backend->nrhs; ++rhs)
        for (int index = 0; index < layout->reduced_n; ++index)
            retained_entries.push_back({rhs * backend->n + separator.rows[index], rhs * layout->reduced_n + index});
    gpu_component_supernodal_create_input create_input;
    create_input.plans = &plans;
    create_input.batch_sizes = &batches;
    create_input.schedules = &schedules;
    create_input.reduced_entries = &reduced_entries;
    create_input.retained_entries = &retained_entries;
    create_input.reduced_count = static_cast<int>(layout->reduced_columns.size());
    create_input.reduced_n = layout->reduced_n;
    create_input.n = backend->n;
    create_input.nrhs = backend->nrhs;
    create_input.maximum_bytes = static_cast<size_t>(CHAINSDP_GPU_STAGE_SUPERNODAL_BUDGET_MIB) << 20;
    backend->components = gpu_component_supernodal_create(create_input);
    gpu_component_supernodal_stats_t device{};
    if (gpu_component_supernodal_get_stats(backend->components, &device) != GPU_COMPONENT_SUPERNODAL_OK)
    {
        stage_pcr_log("create", "supernodal device setup failed");
        return false;
    }

    gpu_stage_pcr_stats_t &stats = backend->stats;
    stats.reduced_nnz = create_input.reduced_count;
    stats.components = static_cast<int>(layout->blocks.size());
    stats.component_groups = static_cast<int>(groups.size());
    for (const chainsdp::SchurComponentBlock &block : layout->blocks)
    {
        stats.maximum_component_dimension = std::max(stats.maximum_component_dimension, block.n);
        stats.maximum_component_front = std::max(stats.maximum_component_front, block.f);
    }
    stats.component_device_bytes = static_cast<long long>(device.total_bytes);
    if (LOG_V(3))
    {
        size_t nodes = 0, tasks = 0;
        for (const chainsdp::SchurSupernodalPlan &plan : plans)
        {
            nodes += plan.nodes.size();
            tasks += plan.tasks.size();
        }
        std::fprintf(stderr,
                     "[stage] components: %d in %d groups, up to %d rows and a front of %d; %zu panels, %zu updates, "
                     "%.2f MiB of panels and %.2f MiB of indices\n",
                     stats.components,
                     stats.component_groups,
                     stats.maximum_component_dimension,
                     stats.maximum_component_front,
                     nodes,
                     tasks,
                     static_cast<double>(device.panel_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(device.metadata_bytes) / (1024.0 * 1024.0));
    }
    return true;
}
#endif

static bool device_allocate(gpu_stage_pcr_t *backend, void **pointer, size_t count, size_t size, const char *operation)
{
    size_t bytes = 0;
    return checked_product(count, size, &bytes) &&
        stage_pcr_cuda(backend, cudaMalloc(pointer, bytes), operation, /*deactivate=*/false) == GPU_STAGE_PCR_OK;
}

static bool upload(gpu_stage_pcr_t *backend, int **d_values, const std::vector<int> &values, const char *operation)
{
    return device_allocate(backend, reinterpret_cast<void **>(d_values), values.size(), sizeof(int), operation) &&
        stage_pcr_cuda(
            backend,
            cudaMemcpyAsync(
                *d_values, values.data(), values.size() * sizeof(int), cudaMemcpyHostToDevice, backend->stream),
            operation,
            /*deactivate=*/false) == GPU_STAGE_PCR_OK;
}

static bool create_dense_solver(gpu_stage_pcr_t *backend)
{
    const int reduced_n = backend->stats.reduced_dimension;
    const size_t entries = static_cast<size_t>(reduced_n) * reduced_n;
    return device_allocate(backend,
                           reinterpret_cast<void **>(&backend->d_dense_factor),
                           entries,
                           sizeof(double),
                           "allocate reduced dense factor") &&
        stage_pcr_cusolver(backend,
                           cusolverDnDpotrf_bufferSize(g_gpu.cusolver,
                                                       CUBLAS_FILL_MODE_LOWER,
                                                       reduced_n,
                                                       backend->d_dense_factor,
                                                       reduced_n,
                                                       &backend->dense_lwork),
                           "query reduced dense POTRF workspace") == GPU_STAGE_PCR_OK &&
        backend->dense_lwork >= 0 &&
        device_allocate(backend,
                        reinterpret_cast<void **>(&backend->d_dense_work),
                        static_cast<size_t>(std::max(1, backend->dense_lwork)),
                        sizeof(double),
                        "allocate reduced dense POTRF workspace") &&
        device_allocate(backend,
                        reinterpret_cast<void **>(&backend->d_dense_info),
                        1,
                        sizeof(int),
                        "allocate reduced dense factor info") &&
        stage_pcr_cuda(backend,
                       cudaHostAlloc(&backend->h_dense_info, sizeof(int), cudaHostAllocPortable),
                       "allocate reduced dense host info",
                       /*deactivate=*/false) == GPU_STAGE_PCR_OK;
}

static bool create_reduced_solver(gpu_stage_pcr_t *backend, const chainsdp::SchurComponentLayout &layout)
{
    const size_t rhs_entries = static_cast<size_t>(layout.reduced_n) * backend->nrhs;
    if (!upload(backend, &backend->d_reduced_row_ptr, layout.reduced_rows, "store reduced row pointers") ||
        !upload(backend, &backend->d_reduced_col_ind, layout.reduced_columns, "store reduced column indices") ||
        !device_allocate(backend,
                         reinterpret_cast<void **>(&backend->d_reduced_values),
                         layout.reduced_columns.size(),
                         sizeof(double),
                         "allocate reduced values") ||
        !device_allocate(backend,
                         reinterpret_cast<void **>(&backend->d_reduced_b),
                         rhs_entries,
                         sizeof(double),
                         "allocate reduced RHS scratch") ||
        !device_allocate(backend,
                         reinterpret_cast<void **>(&backend->d_reduced_x),
                         rhs_entries,
                         sizeof(double),
                         "allocate reduced solution scratch") ||
        !device_allocate(backend,
                         reinterpret_cast<void **>(&backend->d_full_b),
                         static_cast<size_t>(backend->n) * backend->nrhs,
                         sizeof(double),
                         "allocate full RHS scratch") ||
        stage_pcr_cuda(
            backend,
            cudaMemsetAsync(
                backend->d_reduced_values, 0, layout.reduced_columns.size() * sizeof(double), backend->stream),
            "initialize reduced values",
            /*deactivate=*/false) != GPU_STAGE_PCR_OK ||
        stage_pcr_cuda(backend,
                       cudaStreamSynchronize(backend->stream),
                       "synchronize reduced setup upload",
                       /*deactivate=*/false) != GPU_STAGE_PCR_OK)
        return false;

    if (backend->stats.reduced_solver == GPU_STAGE_PCR_REDUCED_DENSE)
        return create_dense_solver(backend);
    backend->pcr = gpu_pcr_create(layout.reduced_n,
                                  static_cast<int>(layout.reduced_columns.size()),
                                  backend->d_reduced_row_ptr,
                                  backend->d_reduced_col_ind,
                                  backend->d_reduced_values,
                                  layout.reduced_stages,
                                  layout.reduced_stage.data());
    if (backend->pcr != nullptr && gpu_pcr_is_active(backend->pcr))
        return true;
    stage_pcr_log("create", "PCR rejected the reduced chain");
    return false;
}

static bool setup(gpu_stage_pcr_t *backend,
                  gpu_schur_t *source,
                  const int *host_stage,
                  int physical_stages,
                  gpu_stage_pcr_reduced_solver_t reduced_solver)
{
    if (source == nullptr || source->m <= 0 || source->Hnnz <= 0 || source->d_Hp == nullptr ||
        source->d_Hi == nullptr || source->d_Hx == nullptr || host_stage == nullptr || physical_stages < 2 ||
        physical_stages > source->m || source->m > INT_MAX / 3 || g_gpu.stream == nullptr)
    {
        stage_pcr_log("create", "invalid source or stage map");
        return false;
    }
    backend->source = source;
    backend->n = source->m;
    backend->nnz = source->Hnnz;
    backend->nrhs = source->soc_present ? 3 : 2;
    backend->stream = g_gpu.stream;
    backend->source_row_ptr = source->d_Hp;
    backend->source_col_ind = source->d_Hi;
    backend->source_values = source->d_Hx;
    if (source->soc_present && gpu_schur_prepare_pair_check(source) != GPU_SCHUR_OK)
    {
        stage_pcr_log("create", "paired residual scratch allocation failed");
        return false;
    }

#if defined(CHAINSDP_CUDA_HAVE_CHOLMOD_PLAN)
    HostPattern pattern;
    Separator separator;
    chainsdp::SchurComponentLayout layout;
    return download_pattern(backend, host_stage, &pattern) &&
        choose_separator(backend, pattern, physical_stages, reduced_solver, &separator) &&
        build_components(backend, pattern, physical_stages, separator, &layout) &&
        create_reduced_solver(backend, layout);
#else
    (void)reduced_solver;
    stage_pcr_log("create", "the stage backend needs CHOLMOD");
    return false;
#endif
}

} // namespace

gpu_stage_pcr_t *gpu_stage_pcr_create(gpu_schur_t *source,
                                      const int *host_stage,
                                      int physical_stages,
                                      gpu_stage_pcr_reduced_solver_t reduced_solver)
{
    gpu_context_guard_t context_guard;
    gpu_stage_pcr_t *backend = new (std::nothrow) gpu_stage_pcr_t;
    if (backend == nullptr)
        return nullptr;
    try
    {
        if (setup(backend, source, host_stage, physical_stages, reduced_solver))
        {
            backend->active = 1;
            return backend;
        }
    }
    catch (const std::bad_alloc &)
    {
        stage_pcr_log("create", "host allocation failed");
    }
    catch (...)
    {
        stage_pcr_log("create", "unexpected host exception");
    }
    destroy_unlocked(backend);
    return nullptr;
}

int gpu_stage_pcr_is_active(const gpu_stage_pcr_t *backend)
{
    return backend != nullptr && backend->active;
}

int gpu_stage_pcr_factor(gpu_stage_pcr_t *backend)
{
    gpu_context_guard_t context_guard;
    if (backend == nullptr || !backend->active)
        return GPU_STAGE_PCR_INACTIVE;
    stage_pcr_drop_factor(backend, false);
    backend->dense_info_pending = 0;
    if (!source_unchanged(backend))
    {
        stage_pcr_log("factor", "borrowed Schur CSR identity changed");
        backend->active = 0;
        return GPU_STAGE_PCR_CONTRACT;
    }
    int status = stage_pcr_components(
        backend,
        gpu_component_supernodal_factor(backend->components, backend->source_values, backend->d_reduced_values),
        "factorization");
    if (status == GPU_STAGE_PCR_VENDOR)
        backend->active = 0;
    if (status != GPU_STAGE_PCR_OK)
        return status;

    if (backend->pcr == nullptr)
        status = factor_reduced_dense(backend);
    else if (!gpu_pcr_is_active(backend->pcr))
        status = GPU_STAGE_PCR_UNSUPPORTED;
    else if (const int pcr_status = gpu_pcr_factor(backend->pcr))
    {
        std::fprintf(stderr, "[stage] error: reduced PCR factorization failed (rc %d)\n", pcr_status);
        status = GPU_STAGE_PCR_NUMERIC;
    }
    backend->factored = status == GPU_STAGE_PCR_OK;
    return status;
}

int gpu_stage_pcr_solve_base(gpu_stage_pcr_t *backend,
                             int columns,
                             const double *const *d_rhs,
                             double *const *d_solutions)
{
    gpu_context_guard_t context_guard;
    int status = solve_columns(backend, columns, d_rhs, d_solutions);
    if (status == GPU_STAGE_PCR_OK)
        status = stage_pcr_cuda(backend,
                                cudaStreamSynchronize(backend->stream),
                                "synchronize stage solve",
                                /*deactivate=*/true);
    return status == GPU_STAGE_PCR_OK ? consume_solve_status(backend) : status;
}

int gpu_stage_pcr_supports_fused_smw_pair(const gpu_stage_pcr_t *backend)
{
    return fused_smw_pair_supported(backend) ? 1 : 0;
}

int gpu_stage_pcr_prepare_smw(gpu_stage_pcr_t *backend,
                              int max_refinement_steps,
                              double residual_tolerance,
                              double *out_relative_residual)
{
    gpu_context_guard_t context_guard;
    if (out_relative_residual != nullptr)
        *out_relative_residual = INFINITY;
    if (backend == nullptr || !backend->active || !backend->factored)
        return GPU_STAGE_PCR_INACTIVE;
    backend->smw_prepared = 0;
    if (!backend->source->soc_present)
    {
        backend->source->denom_h = 0.0;
        if (out_relative_residual != nullptr)
            *out_relative_residual = 0.0;
        backend->smw_prepared = 1;
        return GPU_STAGE_PCR_OK;
    }
    int status = solve_column(backend, backend->source->d_u, backend->source->d_Hinv_u);
    if (status != GPU_STAGE_PCR_OK)
        return status;
    status = validate_and_refine_unlocked(backend,
                                          backend->source->d_u,
                                          backend->source->d_Hinv_u,
                                          /*base_only=*/true,
                                          max_refinement_steps,
                                          residual_tolerance,
                                          out_relative_residual);
    if (status != GPU_STAGE_PCR_OK)
        return status;
    if (gpu_schur_prepare_smw_from_base(backend->source) != 0)
        return GPU_STAGE_PCR_CONTRACT;
    backend->smw_prepared = 1;
    return GPU_STAGE_PCR_OK;
}

/* Whether the correction for the SOC, if there is one, is prepared for this factor. */
static bool smw_ready(const gpu_stage_pcr_t *backend)
{
    return !backend->source->soc_present ||
        (backend->smw_prepared && backend->source->denom_h > 0.0 && std::isfinite(backend->source->denom_h));
}

int gpu_stage_pcr_solve_checked(gpu_stage_pcr_t *backend,
                                const double *d_rhs,
                                double *d_solution,
                                int max_refinement_steps,
                                double residual_tolerance,
                                double *out_relative_residual)
{
    gpu_context_guard_t context_guard;
    if (out_relative_residual != nullptr)
        *out_relative_residual = INFINITY;
    if (backend == nullptr)
        return GPU_STAGE_PCR_INVALID;
    if (!smw_ready(backend))
    {
        stage_pcr_log("solve_checked", "SOC SMW state was not prepared for this factor");
        return GPU_STAGE_PCR_CONTRACT;
    }
    const int status = solve_column(backend, d_rhs, d_solution);
    if (status != GPU_STAGE_PCR_OK)
        return status;
    gpu_schur_apply_smw_inplace(backend->source, d_solution);
    return validate_and_refine_unlocked(backend,
                                        d_rhs,
                                        d_solution,
                                        /*base_only=*/false,
                                        max_refinement_steps,
                                        residual_tolerance,
                                        out_relative_residual);
}

int gpu_stage_pcr_solve_pair_checked(gpu_stage_pcr_t *backend,
                                     const double *d_rhs0,
                                     const double *d_rhs1,
                                     double *d_solution0,
                                     double *d_solution1,
                                     int max_refinement_steps,
                                     double residual_tolerance,
                                     double *out_relative_residual0,
                                     double *out_relative_residual1)
{
    gpu_context_guard_t context_guard;
    if (out_relative_residual0 != nullptr)
        *out_relative_residual0 = INFINITY;
    if (out_relative_residual1 != nullptr)
        *out_relative_residual1 = INFINITY;
    if (backend == nullptr)
        return GPU_STAGE_PCR_INVALID;
    /* The pair is last, so that a factor whose correction is prepared solves it alone. */
    gpu_schur_t *source = backend->source;
    const bool ready = smw_ready(backend);
    const double *const rhs[] = {source->d_u, d_rhs0, d_rhs1};
    double *const solutions[] = {source->d_Hinv_u, d_solution0, d_solution1};
    if (!ready && !fused_smw_pair_supported(backend))
    {
        stage_pcr_log("solve_pair_checked", "SOC SMW state was not prepared for this factor");
        return GPU_STAGE_PCR_CONTRACT;
    }
    int status = ready ? solve_columns(backend, 2, rhs + 1, solutions + 1) : solve_columns(backend, 3, rhs, solutions);
    if (status != GPU_STAGE_PCR_OK)
        return status;
    if (!ready)
    {
        status = validate_and_refine_unlocked(backend,
                                              source->d_u,
                                              source->d_Hinv_u,
                                              /*base_only=*/true,
                                              max_refinement_steps,
                                              residual_tolerance,
                                              nullptr);
        if (status != GPU_STAGE_PCR_OK)
            return status;
        if (gpu_schur_prepare_smw_from_base(source) != 0)
            return GPU_STAGE_PCR_CONTRACT;
        backend->smw_prepared = 1;
    }
    gpu_schur_apply_smw_inplace(source, d_solution0);
    gpu_schur_apply_smw_inplace(source, d_solution1);
    return validate_and_refine_pair_unlocked(backend,
                                             d_rhs0,
                                             d_solution0,
                                             d_rhs1,
                                             d_solution1,
                                             max_refinement_steps,
                                             residual_tolerance,
                                             out_relative_residual0,
                                             out_relative_residual1);
}

int gpu_stage_pcr_get_stats(const gpu_stage_pcr_t *backend, gpu_stage_pcr_stats_t *out_stats)
{
    if (backend == nullptr || out_stats == nullptr)
        return GPU_STAGE_PCR_INVALID;
    *out_stats = backend->stats;
    return GPU_STAGE_PCR_OK;
}

void gpu_stage_pcr_free(gpu_stage_pcr_t *backend)
{
    if (backend == nullptr)
        return;
    gpu_context_guard_t context_guard;
    destroy_unlocked(backend);
}
