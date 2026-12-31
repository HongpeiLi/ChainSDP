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

/* The GPU IPM, ipm_solve_gpu. Its iteration follows ipm_solve_cpu() in
 * src/ipm/ipm_solver.c (HSD embedding, Mehrotra predictor-corrector, stall
 * detection, best-iterate fallback) with every vector on the device and the
 * linear algebra in cuBLAS, cuSPARSE, cuSOLVER, cuDSS and custom kernels. */

#include "cuda_helpers.cuh"
#include "ipm_gpu_internal.cuh"
#include "ipm_gpu_stage_pcr.cuh"
#include "ipm_solve.h"
#include "blas_runtime.h"
#include "options.h"
#include "parameters.h"
#include "utils.h"
#include <algorithm>
#include <exception>
#include <limits.h>
#include <math.h>
#include <mutex>
#include <vector>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wall_clock.h"

/* Wall-clock profiling does not synchronize the CUDA stream: most IPM phases end
 * at a host/device boundary anyway, and extra synchronization would change the
 * timing and serialize work that normally overlaps. */
class scoped_wall_accumulator_t
{
  public:
    explicit scoped_wall_accumulator_t(double *accumulator)
        : accumulator_(accumulator), start_(accumulator ? chainsdp_wall_seconds() : 0.0)
    {
    }
    ~scoped_wall_accumulator_t()
    {
        stop();
    }

    void stop()
    {
        if (!accumulator_)
            return;
        *accumulator_ += chainsdp_wall_seconds() - start_;
        accumulator_ = nullptr;
    }

    scoped_wall_accumulator_t(const scoped_wall_accumulator_t &) = delete;
    scoped_wall_accumulator_t &operator=(const scoped_wall_accumulator_t &) = delete;

  private:
    double *accumulator_;
    double start_;
};

typedef struct
{
    double cone_average;
    double embedding;
    double hsd_average;
    double gate;
} complementarity_metrics_t;

/* Complementarity is an optimality certificate of its own: the objective gap can
 * be small at a slightly infeasible point because residual terms cancel in
 * c'x - b'y, while x's itself grows with the cone degree. The HSD quantities are
 * recovered at tau = 1, the cone term is averaged over the barrier degree, and
 * kappa/tau is a separate gate so thousands of cones cannot dilute it; the
 * HSD average of mu is kept as a consistency guard. */
static complementarity_metrics_t
complementarity_metrics(double xsdot, double mu, double tau, double kappa, double cone_degree, double pobj, double dobj)
{
    complementarity_metrics_t out = {INFINITY, INFINITY, INFINITY, INFINITY};
    if (!(tau > 0.0) || !(cone_degree > 0.0) || !isfinite(tau) || !isfinite(cone_degree) || !isfinite(xsdot) ||
        !isfinite(mu) || !isfinite(kappa) || !isfinite(pobj) || !isfinite(dobj))
        return out;

    const double inv_tau = 1.0 / tau;
    const double objective_scale = 1.0 + fabs(pobj) + fabs(dobj);
    const double recovered_xs = fabs(xsdot) * inv_tau * inv_tau;
    const double recovered_mu = fabs(mu) * inv_tau * inv_tau;
    const double recovered_kappa = fabs(kappa) * inv_tau;
    if (!isfinite(inv_tau) || !(objective_scale > 0.0) || !isfinite(objective_scale) || !isfinite(recovered_xs) ||
        !isfinite(recovered_mu) || !isfinite(recovered_kappa))
        return out;

    out.cone_average = recovered_xs / (cone_degree * objective_scale);
    out.embedding = recovered_kappa / objective_scale;
    out.hsd_average = recovered_mu / objective_scale;
    out.gate = fmax(out.hsd_average, fmax(out.cone_average, out.embedding));
    return out;
}

/* Below one when the residuals meet eps_feasible and the gap and
 * complementarity meet eps_optimal; each part is measured against its own
 * tolerance. */
static double normalized_convergence_merit(
    double rpn, double rdn, double gap, double complementarity, double eps_feasible, double eps_optimal)
{
    const double feasibility = fmax(rpn, rdn) / eps_feasible;
    const double optimality = fmax(gap, complementarity) / eps_optimal;
    return fmax(feasibility, optimality);
}

class solver_log_verbosity_guard_t
{
  public:
    explicit solver_log_verbosity_guard_t(int level) : previous_(chainsdp_log_set_thread_verbosity(level))
    {
    }
    ~solver_log_verbosity_guard_t()
    {
        chainsdp_log_restore_thread_verbosity(previous_);
    }
    solver_log_verbosity_guard_t(const solver_log_verbosity_guard_t &) = delete;
    solver_log_verbosity_guard_t &operator=(const solver_log_verbosity_guard_t &) = delete;

  private:
    int previous_;
};

static inline void destroy_graph_exec_noexcept(cudaGraphExec_t &exec)
{
    if (!exec)
        return;
    cudaError_t rc = cudaGraphExecDestroy(exec);
    if (rc != cudaSuccess && LOG_V(1))
        fprintf(
            stderr, "[gpu] warning: cudaGraphExecDestroy failed after a graph failure: %s\n", cudaGetErrorString(rc));
    exec = nullptr;
}

/* Capture a pure-device kernel sequence once and replay it. The graph bakes in
 * the device pointers, so `fn()` must use the same buffers at every call. Graphs
 * are an optimization only: a failed capture, instantiation or launch (or a
 * detectable launch error in `fn`) disables this call site for good and runs
 * fn() once without a graph. */
template <typename F> static inline void run_cached_graph(cudaGraphExec_t &cache, bool &built, bool &disabled, F &&fn)
{
    if (disabled)
    {
        fn();
        return;
    }

    auto disable_cache = [&](const char *stage, cudaError_t rc)
    {
        if (LOG_V(1))
            fprintf(stderr,
                    "[gpu] warning: CUDA graph %s failed (%s); running this sequence without a graph\n",
                    stage,
                    cudaGetErrorString(rc));
        destroy_graph_exec_noexcept(cache);
        built = false;
        disabled = true;
        /* Clear a non-sticky launch/configuration error before the live retry.
         * Fatal asynchronous device errors remain fatal, as they should. */
        (void)cudaGetLastError();
    };

    if (built)
    {
        cudaError_t rc = cudaGraphLaunch(cache, g_gpu.stream);
        if (rc == cudaSuccess)
            return;
        disable_cache("replay launch", rc);
        fn();
        return;
    }

    cudaGraph_t graph = nullptr;
    cudaError_t begin_rc = cudaStreamBeginCapture(g_gpu.stream, cudaStreamCaptureModeThreadLocal);
    if (begin_rc != cudaSuccess)
    {
        /* A failed Begin normally leaves the stream uncaptured. Be defensive
         * about runtimes that report an error after changing capture state. */
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(g_gpu.stream, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone)
        {
            cudaGraph_t abandoned = nullptr;
            (void)cudaStreamEndCapture(g_gpu.stream, &abandoned);
            if (abandoned)
                (void)cudaGraphDestroy(abandoned);
        }
        disable_cache("begin capture", begin_rc);
        fn();
        return;
    }

    /* The capture body is checked immediately after submission. */
    fn();
    cudaError_t body_rc = cudaPeekAtLastError();

    /* EndCapture must be called even after a capture-body failure so that the
     * stream cannot remain stuck in capture mode. */
    cudaError_t end_rc = cudaStreamEndCapture(g_gpu.stream, &graph);
    if (body_rc != cudaSuccess || end_rc != cudaSuccess || !graph)
    {
        if (graph)
            (void)cudaGraphDestroy(graph);
        disable_cache(body_rc != cudaSuccess ? "capture body" : "end capture",
                      body_rc != cudaSuccess ? body_rc : (end_rc != cudaSuccess ? end_rc : cudaErrorUnknown));
        fn();
        return;
    }

    cudaError_t instantiate_rc = cudaGraphInstantiate(&cache, graph, nullptr, nullptr, 0);
    (void)cudaGraphDestroy(graph);
    graph = nullptr;
    if (instantiate_rc != cudaSuccess || !cache)
    {
        disable_cache("instantiate", instantiate_rc != cudaSuccess ? instantiate_rc : cudaErrorUnknown);
        fn();
        return;
    }

    cudaError_t launch_rc = cudaGraphLaunch(cache, g_gpu.stream);
    if (launch_rc != cudaSuccess)
    {
        disable_cache("first launch", launch_rc);
        fn();
        return;
    }
    built = true;
}

static double dot_d(const double *d_a, const double *d_b, int n)
{
    double v;
    CUBLAS_CHECK(cublasDdot(g_gpu.cublas, n, d_a, 1, d_b, 1, &v));
    return v;
}

/* The five convergence reductions, computed into device memory and copied to
 * the host with one synchronization. */
static void iteration_metrics_d(const double *d_c,
                                const double *d_x,
                                int nd,
                                const double *d_b,
                                const double *d_y,
                                int m,
                                const double *d_s,
                                const double *d_rp,
                                const double *d_rd,
                                double *d_out,
                                double h_out[5])
{
    cublasPointerMode_t old_mode = CUBLAS_POINTER_MODE_HOST;
    CUBLAS_CHECK(cublasGetPointerMode(g_gpu.cublas, &old_mode));
    CUBLAS_CHECK(cublasSetPointerMode(g_gpu.cublas, CUBLAS_POINTER_MODE_DEVICE));
    CUBLAS_CHECK(cublasDdot(g_gpu.cublas, nd, d_c, 1, d_x, 1, d_out + 0));
    CUBLAS_CHECK(cublasDdot(g_gpu.cublas, m, d_b, 1, d_y, 1, d_out + 1));
    CUBLAS_CHECK(cublasDdot(g_gpu.cublas, nd, d_x, 1, d_s, 1, d_out + 2));
    CUBLAS_CHECK(cublasDnrm2(g_gpu.cublas, m, d_rp, 1, d_out + 3));
    CUBLAS_CHECK(cublasDnrm2(g_gpu.cublas, nd, d_rd, 1, d_out + 4));
    CUBLAS_CHECK(cublasSetPointerMode(g_gpu.cublas, old_mode));
    CUDA_CHECK(cudaMemcpyAsync(h_out, d_out, 5 * sizeof(double), cudaMemcpyDeviceToHost, g_gpu.stream));
    CUDA_CHECK(cudaStreamSynchronize(g_gpu.stream));
}
static void copy_d(double *d_dst, const double *d_src, int n)
{
    CUDA_CHECK(cudaMemcpyAsync(d_dst, d_src, (size_t)n * sizeof(double), cudaMemcpyDeviceToDevice, g_gpu.stream));
}
static void scale_d(double a, double *d_x, int n)
{
    CUBLAS_CHECK(cublasDscal(g_gpu.cublas, n, &a, d_x, 1));
}
static void daxpy_d(double a, const double *d_x, double *d_y, int n)
{
    CUBLAS_CHECK(cublasDaxpy(g_gpu.cublas, n, &a, d_x, 1, d_y, 1));
}

/* ----- per-kernel helpers ---------------------------------------------------- */

__global__ void k_residual_axpby(int n, const double *a, double s_a, const double *b, double s_b, double *out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = s_a * a[i] - s_b * b[i];
}
__global__ void k_residual_combine(int n, const double *cv, double tau, const double *Atdy, const double *s, double *rd)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        rd[i] = cv[i] * tau - Atdy[i] - s[i];
}
__global__ void k_qv_pv(int m, const double *Awc, const double *b, double *qv, double *pv)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m)
    {
        qv[i] = Awc[i] + b[i];
        pv[i] = Awc[i] - b[i];
    }
}
__global__ void k_r1_aff(int m, const double *b, double tau, const double *AWrd, double *r1)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m)
        r1[i] = b[i] * tau + AWrd[i];
}
__global__ void k_r1_corr(int m,
                          const double *b,
                          double tau,
                          double sigma,
                          double mu,
                          const double *rp,
                          const double *Asinv,
                          const double *Acorr,
                          const double *AWrd,
                          double *r1)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m)
        r1[i] = b[i] * tau - sigma * (rp[i] + mu * Asinv[i]) + Acorr[i] + (1.0 - sigma) * AWrd[i];
}
__global__ void k_dy_combine(int m, const double *u1, double dtau, const double *u2, double *dy)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m)
        dy[i] = u1[i] + dtau * u2[i];
}
__global__ void k_ds_aff(int n, const double *rd, const double *Atdy, const double *cv, double dtau, double *ds)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        ds[i] = rd[i] - Atdy[i] + cv[i] * dtau;
}
__global__ void k_dx_aff(int n, const double *x, const double *Wds, double *dx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dx[i] = -x[i] - Wds[i];
}
__global__ void
k_dx_corr(int n, const double *x, double smu, const double *sinv, const double *corr, const double *Wds, double *dx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dx[i] = (-x[i] + smu * sinv[i] - corr[i]) - Wds[i];
}
/* Per-block partial: (x + ap*dx) ⋅ (s + ad*ds).  Each block writes its own
 * stable slot; a second fixed-order reduction avoids scheduler-dependent
 * atomicAdd ordering in the Mehrotra centering parameter. */
__global__ void k_mu_aff_term_partial(int n,
                                      const double *x,
                                      const double *dx_aff,
                                      double ap,
                                      const double *s,
                                      const double *ds_aff,
                                      double ad,
                                      double *partials)
{
    __shared__ double sm[256];
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int stride = blockDim.x * gridDim.x;
    double acc = 0.0;
    for (int i = bid * blockDim.x + tid; i < n; i += stride)
    {
        double xi = x[i] + ap * dx_aff[i];
        double si = s[i] + ad * ds_aff[i];
        acc += xi * si;
    }
    sm[tid] = acc;
    __syncthreads();
    for (int s2 = blockDim.x / 2; s2 > 0; s2 >>= 1)
    {
        if (tid < s2)
            sm[tid] += sm[tid + s2];
        __syncthreads();
    }
    if (tid == 0)
        partials[bid] = sm[0];
}

__global__ void k_reduce_mu_aff_partials(double *partials, int n_partials)
{
    __shared__ double sm[256];
    int tid = threadIdx.x;
    double acc = 0.0;
    for (int i = tid; i < n_partials; i += blockDim.x)
        acc += partials[i];
    sm[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
            sm[tid] += sm[tid + stride];
        __syncthreads();
    }
    if (tid == 0)
        partials[0] = sm[0];
}

static inline int mu_aff_num_blocks(int n)
{
    constexpr int tpb = 256;
    int blocks = (int)std::min<long long>(1056, ((long long)n + tpb - 1) / tpb);
    return std::max(1, blocks);
}

/* Two passes: the first fills the GPU, the second reduces the per-block
 * partials (at most mu_aff_num_blocks of them). */
static inline void launch_mu_aff_term(int n,
                                      const double *x,
                                      const double *dx_aff,
                                      double ap,
                                      const double *s,
                                      const double *ds_aff,
                                      double ad,
                                      double *partials,
                                      cudaStream_t st)
{
    constexpr int tpb = 256;
    const int blocks = mu_aff_num_blocks(n);
    k_mu_aff_term_partial<<<blocks, tpb, 0, st>>>(n, x, dx_aff, ap, s, ds_aff, ad, partials);
    k_reduce_mu_aff_partials<<<1, tpb, 0, st>>>(partials, blocks);
}

#include "ipm_gpu_newton_krylov.cuh"

/* Gives a result the point (x, s, y) / tau of the device. */
static void download_point(chainsdp_result_t *result,
                           const chainsdp_problem_t *problem,
                           const double *d_x,
                           const double *d_s,
                           const double *d_y,
                           int nd,
                           double tau)
{
    std::vector<double> x(nd), s(nd), y(problem->num_constraints);
    CUDA_CHECK(cudaMemcpy(x.data(), d_x, x.size() * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s.data(), d_s, s.size() * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y.data(), d_y, y.size() * sizeof(double), cudaMemcpyDeviceToHost));
    ipm_set_point(result, problem, x.data(), s.data(), y.data(), tau);
}

/* ----- public solve entry point ---------------------------------------------- */

static chainsdp_result_t *
solve_ipm_gpu_impl(const chainsdp_problem_t *prob, const chainsdp_parameters_t *params, const ipm_request_t *request)
{
    const double t_solve_entry = chainsdp_wall_seconds();
    if (!prob)
        return NULL;
    chainsdp_parameters_t resolved_params;
    if (resolve_ipm_parameters(params, &resolved_params) != 0)
    {
        fprintf(stderr, "[gpu] error: invalid or incompatible parameters\n");
        return NULL;
    }
    params = &resolved_params;
    solver_log_verbosity_guard_t log_guard(params->verbose);
    const bool profile_wall = LOG_V(1);
    const double t_profile_entry = profile_wall ? chainsdp_wall_seconds() : 0.0;
    double T_entry_context = 0.0;
    double T_handle_startup = 0.0;
    double T_problem_build = 0.0;
    double T_solver_setup = 0.0;
    double T_iter_preamble = 0.0;
    double T_newton_wall = 0.0;
    double T_loop_finalize = 0.0;
    double T_final_metrics_d2h = 0.0;
    double T_teardown = 0.0;
    /* g_gpu owns one stream and one set of vendor-library handles.  Serialize
     * every public GPU operation on the process-wide recursive context lock. */
    gpu_context_guard_t context_guard;
    const bool request_stage_schur = params->schur_solver == CHAINSDP_SCHUR_STAGE;
    if (profile_wall)
        T_entry_context = chainsdp_wall_seconds() - t_profile_entry;
    const double t_handle_startup = profile_wall ? chainsdp_wall_seconds() : 0.0;
    gpu_handles_init();
    if (profile_wall)
        T_handle_startup = chainsdp_wall_seconds() - t_handle_startup;
    const double t_problem_build = profile_wall ? chainsdp_wall_seconds() : 0.0;

    gpu_problem_t *P = gpu_problem_build(prob);
    if (profile_wall)
        T_problem_build = chainsdp_wall_seconds() - t_problem_build;
    const double t_solver_setup = profile_wall ? chainsdp_wall_seconds() : 0.0;
    if (!P)
    {
        fprintf(stderr, "[gpu] error: could not set up the problem\n");
        return NULL;
    }
    int m = P->m, nd = P->total_dim;
    if (m <= 0 || nd <= 0)
    {
        fprintf(stderr, "[gpu] error: empty problems are not supported (m=%d, cone dimension %d)\n", m, nd);
        gpu_problem_free(P);
        return NULL;
    }
    double deg = gpu_cone_degree(P);

    gpu_schur_t *S = gpu_schur_setup(P, request_stage_schur ? SCHUR_UPPER : SCHUR_LOWER);
    if (!S)
    {
        fprintf(stderr,
                "[schur] error: Schur setup rejected the problem (invalid structure, index overflow or memory "
                "budget exceeded)\n");
        gpu_problem_free(P);
        return NULL;
    }
    if (LOG_V(2))
        print_kv_int("Schur fill nnz(L)", S->Hnnz);

    /* cuDSS is created when first needed: a working stage backend does without
     * it, and ensure_chol() is also the recovery path when its factorization fails. */
    gpu_chol_t *C = nullptr;
    auto ensure_chol = [&]() -> gpu_chol_t *
    {
        if (!C)
        {
            if (LOG_V(3))
                fprintf(stderr, "[cudss] creating the cuDSS backend\n");
            C = gpu_chol_create(m, S->Hnnz, S->d_Hp, S->d_Hi, S->d_Hx, S->triangle);
        }
        return C;
    };

    /* The stage backend condenses the stages. A numerical failure of it is handled
     * by the regularization retry below, which never changes the operator. */
    gpu_stage_pcr_t *Pstage_pcr = nullptr;
    bool stage_pcr_suspended = false;
    double stage_pcr_failure_regularization = 0.0;
    double stage_pcr_retry_regularization = INFINITY;
    std::vector<double> stage_pcr_failed_regs_this_iter;
    int stage_pcr_suspensions = 0;
    int stage_pcr_reactivations = 0;
    int stage_pcr_reg_escalations = 0;
    int stage_pcr_iteration_replays = 0;
    int stage_pcr_permanent_retirements = 0;
    int stage_pcr_full_fallback_factors = 0;
    auto stage_backend_available = [&]() -> bool { return gpu_stage_pcr_is_active(Pstage_pcr); };
    auto stage_backend_active = [&]() -> bool { return !stage_pcr_suspended && stage_backend_available(); };
    auto retire_stage_backend = [&]()
    {
        if (Pstage_pcr)
        {
            stage_pcr_permanent_retirements++;
            gpu_stage_pcr_free(Pstage_pcr);
            Pstage_pcr = nullptr;
        }
        stage_pcr_suspended = false;
        stage_pcr_failure_regularization = 0.0;
        stage_pcr_retry_regularization = INFINITY;
        S->skip_chol = 0;
    };
    auto stage_pcr_failure_is_numerical = [&](int status, double relative_residual) -> bool
    {
        if (Pstage_pcr == nullptr || !gpu_stage_pcr_is_active(Pstage_pcr))
        {
            return false;
        }
        if (status == GPU_STAGE_PCR_NUMERIC)
            return true;
        /* Full-operator residual rejection is deliberately reported as CONTRACT
         * by the stage primitive.  A finite measured residual distinguishes that
         * per-matrix numerical event from API, ownership and structural contract
         * violations, all of which remain permanent deactivation events. */
        return status == GPU_STAGE_PCR_CONTRACT && isfinite(relative_residual);
    };
    auto suspend_stage_pcr = [&](const char *where, int status, double relative_residual) -> bool
    {
        if (!stage_pcr_failure_is_numerical(status, relative_residual))
            return false;
        stage_pcr_suspended = true;
        stage_pcr_failure_regularization = S->min_reg;
        stage_pcr_retry_regularization = stage_pcr_failure_regularization * CHAINSDP_GPU_STAGE_REG_GROWTH;
        if (!isfinite(stage_pcr_retry_regularization))
        {
            stage_pcr_retry_regularization = INFINITY;
        }
        else if (!(stage_pcr_retry_regularization > stage_pcr_failure_regularization))
        {
            stage_pcr_retry_regularization = nextafter(stage_pcr_failure_regularization, INFINITY);
        }
        stage_pcr_suspensions++;
        S->skip_chol = 0;
        if (LOG_V(1))
        {
            fprintf(stderr, "[stage] warning: stage PCR failed numerically at %s (rc=%d", where, status);
            if (isfinite(relative_residual))
                fprintf(stderr, ", residual %.3e", relative_residual);
            fprintf(stderr,
                    "); suspended at min_reg %.1e, using full cuDSS until min_reg reaches %.1e (%.0fx)\n",
                    stage_pcr_failure_regularization,
                    stage_pcr_retry_regularization,
                    CHAINSDP_GPU_STAGE_REG_GROWTH);
        }
        return true;
    };
    double stage_regularization_floor = 0.0;
    auto escalate_stage_pcr_regularization = [&](const char *where, int status, double relative_residual) -> bool
    {
        if (!stage_pcr_failure_is_numerical(status, relative_residual))
            return false;
        const double current = S->min_reg;
        for (double attempted : stage_pcr_failed_regs_this_iter)
        {
            const double scale = fmax(fabs(attempted), fabs(current));
            if (fabs(attempted - current) <= CHAINSDP_GPU_REG_RELATIVE_SLACK * fmax(1e-300, scale))
                return false;
        }
        stage_pcr_failed_regs_this_iter.push_back(current);
        if (current >= CHAINSDP_GPU_STAGE_REG_MAX * (1.0 - CHAINSDP_GPU_REG_RELATIVE_SLACK))
            return false;
        double next = current * CHAINSDP_GPU_STAGE_REG_GROWTH;
        if (!isfinite(next) || next >= CHAINSDP_GPU_STAGE_REG_MAX * (1.0 - CHAINSDP_GPU_REG_RELATIVE_SLACK))
            next = CHAINSDP_GPU_STAGE_REG_MAX;
        if (!(next > current))
            return false;
        S->min_reg = next;
        if (next > stage_regularization_floor)
            stage_regularization_floor = next;
        stage_pcr_reg_escalations++;
        S->skip_chol = 1;
        if (LOG_V(1))
        {
            fprintf(stderr, "[stage] warning: stage PCR failed numerically at %s (rc=%d", where, status);
            if (isfinite(relative_residual))
                fprintf(stderr, ", residual %.3e", relative_residual);
            fprintf(stderr,
                    "); replaying the iteration with min_reg "
                    "%.1e -> %.1e\n",
                    current,
                    next);
        }
        return true;
    };
    if (request_stage_schur)
    {
        if (prob->num_stages >= 2 && prob->constraint_stage)
        {
            Pstage_pcr = gpu_stage_pcr_create(S, prob->constraint_stage, prob->num_stages, GPU_STAGE_PCR_REDUCED_AUTO);
            if (stage_backend_active())
            {
                S->skip_chol = 1;
                gpu_stage_pcr_stats_t stats = {};
                (void)gpu_stage_pcr_get_stats(Pstage_pcr, &stats);
                if (LOG_V(2))
                    fprintf(stderr,
                            "[stage] stage-chain backend: %d components in %d groups, reduced matrix of order %d with "
                            "%d entries, %d stages and %d border rows, solver %s; full cuDSS is the fallback\n",
                            stats.components,
                            stats.component_groups,
                            stats.reduced_dimension,
                            stats.reduced_nnz,
                            stats.reduced_stages,
                            stats.border_rows,
                            stats.reduced_solver == GPU_STAGE_PCR_REDUCED_PCR ? "PCR" : "dense");
            }
            else if (LOG_V(1))
                fprintf(stderr, "[stage] warning: the stage backend rejected the problem; using cuDSS\n");
        }
        else
        {
            fprintf(stderr,
                    "[stage] warning: the stage backend needs two or more stages and a constraint_stage map; "
                    "using cuDSS\n");
        }
    }

    /* The host copy of A is needed only for the setup above. */
    gpu_problem_release_host_csr(P);

    /* The direct route needs cuDSS at once, the stage backend only when it fails. */
    if (!S->skip_chol && !ensure_chol())
    {
        fprintf(stderr, "[cudss] error: could not create the cuDSS backend\n");
        gpu_schur_free(S);
        gpu_problem_free(P);
        return nullptr;
    }

    /* ---- allocate device-side IPM state ---- */
    double *d_x = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, (size_t)nd * sizeof(double)));
    double *d_s = nullptr;
    CUDA_CHECK(cudaMalloc(&d_s, (size_t)nd * sizeof(double)));
    double *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_y, (size_t)m * sizeof(double)));
    double *d_dx = nullptr;
    CUDA_CHECK(cudaMalloc(&d_dx, (size_t)nd * sizeof(double)));
    double *d_ds = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ds, (size_t)nd * sizeof(double)));
    double *d_dy = nullptr;
    CUDA_CHECK(cudaMalloc(&d_dy, (size_t)m * sizeof(double)));
    double *d_rp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rp, (size_t)m * sizeof(double)));
    double *d_rd = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rd, (size_t)nd * sizeof(double)));
    double *d_sinv = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sinv, (size_t)nd * sizeof(double)));
    double *d_Wrd = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Wrd, (size_t)nd * sizeof(double)));
    double *d_Wds = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Wds, (size_t)nd * sizeof(double)));
    double *d_Atdy = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Atdy, (size_t)nd * sizeof(double)));
    double *d_Wc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Wc, (size_t)nd * sizeof(double)));
    double *d_Awc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Awc, (size_t)m * sizeof(double)));
    double *d_qv = nullptr;
    CUDA_CHECK(cudaMalloc(&d_qv, (size_t)m * sizeof(double)));
    double *d_pv = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pv, (size_t)m * sizeof(double)));
    double *d_u1 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_u1, (size_t)m * sizeof(double)));
    double *d_u2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_u2, (size_t)m * sizeof(double)));
    double *d_r1 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_r1, (size_t)m * sizeof(double)));
    double *d_Asinv = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Asinv, (size_t)m * sizeof(double)));
    double *d_AWrd = nullptr;
    CUDA_CHECK(cudaMalloc(&d_AWrd, (size_t)m * sizeof(double)));
    double *d_Acorr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Acorr, (size_t)m * sizeof(double)));
    double *d_scr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scr, (size_t)nd * sizeof(double)));
    double *d_corr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_corr, (size_t)nd * sizeof(double)));
    double *d_dx_aff = nullptr;
    CUDA_CHECK(cudaMalloc(&d_dx_aff, (size_t)nd * sizeof(double)));
    double *d_ds_aff = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ds_aff, (size_t)nd * sizeof(double)));
    const int mu_aff_blocks = mu_aff_num_blocks(nd);
    double *d_mu_aff_part = nullptr;
    CUDA_CHECK(cudaMalloc(&d_mu_aff_part, (size_t)mu_aff_blocks * sizeof(double)));
    double *d_iter_metrics = nullptr;
    CUDA_CHECK(cudaMalloc(&d_iter_metrics, 5 * sizeof(double)));

    /* best-iterate trackers (host-side copies + device backups) */
    double *d_x_best = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x_best, (size_t)nd * sizeof(double)));
    double *d_y_best = nullptr;
    CUDA_CHECK(cudaMalloc(&d_y_best, (size_t)m * sizeof(double)));
    double *d_s_best = nullptr;
    CUDA_CHECK(cudaMalloc(&d_s_best, (size_t)nd * sizeof(double)));
    double tau_best = 1.0, kappa_best = 1.0, best_merit = 1e300;
    int recover_cooldown = 0; /* after recovery, skip adaptive reg ramp-down for this many iters */
    int stall = 0;

    /* start: x = e, s = dual_start e, y = 0, tau = 1 and kappa = dual_start, so that all products are equal */
    const double dual_start = request ? request->dual_start : 1.0;
    gpu_cone_identity(P, d_x);
    gpu_cone_identity(P, d_s);
    scale_d(dual_start, d_s, nd);
    CUDA_CHECK(cudaMemsetAsync(d_y, 0, (size_t)m * sizeof(double), g_gpu.stream));
    double tau = 1.0, kappa = dual_start;

    chainsdp_result_t *result = (chainsdp_result_t *)safe_calloc(1, sizeof(chainsdp_result_t));
    result->status = CHAINSDP_STATUS_ITERATION_LIMIT;

    int maxit = params->termination.iteration_limit;
    double eps_f = params->termination.eps_feasible_relative;
    double eps_o = params->termination.eps_optimal_relative;
    const double unit = request ? request->objective_scale : 1.0, offset = request ? request->objective_offset : 0.0;
    /* The accuracy the Newton steps need, in the units of the problem that is solved. */
    const double eps_newton = fmin(request ? request->newton_tolerance : INFINITY, fmin(eps_f, eps_o / unit));
    /* The stage backend needs a shift from the start. Two orders below the requested
     * accuracy its error can still be corrected. */
    if (stage_backend_active())
    {
        stage_regularization_floor =
            fmax(CHAINSDP_SCHUR_REG_START,
                 fmin(CHAINSDP_GPU_STAGE_REG_FLOOR_MAX, CHAINSDP_GPU_STAGE_REG_FLOOR_FACTOR * eps_newton));
        S->min_reg = stage_regularization_floor;
    }
    int first_refused = -1; /* the first iteration whose point request->accept refused */
    /* The weight of the primal residual in the FGMRES steps from then on. */
    const double refused_primal_weight = chainsdp_option_double(CHAINSDP_OPT_GPU_NEWTON_PRIMAL_WEIGHT);

    const double gam = params->mehrotra_gamma;
    double nu1 = deg + 1.0;
    double last_alpha = -1.0, last_sigma = -1.0;
    int recover_attempts = 0;
    int total_recoveries = 0;

    const bool newton_krylov = chainsdp_option_bool(CHAINSDP_OPT_GPU_NEWTON_KRYLOV);
    const double newton_krylov_tolerance =
        fmin(CHAINSDP_GPU_NEWTON_KRYLOV_TOL_MAX, CHAINSDP_GPU_NEWTON_KRYLOV_TOL_FACTOR * eps_newton);
    gpu_newton_kr_workspace_t newton_krylov_workspace;
    unsigned long long newton_krylov_eligible = 0;
    /* Residual tolerance of the stage solves: clearly tighter than the IPM
     * tolerance, but not so tight that a cancellation-dominated dense border
     * fails needlessly. */
    const double schur_solve_tolerance =
        fmax(CHAINSDP_GPU_SCHUR_SOLVE_TOL_MIN,
             fmin(CHAINSDP_GPU_SCHUR_SOLVE_TOL_MAX, CHAINSDP_GPU_SCHUR_SOLVE_TOL_FACTOR * eps_newton));

    /* Schur solves for the three Newton right-hand sides. A structured backend
     * solves the tau and predictor columns together, and is used only while its
     * residual check passes; otherwise cuDSS takes over on the same iteration. The
     * solutions of cuDSS are those of the shifted matrix. The refinement of the
     * Newton step below corrects them once their error matters, and until then the
     * shift does good (see gpu_schur_factor). */
    int reg_hold_steps = 0; /* iterations before the shift may decrease again */
    double T_stage_numeric = 0.0;
    double T_solve_refactor = 0.0;
    int stage_numeric_factors = 0;
    int schur_assembly_calls = 0;
    auto factor_schur = [&]() -> int
    {
        schur_assembly_calls++;
        return gpu_schur_factor(S, P, C);
    };
    auto refactor_schur_from_solve = [&]() -> int
    {
        const double begin = chainsdp_wall_seconds();
        const int rc = factor_schur();
        T_solve_refactor += chainsdp_wall_seconds() - begin;
        return rc;
    };
    auto solve_schur_system = [&](const char *rhs_role, const double *d_rhs, double *d_out) -> int
    {
        if (stage_backend_active())
        {
            double relative_residual = INFINITY;
            /* This solve applies the SOC Sherman-Morrison correction and checks
             * and refines against the complete sparse Schur operator. */
            const int rc = gpu_stage_pcr_solve_checked(
                Pstage_pcr, d_rhs, d_out, CHAINSDP_GPU_STAGE_IR_STEPS, schur_solve_tolerance, &relative_residual);
            if (rc == 0)
                return 0;
            if (escalate_stage_pcr_regularization(rhs_role, rc, relative_residual))
                return GPU_SCHUR_RESTART_ITERATION;
            const bool suspended = suspend_stage_pcr(rhs_role, rc, relative_residual);
            if (!suspended && LOG_V(1))
            {
                fprintf(stderr,
                        "[stage] warning: %s solve failed (rc=%d, residual %.3e); switching to full cuDSS\n",
                        rhs_role,
                        rc,
                        relative_residual);
            }
            if (!suspended)
                retire_stage_backend();
            /* A backend switch changes the factorization: replay the unchanged
             * iterate so tau, predictor and corrector come from one operator. */
            return GPU_SCHUR_RESTART_ITERATION;
        }
        return gpu_schur_solve(S, C, d_rhs, d_out);
    };

    /* Checked two-column solve of the stage backend for tau and predictor. A
     * failed residual check on either column makes cuDSS factor once and recompute
     * both, so the columns never come from different backends. */
    auto solve_schur_pair = [&](const double *d_rhs0, const double *d_rhs1, double *d_out0, double *d_out1) -> int
    {
        double residual0 = INFINITY;
        double residual1 = INFINITY;
        int rc = gpu_stage_pcr_solve_pair_checked(Pstage_pcr,
                                                  d_rhs0,
                                                  d_rhs1,
                                                  d_out0,
                                                  d_out1,
                                                  CHAINSDP_GPU_STAGE_IR_STEPS,
                                                  schur_solve_tolerance,
                                                  &residual0,
                                                  &residual1);
        if (rc == 0)
            return 0;
        double retryable_residual = INFINITY;
        if (isfinite(residual0) && isfinite(residual1))
            retryable_residual = fmax(residual0, residual1);
        else if (isfinite(residual0))
            retryable_residual = residual0;
        else if (isfinite(residual1))
            retryable_residual = residual1;
        if (escalate_stage_pcr_regularization("paired solve", rc, retryable_residual))
            return GPU_SCHUR_RESTART_ITERATION;
        const bool suspended = suspend_stage_pcr("paired solve", rc, retryable_residual);
        if (!suspended && LOG_V(1))
            fprintf(stderr,
                    "[stage] warning: paired solve failed (rc=%d, residuals %.3e, %.3e); switching to full cuDSS\n",
                    rc,
                    residual0,
                    residual1);
        if (!suspended)
            retire_stage_backend();
        ensure_chol();
        rc = refactor_schur_from_solve();
        if (rc != 0)
            return rc;
        if (suspended)
            stage_pcr_full_fallback_factors++;
        rc = gpu_schur_solve(S, C, d_rhs0, d_out0);
        return rc != 0 ? rc : gpu_schur_solve(S, C, d_rhs1, d_out1);
    };

    if (profile_wall)
        T_solver_setup = chainsdp_wall_seconds() - t_solver_setup;
    if (LOG_V(2))
    {
        print_subtitle("IPM Iterations (HSD-GPU)");
        print_header();
    }

    double t_start = chainsdp_wall_seconds();
    double T_scale = 0, T_factor = 0, T_step = 0, T_solve = 0, _tp;
    int iter = 0;
    bool replaying_linear_iteration = false;
    /* CUDA graphs of the loop's pure-device per-cone sequences, captured at their
     * first use and replayed afterwards; released after the loop. */
    cudaGraphExec_t cache_wtw_c = nullptr;
    cudaGraphExec_t cache_wtw_rd = nullptr;
    cudaGraphExec_t cache_wtw_dsaff = nullptr;
    cudaGraphExec_t cache_wtw_ds = nullptr;
    bool b_wtw_c = false, b_wtw_rd = false, b_wtw_dsaff = false, b_wtw_ds = false;
    bool d_wtw_c = false, d_wtw_rd = false, d_wtw_dsaff = false, d_wtw_ds = false;

    for (; iter <= maxit; iter++)
    {
        scoped_wall_accumulator_t preamble_profile(profile_wall ? &T_iter_preamble : nullptr);
        /* ---- residuals: rp = b*tau - A*x ; rd = c*tau - A'*y - s ---- */
        gpu_A_mul(P, 1.0, d_x, 0.0, d_rp); /* d_rp = A*x */
        k_residual_axpby<<<ceil_div(m, 256), 256, 0, g_gpu.stream>>>(
            m, P->d_b, tau, d_rp, 1.0, d_rp); /* d_rp = b*tau - A*x */
        gpu_At_mul(P, 1.0, d_y, 0.0, d_Atdy); /* d_Atdy = A'y */
        k_residual_combine<<<ceil_div(nd, 256), 256, 0, g_gpu.stream>>>(nd, P->d_c, tau, d_Atdy, d_s, d_rd);
        double h_metrics[5];
        iteration_metrics_d(P->d_c, d_x, nd, P->d_b, d_y, m, d_s, d_rp, d_rd, d_iter_metrics, h_metrics);
        bool metrics_finite = tau > 0.0 && kappa > 0.0 && isfinite(tau) && isfinite(kappa);
        for (double value : h_metrics)
            metrics_finite = metrics_finite && isfinite(value);
        if (!metrics_finite)
        {
            if (LOG_V(1))
                fprintf(stderr, "[gpu] warning: non-finite convergence metrics at iteration %d\n", iter);
            result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
            break;
        }
        double cx = h_metrics[0];
        double by = h_metrics[1];
        double rg = kappa + cx - by;
        double xsdot = h_metrics[2];
        double mu = (xsdot + tau * kappa) / nu1;
        double pobj = unit * cx / tau + offset, dobj = unit * by / tau + offset;
        double rpn = h_metrics[3] / (tau * P->norm_b);
        double rdn = h_metrics[4] / (tau * P->norm_c);
        double gap = fabs(pobj - dobj) / (1.0 + fabs(pobj) + fabs(dobj));
        const complementarity_metrics_t comp =
            complementarity_metrics(unit * xsdot, unit * mu, tau, unit * kappa, deg, pobj, dobj);
        if (!isfinite(rg) || !isfinite(mu) || !isfinite(pobj) || !isfinite(dobj) || !isfinite(rpn) || !isfinite(rdn) ||
            !isfinite(gap) || !isfinite(comp.gate))
        {
            if (LOG_V(1))
                fprintf(stderr, "[gpu] warning: invalid convergence metric at iteration %d\n", iter);
            result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
            break;
        }
        const double merit = normalized_convergence_merit(rpn, rdn, gap, comp.gate, eps_f, eps_o);

        if (LOG_V(2))
        {
            double el = chainsdp_wall_seconds() - t_start;
            printf("%4d  %7.1f  %+.6e %+.6e  %.2e %.2e %.2e %.2e  t=%.1e "
                   "cmp=%.2e",
                   iter,
                   el,
                   pobj,
                   dobj,
                   rpn,
                   rdn,
                   gap,
                   mu,
                   tau,
                   comp.gate);
            if (last_alpha >= 0)
                printf("  a=%.2e σ=%.2e", last_alpha, last_sigma);
            printf("\n");
        }

        /* A backend switch or a rejected direct solve replays this unchanged
         * iterate; its first pass already updated the best iterate and the stall
         * count, which a replay must not count again. */
        const bool replay = replaying_linear_iteration;
        if (!replay)
        {
            const double previous_best_merit = best_merit;
            const bool material_progress = merit < previous_best_merit * (1.0 - CHAINSDP_IPM_STALL_REL_DROP);
            /* Keep the true minimum even when the improvement is below the stall
             * threshold, so an OPTIMAL iterate is never replaced by a checkpoint
             * just outside the tolerance. */
            if (merit < previous_best_merit)
            {
                best_merit = merit;
                tau_best = tau;
                kappa_best = kappa;
                copy_d(d_x_best, d_x, nd);
                copy_d(d_y_best, d_y, m);
                copy_d(d_s_best, d_s, nd);
            }
            if (material_progress)
            {
                stall = 0;
                /* The recovery budget covers consecutive failures around one point;
                 * real progress renews it. */
                recover_attempts = 0;
            }
            else
            {
                stall++;
            }

            /* The stage backend raises the shift after CHAINSDP_GPU_REG_STALL_ITERS
             * iterations without progress of the normalized merit (a single short step
             * happens in normal convergence and is no reason). */
            if (stage_backend_available() && stall >= CHAINSDP_GPU_REG_STALL_ITERS &&
                S->min_reg < CHAINSDP_SCHUR_REG_MAX)
            {
                double new_reg = S->min_reg * CHAINSDP_SCHUR_REG_GROWTH;
                if (new_reg > CHAINSDP_SCHUR_REG_MAX)
                    new_reg = CHAINSDP_SCHUR_REG_MAX;
                if (LOG_V(2))
                    printf("[gpu] no progress (last step %.0e); raising min_reg %.0e -> %.0e\n",
                           last_alpha,
                           S->min_reg,
                           new_reg);
                S->min_reg = new_reg;
                reg_hold_steps = CHAINSDP_GPU_REG_HOLD_ITERS;
                stall = 0; /* a fresh budget with the larger shift */
            }
            else if (stall == 0 && S->min_reg > CHAINSDP_GPU_REG_DECAY_MIN && recover_cooldown == 0 &&
                     reg_hold_steps == 0)
            {
                /* Progress outside a recovery cooldown: lower the shift again. */
                double new_reg = S->min_reg / CHAINSDP_GPU_REG_DECAY_FACTOR;
                if (stage_backend_active() && new_reg < stage_regularization_floor)
                {
                    new_reg = stage_regularization_floor;
                }
                S->min_reg = new_reg;
            }
            if (recover_cooldown > 0)
                recover_cooldown--;
        }
        else
        {
            replaying_linear_iteration = false;
        }

        /* A suspended stage backend keeps only its immutable symbolic analysis and
         * buffers.  It may own stale numeric factors, but no solve dispatch can
         * reach them while suspended.  Reactivation occurs before assembly only
         * after the IPM has made a substantially larger diagonal regularization
         * part of the Schur operator. */
        if (stage_pcr_suspended && Pstage_pcr != nullptr && gpu_stage_pcr_is_active(Pstage_pcr) &&
            S->min_reg >= stage_pcr_retry_regularization)
        {
            stage_pcr_suspended = false;
            S->skip_chol = 1;
            if (S->min_reg > stage_regularization_floor)
                stage_regularization_floor = S->min_reg;
            stage_pcr_reactivations++;
            if (LOG_V(2))
                fprintf(stderr,
                        "[stage] reactivating the stage PCR at min_reg %.1e (failed at %.1e, threshold %.1e)\n",
                        S->min_reg,
                        stage_pcr_failure_regularization,
                        stage_pcr_retry_regularization);
        }

        /* OPTIMAL below one, when the request agrees. */
        if (merit < 1.0 && !replay)
        {
            bool accepted = true;
            if (request && request->accept)
            {
                chainsdp_result_t *point = (chainsdp_result_t *)safe_calloc(1, sizeof(chainsdp_result_t));
                download_point(point, prob, d_x, d_s, d_y, nd, tau);
                point->iterations = iter;
                accepted = request->accept(request->context, point) != 0;
            }
            if (accepted)
            {
                result->status = CHAINSDP_STATUS_OPTIMAL;
                break;
            }
            if (first_refused < 0)
                first_refused = iter;
        }
        double time_limit = params->termination.time_sec_limit;
        if (time_limit > 0.0 && chainsdp_wall_seconds() - t_start >= time_limit)
        {
            result->status = CHAINSDP_STATUS_TIME_LIMIT;
            break;
        }
        if (iter == maxit)
            break;
        if (stall >= CHAINSDP_IPM_STALL_LIMIT ||
            (first_refused >= 0 && iter - first_refused >= CHAINSDP_IPM_REFUSED_STEPS))
        {
            result->status = CHAINSDP_STATUS_SLOW_PROGRESS;
            if (LOG_V(2))
                printf("[gpu] no more progress; returning the best iterate (%.2g times the tolerances)\n", best_merit);
            break;
        }

        /* When no step can be taken from here on, the best iterate is returned with NUMERICAL_ERROR. */
        preamble_profile.stop();
        scoped_wall_accumulator_t newton_profile(profile_wall ? &T_newton_wall : nullptr);

        /* Central-path recovery. A failed scaling, factorization or solve means the
         * iterate is too close to the cone boundary (x_i -> 0 with s_i bounded
         * makes W and H blow up), which no regularization fixes. The best iterate
         * is moved toward the analytic center,
         *     x <- (1 - beta) x_best + beta e,   s <- (1 - beta) s_best + beta dual_start e,
         * e the cone identity, which bounds W; a moderate shift increase handles
         * the remaining ill-conditioning. Returns 0 when the iteration can go on. */
        auto try_recover = [&](const char *why) -> int
        {
            if (recover_attempts >= CHAINSDP_GPU_RECOVERY_ATTEMPTS)
                return 1;
            recover_attempts++;
            total_recoveries++;
            /* The first attempt restores the best iterate unchanged (beta = 0), so a
             * small KKT residual is not thrown back to O(1); later ones mix toward
             * the analytic center. */
            static const double betas[] = CHAINSDP_GPU_RECOVERY_BETAS;
            constexpr int beta_count = (int)(sizeof(betas) / sizeof(betas[0]));
            double beta = betas[(recover_attempts <= beta_count ? recover_attempts : beta_count) - 1];
            if (LOG_V(1))
                fprintf(stderr,
                        "[gpu] warning: %s failed at iteration %d; recovery %d (beta %.2f)\n",
                        why,
                        iter,
                        recover_attempts,
                        beta);
            /* Start from the best iterate if there is one, else the current one. */
            if (best_merit < 1e300)
            {
                copy_d(d_x, d_x_best, nd);
                copy_d(d_y, d_y_best, m);
                copy_d(d_s, d_s_best, nd);
                tau = tau_best;
                kappa = kappa_best;
            }
            gpu_cone_identity(P, d_dx_aff); /* free here: e */
            scale_d(1.0 - beta, d_x, nd);
            daxpy_d(beta, d_dx_aff, d_x, nd);
            scale_d(1.0 - beta, d_s, nd);
            daxpy_d(beta * dual_start, d_dx_aff, d_s, nd);
            /* The analytic center has y = 0, so y is scaled as well. */
            scale_d(1.0 - beta, d_y, m);
            tau = (1.0 - beta) * tau + beta;
            kappa = (1.0 - beta) * kappa + beta * dual_start;
            /* A moderate shift increase for the remaining ill-conditioning. */
            S->min_reg = fmax(S->min_reg, fmin(CHAINSDP_SCHUR_REG_MAX, S->min_reg * CHAINSDP_SCHUR_REG_GROWTH));
            recover_cooldown = CHAINSDP_GPU_RECOVERY_COOLDOWN;
            stall = 0;
            stage_pcr_failed_regs_this_iter.clear();
            return 0;
        };

        _tp = chainsdp_wall_seconds();
        if (gpu_compute_scaling(P, d_x, d_s) != 0)
        {
            if (try_recover("the NT scaling") == 0)
                continue;
            result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
            break;
        }
        if (gpu_cone_inverse(P, d_s, d_sinv) != 0)
        {
            if (try_recover("the cone inverse") == 0)
                continue;
            result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
            break;
        }
        T_scale += chainsdp_wall_seconds() - _tp;

        _tp = chainsdp_wall_seconds();
        int finfo = 0;
        const bool factoring_while_stage_suspended = stage_pcr_suspended && stage_backend_available();
        if (!S->skip_chol)
            ensure_chol();
        finfo = factor_schur();
        if (factoring_while_stage_suspended)
            stage_pcr_full_fallback_factors++;
        /* The stage backend owns only the rank-0 factor: gpu_schur_factor above
         * assembled and regularized H. Factor the stage interiors and the reduced
         * separator, then prepare the SOC correction before any Newton direction
         * uses this operator. */
        if (stage_backend_active() && finfo == 0)
        {
            auto factor_and_prepare_stage = [&](double *out_numerical_residual) -> int
            {
                if (out_numerical_residual)
                    *out_numerical_residual = INFINITY;
                const double stage_factor_begin = chainsdp_wall_seconds();
                int info = gpu_stage_pcr_factor(Pstage_pcr);
                T_stage_numeric += chainsdp_wall_seconds() - stage_factor_begin;
                stage_numeric_factors++;
                if (info != 0)
                    return info;
                /* The first pair of this factor may take the base solve of the SOC along. */
                double soc_base_residual = 0.0;
                if (!gpu_stage_pcr_supports_fused_smw_pair(Pstage_pcr))
                    info = gpu_stage_pcr_prepare_smw(
                        Pstage_pcr, CHAINSDP_GPU_STAGE_IR_STEPS, schur_solve_tolerance, &soc_base_residual);
                if (out_numerical_residual && isfinite(soc_base_residual))
                    *out_numerical_residual = soc_base_residual;
                if (info != 0 && LOG_V(1))
                    fprintf(stderr,
                            "[stage] warning: SOC preparation failed (rc=%d, residual %.3e)\n",
                            info,
                            soc_base_residual);
                return info;
            };
            double stage_failure_residual = INFINITY;
            int stage_info = factor_and_prepare_stage(&stage_failure_residual);
            /* At the default shift the reduced matrix can be numerically
             * rank-deficient (where full cuDSS would quietly perturb a pivot), and a
             * nominally successful dense solve can be just as unusable, so a failed
             * SOC base residual counts too. Rebuild the iteration once with an
             * explicit floor, used by H, the SOC preparation, the residual checks
             * and every Newton column alike. */
            if (stage_info != 0 && stage_backend_active() && CHAINSDP_GPU_STAGE_RETRY_REG > S->min_reg)
            {
                stage_regularization_floor = CHAINSDP_GPU_STAGE_RETRY_REG;
                S->min_reg = stage_regularization_floor;
                if (LOG_V(1))
                    fprintf(stderr,
                            "[stage] warning: stage factorization failed; retrying with regularization %.1e\n",
                            S->min_reg);
                stage_info = factor_schur();
                if (stage_info == 0)
                    stage_info = factor_and_prepare_stage(&stage_failure_residual);
            }
            while (stage_info != 0 && stage_backend_active() &&
                   escalate_stage_pcr_regularization("factor/SOC preparation", stage_info, stage_failure_residual))
            {
                stage_info = factor_schur();
                if (stage_info == 0)
                {
                    stage_info = factor_and_prepare_stage(&stage_failure_residual);
                }
            }
            if (stage_info != 0)
            {
                const bool suspended = suspend_stage_pcr("factor/SOC preparation", stage_info, stage_failure_residual);
                if (!suspended && LOG_V(1))
                    fprintf(stderr,
                            "[stage] warning: factorization or SOC preparation failed (rc=%d); switching to full "
                            "cuDSS\n",
                            stage_info);
                if (!suspended)
                    retire_stage_backend();
                ensure_chol();
                /* Reassembly starts from zero, so the shift is not added twice. */
                finfo = factor_schur();
                if (suspended)
                    stage_pcr_full_fallback_factors++;
            }
        }
        T_factor += chainsdp_wall_seconds() - _tp;
        if (finfo != 0)
        {
            if (LOG_V(3))
                fprintf(stderr, "[gpu] Schur factorization info %d at iteration %d\n", finfo, iter);
            if (finfo == GPU_SCHUR_FACTOR_UNAVAILABLE)
            {
                result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
                break;
            }
            if (try_recover("the Schur factorization") == 0)
                continue;
            result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
            break;
        }

        /* tau-coupling */
        run_cached_graph(cache_wtw_c, b_wtw_c, d_wtw_c, [&]() { gpu_apply_WtW(P, P->d_c, d_Wc); });
        gpu_A_mul(P, 1.0, d_Wc, 0.0, d_Awc);
        double cWc = dot_d(P->d_c, d_Wc, nd);
        k_qv_pv<<<ceil_div(m, 256), 256, 0, g_gpu.stream>>>(m, d_Awc, P->d_b, d_qv, d_pv);

        /* The affine right-hand side depends on the residual and the scaling, not
         * on the tau solution: form it first so both columns share one solve. */
        run_cached_graph(cache_wtw_rd, b_wtw_rd, d_wtw_rd, [&]() { gpu_apply_WtW(P, d_rd, d_Wrd); });
        gpu_A_mul(P, 1.0, d_Wrd, 0.0, d_AWrd);
        double cWrd = dot_d(P->d_c, d_Wrd, nd);
        k_r1_aff<<<ceil_div(m, 256), 256, 0, g_gpu.stream>>>(m, P->d_b, tau, d_AWrd, d_r1);
        double r2 = -rg + cx + cWrd + kappa;

        const bool used_pair = stage_backend_active();
        _tp = chainsdp_wall_seconds();
        int solve_info = used_pair ? solve_schur_pair(d_qv, d_r1, d_u2, d_u1) : solve_schur_system("tau", d_qv, d_u2);
        T_solve += chainsdp_wall_seconds() - _tp;
        if (solve_info != 0)
        {
            if (solve_info == GPU_SCHUR_RESTART_ITERATION)
            {
                /* No direction is used yet: restart from the residuals, so tau,
                 * predictor and corrector all come from the new operator. */
                replaying_linear_iteration = true;
                stage_pcr_iteration_replays++;
                iter--;
                continue;
            }
            if (try_recover(used_pair ? "tau+affine Schur solve" : "tau Schur solve") == 0)
                continue;
            result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
            break;
        }
        double p_u2 = dot_d(d_pv, d_u2, m);
        double gscal = -(cWc + kappa / tau);
        double denomT = p_u2 + gscal;
        /* Two large, nearly equal numbers: near the solution their difference is
         * below their rounding, and can come out as zero. The equation for tau then
         * says nothing, and tau stays: dtau = 0. */
        if (denomT == 0.0)
            denomT = INFINITY;
        if (!isfinite(cWc) || !isfinite(p_u2) || isnan(denomT))
        {
            if (try_recover("tau Schur denominator") == 0)
                continue;
            result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
            break;
        }

        if (!used_pair)
        {
            _tp = chainsdp_wall_seconds();
            solve_info = solve_schur_system("predictor", d_r1, d_u1);
            T_solve += chainsdp_wall_seconds() - _tp;
            if (solve_info != 0)
            {
                if (solve_info == GPU_SCHUR_RESTART_ITERATION)
                {
                    replaying_linear_iteration = true;
                    iter--;
                    continue;
                }
                if (try_recover("affine Schur solve") == 0)
                    continue;
                result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
                break;
            }
        }
        double dtau_aff = (r2 - dot_d(d_pv, d_u1, m)) / denomT;
        if (!isfinite(cWrd) || !isfinite(r2) || !isfinite(dtau_aff))
        {
            if (try_recover("affine direction") == 0)
                continue;
            result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
            break;
        }
        k_dy_combine<<<ceil_div(m, 256), 256, 0, g_gpu.stream>>>(m, d_u1, dtau_aff, d_u2, d_dy);
        gpu_At_mul(P, 1.0, d_dy, 0.0, d_Atdy);
        k_ds_aff<<<ceil_div(nd, 256), 256, 0, g_gpu.stream>>>(nd, d_rd, d_Atdy, P->d_c, dtau_aff, d_ds_aff);
        run_cached_graph(cache_wtw_dsaff, b_wtw_dsaff, d_wtw_dsaff, [&]() { gpu_apply_WtW(P, d_ds_aff, d_Wds); });
        k_dx_aff<<<ceil_div(nd, 256), 256, 0, g_gpu.stream>>>(nd, d_x, d_Wds, d_dx_aff);
        double dkap_aff = -kappa - (kappa / tau) * dtau_aff;
        if (!isfinite(dkap_aff))
        {
            if (try_recover("affine embedding direction") == 0)
                continue;
            result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
            break;
        }

        _tp = chainsdp_wall_seconds();
        double a_p = gpu_max_step(P, d_x, d_dx_aff);
        double a_d = gpu_max_step(P, d_s, d_ds_aff);
        T_step += chainsdp_wall_seconds() - _tp;
        const double a_p_aff = a_p;
        const double a_d_aff = a_d;
        const double a_tau_aff = dtau_aff < 0 ? -tau / dtau_aff : INFINITY;
        const double a_kappa_aff = dkap_aff < 0 ? -kappa / dkap_aff : INFINITY;
        /* One affine step length for the primal and the dual direction. */
        const double affine_step = fmin(fmin(1.0, fmin(a_p_aff, a_tau_aff)), fmin(1.0, fmin(a_d_aff, a_kappa_aff)));
        if (!isfinite(affine_step) || affine_step <= 0.0)
        {
            if (try_recover("affine max-step") == 0)
                continue;
            result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
            break;
        }

        launch_mu_aff_term(nd, d_x, d_dx_aff, affine_step, d_s, d_ds_aff, affine_step, d_mu_aff_part, g_gpu.stream);
        double h_part;
        CUDA_CHECK(cudaMemcpyAsync(&h_part, d_mu_aff_part, sizeof(double), cudaMemcpyDeviceToHost, g_gpu.stream));
        CUDA_CHECK(cudaStreamSynchronize(g_gpu.stream));
        double mu_aff = (h_part + (tau + affine_step * dtau_aff) * (kappa + affine_step * dkap_aff)) / nu1;
        double sigma = (mu > 0) ? (mu_aff / mu) : 0.0;
        sigma = sigma * sigma * sigma;
        if (sigma > 1.0)
            sigma = 1.0;
        if (sigma < 0.0)
            sigma = 0.0;
        if (!isfinite(h_part) || !isfinite(mu_aff) || !isfinite(sigma))
        {
            if (try_recover("centering parameter") == 0)
                continue;
            result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
            break;
        }

        /* Mehrotra's second-order term in NT coordinates (lambda^{-1} o (p o q)
         * would be wrong for SOC and PSD blocks). */
        if (gpu_second_order_term(P, d_dx_aff, d_ds_aff, d_corr) != 0)
        {
            if (try_recover("the second-order term") == 0)
                continue;
            result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
            break;
        }
        gpu_A_mul(P, 1.0, d_corr, 0.0, d_Acorr);
        double c_corr = dot_d(P->d_c, d_corr, nd);
        double rcT = sigma * mu - tau * kappa - dtau_aff * dkap_aff;

        /* The corrector removes the part 1 - sigma of the residuals, so that they and mu fall at the same rate. Residuals
         * that fall faster lead away from the central path: without an interior there are no centered points with
         * such residuals, and the steps become tiny. */
        gpu_A_mul(P, 1.0, d_sinv, 0.0, d_Asinv);
        double c_sinv = dot_d(P->d_c, d_sinv, nd);
        k_r1_corr<<<ceil_div(m, 256), 256, 0, g_gpu.stream>>>(
            m, P->d_b, tau, sigma, mu, d_rp, d_Asinv, d_Acorr, d_AWrd, d_r1);
        const double removed = 1.0 - sigma;
        CUBLAS_CHECK(cublasDscal(g_gpu.cublas, m, &removed, d_rp, 1));
        CUBLAS_CHECK(cublasDscal(g_gpu.cublas, nd, &removed, d_rd, 1));
        rg *= removed;
        r2 = -rg + cx - sigma * mu * c_sinv + c_corr + removed * cWrd - rcT / tau;
        _tp = chainsdp_wall_seconds();
        solve_info = solve_schur_system("corrector", d_r1, d_u1);
        T_solve += chainsdp_wall_seconds() - _tp;
        if (solve_info != 0)
        {
            if (solve_info == GPU_SCHUR_RESTART_ITERATION)
            {
                /* The iterate is unchanged: replay the iteration without using a
                 * recovery attempt. */
                replaying_linear_iteration = true;
                stage_pcr_iteration_replays++;
                iter--;
                continue;
            }
            if (try_recover("corrector Schur solve") == 0)
                continue;
            result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
            break;
        }
        double dtau = (r2 - dot_d(d_pv, d_u1, m)) / denomT;
        if (!isfinite(c_corr) || !isfinite(rcT) || !isfinite(c_sinv) || !isfinite(r2) || !isfinite(dtau))
        {
            if (try_recover("corrector direction") == 0)
                continue;
            result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
            break;
        }
        k_dy_combine<<<ceil_div(m, 256), 256, 0, g_gpu.stream>>>(m, d_u1, dtau, d_u2, d_dy);
        gpu_At_mul(P, 1.0, d_dy, 0.0, d_Atdy);
        k_ds_aff<<<ceil_div(nd, 256), 256, 0, g_gpu.stream>>>(nd, d_rd, d_Atdy, P->d_c, dtau, d_ds);
        run_cached_graph(cache_wtw_ds, b_wtw_ds, d_wtw_ds, [&]() { gpu_apply_WtW(P, d_ds, d_Wds); });
        k_dx_corr<<<ceil_div(nd, 256), 256, 0, g_gpu.stream>>>(nd, d_x, sigma * mu, d_sinv, d_corr, d_Wds, d_dx);
        double dkap = rcT / tau - (kappa / tau) * dtau;
        if (!isfinite(dkap))
        {
            if (try_recover("corrector embedding direction") == 0)
                continue;
            result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
            break;
        }

        if (newton_krylov && C && !stage_backend_active() && fmax(rpn, rdn) < CHAINSDP_GPU_NEWTON_GATE_RESIDUAL)
        {
            ++newton_krylov_eligible;
            gpu_newton_kr_context_t krylov_context{P,    d_x,  d_rp, d_rd,    d_sinv, d_corr, d_u2,       d_pv,
                                                   d_dx, d_ds, d_dy, d_Acorr, d_scr,  d_Atdy, d_AWrd,     d_Asinv,
                                                   d_r1, d_u1, tau,  kappa,   rg,     rcT,    sigma * mu, denomT};
            gpu_refine_newton_fgmres(
                krylov_context,
                [&](const double *rhs, double *solution)
                {
                    /* An approximate right preconditioner; the full operator decides. */
                    return gpu_schur_solve(S, C, rhs, solution);
                },
                newton_krylov_workspace,
                CHAINSDP_GPU_NEWTON_KRYLOV_STEPS,
                newton_krylov_tolerance,
                eps_newton,
                P->norm_b,
                h_metrics[3],
                &dtau,
                &dkap,
                iter,
                first_refused >= 0 ? refused_primal_weight : 1.0);
        }

        _tp = chainsdp_wall_seconds();
        a_p = gpu_max_step(P, d_x, d_dx);
        a_d = gpu_max_step(P, d_s, d_ds);
        T_step += chainsdp_wall_seconds() - _tp;
        double alpha = fmin(a_p, a_d);
        const double a_tau = dtau < 0 ? -tau / dtau : INFINITY;
        const double a_kappa = dkap < 0 ? -kappa / dkap : INFINITY;
        alpha = fmin(alpha, a_tau);
        alpha = fmin(alpha, a_kappa);
        alpha *= gam;
        if (alpha > 1.0)
            alpha = 1.0;
        double next_tau = tau + alpha * dtau;
        double next_kappa = kappa + alpha * dkap;
        if (!isfinite(alpha) || alpha <= 0.0 || !(next_tau > 0.0) || !(next_kappa > 0.0) || !isfinite(next_tau) ||
            !isfinite(next_kappa))
        {
            if (try_recover("corrector max-step") == 0)
                continue;
            result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
            break;
        }
        last_alpha = alpha;
        last_sigma = sigma;
        daxpy_d(alpha, d_dx, d_x, nd);
        daxpy_d(alpha, d_ds, d_s, nd);
        daxpy_d(alpha, d_dy, d_y, m);
        tau = next_tau;
        kappa = next_kappa;
        stage_pcr_failed_regs_this_iter.clear();
        if (reg_hold_steps > 0)
            reg_hold_steps--;
    }
    const double t_loop_finalize = profile_wall ? chainsdp_wall_seconds() : 0.0;
    /* Release the loop's CUDA graphs. */
    if (cache_wtw_c)
        cudaGraphExecDestroy(cache_wtw_c);
    if (cache_wtw_rd)
        cudaGraphExecDestroy(cache_wtw_rd);
    if (cache_wtw_dsaff)
        cudaGraphExecDestroy(cache_wtw_dsaff);
    if (cache_wtw_ds)
        cudaGraphExecDestroy(cache_wtw_ds);

    if (LOG_V(1))
    {
        double T_other = T_newton_wall - T_scale - T_factor - T_step - T_solve;
        fprintf(stderr,
                "[gpu profile] newton-wall=%.1f ms  scale=%.1f ms  factor=%.1f ms "
                "(assemblies=%d stage=%d full-attempts=%d)  maxstep=%.1f ms  "
                "solve=%.1f ms  other=%.1f ms\n",
                1000.0 * T_newton_wall,
                1000.0 * T_scale,
                1000.0 * T_factor,
                schur_assembly_calls,
                stage_numeric_factors,
                S->nfac,
                1000.0 * T_step,
                1000.0 * T_solve,
                1000.0 * T_other);
    }
    if (LOG_V(3))
    {
        if (total_recoveries > 0)
            fprintf(stderr, "[gpu] stability: central-path recoveries=%d\n", total_recoveries);
        if (stage_numeric_factors > 0)
            fprintf(stderr,
                    "[stage] numeric factorization: %.2f s (%d calls, %.1f ms per call)\n",
                    T_stage_numeric,
                    stage_numeric_factors,
                    1000.0 * T_stage_numeric / stage_numeric_factors);
        if (Pstage_pcr != nullptr || stage_pcr_suspensions > 0 || stage_pcr_permanent_retirements > 0)
        {
            fprintf(stderr,
                    "[stage] stage PCR: suspensions=%d reactivations=%d reg-escalations=%d iteration-replays=%d "
                    "full-fallback-factors=%d permanent-retirements=%d",
                    stage_pcr_suspensions,
                    stage_pcr_reactivations,
                    stage_pcr_reg_escalations,
                    stage_pcr_iteration_replays,
                    stage_pcr_full_fallback_factors,
                    stage_pcr_permanent_retirements);
            if (stage_pcr_suspended)
            {
                fprintf(stderr, " suspended-next-reg=%.1e", stage_pcr_retry_regularization);
            }
            fprintf(stderr, "\n");
        }
        if (T_solve_refactor > 0.0)
            fprintf(
                stderr, "[gpu] refactorizations during solves: %.1f ms (part of solve)\n", 1000.0 * T_solve_refactor);
    }
    if (profile_wall)
        T_loop_finalize = chainsdp_wall_seconds() - t_loop_finalize;

    const double t_final_metrics_d2h = profile_wall ? chainsdp_wall_seconds() : 0.0;

    /* ---- result: best iterate, unscale by tau ---- */
    if (best_merit < 1e300)
    {
        copy_d(d_x, d_x_best, nd);
        copy_d(d_y, d_y_best, m);
        copy_d(d_s, d_s_best, nd);
        tau = tau_best;
        kappa = kappa_best;
    }
    double itau = (tau > 0) ? 1.0 / tau : 1.0;
    scale_d(itau, d_x, nd);
    scale_d(itau, d_s, nd);
    scale_d(itau, d_y, m);

    /* Recompute every reported metric from the returned (best, unscaled)
     * iterate. */
    gpu_A_mul(P, 1.0, d_x, 0.0, d_rp);
    k_residual_axpby<<<ceil_div(m, 256), 256, 0, g_gpu.stream>>>(m, P->d_b, 1.0, d_rp, 1.0, d_rp);
    gpu_At_mul(P, 1.0, d_y, 0.0, d_Atdy);
    k_residual_combine<<<ceil_div(nd, 256), 256, 0, g_gpu.stream>>>(nd, P->d_c, 1.0, d_Atdy, d_s, d_rd);
    double final_metrics[5];
    iteration_metrics_d(P->d_c, d_x, nd, P->d_b, d_y, m, d_s, d_rp, d_rd, d_iter_metrics, final_metrics);
    bool final_metrics_finite = true;
    for (double value : final_metrics)
        final_metrics_finite = final_metrics_finite && isfinite(value);
    if (!final_metrics_finite)
        result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
    result->primal_objective_value = unit * final_metrics[0] + offset;
    result->dual_objective_value = unit * final_metrics[1] + offset;
    result->absolute_primal_residual = final_metrics[3];
    result->relative_primal_residual = result->absolute_primal_residual / P->norm_b;
    result->absolute_dual_residual = final_metrics[4];
    result->relative_dual_residual = result->absolute_dual_residual / P->norm_c;
    result->objective_gap = fabs(result->primal_objective_value - result->dual_objective_value);
    result->relative_objective_gap =
        result->objective_gap / (1.0 + fabs(result->primal_objective_value) + fabs(result->dual_objective_value));

    /* final_metrics[2] is x's of the returned iterate (tau = 1). Re-evaluate the
     * convergence gate in these coordinates; the reported residuals and gap stay
     * the plain quantities. */
    const double recovered_kappa = (tau > 0.0 && isfinite(tau)) ? kappa / tau : INFINITY;
    const double final_mu = (final_metrics[2] + recovered_kappa) / nu1;
    const complementarity_metrics_t final_comp = complementarity_metrics(unit * final_metrics[2],
                                                                         unit * final_mu,
                                                                         1.0,
                                                                         unit * recovered_kappa,
                                                                         deg,
                                                                         result->primal_objective_value,
                                                                         result->dual_objective_value);
    const double final_merit = normalized_convergence_merit(result->relative_primal_residual,
                                                            result->relative_dual_residual,
                                                            result->relative_objective_gap,
                                                            final_comp.gate,
                                                            eps_f,
                                                            eps_o);
    if (!isfinite(final_comp.gate) || !isfinite(final_merit))
    {
        result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
    }
    else if (result->status == CHAINSDP_STATUS_OPTIMAL && !(final_merit < 1.0))
    {
        /* Never report OPTIMAL for an iterate that misses the tolerances (for
         * example after a near-tie checkpoint). */
        result->status = CHAINSDP_STATUS_SLOW_PROGRESS;
        if (LOG_V(1))
            fprintf(stderr,
                    "[gpu] warning: the returned iterate misses the tolerances (normalized merit %.3e); "
                    "reporting SLOW_PROGRESS\n",
                    final_merit);
    }
    if (LOG_V(3))
    {
        fprintf(stderr,
                "[gpu] final metrics: pres=%.3e dres=%.3e gap=%.3e "
                "complementarity=%.3e (cone-avg=%.3e embedding=%.3e "
                "hsd-avg=%.3e) normalized-merit=%.3e\n",
                result->relative_primal_residual,
                result->relative_dual_residual,
                result->relative_objective_gap,
                final_comp.gate,
                final_comp.cone_average,
                final_comp.embedding,
                final_comp.hsd_average,
                final_merit);
    }

    download_point(result, prob, d_x, d_s, d_y, nd, 1.0);
    result->iterations = iter;

    if (profile_wall)
        T_final_metrics_d2h = chainsdp_wall_seconds() - t_final_metrics_d2h;
    const double t_teardown = profile_wall ? chainsdp_wall_seconds() : 0.0;

    if (newton_krylov)
    {
        const auto &k = newton_krylov_workspace;
        if (LOG_V(3))
            fprintf(stderr,
                    "[gpu] Newton FGMRES: eligible=%llu checks=%llu triggered=%llu steps=%llu improved=%llu "
                    "certified=%llu preconditioner-failures=%llu resource-rejections=%llu allocations=%llu "
                    "reuses=%llu bytes=%zu readbacks=%llu seconds=%.3g budget=%d tol=%.3e forcing=%g "
                    "forcing-checks=%llu forcing-skips=%llu forcing-seconds=%.3g\n",
                    newton_krylov_eligible,
                    k.calls,
                    k.triggered,
                    k.total_steps,
                    k.improved,
                    k.certified,
                    k.preconditioner_failures,
                    k.resource_rejections,
                    k.allocations,
                    k.reuses,
                    k.bytes,
                    k.metric_readbacks,
                    k.seconds,
                    CHAINSDP_GPU_NEWTON_KRYLOV_STEPS,
                    newton_krylov_tolerance,
                    CHAINSDP_GPU_NEWTON_KRYLOV_FORCING,
                    k.forcing_checks,
                    k.forcing_skips,
                    k.forcing_seconds);
        newton_krylov_workspace.release();
    }
    /* free device */
    cudaFree(d_x);
    cudaFree(d_s);
    cudaFree(d_y);
    cudaFree(d_dx);
    cudaFree(d_ds);
    cudaFree(d_dy);
    cudaFree(d_rp);
    cudaFree(d_rd);
    cudaFree(d_sinv);
    cudaFree(d_Wrd);
    cudaFree(d_Wds);
    cudaFree(d_Atdy);
    cudaFree(d_Wc);
    cudaFree(d_Awc);
    cudaFree(d_qv);
    cudaFree(d_pv);
    cudaFree(d_u1);
    cudaFree(d_u2);
    cudaFree(d_r1);
    cudaFree(d_Asinv);
    cudaFree(d_AWrd);
    cudaFree(d_Acorr);
    cudaFree(d_scr);
    cudaFree(d_corr);
    cudaFree(d_dx_aff);
    cudaFree(d_ds_aff);
    cudaFree(d_mu_aff_part);
    cudaFree(d_iter_metrics);
    cudaFree(d_x_best);
    cudaFree(d_y_best);
    cudaFree(d_s_best);
    gpu_chol_free(C);
    if (Pstage_pcr)
        gpu_stage_pcr_free(Pstage_pcr);
    gpu_schur_free(S);
    gpu_problem_free(P);
    if (profile_wall && LOG_V(3))
    {
        T_teardown = chainsdp_wall_seconds() - t_teardown;
        const double total_wall = chainsdp_wall_seconds() - t_profile_entry;
        const double accounted = T_entry_context + T_handle_startup + T_problem_build + T_solver_setup +
            T_iter_preamble + T_newton_wall + T_loop_finalize + T_final_metrics_d2h + T_teardown;
        const double unattributed = total_wall - accounted;
        fprintf(stderr,
                "[gpu] wall time: total=%.3fs entry/context=%.3fs "
                "cold-handles=%.3fs problem-build=%.3fs "
                "schur+backend+state-setup=%.3fs\n",
                total_wall,
                T_entry_context,
                T_handle_startup,
                T_problem_build,
                T_solver_setup);
        fprintf(stderr,
                "[gpu] wall time: iteration-preamble=%.3fs newton=%.3fs "
                "loop-finalize=%.3fs final-metrics+d2h=%.3fs teardown=%.3fs "
                "unattributed=%.3fs\n",
                T_iter_preamble,
                T_newton_wall,
                T_loop_finalize,
                T_final_metrics_d2h,
                T_teardown,
                unattributed);
    }
    result->solve_seconds = chainsdp_wall_seconds() - t_solve_entry;
    return result;
}

extern "C" chainsdp_result_t *
ipm_solve_gpu(const chainsdp_problem_t *prob, const chainsdp_parameters_t *params, const ipm_request_t *request)
{
    chainsdp_blas_runtime_init();
    (void)cudaGetLastError(); /* the checks of this solve must not see the error of an earlier one */
    try
    {
        return solve_ipm_gpu_impl(prob, params, request);
    }
    catch (const gpu_error_t &)
    {
    }
    catch (const std::exception &error)
    {
        fprintf(stderr, "[gpu] error: %s\n", error.what());
    }
    return NULL;
}
