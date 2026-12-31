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

#include <chainsdp/chainsdp.h>
#include <cuda_runtime.h>
#include "ipm_gpu_internal.cuh" // Only for explicit cached-handle cleanup.
#include "ipm_solve.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// End-to-end check of the SOS side, including a genuinely free variable.
//
//   max rho,  1 + (u+h)^2 - rho = [1,u] Q [1,u]',  Q >= 0.
//
// Store rho = sign*z, where z is free. The public in-memory model minimizes
// -sign*z (the NPZ loader performs this sign conversion for SOS input).
// Its optimum is rho=1, z=sign, Q=[[h*h,h],[h,1]]. The second fixture uses
// z=-rho and h=.5, exercising a negative free optimum and a nonzero offdiag.
//
// A CPU control is available with --cpu; the default tests the GPU
// public solver and returns CTest's SKIP=77 if no CUDA device is available.
// No NPZ/TXT adapter or device matvec is used by the independent checker.
namespace
{

constexpr double kSolveTolerance = 1e-5;
constexpr double kAcceptTolerance = 1e-4;
constexpr double kMetadataTolerance = 1e-8;
constexpr double kSqrt2 = 1.4142135623730950488;

double norm(const double *values, int count)
{
    double result = 0.0;
    for (int i = 0; i < count; ++i)
        result = std::hypot(result, values[i]);
    return result;
}

double minimum_eigenvalue(double a, double b, double c)
{
    return 0.5 * (a + c - std::hypot(a - c, 2.0 * b));
}

bool bounded(const char *case_name, const char *quantity, double value, double limit)
{
    if (std::isfinite(value) && value <= limit)
        return true;
    std::fprintf(stderr, "%s: %s=%.17g exceeds %.17g\n", case_name, quantity, value, limit);
    return false;
}

bool agrees(const char *case_name, const char *quantity, double actual, double expected)
{
    const double scale = 1.0 + std::fabs(expected);
    if (std::isfinite(actual) && std::isfinite(expected) && std::fabs(actual - expected) <= kMetadataTolerance * scale)
        return true;
    std::fprintf(stderr, "%s: %s reported=%.17g independently=%.17g\n", case_name, quantity, actual, expected);
    return false;
}

chainsdp_problem_t *make_problem(double sign, double shift)
{
    int dimensions[] = {2};
    double rhs[] = {1.0 + shift * shift, 2.0 * shift, 1.0};
    int constraint[] = {0, 1, 2}, cone[] = {0, 0, 0};
    int row[] = {0, 0, 1}, column[] = {0, 1, 1};
    double coefficient[] = {1.0, 1.0, 1.0};
    chainsdp_psd_constraint_t psd = {constraint, cone, row, column, coefficient};
    int free_row[] = {0}, free_column[] = {0};
    double free_coefficient[] = {sign}, cost[] = {-sign};
    chainsdp_free_constraint_t free_part = {free_row, free_column, free_coefficient};

    chainsdp_model_t basic = {};
    basic.num_constraints = 3;
    basic.num_psd_blocks = 1;
    basic.num_free = 1;
    basic.psd_constraint_nnz = 3;
    basic.free_constraint_nnz = 1;
    basic.psd_block_orders = dimensions;
    basic.right_hand_side = rhs;
    basic.psd_constraints = &psd;
    basic.free_constraints = &free_part;
    basic.free_objective = cost;
    // chainsdp_problem_create copies caller-owned arrays; basic uses stack storage.
    return chainsdp_problem_create(&basic);
}

bool check_result(const char *name, double sign, double shift, const chainsdp_result_t *result)
{
    if (!result || !result->primal_solution || !result->free_solution || !result->dual_solution ||
        !result->slack_solution || result->psd_length != 3 || result->num_constraints != 3 ||
        result->num_psd_blocks != 1 || result->num_free != 1)
    {
        std::fprintf(stderr, "%s: missing result or unexpected solution dimensions\n", name);
        return false;
    }

    // Q and its slack in svec form.
    const double *x = result->primal_solution;
    const double *s = result->slack_solution;
    const double *y = result->dual_solution;
    const double z = result->free_solution[0];
    for (int i = 0; i < 3; ++i)
    {
        if (!std::isfinite(x[i]) || !std::isfinite(s[i]) || !std::isfinite(y[i]) || !std::isfinite(z))
        {
            std::fprintf(stderr, "%s: non-finite entry %d\n", name, i);
            return false;
        }
    }

    const double q00 = x[0], q01 = x[1] / kSqrt2, q11 = x[2];
    const double rho = sign * z;
    const double s00 = s[0], s01 = s[1] / kSqrt2, s11 = s[2];
    const double rhs[] = {1.0 + shift * shift, 2.0 * shift, 1.0};
    const double norm_b = 1.0 + std::fabs(rhs[0]) + std::fabs(rhs[1]) + std::fabs(rhs[2]);
    const double norm_c = 2.0; // 1 + |-sign|.
    const double primal[] = {q00 + sign * z - rhs[0], 2.0 * q01 - rhs[1], q11 - rhs[2]};
    const double absolute_primal = norm(primal, 3);
    const double relative_primal = absolute_primal / norm_b;

    // Free-variable stationarity has no slack for z.
    const double dual[] = {-y[0] - s[0], -kSqrt2 * y[1] - s[1], -y[2] - s[2], -sign - sign * y[0]};
    const double relative_dual = norm(dual, 4) / norm_c;

    const double pobj = -rho;
    const double dobj = rhs[0] * y[0] + rhs[1] * y[1] + rhs[2] * y[2];
    const double absolute_gap = std::fabs(pobj - dobj);
    const double objective_scale = 1.0 + std::fabs(pobj) + std::fabs(dobj);
    const double relative_gap = absolute_gap / objective_scale;
    const double trace_qs = x[0] * s[0] + x[1] * s[1] + x[2] * s[2];
    const double complementarity = std::fabs(trace_qs) / (2.0 * objective_scale);
    const double q_scale = 1.0 + norm(x, 3), s_scale = 1.0 + norm(s, 3);
    const double primal_cone = std::max(0.0, -minimum_eigenvalue(q00, q01, q11)) / q_scale;
    const double dual_cone = std::max(0.0, -minimum_eigenvalue(s00, s01, s11)) / s_scale;

    bool ok = true;
    if (result->status != CHAINSDP_STATUS_OPTIMAL)
    {
        std::fprintf(stderr, "%s: termination=%s\n", name, chainsdp_status_string(result->status));
        ok = false;
    }
    ok &= bounded(name, "|rho-1|", std::fabs(rho - 1.0), 2e-4);
    ok &= bounded(name, "|z-sign|", std::fabs(z - sign), 2e-4);
    ok &= bounded(name, "primal equality", relative_primal, kAcceptTolerance);
    ok &= bounded(name, "dual stationarity", relative_dual, kAcceptTolerance);
    ok &= bounded(name, "objective gap", relative_gap, kAcceptTolerance);
    ok &= bounded(name, "PSD complementarity", complementarity, kAcceptTolerance);
    ok &= bounded(name, "primal PSD violation", primal_cone, kAcceptTolerance);
    ok &= bounded(name, "dual PSD violation", dual_cone, kAcceptTolerance);

    // Final solver metadata must describe the actual returned, tau=1 vectors. The solver's own dual residual
    // counts the slack it gives the free variable, which the result does not hold.
    ok &= agrees(name, "absolute primal residual", result->absolute_primal_residual, absolute_primal);
    ok &= agrees(name, "relative primal residual", result->relative_primal_residual, relative_primal);
    ok &= bounded(name, "reported dual residual", result->relative_dual_residual, kAcceptTolerance);
    ok &=
        agrees(name, "relative dual residual", result->relative_dual_residual, result->absolute_dual_residual / norm_c);
    ok &= agrees(name, "primal objective", result->primal_objective_value, pobj);
    ok &= agrees(name, "dual objective", result->dual_objective_value, dobj);
    ok &= agrees(name, "absolute objective gap", result->objective_gap, absolute_gap);
    ok &= agrees(name, "relative objective gap", result->relative_objective_gap, relative_gap);

    std::printf("%s: %s rho=%.10g pres=%.3e dres=%.3e gap=%.3e "
                "reported-pres=%.3e\n",
                name,
                ok ? "PASS" : "FAIL",
                rho,
                relative_primal,
                relative_dual,
                relative_gap,
                result->relative_primal_residual);
    return ok;
}

bool run_case(bool cpu, const char *name, double sign, double shift)
{
    chainsdp_problem_t *problem = make_problem(sign, shift);
    if (!problem)
    {
        std::fprintf(stderr, "%s: failed to construct/compress SOS fixture\n", name);
        return false;
    }
    chainsdp_parameters_t parameters;
    if (chainsdp_parameters_init(&parameters, sizeof(parameters)) != 0)
    {
        chainsdp_problem_free(problem);
        return false;
    }
    parameters.verbose = 0;
    parameters.schur_solver = CHAINSDP_SCHUR_DIRECT;
    parameters.termination.eps_feasible_relative = kSolveTolerance;
    parameters.termination.eps_optimal_relative = kSolveTolerance;
    parameters.termination.iteration_limit = 100;
    parameters.termination.time_sec_limit = 30.0;
    chainsdp_result_t *result =
        cpu ? ipm_solve_cpu(problem, &parameters, nullptr) : ipm_solve_gpu(problem, &parameters, nullptr);
    const bool ok = check_result(name, sign, shift, result);
    chainsdp_result_free(result);
    chainsdp_problem_free(problem);
    return ok;
}

} // namespace

int main(int argc, char **argv)
{
    const bool cpu = argc == 2 && std::strcmp(argv[1], "--cpu") == 0;
    if (argc != 1 && !cpu)
    {
        std::fprintf(stderr, "usage: %s [--cpu]\n", argv[0]);
        return 2;
    }
    if (!cpu)
    {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        {
            std::fprintf(stderr, "SOS free solution contract: SKIP (no CUDA device)\n");
            return 77;
        }
    }
    const bool primary = run_case(cpu, "sos-rho", 1.0, 0.0);
    const bool signed_shifted = run_case(cpu, "sos-negative-free-shifted", -1.0, 0.5);
    if (!cpu)
    {
        // Public solves release per-problem resources but deliberately reuse the
        // process-wide vendor handles. End that cache lifetime before memcheck.
        gpu_context_guard_t context_guard;
        gpu_handles_destroy();
    }
    std::printf(
        "SOS free solution contract (%s): %s\n", cpu ? "CPU" : "GPU", primary && signed_shifted ? "PASS" : "FAIL");
    return primary && signed_shifted ? EXIT_SUCCESS : EXIT_FAILURE;
}
