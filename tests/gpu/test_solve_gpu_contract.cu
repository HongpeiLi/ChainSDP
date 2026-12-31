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

/* chainsdp_solve on the GPU: with and without the presolve, one after the other in one process, and repeatedly with
 * the stage solver. The points are checked on the problem itself. Exit code 77 without a CUDA device. */

#include <chainsdp/chainsdp.h>

#include <cuda_runtime.h>

#include "ipm_gpu_internal.cuh" // Only for explicit cached-handle cleanup.
#include "ipm_solve.h"
#include "parameters.h"
#include "test_require.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

/* max t over a chain of 4x4 blocks X_s and free t, z_s: trace X_s + z_s = 4.5, X_s[0,1] + X_{s+1}[2,3] = 0,
 * z_s - z_{s+1} = 0, z_0 = 1/2 and X_0[0,0] + t = 2, and the sum of the first two traces again, a dependent
 * constraint. X_s = I, z_s = 1/2, t = 1 is strictly feasible, and the traces bound the problem. */
static chainsdp_problem_t *chain_problem(int stages)
{
    std::vector<int> constraint, block, row, col, free_row, free_col, orders(stages, 4), stage(stages);
    std::vector<double> value, free_value, rhs, free_cost(stages + 1, 0.0);
    auto psd = [&](int i, int k, int r, int c, double v)
    {
        constraint.push_back(i);
        block.push_back(k);
        row.push_back(r);
        col.push_back(c);
        value.push_back(v);
    };
    auto free_part = [&](int i, int j, double v)
    {
        free_row.push_back(i);
        free_col.push_back(j);
        free_value.push_back(v);
    };
    auto trace = [&](int i, int s)
    {
        for (int d = 0; d < 4; ++d)
            psd(i, s, d, d, 1.0);
        free_part(i, s, 1.0);
    };
    for (int s = 0; s < stages; ++s)
    {
        stage[s] = s;
        trace((int)rhs.size(), s);
        rhs.push_back(4.5);
        if (s + 1 == stages)
            break;
        psd((int)rhs.size(), s, 0, 1, 1.0);
        psd((int)rhs.size(), s + 1, 2, 3, 1.0);
        rhs.push_back(0.0);
        free_part((int)rhs.size(), s, 1.0);
        free_part((int)rhs.size(), s + 1, -1.0);
        rhs.push_back(0.0);
    }
    free_part((int)rhs.size(), 0, 1.0);
    rhs.push_back(0.5);
    psd((int)rhs.size(), 0, 0, 0, 1.0);
    free_part((int)rhs.size(), stages, 1.0);
    rhs.push_back(2.0);
    trace((int)rhs.size(), 0);
    trace((int)rhs.size(), 1);
    rhs.push_back(9.0);
    free_cost[stages] = -1.0;

    chainsdp_psd_constraint_t a = {constraint.data(), block.data(), row.data(), col.data(), value.data()};
    chainsdp_free_constraint_t f = {free_row.data(), free_col.data(), free_value.data()};
    chainsdp_model_t model = {};
    model.psd_constraints = &a;
    model.free_constraints = &f;
    model.free_objective = free_cost.data();
    model.right_hand_side = rhs.data();
    model.psd_block_orders = orders.data();
    model.num_free = stages + 1;
    model.num_constraints = (int)rhs.size();
    model.num_psd_blocks = stages;
    model.psd_constraint_nnz = (int)value.size();
    model.free_constraint_nnz = (int)free_value.size();
    model.num_stages = stages;
    model.block_stage = stage.data();
    return chainsdp_problem_create(&model);
}

/* min C.X over a chain of 40 blocks of order 8 with X_s[r,c] + X_{s+1}[r,c] = 2 I[r,c] on the diagonal and where
 * 2 + s mod 6 divides r + c. X_s = I is strictly feasible, and the diagonals bound the problem. The pattern changes from
 * stage to stage, so the stage solver gets several groups of components, whose graphs run side by side. */
static chainsdp_problem_t *pattern_problem(void)
{
    constexpr int blocks = 40, order = 8, stages = blocks - 1;
    std::vector<int> constraint, block, row, col, cost_block, cost_row, cost_col;
    std::vector<int> orders(blocks, order), block_stage(blocks), constraint_stage;
    std::vector<double> value, cost, rhs;
    for (int s = 0; s < blocks; ++s)
    {
        block_stage[s] = std::min(s, stages - 1);
        for (int r = 0; r < order; ++r)
            for (int c = r; c < order; ++c)
            {
                cost_block.push_back(s);
                cost_row.push_back(r);
                cost_col.push_back(c);
                cost.push_back(0.1 * ((7 * r + 13 * c + 5 * s) % 11 - 5));
                if (s == stages || (r != c && (r + c) % (2 + s % 6) != 0))
                    continue;
                for (int k : {s, s + 1})
                {
                    constraint.push_back((int)rhs.size());
                    block.push_back(k);
                    row.push_back(r);
                    col.push_back(c);
                    value.push_back(1.0);
                }
                rhs.push_back(r == c ? 2.0 : 0.0);
                constraint_stage.push_back(s);
            }
    }

    chainsdp_psd_constraint_t a = {constraint.data(), block.data(), row.data(), col.data(), value.data()};
    chainsdp_psd_objective_t c = {cost_block.data(), cost_row.data(), cost_col.data(), cost.data()};
    chainsdp_model_t model = {};
    model.psd_constraints = &a;
    model.psd_objective = &c;
    model.right_hand_side = rhs.data();
    model.psd_block_orders = orders.data();
    model.num_constraints = (int)rhs.size();
    model.num_psd_blocks = blocks;
    model.psd_constraint_nnz = (int)value.size();
    model.psd_objective_nnz = (int)cost.size();
    model.num_stages = stages;
    model.block_stage = block_stage.data();
    model.constraint_stage = constraint_stage.data();
    return chainsdp_problem_create(&model);
}

static double optimum(const chainsdp_problem_t *problem, chainsdp_presolve_t presolve, chainsdp_schur_solver_t solver)
{
    chainsdp_parameters_t params;
    require(chainsdp_parameters_init(&params, sizeof(params)) == 0, "parameters");
    params.verbose = 1;
    params.backend = CHAINSDP_BACKEND_GPU;
    params.presolve = presolve;
    params.schur_solver = solver;
    chainsdp_result_t *result = chainsdp_solve(problem, &params);
    require(result != nullptr, "a result");
    const bool good = result->status == CHAINSDP_STATUS_OPTIMAL && result->backend == CHAINSDP_BACKEND_GPU &&
        result->presolve == presolve && result->relative_primal_residual < 1e-6 &&
        result->relative_dual_residual < 1e-6 && result->relative_objective_gap < 1e-6;
    const double objective = result->primal_objective_value;
    chainsdp_result_free(result);
    require(good, "an optimal point on the GPU");
    return objective;
}

/* The solver goes on until the request accepts a point. */
struct acceptance_t
{
    int refusals; /* points to refuse first */
    int points = 0, first = -1, last = -1;
};

static int accept_after(void *opaque, chainsdp_result_t *point)
{
    acceptance_t *a = static_cast<acceptance_t *>(opaque);
    if (a->points++ == 0)
        a->first = point->iterations;
    a->last = point->iterations;
    chainsdp_result_free(point);
    return a->points > a->refusals;
}

static void check_acceptance(const chainsdp_problem_t *problem)
{
    chainsdp_parameters_t params;
    require(chainsdp_parameters_init(&params, sizeof(params)) == 0, "parameters");
    params.verbose = 0;
    params.termination.eps_feasible_relative = params.termination.eps_optimal_relative = 1e-4;
    acceptance_t some{2}, all{1000};
    ipm_request_t request = {};
    request.objective_scale = 1.0;
    request.dual_start = 1.0;
    request.newton_tolerance = 1e-8;
    request.accept = accept_after;
    request.context = &some;
    chainsdp_result_t *result = ipm_solve_gpu(problem, &params, &request);
    const bool accepted = result && result->status == CHAINSDP_STATUS_OPTIMAL && some.points == 3 &&
        some.last == some.first + 2 && result->iterations == some.last;
    chainsdp_result_free(result);
    require(accepted, "the solve ends with the point that is accepted");
    request.context = &all;
    result = ipm_solve_gpu(problem, &params, &request);
    const bool refused = result && result->status != CHAINSDP_STATUS_OPTIMAL && all.points > 1 &&
        result->iterations <= all.first + CHAINSDP_IPM_REFUSED_STEPS;
    chainsdp_result_free(result);
    require(refused, "a solve whose points are all refused ends without OPTIMAL");
}

int main(void)
{
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1)
    {
        puts("SKIP: no CUDA device");
        return 77;
    }
    chainsdp_problem_t *problem = chain_problem(20), *patterns = pattern_problem();
    int status = 1;
    try
    {
        require(problem != nullptr && patterns != nullptr, "valid models");
        const double reference = optimum(problem, CHAINSDP_PRESOLVE_OFF, CHAINSDP_SCHUR_AUTO);
        require(std::fabs(reference + 2.0) < 1e-4, "the optimum, t = 2");
#ifdef CHAINSDP_WITH_SPRUCE
        require(std::fabs(optimum(problem, CHAINSDP_PRESOLVE_ON, CHAINSDP_SCHUR_AUTO) - reference) < 1e-4,
                "the same optimum with the presolve");
        require(std::fabs(optimum(problem, CHAINSDP_PRESOLVE_ON, CHAINSDP_SCHUR_STAGE) - reference) < 1e-4,
                "the same optimum with the stage solver");
#endif
        /* A solve builds its graphs anew on memory that earlier ones have used, and must not depend on them. */
        const double first = optimum(patterns, CHAINSDP_PRESOLVE_OFF, CHAINSDP_SCHUR_STAGE);
        for (int k = 0; k < 7; ++k)
            require(optimum(patterns, CHAINSDP_PRESOLVE_OFF, CHAINSDP_SCHUR_STAGE) == first,
                    "the same point from every solve of a process");
        check_acceptance(problem);
        puts("solve on the GPU: PASS");
        status = 0;
    }
    catch (const std::exception &error)
    {
        fprintf(stderr, "solve on the GPU failed: %s\n", error.what());
    }
    chainsdp_problem_free(problem);
    chainsdp_problem_free(patterns);
    gpu_handles_destroy();
    return status;
}
