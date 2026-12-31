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

/* The structure of a problem, and the route its structure and the parameters give. */

#define CHAINSDP_TEST_NAME "route contract"
#include "test_require.h"

#include "parameters.h"
#include "route.h"
#include "structure.h"

#include <chainsdp/problem.h>
#include <chainsdp/solver.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---- The structure ---- */

enum
{
    STAGES = 5,
    ROWS = 2 * STAGES + 1
};

/* A chain with one block of order two per stage: X_s[0,0] + x_s = 1, X_s[1,1] = X_{s+1}[0,0], the border
 * sum_s X_s[0,0] = 1 and x_0 = 0. With a jump, a constraint of the border joins the first stage and the third. */
static chainsdp_structure_t chain_structure(int jump)
{
    int constraint[4 * STAGES + 1], block[4 * STAGES + 1], row[4 * STAGES + 1], free_row[STAGES + 1];
    int free_col[STAGES + 1], orders[STAGES], stage[STAGES];
    double value[4 * STAGES + 1], free_value[STAGES + 1], rhs[ROWS] = {0};
    int nnz = 0;
#define ENTRY(i, k, r, v)                                                                                              \
    do                                                                                                                 \
    {                                                                                                                  \
        constraint[nnz] = i;                                                                                           \
        block[nnz] = k;                                                                                                \
        row[nnz] = r;                                                                                                  \
        value[nnz++] = v;                                                                                              \
    } while (0)
    for (int s = 0; s < STAGES; ++s)
    {
        orders[s] = 2;
        stage[s] = s;
        ENTRY(s, s, 0, 1.0);
        free_row[s] = free_col[s] = s;
        free_value[s] = 1.0;
        if (s + 1 < STAGES)
        {
            ENTRY(STAGES + s, s, 1, 1.0);
            ENTRY(STAGES + s, s + 1, 0, -1.0);
        }
        if (!jump || s == 0 || s == 2)
            ENTRY(ROWS - 2, s, 0, 1.0);
    }
#undef ENTRY
    free_row[STAGES] = ROWS - 1;
    free_col[STAGES] = 0;
    free_value[STAGES] = 1.0;
    chainsdp_psd_constraint_t psd = {constraint, block, row, row, value};
    chainsdp_free_constraint_t free_part = {free_row, free_col, free_value};
    const chainsdp_model_t model = {.psd_constraints = &psd,
                                    .free_constraints = &free_part,
                                    .right_hand_side = rhs,
                                    .psd_block_orders = orders,
                                    .num_free = STAGES,
                                    .num_constraints = ROWS,
                                    .num_psd_blocks = STAGES,
                                    .psd_constraint_nnz = nnz,
                                    .free_constraint_nnz = STAGES + 1,
                                    .num_stages = STAGES,
                                    .block_stage = stage};
    chainsdp_problem_t *problem = chainsdp_problem_create(&model);
    require(problem != NULL, "a valid model");
    const chainsdp_structure_t structure = chainsdp_structure(problem);
    chainsdp_problem_free(problem);
    return structure;
}

static void check_structure(void)
{
    const chainsdp_structure_t s = chain_structure(0);
    require(s.constraints == ROWS && s.free_variables == STAGES && s.psd_blocks == STAGES, "sizes");
    require(s.max_order == 2 && s.median_order == 2.0 && s.small_groups == 0, "block orders");
    require(s.dimension == 3 * STAGES + STAGES && s.cubic_work == 8.0 * STAGES, "dimension and work");
    require(s.psd_coefficients == STAGES + 2 * (STAGES - 1) + STAGES && s.free_coefficients == STAGES + 1,
            "coefficients");
    require(fabs(s.free_only_constraints - 1.0 / ROWS) < 1e-15 && !s.sparse_free, "free variables");
    require(s.stages == STAGES && s.chain, "a chain with a border");
    require(fabs(s.interface_constraints - (STAGES - 1.0) / (ROWS - 1)) < 1e-15, "joining constraints");
    require(s.max_stage_constraints == 3, "constraints of the first stage");
    require(!chain_structure(1).chain, "a constraint over three stages alone breaks the chain");
}

/* ---- The routes ---- */

static double setting(const chainsdp_attempt_t *attempt, chainsdp_option_id_t id)
{
    for (int k = 0; k < attempt->num_settings; ++k)
        if (attempt->settings[k].id == id)
            return attempt->settings[k].value;
    return NAN;
}

static chainsdp_parameters_t defaults(void)
{
    chainsdp_parameters_t params;
    require(chainsdp_parameters_init(&params, sizeof(params)) == 0, "parameters");
    return params;
}

static int near(double value, double expected)
{
    return fabs(value - expected) <= 1e-12 * fabs(expected);
}

static const chainsdp_structure_t small_problem = {.constraints = 100,
                                                   .psd_blocks = 1,
                                                   .max_order = 10,
                                                   .median_order = 10,
                                                   .dimension = 55,
                                                   .psd_coefficients = 200,
                                                   .cubic_work = 1000};
/* Many small blocks on a chain, with many free variables. */
static const chainsdp_structure_t small_blocks = {.constraints = 130000,
                                                  .free_variables = 83000,
                                                  .psd_blocks = 31000,
                                                  .max_order = 10,
                                                  .median_order = 2,
                                                  .small_groups = 2,
                                                  .dimension = 300000,
                                                  .psd_coefficients = 315000,
                                                  .free_coefficients = 326000,
                                                  .cubic_work = 1e6,
                                                  .stages = 50,
                                                  .chain = 1,
                                                  .interface_constraints = 0.05,
                                                  .max_stage_constraints = 2700};
/* Wide blocks, many of them. */
static const chainsdp_structure_t wide_blocks = {.constraints = 130000,
                                                 .free_variables = 74000,
                                                 .psd_blocks = 4400,
                                                 .max_order = 45,
                                                 .median_order = 9,
                                                 .dimension = 900000,
                                                 .psd_coefficients = 690000,
                                                 .free_coefficients = 245000,
                                                 .cubic_work = 1e8,
                                                 .stages = 100};
static const chainsdp_structure_t sparse_free = {.constraints = 30000,
                                                 .free_variables = 20000,
                                                 .psd_blocks = 500,
                                                 .max_order = 20,
                                                 .median_order = 20,
                                                 .dimension = 125000,
                                                 .psd_coefficients = 30000,
                                                 .free_coefficients = 90000,
                                                 .cubic_work = 4e6,
                                                 .sparse_free = 1};

static void check_small_problem(void)
{
    chainsdp_parameters_t params = defaults();
    require(chainsdp_route_backend(&small_problem, &params) == CHAINSDP_BACKEND_CPU,
            "a small problem stays on the CPU");
    const chainsdp_route_t route = chainsdp_route(&small_problem, &params, CHAINSDP_BACKEND_CPU);
    require(route.count == 1 && !route.attempts[0].presolve && route.attempts[0].backend == CHAINSDP_BACKEND_CPU,
            "one attempt on the CPU");
    require(near(route.attempts[0].newton_tolerance, 1e-6) && route.attempts[0].time_share == 1.0 &&
                route.attempts[0].num_settings == 0,
            "the direct solve on the CPU");
    params.backend = CHAINSDP_BACKEND_GPU;
    require(chainsdp_route_backend(&small_problem, &params) == CHAINSDP_BACKEND_GPU, "a fixed backend");
    params.backend = CHAINSDP_BACKEND_AUTO;
    params.schur_solver = CHAINSDP_SCHUR_STAGE;
    require(chainsdp_route_backend(&small_problem, &params) == CHAINSDP_BACKEND_GPU, "the stage solver needs the GPU");
}

static void check_small_blocks(void)
{
    chainsdp_parameters_t params = defaults();
    require(chainsdp_route_backend(&small_blocks, &params) == CHAINSDP_BACKEND_GPU, "a large problem goes to the GPU");
    chainsdp_route_t route = chainsdp_route(&small_blocks, &params, CHAINSDP_BACKEND_GPU);
    const chainsdp_attempt_t *first = &route.attempts[0], *second = &route.attempts[1];
    require(route.count == 2 && first->presolve && !second->presolve, "the presolved problem, then the problem");
    require(first->schur_solver == CHAINSDP_SCHUR_STAGE && first->num_settings == 0 &&
                near(first->newton_tolerance, CHAINSDP_AUTO_SPRUCE_NEWTON_SHARE * 1e-6) &&
                first->time_share == CHAINSDP_AUTO_SPRUCE_TIME_SHARE && first->dual_start == 1.0,
            "a narrow chain of small blocks takes the stage solver");
    require(second->schur_solver == CHAINSDP_SCHUR_DIRECT && near(second->newton_tolerance, 1e-6) &&
                second->time_share == 1.0 && second->num_settings == 0,
            "settings of the direct solve on the GPU");

    chainsdp_structure_t no_chain = small_blocks;
    no_chain.chain = 0;
    route = chainsdp_route(&no_chain, &params, CHAINSDP_BACKEND_GPU);
    require(route.attempts[0].presolve && route.attempts[0].schur_solver == CHAINSDP_SCHUR_DIRECT &&
                setting(&route.attempts[0], CHAINSDP_OPT_GPU_CUDSS_DETERMINISTIC) == 1.0,
            "without a chain the direct solver");
    route = chainsdp_route(&small_blocks, &params, CHAINSDP_BACKEND_CPU);
    require(route.count == 2 && route.attempts[0].presolve && route.attempts[0].backend == CHAINSDP_BACKEND_CPU &&
                route.attempts[0].dual_start == 1.0,
            "the same problem on the CPU");
    params.schur_solver = CHAINSDP_SCHUR_DIRECT;
    route = chainsdp_route(&small_blocks, &params, CHAINSDP_BACKEND_GPU);
    require(route.attempts[0].presolve && route.attempts[0].schur_solver == CHAINSDP_SCHUR_DIRECT,
            "the direct solver fixed on a chain");

    params.presolve = CHAINSDP_PRESOLVE_OFF;
    params.schur_solver = CHAINSDP_SCHUR_STAGE;
    route = chainsdp_route(&small_blocks, &params, CHAINSDP_BACKEND_GPU);
    require(route.count == 1 && !route.attempts[0].presolve && route.attempts[0].schur_solver == CHAINSDP_SCHUR_STAGE,
            "without the presolve, and a fixed Schur solver");
    params.presolve = CHAINSDP_PRESOLVE_ON;
    params.schur_solver = CHAINSDP_SCHUR_AUTO;
    route = chainsdp_route(&small_problem, &params, CHAINSDP_BACKEND_CPU);
    require(route.count == 1 && route.attempts[0].presolve, "with the presolve alone");
}

static void check_wide_blocks(void)
{
    const chainsdp_parameters_t params = defaults();
    const chainsdp_route_t route = chainsdp_route(&wide_blocks, &params, CHAINSDP_BACKEND_GPU);
    const chainsdp_attempt_t *first = &route.attempts[0];
    require(route.count == 2 && first->presolve && !route.attempts[1].presolve,
            "the presolved problem, then the problem");
    require(first->schur_solver == CHAINSDP_SCHUR_DIRECT && first->dual_start == CHAINSDP_AUTO_WIDE_DUAL_START &&
                first->num_settings == 1 && setting(first, CHAINSDP_OPT_GPU_CUDSS_DETERMINISTIC) == 1.0,
            "settings for wide blocks");

    const chainsdp_route_t cpu = chainsdp_route(&wide_blocks, &params, CHAINSDP_BACKEND_CPU);
    require(cpu.count == 2 && cpu.attempts[0].presolve && cpu.attempts[0].dual_start == CHAINSDP_AUTO_WIDE_DUAL_START &&
                !cpu.attempts[1].presolve && cpu.attempts[1].dual_start == 1.0,
            "wide blocks start the same way on the CPU");

    chainsdp_structure_t wider = wide_blocks;
    wider.max_order = CHAINSDP_AUTO_SPRUCE_GPU_ORDER_LIMIT;
    const chainsdp_route_t direct = chainsdp_route(&wider, &params, CHAINSDP_BACKEND_GPU);
    require(direct.count == 1 && !direct.attempts[0].presolve &&
                near(direct.attempts[0].newton_tolerance, CHAINSDP_AUTO_DIRECT_WIDE_NEWTON_LIMIT) &&
                setting(&direct.attempts[0], CHAINSDP_OPT_GPU_SPARSE_CONGRUENCE) == 1.0,
            "still wider blocks go without the presolve");
}

static void check_sparse_free(void)
{
    chainsdp_parameters_t params = defaults();
    chainsdp_route_t route = chainsdp_route(&sparse_free, &params, CHAINSDP_BACKEND_GPU);
    const chainsdp_attempt_t *first = &route.attempts[0], *second = &route.attempts[1];
    require(route.count == 2 && !first->presolve && !second->presolve, "two attempts without the presolve");
    require(isnan(setting(first, CHAINSDP_OPT_GPU_NEWTON_PRIMAL_WEIGHT)) &&
                setting(second, CHAINSDP_OPT_GPU_NEWTON_PRIMAL_WEIGHT) == CHAINSDP_AUTO_SPARSE_FREE_PRIMAL_WEIGHT,
            "the second gives the primal residual more weight");

    params.termination.eps_optimal_relative = 1e-4;
    route = chainsdp_route(&sparse_free, &params, CHAINSDP_BACKEND_GPU);
    require(near(route.attempts[0].newton_tolerance, 1e-6), "the smaller tolerance counts");
}

int main(void)
{
    check_structure();
    check_small_problem();
    check_small_blocks();
    check_wide_blocks();
    check_sparse_free();
    puts("route contract: PASS");
    return 0;
}
