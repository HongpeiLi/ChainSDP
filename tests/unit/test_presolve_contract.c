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

/* The presolved problem of a chain whose blocks Spruce splits and shrinks: the stage labels, the arguments it
 * is built for, and the recovery of a point. Of a chain whose stages are all alike, Spruce folds some into one. */

#define CHAINSDP_TEST_NAME "presolve contract"
#include "test_require.h"

#include "check.h"
#include "ipm_solve.h"
#include "ipm_types.h"
#include "spruce_presolve.h"

#include <chainsdp/problem.h>
#include <chainsdp/solver.h>

#include <math.h>
#include <string.h>

enum
{
    STAGES = 6,
    ORDER = 5,
    MAX_ENTRIES = 40 * STAGES
};

typedef struct
{
    int constraint[MAX_ENTRIES], block[MAX_ENTRIES], row[MAX_ENTRIES], col[MAX_ENTRIES];
    double value[MAX_ENTRIES];
    int nnz;
} entries_t;

static void add(entries_t *e, int constraint, int block, int row, int col, double value)
{
    e->constraint[e->nnz] = constraint;
    e->block[e->nnz] = block;
    e->row[e->nnz] = row;
    e->col[e->nnz] = col;
    e->value[e->nnz++] = value;
}

/* In each stage one block of order five and one of order one. Constraints fix the last diagonal entry of the
 * block to zero, and the entries between 0, 1 and 2, 3. The stages meet in X_s[1,1] = X_{s+1}[2,2] + z_s with a
 * free z_s, which a second constraint sets to w_s / 2 - 1/4. min sum_s X_s[0,1] + 2 X_s[2,3] + (1 + growth s) w_s. */
static chainsdp_problem_t *chain_problem(double growth)
{
    static entries_t a, c;
    int orders[2 * STAGES], stage[2 * STAGES], free_row[2 * STAGES], free_col[2 * STAGES], num_free_entries = 0;
    double free_value[2 * STAGES], rhs[12 * STAGES];
    int m = 0;
    a.nnz = c.nnz = 0;
    for (int s = 0; s < STAGES; ++s)
    {
        const int X = 2 * s, w = X + 1;
        orders[X] = ORDER;
        orders[w] = 1;
        stage[X] = stage[w] = s;
        add(&a, m, X, 4, 4, 1.0);
        rhs[m++] = 0.0;
        for (int i = 0; i < 2; ++i)
            for (int j = 2; j < 4; ++j)
            {
                add(&a, m, X, i, j, 1.0);
                rhs[m++] = 0.0;
            }
        add(&a, m, X, 0, 0, 1.0);
        add(&a, m, X, 1, 1, 1.0);
        add(&a, m, w, 0, 0, 1.0);
        rhs[m++] = 3.0;
        add(&a, m, X, 2, 2, 1.0);
        add(&a, m, X, 3, 3, 2.0);
        rhs[m++] = 3.0;
        if (s + 1 < STAGES)
        {
            add(&a, m, X, 1, 1, 1.0);
            add(&a, m, X + 2, 2, 2, -1.0);
            free_row[num_free_entries] = m;
            free_col[num_free_entries] = s;
            free_value[num_free_entries++] = -1.0;
            rhs[m++] = 0.0;
            add(&a, m, w, 0, 0, -0.5);
            free_row[num_free_entries] = m;
            free_col[num_free_entries] = s;
            free_value[num_free_entries++] = 1.0;
            rhs[m++] = -0.25;
        }
        add(&c, 0, X, 0, 1, 0.5);
        add(&c, 0, X, 2, 3, 1.0);
        add(&c, 0, w, 0, 0, 1.0 + growth * s);
    }
    chainsdp_psd_constraint_t psd = {a.constraint, a.block, a.row, a.col, a.value};
    chainsdp_psd_objective_t objective = {c.block, c.row, c.col, c.value};
    chainsdp_free_constraint_t free_part = {free_row, free_col, free_value};
    const chainsdp_model_t model = {.psd_constraints = &psd,
                                    .psd_objective = &objective,
                                    .free_constraints = &free_part,
                                    .right_hand_side = rhs,
                                    .psd_block_orders = orders,
                                    .num_free = STAGES - 1,
                                    .num_constraints = m,
                                    .num_psd_blocks = 2 * STAGES,
                                    .psd_constraint_nnz = a.nnz,
                                    .psd_objective_nnz = c.nnz,
                                    .free_constraint_nnz = num_free_entries,
                                    .num_stages = STAGES,
                                    .block_stage = stage};
    chainsdp_problem_t *problem = chainsdp_problem_create(&model);
    require(problem != NULL, "a valid model");
    return problem;
}

/* Every block of the presolved problem has a stage, in the order of the chain, and each constraint the first
 * stage of its blocks, which are in one or two consecutive stages. */
static void check_labels(const chainsdp_problem_t *problem)
{
    require(problem->num_stages == STAGES && problem->block_stage && problem->constraint_stage, "stage labels");
    int seen[STAGES] = {0}, wide = 0;
    for (int k = 0; k < problem->num_psd_blocks; ++k)
    {
        const int s = problem->block_stage[k];
        require(s >= 0 && s < STAGES, "every block has a stage");
        seen[s] += problem->psd_block_orders[k] == 2;
        wide += problem->psd_block_orders[k] > 2;
    }
    require(wide == 0, "the blocks of order five are split and shrunk");
    for (int s = 0; s < STAGES; ++s)
        require(seen[s] == 2, "two blocks of order two in each stage");
    const chainsdp_csr_matrix_t *A = problem->constraint_matrix;
    for (int i = 0; i < problem->num_constraints; ++i)
    {
        int first = STAGES, last = -1;
        for (int p = A->row_ptr[i]; p < A->row_ptr[i + 1]; ++p)
        {
            if (A->col_ind[p] >= problem->free_offset)
                continue;
            int k = 0;
            while (problem->column_map[A->col_ind[p]] >= problem->psd_block_offsets[k + 1])
                ++k;
            const int s = problem->block_stage[k];
            first = s < first ? s : first;
            last = s > last ? s : last;
        }
        require(last - first <= 1 && problem->constraint_stage[i] == first, "the stage of a constraint");
    }
}

/* Stages that nothing tells apart: fewer blocks to solve for, and the same optimum. */
static void check_alike_stages(void)
{
    chainsdp_problem_t *problem = chain_problem(0.0);
    chainsdp_parameters_t params;
    require(chainsdp_parameters_init(&params, sizeof(params)) == 0, "parameters");
    params.verbose = 0;
    params.presolve = CHAINSDP_PRESOLVE_ON;
    chainsdp_result_t *folded = chainsdp_solve(problem, &params);
    require(folded && folded->status == CHAINSDP_STATUS_OPTIMAL && folded->solved_psd_blocks < 3 * STAGES,
            "a solve with some stages folded into one");
    params.presolve = CHAINSDP_PRESOLVE_OFF;
    chainsdp_result_t *reference = chainsdp_solve(problem, &params);
    require(reference && fabs(reference->primal_objective_value - folded->primal_objective_value) <= 1e-4,
            "the optimum of the folded problem");
    chainsdp_result_free(folded);
    chainsdp_result_free(reference);
    chainsdp_problem_free(problem);
}

int main(void)
{
    check_alike_stages();
    chainsdp_problem_t *problem = chain_problem(0.1);
    chainsdp_presolved_t *presolved = chainsdp_presolve(problem);
    require(presolved != NULL, "a presolve");
    const chainsdp_problem_t *reduced = chainsdp_presolved_problem(presolved, 1);
    require(reduced && reduced->num_constraints < problem->num_constraints, "a smaller problem");
    check_labels(reduced);
    require(chainsdp_presolved_problem(presolved, 1) == reduced, "the same argument keeps the problem");
    reduced = chainsdp_presolved_problem(presolved, 0);
    require(reduced && reduced->num_stages == 0 && !reduced->block_stage && !reduced->constraint_stage,
            "a problem without labels");

    /* The solver measures its gap in the original objective, so that it is that of the recovered point. */
    chainsdp_parameters_t params;
    require(chainsdp_parameters_init(&params, sizeof(params)) == 0, "parameters");
    params.verbose = 0;
    params.termination.eps_feasible_relative = 1e-8;
    ipm_request_t request = {.newton_tolerance = 1e-8, .dual_start = 1.0};
    chainsdp_presolved_objective(presolved, &request.objective_scale, &request.objective_offset);
    chainsdp_result_t *solved = ipm_solve_cpu(reduced, &params, &request);
    require(solved && solved->status == CHAINSDP_STATUS_OPTIMAL, "a solve of the presolved problem");
    chainsdp_result_t *recovered = chainsdp_postsolve(presolved, solved);
    require(recovered && chainsdp_check_point(problem, recovered) == 0, "a recovered point");
    require(fabs(recovered->primal_objective_value - solved->primal_objective_value) <= 1e-6 &&
                fabs(recovered->dual_objective_value - solved->dual_objective_value) <= 1e-6 &&
                recovered->relative_objective_gap < 1.1e-6 && recovered->relative_primal_residual < 1e-6,
            "the objectives and the errors of the recovered point");
    chainsdp_result_free(solved);
    chainsdp_result_free(recovered);
    params.termination.eps_feasible_relative = 1e-6;

    params.presolve = CHAINSDP_PRESOLVE_ON;
    chainsdp_result_t *result = chainsdp_solve(problem, &params);
    require(result && result->status == CHAINSDP_STATUS_OPTIMAL && result->solved_psd_blocks == 3 * STAGES,
            "a solve through the presolve");
    params.presolve = CHAINSDP_PRESOLVE_OFF;
    chainsdp_result_t *reference = chainsdp_solve(problem, &params);
    require(reference && fabs(reference->primal_objective_value - result->primal_objective_value) <= 1e-4,
            "the optimum without the presolve");
    chainsdp_result_free(result);
    chainsdp_result_free(reference);
    chainsdp_presolved_free(presolved);
    chainsdp_problem_free(problem);
    puts("presolve contract: PASS");
    return 0;
}
