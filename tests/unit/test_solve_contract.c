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

/* The check of a point against values worked out by hand, and chainsdp_solve on a small model: every choice of
 * the parameters gives the same optimum, its errors are the point's on the problem itself, a choice that is not
 * available is refused, and the solution file holds the result. */

#define _POSIX_C_SOURCE 200809L

#define CHAINSDP_TEST_NAME "solve contract"
#include "test_require.h"

#include "check.h"
#include "ipm_solve.h"
#include "npz_reader.h"
#include "parameters.h"

#include <chainsdp/io.h>
#include <chainsdp/problem.h>
#include <chainsdp/solver.h>

#include <math.h>
#include <string.h>
#include <unistd.h>

#define SQRT2 1.4142135623730950488

static int close_to(double value, double expected)
{
    return fabs(value - expected) <= 1e-12 * (1.0 + fabs(expected));
}

/* ---- The check: min X_00 + 2 X_11 + 5 x, trace X = 1, x = 3 ---- */

static chainsdp_problem_t *trace_problem(void)
{
    int constraint[] = {0, 0}, block[] = {0, 0}, diagonal[] = {0, 1}, free_row = 1, free_col = 0, order = 2;
    double one[] = {1.0, 1.0}, cost[] = {1.0, 2.0}, free_value = 1.0, free_cost = 5.0, rhs[] = {1.0, 3.0};
    chainsdp_psd_constraint_t psd = {constraint, block, diagonal, diagonal, one};
    chainsdp_psd_objective_t objective = {block, diagonal, diagonal, cost};
    chainsdp_free_constraint_t free_part = {&free_row, &free_col, &free_value};
    const chainsdp_model_t model = {.psd_constraints = &psd,
                                    .psd_objective = &objective,
                                    .free_constraints = &free_part,
                                    .free_objective = &free_cost,
                                    .right_hand_side = rhs,
                                    .psd_block_orders = &order,
                                    .num_free = 1,
                                    .num_constraints = 2,
                                    .num_psd_blocks = 1,
                                    .psd_constraint_nnz = 2,
                                    .psd_objective_nnz = 2,
                                    .free_constraint_nnz = 1};
    chainsdp_problem_t *problem = chainsdp_problem_create(&model);
    require(problem != NULL, "a valid model");
    return problem;
}

static void check_errors_by_hand(void)
{
    chainsdp_problem_t *problem = trace_problem();
    /* X_00, sqrt(2) X_10, X_11 */
    double X[] = {1.0, 0.0, 0.0}, S[] = {0.0, 0.0, 1.0}, x[] = {3.0}, y[] = {1.0, 5.0};
    chainsdp_result_t point = {.num_constraints = 2,
                               .num_psd_blocks = 1,
                               .num_free = 1,
                               .psd_length = 3,
                               .primal_solution = X,
                               .free_solution = x,
                               .dual_solution = y,
                               .slack_solution = S};
    const chainsdp_termination_t tolerance = {1e-4, 1e-6, 0.0, 1};
    require(chainsdp_check_point(problem, &point) == 0 && chainsdp_worst_error(&point, &tolerance) == 0.0,
            "the optimum has no error");
    require(point.primal_objective_value == 16.0 && point.dual_objective_value == 16.0, "objectives of the optimum");

    X[1] = SQRT2 * 0.3;
    X[2] = -0.2;
    y[0] = 1.5;
    y[1] = 4.0;
    require(chainsdp_check_point(problem, &point) == 0, "a finite point");
    require(close_to(point.primal_objective_value, 15.6) && close_to(point.dual_objective_value, 13.5), "objectives");
    require(close_to(point.absolute_primal_residual, 0.2) &&
                close_to(point.relative_primal_residual, 0.2 / (1.0 + sqrt(10.0))),
            "primal residual");
    require(close_to(point.absolute_dual_residual, sqrt(1.5)) &&
                close_to(point.relative_dual_residual, sqrt(1.5) / (1.0 + sqrt(30.0))),
            "dual residual");
    require(close_to(point.relative_objective_gap, 2.1 / 30.1), "gap");
    require(close_to(point.relative_complementarity, 0.2 / 30.1), "complementarity");
    require(close_to(point.relative_primal_cone_distance, (sqrt(0.45) - 0.4) / (1.0 + sqrt(1.22))) &&
                point.relative_dual_cone_distance == 0.0,
            "cone distances");
    require(close_to(chainsdp_worst_error(&point, &tolerance), point.relative_dual_residual / 1e-6),
            "the worst error over its tolerance");

    double slack[3];
    chainsdp_dual_slack(problem, y, slack);
    require(slack[0] == -0.5 && slack[1] == 0.0 && slack[2] == 0.5, "C - A'y");

    X[0] = NAN;
    require(chainsdp_check_point(problem, &point) == -1 && close_to(point.relative_objective_gap, 2.1 / 30.1),
            "a point that is not finite is refused");
    X[0] = 1.0;
    point.psd_length = 6;
    require(chainsdp_check_point(problem, &point) == -1, "a point with other blocks is refused");
    point.psd_length = 3;
    point.num_free = 0;
    require(chainsdp_check_point(problem, &point) == -1, "a point without the free variables is refused");
    chainsdp_problem_free(problem);
}

/* ---- The solve ----
 *
 * max t over X (4x4) and w >= 0, PSD, and free t, u: six constraints, of which the sixth is the sum of the
 * first three, and u = t. X = I, w = t = u = 1 is strictly feasible. */

enum
{
    ENTRIES = 23,
    CONSTRAINTS = 7
};
static int constraint_of[ENTRIES] = {0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5};
static int block_of[ENTRIES] = {[11] = 1};
static int row_of[ENTRIES] = {0, 1, 0, 2, 1, 3, 0, 1, 2, 0, 1, 0, 0, 3, 1, 0, 1, 0, 2, 1, 3, 0, 1};
static int column_of[ENTRIES] = {0, 1, 1, 2, 3, 3, 2, 2, 3, 3, 1, 0, 0, 3, 2, 0, 1, 1, 2, 3, 3, 2, 2};
static double coefficient[ENTRIES] = {1, 1, 1, 1, 0.5, 2, 1, -1, 1, 1, 1, 1, 1, -1, 2, 1, 1, 1, 1, 0.5, 2, 1, -1};

static chainsdp_problem_t *small_problem(void)
{
    int orders[] = {4, 1}, free_row[] = {0, 5, 6, 6}, free_col[] = {0, 0, 0, 1}, stage[] = {0, 1};
    double free_value[] = {1.0, 1.0, -1.0, 1.0}, free_cost[] = {-1.0, 0.0};
    double rhs[CONSTRAINTS] = {3.0, 1.0, 2.0, 2.0, 0.0, 6.0, 0.0};
    chainsdp_psd_constraint_t psd = {constraint_of, block_of, row_of, column_of, coefficient};
    chainsdp_free_constraint_t free_part = {free_row, free_col, free_value};
    const chainsdp_model_t model = {.psd_constraints = &psd,
                                    .free_constraints = &free_part,
                                    .free_objective = free_cost,
                                    .right_hand_side = rhs,
                                    .psd_block_orders = orders,
                                    .num_free = 2,
                                    .num_constraints = CONSTRAINTS,
                                    .num_psd_blocks = 2,
                                    .psd_constraint_nnz = ENTRIES,
                                    .free_constraint_nnz = 4,
                                    .num_stages = 2,
                                    .block_stage = stage};
    chainsdp_problem_t *problem = chainsdp_problem_create(&model);
    require(problem != NULL, "a valid model");
    return problem;
}

static chainsdp_parameters_t parameters(chainsdp_backend_t backend, chainsdp_presolve_t presolve)
{
    chainsdp_parameters_t params;
    require(chainsdp_parameters_init(&params, sizeof(params)) == 0, "parameters");
    params.verbose = 0;
    params.backend = backend;
    params.presolve = presolve;
    return params;
}

/* The objective of a solve that meets the tolerances; its errors must be those of the point. */
static double optimum(const chainsdp_problem_t *problem, const chainsdp_parameters_t *params, int presolved)
{
    chainsdp_result_t *result = chainsdp_solve(problem, params);
    require(result && result->status == CHAINSDP_STATUS_OPTIMAL, "a solve meets the tolerances");
    require(result->backend == CHAINSDP_BACKEND_CPU && result->schur_solver == CHAINSDP_SCHUR_DIRECT &&
                result->attempts == 1,
            "the route of a small problem");
    require((result->presolve == CHAINSDP_PRESOLVE_ON) == presolved &&
                (presolved ? result->solved_constraints < CONSTRAINTS : result->solved_constraints == CONSTRAINTS),
            "the presolve removes the dependent constraint");
    require(result->iterations > 0 && result->solve_seconds >= result->interior_point_seconds &&
                result->interior_point_seconds > 0.0 && result->check_seconds > 0.0 &&
                (result->presolve_seconds > 0.0) == presolved,
            "times and iterations");
    const chainsdp_parameters_t used = params ? *params : parameters(CHAINSDP_BACKEND_AUTO, CHAINSDP_PRESOLVE_AUTO);
    chainsdp_result_t again = *result;
    again.relative_primal_residual = again.relative_dual_residual = NAN;
    require(chainsdp_check_point(problem, &again) == 0 &&
                again.relative_primal_residual == result->relative_primal_residual &&
                again.relative_dual_residual == result->relative_dual_residual &&
                chainsdp_worst_error(result, &used.termination) < 1.0,
            "the errors of the result");
    const double objective = result->primal_objective_value;
    chainsdp_result_free(result);
    return objective;
}

static void check_solves(void)
{
    chainsdp_problem_t *problem = small_problem();
    chainsdp_parameters_t params = parameters(CHAINSDP_BACKEND_AUTO, CHAINSDP_PRESOLVE_AUTO);
    const double reference = optimum(problem, &params, 0);
    require(fabs(optimum(problem, NULL, 0) - reference) <= 1e-9, "NULL stands for the defaults");
    params = parameters(CHAINSDP_BACKEND_CPU, CHAINSDP_PRESOLVE_ON);
#ifdef CHAINSDP_WITH_SPRUCE
    require(fabs(optimum(problem, &params, 1) - reference) <= 1e-5, "the same optimum with the presolve");
#else
    require(chainsdp_solve(problem, &params) == NULL, "a build without the presolve refuses it");
#endif

    params = parameters(CHAINSDP_BACKEND_AUTO, CHAINSDP_PRESOLVE_OFF);
    params.termination.iteration_limit = 1;
    chainsdp_result_t *result = chainsdp_solve(problem, &params);
    require(result && result->status == CHAINSDP_STATUS_ITERATION_LIMIT && isfinite(result->relative_primal_residual) &&
                chainsdp_worst_error(result, &params.termination) >= 1.0,
            "a point short of the tolerances comes with its status");
    chainsdp_result_free(result);
    params.termination.iteration_limit = 50;
    params.termination.time_sec_limit = 1e-9;
    result = chainsdp_solve(problem, &params);
    require(result && result->status == CHAINSDP_STATUS_TIME_LIMIT, "a time limit already past still gives a point");
    chainsdp_result_free(result);

    /* This test links the core library alone. */
    params = parameters(CHAINSDP_BACKEND_GPU, CHAINSDP_PRESOLVE_AUTO);
    require(chainsdp_solve(problem, &params) == NULL, "no GPU solver");
    params = parameters(CHAINSDP_BACKEND_AUTO, CHAINSDP_PRESOLVE_AUTO);
    params.schur_solver = CHAINSDP_SCHUR_STAGE;
    require(chainsdp_solve(problem, &params) == NULL, "the stage solver needs the GPU");
    params.backend = CHAINSDP_BACKEND_CPU;
    require(chainsdp_solve(problem, &params) == NULL, "the stage solver does not run on the CPU");
    require(chainsdp_solve(NULL, NULL) == NULL, "no problem");
    chainsdp_problem_free(problem);
}

/* min <C, X> over X with a unit diagonal, C the Laplacian of a circulant graph. The solver's own residuals are
 * relative to the 1-norm of b, here ten times its 2-norm; the solve must go on until those of the check pass. */
static void check_diagonal_problem(void)
{
    enum
    {
        ORDER = 100,
        STEPS = 3
    };
    static int index[ORDER], zero[ORDER], row[ORDER * (STEPS + 1)], col[ORDER * (STEPS + 1)];
    static int block[ORDER * (STEPS + 1)];
    static double one[ORDER], cost[ORDER * (STEPS + 1)], rhs[ORDER];
    const int step[STEPS] = {1, 7, 30}, order = ORDER;
    int nnz = 0;
    for (int i = 0; i < ORDER; ++i)
    {
        index[i] = i;
        one[i] = rhs[i] = 1.0;
        row[nnz] = col[nnz] = i;
        cost[nnz++] = -0.5 * STEPS;
        for (int k = 0; k < STEPS; ++k)
        {
            row[nnz] = i;
            col[nnz] = (i + step[k]) % ORDER;
            cost[nnz++] = 0.25;
        }
    }
    chainsdp_psd_constraint_t psd = {index, zero, index, index, one};
    chainsdp_psd_objective_t objective = {block, row, col, cost};
    const chainsdp_model_t model = {.psd_constraints = &psd,
                                    .psd_objective = &objective,
                                    .right_hand_side = rhs,
                                    .psd_block_orders = (int *)&order,
                                    .num_constraints = ORDER,
                                    .num_psd_blocks = 1,
                                    .psd_constraint_nnz = ORDER,
                                    .psd_objective_nnz = nnz};
    chainsdp_problem_t *problem = chainsdp_problem_create(&model);
    require(problem != NULL, "a valid model");
    chainsdp_parameters_t params = parameters(CHAINSDP_BACKEND_CPU, CHAINSDP_PRESOLVE_AUTO);
    for (int k = 0; k < 3; ++k)
    {
        params.termination.eps_feasible_relative = params.termination.eps_optimal_relative = pow(10.0, -4 - 2 * k);
        chainsdp_result_t *result = chainsdp_solve(problem, &params);
        require(result && result->status == CHAINSDP_STATUS_OPTIMAL &&
                    chainsdp_worst_error(result, &params.termination) < 1.0,
                "a direct solve reaches the tolerance on the problem");
        chainsdp_result_free(result);
    }
    chainsdp_problem_free(problem);
}

/* ---- The solver goes on until the request accepts a point ---- */

typedef struct
{
    const chainsdp_problem_t *problem;
    int refusals; /* points to refuse first */
    int points, first, last;
} acceptance_t;

static int accept_after(void *opaque, chainsdp_result_t *point)
{
    acceptance_t *a = opaque;
    if (a->points++ == 0)
        a->first = point->iterations;
    a->last = point->iterations;
    require(chainsdp_check_point(a->problem, point) == 0 && point->relative_primal_residual < 1e-3 &&
                point->relative_objective_gap < 1e-3,
            "a converged point of the problem");
    chainsdp_result_free(point);
    return a->points > a->refusals;
}

static void check_acceptance(void)
{
    chainsdp_problem_t *problem = small_problem();
    chainsdp_parameters_t params = parameters(CHAINSDP_BACKEND_CPU, CHAINSDP_PRESOLVE_OFF);
    params.termination.eps_feasible_relative = params.termination.eps_optimal_relative = 1e-4;
    acceptance_t acceptance = {.problem = problem, .refusals = 2};
    const ipm_request_t request = {.objective_scale = 1.0,
                                   .newton_tolerance = 1e-8,
                                   .dual_start = 1.0,
                                   .accept = accept_after,
                                   .context = &acceptance};
    chainsdp_result_t *result = ipm_solve_cpu(problem, &params, &request);
    require(result && result->status == CHAINSDP_STATUS_OPTIMAL && acceptance.points == 3 &&
                acceptance.last == acceptance.first + 2 && result->iterations == acceptance.last,
            "the solve ends with the point that is accepted");
    chainsdp_result_free(result);

    acceptance = (acceptance_t){.problem = problem, .refusals = 1000};
    result = ipm_solve_cpu(problem, &params, &request);
    require(result && result->status != CHAINSDP_STATUS_OPTIMAL && acceptance.points > 1 &&
                result->iterations <= acceptance.first + CHAINSDP_IPM_REFUSED_STEPS,
            "a solve whose points are all refused ends without OPTIMAL");
    chainsdp_result_free(result);

    result = ipm_solve_cpu(problem, &params, NULL);
    require(result && result->status == CHAINSDP_STATUS_OPTIMAL && result->iterations == acceptance.first,
            "without a request the solver's own measures decide");
    chainsdp_result_free(result);
    chainsdp_problem_free(problem);
}

/* ---- The solution file, read back ---- */

static const double *numbers(const npz_archive_t *file, const char *name, long long count)
{
    const npz_entry_t *entry = npz_find(file, name);
    require(entry && entry->dtype == NPY_DTYPE_F64 && entry->n_elements == count, name);
    return entry->data;
}

/* The dense blocks of orders 4 and 1 hold a packed lower triangle, by columns with sqrt 2 off the diagonal. */
static int holds(const double *dense, const double *packed)
{
    int same = dense[16] == packed[10];
    for (int j = 0, at = 0; j < 4; ++j)
        for (int i = j; i < 4; ++i, ++at)
            same &= dense[4 * j + i] == dense[4 * i + j] &&
                close_to(dense[4 * j + i], i == j ? packed[at] : packed[at] / SQRT2);
    return same;
}

static void check_solution_file(void)
{
    chainsdp_problem_t *problem = small_problem();
    const chainsdp_parameters_t params = parameters(CHAINSDP_BACKEND_CPU, CHAINSDP_PRESOLVE_OFF);
    chainsdp_result_t *result = chainsdp_solve(problem, &params);
    char path[] = "/tmp/chainsdp-solution-XXXXXX";
    const int descriptor = mkstemp(path);
    require(result && descriptor >= 0 && close(descriptor) == 0, "a result and a file for it");
    require(chainsdp_write_solution(path, result, problem) == 0, "a solution file");
    npz_archive_t *file = npz_read(path);
    unlink(path);
    require(file != NULL, "an archive");
    require(holds(numbers(file, "X", 17), result->primal_solution), "the primal blocks");
    require(holds(numbers(file, "s", 17), result->slack_solution), "the dual slack");
    require(memcmp(numbers(file, "x_lin", 2), result->free_solution, 2 * sizeof(double)) == 0, "free variables");
    require(memcmp(numbers(file, "y", CONSTRAINTS), result->dual_solution, CONSTRAINTS * sizeof(double)) == 0,
            "multipliers");
    require(*numbers(file, "pobj", 1) == result->primal_objective_value &&
                *numbers(file, "dobj", 1) == result->dual_objective_value &&
                *numbers(file, "rel_primal_res", 1) == result->relative_primal_residual &&
                *numbers(file, "rel_dual_res", 1) == result->relative_dual_residual &&
                *numbers(file, "rel_obj_gap", 1) == result->relative_objective_gap &&
                *numbers(file, "rel_primal_cone_dist", 1) == result->relative_primal_cone_distance &&
                *numbers(file, "rel_dual_cone_dist", 1) == result->relative_dual_cone_distance &&
                *numbers(file, "rel_complementarity", 1) == result->relative_complementarity,
            "objectives and errors");
    const npz_entry_t *iterations = npz_find(file, "iters");
    require(iterations && iterations->dtype == NPY_DTYPE_I64 &&
                *(const int64_t *)iterations->data == result->iterations && npz_find(file, "status"),
            "iterations and status");
    npz_free(file);
    chainsdp_result_free(result);
    chainsdp_problem_free(problem);
}

int main(void)
{
    check_errors_by_hand();
    check_solves();
    check_solution_file();
    check_diagonal_problem();
    check_acceptance();
    puts("solve contract: PASS");
    return 0;
}
