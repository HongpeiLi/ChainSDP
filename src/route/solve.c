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

/* chainsdp_solve: the attempts of a problem's route, one after another, until a point passes the check on
 * the problem itself. */

#include "blas_runtime.h"
#include "check.h"
#include "ipm_solve.h"
#include "options.h"
#include "parameters.h"
#include "route.h"
#include "structure.h"
#include "utils.h"
#include "wall_clock.h"
#ifdef CHAINSDP_WITH_SPRUCE
#include "spruce_presolve.h"
#endif

#include <chainsdp/solver.h>

#include <float.h>
#include <math.h>
#include <omp.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

/* The CUDA library; NULL when the application links the core library alone. */
#pragma weak ipm_solve_gpu
#pragma weak ipm_gpu_device
#pragma weak ipm_gpu_warmup

typedef struct
{
    const chainsdp_problem_t *problem;
    chainsdp_parameters_t params;
    double started;
#ifdef CHAINSDP_WITH_SPRUCE
    chainsdp_presolved_t *presolved;
    int presolve_failed;
#endif
    double presolve_seconds, interior_point_seconds, check_seconds;

    /* The attempt that runs, with the problem and the Schur solver it has, the points it gave, and whether the
     * best one is among them. */
    const chainsdp_attempt_t *attempt;
    const chainsdp_problem_t *solved;
    chainsdp_schur_solver_t schur_solver;
    int points, gave_best;
    /* The best point of all attempts on the problem itself, and its largest error over the tolerance. */
    chainsdp_result_t *best;
    double best_error;
} solve_t;

/* ---- The presolve ---- */

#ifdef CHAINSDP_WITH_SPRUCE
typedef struct
{
    solve_t *solve;
    const chainsdp_attempt_t *attempt;
} presolve_task_t;

static int keeps_stages(const chainsdp_attempt_t *attempt)
{
    return attempt->schur_solver != CHAINSDP_SCHUR_DIRECT;
}

/* The presolved problem of an attempt; NULL when the presolve failed. */
static const chainsdp_problem_t *presolved_problem(solve_t *solve, const chainsdp_attempt_t *attempt)
{
    const double started = chainsdp_wall_seconds();
    const chainsdp_problem_t *problem = NULL;
    if (!solve->presolved && !solve->presolve_failed)
        solve->presolved = chainsdp_presolve(solve->problem);
    if (solve->presolved)
        problem = chainsdp_presolved_problem(solve->presolved, keeps_stages(attempt));
    solve->presolve_failed = !problem;
    solve->presolve_seconds += chainsdp_wall_seconds() - started;
    return problem;
}

static void *presolve_thread(void *opaque)
{
    const presolve_task_t *task = opaque;
    (void)presolved_problem(task->solve, task->attempt);
    return NULL;
}
#endif

/* ---- The GPU ---- */

/* The CUDA device of the calling thread, or -1. When the route on the GPU starts with a presolve, that runs on a
 * thread of its own while this one, whose CUDA device counts, creates the CUDA handles. */
static int prepare_gpu(solve_t *solve, const chainsdp_structure_t *structure)
{
    if (!ipm_gpu_device || !ipm_solve_gpu)
        return -1;
#ifdef CHAINSDP_WITH_SPRUCE
    const chainsdp_route_t route = chainsdp_route(structure, &solve->params, CHAINSDP_BACKEND_GPU);
    presolve_task_t task = {solve, &route.attempts[0]};
    pthread_t thread;
    const int presolves = route.attempts[0].presolve && pthread_create(&thread, NULL, presolve_thread, &task) == 0;
    const int device = ipm_gpu_device();
    if (presolves)
    {
        if (device >= 0)
            (void)ipm_gpu_warmup(device);
        (void)pthread_join(thread, NULL);
    }
    return device;
#else
    (void)solve;
    (void)structure;
    return ipm_gpu_device();
#endif
}

/* Where the problem is solved; AUTO, with a message, when a fixed choice is not available. */
static chainsdp_backend_t choose_backend(solve_t *solve, const chainsdp_structure_t *structure)
{
    const chainsdp_parameters_t *params = &solve->params;
    const int needs_gpu = params->schur_solver == CHAINSDP_SCHUR_STAGE;
    if (needs_gpu && params->backend == CHAINSDP_BACKEND_CPU)
    {
        fprintf(stderr, "[solve] error: the STAGE Schur solver runs on the GPU only\n");
        return CHAINSDP_BACKEND_AUTO;
    }
    if (chainsdp_route_backend(structure, params) == CHAINSDP_BACKEND_CPU)
        return CHAINSDP_BACKEND_CPU;
    if (prepare_gpu(solve, structure) >= 0)
        return CHAINSDP_BACKEND_GPU;
    if (!needs_gpu && params->backend == CHAINSDP_BACKEND_AUTO)
        return CHAINSDP_BACKEND_CPU;
    fprintf(stderr,
            ipm_solve_gpu ? "[solve] error: no CUDA device\n"
                          : "[solve] error: this application has no GPU solver (ChainSDP::CUDA)\n");
    return CHAINSDP_BACKEND_AUTO;
}

/* ---- The attempts ---- */

static void print_errors(const chainsdp_result_t *point)
{
    printf("residuals %.1e, %.1e; cone distances %.1e, %.1e; gap %.1e; complementarity %.1e\n",
           point->relative_primal_residual,
           point->relative_dual_residual,
           point->relative_primal_cone_distance,
           point->relative_dual_cone_distance,
           point->relative_objective_gap,
           point->relative_complementarity);
}

/* Takes a point of the attempt that runs: recovers it on the problem itself, checks it there and keeps it unless
 * an earlier one is as good. Returns whether it meets the tolerances. */
static int take_point(void *opaque, chainsdp_result_t *point)
{
    solve_t *solve = opaque;
    double started = chainsdp_wall_seconds();
    ++solve->points;
#ifdef CHAINSDP_WITH_SPRUCE
    if (solve->attempt->presolve)
    {
        chainsdp_result_t *presolved = point;
        point = chainsdp_postsolve(solve->presolved, presolved);
        chainsdp_result_free(presolved);
        const double ended = chainsdp_wall_seconds();
        solve->presolve_seconds += ended - started;
        started = ended;
    }
#endif
    if (point && chainsdp_check_point(solve->problem, point) != 0)
    {
        fprintf(stderr, "[solve] error: the solver gave a point that is not finite\n");
        chainsdp_result_free(point);
        point = NULL;
    }
    solve->check_seconds += chainsdp_wall_seconds() - started;
    if (!point)
        return 0;

    const double error = chainsdp_worst_error(point, &solve->params.termination);
    if (LOG_V(2))
    {
        printf("      on the problem itself: ");
        print_errors(point);
    }
    if (solve->best && solve->best_error <= error)
    {
        chainsdp_result_free(point);
        return 0;
    }
    point->backend = solve->attempt->backend;
    point->presolve = solve->attempt->presolve ? CHAINSDP_PRESOLVE_ON : CHAINSDP_PRESOLVE_OFF;
    point->schur_solver = solve->schur_solver;
    point->solved_constraints = solve->solved->num_constraints;
    point->solved_psd_blocks = solve->solved->num_psd_blocks;
    point->solved_free = solve->solved->num_free;
    chainsdp_result_free(solve->best);
    solve->best = point;
    solve->best_error = error;
    solve->gave_best = 1;
    return error < 1.0;
}

/* One attempt with a time limit (0 for none): the status of its solver, or the present one without a point. */
static chainsdp_status_t
run_attempt(solve_t *solve, const chainsdp_attempt_t *attempt, int number, double time_limit, chainsdp_status_t status)
{
    const chainsdp_problem_t *problem = solve->problem;
    ipm_request_t request = {.objective_scale = 1.0,
                             .newton_tolerance = attempt->newton_tolerance,
                             .dual_start = attempt->dual_start,
                             .accept = take_point,
                             .context = solve};
#ifdef CHAINSDP_WITH_SPRUCE
    if (attempt->presolve)
        problem = presolved_problem(solve, attempt);
    if (attempt->presolve && problem)
        chainsdp_presolved_objective(solve->presolved, &request.objective_scale, &request.objective_offset);
#endif
    if (!problem)
        return status;
    chainsdp_parameters_t params = solve->params;
    params.schur_solver = attempt->schur_solver;
    if (params.schur_solver != CHAINSDP_SCHUR_DIRECT && problem->num_stages <= 0)
    {
        fprintf(stderr,
                "[solve] warning: the %s has no stage labels; using the direct Schur solver\n",
                attempt->presolve ? "presolved problem" : "problem");
        params.schur_solver = CHAINSDP_SCHUR_DIRECT;
    }
    params.termination.time_sec_limit = time_limit;
    if (LOG_V(1))
        printf("Attempt %d: %s, %s Schur solver, %s with %d constraints, %d PSD blocks and %d free variables\n",
               number,
               backend_name(attempt->backend),
               schur_solver_name(params.schur_solver),
               attempt->presolve ? "presolved problem" : "problem",
               problem->num_constraints,
               problem->num_psd_blocks,
               problem->num_free);
    for (int k = 0; k < attempt->num_settings; ++k)
        LOG_DBG("  %s=%g\n", chainsdp_option_name(attempt->settings[k].id), attempt->settings[k].value);

    solve->attempt = attempt;
    solve->solved = problem;
    solve->schur_solver = params.schur_solver;
    solve->points = solve->gave_best = 0;
    const double started = chainsdp_wall_seconds(), aside = solve->presolve_seconds + solve->check_seconds;
    const chainsdp_option_settings_t settings = {attempt->settings, attempt->num_settings};
    const chainsdp_option_settings_t previous = chainsdp_options_apply(settings);
    chainsdp_result_t *result = attempt->backend == CHAINSDP_BACKEND_GPU ? ipm_solve_gpu(problem, &params, &request)
                                                                         : ipm_solve_cpu(problem, &params, &request);
    (void)chainsdp_options_apply(previous);
    solve->interior_point_seconds +=
        chainsdp_wall_seconds() - started - (solve->presolve_seconds + solve->check_seconds - aside);
    if (!result)
        return status;

    status = result->status;
    const int iterations = result->iterations;
    if (solve->points)
        chainsdp_result_free(result); /* the check had it */
    else
        (void)take_point(solve, result);
    if (solve->gave_best)
        solve->best->iterations = iterations;
    if (LOG_V(1) && solve->best && solve->best_error >= 1.0)
    {
        printf("Attempt %d ended after %d iterations (%s); the best point has ",
               number,
               iterations,
               chainsdp_status_string(status));
        print_errors(solve->best);
    }
    return status;
}

/* The point of the first attempt that meets the tolerances, or else the best one; NULL without any. */
static chainsdp_result_t *run_route(solve_t *solve, const chainsdp_route_t *route)
{
    const double limit = solve->params.termination.time_sec_limit;
    chainsdp_status_t status = CHAINSDP_STATUS_NUMERICAL_ERROR;
    int attempts = 0;
    solve->best_error = INFINITY;
    for (int k = 0; k < route->count && !(solve->best_error < 1.0); ++k)
    {
        const chainsdp_attempt_t *attempt = &route->attempts[k];
        double time_limit = 0.0;
        if (limit > 0.0)
        {
            time_limit = attempt->time_share * limit - (chainsdp_wall_seconds() - solve->started);
            if (time_limit <= 0.0 && solve->best)
            {
                status = CHAINSDP_STATUS_TIME_LIMIT;
                continue;
            }
            time_limit = fmax(time_limit, DBL_MIN); /* a first point, however late */
        }
        ++attempts;
        status = run_attempt(solve, attempt, attempts, time_limit, status);
    }
    if (solve->best)
    {
        solve->best->status = solve->best_error < 1.0 ? CHAINSDP_STATUS_OPTIMAL : status;
        solve->best->attempts = attempts;
    }
    return solve->best;
}

chainsdp_result_t *chainsdp_solve(const chainsdp_problem_t *problem, const chainsdp_parameters_t *params)
{
    solve_t solve = {.problem = problem, .started = chainsdp_wall_seconds()};
    if (!problem || resolve_ipm_parameters(params, &solve.params) != 0)
    {
        fprintf(stderr, "[solve] error: no problem, or invalid or incompatible parameters\n");
        return NULL;
    }
#ifndef CHAINSDP_WITH_SPRUCE
    if (solve.params.presolve == CHAINSDP_PRESOLVE_ON)
    {
        fprintf(stderr, "[solve] error: this build has no presolve; configure with -DCHAINSDP_WITH_SPRUCE=ON\n");
        return NULL;
    }
    solve.params.presolve = CHAINSDP_PRESOLVE_OFF;
#endif
    const int previous_verbosity = chainsdp_log_set_thread_verbosity(solve.params.verbose);
    const int previous_threads = omp_get_max_threads();
    if (!getenv("OMP_NUM_THREADS") && previous_threads > CHAINSDP_AUTO_OMP_THREADS)
        omp_set_num_threads(CHAINSDP_AUTO_OMP_THREADS);
    chainsdp_blas_threads_enter();

    chainsdp_result_t *result = NULL;
    const chainsdp_structure_t structure = chainsdp_structure(problem);
    const chainsdp_backend_t backend = choose_backend(&solve, &structure);
    if (backend != CHAINSDP_BACKEND_AUTO)
    {
        const chainsdp_route_t route = chainsdp_route(&structure, &solve.params, backend);
        result = run_route(&solve, &route);
        if (!result)
            fprintf(stderr, "[solve] error: no attempt gave a point\n");
    }
#ifdef CHAINSDP_WITH_SPRUCE
    chainsdp_presolved_free(solve.presolved);
#endif
    if (result)
    {
        result->presolve_seconds = solve.presolve_seconds;
        result->interior_point_seconds = solve.interior_point_seconds;
        result->check_seconds = solve.check_seconds;
        result->solve_seconds = chainsdp_wall_seconds() - solve.started;
    }
    chainsdp_blas_threads_leave();
    omp_set_num_threads(previous_threads);
    chainsdp_log_restore_thread_verbosity(previous_verbosity);
    return result;
}
