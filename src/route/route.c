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

#include "route.h"

#include "parameters.h"

#include <math.h>
#include <stddef.h>

static void set(chainsdp_attempt_t *attempt, chainsdp_option_id_t id, double value)
{
    attempt->settings[attempt->num_settings++] = (chainsdp_option_setting_t){id, value};
}

chainsdp_backend_t chainsdp_route_backend(const chainsdp_structure_t *s, const chainsdp_parameters_t *params)
{
    if (params->backend != CHAINSDP_BACKEND_AUTO)
        return params->backend;
    const int64_t coefficients = s->psd_coefficients + s->free_coefficients;
    if (params->schur_solver == CHAINSDP_SCHUR_STAGE || s->stages >= CHAINSDP_AUTO_GPU_MIN_STAGES ||
        s->constraints >= CHAINSDP_AUTO_GPU_MIN_CONSTRAINTS || s->dimension >= CHAINSDP_AUTO_GPU_MIN_DIMENSION ||
        coefficients >= CHAINSDP_AUTO_GPU_MIN_COEFFICIENTS || s->cubic_work >= CHAINSDP_AUTO_GPU_MIN_CUBIC_WORK)
        return CHAINSDP_BACKEND_GPU;
    return CHAINSDP_BACKEND_CPU;
}

static int presolve_pays(const chainsdp_structure_t *s, chainsdp_backend_t backend)
{
    const int order_limit =
        backend == CHAINSDP_BACKEND_GPU ? CHAINSDP_AUTO_SPRUCE_GPU_ORDER_LIMIT : CHAINSDP_AUTO_SPRUCE_CPU_ORDER_LIMIT;
    return s->constraints >= CHAINSDP_AUTO_SPRUCE_MIN_CONSTRAINTS && s->free_variables > 0 &&
        s->max_order < order_limit && !s->sparse_free && s->free_coefficients >= s->free_variables &&
        (s->free_variables >= CHAINSDP_AUTO_SPRUCE_MIN_FREE * s->constraints ||
         s->free_only_constraints >= CHAINSDP_AUTO_SPRUCE_MIN_FREE_ONLY);
}

static int has_small_blocks(const chainsdp_structure_t *s)
{
    return s->psd_blocks >= CHAINSDP_AUTO_SMALL_COUNT && s->median_order <= CHAINSDP_AUTO_SMALL_ORDER &&
        s->max_order <= CHAINSDP_AUTO_SMALL_MAX_ORDER && s->small_groups > 0;
}

/* Wide blocks start with a larger slack. */
static int has_wide_blocks(const chainsdp_structure_t *s)
{
    return !has_small_blocks(s) && s->max_order >= CHAINSDP_AUTO_WIDE_MIN_ORDER &&
        s->free_only_constraints <= CHAINSDP_AUTO_WIDE_MAX_FREE_ONLY;
}

static int has_narrow_chain(const chainsdp_structure_t *s)
{
    return s->chain && s->stages >= CHAINSDP_AUTO_STAGE_MIN_STAGES &&
        s->constraints <= CHAINSDP_AUTO_STAGE_MAX_CONSTRAINTS &&
        s->constraints <= (int64_t)CHAINSDP_AUTO_STAGE_MAX_STAGE_CONSTRAINTS * s->stages &&
        s->max_stage_constraints <= CHAINSDP_AUTO_STAGE_MAX_STAGE_CONSTRAINTS &&
        s->interface_constraints <= CHAINSDP_AUTO_STAGE_MAX_INTERFACE;
}

static chainsdp_attempt_t *add(chainsdp_route_t *route, chainsdp_backend_t backend, int presolve, double tolerance)
{
    chainsdp_attempt_t *attempt = &route->attempts[route->count++];
    *attempt =
        (chainsdp_attempt_t){.backend = backend,
                             .presolve = presolve,
                             .schur_solver = CHAINSDP_SCHUR_DIRECT,
                             .newton_tolerance = presolve ? CHAINSDP_AUTO_SPRUCE_NEWTON_SHARE * tolerance : tolerance,
                             .dual_start = 1.0,
                             .time_share = presolve ? CHAINSDP_AUTO_SPRUCE_TIME_SHARE : 1.0};
    return attempt;
}

static void add_presolved_cpu(chainsdp_route_t *route, const chainsdp_structure_t *s, double tolerance)
{
    chainsdp_attempt_t *attempt = add(route, CHAINSDP_BACKEND_CPU, 1, tolerance);
    set(attempt, CHAINSDP_OPT_PARDISO_THREADS, CHAINSDP_AUTO_SPRUCE_PARDISO_THREADS);
    if (s->free_only_constraints >= CHAINSDP_AUTO_SPRUCE_MIN_FREE_ONLY)
        set(attempt, CHAINSDP_OPT_CPU_MULTI_CENTERING, 1);
    if (has_wide_blocks(s))
        attempt->dual_start = CHAINSDP_AUTO_WIDE_DUAL_START;
}

static void add_presolved_gpu(chainsdp_route_t *route,
                              const chainsdp_structure_t *s,
                              chainsdp_schur_solver_t schur_solver,
                              double tolerance)
{
    chainsdp_attempt_t *attempt = add(route, CHAINSDP_BACKEND_GPU, 1, tolerance);
    const int small = has_small_blocks(s);
    if (schur_solver == CHAINSDP_SCHUR_AUTO)
        schur_solver = small && has_narrow_chain(s) ? CHAINSDP_SCHUR_STAGE : CHAINSDP_SCHUR_DIRECT;
    attempt->schur_solver = schur_solver;
    if (schur_solver != CHAINSDP_SCHUR_DIRECT)
        return;
    const int wide = has_wide_blocks(s);
    if (small || wide)
        set(attempt, CHAINSDP_OPT_GPU_CUDSS_DETERMINISTIC, 1);
    if (wide)
        attempt->dual_start = CHAINSDP_AUTO_WIDE_DUAL_START;
}

static void add_direct_gpu(chainsdp_route_t *route,
                           const chainsdp_structure_t *s,
                           chainsdp_schur_solver_t schur_solver,
                           double tolerance)
{
    chainsdp_attempt_t *attempt = add(route, CHAINSDP_BACKEND_GPU, 0, tolerance);
    if (schur_solver != CHAINSDP_SCHUR_AUTO && schur_solver != CHAINSDP_SCHUR_DIRECT)
        attempt->schur_solver = schur_solver;
    else if (s->max_order >= CHAINSDP_AUTO_DIRECT_WIDE_ORDER)
    {
        attempt->newton_tolerance = fmin(CHAINSDP_AUTO_DIRECT_WIDE_NEWTON_LIMIT, tolerance);
        set(attempt, CHAINSDP_OPT_GPU_SPARSE_CONGRUENCE, 1);
    }
    else if (s->sparse_free)
    {
        /* The second attempt gives the primal residual more weight in the last Newton steps. */
        set(attempt, CHAINSDP_OPT_GPU_SPARSE_CONGRUENCE, 1);
        chainsdp_attempt_t *second = &route->attempts[route->count++];
        *second = *attempt;
        set(second, CHAINSDP_OPT_GPU_NEWTON_PRIMAL_WEIGHT, CHAINSDP_AUTO_SPARSE_FREE_PRIMAL_WEIGHT);
    }
}

chainsdp_route_t
chainsdp_route(const chainsdp_structure_t *s, const chainsdp_parameters_t *params, chainsdp_backend_t backend)
{
    chainsdp_route_t route = {.count = 0};
    const double tolerance = fmin(params->termination.eps_feasible_relative, params->termination.eps_optimal_relative);
    const int gpu = backend == CHAINSDP_BACKEND_GPU;
    if (params->presolve == CHAINSDP_PRESOLVE_ON ||
        (params->presolve == CHAINSDP_PRESOLVE_AUTO && presolve_pays(s, backend)))
    {
        if (gpu)
            add_presolved_gpu(&route, s, params->schur_solver, tolerance);
        else
            add_presolved_cpu(&route, s, tolerance);
    }
    if (params->presolve != CHAINSDP_PRESOLVE_ON)
    {
        if (gpu)
            add_direct_gpu(&route, s, params->schur_solver, tolerance);
        else
            (void)add(&route, CHAINSDP_BACKEND_CPU, 0, tolerance);
    }
    return route;
}
