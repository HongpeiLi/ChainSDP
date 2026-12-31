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

#include <chainsdp/types.h>
#include "parameters.h"
#include "utils.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int g_log_verbose = 3;
static _Thread_local int g_thread_log_verbose = -1;

int chainsdp_log_effective_verbosity(void)
{
    return g_thread_log_verbose >= 0 ? g_thread_log_verbose : g_log_verbose;
}

int chainsdp_log_set_thread_verbosity(int level)
{
    int previous = g_thread_log_verbose;
    g_thread_log_verbose = level;
    return previous;
}

void chainsdp_log_restore_thread_verbosity(int previous_level)
{
    g_thread_log_verbose = previous_level;
}

#define IPM_RULE "================================================================================"
#define IPM_LOG_RULE "--------------------------------------------------------------------------------"
#ifndef CHAINSDP_VERSION
#define CHAINSDP_VERSION "development"
#endif

void print_subtitle(const char *title)
{
    if (!LOG_V(2))
        return;
    size_t inner_len = strlen(title) + 6; /* "-- " + title + " --" */
    int total_width = 80;
    int left_pad = ((int)((size_t)total_width - inner_len)) / 2;
    if (left_pad < 0)
        left_pad = 0;
    printf("\n%*s-- %s --\n", left_pad, "", title);
}

void print_kv_str(const char *key, const char *val)
{
    if (!LOG_V(2))
        return;
    printf("  %-18s: %s\n", key, val);
}
void print_kv_int(const char *key, long long val)
{
    if (!LOG_V(2))
        return;
    printf("  %-18s: %lld\n", key, val);
}
void print_kv_dbl(const char *key, const char *fmt, double val)
{
    if (!LOG_V(2))
        return;
    char buf[64];
    snprintf(buf, sizeof(buf), fmt, val);
    printf("  %-18s: %s\n", key, buf);
}

const char *chainsdp_status_string(chainsdp_status_t status)
{
    switch (status)
    {
        case CHAINSDP_STATUS_OPTIMAL:
            return "OPTIMAL";
        case CHAINSDP_STATUS_TIME_LIMIT:
            return "TIME_LIMIT";
        case CHAINSDP_STATUS_ITERATION_LIMIT:
            return "ITERATION_LIMIT";
        case CHAINSDP_STATUS_SLOW_PROGRESS:
            return "SLOW_PROGRESS";
        case CHAINSDP_STATUS_NUMERICAL_ERROR:
            return "NUMERICAL_ERROR";
    }
    return "UNKNOWN";
}

void chainsdp_result_free(chainsdp_result_t *result)
{
    if (!result)
        return;
    free(result->primal_solution);
    free(result->free_solution);
    free(result->dual_solution);
    free(result->slack_solution);
    free(result);
}

const char *backend_name(chainsdp_backend_t backend)
{
    return backend == CHAINSDP_BACKEND_GPU ? "gpu" : backend == CHAINSDP_BACKEND_CPU ? "cpu" : "auto";
}

const char *presolve_name(chainsdp_presolve_t presolve)
{
    return presolve == CHAINSDP_PRESOLVE_ON ? "spruce" : presolve == CHAINSDP_PRESOLVE_OFF ? "off" : "auto";
}

const char *schur_solver_name(chainsdp_schur_solver_t solver)
{
    return solver == CHAINSDP_SCHUR_STAGE ? "stage" : solver == CHAINSDP_SCHUR_DIRECT ? "direct" : "auto";
}

void print_parameters_section(const chainsdp_parameters_t *params, int verbose_floor)
{
    if (!LOG_V(verbose_floor) || params == NULL)
        return;
    print_subtitle("Parameters");
    print_kv_str("Version", CHAINSDP_VERSION);
    print_kv_dbl("Tol (feas)", "%.1e", params->termination.eps_feasible_relative);
    print_kv_dbl("Tol (opt)", "%.1e", params->termination.eps_optimal_relative);
    print_kv_int("Iter cap", params->termination.iteration_limit);
    if (params->termination.time_sec_limit > 0.0)
        print_kv_dbl("Time limit (sec)", "%.1f", params->termination.time_sec_limit);
    else
        print_kv_str("Time limit (sec)", "(none)");
    print_kv_dbl("Mehrotra gamma", "%.3f", params->mehrotra_gamma);
    print_kv_str("Backend", backend_name(params->backend));
    print_kv_str("Presolve", presolve_name(params->presolve));
    print_kv_str("Schur solver", schur_solver_name(params->schur_solver));
}

void print_problem_statistics_section(const chainsdp_problem_t *prob, int verbose_floor)
{
    if (!LOG_V(verbose_floor) || prob == NULL)
        return;
    print_subtitle("SDP Problem Statistics");
    print_kv_int("Constraints (m)", prob->num_constraints);
    print_kv_int("Active variables", prob->num_active_variables);
    print_kv_int("LP/free variables", prob->num_free);
    print_kv_int("PSD cones", prob->num_psd_blocks);
    if (prob->constraint_matrix != NULL)
        print_kv_int("Constraint NNZ", prob->constraint_matrix->num_nonzeros);

    if (prob->num_psd_blocks > 0)
    {
        int n_cones = prob->num_psd_blocks;
        int *uniq_sizes = (int *)safe_malloc(n_cones * sizeof(int));
        int *uniq_counts = (int *)safe_calloc(n_cones, sizeof(int));
        int num_distinct = 0;
        for (int i = 0; i < n_cones; i++)
        {
            int dim = prob->psd_block_orders[i];
            int found = 0;
            for (int j = 0; j < num_distinct; j++)
            {
                if (uniq_sizes[j] == dim)
                {
                    uniq_counts[j]++;
                    found = 1;
                    break;
                }
            }
            if (!found)
            {
                uniq_sizes[num_distinct] = dim;
                uniq_counts[num_distinct] = 1;
                num_distinct++;
            }
        }
        printf("  %-18s:\n", "Cone size distrib.");
        for (int i = 0; i < num_distinct; i++)
        {
            printf("    - %d cone(s) of size %d x %d\n", uniq_counts[i], uniq_sizes[i], uniq_sizes[i]);
        }
        free(uniq_sizes);
        free(uniq_counts);
    }
}

void print_optimization_footer(const chainsdp_result_t *result, int verbose_floor)
{
    if (!LOG_V(verbose_floor) || result == NULL)
        return;
    printf("\n%s\n", IPM_RULE);
    printf("                             Optimization Summary\n");
    printf("%s\n", IPM_RULE);
    printf("  %-18s: %s\n", "Status", chainsdp_status_string(result->status));
    printf("  %-18s: %s, %s Schur solver, presolve %s, %d attempt%s\n",
           "Route",
           backend_name(result->backend),
           schur_solver_name(result->schur_solver),
           presolve_name(result->presolve),
           result->attempts,
           result->attempts == 1 ? "" : "s");
    printf("  %-18s: %.2f (presolve %.2f, interior point %.2f, check %.2f)\n",
           "Runtime (sec)",
           result->solve_seconds,
           result->presolve_seconds,
           result->interior_point_seconds,
           result->check_seconds);
    printf("  %-18s: %d\n", "IPM iters", result->iterations);
    printf("  %-18s: %.6e\n", "Primal obj", result->primal_objective_value);
    printf("  %-18s: %.6e\n", "Dual   obj", result->dual_objective_value);
    printf("  %-18s: %.2e\n", "Rel primal res", result->relative_primal_residual);
    printf("  %-18s: %.2e\n", "Rel dual   res", result->relative_dual_residual);
    printf("  %-18s: %.2e\n", "Rel obj gap", result->relative_objective_gap);
    printf("  %-18s: %.2e, %.2e\n",
           "Cone distances",
           result->relative_primal_cone_distance,
           result->relative_dual_cone_distance);
    printf("  %-18s: %.2e\n", "Complementarity", result->relative_complementarity);
    printf("%s\n", IPM_RULE);
}

void *safe_malloc(size_t size)
{
    void *ptr = malloc(size);
    if (ptr == NULL)
    {
        fprintf(stderr, "[cpu] error: out of host memory (%zu bytes)\n", size);
        exit(EXIT_FAILURE);
    }
    return ptr;
}

void *safe_calloc(size_t num, size_t size)
{
    void *ptr = calloc(num, size);
    if (ptr == NULL)
    {
        fprintf(stderr, "[cpu] error: out of host memory (%zu x %zu bytes)\n", num, size);
        exit(EXIT_FAILURE);
    }
    return ptr;
}

int chainsdp_parameters_init(chainsdp_parameters_t *params, size_t params_size)
{
    if (!params || params_size < CHAINSDP_PARAMETERS_V1_SIZE)
        return -1;

    /* Write only the caller's params_size bytes: a caller built against an older
     * layout passes a smaller object than this library's. */
    const size_t known_size = params_size < sizeof(*params) ? params_size : sizeof(*params);
    memset(params, 0, known_size);
    params->struct_size = params_size;
    params->abi_version = CHAINSDP_PARAMETERS_ABI_VERSION;
    params->termination.eps_feasible_relative = CHAINSDP_DEFAULT_EPS;
    params->termination.eps_optimal_relative = CHAINSDP_DEFAULT_EPS;
    params->termination.time_sec_limit = CHAINSDP_DEFAULT_TIME_LIMIT;
    params->termination.iteration_limit = CHAINSDP_DEFAULT_ITERATION_LIMIT;
    params->mehrotra_gamma = CHAINSDP_DEFAULT_MEHROTRA_GAMMA;
    params->backend = CHAINSDP_BACKEND_AUTO;
    params->presolve = CHAINSDP_PRESOLVE_AUTO;
    params->schur_solver = CHAINSDP_SCHUR_AUTO;
    params->verbose = CHAINSDP_DEFAULT_VERBOSE;
    return 0;
}

static int ipm_parameters_are_valid(const chainsdp_parameters_t *params)
{
    if (!params || params->struct_size < CHAINSDP_PARAMETERS_V1_SIZE || params->abi_version < 1 ||
        params->abi_version > CHAINSDP_PARAMETERS_ABI_VERSION)
        return 0;

    const chainsdp_termination_t *term = &params->termination;
    if (!(term->eps_optimal_relative > 0.0) || !isfinite(term->eps_optimal_relative) ||
        !(term->eps_feasible_relative > 0.0) || !isfinite(term->eps_feasible_relative) || term->time_sec_limit < 0.0 ||
        !isfinite(term->time_sec_limit) || term->iteration_limit <= 0)
        return 0;

    if (!(params->mehrotra_gamma > 0.0 && params->mehrotra_gamma <= 1.0) || !isfinite(params->mehrotra_gamma) ||
        params->verbose < 0 || params->verbose > 3)
        return 0;
    return params->backend >= CHAINSDP_BACKEND_AUTO && params->backend <= CHAINSDP_BACKEND_GPU &&
        params->presolve >= CHAINSDP_PRESOLVE_AUTO && params->presolve <= CHAINSDP_PRESOLVE_ON &&
        params->schur_solver >= CHAINSDP_SCHUR_AUTO && params->schur_solver <= CHAINSDP_SCHUR_STAGE;
}

int resolve_ipm_parameters(const chainsdp_parameters_t *input, chainsdp_parameters_t *resolved)
{
    if (!resolved || chainsdp_parameters_init(resolved, sizeof(*resolved)) != 0)
        return -1;
    if (!input)
        return 0;
    if (!ipm_parameters_are_valid(input))
        return -1;

    /* Later versions only append fields, so a caller of another version shares a prefix. */
    const size_t copy_size = input->struct_size < sizeof(*resolved) ? input->struct_size : sizeof(*resolved);
    memcpy(resolved, input, copy_size);
    resolved->struct_size = sizeof(*resolved);
    return 0;
}

void print_header(void)
{
    printf("%s\n", IPM_LOG_RULE);
    printf("        runtime         |     objective     |   residuals & gap\n");
    printf(" iter    time   step    |   pobj      dobj  |   pres    dres    gap "
           "    mu\n");
    printf("%s\n", IPM_LOG_RULE);
}
