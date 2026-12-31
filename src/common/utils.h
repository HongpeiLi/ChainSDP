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

#pragma once

#include <chainsdp/problem.h>
#include <chainsdp/solver.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C"
{
#endif

    /* Process-wide log level: 0 silent, 1 banner and summary, 2 also the sections and the
     * iteration table, 3 also debug output. A solve overrides it per thread with its
     * parameters' verbose. */
    extern int g_log_verbose;
    int chainsdp_log_effective_verbosity(void);
    int chainsdp_log_set_thread_verbosity(int level);
    void chainsdp_log_restore_thread_verbosity(int previous_level);
#define LOG_V(level) (chainsdp_log_effective_verbosity() >= (level))
#define LOG_DBG(...)                                                                                                   \
    do                                                                                                                 \
    {                                                                                                                  \
        if (LOG_V(3))                                                                                                  \
            printf(__VA_ARGS__);                                                                                       \
    } while (0)

    void *safe_malloc(size_t size);
    void *safe_calloc(size_t num, size_t size);

    /* Copy a validated public configuration into a current-ABI local object.
     * A NULL input selects defaults. */
    int resolve_ipm_parameters(const chainsdp_parameters_t *input, chainsdp_parameters_t *resolved);

    /* The choices as the command line and the logs name them. */
    const char *backend_name(chainsdp_backend_t backend);
    const char *presolve_name(chainsdp_presolve_t presolve);
    const char *schur_solver_name(chainsdp_schur_solver_t solver);

    /* Print helpers (verbosity-aware). */
    void print_subtitle(const char *title);
    void print_kv_str(const char *key, const char *val);
    void print_kv_int(const char *key, long long val);
    void print_kv_dbl(const char *key, const char *fmt, double val);
    void print_header(void);

    void print_parameters_section(const chainsdp_parameters_t *params, int verbose_floor);
    void print_problem_statistics_section(const chainsdp_problem_t *prob, int verbose_floor);
    void print_optimization_footer(const chainsdp_result_t *result, int verbose_floor);

#ifdef __cplusplus
}
#endif
