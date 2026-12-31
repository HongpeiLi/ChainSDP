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

/* Validation of the public input: compressed problems, parameters and compressed files. */

#define _POSIX_C_SOURCE 200809L

#include "ipm_types.h"
#include <chainsdp/problem.h>
#include <chainsdp/types.h>
#include "utils.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>

static int test_aggregate_svec_overflow(void)
{
    chainsdp_problem_t problem;
    memset(&problem, 0, sizeof(problem));
    int dims[] = {46340, 46340, 46340};
    problem.num_constraints = 1;
    problem.num_psd_blocks = 3;
    problem.psd_block_orders = dims;
    return build_ipm_problem(&problem) == NULL ? 0 : 1;
}

static int test_dense_block_square_overflow(void)
{
    chainsdp_problem_t problem;
    memset(&problem, 0, sizeof(problem));
    int dim = 46341; /* svec fits int32, but the dense n*n workspace does not. */
    problem.num_constraints = 1;
    problem.num_psd_blocks = 1;
    problem.psd_block_orders = &dim;
    return build_ipm_problem(&problem) == NULL ? 0 : 1;
}

static int test_soc_length_overflow(void)
{
    chainsdp_problem_t problem;
    memset(&problem, 0, sizeof(problem));
    problem.num_constraints = 1;
    problem.num_free = INT_MAX;
    return build_ipm_problem(&problem) == NULL ? 0 : 1;
}

static int test_compression_rejects_bad_index(void)
{
    chainsdp_model_t problem;
    memset(&problem, 0, sizeof(problem));
    int dim = 1;
    double rhs = 0.0;
    int constraint = 1; /* m=1, so valid range is only {0}. */
    int cone = 0, row = 0, col = 0;
    double value = 1.0;
    chainsdp_psd_constraint_t entries = {&constraint, &cone, &row, &col, &value};

    problem.num_constraints = 1;
    problem.num_psd_blocks = 1;
    problem.psd_block_orders = &dim;
    problem.right_hand_side = &rhs;
    problem.psd_constraint_nnz = 1;
    problem.psd_constraints = &entries;

    chainsdp_problem_t *compressed = chainsdp_problem_create(&problem);
    if (compressed)
    {
        chainsdp_problem_free(compressed);
        return 1;
    }
    return 0;
}

static int test_compression_accepts_pure_lp(void)
{
    chainsdp_model_t problem;
    memset(&problem, 0, sizeof(problem));
    double rhs = 1.0;
    double objective = 2.0;
    int constraint = 0, variable = 0;
    double value = 3.0;
    chainsdp_free_constraint_t entries = {&constraint, &variable, &value};

    problem.num_constraints = 1;
    problem.num_psd_blocks = 0;
    problem.psd_block_orders = NULL;
    problem.num_free = 1;
    problem.right_hand_side = &rhs;
    problem.free_constraint_nnz = 1;
    problem.free_constraints = &entries;
    problem.free_objective = &objective;

    chainsdp_problem_t *compressed = chainsdp_problem_create(&problem);
    if (!compressed)
        return 1;
    ipm_problem_t *ipm = build_ipm_problem(compressed);
    int failed = compressed->num_psd_blocks != 0 || compressed->psd_block_orders != NULL || compressed->num_free != 1 ||
        compressed->num_active_variables != 1 || !compressed->constraint_matrix ||
        compressed->constraint_matrix->num_nonzeros != 1 || !ipm;
    free_ipm_problem(ipm);
    chainsdp_problem_free(compressed);
    return failed;
}

static int test_parameter_validation_and_defaults(void)
{
    chainsdp_parameters_t resolved;
    if (resolve_ipm_parameters(NULL, &resolved) != 0 || resolved.struct_size != sizeof(resolved) ||
        resolved.abi_version != CHAINSDP_PARAMETERS_ABI_VERSION || resolved.schur_solver != CHAINSDP_SCHUR_AUTO)
        return 1;

    chainsdp_parameters_t defaults;
    if (chainsdp_parameters_init(&defaults, sizeof(defaults)) != 0)
        return 1;
    chainsdp_parameters_t invalid[12];
    const size_t n_invalid = sizeof(invalid) / sizeof(invalid[0]);
    for (size_t k = 0; k < n_invalid; ++k)
        invalid[k] = defaults;
    invalid[0].schur_solver = (chainsdp_schur_solver_t)99;
    invalid[1].abi_version++;
    invalid[2].struct_size = CHAINSDP_PARAMETERS_V1_SIZE - 1;
    invalid[3].termination.eps_feasible_relative = 0.0;
    invalid[4].termination.eps_optimal_relative = INFINITY;
    invalid[5].termination.time_sec_limit = -1.0;
    invalid[6].termination.iteration_limit = 0;
    invalid[7].mehrotra_gamma = 0.0;
    invalid[8].mehrotra_gamma = 1.5;
    invalid[9].verbose = 4;
    invalid[10].backend = (chainsdp_backend_t)3;
    invalid[11].presolve = (chainsdp_presolve_t)-1;
    for (size_t k = 0; k < n_invalid; ++k)
        if (resolve_ipm_parameters(&invalid[k], &resolved) == 0)
            return 1;

    /* The object of a caller built against a later version is longer; what follows the known fields is left alone. */
    struct
    {
        chainsdp_parameters_t known;
        unsigned long added;
    } later;
    memset(&later, 0x5a, sizeof(later));
    const unsigned long added = later.added;
    if (chainsdp_parameters_init(&later.known, sizeof(later)) != 0 || later.added != added)
        return 1;
    later.known.verbose = 1;
    later.known.backend = CHAINSDP_BACKEND_CPU;
    if (resolve_ipm_parameters(&later.known, &resolved) != 0 || resolved.struct_size != sizeof(resolved) ||
        resolved.verbose != 1 || resolved.backend != CHAINSDP_BACKEND_CPU)
        return 1;

    chainsdp_parameters_t valid = defaults;
    valid.termination.eps_feasible_relative = 1e-6;
    valid.termination.eps_optimal_relative = 1e-5;
    valid.termination.time_sec_limit = 0.0;
    valid.termination.iteration_limit = 7;
    valid.mehrotra_gamma = 1.0;
    valid.schur_solver = CHAINSDP_SCHUR_STAGE;
    valid.verbose = 0;
    if (resolve_ipm_parameters(&valid, &resolved) != 0)
        return 1;
    const chainsdp_termination_t *term = &resolved.termination;
    return term->eps_feasible_relative != 1e-6 || term->eps_optimal_relative != 1e-5 || term->time_sec_limit != 0.0 ||
        term->iteration_limit != 7 || resolved.mehrotra_gamma != 1.0 || resolved.schur_solver != CHAINSDP_SCHUR_STAGE ||
        resolved.verbose != 0;
}

static int test_thread_log_override_scope(void)
{
    g_log_verbose = 3;
    int previous = chainsdp_log_set_thread_verbosity(0);
    int failed = chainsdp_log_effective_verbosity() != 0;
    chainsdp_log_restore_thread_verbosity(previous);
    return failed || chainsdp_log_effective_verbosity() != 3;
}

/* What is left of a compressed file that was cut off is another problem. */
static int test_cut_compressed_file(void)
{
    static const char text[] = "1\n1\n2\n1.0\n0 1 1 1 -2.0\n0 1 2 2 -2.0\n1 1 1 1 1.0\n1 1 2 2 1.0\n";
    const int length = (int)sizeof(text) - 1;
    char path[] = "/tmp/chainsdp-input-XXXXXX";
    const int descriptor = mkstemp(path);
    gzFile file = descriptor >= 0 ? gzdopen(descriptor, "wb") : NULL;
    int failed = !file || gzwrite(file, text, (unsigned)length) != length;
    failed |= !file || gzclose(file) != Z_OK;

    chainsdp_model_t *model = chainsdp_model_read(path);
    failed |= !model || model->num_constraints != 1 || model->psd_constraint_nnz != 2;
    chainsdp_model_free(model);

    struct stat whole;
    for (int cut = 1; cut <= 16 && !failed; cut += 5)
    {
        failed |= stat(path, &whole) != 0 || truncate(path, whole.st_size - cut) != 0;
        model = chainsdp_model_read(path);
        failed |= model != NULL;
        chainsdp_model_free(model);
    }
    if (descriptor >= 0)
        unlink(path);
    return failed;
}

int main(void)
{
    int failures = 0;
    failures += test_aggregate_svec_overflow();
    failures += test_dense_block_square_overflow();
    failures += test_soc_length_overflow();
    failures += test_compression_rejects_bad_index();
    failures += test_compression_accepts_pure_lp();
    failures += test_parameter_validation_and_defaults();
    failures += test_thread_log_override_scope();
    failures += test_cut_compressed_file();
    printf("input validation contract: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
