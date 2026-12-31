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

#include <math.h>
#include <string.h>

/* Linking checks that the installed library defines the functions the solves below do not call. */
static chainsdp_model_t *(*volatile installed_model_read)(const char *) = chainsdp_model_read;
static int (*volatile installed_write_solution)(const char *,
                                                const chainsdp_result_t *,
                                                const chainsdp_problem_t *) = chainsdp_write_solution;

/* min <C, X> with trace X = 1 and C = [2 1; 1 2], whose smallest eigenvalue is 1. */
static int solves_on(chainsdp_backend_t backend)
{
    int zeros[] = {0, 0, 0}, diagonal[] = {0, 1}, row[] = {0, 1, 1}, col[] = {0, 0, 1}, order = 2;
    double ones[] = {1.0, 1.0}, cost[] = {2.0, 1.0, 2.0};
    chainsdp_psd_constraint_t trace = {zeros, zeros, diagonal, diagonal, ones};
    chainsdp_psd_objective_t objective = {zeros, row, col, cost};
    chainsdp_model_t model = {0};
    model.psd_constraints = &trace;
    model.psd_objective = &objective;
    model.right_hand_side = ones;
    model.psd_block_orders = &order;
    model.num_constraints = model.num_psd_blocks = 1;
    model.psd_constraint_nnz = 2;
    model.psd_objective_nnz = 3;

    chainsdp_parameters_t parameters;
    if (chainsdp_parameters_init(&parameters, sizeof(parameters)) != 0)
        return 0;
    parameters.backend = backend;
    parameters.verbose = 1;
    chainsdp_problem_t *problem = chainsdp_problem_create(&model);
    chainsdp_result_t *result = chainsdp_solve(problem, &parameters);
    const int solved = result && result->status == CHAINSDP_STATUS_OPTIMAL && result->backend == backend &&
        fabs(result->primal_objective_value - 1.0) < 1e-5;
    chainsdp_result_free(result);
    chainsdp_problem_free(problem);
    return solved;
}

int main(void)
{
    if (!installed_model_read || !installed_write_solution)
        return 1;
    chainsdp_model_free(NULL);
    if (strcmp(chainsdp_status_string(CHAINSDP_STATUS_OPTIMAL), "OPTIMAL") != 0)
        return 2;
    if (!solves_on(CHAINSDP_BACKEND_CPU))
        return 3;
#ifdef CHAINSDP_CONSUMER_USE_CUDA
    if (!solves_on(CHAINSDP_BACKEND_GPU))
        return 4;
#endif
    return 0;
}
