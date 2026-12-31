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
#include <stdio.h>
#include <string.h>

static int check_status_names(void)
{
    static const struct
    {
        chainsdp_status_t status;
        const char *name;
    } expected[] = {
        {CHAINSDP_STATUS_OPTIMAL, "OPTIMAL"},
        {CHAINSDP_STATUS_TIME_LIMIT, "TIME_LIMIT"},
        {CHAINSDP_STATUS_ITERATION_LIMIT, "ITERATION_LIMIT"},
        {CHAINSDP_STATUS_SLOW_PROGRESS, "SLOW_PROGRESS"},
        {CHAINSDP_STATUS_NUMERICAL_ERROR, "NUMERICAL_ERROR"},
    };
    for (size_t k = 0; k < sizeof(expected) / sizeof(expected[0]); ++k)
        if (strcmp(chainsdp_status_string(expected[k].status), expected[k].name) != 0)
            return 1;
    return strcmp(chainsdp_status_string((chainsdp_status_t)99), "UNKNOWN") != 0;
}

int main(void)
{
    chainsdp_parameters_t parameters;
    memset(&parameters, 0xa5, sizeof(parameters));
    if (chainsdp_parameters_init(&parameters, sizeof(parameters)) != 0)
    {
        fprintf(stderr, "parameter ABI initialization failed\n");
        return 1;
    }

    if (parameters.struct_size != sizeof(parameters) || parameters.abi_version != CHAINSDP_PARAMETERS_ABI_VERSION ||
        CHAINSDP_PARAMETERS_V1_SIZE > sizeof(parameters))
    {
        fprintf(stderr, "invalid parameter ABI header\n");
        return 1;
    }

    const chainsdp_termination_t *termination = &parameters.termination;
    if (!(termination->eps_optimal_relative > 0.0) || !isfinite(termination->eps_optimal_relative) ||
        !(termination->eps_feasible_relative > 0.0) || !isfinite(termination->eps_feasible_relative) ||
        !(termination->time_sec_limit >= 0.0) || termination->iteration_limit <= 0)
    {
        fprintf(stderr, "invalid default termination criteria\n");
        return 1;
    }
    if (!(parameters.mehrotra_gamma > 0.0 && parameters.mehrotra_gamma <= 1.0) ||
        parameters.schur_solver != CHAINSDP_SCHUR_AUTO || parameters.verbose < 0 || parameters.verbose > 3)
    {
        fprintf(stderr, "invalid default step, Schur solver or log level\n");
        return 1;
    }

    struct
    {
        chainsdp_parameters_t parameters;
        unsigned long canary;
    } undersized;
    memset(&undersized, 0, sizeof(undersized));
    undersized.canary = 0x5a17c0deUL;
    if (chainsdp_parameters_init(&undersized.parameters, CHAINSDP_PARAMETERS_V1_SIZE - 1) == 0 ||
        undersized.canary != 0x5a17c0deUL || chainsdp_parameters_init(NULL, sizeof(parameters)) == 0)
    {
        fprintf(stderr, "undersized parameter object was accepted or overwritten\n");
        return 1;
    }

    if (check_status_names() != 0)
    {
        fprintf(stderr, "public termination status mapping changed\n");
        return 1;
    }
    chainsdp_result_free(NULL);
    chainsdp_model_free(NULL);
    chainsdp_problem_free(NULL);
    return 0;
}
