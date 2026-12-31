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

#include <chainsdp/types.h>

#ifdef __cplusplus
extern "C"
{
#endif

    /* Sets every field of a caller-owned parameter object to its default. params_size is the caller's
     * sizeof(chainsdp_parameters_t). Returns 0, or -1 when params is NULL or params_size is below
     * CHAINSDP_PARAMETERS_V1_SIZE. */
    int chainsdp_parameters_init(chainsdp_parameters_t *params, size_t params_size);

    /* Solves a problem. params is NULL for the defaults, or an object set up by chainsdp_parameters_init.
     *
     * By default the structure of the problem decides everything else: the CPU or the GPU, whether Spruce
     * presolves the problem (builds with CHAINSDP_WITH_SPRUCE), the Schur solver and the settings of the
     * interior-point method. params->backend, presolve and schur_solver fix a choice. A solve is OPTIMAL
     * when its point passes a check on the problem itself, made from the problem's data and the point alone.
     * When no point of a route does, another route is tried within the time limit, and in the end the best
     * point is returned.
     *
     * Returns a result for every termination status, released with chainsdp_result_free, or NULL, with a
     * message on stderr, when the parameters are invalid, a fixed choice is not available or no route
     * gives a point. The GPU takes part when the application links ChainSDP::CUDA, which builds configured
     * with -DCHAINSDP_USE_GPU=ON provide (find_package(ChainSDP COMPONENTS CUDA)), and a device is present;
     * solves on it run one at a time, and one that runs out of GPU memory leaves what it had allocated there
     * until the process ends. During a solve MKL or OpenBLAS runs on one thread, in the whole process. With MKL,
     * the first call selects MKL's GNU threading layer (the OpenMP runtime the solver uses); an application
     * that calls MKL before the solver should export MKL_THREADING_LAYER=GNU. */
    chainsdp_result_t *chainsdp_solve(const chainsdp_problem_t *problem, const chainsdp_parameters_t *params);

    /* Releases a result and its arrays. NULL is ignored. */
    void chainsdp_result_free(chainsdp_result_t *result);

    /* The name of a status ("OPTIMAL", "TIME_LIMIT", ...) as a static string; "UNKNOWN" for other values. */
    const char *chainsdp_status_string(chainsdp_status_t status);

#ifdef __cplusplus
}
#endif
