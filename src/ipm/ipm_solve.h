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

/* The interior-point solvers that chainsdp_solve runs, and the GPU they may use. Each solve takes the problem
 * as it is, under the options of the calling thread (options.h) and params->termination, mehrotra_gamma,
 * schur_solver and verbose. NULL, with a message, when the problem cannot be set up. */

#include <chainsdp/types.h>

#ifdef __cplusplus
extern "C"
{
#endif

    /* What a solve is for: the problem asked for, which the one that is solved may be a presolved form of. */
    typedef struct
    {
        /* The objective asked for is scale * value + offset. The solver measures the gap and the complementarity,
         * and gives the objectives of its points, in it. */
        double objective_scale, objective_offset;
        /* The relative accuracy of the Newton steps, when the termination calls for less. */
        double newton_tolerance;
        /* The solve starts with x = e, s = dual_start e, y = 0 and tau = 1, e the identity of the cone. */
        double dual_start;
        /* Takes a point that meets the termination on the solver's own measures and tells whether it solves the
         * problem asked for. The solve ends then, as OPTIMAL, and otherwise goes on for a while. NULL when the
         * solver's own measures decide. */
        int (*accept)(void *context, chainsdp_result_t *point);
        void *context;
    } ipm_request_t;

    /* The best point and the solver's own measures of it. request may be NULL: the problem itself, on the solver's
     * own measures. The STAGE Schur solver is rejected. */
    chainsdp_result_t *
    ipm_solve_cpu(const chainsdp_problem_t *problem, const chainsdp_parameters_t *params, const ipm_request_t *request);

    /* ---- Of the CUDA library: absent when an application links the core library alone ---- */

    chainsdp_result_t *
    ipm_solve_gpu(const chainsdp_problem_t *problem, const chainsdp_parameters_t *params, const ipm_request_t *request);

    /* The calling thread's CUDA device, or -1 when there is none. */
    int ipm_gpu_device(void);

    /* Creates the CUDA handles of ipm_solve_gpu on a device, on a thread of its own while the caller still
     * prepares the problem. Nonzero when it could not; the solve then creates them itself. */
    int ipm_gpu_warmup(int device);

#ifdef __cplusplus
}
#endif
