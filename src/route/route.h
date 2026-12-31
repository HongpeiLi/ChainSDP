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

/* The route of an automatic solve: its attempts in order, each a solve of the problem or of its
 * presolved form with the settings its structure calls for. Every limit and value is in parameters.h. */

#include "options.h"
#include "structure.h"

#include <chainsdp/types.h>

#ifdef __cplusplus
extern "C"
{
#endif

    enum
    {
        CHAINSDP_ROUTE_MAX_ATTEMPTS = 4,
        CHAINSDP_ROUTE_MAX_SETTINGS = 12
    };

    typedef struct
    {
        chainsdp_backend_t backend; /* CPU or GPU */
        int presolve;
        chainsdp_schur_solver_t schur_solver; /* DIRECT or STAGE */
        double newton_tolerance;              /* accuracy of the Newton steps */
        double dual_start;                    /* the slack starts at this multiple of the identity */
        double time_share;                    /* the attempt ends by this share of the time limit */
        chainsdp_option_setting_t settings[CHAINSDP_ROUTE_MAX_SETTINGS];
        int num_settings;
    } chainsdp_attempt_t;

    typedef struct
    {
        chainsdp_attempt_t attempts[CHAINSDP_ROUTE_MAX_ATTEMPTS];
        int count;
    } chainsdp_route_t;

    /* The backend for a problem: the one the parameters fix, by itself or by a Schur solver of the GPU,
     * or the one its size calls for. */
    chainsdp_backend_t chainsdp_route_backend(const chainsdp_structure_t *structure,
                                              const chainsdp_parameters_t *params);

    /* The attempts on a backend. The parameters fix the presolve and the Schur solver unless AUTO, and
     * their smaller tolerance the accuracy of the Newton steps. */
    chainsdp_route_t chainsdp_route(const chainsdp_structure_t *structure,
                                    const chainsdp_parameters_t *params,
                                    chainsdp_backend_t backend);

#ifdef __cplusplus
}
#endif
