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

/* Spruce's presolve of a problem (builds with CHAINSDP_WITH_SPRUCE).
 *
 * The problem goes to Spruce with its PSD blocks in svec coordinates. Spruce eliminates free variables and
 * removes dependent constraints, and the problem it leaves, scaled, goes to an interior-point solver. The
 * recovery maps the point back. */

#include <chainsdp/types.h>

#ifdef __cplusplus
extern "C"
{
#endif

    typedef struct chainsdp_presolved_s chainsdp_presolved_t;

    /* Presolves a problem, which must outlive the result. NULL, with a message on stderr, when Spruce reports
     * a problem or leaves one ChainSDP does not take. */
    chainsdp_presolved_t *chainsdp_presolve(const chainsdp_problem_t *problem);

    /* The presolved problem for a solver. With with_stages it has the stage labels of the blocks, when the original
     * has them. The problem belongs to the presolve and stays until a call with another argument. */
    const chainsdp_problem_t *chainsdp_presolved_problem(chainsdp_presolved_t *presolved, int with_stages);

    /* The original objective is scale * value + offset of that of the last presolved problem. */
    void chainsdp_presolved_objective(const chainsdp_presolved_t *presolved, double *scale, double *offset);

    /* The point of a solve of the last presolved problem as a result on the original one, with the status and
     * the iterations of the solve; chainsdp_check_point fills in its errors. NULL, with a message, when Spruce
     * cannot recover the point. */
    chainsdp_result_t *chainsdp_postsolve(const chainsdp_presolved_t *presolved, const chainsdp_result_t *solved);

    void chainsdp_presolved_free(chainsdp_presolved_t *presolved);

#ifdef __cplusplus
}
#endif
