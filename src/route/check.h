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

/* The check of a point on the problem itself, from the problem's data and the point alone. */

#include <chainsdp/types.h>

#ifdef __cplusplus
extern "C"
{
#endif

    /* The slack C - A'y of a dual point y, in the layout of chainsdp_result_t.slack_solution. */
    void chainsdp_dual_slack(const chainsdp_problem_t *problem, const double *y, double *slack);

    /* Measures the point of a result (the layout of chainsdp_result_t) and writes its objectives,
     * residuals, cone distances, gap and complementarity into the result. Returns 0, or -1 when the
     * point does not belong to the problem or a value is not finite; the result then keeps its values. */
    int chainsdp_check_point(const chainsdp_problem_t *problem, chainsdp_result_t *result);

    /* The largest of the relative errors of a checked result, each over its tolerance: the point meets
     * the tolerances when this is below one. */
    double chainsdp_worst_error(const chainsdp_result_t *result, const chainsdp_termination_t *tolerance);

#ifdef __cplusplus
}
#endif
