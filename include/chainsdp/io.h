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

    /* Writes a result of a problem to a NumPy NPZ archive with the arrays X (the PSD blocks as dense
     * column-major matrices, one after another), tI_size (the block orders), x_lin (the free variables,
     * when num_free > 0), y, s (the slack blocks, like X) and the scalars pobj, dobj, rel_primal_res,
     * rel_dual_res, rel_obj_gap, rel_primal_cone_dist, rel_dual_cone_dist, rel_complementarity, runtime_sec,
     * presolve_sec, ipm_sec, check_sec, iters, attempts, status (chainsdp_status_string), backend (cpu or gpu),
     * presolve (spruce or off) and schur_solver (direct or stage). Returns 0 on success. */
    int chainsdp_write_solution(const char *path, const chainsdp_result_t *result, const chainsdp_problem_t *problem);

#ifdef __cplusplus
}
#endif
