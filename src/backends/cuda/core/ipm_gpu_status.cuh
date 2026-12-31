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

/* Stable internal status namespace shared by the Schur primitives and the
 * IPM replay state machine.  Keep vendor return codes out of this positive
 * range; gpu_chol_* maps cuDSS device INFO to negative values. */
enum gpu_schur_status_t
{
    GPU_SCHUR_OK = 0,

    GPU_SCHUR_SOC_BASE_SOLVE_FAILED = 1003,

    GPU_SCHUR_INVALID_STATE = 3001,
    GPU_SCHUR_INVALID_SMW_STATE = 3002,
    GPU_SCHUR_SMW_NONFINITE = 3003,
    GPU_SCHUR_RHS_NORM_NONFINITE = 3010,
    GPU_SCHUR_SMW_DOT_NONFINITE = 3011,
    GPU_SCHUR_RESIDUAL_NORM_NONFINITE = 3012,
    GPU_SCHUR_IR_BUDGET_EXHAUSTED = 3013,

    /* cuDSS could not be created or fails before it has factored any matrix, for
     * example for want of GPU memory: no other shift or iterate helps. */
    GPU_SCHUR_FACTOR_UNAVAILABLE = 3030,

    /* Solver-only control-flow sentinel: discard every direction formed with
     * the current factor generation and replay the unchanged IPM iteration. */
    GPU_SCHUR_RESTART_ITERATION = 3101
};
