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

/*
 * Stage backend: condenses the stage interiors of the Schur matrix H and solves
 * the reduced block chain with PCR or a dense Cholesky factorization.
 *
 * factor acts on rank-0 H.  prepare_smw (once per factor when an SOC is present)
 * and solve_checked[_pair] complete the H + u*u' systems and check them against
 * the full Schur operator.
 *
 * Every nonzero return is recoverable.  The caller either replays the whole
 * iteration with a larger regularization or frees this backend and
 * refactors the same operator with full cuDSS; a corrector failure restarts
 * the iteration instead of mixing directions from two operators.
 */
#ifndef CHAINSDP_GPU_IPM_GPU_STAGE_PCR_CUH
#define CHAINSDP_GPU_IPM_GPU_STAGE_PCR_CUH

struct gpu_schur_s;
typedef struct gpu_stage_pcr_s gpu_stage_pcr_t;

/* Solver of the reduced chain. */
typedef enum gpu_stage_pcr_reduced_solver_e
{
    GPU_STAGE_PCR_REDUCED_AUTO = 0, /* dense up to CHAINSDP_GPU_STAGE_DENSE_MAX_REDUCED rows, PCR above */
    GPU_STAGE_PCR_REDUCED_PCR = 1,
    GPU_STAGE_PCR_REDUCED_DENSE = 2
} gpu_stage_pcr_reduced_solver_t;

typedef enum gpu_stage_pcr_status_e
{
    GPU_STAGE_PCR_OK = 0,
    GPU_STAGE_PCR_INVALID = 4201,
    GPU_STAGE_PCR_INACTIVE = 4202,
    GPU_STAGE_PCR_VENDOR = 4203,
    GPU_STAGE_PCR_NUMERIC = 4204,
    GPU_STAGE_PCR_CONTRACT = 4205,
    GPU_STAGE_PCR_MEMORY = 4206,
    GPU_STAGE_PCR_UNSUPPORTED = 4207
} gpu_stage_pcr_status_t;

typedef enum gpu_stage_pcr_separator_e
{
    GPU_STAGE_PCR_SEPARATOR_LEFT_PORT = 0,
    GPU_STAGE_PCR_SEPARATOR_MINIMUM_CUT = 1,
    /* Minimum-cut rows that actually propagate into the following stage.
     * One-sided (dead) branches are absorbed into that stage after an exact
     * symbolic fill check. */
    GPU_STAGE_PCR_SEPARATOR_CARRY_CUT = 2
} gpu_stage_pcr_separator_t;

/* What the setup built. */
typedef struct gpu_stage_pcr_stats_s
{
    int reduced_solver; /* PCR or dense */
    int reduced_dimension;
    int reduced_nnz;
    int reduced_stages;
    int border_rows;
    int separator_kind;
    int separator_physical_stage_offset; /* the stage of the first cut */
    int left_port_rows;
    int minimum_cut_rows;
    int carry_cut_rows;
    /* The interiors: independent components, in groups of equal pattern. */
    int components;
    int component_groups;
    int maximum_component_dimension;
    int maximum_component_front;
    long long component_device_bytes;
} gpu_stage_pcr_stats_t;

/*
 * `source` and its CSR arrays are borrowed for the object's lifetime.
 * `host_stage` maps each of the source->m rows to a physical stage in
 * 0..physical_stages-1, or to -1 for a global border row.  Creation checks the
 * sorted upper-CSR, adjacent-stage structure and takes as separator the
 * forward-carry subset of a per-stage minimum vertex cut when that still gives
 * a block chain, else the full minimum cut, else all left-edge ports.
 * gpu_stage_pcr_factor() reads the values.  NULL when the problem does not fit.
 */
gpu_stage_pcr_t *gpu_stage_pcr_create(struct gpu_schur_s *source,
                                      const int *host_stage,
                                      int physical_stages,
                                      gpu_stage_pcr_reduced_solver_t reduced_solver);

int gpu_stage_pcr_is_active(const gpu_stage_pcr_t *backend);

/* Factor rank-0 H: the stage interiors, then the reduced chain they leave. */
int gpu_stage_pcr_factor(gpu_stage_pcr_t *backend);

/* Applies the inverse of rank-0 H to one or two columns, without the residual check of the entry points below. */
int gpu_stage_pcr_solve_base(gpu_stage_pcr_t *backend,
                             int columns,
                             const double *const *d_rhs,
                             double *const *d_solutions);

/* True when H^-1*u can be deferred and solved together with the first two
 * Newton columns: an SOC is present and the reduced solver is dense. */
int gpu_stage_pcr_supports_fused_smw_pair(const gpu_stage_pcr_t *backend);

/* Solve H z=u, validate/refine that base solve, and publish the existing
 * Sherman-Morrison denominator stored by gpu_schur_t.  This is a no-op (and
 * clears denom_h) when no SOC is present. */
int gpu_stage_pcr_prepare_smw(gpu_stage_pcr_t *backend,
                              int max_refinement_steps,
                              double residual_tolerance,
                              double *out_relative_residual);

/* Complete (H + u*u') solves.  Each result receives the existing SMW
 * correction, is checked against the full sparse Schur operator, and is
 * refined with rank-0 stage solves up to the requested limit. */
int gpu_stage_pcr_solve_checked(gpu_stage_pcr_t *backend,
                                const double *d_rhs,
                                double *d_solution,
                                int max_refinement_steps,
                                double residual_tolerance,
                                double *out_relative_residual);
int gpu_stage_pcr_solve_pair_checked(gpu_stage_pcr_t *backend,
                                     const double *d_rhs0,
                                     const double *d_rhs1,
                                     double *d_solution0,
                                     double *d_solution1,
                                     int max_refinement_steps,
                                     double residual_tolerance,
                                     double *out_relative_residual0,
                                     double *out_relative_residual1);

int gpu_stage_pcr_get_stats(const gpu_stage_pcr_t *backend, gpu_stage_pcr_stats_t *out_stats);
void gpu_stage_pcr_free(gpu_stage_pcr_t *backend);

#endif /* CHAINSDP_GPU_IPM_GPU_STAGE_PCR_CUH */
