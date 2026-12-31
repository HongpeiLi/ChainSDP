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
#include <stddef.h>
#include <stdint.h>

/* ChainSDP solves the primal-dual pair
 *
 *   (P)  min  sum_k <C_k, X_k> + c'x   s.t.  sum_k <A_ik, X_k> + a_i'x = b_i  (i < m),  X_k PSD,  x free
 *   (D)  max  b'y                       s.t.  S_k = C_k - sum_i y_i A_ik PSD,  sum_i y_i a_i = c
 *
 * with m = num_constraints, symmetric matrices C_k, A_ik of order psd_block_orders[k] and num_free free
 * variables x. Indices are 0-based.
 */

#ifdef __cplusplus
extern "C"
{
#endif

    /* The entries of the constraint matrices A_ik, as arrays of length psd_constraint_nnz: entry t sets
     * A_ik[row_ind[t], col_ind[t]] = val[t] with i = constraint_ind[t] and k = block_ind[t]. Each matrix is
     * given by one triangle: an off-diagonal entry also sets its mirror. Entries at the same position add up. */
    typedef struct
    {
        int *constraint_ind;
        int *block_ind;
        int *row_ind;
        int *col_ind;
        double *val;
    } chainsdp_psd_constraint_t;

    /* The entries of the objective matrices C_k, as arrays of length psd_objective_nnz, with the same rules. */
    typedef struct
    {
        int *block_ind;
        int *row_ind;
        int *col_ind;
        double *val;
    } chainsdp_psd_objective_t;

    /* The free-variable coefficients, as arrays of length free_constraint_nnz: entry t sets a_i[j] = val[t]
     * with i = row_ind[t] and j = col_ind[t]. Entries at the same position add up. */
    typedef struct
    {
        int *row_ind;
        int *col_ind;
        double *val;
    } chainsdp_free_constraint_t;

    /* A model in the form above. chainsdp_model_read allocates one; a caller may also fill one with
     * its own arrays and pass it to chainsdp_problem_create. */
    typedef struct
    {
        chainsdp_psd_constraint_t *psd_constraints;   /* A_ik; may be NULL when psd_constraint_nnz is 0 */
        chainsdp_psd_objective_t *psd_objective;      /* C_k; may be NULL when psd_objective_nnz is 0 */
        chainsdp_free_constraint_t *free_constraints; /* a_i; may be NULL when free_constraint_nnz is 0 */
        double *free_objective;                       /* [num_free] c, or NULL for zero */

        double *right_hand_side; /* [num_constraints] b */
        int *psd_block_orders;   /* [num_psd_blocks] order of each PSD block */
        int num_free;            /* number of free variables */

        int num_constraints; /* number of equality constraints */
        int num_psd_blocks;  /* number of PSD blocks */

        int psd_constraint_nnz;  /* entries of psd_constraints */
        int psd_objective_nnz;   /* entries of psd_objective */
        int free_constraint_nnz; /* entries of free_constraints */

        /* Optional chain metadata, for the STAGE Schur solver. */
        int num_stages;        /* number of stages; 0 without metadata */
        int *block_stage;      /* [num_psd_blocks] stage of each block, or -1; NULL when absent */
        int *constraint_stage; /* [num_constraints] stage of each constraint, -1 for a coupling one; NULL when absent */
    } chainsdp_model_t;

    /* A sparse matrix in compressed sparse row form. */
    typedef struct
    {
        int *row_ptr; /* [num_rows + 1] start of each row in col_ind and val */
        int *col_ind; /* [num_nonzeros] */
        double *val;  /* [num_nonzeros] */
        int num_rows;
        int num_cols;
        int num_nonzeros;
    } chainsdp_csr_matrix_t;

    /* A sparse vector: val[t] at position pos[t]. */
    typedef struct
    {
        long long *pos; /* [len] */
        double *val;    /* [len] */
        int len;
    } chainsdp_sparse_vector_t;

    /* A validated model in the compressed form the solvers take; read-only. Each PSD block is flattened
     * column-major at offset psd_block_offsets[k], and the free variables follow at num_variables. The
     * columns of constraint_matrix are the flattened PSD entries that occur in a constraint, then the free
     * variables. */
    typedef struct
    {
        int num_constraints; /* m */
        int num_psd_blocks;  /* number of PSD blocks */

        long long num_variables;  /* length of the flattened PSD blocks: sum of psd_block_orders[k]^2 */
        int num_active_variables; /* columns of constraint_matrix */
        long long *column_map;    /* [num_active_variables] flattened index of each column */

        chainsdp_csr_matrix_t *constraint_matrix; /* num_constraints x num_active_variables */
        chainsdp_sparse_vector_t *objective;      /* C_k, by flattened index */

        int *psd_block_orders;        /* [num_psd_blocks] order of each PSD block */
        long long *psd_block_offsets; /* [num_psd_blocks + 1] offset of each block in the flattened PSD blocks */

        int num_free;           /* number of free variables */
        int free_offset;        /* column of the first free variable */
        double *free_objective; /* [num_free] c */

        double *right_hand_side; /* [num_constraints] b */

        /* Chain metadata, copied from the model. */
        int num_stages;
        int *block_stage;      /* [num_psd_blocks], or NULL */
        int *constraint_stage; /* [num_constraints], or NULL */
    } chainsdp_problem_t;

    /* When a solve stops. It is OPTIMAL when, on the problem itself, the relative residuals and cone
     * distances of the returned point are below eps_feasible_relative and its relative gap and
     * complementarity below eps_optimal_relative (chainsdp_result_t). */
    typedef struct
    {
        double eps_optimal_relative;  /* relative gap tolerance, > 0 */
        double eps_feasible_relative; /* relative residual tolerance, > 0 */
        double time_sec_limit;        /* wall-clock limit in seconds; 0 for none */
        int iteration_limit;          /* maximum number of iterations of one interior-point solve, > 0 */
    } chainsdp_termination_t;

    /* How the Schur complement system of each Newton step is solved. STAGE runs on the GPU only and
     * needs the chain metadata of the model; without it DIRECT takes its place. */
    typedef enum
    {
        CHAINSDP_SCHUR_AUTO = 0, /* chosen by the structure of the problem */
        CHAINSDP_SCHUR_DIRECT,   /* sparse direct factorization of the whole system */
        CHAINSDP_SCHUR_STAGE     /* stage interiors eliminated first, then the chain of interfaces */
    } chainsdp_schur_solver_t;

    /* Where a problem is solved. */
    typedef enum
    {
        CHAINSDP_BACKEND_AUTO = 0, /* chosen by the size of the problem; the CPU without a GPU */
        CHAINSDP_BACKEND_CPU,
        CHAINSDP_BACKEND_GPU
    } chainsdp_backend_t;

    /* Whether Spruce presolves the problem. */
    typedef enum
    {
        CHAINSDP_PRESOLVE_AUTO = 0, /* chosen by the structure of the problem */
        CHAINSDP_PRESOLVE_OFF,
        CHAINSDP_PRESOLVE_ON
    } chainsdp_presolve_t;

    /* Why a solve stopped. The result holds the best iterate found, whatever the status. */
    typedef enum
    {
        CHAINSDP_STATUS_OPTIMAL,         /* the tolerances are met */
        CHAINSDP_STATUS_TIME_LIMIT,      /* time_sec_limit reached */
        CHAINSDP_STATUS_ITERATION_LIMIT, /* iteration_limit reached */
        CHAINSDP_STATUS_SLOW_PROGRESS,   /* progress stalled short of the tolerances */
        CHAINSDP_STATUS_NUMERICAL_ERROR  /* no further step could be computed */
    } chainsdp_status_t;

/* Layout version of chainsdp_parameters_t, recorded by chainsdp_parameters_init in abi_version. */
#define CHAINSDP_PARAMETERS_ABI_VERSION 1u

    /* Solver parameters. Initialize with chainsdp_parameters_init, then override fields. */
    typedef struct
    {
        size_t struct_size;   /* set by chainsdp_parameters_init */
        uint32_t abi_version; /* set by chainsdp_parameters_init */

        chainsdp_termination_t termination;
        chainsdp_backend_t backend;           /* default CHAINSDP_BACKEND_AUTO */
        chainsdp_presolve_t presolve;         /* default CHAINSDP_PRESOLVE_AUTO */
        chainsdp_schur_solver_t schur_solver; /* default CHAINSDP_SCHUR_AUTO */
        double mehrotra_gamma;                /* fraction of the step to the cone boundary, in (0, 1] */
        int verbose;                          /* log level from 0 (silent) to 3 (debug); 2 prints the iterations */
    } chainsdp_parameters_t;

/* Size of the version-1 layout, the smallest size chainsdp_parameters_init accepts. Later versions
 * only append fields. */
#define CHAINSDP_PARAMETERS_V1_SIZE                                                                                    \
    (offsetof(chainsdp_parameters_t, verbose) + sizeof(((chainsdp_parameters_t *)0)->verbose))

    /* The outcome of a solve, released with chainsdp_result_free. primal_solution and slack_solution
     * hold the PSD blocks one after another in svec form: the lower triangle packed by column,
     * off-diagonals times sqrt(2). chainsdp_write_solution writes them as dense matrices. The
     * residuals, distances, gap and complementarity are those of the returned point on the problem
     * itself, in the 2-norm (of a block the Frobenius norm). */
    typedef struct
    {
        int num_constraints; /* m */
        int num_psd_blocks;  /* number of PSD blocks */
        int num_free;        /* number of free variables */

        long long psd_length;    /* length of the PSD blocks in svec form: the sum of n (n + 1) / 2 */
        double *primal_solution; /* [psd_length] X_k */
        double *free_solution;   /* [num_free] x, or NULL without free variables */
        double *dual_solution;   /* [num_constraints] y */
        double *slack_solution;  /* [psd_length] S_k */

        int iterations;
        double solve_seconds; /* wall-clock seconds of the solve */

        double absolute_primal_residual; /* ||A(X) + a x - b|| */
        double relative_primal_residual; /* ... / (1 + ||b||) */
        double absolute_dual_residual;   /* ||(C - A'y - S, c - a'y)|| */
        double relative_dual_residual;   /* ... / (1 + ||(C, c)||) */
        double primal_objective_value;
        double dual_objective_value;
        double objective_gap;          /* |primal - dual objective| */
        double relative_objective_gap; /* objective_gap / (1 + |primal| + |dual objective|) */
        chainsdp_status_t status;

        double relative_primal_cone_distance; /* distance of X from the PSD cone / (1 + ||X||) */
        double relative_dual_cone_distance;   /* distance of S from the PSD cone / (1 + ||S||) */
        double relative_complementarity;      /* |<X, S>| / (1 + |primal| + |dual objective|) */

        /* The route the point came by, and what it took. solve_seconds covers all of it. */
        chainsdp_backend_t backend;           /* CPU or GPU */
        chainsdp_presolve_t presolve;         /* ON or OFF */
        chainsdp_schur_solver_t schur_solver; /* DIRECT or STAGE */
        int attempts;                         /* routes tried */
        int solved_constraints;               /* size of the problem after the presolve */
        int solved_psd_blocks;
        int solved_free;
        double presolve_seconds;       /* of solve_seconds: the presolve and the recovery of the point, */
        double interior_point_seconds; /* ... the interior-point solves */
        double check_seconds;          /* ... and the checks on the problem itself */
    } chainsdp_result_t;

#ifdef __cplusplus
}
#endif
