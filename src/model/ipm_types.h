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

    /* The IPM's internal problem, the conic pair in SeDuMi standard form
     *     (P)  min c'x  s.t.  A x = b,  x in K
     *     (D)  max b'y  s.t.  A'y + s = c,  s in K*
     * K is a product of
     *   - PSD blocks S+^{n_k} in svec form (lower triangle by columns, off-diagonals
     *     times sqrt(2), so <A, X> = svec(A)'svec(X)), and
     *   - at most one second-order cone Q^{f+1} = {(x0; x_free) : ||x_free|| <= x0}
     *     that embeds the f free variables (entries unscaled).
     * The cone variables are stacked into one vector of length total_dim, in cone
     * order; cones[i].offset is the start of cone i. */

    typedef enum
    {
        IPM_CONE_PSD = 0,
        IPM_CONE_SOC = 1,
    } ipm_cone_kind_t;

    typedef struct
    {
        ipm_cone_kind_t kind;
        int n;      /* PSD: matrix dimension n_k. SOC: cone length (incl leading x0). */
        int len;    /* stacked length: PSD -> n(n+1)/2 (svec), SOC -> n. */
        int offset; /* start index of this cone's slab in the stacked vector. */
    } ipm_cone_t;

    typedef struct
    {
        int m;             /* number of equality constraints */
        int n_cones;       /* number of cones (PSD blocks + at most one SOC) */
        ipm_cone_t *cones; /* [n_cones] */
        int total_dim;     /* sum of cones[i].len */

        /* Constraint matrix in svec/cone coordinates (CSR), m x total_dim, plus its
         * transpose for cheap A'y. */
        chainsdp_csr_matrix_t *A;
        chainsdp_csr_matrix_t *At;

        double *b; /* [m] right-hand side */
        double *c; /* [total_dim] objective in cone coordinates (dense) */

        /* Norms cached for relative residual reporting. */
        double norm_b; /* 1 + ||b|| */
        double norm_c; /* 1 + ||c|| */
    } ipm_problem_t;

    /* svec index of (i,j), i>=j, within an n x n block (column-major lower tri). */
    static inline int ipm_svec_index(int n, int i, int j)
    {
        /* sum_{l=0}^{j-1}(n-l) + (i-j) */
        return j * n - (j * (j - 1)) / 2 + (i - j);
    }

    /* svec length for an n x n symmetric block. */
    static inline int ipm_svec_len(int n)
    {
        return (n * (n + 1)) / 2;
    }

    /* The svec coordinates, over all blocks, of increasing indices of the flattened PSD blocks, and what a matrix
     * entry there is multiplied by: 1 on the diagonal and sqrt(2) below it, for its mirror image too; 0 above. */
    void
    ipm_svec_places(const chainsdp_problem_t *prob, const long long *flat, int count, long long *place, double *weight);

    /* Build the IPM problem from the compressed problem (flattened dense PSD
     * blocks): off-diagonal PSD columns are merged into svec coordinates and the
     * num_free free variables are embedded into a trailing SOC. Returns NULL on
     * failure. */
    ipm_problem_t *build_ipm_problem(const chainsdp_problem_t *prob);

    void free_ipm_problem(ipm_problem_t *p);

    /* Gives a result the point (x, s, y) / tau, x and s in the cone coordinates of the problem. */
    void ipm_set_point(chainsdp_result_t *result,
                       const chainsdp_problem_t *prob,
                       const double *x,
                       const double *s,
                       const double *y,
                       double tau);

    /* y := alpha * A * x + beta * y  (x length total_dim, y length m). */
    void ipm_A_mul(const ipm_problem_t *p, double alpha, const double *x, double beta, double *y);

    /* x := alpha * A' * y + beta * x  (y length m, x length total_dim). */
    void ipm_At_mul(const ipm_problem_t *p, double alpha, const double *y, double beta, double *x);

#ifdef __cplusplus
}
#endif
