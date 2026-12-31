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

#include "ipm_internal.h"
#include "ipm_types.h"

#ifdef __cplusplus
extern "C"
{
#endif

    /* Sparse Schur complement H = A W^2 A' of the CPU solver:
     *   - each PSD cone c contributes A_c (W_c V W_c) A_c', dense on the
     *     constraints touching c (a clique);
     *   - the SOC's W^2 = soc_scale (2 wbar wbar' - J) splits into a diagonal part
     *     on the free-variable coordinates (sparse: constraints sharing a free
     *     variable) and a rank-one part u u', u = sqrt(2 soc_scale) A_soc wbar,
     *     handled by Sherman-Morrison.
     * The pattern of H is fixed: ordering and symbolic factorization run once
     * (schur_setup), the numeric factorization each iteration. */
    typedef struct ipm_schur_s ipm_schur_t;

    /* NULL, with a message, when the matrix is too large. */
    ipm_schur_t *schur_setup(const ipm_problem_t *P);

    /* Assemble H values from the current scaling, factor, and prepare the SMW
     * rank-1 correction. Returns 0 on success, nonzero on non-PD failure. */
    int schur_factor(ipm_schur_t *S, const ipm_problem_t *P, const ipm_scaling_t *sc);

    /* Solve (H + u u') dy = rhs using the factor + Sherman-Morrison. */
    void schur_solve(ipm_schur_t *S, const double *rhs, double *dy);

    /* Raw factor+SMW application, without IR or self-certification. */
    int schur_apply_preconditioner(ipm_schur_t *S, const double *rhs, double *solution);

    /* Refine an existing solution against the complete unregularized operator.
     * It never sets a solver status. */
    void schur_refine_original(ipm_schur_t *S, const double *rhs, double *solution, int budget);

    long long schur_fill(const ipm_schur_t *S);

    /* Accumulated assembly and factorization seconds and factorization count,
     * for the CPU solver's profile line. */
    extern double g_schur_t_assemble, g_schur_t_chol;
    extern int g_schur_nfac;

    void schur_free(ipm_schur_t *S);

#ifdef __cplusplus
}
#endif
