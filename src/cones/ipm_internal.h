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

#include "ipm_types.h"
#include <chainsdp/types.h>

#ifdef __cplusplus
extern "C"
{
#endif

    /* LAPACK/BLAS Fortran ABI prototypes (column-major, trailing underscore), as
     * exported by reference LAPACK, OpenBLAS and MKL. */
    void dgemm_(const char *transa,
                const char *transb,
                const int *m,
                const int *n,
                const int *k,
                const double *alpha,
                const double *A,
                const int *lda,
                const double *B,
                const int *ldb,
                const double *beta,
                double *C,
                const int *ldc);
    void dgemv_(const char *trans,
                const int *m,
                const int *n,
                const double *alpha,
                const double *A,
                const int *lda,
                const double *x,
                const int *incx,
                const double *beta,
                double *y,
                const int *incy);
    void dsyrk_(const char *uplo,
                const char *trans,
                const int *n,
                const int *k,
                const double *alpha,
                const double *A,
                const int *lda,
                const double *beta,
                double *C,
                const int *ldc);
    void dpotrf_(const char *uplo, const int *n, double *A, const int *lda, int *info);
    void dpotrs_(const char *uplo,
                 const int *n,
                 const int *nrhs,
                 const double *A,
                 const int *lda,
                 double *B,
                 const int *ldb,
                 int *info);
    void dpotri_(const char *uplo, const int *n, double *A, const int *lda, int *info);
    void dposv_(const char *uplo,
                const int *n,
                const int *nrhs,
                double *A,
                const int *lda,
                double *B,
                const int *ldb,
                int *info);
    void dsyevd_(const char *jobz,
                 const char *uplo,
                 const int *n,
                 double *A,
                 const int *lda,
                 double *w,
                 double *work,
                 const int *lwork,
                 int *iwork,
                 const int *liwork,
                 int *info);
    void dtrtri_(const char *uplo, const char *diag, const int *n, double *A, const int *lda, int *info);
    void dtrsm_(const char *side,
                const char *uplo,
                const char *transa,
                const char *diag,
                const int *m,
                const int *n,
                const double *alpha,
                const double *A,
                const int *lda,
                double *B,
                const int *ldb);
    double dnrm2_(const int *n, const double *x, const int *incx);
    double ddot_(const int *n, const double *x, const int *incx, const double *y, const int *incy);

    /* Per-cone NT scaling.
     *   PSD block of order n: the symmetric scaling matrix W (n x n, column-major)
     *   with W S W = X and its square root and inverse square root.
     *   SOC of length n: the scale and the normalized scaling point wbar, so that
     *   W^2 and its square root apply in O(n). */
    typedef struct
    {
        ipm_cone_kind_t kind;
        int n;      /* PSD: matrix dim. SOC: cone length. */
        int len;    /* stacked svec/vector length. */
        int offset; /* offset into stacked vector. */

        /* PSD: NT scaling matrix W (n x n) with W S W = X; W^2 operator (dual->primal)
         * is the congruence V -> W V W. Wh = W^{1/2}, Whi = W^{-1/2} give the
         * operator square root S (V -> Wh V Wh) needed for the Mehrotra corrector. */
        double *W;
        double *Wh;  /* W^{1/2} */
        double *Whi; /* W^{-1/2} */
        double *eig; /* [n] scratch eigenvalues */

        /* SOC: W^2 = soc_scale*(2 wbar wbar' - J), soc_scale = sqrt(jdet x / jdet s).
         * The sqrt operator S = sqrt(soc_scale)*Q_{wbar_h}, wbar_h = wbar^{1/2}. */
        double soc_scale;
        double *wbar;   /* [n] normalized scaling point, jdet=1 */
        double *wbar_h; /* [n] wbar^{1/2}, jdet=1 */
    } ipm_cone_scaling_t;

    typedef struct
    {
        int n_cones;
        ipm_cone_scaling_t *cones; /* [n_cones] */
        /* scaled point lambda over the whole stacked vector (for centrality / step) */
        double *lambda; /* [total_dim] */
        int total_dim;
        /* scratch sized to max over cones of (PSD: n*n, SOC: n) */
        int max_psd_n;
        int scratch_len;
        double *mat_a;
        double *mat_b;
        double *mat_c;
        double *mat_d;
        double *mat_e;
        double *eig_work;
        int eig_lwork;
        int *eig_iwork;
        int eig_liwork;
    } ipm_scaling_t;

    /* svec <-> mat conversion for one PSD block (col-major n x n).
     *   mat[i + j*n] = (i==j) ? v[diag] : v[offdiag]/sqrt2   (symmetric fill)
     *   svec: diag -> M[i,i]; offdiag(i>j) -> sqrt2 * M[i,j]
     */
    void ipm_svec_to_mat(int n, const double *sv, double *M);
    void ipm_mat_to_svec(int n, const double *M, double *sv);

    /* Scaling lifecycle. */
    ipm_scaling_t *ipm_scaling_alloc(const ipm_problem_t *P);
    void ipm_scaling_free(ipm_scaling_t *sc);

    /* Recompute NT scaling from current (x, s). Returns 0 on success, nonzero if a
     * block was not PD (numerical failure). */
    int ipm_compute_scaling(const ipm_problem_t *P, const double *x, const double *s, ipm_scaling_t *sc);

    /* Apply the cone Hessian operator W^2 (maps dual->primal; W^2 s = x) to a
     * stacked vector: out = W^2 v. PSD block: svec(W mat(v) W). SOC block:
     * soc_scale (2 (wbar.v) wbar - J v). out must not alias v. */
    void ipm_apply_WtW(const ipm_problem_t *P, const ipm_scaling_t *sc, const double *v, double *out);

    /* Operator square root S (S^2 = W^2) and its inverse. PSD: congruence by
     * W^{1/2} / W^{-1/2}. SOC: sqrt(soc_scale) Q_{wbar^{1/2}} and inverse. The
     * scaled point is lambda = S(s) = S^{-1}(x). out must not alias v. */
    void ipm_apply_S(const ipm_problem_t *P, const ipm_scaling_t *sc, const double *v, double *out);
    void ipm_apply_Si(const ipm_problem_t *P, const ipm_scaling_t *sc, const double *v, double *out);

    /* Cone Jordan product out = a o b. PSD: svec((AB+BA)/2). SOC: (a.b, a0 b1 +
     * b0 a1). out must not alias a or b. */
    void ipm_jordan_product(const ipm_problem_t *P, const double *a, const double *b, double *out);

    /* Solve the Jordan multiplication equation lambda o out = rhs on every cone
     * block: a spectral Sylvester solve for PSD blocks, the closed-form arrowhead
     * solve for the SOC. Returns nonzero if lambda is not interior, a value is
     * not finite or a spectral solve fails; out is then unchanged. */
    int ipm_jordan_product_inverse(const ipm_problem_t *P, const double *lambda, const double *rhs, double *out);

    /* Cone Jordan inverse: out = v^{-1}. PSD: svec(mat(v)^{-1}). SOC: J v / jdet(v).
     * Returns 0 on success, nonzero if a block is not invertible. */
    int ipm_cone_inverse(const ipm_problem_t *P, const double *v, double *out);

    /* Cone identity element e (stacked). */
    void ipm_cone_identity(const ipm_problem_t *P, double *e);

    /* Max step alpha >= 0 keeping x + alpha dx in the cone (capped at a large
     * value by the caller). PSD via generalized min-eigenvalue, SOC closed form. */
    double ipm_max_step(const ipm_problem_t *P, const double *x, const double *dx);

    /* Degree of the cone (sum of PSD dims + number of SOC cones) = barrier param. */
    double ipm_cone_degree(const ipm_problem_t *P);

#ifdef __cplusplus
}
#endif
