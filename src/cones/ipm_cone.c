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

#include "ipm_internal.h"
#include "parameters.h"
#include "utils.h"
#include <limits.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double SQRT2 = 1.4142135623730950488;
static const double INV_SQRT2 = 0.7071067811865475244;

/* ===================== svec <-> mat (one PSD block) ====================== */

void ipm_svec_to_mat(int n, const double *sv, double *M)
{
    for (int j = 0; j < n; j++)
    {
        for (int i = j; i < n; i++)
        {
            int idx = ipm_svec_index(n, i, j);
            double v = sv[idx];
            if (i == j)
            {
                M[i + j * n] = v;
            }
            else
            {
                double h = v * INV_SQRT2;
                M[i + j * n] = h;
                M[j + i * n] = h;
            }
        }
    }
}

void ipm_mat_to_svec(int n, const double *M, double *sv)
{
    for (int j = 0; j < n; j++)
    {
        for (int i = j; i < n; i++)
        {
            int idx = ipm_svec_index(n, i, j);
            double v = M[i + j * n];
            sv[idx] = (i == j) ? v : SQRT2 * v;
        }
    }
}

/* ===================== scaling lifecycle ====================== */

ipm_scaling_t *ipm_scaling_alloc(const ipm_problem_t *P)
{
    ipm_scaling_t *sc = (ipm_scaling_t *)safe_calloc(1, sizeof(ipm_scaling_t));
    sc->n_cones = P->n_cones;
    sc->total_dim = P->total_dim;
    sc->cones =
        (ipm_cone_scaling_t *)safe_calloc((size_t)(P->n_cones > 0 ? P->n_cones : 1), sizeof(ipm_cone_scaling_t));
    sc->lambda = (double *)safe_calloc((size_t)(P->total_dim > 0 ? P->total_dim : 1), sizeof(double));

    int max_n = 1;
    long long scratch = 1;
    for (int k = 0; k < P->n_cones; k++)
    {
        ipm_cone_scaling_t *cs = &sc->cones[k];
        cs->kind = P->cones[k].kind;
        cs->n = P->cones[k].n;
        cs->len = P->cones[k].len;
        cs->offset = P->cones[k].offset;
        if (cs->kind == IPM_CONE_PSD)
        {
            int n = cs->n;
            cs->W = (double *)safe_malloc((size_t)n * n * sizeof(double));
            cs->Wh = (double *)safe_malloc((size_t)n * n * sizeof(double));
            cs->Whi = (double *)safe_malloc((size_t)n * n * sizeof(double));
            cs->eig = (double *)safe_malloc((size_t)n * sizeof(double));
            if (n > max_n)
                max_n = n;
            if ((long long)n * n > scratch)
                scratch = (long long)n * n;
        }
        else
        {
            cs->wbar = (double *)safe_malloc((size_t)cs->n * sizeof(double));
            cs->wbar_h = (double *)safe_malloc((size_t)cs->n * sizeof(double));
            cs->soc_scale = 1.0;
            if (cs->n > scratch)
                scratch = cs->n;
        }
    }
    sc->max_psd_n = max_n;
    sc->scratch_len = (int)scratch;
    sc->mat_a = (double *)safe_malloc((size_t)scratch * sizeof(double));
    sc->mat_b = (double *)safe_malloc((size_t)scratch * sizeof(double));
    sc->mat_c = (double *)safe_malloc((size_t)scratch * sizeof(double));
    sc->mat_d = (double *)safe_malloc((size_t)scratch * sizeof(double));
    sc->mat_e = (double *)safe_malloc((size_t)scratch * sizeof(double));
    sc->eig_lwork = 1 + 6 * max_n + 2 * max_n * max_n;
    sc->eig_liwork = 3 + 5 * max_n;
    sc->eig_work = (double *)safe_malloc((size_t)sc->eig_lwork * sizeof(double));
    sc->eig_iwork = (int *)safe_malloc((size_t)sc->eig_liwork * sizeof(int));
    return sc;
}

void ipm_scaling_free(ipm_scaling_t *sc)
{
    if (!sc)
        return;
    for (int k = 0; k < sc->n_cones; k++)
    {
        free(sc->cones[k].W);
        free(sc->cones[k].Wh);
        free(sc->cones[k].Whi);
        free(sc->cones[k].eig);
        free(sc->cones[k].wbar);
        free(sc->cones[k].wbar_h);
    }
    free(sc->cones);
    free(sc->lambda);
    free(sc->mat_a);
    free(sc->mat_b);
    free(sc->mat_c);
    free(sc->mat_d);
    free(sc->mat_e);
    free(sc->eig_work);
    free(sc->eig_iwork);
    free(sc);
}

/* ===================== PSD NT scaling ====================== */
/* W = Ls^{-T} Q L^{1/2} Q' Ls^{-1}, with S = Ls Ls', M = Ls' X Ls = Q L Q'.
 * Verified: congruence V -> W V W maps svec(S) to svec(X). */
static int compute_psd_scaling(ipm_scaling_t *sc, ipm_cone_scaling_t *cs, const double *x_blk, const double *s_blk)
{
    int n = cs->n;
    double *a = sc->mat_a, *b = sc->mat_b, *c = sc->mat_c, *d = sc->mat_d, *e = sc->mat_e;
    int info;
    double one = 1.0, zero = 0.0;

    double *X = a, *Ls = b;
    ipm_svec_to_mat(n, x_blk, X);
    ipm_svec_to_mat(n, s_blk, Ls);

    dpotrf_("L", &n, Ls, &n, &info);
    if (info != 0)
        return 1;
    for (int j = 0; j < n; j++)
        for (int i = 0; i < j; i++)
            Ls[i + j * n] = 0.0;

    dgemm_("N", "N", &n, &n, &n, &one, X, &n, Ls, &n, &zero, c, &n); /* c=X Ls */
    dgemm_("T", "N", &n, &n, &n, &one, Ls, &n, c, &n, &zero, d, &n); /* d=Ls'c=M */

    dsyevd_("V", "L", &n, d, &n, cs->eig, sc->eig_work, &sc->eig_lwork, sc->eig_iwork, &sc->eig_liwork, &info);
    if (info != 0)
        return 2;
    for (int i = 0; i < n; i++)
        if (cs->eig[i] <= 0.0)
            return 3;
    double *Q = d;

    /* B = Q diag(sqrt lam) Q' -> c (QL in a) */
    for (int j = 0; j < n; j++)
    {
        double sl = sqrt(cs->eig[j]);
        for (int i = 0; i < n; i++)
            a[i + j * n] = Q[i + j * n] * sl;
    }
    dgemm_("N", "T", &n, &n, &n, &one, a, &n, Q, &n, &zero, c, &n); /* B = c */

    /* Lsi = inv(Ls) -> a (b holds Ls) */
    memcpy(a, b, (size_t)n * n * sizeof(double));
    dtrtri_("L", "N", &n, a, &n, &info);
    if (info != 0)
        return 4;
    for (int j = 0; j < n; j++)
        for (int i = 0; i < j; i++)
            a[i + j * n] = 0.0;
    double *Lsi = a;

    /* W = Lsi' B Lsi : e = B(c) Lsi(a) ; W = Lsi(a)' e */
    dgemm_("N", "N", &n, &n, &n, &one, c, &n, Lsi, &n, &zero, e, &n);
    dgemm_("T", "N", &n, &n, &n, &one, Lsi, &n, e, &n, &zero, cs->W, &n);

    /* operator sqrt: Wh = W^{1/2}, Whi = W^{-1/2} via eig(W). W is in cs->W. */
    memcpy(d, cs->W, (size_t)n * n * sizeof(double)); /* d = W */
    dsyevd_("V", "L", &n, d, &n, cs->eig, sc->eig_work, &sc->eig_lwork, sc->eig_iwork, &sc->eig_liwork, &info);
    if (info != 0)
        return 5;
    for (int i = 0; i < n; i++)
        if (cs->eig[i] <= 0.0)
            return 6;
    double *U = d;
    for (int j = 0; j < n; j++)
    {
        double sl = sqrt(cs->eig[j]);
        for (int i = 0; i < n; i++)
            a[i + j * n] = U[i + j * n] * sl; /* a = U sqrt(nu) */
    }
    dgemm_("N", "T", &n, &n, &n, &one, a, &n, U, &n, &zero, cs->Wh, &n);
    for (int j = 0; j < n; j++)
    {
        double isl = 1.0 / sqrt(cs->eig[j]);
        for (int i = 0; i < n; i++)
            a[i + j * n] = U[i + j * n] * isl;
    }
    dgemm_("N", "T", &n, &n, &n, &one, a, &n, U, &n, &zero, cs->Whi, &n);
    return 0;
}

/* ===================== SOC NT scaling ====================== */
static double soc_jdet(int n, const double *v)
{
    double s = v[0] * v[0];
    for (int i = 1; i < n; i++)
        s -= v[i] * v[i];
    return s;
}

/* Compute value * numerator_scale / denominator_scale without forming a scale
 * ratio that may overflow before multiplication by a small value. */
static double scaled_ratio_product(double value, double numerator_scale, double denominator_scale)
{
    if (value == 0.0 || numerator_scale == 0.0)
        return 0.0;
    int ev = 0, en = 0, ed = 0;
    double mv = frexp(value, &ev);
    double mn = frexp(numerator_scale, &en);
    double md = frexp(denominator_scale, &ed);
    return scalbn((mv * mn) / md, ev + en - ed);
}

static int compute_soc_scaling(ipm_scaling_t *sc, ipm_cone_scaling_t *cs, const double *x_blk, const double *s_blk)
{
    int n = cs->n;
    double jx = soc_jdet(n, x_blk);
    double js = soc_jdet(n, s_blk);
    if (jx <= 0.0 || js <= 0.0)
        return 1;
    double sjx = sqrt(jx), sjs = sqrt(js);

    double *xbar = sc->mat_a, *sbar = sc->mat_b;
    for (int i = 0; i < n; i++)
    {
        xbar[i] = x_blk[i] / sjx;
        sbar[i] = s_blk[i] / sjs;
    }
    double dotxs = 0.0;
    for (int i = 0; i < n; i++)
        dotxs += xbar[i] * sbar[i];
    double gamma = sqrt((1.0 + dotxs) / 2.0);

    cs->wbar[0] = (xbar[0] + sbar[0]) / (2.0 * gamma);
    for (int i = 1; i < n; i++)
        cs->wbar[i] = (xbar[i] - sbar[i]) / (2.0 * gamma);

    cs->soc_scale = sjx / sjs; /* W^2 = (sjx/sjs) (2 wbar wbar' - J) */

    /* wbar_h = wbar^{1/2} (Jordan sqrt). Since jdet(wbar)=1:
     *   wbar^{1/2} = (wbar + e) / sqrt(2*(wbar0 + 1)),  e=(1,0,...,0). */
    double denom = sqrt(2.0 * (cs->wbar[0] + 1.0));
    cs->wbar_h[0] = (cs->wbar[0] + 1.0) / denom;
    for (int i = 1; i < n; i++)
        cs->wbar_h[i] = cs->wbar[i] / denom;
    return 0;
}

#ifdef _OPENMP
/* Per-cone work is split into contiguous cone ranges, each with its own
 * scratch; every cone is computed exactly as in the serial loop, so the
 * results do not depend on the number of threads. The gate bounds the PSD
 * order only: a second-order cone needs scratch linear in its length, so a
 * long one (free variables) costs each thread little. */
static int parallel_small_cones(const ipm_problem_t *P, const ipm_scaling_t *sc)
{
    return P->n_cones >= CHAINSDP_CPU_CONE_PARALLEL_MIN_CONES &&
        (long long)sc->max_psd_n * sc->max_psd_n <=
        CHAINSDP_CPU_CONE_PARALLEL_MAX_ORDER * CHAINSDP_CPU_CONE_PARALLEL_MAX_ORDER &&
        omp_get_max_threads() > 1 && !omp_in_parallel();
}

static int cone_chunk_begin(int n, int tid, int threads)
{
    return (int)((long long)n * tid / threads);
}
#endif

static int compute_scaling_range(const double *x, const double *s, ipm_scaling_t *sc, int first, int stop)
{
    for (int k = first; k < stop; ++k)
    {
        ipm_cone_scaling_t *cs = &sc->cones[k];
        const double *xb = x + cs->offset;
        const double *sb = s + cs->offset;
        const int rc =
            cs->kind == IPM_CONE_PSD ? compute_psd_scaling(sc, cs, xb, sb) : compute_soc_scaling(sc, cs, xb, sb);
        if (rc)
            return (k + 1) * 100 + rc;
    }
    return 0;
}

int ipm_compute_scaling(const ipm_problem_t *P, const double *x, const double *s, ipm_scaling_t *sc)
{
#ifdef _OPENMP
    if (parallel_small_cones(P, sc))
    {
        int first_error = INT_MAX;
#pragma omp parallel reduction(min : first_error)
        {
            ipm_scaling_t local = *sc;
            const size_t len = (size_t)sc->scratch_len;
            double *mat = safe_malloc(5 * len * sizeof(double));
            local.mat_a = mat;
            local.mat_b = mat + len;
            local.mat_c = mat + 2 * len;
            local.mat_d = mat + 3 * len;
            local.mat_e = mat + 4 * len;
            local.eig_work = safe_malloc((size_t)sc->eig_lwork * sizeof(double));
            local.eig_iwork = safe_malloc((size_t)sc->eig_liwork * sizeof(int));
            const int thread = omp_get_thread_num(), threads = omp_get_num_threads();
            const int first = cone_chunk_begin(P->n_cones, thread, threads);
            const int stop = cone_chunk_begin(P->n_cones, thread + 1, threads);
            const int rc = compute_scaling_range(x, s, &local, first, stop);
            if (rc)
                first_error = rc;
            free(local.eig_iwork);
            free(local.eig_work);
            free(mat);
        }
        return first_error == INT_MAX ? 0 : first_error;
    }
#endif
    return compute_scaling_range(x, s, sc, 0, P->n_cones);
}

/* ===================== apply W^2 ====================== */

static void apply_psd_WtW(int n, const double *W, const double *v_blk, double *out_blk, double *m1, double *m2)
{
    ipm_svec_to_mat(n, v_blk, m1);
    double one = 1.0, zero = 0.0;
    dgemm_("N", "N", &n, &n, &n, &one, W, &n, m1, &n, &zero, m2, &n); /* m2=W V */
    dgemm_("N", "N", &n, &n, &n, &one, m2, &n, W, &n, &zero, m1, &n); /* m1=W V W */
    ipm_mat_to_svec(n, m1, out_blk);
}

static void
apply_WtW_range(const ipm_scaling_t *sc, const double *v, double *out, int first, int stop, double *a, double *b)
{
    for (int k = first; k < stop; k++)
    {
        const ipm_cone_scaling_t *cs = &sc->cones[k];
        const double *vb = v + cs->offset;
        double *ob = out + cs->offset;
        if (cs->kind == IPM_CONE_PSD)
        {
            apply_psd_WtW(cs->n, cs->W, vb, ob, a, b);
        }
        else
        {
            int n = cs->n;
            double wv = 0.0;
            for (int i = 0; i < n; i++)
                wv += cs->wbar[i] * vb[i];
            ob[0] = cs->soc_scale * (2.0 * wv * cs->wbar[0] - vb[0]);
            for (int i = 1; i < n; i++)
                ob[i] = cs->soc_scale * (2.0 * wv * cs->wbar[i] + vb[i]);
        }
    }
}

void ipm_apply_WtW(const ipm_problem_t *P, const ipm_scaling_t *sc, const double *v, double *out)
{
#ifdef _OPENMP
    if (parallel_small_cones(P, sc))
    {
#pragma omp parallel
        {
            const size_t len = (size_t)sc->max_psd_n * sc->max_psd_n;
            double *work = safe_malloc(2 * len * sizeof(double));
            const int thread = omp_get_thread_num(), threads = omp_get_num_threads();
            apply_WtW_range(sc,
                            v,
                            out,
                            cone_chunk_begin(P->n_cones, thread, threads),
                            cone_chunk_begin(P->n_cones, thread + 1, threads),
                            work,
                            work + len);
            free(work);
        }
        return;
    }
#endif
    apply_WtW_range(sc, v, out, 0, P->n_cones, sc->mat_a, sc->mat_b);
}

/* ===================== operator sqrt S and Si ====================== */

/* SOC: apply Q_{p} scaled: out = fac * (2 (p.v) p - J v). */
static void soc_quadrep(int n, const double *p, double fac, const double *v, double *out)
{
    double pv = 0.0;
    for (int i = 0; i < n; i++)
        pv += p[i] * v[i];
    out[0] = fac * (2.0 * pv * p[0] - v[0]);
    for (int i = 1; i < n; i++)
        out[i] = fac * (2.0 * pv * p[i] + v[i]);
}

void ipm_apply_S(const ipm_problem_t *P, const ipm_scaling_t *sc, const double *v, double *out)
{
    ipm_scaling_t *scm = (ipm_scaling_t *)sc;
    for (int k = 0; k < P->n_cones; k++)
    {
        const ipm_cone_scaling_t *cs = &sc->cones[k];
        const double *vb = v + cs->offset;
        double *ob = out + cs->offset;
        if (cs->kind == IPM_CONE_PSD)
            apply_psd_WtW(cs->n, cs->Wh, vb, ob, scm->mat_a, scm->mat_b);
        else
            soc_quadrep(cs->n, cs->wbar_h, sqrt(cs->soc_scale), vb, ob);
    }
}

void ipm_apply_Si(const ipm_problem_t *P, const ipm_scaling_t *sc, const double *v, double *out)
{
    ipm_scaling_t *scm = (ipm_scaling_t *)sc;
    for (int k = 0; k < P->n_cones; k++)
    {
        const ipm_cone_scaling_t *cs = &sc->cones[k];
        const double *vb = v + cs->offset;
        double *ob = out + cs->offset;
        if (cs->kind == IPM_CONE_PSD)
        {
            apply_psd_WtW(cs->n, cs->Whi, vb, ob, scm->mat_a, scm->mat_b);
        }
        else
        {
            /* S^{-1} = (1/sqrt(scale)) Q_{J wbar_h}.  J wbar_h = (wbar_h0,-wbar_h1) */
            int n = cs->n;
            double jwv = cs->wbar_h[0] * vb[0];
            for (int i = 1; i < n; i++)
                jwv -= cs->wbar_h[i] * vb[i];
            double fac = 1.0 / sqrt(cs->soc_scale);
            ob[0] = fac * (2.0 * jwv * cs->wbar_h[0] - vb[0]);
            for (int i = 1; i < n; i++)
                ob[i] = fac * (2.0 * jwv * (-cs->wbar_h[i]) + vb[i]);
        }
    }
}

/* ===================== Jordan product ====================== */

void ipm_jordan_product(const ipm_problem_t *P, const double *a, const double *b, double *out)
{
    int max_n = 1;
    for (int k = 0; k < P->n_cones; k++)
        if (P->cones[k].kind == IPM_CONE_PSD && P->cones[k].n > max_n)
            max_n = P->cones[k].n;
    double *MA = (double *)safe_malloc((size_t)max_n * max_n * sizeof(double));
    double *MB = (double *)safe_malloc((size_t)max_n * max_n * sizeof(double));
    double *MC = (double *)safe_malloc((size_t)max_n * max_n * sizeof(double));

    for (int k = 0; k < P->n_cones; k++)
    {
        const ipm_cone_t *c = &P->cones[k];
        const double *ab = a + c->offset, *bb = b + c->offset;
        double *ob = out + c->offset;
        if (c->kind == IPM_CONE_PSD)
        {
            int n = c->n;
            ipm_svec_to_mat(n, ab, MA);
            ipm_svec_to_mat(n, bb, MB);
            double half = 0.5, zero = 0.0;
            /* MC = 0.5(AB + BA) */
            dgemm_("N", "N", &n, &n, &n, &half, MA, &n, MB, &n, &zero, MC, &n);
            double one = 1.0;
            dgemm_("N", "N", &n, &n, &n, &half, MB, &n, MA, &n, &one, MC, &n);
            ipm_mat_to_svec(n, MC, ob);
        }
        else
        {
            int n = c->n;
            double d = 0.0;
            for (int i = 0; i < n; i++)
                d += ab[i] * bb[i];
            ob[0] = d;
            for (int i = 1; i < n; i++)
                ob[i] = ab[0] * bb[i] + bb[0] * ab[i];
        }
    }
    free(MA);
    free(MB);
    free(MC);
}

/* ===================== inverse Jordan multiplication ====================== */

int ipm_jordan_product_inverse(const ipm_problem_t *P, const double *lambda, const double *rhs, double *out)
{
    int max_n = 1;
    for (int k = 0; k < P->n_cones; k++)
        if (P->cones[k].kind == IPM_CONE_PSD && P->cones[k].n > max_n)
            max_n = P->cones[k].n;

    size_t n2 = (size_t)max_n * (size_t)max_n;
    double *Q = (double *)safe_malloc(n2 * sizeof(double));
    double *B = (double *)safe_malloc(n2 * sizeof(double));
    double *T = (double *)safe_malloc(n2 * sizeof(double));
    double *eig = (double *)safe_malloc((size_t)max_n * sizeof(double));
    int lwork = 1 + 6 * max_n + 2 * max_n * max_n;
    int liwork = 3 + 5 * max_n;
    double *work = (double *)safe_malloc((size_t)lwork * sizeof(double));
    int *iwork = (int *)safe_malloc((size_t)liwork * sizeof(int));
    double *result = (double *)safe_malloc((size_t)(P->total_dim > 0 ? P->total_dim : 1) * sizeof(double));

    int rc = 0;
    for (int k = 0; k < P->n_cones && rc == 0; k++)
    {
        const ipm_cone_t *c = &P->cones[k];
        const double *lb = lambda + c->offset;
        const double *rb = rhs + c->offset;
        double *ob = result + c->offset;

        for (int i = 0; i < c->len; i++)
        {
            if (!isfinite(lb[i]) || !isfinite(rb[i]))
            {
                rc = (k + 1) * 100 + 1;
                break;
            }
        }
        if (rc != 0)
            break;

        if (c->kind == IPM_CONE_PSD)
        {
            int n = c->n;
            if (n == 1)
            {
                if (!(lb[0] > 0.0))
                {
                    rc = (k + 1) * 100 + 3;
                    break;
                }
                ob[0] = rb[0] / lb[0];
                if (!isfinite(ob[0]))
                    rc = (k + 1) * 100 + 4;
                continue;
            }

            /* lambda = Q diag(eig) Q'.  In this basis the Sylvester equation
             * (lambda Z + Z lambda)/2 = rhs decouples entrywise:
             *
             *     Z_ij = 2 (Q' rhs Q)_ij / (eig_i + eig_j).
             *
             * ipm_svec_to_mat()/ipm_mat_to_svec() preserve the sqrt(2)
             * normalization on off-diagonal coordinates. */
            ipm_svec_to_mat(n, lb, Q);
            ipm_svec_to_mat(n, rb, B);
            int info = 0;
            dsyevd_("V", "L", &n, Q, &n, eig, work, &lwork, iwork, &liwork, &info);
            if (info != 0)
            {
                rc = (k + 1) * 100 + 2;
                break;
            }
            for (int i = 0; i < n; i++)
            {
                if (!(eig[i] > 0.0) || !isfinite(eig[i]))
                {
                    rc = (k + 1) * 100 + 3;
                    break;
                }
            }
            if (rc != 0)
                break;

            double one = 1.0, zero = 0.0;
            dgemm_("T", "N", &n, &n, &n, &one, Q, &n, B, &n, &zero, T, &n);
            dgemm_("N", "N", &n, &n, &n, &one, T, &n, Q, &n, &zero, B, &n);
            for (int j = 0; j < n; j++)
            {
                for (int i = j; i < n; i++)
                {
                    double denom = eig[i] + eig[j];
                    double cij = i == j ? B[i + j * n] : 0.5 * (B[i + j * n] + B[j + i * n]);
                    double zij = 2.0 * cij / denom;
                    if (!(denom > 0.0) || !isfinite(denom) || !isfinite(zij))
                    {
                        rc = (k + 1) * 100 + 4;
                        break;
                    }
                    B[i + j * n] = zij;
                    B[j + i * n] = zij;
                }
                if (rc != 0)
                    break;
            }
            if (rc != 0)
                break;
            dgemm_("N", "N", &n, &n, &n, &one, Q, &n, B, &n, &zero, T, &n);
            dgemm_("N", "T", &n, &n, &n, &one, T, &n, Q, &n, &zero, B, &n);
            for (int j = 0; j < n; j++)
            {
                for (int i = j; i < n; i++)
                {
                    double zij = i == j ? B[i + j * n] : 0.5 * (B[i + j * n] + B[j + i * n]);
                    if (!isfinite(zij))
                    {
                        rc = (k + 1) * 100 + 4;
                        break;
                    }
                    B[i + j * n] = zij;
                    B[j + i * n] = zij;
                }
                if (rc != 0)
                    break;
            }
            if (rc == 0)
            {
                ipm_mat_to_svec(n, B, ob);
                /* Packing multiplies off-diagonals by sqrt(2), so a finite dense
                 * result can still overflow at the API boundary. */
                for (int i = 0; i < c->len; i++)
                {
                    if (!isfinite(ob[i]))
                    {
                        rc = (k + 1) * 100 + 4;
                        break;
                    }
                }
            }
        }
        else
        {
            /* For lambda=(a,u), rhs=(b,v), solve
             *   a*z0 + u'*z = b,  u*z0 + a*z = v. */
            int n = c->n;
            double lambda_scale = 0.0, rhs_scale = 0.0;
            for (int i = 0; i < n; i++)
            {
                lambda_scale = fmax(lambda_scale, fabs(lb[i]));
                rhs_scale = fmax(rhs_scale, fabs(rb[i]));
            }
            if (!(lambda_scale > 0.0) || !isfinite(lambda_scale) || !isfinite(rhs_scale))
            {
                rc = (k + 1) * 100 + 3;
                break;
            }
            double a = lb[0] / lambda_scale;
            double b = rhs_scale > 0.0 ? rb[0] / rhs_scale : 0.0;
            double u2 = 0.0, uv = 0.0;
            for (int i = 1; i < n; i++)
            {
                double ui = lb[i] / lambda_scale;
                double vi = rhs_scale > 0.0 ? rb[i] / rhs_scale : 0.0;
                u2 += ui * ui;
                uv += ui * vi;
            }
            double unorm = sqrt(u2);
            double det = (a - unorm) * (a + unorm);
            double numer = a * b - uv;
            if (!(a > unorm) || !(det > 0.0) || !isfinite(u2) || !isfinite(unorm) || !isfinite(uv) || !isfinite(det) ||
                !isfinite(numer))
            {
                rc = (k + 1) * 100 + 3;
                break;
            }
            double z0_scaled = numer / det;
            double z0 = scaled_ratio_product(z0_scaled, rhs_scale, lambda_scale);
            if (!isfinite(z0_scaled) || !isfinite(z0))
            {
                rc = (k + 1) * 100 + 4;
                break;
            }
            ob[0] = z0;
            for (int i = 1; i < n; i++)
            {
                double ui = lb[i] / lambda_scale;
                double vi = rhs_scale > 0.0 ? rb[i] / rhs_scale : 0.0;
                double zi_scaled = (vi - ui * z0_scaled) / a;
                ob[i] = scaled_ratio_product(zi_scaled, rhs_scale, lambda_scale);
                if (!isfinite(ob[i]))
                {
                    rc = (k + 1) * 100 + 4;
                    break;
                }
            }
        }
    }

    if (rc == 0)
        memcpy(out, result, (size_t)P->total_dim * sizeof(double));
    free(Q);
    free(B);
    free(T);
    free(eig);
    free(work);
    free(iwork);
    free(result);
    return rc;
}

/* ===================== cone inverse ====================== */

int ipm_cone_inverse(const ipm_problem_t *P, const double *v, double *out)
{
    /* allocate scratch for the largest PSD block */
    int max_n = 1;
    for (int k = 0; k < P->n_cones; k++)
        if (P->cones[k].kind == IPM_CONE_PSD && P->cones[k].n > max_n)
            max_n = P->cones[k].n;
    double *M = (double *)safe_malloc((size_t)max_n * max_n * sizeof(double));

    int rc = 0;
    for (int k = 0; k < P->n_cones && rc == 0; k++)
    {
        const ipm_cone_t *c = &P->cones[k];
        const double *vb = v + c->offset;
        double *ob = out + c->offset;
        if (c->kind == IPM_CONE_PSD)
        {
            int n = c->n, info;
            ipm_svec_to_mat(n, vb, M);
            dpotrf_("L", &n, M, &n, &info);
            if (info != 0)
            {
                rc = 1;
                break;
            }
            dpotri_("L", &n, M, &n, &info); /* M = inv, lower triangle */
            if (info != 0)
            {
                rc = 2;
                break;
            }
            /* mirror lower -> upper */
            for (int j = 0; j < n; j++)
                for (int i = j + 1; i < n; i++)
                    M[j + i * n] = M[i + j * n];
            ipm_mat_to_svec(n, M, ob);
        }
        else
        {
            int n = c->n;
            double jd = soc_jdet(n, vb);
            if (jd <= 0.0)
            {
                rc = 3;
                break;
            }
            ob[0] = vb[0] / jd;
            for (int i = 1; i < n; i++)
                ob[i] = -vb[i] / jd;
        }
    }
    free(M);
    return rc;
}

/* ===================== identity, degree ====================== */

void ipm_cone_identity(const ipm_problem_t *P, double *e)
{
    for (int t = 0; t < P->total_dim; t++)
        e[t] = 0.0;
    for (int k = 0; k < P->n_cones; k++)
    {
        const ipm_cone_t *c = &P->cones[k];
        if (c->kind == IPM_CONE_PSD)
        {
            for (int i = 0; i < c->n; i++)
                e[c->offset + ipm_svec_index(c->n, i, i)] = 1.0;
        }
        else
        {
            e[c->offset + 0] = 1.0;
        }
    }
}

double ipm_cone_degree(const ipm_problem_t *P)
{
    double deg = 0.0;
    for (int k = 0; k < P->n_cones; k++)
        deg += (P->cones[k].kind == IPM_CONE_PSD) ? P->cones[k].n : 2.0;
    return deg;
}

/* ===================== max step ====================== */

static double psd_max_step(int n,
                           const double *x_blk,
                           const double *dx_blk,
                           double *a,
                           double *b,
                           double *c,
                           double *evbuf,
                           double *work,
                           int lwork,
                           int *iwork,
                           int liwork)
{
    int info;
    double *X = a, *DX = b, *T = c;
    ipm_svec_to_mat(n, x_blk, X);
    ipm_svec_to_mat(n, dx_blk, DX);
    dpotrf_("L", &n, X, &n, &info);
    if (info != 0)
        return 0.0;
    for (int j = 0; j < n; j++)
        for (int i = 0; i < j; i++)
            X[i + j * n] = 0.0;
    dtrtri_("L", "N", &n, X, &n, &info); /* X = Lxi */
    if (info != 0)
        return 0.0;
    for (int j = 0; j < n; j++)
        for (int i = 0; i < j; i++)
            X[i + j * n] = 0.0;
    double one = 1.0, zero = 0.0;
    dgemm_("N", "N", &n, &n, &n, &one, X, &n, DX, &n, &zero, T, &n);
    dgemm_("N", "T", &n, &n, &n, &one, T, &n, X, &n, &zero, DX, &n);
    dsyevd_("N", "L", &n, DX, &n, evbuf, work, &lwork, iwork, &liwork, &info);
    if (info != 0)
        return 0.0;
    double mu = evbuf[0];
    if (mu >= 0.0)
        return 1e30;
    return -1.0 / mu;
}

static double soc_max_step(int n, const double *x, const double *dx)
{
    /* A common positive rescaling of x and dx must not change the step.
     * Normalize before forming the determinant polynomial; an absolute
     * coefficient cutoff misclassifies small, perfectly interior SOCs. */
    long double scale = 0.0L;
    for (int i = 0; i < n; i++)
    {
        if (!isfinite(x[i]) || !isfinite(dx[i]))
            return 0.0;
        scale = fmaxl(scale, fabsl((long double)x[i]));
        scale = fmaxl(scale, fabsl((long double)dx[i]));
    }
    if (!(scale > 0.0L))
        return 0.0;
    long double x0 = (long double)x[0] / scale;
    long double d0 = (long double)dx[0] / scale;
    long double a2 = d0 * d0;
    long double b = x0 * d0;
    long double c = x0 * x0;
    for (int i = 1; i < n; i++)
    {
        long double xi = (long double)x[i] / scale;
        long double di = (long double)dx[i] / scale;
        a2 -= di * di;
        b -= xi * di;
        c -= xi * xi;
    }
    b *= 2.0L;
    if (!(x0 > 0.0L) || !(c > 0.0L))
        return 0.0;

    long double amax = 1e30L;
    if (a2 == 0.0L)
    {
        if (b < 0.0L)
        {
            long double r = -c / b;
            if (r > 0.0L && r < amax)
                amax = r;
        }
    }
    else
    {
        long double disc = b * b - 4.0L * a2 * c;
        if (disc >= 0.0L)
        {
            /* q/a and c/q avoid subtracting nearly equal numbers for a root. */
            long double q = -0.5L * (b + copysignl(sqrtl(disc), b));
            if (q != 0.0L)
            {
                long double r1 = q / a2;
                long double r2 = c / q;
                if (r1 > 0.0L && r1 < amax)
                    amax = r1;
                if (r2 > 0.0L && r2 < amax)
                    amax = r2;
            }
        }
    }
    if (d0 < 0.0L)
    {
        long double r = -x0 / d0;
        if (r > 0.0L && r < amax)
            amax = r;
    }
    return (double)(amax * CHAINSDP_CPU_SOC_STEP_MARGIN);
}

static double max_step_range(const ipm_problem_t *P, const double *x, const double *dx, int max_n, int first, int stop)
{
    double *a = (double *)safe_malloc((size_t)max_n * max_n * sizeof(double));
    double *b = (double *)safe_malloc((size_t)max_n * max_n * sizeof(double));
    double *c = (double *)safe_malloc((size_t)max_n * max_n * sizeof(double));
    double *ev = (double *)safe_malloc((size_t)max_n * sizeof(double));
    int lwork = 1 + 6 * max_n + 2 * max_n * max_n;
    int liwork = 3 + 5 * max_n;
    double *work = (double *)safe_malloc((size_t)lwork * sizeof(double));
    int *iwork = (int *)safe_malloc((size_t)liwork * sizeof(int));

    double amin = 1e30;
    for (int k = first; k < stop; k++)
    {
        const ipm_cone_t *cc = &P->cones[k];
        double aa;
        if (cc->kind == IPM_CONE_PSD)
            aa = psd_max_step(cc->n, x + cc->offset, dx + cc->offset, a, b, c, ev, work, lwork, iwork, liwork);
        else
            aa = soc_max_step(cc->n, x + cc->offset, dx + cc->offset);
        if (aa < amin)
            amin = aa;
    }
    free(a);
    free(b);
    free(c);
    free(ev);
    free(work);
    free(iwork);
    return amin;
}

double ipm_max_step(const ipm_problem_t *P, const double *x, const double *dx)
{
    int max_n = 1;
    for (int k = 0; k < P->n_cones; k++)
        if (P->cones[k].kind == IPM_CONE_PSD && P->cones[k].n > max_n)
            max_n = P->cones[k].n;
#ifdef _OPENMP
    if (P->n_cones >= CHAINSDP_CPU_CONE_PARALLEL_MIN_CONES && max_n <= CHAINSDP_CPU_CONE_PARALLEL_MAX_ORDER &&
        omp_get_max_threads() > 1 && !omp_in_parallel())
    {
        double amin = 1e30;
        /* Each contiguous range owns its LAPACK scratch and reads only x/dx. */
#pragma omp parallel reduction(min : amin)
        {
            const int thread = omp_get_thread_num();
            const int count = omp_get_num_threads();
            const int first = (int)((long long)P->n_cones * thread / count);
            const int stop = (int)((long long)P->n_cones * (thread + 1) / count);
            amin = max_step_range(P, x, dx, max_n, first, stop);
        }
        return amin;
    }
#endif
    return max_step_range(P, x, dx, max_n, 0, P->n_cones);
}
