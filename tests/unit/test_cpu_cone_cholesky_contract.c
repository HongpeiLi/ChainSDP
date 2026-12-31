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

/* CPU cone algebra (NT scaling identities, cone and Jordan inverses) and the
 * sparse Cholesky backend, checked against dense LAPACK. */

#include "ipm_chol.h"
#include "ipm_internal.h"
#include "blas_runtime.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check_cone_algebra(void)
{
    int fails = 0;
    srand(12345);

    /* isolated LAPACK sanity: chol of identity for several n */
    for (int n = 2; n <= 91; n += 29)
    {
        double *I = (double *)calloc((size_t)n * n, sizeof(double));
        for (int i = 0; i < n; i++)
            I[i + i * n] = 1.0;
        int info;
        dpotrf_("L", &n, I, &n, &info);
        printf("[selftest][chol] n=%d info=%d %s\n", n, info, info == 0 ? "OK" : "FAIL");
        if (info != 0)
            fails++;
        free(I);
    }

    /* PSD: random SPD X,S; check W^2 svec(S) = svec(X); cone_inverse. */
    {
        int n = 5, L = ipm_svec_len(n);
        double *Xm = (double *)malloc(n * n * sizeof(double));
        double *Sm = (double *)malloc(n * n * sizeof(double));
        double *R = (double *)malloc(n * n * sizeof(double));
        double one = 1.0, zero = 0.0;
        for (int i = 0; i < n * n; i++)
            R[i] = (double)rand() / RAND_MAX - 0.5;
        dgemm_("N", "T", &n, &n, &n, &one, R, &n, R, &n, &zero, Xm, &n);
        for (int i = 0; i < n; i++)
            Xm[i + i * n] += n;
        for (int i = 0; i < n * n; i++)
            R[i] = (double)rand() / RAND_MAX - 0.5;
        dgemm_("N", "T", &n, &n, &n, &one, R, &n, R, &n, &zero, Sm, &n);
        for (int i = 0; i < n; i++)
            Sm[i + i * n] += n;

        double *xsv = (double *)malloc(L * sizeof(double));
        double *ssv = (double *)malloc(L * sizeof(double));
        ipm_mat_to_svec(n, Xm, xsv);
        ipm_mat_to_svec(n, Sm, ssv);

        ipm_problem_t P;
        memset(&P, 0, sizeof(P));
        ipm_cone_t cone = {IPM_CONE_PSD, n, L, 0};
        P.n_cones = 1;
        P.cones = &cone;
        P.total_dim = L;
        ipm_scaling_t *sc = ipm_scaling_alloc(&P);
        int rc = ipm_compute_scaling(&P, xsv, ssv, sc);
        double *out = (double *)malloc(L * sizeof(double));
        double *out2 = (double *)malloc(L * sizeof(double));
        if (rc != 0)
        {
            printf("[selftest][PSD] scaling rc=%d FAIL\n", rc);
            fails++;
        }
        else
        {
            ipm_apply_WtW(&P, sc, ssv, out);
            double diff = 0.0;
            for (int i = 0; i < L; i++)
            {
                double d = out[i] - xsv[i];
                diff += d * d;
            }
            diff = sqrt(diff);
            printf("[selftest][PSD] ||W^2 svec(S) - svec(X)|| = %.3e %s\n", diff, diff < 1e-8 ? "OK" : "FAIL");
            if (diff >= 1e-8)
                fails++;
            /* S^2 = W^2 : S(S(s)) == x */
            ipm_apply_S(&P, sc, ssv, out);
            ipm_apply_S(&P, sc, out, out2);
            double d3 = 0.0;
            for (int i = 0; i < L; i++)
            {
                double dd = out2[i] - xsv[i];
                d3 += dd * dd;
            }
            d3 = sqrt(d3);
            printf("[selftest][PSD] ||S(S(s)) - x|| = %.3e %s\n", d3, d3 < 1e-8 ? "OK" : "FAIL");
            if (d3 >= 1e-8)
                fails++;
            /* Si S = I */
            for (int i = 0; i < L; i++)
                out[i] = (double)rand() / RAND_MAX;
            ipm_apply_S(&P, sc, out, out2);
            double *out3 = (double *)malloc(L * sizeof(double));
            ipm_apply_Si(&P, sc, out2, out3);
            double d4 = 0.0;
            for (int i = 0; i < L; i++)
            {
                double dd = out3[i] - out[i];
                d4 += dd * dd;
            }
            d4 = sqrt(d4);
            printf("[selftest][PSD] ||Si S v - v|| = %.3e %s\n", d4, d4 < 1e-9 ? "OK" : "FAIL");
            if (d4 >= 1e-9)
                fails++;
            free(out3);
        }
        free(out2);
        /* cone inverse: svec(mat(x)^-1) -> mat product = I */
        double *xinv = (double *)malloc(L * sizeof(double));
        if (ipm_cone_inverse(&P, xsv, xinv) == 0)
        {
            double *Mi = (double *)malloc(n * n * sizeof(double));
            double *Prod = (double *)malloc(n * n * sizeof(double));
            ipm_svec_to_mat(n, xinv, Mi);
            dgemm_("N", "N", &n, &n, &n, &one, Xm, &n, Mi, &n, &zero, Prod, &n);
            double e2 = 0.0;
            for (int j = 0; j < n; j++)
                for (int i = 0; i < n; i++)
                {
                    double t = Prod[i + j * n] - (i == j ? 1.0 : 0.0);
                    e2 += t * t;
                }
            e2 = sqrt(e2);
            printf("[selftest][PSD] ||X X^{-1} - I|| = %.3e %s\n", e2, e2 < 1e-8 ? "OK" : "FAIL");
            if (e2 >= 1e-8)
                fails++;
            free(Mi);
            free(Prod);
        }
        else
        {
            printf("[selftest][PSD] cone_inverse FAIL\n");
            fails++;
        }

        /* L_lambda^{-1}: use dense, non-commuting SPD lambda/rhs so the test also
         * catches an accidental replacement by lambda^{-1} o rhs and any missing
         * sqrt(2) conversion on off-diagonal svec coordinates. */
        double *jout = (double *)malloc(L * sizeof(double));
        double *jcheck = (double *)malloc(L * sizeof(double));
        int jrc = ipm_jordan_product_inverse(&P, xsv, ssv, jout);
        double jerr = INFINITY;
        if (jrc == 0)
        {
            ipm_jordan_product(&P, xsv, jout, jcheck);
            double err2 = 0.0, rhs2 = 0.0;
            for (int i = 0; i < L; i++)
            {
                double d = jcheck[i] - ssv[i];
                err2 += d * d;
                rhs2 += ssv[i] * ssv[i];
            }
            jerr = sqrt(err2) / fmax(1.0, sqrt(rhs2));
        }
        printf("[selftest][PSD] ||lambda o L_lambda^-1(rhs) - rhs||/scale "
               "= %.3e %s\n",
               jerr,
               jrc == 0 && jerr < 1e-11 ? "OK" : "FAIL");
        if (jrc != 0 || jerr >= 1e-11)
            fails++;

        /* Invalid lambda and non-finite rhs must fail without committing output. */
        for (int i = 0; i < L; i++)
            jout[i] = 17.0;
        double saved_x00 = xsv[0];
        xsv[0] = -1.0;
        int bad_pd = ipm_jordan_product_inverse(&P, xsv, ssv, jout);
        xsv[0] = saved_x00;
        double saved_rhs0 = ssv[0];
        ssv[0] = NAN;
        int bad_finite = ipm_jordan_product_inverse(&P, xsv, ssv, jout);
        ssv[0] = saved_rhs0;
        double *overflow_lambda = (double *)calloc((size_t)L, sizeof(double));
        double *overflow_rhs = (double *)calloc((size_t)L, sizeof(double));
        for (int i = 0; i < n; i++)
            overflow_lambda[ipm_svec_index(n, i, i)] = 0.8;
        overflow_rhs[ipm_svec_index(n, 1, 0)] = 0.9 * DBL_MAX;
        int bad_packed = ipm_jordan_product_inverse(&P, overflow_lambda, overflow_rhs, jout);
        int unchanged = 1;
        for (int i = 0; i < L; i++)
            unchanged = unchanged && jout[i] == 17.0;
        printf("[selftest][PSD] Jordan inverse failure contract %s\n",
               bad_pd != 0 && bad_finite != 0 && bad_packed != 0 && unchanged ? "OK" : "FAIL");
        if (bad_pd == 0 || bad_finite == 0 || bad_packed == 0 || !unchanged)
            fails++;
        free(overflow_lambda);
        free(overflow_rhs);
        free(jout);
        free(jcheck);

        ipm_scaling_free(sc);
        free(Xm);
        free(Sm);
        free(R);
        free(xsv);
        free(ssv);
        free(out);
        free(xinv);
    }

    /* A 1x1 PSD block is the scalar specialization out=rhs/lambda. */
    {
        ipm_problem_t P;
        memset(&P, 0, sizeof(P));
        ipm_cone_t cone = {IPM_CONE_PSD, 1, 1, 0};
        P.n_cones = 1;
        P.cones = &cone;
        P.total_dim = 1;
        double lambda = 2.5, rhs = -3.75, out = 0.0, check = 0.0;
        int rc = ipm_jordan_product_inverse(&P, &lambda, &rhs, &out);
        ipm_jordan_product(&P, &lambda, &out, &check);
        int ok = rc == 0 && isfinite(out) && fabs(out + 1.5) < 1e-15 && fabs(check - rhs) < 1e-15;
        printf("[selftest][PSD-1x1] Jordan inverse %s\n", ok ? "OK" : "FAIL");
        if (!ok)
            fails++;
    }

    /* SOC: random feasible x,s; check W^2 s = x and cone_inverse Jordan id. */
    {
        int n = 6;
        ipm_problem_t P;
        memset(&P, 0, sizeof(P));
        ipm_cone_t cone = {IPM_CONE_SOC, n, n, 0};
        P.n_cones = 1;
        P.cones = &cone;
        P.total_dim = n;
        double *x = (double *)malloc(n * sizeof(double));
        double *s = (double *)malloc(n * sizeof(double));
        double nx = 0, ns = 0;
        for (int i = 1; i < n; i++)
        {
            x[i] = (double)rand() / RAND_MAX - 0.5;
            s[i] = (double)rand() / RAND_MAX - 0.5;
            nx += x[i] * x[i];
            ns += s[i] * s[i];
        }
        x[0] = sqrt(nx) + 1.0;
        s[0] = sqrt(ns) + 1.0;

        ipm_scaling_t *sc = ipm_scaling_alloc(&P);
        int rc = ipm_compute_scaling(&P, x, s, sc);
        double *out = (double *)malloc(n * sizeof(double));
        if (rc != 0)
        {
            printf("[selftest][SOC] scaling rc=%d FAIL\n", rc);
            fails++;
        }
        else
        {
            ipm_apply_WtW(&P, sc, s, out);
            double diff = 0.0;
            for (int i = 0; i < n; i++)
            {
                double d = out[i] - x[i];
                diff += d * d;
            }
            diff = sqrt(diff);
            printf("[selftest][SOC] ||W^2 s - x|| = %.3e %s\n", diff, diff < 1e-9 ? "OK" : "FAIL");
            if (diff >= 1e-9)
                fails++;
            /* S(S(s)) == x and Si S = I */
            double *o2 = (double *)malloc(n * sizeof(double));
            ipm_apply_S(&P, sc, s, out);
            ipm_apply_S(&P, sc, out, o2);
            double d3 = 0.0;
            for (int i = 0; i < n; i++)
            {
                double dd = o2[i] - x[i];
                d3 += dd * dd;
            }
            d3 = sqrt(d3);
            printf("[selftest][SOC] ||S(S(s)) - x|| = %.3e %s\n", d3, d3 < 1e-9 ? "OK" : "FAIL");
            if (d3 >= 1e-9)
                fails++;
            for (int i = 0; i < n; i++)
                out[i] = (double)rand() / RAND_MAX;
            ipm_apply_S(&P, sc, out, o2);
            double *o3 = (double *)malloc(n * sizeof(double));
            ipm_apply_Si(&P, sc, o2, o3);
            double d4 = 0.0;
            for (int i = 0; i < n; i++)
            {
                double dd = o3[i] - out[i];
                d4 += dd * dd;
            }
            d4 = sqrt(d4);
            printf("[selftest][SOC] ||Si S v - v|| = %.3e %s\n", d4, d4 < 1e-9 ? "OK" : "FAIL");
            if (d4 >= 1e-9)
                fails++;
            free(o2);
            free(o3);
        }
        double *sinv = (double *)malloc(n * sizeof(double));
        if (ipm_cone_inverse(&P, s, sinv) == 0)
        {
            /* Jordan product s o sinv = e: (s.sinv, s0 sinv_i + sinv0 s_i) */
            double p0 = 0.0;
            for (int i = 0; i < n; i++)
                p0 += s[i] * sinv[i];
            double err = (p0 - 1.0) * (p0 - 1.0);
            for (int i = 1; i < n; i++)
            {
                double pi = s[0] * sinv[i] + sinv[0] * s[i];
                err += pi * pi;
            }
            err = sqrt(err);
            printf("[selftest][SOC] ||s o s^{-1} - e|| = %.3e %s\n", err, err < 1e-12 ? "OK" : "FAIL");
            if (err >= 1e-12)
                fails++;
        }
        else
        {
            printf("[selftest][SOC] cone_inverse FAIL\n");
            fails++;
        }

        double *jout = (double *)malloc(n * sizeof(double));
        double *jcheck = (double *)malloc(n * sizeof(double));
        int jrc = ipm_jordan_product_inverse(&P, x, s, jout);
        double jerr = INFINITY;
        if (jrc == 0)
        {
            ipm_jordan_product(&P, x, jout, jcheck);
            double err2 = 0.0, rhs2 = 0.0;
            for (int i = 0; i < n; i++)
            {
                double d = jcheck[i] - s[i];
                err2 += d * d;
                rhs2 += s[i] * s[i];
            }
            jerr = sqrt(err2) / fmax(1.0, sqrt(rhs2));
        }
        printf("[selftest][SOC] ||lambda o L_lambda^-1(rhs) - rhs||/scale "
               "= %.3e %s\n",
               jerr,
               jrc == 0 && jerr < 1e-12 ? "OK" : "FAIL");
        if (jrc != 0 || jerr >= 1e-12)
            fails++;

        double *bad_lambda = (double *)calloc((size_t)n, sizeof(double));
        bad_lambda[0] = 1.0;
        bad_lambda[1] = 1.0; /* exactly on the SOC boundary */
        int bad_interior = ipm_jordan_product_inverse(&P, bad_lambda, s, jout);
        double saved_s1 = s[1];
        s[1] = INFINITY;
        int bad_finite = ipm_jordan_product_inverse(&P, x, s, jout);
        s[1] = saved_s1;
        printf("[selftest][SOC] Jordan inverse failure contract %s\n",
               bad_interior != 0 && bad_finite != 0 ? "OK" : "FAIL");
        if (bad_interior == 0 || bad_finite == 0)
            fails++;
        free(bad_lambda);
        free(jout);
        free(jcheck);

        ipm_scaling_free(sc);
        free(x);
        free(s);
        free(out);
        free(sinv);
    }

    printf("[selftest] total failures: %d\n", fails);
    return fails;
}

static int check_sparse_cholesky(void)
{
    int fails = 0;
    srand(777);
    for (int trial = 0; trial < 3; trial++)
    {
        int n = 40 + trial * 30;
        /* random dense SPD M = R R' + n I, then take a sparse subset of entries to
         * define the pattern (but keep M SPD by construction). To get a genuine
         * sparse test, build a banded+random-sparse SPD. */
        double *M = (double *)calloc((size_t)n * n, sizeof(double));
        for (int i = 0; i < n; i++)
            M[i + i * n] = n + 1.0;
        /* add random symmetric off-diagonals (sparse ~ 15% density) */
        for (int j = 0; j < n; j++)
            for (int i = j + 1; i < n; i++)
                if ((double)rand() / RAND_MAX < 0.15)
                {
                    double v = ((double)rand() / RAND_MAX - 0.5) * 0.3;
                    M[i + j * n] = v;
                    M[j + i * n] = v;
                }
        /* upper-tri CSC of M's pattern (entries i<=j that are nonzero) */
        int *Up = (int *)calloc((size_t)n + 1, sizeof(int));
        for (int j = 0; j < n; j++)
            for (int i = 0; i <= j; i++)
                if (M[i + j * n] != 0.0)
                    Up[j + 1]++;
        for (int j = 0; j < n; j++)
            Up[j + 1] += Up[j];
        int nnz = Up[n];
        int *Ui = (int *)malloc((size_t)nnz * sizeof(int));
        double *Ux = (double *)malloc((size_t)nnz * sizeof(double));
        int *fp = (int *)malloc((size_t)n * sizeof(int));
        memcpy(fp, Up, (size_t)n * sizeof(int));
        for (int j = 0; j < n; j++)
            for (int i = 0; i <= j; i++)
                if (M[i + j * n] != 0.0)
                {
                    int d = fp[j]++;
                    Ui[d] = i;
                    Ux[d] = M[i + j * n];
                }
        free(fp);

        sparse_chol_t *S = schol_analyze(n, Up, Ui);
        int rc = schol_factor(S, Up, Ui, Ux);
        if (rc != 0)
        {
            printf("[schol] n=%d factor not PD rc=%d FAIL\n", n, rc);
            fails++;
        }
        else
        {
            /* random rhs; solve sparse and dense, compare */
            double *b = (double *)malloc((size_t)n * sizeof(double));
            double *xs = (double *)malloc((size_t)n * sizeof(double));
            for (int i = 0; i < n; i++)
                b[i] = (double)rand() / RAND_MAX;
            schol_solve(S, b, xs);
            /* dense solve */
            double *Md = (double *)malloc((size_t)n * n * sizeof(double));
            memcpy(Md, M, (size_t)n * n * sizeof(double));
            double *bd = (double *)malloc((size_t)n * sizeof(double));
            memcpy(bd, b, (size_t)n * sizeof(double));
            int info, one = 1;
            dposv_("L", &n, &one, Md, &n, bd, &n, &info);
            double err = 0.0, nrm = 0.0;
            for (int i = 0; i < n; i++)
            {
                double dd = xs[i] - bd[i];
                err += dd * dd;
                nrm += bd[i] * bd[i];
            }
            err = sqrt(err / (nrm + 1e-30));
            printf("[schol] n=%d nnzL=%lld rel-err vs dense = %.3e %s\n",
                   n,
                   schol_nnz(S),
                   err,
                   err < 1e-9 ? "OK" : "FAIL");
            if (err >= 1e-9)
                fails++;
            free(b);
            free(xs);
            free(Md);
            free(bd);
        }
        schol_free(S);
        free(M);
        free(Up);
        free(Ui);
        free(Ux);
    }
    printf("[schol] total failures: %d\n", fails);
    return fails;
}

int main(void)
{
    chainsdp_blas_runtime_init(); /* the checks call LAPACK and PARDISO directly */
    int fails = check_cone_algebra();
    fails += check_sparse_cholesky();
    return fails == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
