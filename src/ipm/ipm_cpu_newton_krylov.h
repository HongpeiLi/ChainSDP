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

/* Bounded right-preconditioned FGMRES on the original (unassembled) Newton
 * equations of the CPU solver, preconditioned by the Schur factorization. It
 * changes only the Newton direction it refines. */
#include "ipm_internal.h"
#include "ipm_schur.h"
#include "ipm_types.h"
#include "parameters.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(CHAINSDP_CPU_KRYLOV_STEPS <= CHAINSDP_CPU_KRYLOV_MAX_STEPS,
               "CPU FGMRES steps exceed the Hessenberg storage");

typedef struct
{
    int m, nd, n, steps;
    int taken; /* steps of the last cycle */
    double *v, *z, *rhs, *base, *best, *trial, *kv, *residual, *work, *unscaled;
    double *tmp_nd, *tmp_m, *schur_rhs, *schur_sol;
} cpu_nk_workspace;

/* Policy (parameters.h): up to CHAINSDP_CPU_KRYLOV_STEPS FGMRES steps, entered
 * only when the cheap residual estimate exceeds CHAINSDP_CPU_KRYLOV_FORCING
 * times the budget, with relative tolerance CHAINSDP_CPU_KRYLOV_TOL. */

static inline long double cpu_nk_dot(const double *a, const double *b, int n)
{
    long double value = 0.0L;
    for (int i = 0; i < n; ++i)
        value += (long double)a[i] * b[i];
    return value;
}

static inline double cpu_nk_norm(const double *a, int n)
{
    return (double)sqrtl(cpu_nk_dot(a, a, n));
}

static inline int cpu_nk_finite(const double *x, int n)
{
    for (int i = 0; i < n; ++i)
        if (!isfinite(x[i]))
            return 0;
    return 1;
}

static inline void cpu_nk_free(cpu_nk_workspace *w)
{
    if (!w)
        return;
    free(w->v);
    free(w->z);
    free(w->rhs);
    free(w->base);
    free(w->best);
    free(w->trial);
    free(w->kv);
    free(w->residual);
    free(w->work);
    free(w->unscaled);
    free(w->tmp_nd);
    free(w->tmp_m);
    free(w->schur_rhs);
    free(w->schur_sol);
    free(w);
}

static inline cpu_nk_workspace *cpu_nk_create(int m, int nd, int steps)
{
    if (steps <= 0 || m < 0 || nd <= 0 || nd > (INT_MAX - m - 2) / 2)
        return NULL;
    cpu_nk_workspace *w = calloc(1, sizeof(*w));
    if (!w)
        return NULL;
    w->m = m;
    w->nd = nd;
    w->n = m + 2 * nd + 2;
    w->steps = steps;
    const size_t n = (size_t)w->n;
    w->v = calloc((size_t)(steps + 1) * n, sizeof(double));
    w->z = calloc((size_t)steps * n, sizeof(double));
    w->rhs = malloc(n * sizeof(double));
    w->base = malloc(n * sizeof(double));
    w->best = malloc(n * sizeof(double));
    w->trial = malloc(n * sizeof(double));
    w->kv = malloc(n * sizeof(double));
    w->residual = malloc(n * sizeof(double));
    w->work = malloc(n * sizeof(double));
    w->unscaled = malloc(n * sizeof(double));
    w->tmp_nd = malloc((size_t)nd * sizeof(double));
    w->tmp_m = malloc((size_t)m * sizeof(double));
    w->schur_rhs = malloc((size_t)m * sizeof(double));
    w->schur_sol = malloc((size_t)m * sizeof(double));
    if (!w->v || !w->z || !w->rhs || !w->base || !w->best || !w->trial || !w->kv || !w->residual || !w->work ||
        !w->unscaled || !w->tmp_nd || !w->tmp_m || !w->schur_rhs || !w->schur_sol)
    {
        cpu_nk_free(w);
        return NULL;
    }
    return w;
}

/* Column order (dx,ds,dy,dt,dk), row order (primal,dual,center,gap,tau).
 * This is the original, unassembled operator at the current NT scaling. */
static inline int cpu_nk_apply(cpu_nk_workspace *w,
                               const ipm_problem_t *P,
                               const ipm_scaling_t *sc,
                               double tau,
                               double kappa,
                               const double *z,
                               double *out)
{
    const int nd = w->nd, m = w->m, n = w->n;
    const double *dx = z, *ds = z + nd, *dy = z + 2 * nd;
    const double dt = z[n - 2], dk = z[n - 1];
    ipm_A_mul(P, 1.0, dx, 0.0, out);
    for (int i = 0; i < m; ++i)
        out[i] -= P->b[i] * dt;
    ipm_At_mul(P, 1.0, dy, 0.0, out + m);
    for (int i = 0; i < nd; ++i)
        out[m + i] += ds[i] - P->c[i] * dt;
    ipm_apply_WtW(P, sc, ds, w->tmp_nd);
    for (int i = 0; i < nd; ++i)
        out[m + nd + i] = dx[i] + w->tmp_nd[i];
    out[n - 2] = (double)(cpu_nk_dot(P->c, dx, nd) - cpu_nk_dot(P->b, dy, m) + dk);
    out[n - 1] = (double)((long double)kappa * dt + (long double)tau * dk);
    return cpu_nk_finite(out, n);
}

/* Approximate inverse of the Newton operator from the Schur factor and the
 * current tau column; a right preconditioner only, never trusted on its own. */
static inline int cpu_nk_precondition(cpu_nk_workspace *w,
                                      const ipm_problem_t *P,
                                      const ipm_scaling_t *sc,
                                      ipm_schur_t *schur,
                                      const double *pv,
                                      const double *u2,
                                      double denom,
                                      double tau,
                                      double kappa,
                                      const double *r,
                                      double *z)
{
    const int nd = w->nd, m = w->m, n = w->n;
    const double *ep = r, *ed = r + m, *ec = r + m + nd;
    if (!(tau > 0.0) || !isfinite(tau) || isnan(denom) || denom == 0.0) /* infinite: tau stays */
        return 0;
    ipm_apply_WtW(P, sc, ed, w->tmp_nd);
    ipm_A_mul(P, 1.0, w->tmp_nd, 0.0, w->tmp_m);
    ipm_A_mul(P, 1.0, ec, 0.0, w->schur_rhs);
    for (int i = 0; i < m; ++i)
        w->schur_rhs[i] = ep[i] - w->schur_rhs[i] + w->tmp_m[i];
    if (schur_apply_preconditioner(schur, w->schur_rhs, w->schur_sol) != 0)
        return 0;
    const long double h = (long double)r[n - 2] - cpu_nk_dot(P->c, ec, nd) + cpu_nk_dot(P->c, w->tmp_nd, nd) -
        (long double)r[n - 1] / tau;
    const double dt = (double)((h - cpu_nk_dot(pv, w->schur_sol, m)) / denom);
    double *dx = z, *ds = z + nd, *dy = z + 2 * nd;
    for (int i = 0; i < m; ++i)
        dy[i] = w->schur_sol[i] + u2[i] * dt;
    ipm_At_mul(P, 1.0, dy, 0.0, ds);
    for (int i = 0; i < nd; ++i)
        ds[i] = ed[i] - ds[i] + P->c[i] * dt;
    ipm_apply_WtW(P, sc, ds, w->tmp_nd);
    for (int i = 0; i < nd; ++i)
        dx[i] = ec[i] - w->tmp_nd[i];
    z[n - 2] = dt;
    z[n - 1] = (double)(((long double)r[n - 1] - (long double)kappa * dt) / tau);
    return cpu_nk_finite(z, n);
}

static inline void cpu_nk_blocks(const cpu_nk_workspace *w, const double *r, double norm[5])
{
    norm[0] = cpu_nk_norm(r, w->m);
    norm[1] = cpu_nk_norm(r + w->m, w->nd);
    norm[2] = cpu_nk_norm(r + w->m + w->nd, w->nd);
    norm[3] = fabs(r[w->n - 2]);
    norm[4] = fabs(r[w->n - 1]);
}

static inline void cpu_nk_scale(const cpu_nk_workspace *w, double *r, const double scale[5], int inverse)
{
    const int starts[5] = {0, w->m, w->m + w->nd, w->n - 2, w->n - 1};
    const int ends[5] = {w->m, w->m + w->nd, w->n - 2, w->n - 1, w->n};
    for (int b = 0; b < 5; ++b)
        for (int i = starts[b]; i < ends[b]; ++i)
            r[i] = inverse ? r[i] * scale[b] : r[i] / scale[b];
}

static inline double cpu_nk_true_residual(cpu_nk_workspace *w,
                                          const ipm_problem_t *P,
                                          const ipm_scaling_t *sc,
                                          double tau,
                                          double kappa,
                                          const double *direction,
                                          const double scale[5],
                                          double error[5])
{
    if (!cpu_nk_apply(w, P, sc, tau, kappa, direction, w->kv))
        return INFINITY;
    for (int i = 0; i < w->n; ++i)
        w->residual[i] = w->rhs[i] - w->kv[i];
    cpu_nk_blocks(w, w->residual, error);
    double score = 0.0;
    for (int b = 0; b < 5; ++b)
    {
        if (!isfinite(error[b]))
            return INFINITY;
        score = fmax(score, error[b] / scale[b]);
    }
    return score;
}

/* One bounded FGMRES cycle with fixed block scales. A partial improvement is
 * kept; `certified` only records whether the tolerances were met. */
static inline void cpu_nk_refine(cpu_nk_workspace *w,
                                 const ipm_problem_t *P,
                                 const ipm_scaling_t *sc,
                                 ipm_schur_t *schur,
                                 const double *pv,
                                 const double *u2,
                                 double denom,
                                 double tau,
                                 double kappa,
                                 const double *rp,
                                 const double *rd,
                                 const double *x,
                                 const double *sinv,
                                 const double *corr,
                                 double sigma,
                                 double mu,
                                 double rg,
                                 double rcT,
                                 double eps_f,
                                 double physical_B1_override,
                                 double tol,
                                 double *dx,
                                 double *ds,
                                 double *dy,
                                 double *dtau,
                                 double *dkap)
{
    if (!w)
        return;
    w->taken = 0;
    const int n = w->n, m = w->m, nd = w->nd, steps = w->steps;
    memcpy(w->rhs, rp, (size_t)m * sizeof(double));
    memcpy(w->rhs + m, rd, (size_t)nd * sizeof(double));
    for (int i = 0; i < nd; ++i)
        w->rhs[m + nd + i] = -x[i] + sigma * mu * sinv[i] - corr[i];
    w->rhs[n - 2] = -rg;
    w->rhs[n - 1] = rcT;
    memcpy(w->base, dx, (size_t)nd * sizeof(double));
    memcpy(w->base + nd, ds, (size_t)nd * sizeof(double));
    memcpy(w->base + 2 * nd, dy, (size_t)m * sizeof(double));
    w->base[n - 2] = *dtau;
    w->base[n - 1] = *dkap;
    double scale[5], base_error[5] = {INFINITY, INFINITY, INFINITY, INFINITY, INFINITY};
    double best_error[5];
    cpu_nk_blocks(w, w->rhs, scale);
    for (int b = 0; b < 5; ++b)
        scale[b] += 1.0;
    /* A forcing gate may tighten the physical direction budget; a negative
     * override uses the CHAINSDP_CPU_KRYLOV_FORCING budget. */
    const double B1 = physical_B1_override >= 0.0 && isfinite(physical_B1_override)
        ? physical_B1_override
        : CHAINSDP_CPU_KRYLOV_FORCING * fmax(cpu_nk_norm(rp, m), eps_f * tau * P->norm_b);
    const double initial = cpu_nk_true_residual(w, P, sc, tau, kappa, w->base, scale, base_error);
    const int triggered = isfinite(initial) && isfinite(B1) && B1 >= 0.0 && (initial > tol || base_error[0] > B1);
    if (!triggered || !cpu_nk_finite(w->base, n))
        return;
    memcpy(w->best, w->base, (size_t)n * sizeof(double));
    memcpy(best_error, base_error, sizeof(best_error));
    double best_score = initial;
    int best_certified = initial <= tol && base_error[0] <= B1;
    cpu_nk_scale(w, w->residual, scale, 0);
    const double beta = cpu_nk_norm(w->residual, n);
    if (!(beta > 0.0) || !isfinite(beta))
        return;
    for (int i = 0; i < n; ++i)
        w->v[i] = w->residual[i] / beta;
    double H[(CHAINSDP_CPU_KRYLOV_MAX_STEPS + 1) * CHAINSDP_CPU_KRYLOV_MAX_STEPS] = {0};
    double cs[CHAINSDP_CPU_KRYLOV_MAX_STEPS] = {0}, sn[CHAINSDP_CPU_KRYLOV_MAX_STEPS] = {0};
    double g[CHAINSDP_CPU_KRYLOV_MAX_STEPS + 1] = {0}, y[CHAINSDP_CPU_KRYLOV_MAX_STEPS] = {0};
    g[0] = beta;
    int accepted = 0;
    for (int j = 0; j < steps; ++j)
    {
        memcpy(w->unscaled, w->v + (size_t)j * n, (size_t)n * sizeof(double));
        cpu_nk_scale(w, w->unscaled, scale, 1);
        double *zj = w->z + (size_t)j * n;
        if (!cpu_nk_precondition(w, P, sc, schur, pv, u2, denom, tau, kappa, w->unscaled, zj) ||
            !cpu_nk_apply(w, P, sc, tau, kappa, zj, w->work))
        {
            break;
        }
        cpu_nk_scale(w, w->work, scale, 0);
        const double before_norm = cpu_nk_norm(w->work, n);
        if (!isfinite(before_norm))
            break;
        for (int pass = 0; pass < 2; ++pass)
            for (int i = 0; i <= j; ++i)
            {
                const double *vi = w->v + (size_t)i * n;
                const double hij = (double)cpu_nk_dot(vi, w->work, n);
                H[i * CHAINSDP_CPU_KRYLOV_MAX_STEPS + j] += hij;
                for (int k = 0; k < n; ++k)
                    w->work[k] -= hij * vi[k];
            }
        const double hnext = cpu_nk_norm(w->work, n);
        if (!isfinite(hnext))
            break;
        H[(j + 1) * CHAINSDP_CPU_KRYLOV_MAX_STEPS + j] = hnext;
        const int breakdown = hnext <= CHAINSDP_CPU_KRYLOV_BREAKDOWN_EPS_MULTIPLE * DBL_EPSILON * before_norm;
        if (!breakdown)
            for (int k = 0; k < n; ++k)
                w->v[(size_t)(j + 1) * n + k] = w->work[k] / hnext;
        for (int i = 0; i < j; ++i)
        {
            const double a = H[i * CHAINSDP_CPU_KRYLOV_MAX_STEPS + j],
                         b = H[(i + 1) * CHAINSDP_CPU_KRYLOV_MAX_STEPS + j];
            H[i * CHAINSDP_CPU_KRYLOV_MAX_STEPS + j] = cs[i] * a + sn[i] * b;
            H[(i + 1) * CHAINSDP_CPU_KRYLOV_MAX_STEPS + j] = -sn[i] * a + cs[i] * b;
        }
        const double a = H[j * CHAINSDP_CPU_KRYLOV_MAX_STEPS + j], b = H[(j + 1) * CHAINSDP_CPU_KRYLOV_MAX_STEPS + j];
        const double radius = hypot(a, b);
        if (!(radius > 0.0) || !isfinite(radius))
            break;
        cs[j] = a / radius;
        sn[j] = b / radius;
        H[j * CHAINSDP_CPU_KRYLOV_MAX_STEPS + j] = radius;
        H[(j + 1) * CHAINSDP_CPU_KRYLOV_MAX_STEPS + j] = 0.0;
        const double gj = g[j];
        g[j] = cs[j] * gj;
        g[j + 1] = -sn[j] * gj;
        int triangular_ok = 1;
        for (int i = j; i >= 0; --i)
        {
            long double value = g[i];
            for (int k = i + 1; k <= j; ++k)
                value -= (long double)H[i * CHAINSDP_CPU_KRYLOV_MAX_STEPS + k] * y[k];
            const double diagonal = H[i * CHAINSDP_CPU_KRYLOV_MAX_STEPS + i];
            if (!isfinite(diagonal) || diagonal == 0.0)
            {
                triangular_ok = 0;
                break;
            }
            y[i] = (double)(value / diagonal);
            if (!isfinite(y[i]))
            {
                triangular_ok = 0;
                break;
            }
        }
        if (!triangular_ok)
            break;
        for (int k = 0; k < n; ++k)
        {
            long double value = w->base[k];
            for (int i = 0; i <= j; ++i)
                value += (long double)y[i] * w->z[(size_t)i * n + k];
            w->trial[k] = (double)value;
        }
        double error[5] = {INFINITY, INFINITY, INFINITY, INFINITY, INFINITY};
        const double score =
            cpu_nk_finite(w->trial, n) ? cpu_nk_true_residual(w, P, sc, tau, kappa, w->trial, scale, error) : INFINITY;
        w->taken = j + 1;
        /* A direction that is accurate enough is kept, or one with a smaller largest residual and no worse primal one.
         * A limit for each equation would refuse good directions where rounding keeps one of them above the tolerance. */
        const int certified = score <= tol && error[0] <= B1;
        if (certified || (score < best_score && error[0] <= fmax(best_error[0], B1)))
        {
            memcpy(w->best, w->trial, (size_t)n * sizeof(double));
            memcpy(best_error, error, sizeof(error));
            best_score = score;
            best_certified = certified;
            accepted++;
        }
        /* With rounding above the tolerance, further steps would add little but rounding to the direction. */
        double squares = 0.0;
        for (int block = 0; block < 5; ++block)
            squares += (error[block] / scale[block]) * (error[block] / scale[block]);
        const int rounded = score > tol && !(fabs(g[j + 1]) >= CHAINSDP_IPM_KRYLOV_ROUNDING * sqrt(squares));
        if (best_certified || breakdown || rounded)
            break;
    }
    if (accepted)
    {
        memcpy(dx, w->best, (size_t)nd * sizeof(double));
        memcpy(ds, w->best + nd, (size_t)nd * sizeof(double));
        memcpy(dy, w->best + 2 * nd, (size_t)m * sizeof(double));
        *dtau = w->best[n - 2];
        *dkap = w->best[n - 1];
    }
}
