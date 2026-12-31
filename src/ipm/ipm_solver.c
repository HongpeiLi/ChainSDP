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

#include <chainsdp/solver.h>
#include "blas_runtime.h"
#include "ipm_cpu_newton_krylov.h"
#include "ipm_internal.h"
#include "ipm_schur.h"
#include "ipm_solve.h"
#include "ipm_types.h"
#include "utils.h"
#include "options.h"
#include "parameters.h"
#include "wall_clock.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double dot(const double *a, const double *b, int n)
{
    double s = 0.0;
    for (int i = 0; i < n; i++)
        s += a[i] * b[i];
    return s;
}
static double nrm2(const double *a, int n)
{
    return sqrt(dot(a, a, n));
}

/* Original Newton residual E1 of a direction (used by the original-Newton
 * refinement and the Krylov forcing gate). */
static double cpu_newton_e1(const ipm_problem_t *P, const double *dx, double dtau, const double *rp, double *work)
{
    ipm_A_mul(P, 1.0, dx, 0.0, work);
    long double norm2 = 0.0L;
    for (int i = 0; i < P->m; ++i)
    {
        const double v = work[i] - P->b[i] * dtau - rp[i];
        if (!isfinite(v))
            return INFINITY;
        norm2 += (long double)v * v;
    }
    return (double)sqrtl(norm2);
}

/* Recovers the corrector direction from u1 and u2 with the formulas of the
 * corrector solve in ipm_solve_cpu; sigma and corr are this iteration's, and the
 * direction removes the part `removed` of rd. */
static void cpu_newton_recover_corrector(const ipm_problem_t *P,
                                         const ipm_scaling_t *sc,
                                         const double *x,
                                         const double *rd,
                                         double removed,
                                         const double *sinv,
                                         const double *corr,
                                         double sigma,
                                         double mu,
                                         double rcT,
                                         double tau,
                                         double kappa,
                                         double r2,
                                         const double *pv,
                                         const double *u1,
                                         const double *u2,
                                         double denomT,
                                         double *dy,
                                         double *ds,
                                         double *dx,
                                         double *Atdy,
                                         double *Wds,
                                         double *dtau,
                                         double *dkap)
{
    const int m = P->m, nd = P->total_dim;
    *dtau = (r2 - dot(pv, u1, m)) / denomT;
    for (int i = 0; i < m; i++)
        dy[i] = u1[i] + *dtau * u2[i];
    ipm_At_mul(P, 1.0, dy, 0.0, Atdy);
    for (int i = 0; i < nd; i++)
        ds[i] = removed * rd[i] - Atdy[i] + P->c[i] * *dtau;
    ipm_apply_WtW(P, sc, ds, Wds);
    for (int i = 0; i < nd; i++)
        dx[i] = (-x[i] + sigma * mu * sinv[i] - corr[i]) - Wds[i];
    *dkap = rcT / tau - (kappa / tau) * *dtau;
}

static int cpu_newton_direction_finite(
    int m, int nd, const double *dx, const double *ds, const double *dy, double dtau, double dkap, double denomT)
{
    if (!isfinite(dtau) || !isfinite(dkap) || isnan(denomT) || denomT == 0.0)
        return 0;
    for (int i = 0; i < nd; ++i)
        if (!isfinite(dx[i]) || !isfinite(ds[i]))
            return 0;
    for (int i = 0; i < m; ++i)
        if (!isfinite(dy[i]))
            return 0;
    return 1;
}

/* The same fraction-to-boundary rule as the final step. */
static double cpu_centering_score(const ipm_problem_t *P,
                                  const double *x,
                                  const double *s,
                                  const double *dx,
                                  const double *ds,
                                  double tau,
                                  double kappa,
                                  double dtau,
                                  double dkap,
                                  double gam,
                                  double sigma)
{
    const double ap = ipm_max_step(P, x, dx);
    const double ad = ipm_max_step(P, s, ds);
    double alpha = fmin(ap, ad);
    if (dtau < 0.0)
        alpha = fmin(alpha, -tau / dtau);
    if (dkap < 0.0)
        alpha = fmin(alpha, -kappa / dkap);
    return fmin(1.0, gam * alpha) * (1.0 - sigma);
}

chainsdp_result_t *
ipm_solve_cpu(const chainsdp_problem_t *prob, const chainsdp_parameters_t *params, const ipm_request_t *request)
{
    const double t_solve_entry = chainsdp_wall_seconds();
    chainsdp_blas_runtime_init();
    if (!prob)
        return NULL;
    chainsdp_parameters_t resolved_params;
    if (resolve_ipm_parameters(params, &resolved_params) != 0)
    {
        fprintf(stderr, "[cpu] error: invalid or incompatible parameters\n");
        return NULL;
    }
    params = &resolved_params;
    if (params->schur_solver != CHAINSDP_SCHUR_AUTO && params->schur_solver != CHAINSDP_SCHUR_DIRECT)
    {
        fprintf(stderr, "[cpu] error: the STAGE Schur solver needs the GPU\n");
        return NULL;
    }
    const int previous_log_verbosity = chainsdp_log_set_thread_verbosity(params->verbose);
    ipm_problem_t *P = build_ipm_problem(prob);
    if (!P)
    {
        fprintf(stderr, "[cpu] error: could not set up the problem\n");
        chainsdp_log_restore_thread_verbosity(previous_log_verbosity);
        return NULL;
    }
    int m = P->m, nd = P->total_dim;

    ipm_scaling_t *sc = ipm_scaling_alloc(P);
    double deg = ipm_cone_degree(P);

    /* Sparse Schur complement H = A W^2 A' (ordered sparse Cholesky) plus a
     * Sherman-Morrison update for the SOC rank-one term. */
    ipm_schur_t *schur = schur_setup(P);
    if (!schur)
    {
        ipm_scaling_free(sc);
        free_ipm_problem(P);
        chainsdp_log_restore_thread_verbosity(previous_log_verbosity);
        return NULL;
    }
    if (LOG_V(2))
        print_kv_int("Schur fill nnz(L)", schur_fill(schur));

    /* Homogeneous self-dual (HSD) embedding: x, s in the cone (nd), y (m) and
     * scalars tau, kappa > 0, with the residuals
     *   rp = b tau - A x,   rd = c tau - A'y - s,   rg = kappa + c'x - b'y.
     * Each Newton direction (q = A W^2 c + b, p = A W^2 c - b) solves
     *   H u1 = r1, H u2 = q,   dtau = (r2 - p'u1) / (p'u2 + g),  g = -(c'W^2 c + kappa/tau),
     *   dy = u1 + dtau u2,  ds = rd - A'dy + c dtau,  dx = rc_x - W^2 ds,
     *   dkappa = rcT/tau - (kappa/tau) dtau. */
    double *x = (double *)safe_malloc((size_t)nd * sizeof(double));
    double *s = (double *)safe_malloc((size_t)nd * sizeof(double));
    double *y = (double *)safe_calloc((size_t)m, sizeof(double));
    double *dx = (double *)safe_malloc((size_t)nd * sizeof(double));
    double *ds = (double *)safe_malloc((size_t)nd * sizeof(double));
    double *dy = (double *)safe_malloc((size_t)m * sizeof(double));
    double *rp = (double *)safe_malloc((size_t)m * sizeof(double));
    double *rd = (double *)safe_malloc((size_t)nd * sizeof(double));
    double *sinv = (double *)safe_malloc((size_t)nd * sizeof(double));
    double *Wrd = (double *)safe_malloc((size_t)nd * sizeof(double));
    double *Wds = (double *)safe_malloc((size_t)nd * sizeof(double));
    double *Atdy = (double *)safe_malloc((size_t)nd * sizeof(double));
    double *Wc = (double *)safe_malloc((size_t)nd * sizeof(double));
    double *Awc = (double *)safe_malloc((size_t)m * sizeof(double));
    double *qv = (double *)safe_malloc((size_t)m * sizeof(double));
    double *pv = (double *)safe_malloc((size_t)m * sizeof(double));
    double *u1 = (double *)safe_malloc((size_t)m * sizeof(double));
    double *u2 = (double *)safe_malloc((size_t)m * sizeof(double));
    double *r1 = (double *)safe_malloc((size_t)m * sizeof(double));
    double *Asinv = (double *)safe_malloc((size_t)m * sizeof(double));
    double *AWrd = (double *)safe_malloc((size_t)m * sizeof(double));
    double *Acorr = (double *)safe_malloc((size_t)m * sizeof(double));
    double *scr1 = (double *)safe_malloc((size_t)nd * sizeof(double));
    double *scr2 = (double *)safe_malloc((size_t)nd * sizeof(double));
    double *scr3 = (double *)safe_malloc((size_t)nd * sizeof(double));
    double *corr = (double *)safe_malloc((size_t)nd * sizeof(double));
    double *dx_aff = (double *)safe_malloc((size_t)nd * sizeof(double));
    double *ds_aff = (double *)safe_malloc((size_t)nd * sizeof(double));
    /* best-iterate tracking for stall detection */
    double *x_best = (double *)safe_malloc((size_t)nd * sizeof(double));
    double *y_best = (double *)safe_malloc((size_t)m * sizeof(double));
    double *s_best = (double *)safe_malloc((size_t)nd * sizeof(double));
    double tau_best = 1.0, best_merit = 1e300;
    int stall = 0;

    /* start: x = e, s = dual_start e, y = 0, tau = 1 and kappa = dual_start, so that all products are equal */
    const double dual_start = request ? request->dual_start : 1.0;
    ipm_cone_identity(P, x);
    for (int i = 0; i < nd; i++)
        s[i] = dual_start * x[i];
    double tau = 1.0, kappa = dual_start;

    chainsdp_result_t *result = (chainsdp_result_t *)safe_calloc(1, sizeof(chainsdp_result_t));
    result->status = CHAINSDP_STATUS_ITERATION_LIMIT;

    int maxit = params->termination.iteration_limit;
    double eps_f = params->termination.eps_feasible_relative;
    double eps_o = params->termination.eps_optimal_relative;
    const double unit = request ? request->objective_scale : 1.0, offset = request ? request->objective_offset : 0.0;
    /* The accuracy the Newton steps need, in the units of the problem that is solved. */
    const double eps_newton = fmin(request ? request->newton_tolerance : INFINITY, fmin(eps_f, eps_o / unit));
    double gam = params->mehrotra_gamma;
    const int centering_enabled = chainsdp_option_bool(CHAINSDP_OPT_CPU_MULTI_CENTERING);
    double *centering_rhs = centering_enabled ? safe_malloc((size_t)m * sizeof(double)) : NULL;
    double *centering_sol = centering_enabled ? safe_malloc((size_t)m * sizeof(double)) : NULL;
    int centering_trials = 0, centering_changes = 0;
    int first_refused = -1; /* the first iteration whose point request->accept refused */
    double nu1 = deg + 1.0; /* HSD adds the (tau,kappa) pair */

    cpu_nk_workspace *krylov_work = cpu_nk_create(m, nd, CHAINSDP_CPU_KRYLOV_STEPS);
    /* Lazy full-Newton refinement: at most CHAINSDP_CPU_NEWTON_REFINE_STEPS
     * corrections per right-hand side. */
    double *newton_e1_work =
        CHAINSDP_CPU_NEWTON_REFINE_STEPS ? (double *)safe_malloc((size_t)m * sizeof(double)) : NULL;
    double *newton_u1_save =
        CHAINSDP_CPU_NEWTON_REFINE_STEPS ? (double *)safe_malloc((size_t)m * sizeof(double)) : NULL;
    double *newton_u2_save =
        CHAINSDP_CPU_NEWTON_REFINE_STEPS ? (double *)safe_malloc((size_t)m * sizeof(double)) : NULL;
    double *newton_dy_save =
        CHAINSDP_CPU_NEWTON_REFINE_STEPS ? (double *)safe_malloc((size_t)m * sizeof(double)) : NULL;
    double *newton_dx_save =
        CHAINSDP_CPU_NEWTON_REFINE_STEPS ? (double *)safe_malloc((size_t)nd * sizeof(double)) : NULL;
    double *newton_ds_save =
        CHAINSDP_CPU_NEWTON_REFINE_STEPS ? (double *)safe_malloc((size_t)nd * sizeof(double)) : NULL;

    if (LOG_V(2))
    {
        print_subtitle("IPM Iterations (HSD)");
        print_header();
    }

    double t_start = chainsdp_wall_seconds();
    double T_scale = 0, T_factor = 0, T_step = 0, T_solve = 0, T_iter = 0, _tp;
    int iter = 0;
    for (; iter <= maxit; iter++)
    {
        /* residuals */
        ipm_A_mul(P, 1.0, x, 0.0, rp);
        for (int i = 0; i < m; i++)
            rp[i] = P->b[i] * tau - rp[i]; /* rp = b tau - A x */
        ipm_At_mul(P, 1.0, y, 0.0, Atdy);
        for (int i = 0; i < nd; i++)
            rd[i] = P->c[i] * tau - Atdy[i] - s[i]; /* rd = c tau - A'y - s */
        double cx = dot(P->c, x, nd), by = dot(P->b, y, m);
        double rg = kappa + cx - by;

        double mu = (dot(x, s, nd) + tau * kappa) / nu1;
        double pobj = unit * cx / tau + offset, dobj = unit * by / tau + offset;
        double rpn = nrm2(rp, m) / (tau * P->norm_b);
        double rdn = nrm2(rd, nd) / (tau * P->norm_c);
        double gap = fabs(pobj - dobj) / (1.0 + fabs(pobj) + fabs(dobj));

        if (LOG_V(2))
        {
            double el = chainsdp_wall_seconds() - t_start;
            printf(
                "%4d  %7.1f  %+.6e %+.6e  %.2e %.2e %.2e %.2e  t=%.1e\n", iter, el, pobj, dobj, rpn, rdn, gap, mu, tau);
        }

        /* Stall detection on the merit, the largest of pres, dres and gap over their
         * tolerances: progress means that it drops. Once it plateaus (for example
         * pres stuck on a degenerate primal), the best iterate is returned. */
        double merit = fmax(fmax(rpn, rdn) / eps_f, gap / eps_o);
        stall = merit < best_merit * (1.0 - CHAINSDP_IPM_STALL_REL_DROP) ? 0 : stall + 1;
        if (merit < best_merit)
        {
            best_merit = merit;
            tau_best = tau;
            memcpy(x_best, x, (size_t)nd * sizeof(double));
            memcpy(y_best, y, (size_t)m * sizeof(double));
            memcpy(s_best, s, (size_t)nd * sizeof(double));
        }

        /* OPTIMAL below one, when the request agrees. */
        if (merit < 1.0)
        {
            int accepted = 1;
            if (request && request->accept)
            {
                chainsdp_result_t *point = (chainsdp_result_t *)safe_calloc(1, sizeof(chainsdp_result_t));
                ipm_set_point(point, prob, x, s, y, tau);
                point->iterations = iter;
                accepted = request->accept(request->context, point);
            }
            if (accepted)
            {
                result->status = CHAINSDP_STATUS_OPTIMAL;
                break;
            }
            if (first_refused < 0)
                first_refused = iter;
        }
        double time_limit = params->termination.time_sec_limit;
        if (time_limit > 0.0 && chainsdp_wall_seconds() - t_start >= time_limit)
        {
            result->status = CHAINSDP_STATUS_TIME_LIMIT;
            break;
        }
        if (iter == maxit)
            break;
        if (stall >= CHAINSDP_IPM_STALL_LIMIT ||
            (first_refused >= 0 && iter - first_refused >= CHAINSDP_IPM_REFUSED_STEPS))
        {
            result->status = CHAINSDP_STATUS_SLOW_PROGRESS;
            if (LOG_V(2))
                printf("[cpu] no more progress; returning the best iterate (%.2g times the tolerances)\n", best_merit);
            break;
        }

        /* When no step can be taken from here on (a cone or factor breakdown near the
         * boundary), the best iterate is returned with NUMERICAL_ERROR. */
        double _ti = chainsdp_wall_seconds();
        _tp = chainsdp_wall_seconds();
        int rc = ipm_compute_scaling(P, x, s, sc);
        if (rc != 0)
        {
            if (LOG_V(2))
                fprintf(stderr, "[cpu] warning: NT scaling failed (rc=%d) at iteration %d\n", rc, iter);
            result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
            break;
        }
        if (ipm_cone_inverse(P, s, sinv) != 0)
        {
            result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
            break;
        }
        T_scale += chainsdp_wall_seconds() - _tp;
        {
            _tp = chainsdp_wall_seconds();
            int finfo = schur_factor(schur, P, sc);
            T_factor += chainsdp_wall_seconds() - _tp;
            if (finfo != 0)
            {
                if (LOG_V(2))
                    fprintf(
                        stderr, "[cpu] warning: Schur factorization failed (info %d) at iteration %d\n", finfo, iter);
                result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
                break;
            }
        }

        /* tau-coupling vectors: Wc = W^2 c, Awc = A Wc, q = Awc+b, p = Awc-b */
        ipm_apply_WtW(P, sc, P->c, Wc);
        ipm_A_mul(P, 1.0, Wc, 0.0, Awc);
        double cWc = dot(P->c, Wc, nd);
        for (int i = 0; i < m; i++)
        {
            qv[i] = Awc[i] + P->b[i];
            pv[i] = Awc[i] - P->b[i];
        }
        _tp = chainsdp_wall_seconds();
        schur_solve(schur, qv, u2);
        T_solve += chainsdp_wall_seconds() - _tp;
        double p_u2 = dot(pv, u2, m);
        double gscal = -(cWc + kappa / tau);
        double denomT = p_u2 + gscal;
        /* Two large, nearly equal numbers: near the solution their difference is
         * below their rounding, and can come out as zero. The equation for tau then
         * says nothing, and tau stays: dtau = 0. */
        if (denomT == 0.0)
            denomT = INFINITY;

        /* common: Wrd = W^2 rd, AWrd = A Wrd, cWrd = c'Wrd */
        ipm_apply_WtW(P, sc, rd, Wrd);
        ipm_A_mul(P, 1.0, Wrd, 0.0, AWrd);
        double cWrd = dot(P->c, Wrd, nd);

        /* ---- affine predictor (sigma=0): rc_x=-x, rcT = -tau*kappa ---- */
        for (int i = 0; i < m; i++)
            r1[i] = P->b[i] * tau + AWrd[i]; /* rp - A(-x) + AWrd = b tau + AWrd */
        double r2 = -rg + cx + cWrd + kappa;
        _tp = chainsdp_wall_seconds();
        schur_solve(schur, r1, u1);
        T_solve += chainsdp_wall_seconds() - _tp;
        double dtau_aff = (r2 - dot(pv, u1, m)) / denomT;
        for (int i = 0; i < m; i++)
            dy[i] = u1[i] + dtau_aff * u2[i];
        ipm_At_mul(P, 1.0, dy, 0.0, Atdy);
        for (int i = 0; i < nd; i++)
            ds_aff[i] = rd[i] - Atdy[i] + P->c[i] * dtau_aff;
        ipm_apply_WtW(P, sc, ds_aff, Wds);
        for (int i = 0; i < nd; i++)
            dx_aff[i] = -x[i] - Wds[i];
        double dkap_aff = -kappa - (kappa / tau) * dtau_aff;

        /* affine step length over cone + (tau,kappa) */
        _tp = chainsdp_wall_seconds();
        double a_p = ipm_max_step(P, x, dx_aff);
        double a_d = ipm_max_step(P, s, ds_aff);
        T_step += chainsdp_wall_seconds() - _tp;
        double astep = a_p < a_d ? a_p : a_d;
        if (dtau_aff < 0)
            astep = fmin(astep, -tau / dtau_aff);
        if (dkap_aff < 0)
            astep = fmin(astep, -kappa / dkap_aff);
        if (astep > 1.0)
            astep = 1.0;
        double mu_aff = 0.0;
        for (int i = 0; i < nd; i++)
            mu_aff += (x[i] + astep * dx_aff[i]) * (s[i] + astep * ds_aff[i]);
        mu_aff += (tau + astep * dtau_aff) * (kappa + astep * dkap_aff);
        mu_aff /= nu1;
        double sigma = mu > 0 ? (mu_aff / mu) : 0.0;
        sigma = sigma * sigma * sigma;
        if (sigma > 1.0)
            sigma = 1.0;
        if (sigma < 0.0)
            sigma = 0.0;

        /* ---- Mehrotra 2nd-order cross term (x,s).
         * In NT coordinates p=Si(dx_aff), q=S(ds_aff), lambda=S(s), solve the
         * Jordan multiplication equation lambda o z = p o q and set corr=S(z).
         * The tempting lambda^{-1} o (p o q) is only equivalent for scalar cones. */
        for (int i = 0; i < nd; i++)
            corr[i] = 0.0;
        {
            ipm_apply_Si(P, sc, dx_aff, scr1);
            ipm_apply_S(P, sc, ds_aff, scr2);
            ipm_jordan_product(P, scr1, scr2, scr3);
            ipm_apply_S(P, sc, s, scr1);
            int jordan_info = ipm_jordan_product_inverse(P, scr1, scr3, scr2);
            if (jordan_info != 0)
            {
                if (LOG_V(2))
                    fprintf(stderr,
                            "[cpu] warning: corrector Jordan solve failed (rc=%d) at iteration %d\n",
                            jordan_info,
                            iter);
                result->status = CHAINSDP_STATUS_NUMERICAL_ERROR;
                break;
            }
            ipm_apply_S(P, sc, scr2, corr);
        }
        ipm_A_mul(P, 1.0, corr, 0.0, Acorr);
        double c_corr = dot(P->c, corr, nd);
        /* scalar (tau,kappa) corrector: rcT = sigma*mu - tau*kappa - dtau_aff*dkap_aff */
        double rcT = sigma * mu - tau * kappa - dtau_aff * dkap_aff;

        /* ---- corrector solve ----
         * The corrector removes the part 1 - sigma of the residuals, so that they
         * and mu fall at the same rate. Residuals that fall faster lead away from
         * the central path: without an interior there are no centered points with
         * such residuals, and the steps become tiny. With rc_x = -x + sigma*mu*sinv - corr,
         * r1 = (1-sigma) (rp + AWrd) - A rc_x
         *    = b tau - sigma (rp + mu A sinv) + A corr + (1-sigma) AWrd,
         * r2 = -(1-sigma) (rg - cWrd) - c'rc_x - rcT/tau. */
        ipm_A_mul(P, 1.0, sinv, 0.0, Asinv);
        double c_sinv = dot(P->c, sinv, nd);
        for (int i = 0; i < m; i++)
            r1[i] = P->b[i] * tau - sigma * (rp[i] + mu * Asinv[i]) + Acorr[i] + (1.0 - sigma) * AWrd[i];
        r2 = -(1.0 - sigma) * (rg - cWrd) + cx - sigma * mu * c_sinv + c_corr - rcT / tau;
        _tp = chainsdp_wall_seconds();
        schur_solve(schur, r1, u1);
        T_solve += chainsdp_wall_seconds() - _tp;
        double dtau = (r2 - dot(pv, u1, m)) / denomT;
        for (int i = 0; i < m; i++)
            dy[i] = u1[i] + dtau * u2[i];
        ipm_At_mul(P, 1.0, dy, 0.0, Atdy);
        for (int i = 0; i < nd; i++)
            ds[i] = (1.0 - sigma) * rd[i] - Atdy[i] + P->c[i] * dtau;
        ipm_apply_WtW(P, sc, ds, Wds);
        for (int i = 0; i < nd; i++)
            dx[i] = (-x[i] + sigma * mu * sinv[i] - corr[i]) - Wds[i];
        double dkap = rcT / tau - (kappa / tau) * dtau;

        if (centering_enabled && fmax(fmax(rpn, rdn), gap) <= CHAINSDP_CPU_CENTERING_MERIT_GATE && sigma > 0.0)
        {
            /* r1, r2 and the corrector are affine in sigma for this fixed factor. */
            for (int i = 0; i < m; ++i)
                centering_rhs[i] = -(rp[i] + mu * Asinv[i] + AWrd[i]);
            const double r2_slope = rg - cWrd - mu * (c_sinv + 1.0 / tau);
            _tp = chainsdp_wall_seconds();
            schur_solve(schur, centering_rhs, centering_sol);
            T_solve += chainsdp_wall_seconds() - _tp;

            _tp = chainsdp_wall_seconds();
            const double choices[] = {CHAINSDP_CPU_CENTERING_SHRINK * sigma,
                                      fmin(1.0, CHAINSDP_CPU_CENTERING_GROW * sigma)};
            double best_sigma = sigma;
            double best_score = cpu_centering_score(P, x, s, dx, ds, tau, kappa, dtau, dkap, gam, sigma);
            for (int choice = 0; choice < 2; ++choice)
            {
                const double candidate = choices[choice];
                const double delta = candidate - sigma;
                const double trial_rct = rcT + delta * mu;
                double trial_dtau, trial_dkap;
                if (delta == 0.0)
                    continue;
                /* AWrd and affine directions are dead after construction of r1/rcT. */
                for (int i = 0; i < m; ++i)
                    AWrd[i] = u1[i] + delta * centering_sol[i];
                cpu_newton_recover_corrector(P,
                                             sc,
                                             x,
                                             rd,
                                             1.0 - candidate,
                                             sinv,
                                             corr,
                                             candidate,
                                             mu,
                                             trial_rct,
                                             tau,
                                             kappa,
                                             r2 + delta * r2_slope,
                                             pv,
                                             AWrd,
                                             u2,
                                             denomT,
                                             Asinv,
                                             ds_aff,
                                             dx_aff,
                                             Atdy,
                                             Wds,
                                             &trial_dtau,
                                             &trial_dkap);
                ++centering_trials;
                if (!cpu_newton_direction_finite(m, nd, dx_aff, ds_aff, Asinv, trial_dtau, trial_dkap, denomT))
                    continue;
                const double score =
                    cpu_centering_score(P, x, s, dx_aff, ds_aff, tau, kappa, trial_dtau, trial_dkap, gam, candidate);
                if (isfinite(score) && score > best_score * CHAINSDP_CPU_CENTERING_MIN_GAIN)
                {
                    best_score = score;
                    best_sigma = candidate;
                }
            }
            if (best_sigma != sigma)
            {
                const double delta = best_sigma - sigma;
                for (int i = 0; i < m; ++i)
                {
                    r1[i] += delta * centering_rhs[i];
                    u1[i] += delta * centering_sol[i];
                }
                r2 += delta * r2_slope;
                rcT += delta * mu;
                sigma = best_sigma;
                cpu_newton_recover_corrector(P,
                                             sc,
                                             x,
                                             rd,
                                             1.0 - sigma,
                                             sinv,
                                             corr,
                                             sigma,
                                             mu,
                                             rcT,
                                             tau,
                                             kappa,
                                             r2,
                                             pv,
                                             u1,
                                             u2,
                                             denomT,
                                             dy,
                                             ds,
                                             dx,
                                             Atdy,
                                             Wds,
                                             &dtau,
                                             &dkap);
                ++centering_changes;
            }
            T_step += chainsdp_wall_seconds() - _tp;
        }

        /* From here on the residuals are the parts that the direction removes. */
        for (int i = 0; i < m; i++)
            rp[i] *= 1.0 - sigma;
        for (int i = 0; i < nd; i++)
            rd[i] *= 1.0 - sigma;
        rg *= 1.0 - sigma;

        double krylov_cached_e1 = NAN, krylov_cached_budget_scale = NAN;

        /* Inexact Newton trigger in the original constraint coordinates: early
         * directions may have an error up to CHAINSDP_CPU_NEWTON_REFINE_FORCING
         * times the current residual; near termination the requested primal
         * tolerance sets the absolute budget. */
        if (CHAINSDP_CPU_NEWTON_REFINE_STEPS > 0)
        {
            const double before_e1 = cpu_newton_e1(P, dx, dtau, rp, newton_e1_work);
            const double allowed_e1 = fmax(CHAINSDP_CPU_NEWTON_REFINE_FORCING * nrm2(rp, m),
                                           CHAINSDP_CPU_NEWTON_REFINE_FORCING * eps_newton * tau * P->norm_b);
            double best_e1 = before_e1;
            const int triggered = before_e1 > allowed_e1;
            if (triggered)
            {
                for (int stage = 0; stage < 2 && best_e1 > allowed_e1; ++stage)
                {
                    memcpy(newton_u1_save, u1, (size_t)m * sizeof(double));
                    memcpy(newton_u2_save, u2, (size_t)m * sizeof(double));
                    memcpy(newton_dy_save, dy, (size_t)m * sizeof(double));
                    memcpy(newton_dx_save, dx, (size_t)nd * sizeof(double));
                    memcpy(newton_ds_save, ds, (size_t)nd * sizeof(double));
                    const double saved_dtau = dtau, saved_dkap = dkap;
                    const double saved_denomT = denomT, saved_p_u2 = p_u2;
                    _tp = chainsdp_wall_seconds();
                    if (stage == 0)
                        schur_refine_original(schur, r1, u1, CHAINSDP_CPU_NEWTON_REFINE_STEPS);
                    else
                        schur_refine_original(schur, qv, u2, CHAINSDP_CPU_NEWTON_REFINE_STEPS);
                    T_solve += chainsdp_wall_seconds() - _tp;
                    p_u2 = dot(pv, u2, m);
                    denomT = p_u2 + gscal;
                    if (denomT == 0.0)
                        denomT = INFINITY;
                    cpu_newton_recover_corrector(P,
                                                 sc,
                                                 x,
                                                 rd,
                                                 1.0,
                                                 sinv,
                                                 corr,
                                                 sigma,
                                                 mu,
                                                 rcT,
                                                 tau,
                                                 kappa,
                                                 r2,
                                                 pv,
                                                 u1,
                                                 u2,
                                                 denomT,
                                                 dy,
                                                 ds,
                                                 dx,
                                                 Atdy,
                                                 Wds,
                                                 &dtau,
                                                 &dkap);
                    const double candidate_e1 = cpu_newton_e1(P, dx, dtau, rp, newton_e1_work);
                    const int accepted = isfinite(candidate_e1) && candidate_e1 < best_e1 &&
                        cpu_newton_direction_finite(m, nd, dx, ds, dy, dtau, dkap, denomT);
                    if (accepted)
                    {
                        best_e1 = candidate_e1;
                    }
                    else
                    {
                        memcpy(u1, newton_u1_save, (size_t)m * sizeof(double));
                        memcpy(u2, newton_u2_save, (size_t)m * sizeof(double));
                        memcpy(dy, newton_dy_save, (size_t)m * sizeof(double));
                        memcpy(dx, newton_dx_save, (size_t)nd * sizeof(double));
                        memcpy(ds, newton_ds_save, (size_t)nd * sizeof(double));
                        dtau = saved_dtau;
                        dkap = saved_dkap;
                        denomT = saved_denomT;
                        p_u2 = saved_p_u2;
                    }
                }
            }
            if (krylov_work)
            {
                /* best_e1 follows accepted directions and every rollback. */
                krylov_cached_e1 = best_e1;
                krylov_cached_budget_scale = allowed_e1 / CHAINSDP_CPU_NEWTON_REFINE_FORCING;
            }
        }

        /* FGMRES on the original Newton equations, after the Schur refinement
         * above. It changes only the direction. */
        if (krylov_work)
        {
            _tp = chainsdp_wall_seconds();
            int enter_krylov = 1;
            double krylov_physical_B1 = -1.0;
            const int reuses_refine_e1 = CHAINSDP_CPU_NEWTON_REFINE_STEPS > 0;
            if (!reuses_refine_e1)
            {
                krylov_cached_e1 = cpu_newton_e1(P, dx, dtau, rp, krylov_work->tmp_m);
                krylov_cached_budget_scale = fmax(nrm2(rp, m), eps_newton * tau * P->norm_b);
            }
            krylov_physical_B1 = CHAINSDP_CPU_KRYLOV_FORCING * krylov_cached_budget_scale;
            /* A nonfinite estimate fails the gate, so FGMRES runs; it leaves a
             * direction whose residual is not finite unchanged. */
            enter_krylov = !(isfinite(krylov_cached_e1) && isfinite(krylov_physical_B1) && krylov_physical_B1 >= 0.0 &&
                             krylov_cached_e1 <= krylov_physical_B1);
            if (enter_krylov)
                cpu_nk_refine(krylov_work,
                              P,
                              sc,
                              schur,
                              pv,
                              u2,
                              denomT,
                              tau,
                              kappa,
                              rp,
                              rd,
                              x,
                              sinv,
                              corr,
                              sigma,
                              mu,
                              rg,
                              rcT,
                              eps_newton,
                              krylov_physical_B1,
                              CHAINSDP_CPU_KRYLOV_TOL,
                              dx,
                              ds,
                              dy,
                              &dtau,
                              &dkap);
            T_solve += chainsdp_wall_seconds() - _tp;
        }

        /* optional Newton-residual self-check (E1-E5) */
        if (LOG_V(3))
        {
            double e1 = 0, e2 = 0, e3, e4 = 0, e5;
            ipm_A_mul(P, 1.0, dx, 0.0, Asinv); /* reuse Asinv = A dx */
            for (int i = 0; i < m; i++)
            {
                double v = Asinv[i] - P->b[i] * dtau - rp[i];
                e1 += v * v;
            }
            ipm_At_mul(P, 1.0, dy, 0.0, Atdy);
            for (int i = 0; i < nd; i++)
            {
                double v = Atdy[i] + ds[i] - P->c[i] * dtau - rd[i];
                e2 += v * v;
            }
            e3 = dot(P->c, dx, nd) - dot(P->b, dy, m) + dkap + rg;
            ipm_apply_WtW(P, sc, ds, Wds);
            for (int i = 0; i < nd; i++)
            {
                double rcx = -x[i] + sigma * mu * sinv[i] - corr[i];
                double v = dx[i] + Wds[i] - rcx;
                e4 += v * v;
            }
            e5 = kappa * dtau + tau * dkap - rcT;
            fprintf(stderr,
                    "[cpu] Newton residuals |E1|=%.1e |E2|=%.1e |E3|=%.1e |E4|=%.1e |E5|=%.1e\n",
                    sqrt(e1),
                    sqrt(e2),
                    fabs(e3),
                    sqrt(e4),
                    fabs(e5));
        }

        /* single HSD step length with safety gamma */
        _tp = chainsdp_wall_seconds();
        a_p = ipm_max_step(P, x, dx);
        a_d = ipm_max_step(P, s, ds);
        T_step += chainsdp_wall_seconds() - _tp;
        double alpha = a_p < a_d ? a_p : a_d;
        if (dtau < 0)
            alpha = fmin(alpha, -tau / dtau);
        if (dkap < 0)
            alpha = fmin(alpha, -kappa / dkap);
        alpha *= gam;
        if (alpha > 1.0)
            alpha = 1.0;

        for (int i = 0; i < nd; i++)
        {
            x[i] += alpha * dx[i];
            s[i] += alpha * ds[i];
        }
        for (int i = 0; i < m; i++)
            y[i] += alpha * dy[i];
        tau += alpha * dtau;
        kappa += alpha * dkap;
        T_iter += chainsdp_wall_seconds() - _ti;
    }

    if (LOG_V(1))
    {
        double T_other = T_iter - T_scale - T_factor - T_step - T_solve;
        fprintf(stderr,
                "[profile] total=%.1fs  scale=%.1f  factor=%.1f (assemble=%.1f "
                "cholmod=%.1f nfac=%d)  maxstep=%.1f  solve=%.1f  cone/other=%.1f\n",
                T_iter,
                T_scale,
                T_factor,
                g_schur_t_assemble,
                g_schur_t_chol,
                g_schur_nfac,
                T_step,
                T_solve,
                T_other);
    }

    /* ---- the best iterate seen, over tau, and its measures ---- */
    if (best_merit < 1e300)
    {
        memcpy(x, x_best, (size_t)nd * sizeof(double));
        memcpy(s, s_best, (size_t)nd * sizeof(double));
        memcpy(y, y_best, (size_t)m * sizeof(double));
        tau = tau_best;
    }
    for (int i = 0; i < nd; i++)
    {
        x[i] /= tau;
        s[i] /= tau;
    }
    for (int i = 0; i < m; i++)
        y[i] /= tau;
    ipm_set_point(result, prob, x, s, y, 1.0);
    result->iterations = iter;
    result->primal_objective_value = unit * dot(P->c, x, nd) + offset;
    result->dual_objective_value = unit * dot(P->b, y, m) + offset;
    ipm_A_mul(P, 1.0, x, 0.0, rp);
    for (int i = 0; i < m; i++)
        rp[i] = P->b[i] - rp[i];
    ipm_At_mul(P, 1.0, y, 0.0, Atdy);
    for (int i = 0; i < nd; i++)
        rd[i] = P->c[i] - Atdy[i] - s[i];
    result->absolute_primal_residual = nrm2(rp, m);
    result->relative_primal_residual = result->absolute_primal_residual / P->norm_b;
    result->absolute_dual_residual = nrm2(rd, nd);
    result->relative_dual_residual = result->absolute_dual_residual / P->norm_c;
    double pobjf = result->primal_objective_value;
    double dobjf = result->dual_objective_value;
    result->objective_gap = fabs(pobjf - dobjf);
    result->relative_objective_gap = result->objective_gap / (1.0 + fabs(pobjf) + fabs(dobjf));

    free(x);
    free(s);
    free(y);
    free(dx);
    free(ds);
    free(dy);
    free(rp);
    free(rd);
    free(sinv);
    free(Wrd);
    free(Wds);
    free(Atdy);
    free(Wc);
    free(Awc);
    free(qv);
    free(pv);
    free(u1);
    free(u2);
    free(r1);
    free(Asinv);
    free(AWrd);
    free(Acorr);
    free(scr1);
    free(scr2);
    free(scr3);
    free(corr);
    free(dx_aff);
    free(ds_aff);
    free(x_best);
    free(y_best);
    free(s_best);
    free(newton_e1_work);
    free(newton_u1_save);
    free(newton_u2_save);
    free(newton_dy_save);
    free(newton_dx_save);
    free(newton_ds_save);
    if (centering_enabled && LOG_V(3))
        fprintf(stderr, "[cpu] centering: %d trials, %d changes\n", centering_trials, centering_changes);
    free(centering_rhs);
    free(centering_sol);
    cpu_nk_free(krylov_work);
    schur_free(schur);
    ipm_scaling_free(sc);
    free_ipm_problem(P);
    chainsdp_log_restore_thread_verbosity(previous_log_verbosity);
    result->solve_seconds = chainsdp_wall_seconds() - t_solve_entry;
    return result;
}
