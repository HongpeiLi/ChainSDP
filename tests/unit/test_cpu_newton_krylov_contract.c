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

/* FGMRES on the Newton equations of the CPU solver, against the dense linear system. */

#define CHAINSDP_TEST_NAME "CPU Newton FGMRES contract"
#include "test_require.h"

#include "blas_runtime.h"
#include "ipm_cpu_newton_krylov.h"
#include "ipm_internal.h"
#include "ipm_schur.h"
#include "parameters.h"

#include <chainsdp/problem.h>

#include <math.h>
#include <string.h>

enum
{
    ROWS = 4,
    DIM = 3 + 6 + 3, /* blocks of order 2 and 3, two free variables in a second-order cone */
    SIZE = 2 * DIM + ROWS + 2,
    DX = 0,
    DS = DIM,
    DY = 2 * DIM,
    DT = 2 * DIM + ROWS,
    DK = DT + 1
};

static ipm_problem_t *make_problem(void)
{
    int constraint[] = {0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3}, block[] = {0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1};
    int row[] = {0, 1, 0, 1, 1, 2, 1, 2, 2, 0, 0, 2}, col[] = {0, 1, 0, 0, 1, 1, 1, 2, 0, 0, 0, 1};
    double value[] = {1.0, 0.8, 0.5, 0.25, 0.9, 0.15, -0.3, 1.2, -0.1, 0.4, -0.6, 0.35};
    int free_row[] = {0, 1, 2, 3}, free_col[] = {0, 1, 0, 1};
    double free_value[] = {1.0, 1.1, -0.7, 0.6}, rhs[] = {1.0, 0.5, -0.25, 0.75};
    int orders[] = {2, 3};
    chainsdp_psd_constraint_t psd = {constraint, block, row, col, value};
    chainsdp_free_constraint_t free_part = {free_row, free_col, free_value};
    const chainsdp_model_t model = {.psd_constraints = &psd,
                                    .free_constraints = &free_part,
                                    .right_hand_side = rhs,
                                    .psd_block_orders = orders,
                                    .num_free = 2,
                                    .num_constraints = ROWS,
                                    .num_psd_blocks = 2,
                                    .psd_constraint_nnz = 12,
                                    .free_constraint_nnz = 4};
    chainsdp_problem_t *problem = chainsdp_problem_create(&model);
    require(problem != NULL, "a valid model");
    ipm_problem_t *P = build_ipm_problem(problem);
    chainsdp_problem_free(problem);
    require(P != NULL && P->m == ROWS && P->total_dim == DIM, "the problem of the solver");
    return P;
}

/* Gaussian elimination with row pivoting. */
static void dense_solve(const long double *matrix, const double *rhs, double *solution)
{
    static long double a[SIZE][SIZE + 1], z[SIZE];
    for (int i = 0; i < SIZE; ++i)
    {
        for (int j = 0; j < SIZE; ++j)
            a[i][j] = matrix[i * SIZE + j];
        a[i][SIZE] = rhs[i];
    }
    for (int k = 0; k < SIZE; ++k)
    {
        int pivot = k;
        for (int i = k + 1; i < SIZE; ++i)
            if (fabsl(a[i][k]) > fabsl(a[pivot][k]))
                pivot = i;
        require(fabsl(a[pivot][k]) > 1e-14L, "a regular linear system");
        for (int j = k; j <= SIZE; ++j)
        {
            const long double t = a[k][j];
            a[k][j] = a[pivot][j];
            a[pivot][j] = t;
        }
        for (int i = k + 1; i < SIZE; ++i)
        {
            const long double factor = a[i][k] / a[k][k];
            for (int j = k; j <= SIZE; ++j)
                a[i][j] -= factor * a[k][j];
        }
    }
    for (int i = SIZE - 1; i >= 0; --i)
    {
        long double v = a[i][SIZE];
        for (int j = i + 1; j < SIZE; ++j)
            v -= a[i][j] * z[j];
        z[i] = v / a[i][i];
        solution[i] = (double)z[i];
    }
}

typedef struct
{
    double other_point; /* the factor belongs to a point this far away */
    double shift;       /* the direction starts from the system with this shift of the Schur matrix, or from zero */
    double residual;    /* the size of the primal residual */
    double offset;      /* c has the part offset A'1, which cancels against A'dy and leaves rounding */
} krylov_case_t;

static void run_case(const krylov_case_t *test)
{
    const double tau = 1.3, kappa = 0.7, sigma = 0.3, mu = 0.5, rg = 0.4, rcT = -0.6, tolerance = 1e-11;
    ipm_problem_t *P = make_problem();
    double x[DIM], other[DIM], s[DIM], sinv[DIM], corr[DIM], rp[ROWS], rd[DIM], A[ROWS][DIM] = {{0}};
    ipm_cone_identity(P, x);
    memcpy(s, x, sizeof(s));
    for (int j = 0; j < DIM; ++j)
    {
        other[j] = (1.0 + test->other_point) * (x[j] + 0.1 * sin(5.0 * j + 2.0));
        x[j] += 0.15 * sin(3.0 * j + 1.0);
        s[j] += 0.15 * cos(2.0 * j + 1.0);
        corr[j] = 0.02 * sin(7.0 * j);
        rd[j] = 0.3 * cos(4.0 * j);
        P->c[j] = 0.2 * sin(j + 1.0);
    }
    for (int i = 0; i < ROWS; ++i)
    {
        rp[i] = test->residual * (0.4 * i - 0.5);
        for (int k = P->A->row_ptr[i]; k < P->A->row_ptr[i + 1]; ++k)
        {
            A[i][P->A->col_ind[k]] += P->A->val[k];
            P->c[P->A->col_ind[k]] += test->offset * P->A->val[k];
        }
    }
    ipm_scaling_t *sc = ipm_scaling_alloc(P), *factored = ipm_scaling_alloc(P);
    require(ipm_compute_scaling(P, x, s, sc) == 0 && ipm_cone_inverse(P, s, sinv) == 0, "the scaling of the point");
    require(ipm_compute_scaling(P, test->other_point > 0.0 ? other : x, s, factored) == 0, "the other scaling");
    ipm_schur_t *schur = schur_setup(P);
    require(schur != NULL && schur_factor(schur, P, factored) == 0, "the Schur factor");

    /* The rows (primal, dual, centering, objectives, tau) of the linear system, with W^2 by columns. */
    static long double K[SIZE * SIZE], shifted[SIZE * SIZE];
    double rhs[SIZE], exact[SIZE], start[SIZE] = {0.0};
    memset(K, 0, sizeof(K));
    for (int i = 0; i < ROWS; ++i)
    {
        for (int j = 0; j < DIM; ++j)
        {
            K[i * SIZE + DX + j] = A[i][j];
            K[(ROWS + j) * SIZE + DY + i] = A[i][j];
        }
        K[i * SIZE + DT] = -P->b[i];
        K[(SIZE - 2) * SIZE + DY + i] = -P->b[i];
        rhs[i] = rp[i];
    }
    for (int j = 0; j < DIM; ++j)
    {
        double unit[DIM] = {0.0}, column[DIM];
        unit[j] = 1.0;
        ipm_apply_WtW(P, sc, unit, column);
        for (int i = 0; i < DIM; ++i)
            K[(ROWS + DIM + i) * SIZE + DS + j] = column[i];
        K[(ROWS + j) * SIZE + DS + j] = 1.0;
        K[(ROWS + j) * SIZE + DT] = -P->c[j];
        K[(ROWS + DIM + j) * SIZE + DX + j] = 1.0;
        K[(SIZE - 2) * SIZE + DX + j] = P->c[j];
        rhs[ROWS + j] = rd[j];
        rhs[ROWS + DIM + j] = -x[j] + sigma * mu * sinv[j] - corr[j];
    }
    K[(SIZE - 2) * SIZE + DK] = 1.0;
    K[(SIZE - 1) * SIZE + DT] = kappa;
    K[(SIZE - 1) * SIZE + DK] = tau;
    rhs[SIZE - 2] = -rg;
    rhs[SIZE - 1] = rcT;
    dense_solve(K, rhs, exact);
    if (test->shift > 0.0)
    {
        memcpy(shifted, K, sizeof(K));
        for (int i = 0; i < ROWS; ++i)
            shifted[i * SIZE + DY + i] = test->shift;
        dense_solve(shifted, rhs, start);
    }

    /* The tau column of the factor, as in the solver. */
    double Wc[DIM], qv[ROWS], pv[ROWS], u2[ROWS], denominator = -kappa / tau;
    ipm_apply_WtW(P, sc, P->c, Wc);
    ipm_A_mul(P, 1.0, Wc, 0.0, qv);
    for (int i = 0; i < ROWS; ++i)
    {
        pv[i] = qv[i] - P->b[i];
        qv[i] += P->b[i];
    }
    schur_solve(schur, qv, u2);
    for (int i = 0; i < ROWS; ++i)
        denominator += pv[i] * u2[i];
    for (int j = 0; j < DIM; ++j)
        denominator -= P->c[j] * Wc[j];

    cpu_nk_workspace *w = cpu_nk_create(ROWS, DIM, CHAINSDP_CPU_KRYLOV_STEPS);
    require(w != NULL, "the workspace");
    double z[SIZE], before[SIZE];
    memcpy(z, start, sizeof(z));
    const double budget = test->offset > 0.0 ? 1e-3 * test->residual : tolerance;
#define REFINE(factor)                                                                                                 \
    cpu_nk_refine(w,                                                                                                   \
                  P,                                                                                                   \
                  sc,                                                                                                  \
                  factor,                                                                                              \
                  pv,                                                                                                  \
                  u2,                                                                                                  \
                  denominator,                                                                                         \
                  tau,                                                                                                 \
                  kappa,                                                                                               \
                  rp,                                                                                                  \
                  rd,                                                                                                  \
                  x,                                                                                                   \
                  sinv,                                                                                                \
                  corr,                                                                                                \
                  sigma,                                                                                               \
                  mu,                                                                                                  \
                  rg,                                                                                                  \
                  rcT,                                                                                                 \
                  tolerance,                                                                                           \
                  budget,                                                                                              \
                  tolerance,                                                                                           \
                  z + DX,                                                                                              \
                  z + DS,                                                                                              \
                  z + DY,                                                                                              \
                  z + DT,                                                                                              \
                  z + DK)
    /* A solve that fails leaves the direction as it is. */
    REFINE(NULL);
    require(w->taken == 0 && memcmp(z, start, sizeof(z)) == 0, "a failed solve changed the direction");

    REFINE(schur);
    const int steps = w->taken;
    double error = 0.0, size = 1.0, primal = 0.0, defect = 0.0;
    for (int i = 0; i < SIZE; ++i)
    {
        error = fmax(error, fabs(z[i] - exact[i]));
        size = fmax(size, fabs(exact[i]));
        long double residual = rhs[i];
        for (int j = 0; j < SIZE; ++j)
            residual -= K[i * SIZE + j] * z[j];
        defect = fmax(defect, (double)fabsl(residual));
        if (i < ROWS)
            primal = fmax(primal, (double)fabsl(residual));
    }
    printf("other point %g, shift %g, offset %g: %d steps, error %.1e of %.1e, residual %.1e, primal %.1e\n",
           test->other_point,
           test->shift,
           test->offset,
           steps,
           error,
           size,
           defect,
           primal);
    if (test->offset > 0.0)
        /* Rounding keeps an equation above the tolerance: the steps are kept, and no more of them are tried. */
        require(primal <= budget && defect < 1e-9 && steps <= 3, "refinement down to rounding");
    else
    {
        require(defect < 1e-10 && error < 1e-9, "the solution of the linear system");
        require(steps <= (test->other_point > 0.0 ? ROWS + 1 : 2), "the number of steps");
        memcpy(before, z, sizeof(z));
        REFINE(schur);
        require(w->taken == 0 && memcmp(z, before, sizeof(z)) == 0, "an accurate direction was refined again");
    }
#undef REFINE
    cpu_nk_free(w);
    schur_free(schur);
    ipm_scaling_free(sc);
    ipm_scaling_free(factored);
    free_ipm_problem(P);
}

int main(void)
{
    const krylov_case_t cases[] = {{0.0, 0.0, 1.0, 0.0},    /* the factor of the point, from zero */
                                   {0.4, 0.0, 1.0, 0.0},    /* that of another point */
                                   {0.4, 0.3, 1.0, 0.0},    /* from an inexact direction */
                                   {0.0, 1e-8, 1e-6, 1e6}}; /* with rounding above the tolerance */
    chainsdp_blas_runtime_init();
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); ++k)
        run_case(&cases[k]);
    puts(CHAINSDP_TEST_NAME ": PASS");
    return 0;
}
