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

#include "ipm_types.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static int failures = 0;
static void scalar_equal(const char *label, int index, double actual, double expected)
{
    int equal = isnan(expected) ? isnan(actual)
        : isinf(expected)       ? isinf(actual) && signbit(actual) == signbit(expected)
                                : isfinite(actual) && fabs(actual - expected) <= 1e-13 * (1 + fabs(expected));
    if (!equal)
    {
        if (failures < 12)
            fprintf(stderr, "%s[%d]: actual=%.17g expected=%.17g\n", label, index, actual, expected);
        ++failures;
    }
}

int main(void)
{
    /* Literal dense oracle has two empty rows and one empty column. */
    const double dense[5][4] = {{2, 0, 0, -1}, {0, 0, 0, 0}, {0, 3, 0, 0}, {-4, 0, 0, 5}, {0, 0, 0, 0}};
    int rp[] = {0, 2, 2, 3, 5, 5}, ci[] = {0, 3, 1, 0, 3};
    double av[] = {2, -1, 3, -4, 5};
    int tp[] = {0, 2, 3, 3, 5}, ti[] = {0, 3, 2, 0, 3};
    double tv[] = {2, -4, 3, -1, 5};
    chainsdp_csr_matrix_t A = {rp, ci, av, 5, 4, 5};
    chainsdp_csr_matrix_t At = {tp, ti, tv, 4, 5, 5};
    ipm_problem_t problem;
    memset(&problem, 0, sizeof(problem));
    problem.m = 5;
    problem.total_dim = 4;
    problem.A = &A;
    problem.At = &At;
    const double x[] = {1.25, -2, .75, 3}, y[] = {2, -7, 1.5, -.25, 10};
    double ax[5] = {0}, aty[4] = {0};
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 4; ++j)
        {
            ax[i] += dense[i][j] * x[j];
            aty[j] += dense[i][j] * y[i];
        }
    const double alpha[] = {1, -.75, 0, 2.25};
    const double zero[] = {0.0, -0.0};
    const double poison[] = {NAN, INFINITY, -INFINITY};
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 2; ++b)
            for (int p = 0; p < 3; ++p)
            {
                double output[5], transpose[4];
                for (int i = 0; i < 5; ++i)
                    output[i] = poison[p];
                for (int j = 0; j < 4; ++j)
                    transpose[j] = poison[p];
                ipm_A_mul(&problem, alpha[a], x, zero[b], output);
                ipm_At_mul(&problem, alpha[a], y, zero[b], transpose);
                for (int i = 0; i < 5; ++i)
                    scalar_equal("beta0_A", i, output[i], alpha[a] * ax[i]);
                for (int j = 0; j < 4; ++j)
                    scalar_equal("beta0_At", j, transpose[j], alpha[a] * aty[j]);
            }
    /* A nonzero beta computes alpha*product + beta*y from the incoming y,
     * non-finite entries of y included. */
    const double beta[] = {.25, -2, 1};
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 3; ++b)
        {
            double output[] = {.5, -1, 2, -3, .25}, transpose[] = {1, -2, .5, .75};
            double old_y[5], old_x[4];
            memcpy(old_y, output, sizeof(output));
            memcpy(old_x, transpose, sizeof(transpose));
            ipm_A_mul(&problem, alpha[a], x, beta[b], output);
            ipm_At_mul(&problem, alpha[a], y, beta[b], transpose);
            for (int i = 0; i < 5; ++i)
                scalar_equal("general_A", i, output[i], alpha[a] * ax[i] + beta[b] * old_y[i]);
            for (int j = 0; j < 4; ++j)
                scalar_equal("general_At", j, transpose[j], alpha[a] * aty[j] + beta[b] * old_x[j]);
        }
    for (int p = 0; p < 3; ++p)
    {
        double output[5], transpose[4];
        for (int i = 0; i < 5; ++i)
            output[i] = poison[p];
        for (int j = 0; j < 4; ++j)
            transpose[j] = poison[p];
        ipm_A_mul(&problem, 1, x, -2, output);
        ipm_At_mul(&problem, 1, y, -2, transpose);
        for (int i = 0; i < 5; ++i)
            scalar_equal("nonzero_beta_poison_A", i, output[i], ax[i] - 2 * poison[p]);
        for (int j = 0; j < 4; ++j)
            scalar_equal("nonzero_beta_poison_At", j, transpose[j], aty[j] - 2 * poison[p]);
    }
    double output[5] = {NAN, NAN, NAN, NAN, NAN}, transpose[4] = {NAN, NAN, NAN, NAN};
    ipm_A_mul(&problem, 1, x, 0, output);
    ipm_At_mul(&problem, 1, y, 0, transpose);
    long double lhs = 0, rhs = 0;
    for (int i = 0; i < 5; ++i)
        lhs += (long double)output[i] * y[i];
    for (int j = 0; j < 4; ++j)
        rhs += (long double)x[j] * transpose[j];
    if (!isfinite(lhs) || !isfinite(rhs) || fabsl(lhs - rhs) > 1e-12L)
    {
        fprintf(stderr, "A/At adjoint identity failed\n");
        ++failures;
    }
    if (failures)
    {
        fprintf(stderr, "CPU IPM operator contract: %d failures\n", failures);
        return 1;
    }
    puts("CPU IPM A/At overwrite, general-beta, empty-row/column and adjoint contracts passed");
    return 0;
}
