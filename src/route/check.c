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

#include "check.h"

#include "blas_runtime.h"
#include "ipm_internal.h"
#include "ipm_types.h"
#include "utils.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static double norm2(const double *v, long long n)
{
    double sum = 0.0;
    for (long long i = 0; i < n; ++i)
        sum += v[i] * v[i];
    return sqrt(sum);
}

static double dot(const double *u, const double *v, long long n)
{
    double sum = 0.0;
    for (long long i = 0; i < n; ++i)
        sum += u[i] * v[i];
    return sum;
}

/* A problem in the coordinates of a result: the PSD blocks in svec form, then the free variables. */
typedef struct
{
    long long psd;    /* length of the PSD blocks */
    long long length; /* ... and of the free variables after them */
    long long *place; /* [num_active_variables] coordinate of each column of the constraint matrix */
    double *weight;   /* [num_active_variables] what its coefficients are multiplied by */
    double *cost;     /* [length] the objective */
} coordinates_t;

static coordinates_t result_coordinates(const chainsdp_problem_t *problem)
{
    const int free_count = problem->num_free, free_offset = problem->free_offset;
    const chainsdp_sparse_vector_t *C = problem->objective;
    coordinates_t at = {0};
    for (int k = 0; k < problem->num_psd_blocks; ++k)
        at.psd += ipm_svec_len(problem->psd_block_orders[k]);
    at.length = at.psd + free_count;
    at.place = safe_malloc(((size_t)problem->num_active_variables + 1) * sizeof(long long));
    at.weight = safe_malloc(((size_t)problem->num_active_variables + 1) * sizeof(double));
    ipm_svec_places(problem, problem->column_map, free_offset, at.place, at.weight);
    for (int j = 0; j < free_count; ++j)
    {
        at.place[free_offset + j] = at.psd + j;
        at.weight[free_offset + j] = 1.0;
    }

    at.cost = safe_calloc((size_t)at.length + 1, sizeof(double));
    long long *place = safe_malloc(((size_t)C->len + 1) * sizeof(long long));
    double *weight = safe_malloc(((size_t)C->len + 1) * sizeof(double));
    ipm_svec_places(problem, C->pos, C->len, place, weight);
    for (int t = 0; t < C->len; ++t)
        at.cost[place[t]] += weight[t] * C->val[t];
    if (free_count)
        memcpy(at.cost + at.psd, problem->free_objective, (size_t)free_count * sizeof(double));
    free(place);
    free(weight);
    return at;
}

static void coordinates_free(coordinates_t *at)
{
    free(at->place);
    free(at->weight);
    free(at->cost);
}

/* slack = cost - A'y. */
static void dual_slack(const chainsdp_problem_t *problem, const coordinates_t *at, const double *y, double *slack)
{
    const chainsdp_csr_matrix_t *A = problem->constraint_matrix;
    memcpy(slack, at->cost, (size_t)at->length * sizeof(double));
    for (int i = 0; i < problem->num_constraints; ++i)
        for (int p = A->row_ptr[i]; p < A->row_ptr[i + 1]; ++p)
            slack[at->place[A->col_ind[p]]] -= A->val[p] * at->weight[A->col_ind[p]] * y[i];
}

void chainsdp_dual_slack(const chainsdp_problem_t *problem, const double *y, double *slack)
{
    coordinates_t at = result_coordinates(problem);
    double *whole = safe_malloc(((size_t)at.length + 1) * sizeof(double));
    dual_slack(problem, &at, y, whole);
    memcpy(slack, whole, (size_t)at.psd * sizeof(double));
    free(whole);
    coordinates_free(&at);
}

/* The squares of the negative eigenvalues of a block in svec form, summed; NAN when they cannot be found. matrix is
 * scratch of n * n, eigenvalue of n and work of 2n + 1 numbers. */
static double negative_part(int n, const double *svec, double *matrix, double *eigenvalue, double *work)
{
    if (n == 1)
        return svec[0] >= 0.0 ? 0.0 : svec[0] * svec[0];
    /* Most blocks are positive definite, and a Cholesky factorization shows it sooner. */
    int info = 0;
    ipm_svec_to_mat(n, svec, matrix);
    dpotrf_("L", &n, matrix, &n, &info);
    if (info == 0)
        return 0.0;
    const int lwork = 2 * n + 1, liwork = 1;
    int iwork[1];
    ipm_svec_to_mat(n, svec, matrix);
    dsyevd_("N", "L", &n, matrix, &n, eigenvalue, work, &lwork, iwork, &liwork, &info);
    if (info != 0)
        return NAN;
    double sum = 0.0;
    for (int i = 0; i < n; ++i)
        if (!(eigenvalue[i] >= 0.0))
            sum += eigenvalue[i] * eigenvalue[i];
    return sum;
}

/* The distance of the PSD blocks of a vector in svec coordinates from the cone, the 2-norm of their negative
 * eigenvalues; NAN when an eigenvalue problem fails. */
static double cone_distance(const chainsdp_problem_t *problem, const double *svec)
{
    const int blocks = problem->num_psd_blocks;
    long long *start = safe_malloc(((size_t)blocks + 1) * sizeof(long long));
    double *negative = safe_malloc(((size_t)blocks + 1) * sizeof(double)); /* squared, by block */
    int largest = 1;
    start[0] = 0;
    for (int k = 0; k < blocks; ++k)
    {
        const int n = problem->psd_block_orders[k];
        start[k + 1] = start[k] + ipm_svec_len(n);
        largest = n > largest ? n : largest;
    }
#pragma omp parallel
    {
        double *matrix = safe_malloc((size_t)largest * (size_t)largest * sizeof(double));
        double *eigenvalue = safe_malloc((size_t)largest * sizeof(double));
        double *work = safe_malloc((2 * (size_t)largest + 1) * sizeof(double));
#pragma omp for schedule(dynamic)
        for (int k = 0; k < blocks; ++k)
            negative[k] = negative_part(problem->psd_block_orders[k], svec + start[k], matrix, eigenvalue, work);
        free(matrix);
        free(eigenvalue);
        free(work);
    }
    double sum = 0.0;
    for (int k = 0; k < blocks; ++k)
        sum += negative[k];
    free(start);
    free(negative);
    return sqrt(sum);
}

int chainsdp_check_point(const chainsdp_problem_t *problem, chainsdp_result_t *result)
{
    chainsdp_blas_runtime_init(); /* before the first LAPACK call */
    const int m = problem->num_constraints;
    const chainsdp_csr_matrix_t *A = problem->constraint_matrix;
    const double *X = result->primal_solution, *S = result->slack_solution, *y = result->dual_solution;
    const double *b = problem->right_hand_side;
    const int free_count = problem->num_free;
    coordinates_t at = result_coordinates(problem);
    if (!X || !S || !y || (free_count && !result->free_solution) || result->num_constraints != m ||
        result->num_free != free_count || result->psd_length != at.psd)
    {
        coordinates_free(&at);
        return -1;
    }
    double *point = safe_malloc(((size_t)at.length + 1) * sizeof(double)); /* X, then x */
    memcpy(point, X, (size_t)at.psd * sizeof(double));
    if (free_count)
        memcpy(point + at.psd, result->free_solution, (size_t)free_count * sizeof(double));

    double square = 0.0;
    for (int i = 0; i < m; ++i)
    {
        double residual = -b[i];
        for (int p = A->row_ptr[i]; p < A->row_ptr[i + 1]; ++p)
            residual += A->val[p] * at.weight[A->col_ind[p]] * point[at.place[A->col_ind[p]]];
        square += residual * residual;
    }
    const double primal_residual = sqrt(square);
    const double primal_objective = dot(at.cost, point, at.length), dual_objective = dot(b, y, m);
    const double cost_norm = norm2(at.cost, at.length);
    free(point);

    /* The free variables have no slack: c - a'y itself is their dual residual. */
    double *dual = safe_malloc(((size_t)at.length + 1) * sizeof(double));
    dual_slack(problem, &at, y, dual);
    for (long long i = 0; i < at.psd; ++i)
        dual[i] -= S[i];
    const double dual_residual = norm2(dual, at.length);
    free(dual);

    const long long psd = at.psd;
    coordinates_free(&at);
    const double primal_distance = cone_distance(problem, X) / (1.0 + norm2(X, psd));
    const double dual_distance = cone_distance(problem, S) / (1.0 + norm2(S, psd));
    const double inner = dot(X, S, psd), gap = fabs(primal_objective - dual_objective);
    const double scale = 1.0 + fabs(primal_objective) + fabs(dual_objective);
    if (!isfinite(primal_residual) || !isfinite(dual_residual) || !isfinite(primal_distance) ||
        !isfinite(dual_distance) || !isfinite(gap) || !isfinite(scale) || !isfinite(inner))
        return -1;

    result->primal_objective_value = primal_objective;
    result->dual_objective_value = dual_objective;
    result->absolute_primal_residual = primal_residual;
    result->relative_primal_residual = primal_residual / (1.0 + norm2(b, m));
    result->absolute_dual_residual = dual_residual;
    result->relative_dual_residual = dual_residual / (1.0 + cost_norm);
    result->objective_gap = gap;
    result->relative_objective_gap = gap / scale;
    result->relative_primal_cone_distance = primal_distance;
    result->relative_dual_cone_distance = dual_distance;
    result->relative_complementarity = fabs(inner) / scale;
    return 0;
}

double chainsdp_worst_error(const chainsdp_result_t *result, const chainsdp_termination_t *tolerance)
{
    const double feasible = fmax(fmax(result->relative_primal_residual, result->relative_dual_residual),
                                 fmax(result->relative_primal_cone_distance, result->relative_dual_cone_distance));
    const double optimal = fmax(result->relative_objective_gap, result->relative_complementarity);
    return fmax(feasible / tolerance->eps_feasible_relative, optimal / tolerance->eps_optimal_relative);
}
