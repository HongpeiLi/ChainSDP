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
#include "utils.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static chainsdp_csr_matrix_t *csr_transpose(const chainsdp_csr_matrix_t *A)
{
    chainsdp_csr_matrix_t *T = (chainsdp_csr_matrix_t *)safe_malloc(sizeof(chainsdp_csr_matrix_t));
    T->num_rows = A->num_cols;
    T->num_cols = A->num_rows;
    int nnz = A->num_nonzeros;
    T->num_nonzeros = nnz;
    T->row_ptr = (int *)safe_calloc((size_t)A->num_cols + 1, sizeof(int));
    T->col_ind = (int *)safe_malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    T->val = (double *)safe_malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));

    for (int p = 0; p < nnz; p++)
        T->row_ptr[A->col_ind[p] + 1]++;
    for (int j = 0; j < A->num_cols; j++)
        T->row_ptr[j + 1] += T->row_ptr[j];

    int *cursor = (int *)safe_malloc((size_t)A->num_cols * sizeof(int));
    memcpy(cursor, T->row_ptr, (size_t)A->num_cols * sizeof(int));
    for (int r = 0; r < A->num_rows; r++)
    {
        for (int p = A->row_ptr[r]; p < A->row_ptr[r + 1]; p++)
        {
            int c = A->col_ind[p];
            int dst = cursor[c]++;
            T->col_ind[dst] = r;
            T->val[dst] = A->val[p];
        }
    }
    free(cursor);
    return T;
}

void ipm_svec_places(const chainsdp_problem_t *prob, const long long *flat, int count, long long *place, double *weight)
{
    const double sqrt2 = 1.4142135623730950488;
    long long offset = 0;
    for (int t = 0, k = 0; t < count; t++)
    {
        while (flat[t] >= prob->psd_block_offsets[k + 1])
            offset += ipm_svec_len(prob->psd_block_orders[k++]);
        const int n = prob->psd_block_orders[k];
        const long long local = flat[t] - prob->psd_block_offsets[k];
        const int row = (int)(local % n), col = (int)(local / n);
        place[t] = offset + (row >= col ? ipm_svec_index(n, row, col) : ipm_svec_index(n, col, row));
        weight[t] = row == col ? 1.0 : row > col ? sqrt2 : 0.0;
    }
}

/* The constraint matrix in cone coordinates. The lower triangles in flattened order give increasing columns. */
static chainsdp_csr_matrix_t *cone_constraints(const chainsdp_problem_t *prob, int soc_offset, int total_dim)
{
    const chainsdp_csr_matrix_t *A0 = prob->constraint_matrix;
    const size_t columns = (size_t)prob->num_active_variables + 1, nnz0 = (size_t)A0->num_nonzeros + 1;
    long long *place = (long long *)safe_malloc(columns * sizeof(long long));
    double *weight = (double *)safe_malloc(columns * sizeof(double));
    ipm_svec_places(prob, prob->column_map, prob->free_offset, place, weight);
    for (int j = 0; j < prob->num_free; j++)
    {
        place[prob->free_offset + j] = (long long)soc_offset + 1 + j; /* past the head of the cone */
        weight[prob->free_offset + j] = 1.0;
    }

    chainsdp_csr_matrix_t *A = (chainsdp_csr_matrix_t *)safe_malloc(sizeof(chainsdp_csr_matrix_t));
    A->num_rows = A0->num_rows;
    A->num_cols = total_dim;
    A->row_ptr = (int *)safe_malloc(((size_t)A0->num_rows + 1) * sizeof(int));
    A->col_ind = (int *)safe_malloc(nnz0 * sizeof(int));
    A->val = (double *)safe_malloc(nnz0 * sizeof(double));
    int nnz = 0;
    A->row_ptr[0] = 0;
    for (int i = 0; i < A0->num_rows; i++)
    {
        for (int q = A0->row_ptr[i]; q < A0->row_ptr[i + 1]; q++)
        {
            const int j = A0->col_ind[q];
            if (weight[j] == 0.0)
                continue;
            A->col_ind[nnz] = (int)place[j];
            A->val[nnz++] = weight[j] * A0->val[q];
        }
        A->row_ptr[i + 1] = nnz;
    }
    A->num_nonzeros = nnz;
    free(place);
    free(weight);
    return A;
}

static double *cone_objective(const chainsdp_problem_t *prob, int soc_offset, int total_dim)
{
    double *c = (double *)safe_calloc((size_t)(total_dim > 0 ? total_dim : 1), sizeof(double));
    const chainsdp_sparse_vector_t *C = prob->objective;
    if (C && C->len > 0)
    {
        long long *place = (long long *)safe_malloc((size_t)C->len * sizeof(long long));
        double *weight = (double *)safe_malloc((size_t)C->len * sizeof(double));
        ipm_svec_places(prob, C->pos, C->len, place, weight);
        for (int t = 0; t < C->len; t++)
            c[place[t]] += weight[t] * C->val[t];
        free(place);
        free(weight);
    }
    if (prob->num_free > 0 && prob->free_objective)
        memcpy(c + soc_offset + 1, prob->free_objective, (size_t)prob->num_free * sizeof(double));
    return c;
}

ipm_problem_t *build_ipm_problem(const chainsdp_problem_t *prob)
{
    if (!prob || prob->num_constraints <= 0 || prob->num_psd_blocks < 0 || prob->num_free < 0 ||
        (prob->num_psd_blocks > 0 && !prob->psd_block_orders))
        return NULL;

    /* Cone offsets and sparse column indices below are all 32-bit. Validate the
     * aggregate svec/SOC dimension before allocating or narrowing a partial sum;
     * checking each original dense block independently is insufficient. */
    int64_t checked_total_dim = 0;
    for (int k = 0; k < prob->num_psd_blocks; k++)
    {
        int64_t n_k = prob->psd_block_orders[k];
        if (n_k <= 0 || n_k > INT_MAX || n_k > INT_MAX / n_k || n_k > (INT64_MAX - 1) / (n_k + 1))
            return NULL;
        int64_t len = n_k * (n_k + 1) / 2;
        if (len > INT_MAX || checked_total_dim > INT_MAX - len)
            return NULL;
        checked_total_dim += len;
    }
    int has_soc = (prob->num_free > 0) ? 1 : 0;
    if (has_soc)
    {
        int64_t soc_len = (int64_t)prob->num_free + 1;
        if (soc_len > INT_MAX || checked_total_dim > INT_MAX - soc_len)
            return NULL;
        checked_total_dim += soc_len;
    }
    if (prob->num_psd_blocks > INT_MAX - has_soc)
        return NULL;

    ipm_problem_t *p = (ipm_problem_t *)safe_calloc(1, sizeof(ipm_problem_t));
    p->m = prob->num_constraints;

    int n_psd = prob->num_psd_blocks;
    p->n_cones = n_psd + has_soc;
    p->cones = (ipm_cone_t *)safe_malloc((size_t)(p->n_cones > 0 ? p->n_cones : 1) * sizeof(ipm_cone_t));

    /* Lay out cones: PSD blocks first (svec), then SOC of length num_free+1. */
    int offset = 0;
    for (int k = 0; k < n_psd; k++)
    {
        int n_k = prob->psd_block_orders[k];
        p->cones[k].kind = IPM_CONE_PSD;
        p->cones[k].n = n_k;
        p->cones[k].len = (int)(((int64_t)n_k * ((int64_t)n_k + 1)) / 2);
        p->cones[k].offset = offset;
        offset += p->cones[k].len;
    }
    int soc_offset = 0;
    if (has_soc)
    {
        int idx = n_psd;
        p->cones[idx].kind = IPM_CONE_SOC;
        p->cones[idx].n = prob->num_free + 1;
        p->cones[idx].len = prob->num_free + 1;
        p->cones[idx].offset = offset;
        soc_offset = offset;
        offset += p->cones[idx].len;
    }
    p->total_dim = offset;
    if ((int64_t)p->total_dim != checked_total_dim)
    {
        free(p->cones);
        free(p);
        return NULL;
    }

    p->A = cone_constraints(prob, soc_offset, p->total_dim);
    p->At = csr_transpose(p->A);
    p->c = cone_objective(prob, soc_offset, p->total_dim);

    /* Right-hand side and norms. As in the DIMACS error measures, residuals (in
     * the 2-norm) are relative to 1 + ||b||_1 and 1 + ||c||_1. c is in svec
     * coordinates, so its off-diagonal PSD entries count sqrt(2) times less
     * than in the dense form. */
    p->b = (double *)safe_malloc((size_t)(p->m > 0 ? p->m : 1) * sizeof(double));
    double nb = 0.0;
    for (int i = 0; i < p->m; i++)
    {
        p->b[i] = prob->right_hand_side ? prob->right_hand_side[i] : 0.0;
        nb += fabs(p->b[i]);
    }
    double nc = 0.0;
    for (int i = 0; i < p->total_dim; i++)
        nc += fabs(p->c[i]);
    p->norm_b = 1.0 + nb;
    p->norm_c = 1.0 + nc;

    return p;
}

/* v / tau, in an array of its own. */
static double *divided(const double *v, long long n, double tau)
{
    double *result = safe_malloc(((size_t)n + 1) * sizeof(double));
    for (long long i = 0; i < n; ++i)
        result[i] = v[i] / tau;
    return result;
}

void ipm_set_point(chainsdp_result_t *result,
                   const chainsdp_problem_t *prob,
                   const double *x,
                   const double *s,
                   const double *y,
                   double tau)
{
    long long psd = 0;
    for (int k = 0; k < prob->num_psd_blocks; ++k)
        psd += ipm_svec_len(prob->psd_block_orders[k]);
    result->num_constraints = prob->num_constraints;
    result->num_psd_blocks = prob->num_psd_blocks;
    result->num_free = prob->num_free;
    result->psd_length = psd;
    result->primal_solution = divided(x, psd, tau);
    result->slack_solution = divided(s, psd, tau);
    result->dual_solution = divided(y, prob->num_constraints, tau);
    if (prob->num_free > 0) /* past the head of their cone */
        result->free_solution = divided(x + psd + 1, prob->num_free, tau);
}

void free_ipm_problem(ipm_problem_t *p)
{
    if (!p)
        return;
    free(p->cones);
    if (p->A)
    {
        free(p->A->row_ptr);
        free(p->A->col_ind);
        free(p->A->val);
        free(p->A);
    }
    if (p->At)
    {
        free(p->At->row_ptr);
        free(p->At->col_ind);
        free(p->At->val);
        free(p->At);
    }
    free(p->b);
    free(p->c);
    free(p);
}

void ipm_A_mul(const ipm_problem_t *p, double alpha, const double *x, double beta, double *y)
{
    const chainsdp_csr_matrix_t *A = p->A;
    for (int i = 0; i < p->m; i++)
    {
        double acc = 0.0;
        for (int q = A->row_ptr[i]; q < A->row_ptr[i + 1]; q++)
            acc += A->val[q] * x[A->col_ind[q]];
        /* beta=0 is an overwrite: the output may be uninitialized or nonfinite. */
        y[i] = beta == 0.0 ? alpha * acc : alpha * acc + beta * y[i];
    }
}

void ipm_At_mul(const ipm_problem_t *p, double alpha, const double *y, double beta, double *x)
{
    const chainsdp_csr_matrix_t *At = p->At;
    for (int j = 0; j < p->total_dim; j++)
    {
        double acc = 0.0;
        for (int q = At->row_ptr[j]; q < At->row_ptr[j + 1]; q++)
            acc += At->val[q] * y[At->col_ind[q]];
        /* Preserve the no-read overwrite semantics for A' as well. */
        x[j] = beta == 0.0 ? alpha * acc : alpha * acc + beta * x[j];
    }
}
