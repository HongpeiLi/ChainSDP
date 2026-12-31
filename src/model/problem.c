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

/* The compressed problem of a model, built in time linear in its entries. */

#include "utils.h"

#include <chainsdp/problem.h>

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void chainsdp_problem_free(chainsdp_problem_t *prob)
{
    if (!prob)
        return;
    free(prob->column_map);
    free(prob->psd_block_orders);
    free(prob->psd_block_offsets);
    free(prob->right_hand_side);
    free(prob->free_objective);
    free(prob->block_stage);
    free(prob->constraint_stage);

    if (prob->constraint_matrix)
    {
        free(prob->constraint_matrix->row_ptr);
        free(prob->constraint_matrix->col_ind);
        free(prob->constraint_matrix->val);
        free(prob->constraint_matrix);
    }
    if (prob->objective)
    {
        free(prob->objective->pos);
        free(prob->objective->val);
        free(prob->objective);
    }
    free(prob);
}

static int model_is_valid(const chainsdp_model_t *input)
{
    if (!input)
    {
        fprintf(stderr, "[parser] error: input problem is NULL\n");
        return 0;
    }
    if (input->num_constraints <= 0 || input->num_constraints == INT_MAX || input->num_psd_blocks < 0 ||
        input->num_psd_blocks == INT_MAX || input->num_free < 0 || input->psd_constraint_nnz < 0 ||
        input->psd_objective_nnz < 0 || input->free_constraint_nnz < 0)
    {
        fprintf(stderr, "[parser] error: invalid negative/zero problem dimensions\n");
        return 0;
    }
    if (input->num_psd_blocks == 0 && input->num_free == 0)
    {
        fprintf(stderr, "[parser] error: problem has neither PSD nor LP variables\n");
        return 0;
    }
    if ((input->num_psd_blocks > 0 && !input->psd_block_orders) || !input->right_hand_side)
    {
        fprintf(stderr, "[parser] error: missing PSD block dimensions or RHS\n");
        return 0;
    }
    if (input->psd_constraint_nnz > (INT_MAX - input->free_constraint_nnz) / 2 ||
        input->psd_constraint_nnz > (INT_MAX - input->num_free) / 2 || input->psd_objective_nnz > INT_MAX / 2)
    {
        fprintf(stderr, "[parser] error: expanded COO nonzero count exceeds INT_MAX\n");
        return 0;
    }

    long long total_flat_dim = 0;
    for (int blk = 0; blk < input->num_psd_blocks; blk++)
    {
        int dim = input->psd_block_orders[blk];
        if (dim <= 0 || dim > INT_MAX / dim)
        {
            fprintf(stderr, "[parser] error: invalid block dimension blk=%d dim=%d\n", blk, dim);
            return 0;
        }
        long long block_size = (long long)dim * dim;
        if (total_flat_dim > LLONG_MAX - block_size)
        {
            fprintf(stderr, "[parser] error: flattened block dimensions overflow\n");
            return 0;
        }
        total_flat_dim += block_size;
    }
    if ((long long)input->num_free > LLONG_MAX - total_flat_dim)
    {
        fprintf(stderr, "[parser] error: LP offset overflows flattened dimension\n");
        return 0;
    }
    for (int i = 0; i < input->num_constraints; i++)
    {
        if (!isfinite(input->right_hand_side[i]))
        {
            fprintf(stderr, "[parser] error: RHS[%d] is not finite\n", i);
            return 0;
        }
    }

    if (input->psd_constraint_nnz > 0)
    {
        const chainsdp_psd_constraint_t *a = input->psd_constraints;
        if (!a || !a->constraint_ind || !a->block_ind || !a->row_ind || !a->col_ind || !a->val)
        {
            fprintf(stderr, "[parser] error: incomplete PSD constraint arrays\n");
            return 0;
        }
        for (int k = 0; k < input->psd_constraint_nnz; k++)
        {
            int constr = a->constraint_ind[k];
            int blk = a->block_ind[k];
            if (constr < 0 || constr >= input->num_constraints || blk < 0 || blk >= input->num_psd_blocks ||
                a->row_ind[k] < 0 || a->row_ind[k] >= input->psd_block_orders[blk] || a->col_ind[k] < 0 ||
                a->col_ind[k] >= input->psd_block_orders[blk] || !isfinite(a->val[k]))
            {
                fprintf(stderr, "[parser] error: invalid PSD constraint entry %d\n", k);
                return 0;
            }
        }
    }

    if (input->psd_objective_nnz > 0)
    {
        const chainsdp_psd_objective_t *c = input->psd_objective;
        if (!c || !c->block_ind || !c->row_ind || !c->col_ind || !c->val)
        {
            fprintf(stderr, "[parser] error: incomplete PSD objective arrays\n");
            return 0;
        }
        for (int k = 0; k < input->psd_objective_nnz; k++)
        {
            int blk = c->block_ind[k];
            if (blk < 0 || blk >= input->num_psd_blocks || c->row_ind[k] < 0 ||
                c->row_ind[k] >= input->psd_block_orders[blk] || c->col_ind[k] < 0 ||
                c->col_ind[k] >= input->psd_block_orders[blk] || !isfinite(c->val[k]))
            {
                fprintf(stderr, "[parser] error: invalid PSD objective entry %d\n", k);
                return 0;
            }
        }
    }

    if (input->free_constraint_nnz > 0)
    {
        const chainsdp_free_constraint_t *a = input->free_constraints;
        if (!a || !a->row_ind || !a->col_ind || !a->val)
        {
            fprintf(stderr, "[parser] error: incomplete LP constraint arrays\n");
            return 0;
        }
        for (int k = 0; k < input->free_constraint_nnz; k++)
        {
            if (a->row_ind[k] < 0 || a->row_ind[k] >= input->num_constraints || a->col_ind[k] < 0 ||
                a->col_ind[k] >= input->num_free || !isfinite(a->val[k]))
            {
                fprintf(stderr, "[parser] error: invalid LP constraint entry %d\n", k);
                return 0;
            }
        }
    }
    if (input->free_objective)
    {
        for (int k = 0; k < input->num_free; k++)
        {
            if (!isfinite(input->free_objective[k]))
            {
                fprintf(stderr, "[parser] error: LP objective[%d] is not finite\n", k);
                return 0;
            }
        }
    }

    if (input->num_stages < 0 || ((input->block_stage || input->constraint_stage) && input->num_stages <= 0))
    {
        fprintf(stderr, "[parser] error: invalid num_stages\n");
        return 0;
    }
    if (input->block_stage)
    {
        for (int k = 0; k < input->num_psd_blocks; k++)
        {
            int owner = input->block_stage[k];
            if (owner < -1 || owner >= input->num_stages)
            {
                fprintf(stderr, "[parser] error: block_stage[%d]=%d out of range\n", k, owner);
                return 0;
            }
        }
    }
    if (input->constraint_stage)
    {
        for (int i = 0; i < input->num_constraints; i++)
        {
            int owner = input->constraint_stage[i];
            if (owner < -1 || owner >= input->num_stages)
            {
                fprintf(stderr, "[parser] error: constraint_stage[%d]=%d out of range\n", i, owner);
                return 0;
            }
        }
    }
    return 1;
}

/* Symmetric matrices given by one triangle. Item 2t is entry t as given and item 2t + 1 its mirror image,
 * which a diagonal entry lacks. */
typedef struct
{
    const int *block, *row, *col;
    int nnz;
} triangle_t;

static int item_row(const triangle_t *a, int item)
{
    return item & 1 ? a->col[item >> 1] : a->row[item >> 1];
}

static int item_col(const triangle_t *a, int item)
{
    return item & 1 ? a->row[item >> 1] : a->col[item >> 1];
}

/* Turns counts[key + 1] = number of items with a key into counts[key] = first place of the key. */
static void counts_to_places(int *counts, long long keys)
{
    for (long long k = 0; k < keys; ++k)
        counts[k + 1] += counts[k];
}

/* The items by block, column and row, the order of the flattened blocks, and equal ones as given: counting
 * sorts by the row, then by the column among those of all blocks. */
static int *flattened_order(const chainsdp_problem_t *prob, const triangle_t *a, int *num_items)
{
    long long *first_column = (long long *)safe_malloc((size_t)(prob->num_psd_blocks + 1) * sizeof(long long));
    int largest = 0, items = 0;
    first_column[0] = 0;
    for (int k = 0; k < prob->num_psd_blocks; k++)
    {
        const int n = prob->psd_block_orders[k];
        first_column[k + 1] = first_column[k] + n;
        largest = n > largest ? n : largest;
    }
    const long long columns = first_column[prob->num_psd_blocks];
    int *place = (int *)safe_calloc((size_t)(columns > largest ? columns : largest) + 1, sizeof(int));

    for (int t = 0; t < a->nnz; t++)
    {
        const int mirrored = a->row[t] != a->col[t];
        place[a->row[t] + 1]++;
        place[a->col[t] + 1] += mirrored;
        items += 1 + mirrored;
    }
    counts_to_places(place, largest);
    int *by_row = (int *)safe_malloc((size_t)(items > 0 ? items : 1) * sizeof(int));
    for (int t = 0; t < a->nnz; t++)
    {
        by_row[place[a->row[t]]++] = 2 * t;
        if (a->row[t] != a->col[t])
            by_row[place[a->col[t]]++] = 2 * t + 1;
    }

    memset(place, 0, (size_t)(columns + 1) * sizeof(int));
    for (int s = 0; s < items; s++)
        place[first_column[a->block[by_row[s] >> 1]] + item_col(a, by_row[s]) + 1]++;
    counts_to_places(place, columns);
    int *order = (int *)safe_malloc((size_t)(items > 0 ? items : 1) * sizeof(int));
    for (int s = 0; s < items; s++)
        order[place[first_column[a->block[by_row[s] >> 1]] + item_col(a, by_row[s])]++] = by_row[s];
    free(first_column);
    free(place);
    free(by_row);
    *num_items = items;
    return order;
}

static long long flattened_index(const chainsdp_problem_t *prob, const triangle_t *a, int item)
{
    const int k = a->block[item >> 1];
    return prob->psd_block_offsets[k] + (long long)item_col(a, item) * prob->psd_block_orders[k] + item_row(a, item);
}

/* Adds up the entries of a row at the same column, which are neighbors. */
static void merge_duplicates(chainsdp_csr_matrix_t *A)
{
    int nnz = 0, begin = 0;
    for (int i = 0; i < A->num_rows; i++)
    {
        const int start = nnz, end = A->row_ptr[i + 1];
        for (int p = begin; p < end; p++)
        {
            if (nnz > start && A->col_ind[nnz - 1] == A->col_ind[p])
            {
                A->val[nnz - 1] += A->val[p];
                continue;
            }
            A->col_ind[nnz] = A->col_ind[p];
            A->val[nnz++] = A->val[p];
        }
        begin = end;
        A->row_ptr[i + 1] = nnz;
    }
    A->num_nonzeros = nnz;
}

/* The constraint matrix, with the columns of the flattened PSD entries it uses (column_map, free_offset). */
static void build_constraints(chainsdp_problem_t *prob, const chainsdp_model_t *input)
{
    const int m = prob->num_constraints, num_free = prob->num_free;
    const chainsdp_psd_constraint_t *psd = input->psd_constraints;
    const chainsdp_free_constraint_t *lp = input->free_constraints;
    const int psd_nnz = psd ? input->psd_constraint_nnz : 0, lp_nnz = lp ? input->free_constraint_nnz : 0;
    triangle_t a = {NULL, NULL, NULL, 0};
    if (psd_nnz > 0)
        a = (triangle_t){psd->block_ind, psd->row_ind, psd->col_ind, psd_nnz};
    int items = 0;
    int *order = flattened_order(prob, &a, &items);

    chainsdp_csr_matrix_t *A = (chainsdp_csr_matrix_t *)safe_malloc(sizeof(chainsdp_csr_matrix_t));
    prob->constraint_matrix = A;
    A->num_rows = m;
    A->row_ptr = (int *)safe_calloc((size_t)m + 1, sizeof(int));
    A->col_ind = (int *)safe_malloc(((size_t)items + (size_t)lp_nnz + 1) * sizeof(int));
    A->val = (double *)safe_malloc(((size_t)items + (size_t)lp_nnz + 1) * sizeof(double));
    for (int s = 0; s < items; s++)
        A->row_ptr[psd->constraint_ind[order[s] >> 1] + 1]++;
    for (int t = 0; t < lp_nnz; t++)
        A->row_ptr[lp->row_ind[t] + 1]++;
    counts_to_places(A->row_ptr, m);
    int *place = (int *)safe_malloc((size_t)m * sizeof(int));
    memcpy(place, A->row_ptr, (size_t)m * sizeof(int));

    /* The PSD entries go to their constraints in flattened order, */
    prob->column_map = (long long *)safe_malloc(((size_t)items + (size_t)num_free + 1) * sizeof(long long));
    int active = 0;
    for (int s = 0; s < items; s++)
    {
        const long long flat = flattened_index(prob, &a, order[s]);
        if (active == 0 || prob->column_map[active - 1] != flat)
            prob->column_map[active++] = flat;
        const int p = place[psd->constraint_ind[order[s] >> 1]]++;
        A->col_ind[p] = active - 1;
        A->val[p] = psd->val[order[s] >> 1];
    }
    free(order);
    prob->free_offset = active;
    prob->num_active_variables = active + num_free;
    for (int j = 0; j < num_free; j++)
        prob->column_map[active + j] = prob->num_variables + j;
    long long *column_map =
        (long long *)realloc(prob->column_map, (size_t)(prob->num_active_variables + 1) * sizeof(long long));
    if (column_map)
        prob->column_map = column_map;

    /* ... and those of the free variables after them, by variable. */
    int *variable_place = (int *)safe_calloc((size_t)num_free + 1, sizeof(int));
    int *by_variable = (int *)safe_malloc((size_t)(lp_nnz > 0 ? lp_nnz : 1) * sizeof(int));
    for (int t = 0; t < lp_nnz; t++)
        variable_place[lp->col_ind[t] + 1]++;
    counts_to_places(variable_place, num_free);
    for (int t = 0; t < lp_nnz; t++)
        by_variable[variable_place[lp->col_ind[t]]++] = t;
    for (int s = 0; s < lp_nnz; s++)
    {
        const int t = by_variable[s], p = place[lp->row_ind[t]]++;
        A->col_ind[p] = active + lp->col_ind[t];
        A->val[p] = lp->val[t];
    }
    free(variable_place);
    free(by_variable);
    free(place);
    A->num_cols = prob->num_active_variables;
    merge_duplicates(A);
}

static void build_objective(chainsdp_problem_t *prob, const chainsdp_model_t *input)
{
    const chainsdp_psd_objective_t *psd = input->psd_objective;
    triangle_t c = {NULL, NULL, NULL, 0};
    if (psd && input->psd_objective_nnz > 0)
        c = (triangle_t){psd->block_ind, psd->row_ind, psd->col_ind, input->psd_objective_nnz};
    int items = 0;
    int *order = flattened_order(prob, &c, &items);
    chainsdp_sparse_vector_t *C = (chainsdp_sparse_vector_t *)safe_malloc(sizeof(chainsdp_sparse_vector_t));
    prob->objective = C;
    C->pos = (long long *)safe_malloc((size_t)(items > 0 ? items : 1) * sizeof(long long));
    C->val = (double *)safe_malloc((size_t)(items > 0 ? items : 1) * sizeof(double));
    C->len = 0;
    for (int s = 0; s < items; s++)
    {
        const long long flat = flattened_index(prob, &c, order[s]);
        const double value = psd->val[order[s] >> 1];
        if (C->len > 0 && C->pos[C->len - 1] == flat)
        {
            C->val[C->len - 1] += value;
            continue;
        }
        C->pos[C->len] = flat;
        C->val[C->len++] = value;
    }
    free(order);
}

static int *copy_ints(const int *source, int count)
{
    if (!source || count <= 0)
        return NULL;
    int *copy = (int *)safe_malloc((size_t)count * sizeof(int));
    memcpy(copy, source, (size_t)count * sizeof(int));
    return copy;
}

chainsdp_problem_t *chainsdp_problem_create(const chainsdp_model_t *input)
{
    if (!model_is_valid(input))
        return NULL;
    const int m = input->num_constraints, blocks = input->num_psd_blocks, num_free = input->num_free;
    chainsdp_problem_t *prob = (chainsdp_problem_t *)safe_calloc(1, sizeof(chainsdp_problem_t));
    prob->num_constraints = m;
    prob->num_psd_blocks = blocks;
    prob->num_free = num_free;
    prob->num_stages = input->num_stages;
    prob->block_stage = copy_ints(input->block_stage, blocks);
    prob->constraint_stage = copy_ints(input->constraint_stage, m);
    prob->psd_block_orders = copy_ints(input->psd_block_orders, blocks);
    prob->psd_block_offsets = (long long *)safe_malloc((size_t)(blocks + 1) * sizeof(long long));
    prob->psd_block_offsets[0] = 0;
    for (int k = 0; k < blocks; k++)
        prob->psd_block_offsets[k + 1] =
            prob->psd_block_offsets[k] + (long long)prob->psd_block_orders[k] * prob->psd_block_orders[k];
    prob->num_variables = prob->psd_block_offsets[blocks];

    build_constraints(prob, input);
    build_objective(prob, input);
    prob->free_objective = (double *)safe_calloc((size_t)(num_free > 0 ? num_free : 1), sizeof(double));
    if (input->free_objective && num_free > 0)
        memcpy(prob->free_objective, input->free_objective, (size_t)num_free * sizeof(double));
    prob->right_hand_side = (double *)safe_malloc((size_t)m * sizeof(double));
    memcpy(prob->right_hand_side, input->right_hand_side, (size_t)m * sizeof(double));
    return prob;
}
