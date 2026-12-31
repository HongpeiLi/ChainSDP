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

#include "structure.h"

#include "parameters.h"
#include "utils.h"

#include <stdlib.h>

static int compare_ints(const void *a, const void *b)
{
    const int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

static void block_orders(const chainsdp_problem_t *problem, chainsdp_structure_t *out)
{
    const int blocks = problem->num_psd_blocks;
    out->psd_blocks = blocks;
    if (!blocks)
        return;
    int *order = safe_malloc((size_t)blocks * sizeof(int));
    for (int k = 0; k < blocks; ++k)
    {
        const int64_t n = order[k] = problem->psd_block_orders[k];
        out->dimension += n * (n + 1) / 2;
        out->cubic_work += (double)n * (double)n * (double)n;
    }
    qsort(order, (size_t)blocks, sizeof(int), compare_ints);
    out->max_order = order[blocks - 1];
    out->median_order = 0.5 * ((double)order[(blocks - 1) / 2] + order[blocks / 2]);
    for (int first = 0, last; first < blocks && order[first] <= CHAINSDP_AUTO_SMALL_ORDER; first = last)
    {
        for (last = first; last < blocks && order[last] == order[first];)
            ++last;
        out->small_groups += last - first >= CHAINSDP_AUTO_SMALL_COUNT;
    }
    free(order);
}

/* The blocks of the columns of the constraint matrix that belong to the PSD blocks. */
static int *column_blocks(const chainsdp_problem_t *problem)
{
    int *block = safe_malloc((size_t)(problem->free_offset > 0 ? problem->free_offset : 1) * sizeof(int));
    int k = 0;
    for (int j = 0; j < problem->free_offset; ++j)
    {
        while (problem->column_map[j] >= problem->psd_block_offsets[k + 1])
            ++k;
        block[j] = k;
    }
    return block;
}

/* The stage labels of the blocks when each block has one. */
static const int *stage_labels(const chainsdp_problem_t *problem)
{
    if (problem->num_stages <= 0 || !problem->block_stage || !problem->num_psd_blocks)
        return NULL;
    for (int k = 0; k < problem->num_psd_blocks; ++k)
        if (problem->block_stage[k] < 0)
            return NULL;
    return problem->block_stage;
}

/* Counts the coefficients and, with stage labels, tests the chain. */
static void constraint_rows(const chainsdp_problem_t *problem, chainsdp_structure_t *out)
{
    const chainsdp_csr_matrix_t *A = problem->constraint_matrix;
    const int m = problem->num_constraints;
    const int *stage = stage_labels(problem);
    int *block = column_blocks(problem);
    int *starting = stage ? safe_calloc((size_t)problem->num_stages, sizeof(int)) : NULL;
    int free_only = 0, with_psd = 0, joining = 0;
    int border_rows = 0, border_fits = 1;
    for (int i = 0; i < m; ++i)
    {
        int first = problem->num_stages, last = -1, psd = 0, free_part = 0, diagonal = 1;
        for (int p = A->row_ptr[i]; p < A->row_ptr[i + 1]; ++p)
        {
            const int j = A->col_ind[p];
            if (j >= problem->free_offset)
            {
                ++out->free_coefficients;
                free_part |= A->val[p] != 0.0;
                continue;
            }
            const int k = block[j];
            const long long n = problem->psd_block_orders[k];
            const long long local = problem->column_map[j] - problem->psd_block_offsets[k];
            const long long row = local % n, column = local / n;
            out->psd_coefficients += row <= column; /* the upper triangle: a mirrored pair once */
            if (A->val[p] == 0.0)
                continue;
            psd = 1;
            if (!stage)
                continue;
            first = stage[k] < first ? stage[k] : first;
            last = stage[k] > last ? stage[k] : last;
            diagonal &= row == column;
        }
        free_only += free_part && !psd;
        with_psd += psd;
        if (!stage || !psd)
            continue;
        ++starting[first];
        joining += last - first == 1;
        if (last - first > 1)
        {
            ++border_rows;
            border_fits = first == 0 && last == problem->num_stages - 1 && diagonal;
        }
    }
    out->free_only_constraints = (double)free_only / m;
    if (stage)
    {
        out->stages = problem->num_stages;
        out->chain = with_psd > 0 && (border_rows == 0 || (border_rows == 1 && border_fits));
    }
    if (out->chain)
    {
        out->interface_constraints = (double)joining / with_psd;
        for (int s = 0; s < problem->num_stages; ++s)
            if (starting[s] > out->max_stage_constraints)
                out->max_stage_constraints = starting[s];
    }
    free(starting);
    free(block);
}

chainsdp_structure_t chainsdp_structure(const chainsdp_problem_t *problem)
{
    chainsdp_structure_t out = {0};
    out.constraints = problem->num_constraints;
    out.free_variables = problem->num_free;
    out.dimension = problem->num_free;
    block_orders(problem, &out);
    constraint_rows(problem, &out);
    out.sparse_free = out.psd_blocks > 0 && out.constraints >= CHAINSDP_AUTO_SPARSE_FREE_MIN_CONSTRAINTS &&
        out.max_order <= CHAINSDP_AUTO_SPARSE_FREE_MAX_ORDER && out.psd_coefficients <= out.constraints &&
        out.free_variables >= CHAINSDP_AUTO_SPARSE_FREE_MIN_FREE * out.constraints;
    return out;
}
