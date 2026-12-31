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

/* chainsdp_problem_create and build_ipm_problem against dense sums over a model's entries, which come in any
 * order, from either triangle and more than once. The coefficients are small integers: every sum is exact. */

#define CHAINSDP_TEST_NAME "problem contract"
#include "test_require.h"

#include "ipm_types.h"

#include <chainsdp/problem.h>

#include <math.h>
#include <string.h>

enum
{
    CONSTRAINTS = 6,
    BLOCKS = 4,
    FREE = 3,
    FLAT = 9 + 1 + 4 + 25, /* the blocks below, flattened */
    ENTRIES = 150,
    COSTS = 25,
    FREE_ENTRIES = 20
};
static int orders[BLOCKS] = {3, 1, 2, 5};
static const int offsets[BLOCKS] = {0, 9, 10, 14};

static unsigned state = 1;
static int below(int limit)
{
    state = state * 1103515245u + 12345u;
    return (int)((state >> 16) % (unsigned)limit);
}

static void add(double *dense, int block, int row, int col, double value)
{
    const int n = orders[block];
    dense[offsets[block] + row + col * n] += value;
    if (row != col)
        dense[offsets[block] + col + row * n] += value;
}

static void
check_matrix(const chainsdp_problem_t *problem, double (*dense)[FLAT], double (*dense_free)[FREE], const int *used)
{
    const chainsdp_csr_matrix_t *A = problem->constraint_matrix;
    int columns = 0;
    for (int j = 0; j < FLAT; ++j)
        if (used[j])
            require(columns < problem->free_offset && problem->column_map[columns++] == j, "active columns");
    require(columns == problem->free_offset && problem->num_active_variables == columns + FREE, "active columns");
    for (int j = 0; j < FREE; ++j)
        require(problem->column_map[columns + j] == FLAT + j, "columns of the free variables");
    require(A->num_rows == CONSTRAINTS && A->num_cols == columns + FREE && A->row_ptr[0] == 0, "matrix sizes");
    for (int i = 0; i < CONSTRAINTS; ++i)
    {
        double row[FLAT + FREE] = {0};
        for (int p = A->row_ptr[i]; p < A->row_ptr[i + 1]; ++p)
        {
            require(p == A->row_ptr[i] || A->col_ind[p - 1] < A->col_ind[p], "columns increase within a row");
            row[problem->column_map[A->col_ind[p]]] = A->val[p];
        }
        for (int j = 0; j < FLAT; ++j)
            require(row[j] == dense[i][j], "coefficients of the PSD blocks");
        for (int j = 0; j < FREE; ++j)
            require(row[FLAT + j] == dense_free[i][j], "coefficients of the free variables");
    }
    require(A->row_ptr[CONSTRAINTS] == A->num_nonzeros, "nonzeros");
}

/* <A_i, X> and <C, X> of a symmetric X through the cone form. */
static void check_cone_form(const chainsdp_problem_t *problem,
                            double (*dense)[FLAT],
                            double (*dense_free)[FREE],
                            const double *cost,
                            const double *free_cost)
{
    ipm_problem_t *cone = build_ipm_problem(problem);
    require(cone && cone->total_dim == 6 + 1 + 3 + 15 + 1 + FREE, "cone form");
    double X[FLAT], v[29] = {0}, product[CONSTRAINTS];
    int at = 0;
    for (int k = 0; k < BLOCKS; ++k)
        for (int j = 0, n = orders[k]; j < n; ++j)
            for (int i = j; i < n; ++i, ++at)
            {
                const double value = 1.0 + below(9);
                X[offsets[k] + i + j * n] = X[offsets[k] + j + i * n] = value;
                v[at] = i == j ? value : sqrt(2.0) * value;
            }
    v[at++] = 5.0; /* the head of the second-order cone has no coefficient */
    double x[FREE];
    for (int j = 0; j < FREE; ++j)
        v[at++] = x[j] = below(9) - 4.0;

    ipm_A_mul(cone, 1.0, v, 0.0, product);
    double objective = 0.0, expected_objective = 0.0;
    for (int i = 0; i < CONSTRAINTS; ++i)
    {
        double expected = 0.0;
        for (int j = 0; j < FLAT; ++j)
            expected += dense[i][j] * X[j];
        for (int j = 0; j < FREE; ++j)
            expected += dense_free[i][j] * x[j];
        require(fabs(product[i] - expected) <= 1e-11, "products of the cone form");
        for (int p = cone->A->row_ptr[i] + 1; p < cone->A->row_ptr[i + 1]; ++p)
            require(cone->A->col_ind[p - 1] < cone->A->col_ind[p], "columns of the cone form increase");
    }
    for (int j = 0; j < at; ++j)
        objective += cone->c[j] * v[j];
    for (int j = 0; j < FLAT; ++j)
        expected_objective += cost[j] * X[j];
    for (int j = 0; j < FREE; ++j)
        expected_objective += free_cost[j] * x[j];
    require(fabs(objective - expected_objective) <= 1e-11, "objective of the cone form");
    free_ipm_problem(cone);
}

static void check_random_model(void)
{
    int constraint[ENTRIES], block[ENTRIES], row[ENTRIES], col[ENTRIES];
    int cost_block[COSTS], cost_row[COSTS], cost_col[COSTS];
    int free_row[FREE_ENTRIES], free_col[FREE_ENTRIES], block_stage[BLOCKS] = {0, 0, 1, -1};
    int constraint_stage[CONSTRAINTS] = {0, 0, 1, 1, -1, 0}, used[FLAT] = {0};
    double value[ENTRIES], cost_value[COSTS], free_value[FREE_ENTRIES], rhs[CONSTRAINTS], free_cost[FREE];
    double dense[CONSTRAINTS][FLAT] = {{0}}, dense_free[CONSTRAINTS][FREE] = {{0}}, cost[FLAT] = {0};
    for (int t = 0; t < ENTRIES; ++t)
    {
        constraint[t] = below(CONSTRAINTS - 1); /* the last constraint has free variables alone */
        block[t] = below(BLOCKS);
        row[t] = below(orders[block[t]]);
        col[t] = below(orders[block[t]]);
        value[t] = below(7) - 3.0;
        add(dense[constraint[t]], block[t], row[t], col[t], value[t]);
        used[offsets[block[t]] + row[t] + col[t] * orders[block[t]]] = 1;
        used[offsets[block[t]] + col[t] + row[t] * orders[block[t]]] = 1;
    }
    for (int t = 0; t < COSTS; ++t)
    {
        cost_block[t] = below(BLOCKS);
        cost_row[t] = below(orders[cost_block[t]]);
        cost_col[t] = below(orders[cost_block[t]]);
        cost_value[t] = below(7) - 3.0;
        add(cost, cost_block[t], cost_row[t], cost_col[t], cost_value[t]);
    }
    for (int t = 0; t < FREE_ENTRIES; ++t)
    {
        free_row[t] = below(CONSTRAINTS);
        free_col[t] = below(FREE);
        free_value[t] = below(7) - 3.0;
        dense_free[free_row[t]][free_col[t]] += free_value[t];
    }
    for (int i = 0; i < CONSTRAINTS; ++i)
        rhs[i] = below(9);
    for (int j = 0; j < FREE; ++j)
        free_cost[j] = below(9) - 4.0;

    chainsdp_psd_constraint_t constraints = {constraint, block, row, col, value};
    chainsdp_psd_objective_t objective = {cost_block, cost_row, cost_col, cost_value};
    chainsdp_free_constraint_t free_constraints = {free_row, free_col, free_value};
    const chainsdp_model_t model = {.psd_constraints = &constraints,
                                    .psd_objective = &objective,
                                    .free_constraints = &free_constraints,
                                    .free_objective = free_cost,
                                    .right_hand_side = rhs,
                                    .psd_block_orders = orders,
                                    .num_free = FREE,
                                    .num_constraints = CONSTRAINTS,
                                    .num_psd_blocks = BLOCKS,
                                    .psd_constraint_nnz = ENTRIES,
                                    .psd_objective_nnz = COSTS,
                                    .free_constraint_nnz = FREE_ENTRIES,
                                    .num_stages = 2,
                                    .block_stage = block_stage,
                                    .constraint_stage = constraint_stage};
    chainsdp_problem_t *problem = chainsdp_problem_create(&model);
    require(problem != NULL, "a valid model");
    require(problem->num_variables == FLAT, "flattened length");
    check_matrix(problem, dense, dense_free, used);

    double stored[FLAT] = {0};
    for (int t = 0; t < problem->objective->len; ++t)
    {
        require(t == 0 || problem->objective->pos[t - 1] < problem->objective->pos[t], "objective order");
        stored[problem->objective->pos[t]] = problem->objective->val[t];
    }
    require(memcmp(stored, cost, sizeof(cost)) == 0, "objective of the PSD blocks");
    require(memcmp(problem->free_objective, free_cost, sizeof(free_cost)) == 0, "objective of the free variables");
    require(memcmp(problem->right_hand_side, rhs, sizeof(rhs)) == 0, "right-hand side");
    require(problem->num_stages == 2 && memcmp(problem->block_stage, block_stage, sizeof(block_stage)) == 0 &&
                memcmp(problem->constraint_stage, constraint_stage, sizeof(constraint_stage)) == 0,
            "chain metadata");
    check_cone_form(problem, dense, dense_free, cost, free_cost);
    chainsdp_problem_free(problem);
}

int main(void)
{
    for (int k = 0; k < 20; ++k)
        check_random_model();
    puts("problem contract: PASS");
    return 0;
}
