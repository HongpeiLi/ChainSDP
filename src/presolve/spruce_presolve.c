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

#include "spruce_presolve.h"

#include "check.h"
#include "ipm_types.h"
#include "parameters.h"
#include "utils.h"

#include <spruce/spruce.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SQRT2 1.4142135623730950488
#define INV_SQRT2 0.7071067811865475244

static void *array(int64_t count, size_t item_size)
{
    return safe_calloc((size_t)(count > 0 ? count : 1), item_size);
}

/* ---- The problem for Spruce ----
 *
 * Its columns are the free variables, then the PSD blocks one after another in svec coordinates, each
 * lower triangle row by row. The blocks of order two or more are PSD cones and those of order one
 * together a nonnegative cone. */

typedef struct
{
    int columns, blocks;
    int *block_start; /* [blocks + 1] first column of each block */
} svec_columns_t;

/* The first columns of the blocks; 0 when there are too many columns. */
static int number_columns(const chainsdp_problem_t *problem, svec_columns_t *svec)
{
    int64_t columns = problem->num_free;
    svec->blocks = problem->num_psd_blocks;
    svec->block_start = array((int64_t)svec->blocks + 1, sizeof(int));
    for (int k = 0; k < svec->blocks; ++k)
    {
        svec->block_start[k] = (int)columns;
        columns += ipm_svec_len(problem->psd_block_orders[k]);
        if (columns > INT_MAX)
            return 0;
    }
    svec->block_start[svec->blocks] = svec->columns = (int)columns;
    return 1;
}

static int block_of_column(const svec_columns_t *svec, int column)
{
    int first = 0, last = svec->blocks - 1;
    while (first < last)
    {
        const int middle = first + (last - first + 1) / 2;
        if (svec->block_start[middle] <= column)
            first = middle;
        else
            last = middle - 1;
    }
    return first;
}

/* The column of an entry of the flattened PSD blocks, at or past block *k, which moves to its block; -1 for
 * an entry below the diagonal, whose mirror image stands for both. *scale takes the entry to its svec value. */
static int
spruce_column(const chainsdp_problem_t *problem, const svec_columns_t *svec, long long flat, int *k, double *scale)
{
    while (flat >= problem->psd_block_offsets[*k + 1])
        ++*k;
    const long long n = problem->psd_block_orders[*k], local = flat - problem->psd_block_offsets[*k];
    const long long row = local % n, column = local / n;
    *scale = row == column ? 1.0 : SQRT2;
    return row > column ? -1 : svec->block_start[*k] + (int)(column * (column + 1) / 2 + row);
}

/* The constraints, dropping zeros; the free variables, last in the rows of the problem, come first. */
static SpruceSparse spruce_constraints(const chainsdp_problem_t *problem, const svec_columns_t *svec)
{
    const chainsdp_csr_matrix_t *A = problem->constraint_matrix;
    const int m = problem->num_constraints, free_offset = problem->free_offset;
    int *column_of = array(free_offset, sizeof(int));
    double *scale_of = array(free_offset, sizeof(double));
    for (int j = 0, k = 0; j < free_offset; ++j)
        column_of[j] = spruce_column(problem, svec, problem->column_map[j], &k, &scale_of[j]);

    int64_t *row_start = array((int64_t)m + 1, sizeof(int64_t));
    int32_t *col = array(A->num_nonzeros, sizeof(int32_t));
    double *val = array(A->num_nonzeros, sizeof(double));
    int64_t nnz = 0;
    for (int i = 0; i < m; ++i)
    {
        const int first = A->row_ptr[i], last = A->row_ptr[i + 1];
        int free_part = last;
        while (free_part > first && A->col_ind[free_part - 1] >= free_offset)
            --free_part;
        for (int p = free_part; p < last; ++p)
            if (A->val[p] != 0.0)
            {
                col[nnz] = A->col_ind[p] - free_offset;
                val[nnz++] = A->val[p];
            }
        for (int p = first; p < free_part; ++p)
        {
            const int j = A->col_ind[p];
            if (column_of[j] < 0 || A->val[p] == 0.0)
                continue;
            col[nnz] = column_of[j];
            val[nnz++] = scale_of[j] * A->val[p];
        }
        row_start[i + 1] = nnz;
    }
    free(column_of);
    free(scale_of);
    return (SpruceSparse){m, svec->columns, nnz, row_start, col, val};
}

static double *spruce_objective(const chainsdp_problem_t *problem, const svec_columns_t *svec)
{
    double *c = array(svec->columns, sizeof(double));
    memcpy(c, problem->free_objective, (size_t)problem->num_free * sizeof(double));
    const chainsdp_sparse_vector_t *C = problem->objective;
    for (int t = 0, k = 0; t < C->len; ++t)
    {
        double scale = 1.0;
        const int j = spruce_column(problem, svec, C->pos[t], &k, &scale);
        if (j >= 0)
            c[j] = scale * C->val[t];
    }
    return c;
}

/* Spruce's interior-point preset with the elimination limits of parameters.h; NULL on failure. */
static SpruceOptions *spruce_options(void)
{
    static const struct
    {
        const char *name;
        double value;
    } limits[] = {
        {"elimination_fill", CHAINSDP_SPRUCE_ELIMINATION_FILL},
        {"elimination_fill_budget", CHAINSDP_SPRUCE_ELIMINATION_FILL_BUDGET},
        {"elimination_fill_tiny", CHAINSDP_SPRUCE_ELIMINATION_FILL_TINY},
        {"elimination_growth", CHAINSDP_SPRUCE_ELIMINATION_GROWTH},
    };
    SpruceOptions *options = spruce_options_create(SPRUCE_PRESET_IPM);
    for (size_t i = 0; options && i < sizeof(limits) / sizeof(limits[0]); ++i)
        if (spruce_options_set(options, limits[i].name, limits[i].value) != SPRUCE_OK)
        {
            fprintf(stderr, "[spruce] error: cannot set the option %s\n", limits[i].name);
            spruce_options_free(options);
            return NULL;
        }
    return options;
}

static SpruceStatus
create_presolver(const chainsdp_problem_t *problem, const svec_columns_t *svec, SprucePresolver **presolver)
{
    const int blocks = svec->blocks, columns = svec->columns;
    int32_t *member = array(columns, sizeof(int32_t)); /* the columns in order: the members of the PSD cones */
    int32_t *single = array(blocks, sizeof(int32_t));  /* ... and of the nonnegative cone */
    double *lower = array(columns, sizeof(double)), *upper = array(columns, sizeof(double));
    for (int j = 0; j < columns; ++j)
    {
        member[j] = j;
        lower[j] = -INFINITY;
        upper[j] = INFINITY;
    }
    SpruceCone *cone = array((int64_t)blocks + 1, sizeof(SpruceCone));
    int32_t cones = 0, singles = 0;
    for (int k = 0; k < blocks; ++k)
    {
        const int n = problem->psd_block_orders[k], first = svec->block_start[k];
        if (n == 1)
            single[singles++] = first;
        else
            cone[cones++] = (SpruceCone){SPRUCE_PSD, svec->block_start[k + 1] - first, n, 0.0, member + first};
    }
    if (singles)
        cone[cones++] = (SpruceCone){SPRUCE_NONNEGATIVE, singles, 0, 0.0, single};

    const SpruceSparse A = spruce_constraints(problem, svec);
    double *c = spruce_objective(problem, svec);
    const SpruceProblem input = {.n = columns,
                                 .A = A,
                                 .row_lower = problem->right_hand_side,
                                 .row_upper = problem->right_hand_side,
                                 .col_lower = lower,
                                 .col_upper = upper,
                                 .c = c,
                                 .n_cones = cones,
                                 .cones = cone};
    SpruceOptions *options = spruce_options();
    const SpruceStatus status = options ? spruce_create(&input, options, presolver) : SPRUCE_INVALID;

    spruce_options_free(options);
    free((void *)A.row_start);
    free((void *)A.col);
    free((void *)A.val);
    free(c);
    free(member);
    free(single);
    free(lower);
    free(upper);
    free(cone);
    return status;
}

/* ---- The problem for the solver ----
 *
 * Spruce's reduced problem has rows with two sides and variables with bounds. Its PSD cones are the first
 * blocks of the solver's problem; blocks of order one follow for the bounded variables in column order (two
 * for a two-sided bound) and for the slacks of the inequality rows (two for a two-sided row). Its rows are
 * the first constraints; one s + t = u - l follows for each two-sided row and each two-sided bound. The
 * members of a nonnegative cone are bounded below by zero at least, and the variables without bounds outside
 * the cones are free variables. Each constraint is scaled to unit 2-norm, and the right-hand side and the
 * objective to norm at most one. */

typedef enum
{
    PSD_ENTRY = 0,
    FREE,
    ABOVE, /* x = l + s */
    BELOW, /* x = u - s */
    BOXED  /* x = l + s, s + t = u - l */
} variable_kind_t;

typedef struct
{
    int variables, rows;       /* of the reduced problem */
    variable_kind_t *kind;     /* [variables] */
    int *block, *row, *column; /* [variables] the place in the blocks, row >= column; a free variable's index in row */
    double *lower, *upper;     /* [variables] the bounds, with those of the nonnegative cones */
    int *slack;                /* [rows] block of the slack of an inequality row, or -1 */
    int psd_blocks, blocks, constraints, free_variables; /* of the solver's problem */
    double *row_scale;                                   /* [constraints] */
    double rhs_scale, objective_scale;                   /* what the solver's b and objective are divided by */
    double objective_offset;                             /* the original objective where the solver's is zero */
} layout_t;

static void layout_free(layout_t *layout)
{
    free(layout->kind);
    free(layout->block);
    free(layout->row);
    free(layout->column);
    free(layout->lower);
    free(layout->upper);
    free(layout->slack);
    free(layout->row_scale);
}

/* The bound a bounded variable is measured from. */
static double shift(const layout_t *layout, int j)
{
    return layout->kind[j] == BELOW ? layout->upper[j] : layout->lower[j];
}

/* Places the members of the cones: the entries of the PSD cones, and the bounds of the nonnegative ones. */
static int place_cones(const SpruceProblem *reduced, layout_t *layout)
{
    unsigned char *member = array(reduced->n, 1);
    int ok = 1;
    for (int k = 0; k < reduced->n_cones && ok; ++k)
    {
        const SpruceCone *cone = &reduced->cones[k];
        const int psd = cone->type == SPRUCE_PSD;
        ok = psd || cone->type == SPRUCE_NONNEGATIVE;
        for (int s = 0, row = 0, column = 0; s < cone->dim && ok; ++s)
        {
            const int j = cone->index[s];
            ok = !member[j] && (!psd || (isinf(reduced->col_lower[j]) && isinf(reduced->col_upper[j])));
            member[j] = 1;
            if (!psd)
            {
                layout->lower[j] = fmax(layout->lower[j], 0.0);
                continue;
            }
            layout->kind[j] = PSD_ENTRY;
            layout->block[j] = layout->psd_blocks;
            layout->row[j] = row;
            layout->column[j] = column;
            if (column++ == row)
            {
                ++row;
                column = 0;
            }
        }
        layout->psd_blocks += psd;
    }
    free(member);
    return ok;
}

/* Lays out the solver's problem; 0, with a message, when the reduced problem has parts it cannot take. */
static int lay_out(const SpruceProblem *reduced, layout_t *layout)
{
    const int n = reduced->n, m = reduced->A.rows;
    if (n > INT_MAX / 16 || m > INT_MAX / 16 || reduced->A.nnz > INT_MAX / 2 || reduced->Q.rows || reduced->R.rows ||
        reduced->G.rows || reduced->n_affine || m == 0)
    {
        fprintf(stderr, "[spruce] error: the reduced problem has no rows, or terms ChainSDP does not take\n");
        return 0;
    }
    layout->variables = n;
    layout->rows = m;
    layout->kind = array(n, sizeof(variable_kind_t));
    layout->block = array(n, sizeof(int));
    layout->row = array(n, sizeof(int));
    layout->column = array(n, sizeof(int));
    layout->lower = array(n, sizeof(double));
    layout->upper = array(n, sizeof(double));
    layout->slack = array(m, sizeof(int));
    memcpy(layout->lower, reduced->col_lower, (size_t)n * sizeof(double));
    memcpy(layout->upper, reduced->col_upper, (size_t)n * sizeof(double));
    for (int j = 0; j < n; ++j)
        layout->block[j] = -1;
    if (!place_cones(reduced, layout))
    {
        fprintf(stderr, "[spruce] error: the reduced problem has cones ChainSDP does not take\n");
        return 0;
    }

    layout->blocks = layout->psd_blocks;
    layout->constraints = m;
    for (int j = 0; j < n; ++j)
    {
        const double lower = layout->lower[j], upper = layout->upper[j];
        if (layout->block[j] >= 0)
            continue;
        if (!(lower <= upper))
        {
            fprintf(stderr, "[spruce] error: reduced variable %d has crossed bounds\n", j);
            return 0;
        }
        if (isinf(lower) && isinf(upper))
        {
            layout->kind[j] = FREE;
            layout->row[j] = layout->free_variables++;
            continue;
        }
        layout->kind[j] = isinf(upper) ? ABOVE : isinf(lower) ? BELOW : BOXED;
        layout->block[j] = layout->blocks;
        layout->blocks += layout->kind[j] == BOXED ? 2 : 1;
        layout->constraints += layout->kind[j] == BOXED;
    }
    for (int i = 0; i < m; ++i)
    {
        const double lower = reduced->row_lower[i], upper = reduced->row_upper[i];
        layout->slack[i] = -1;
        if (lower == upper)
            continue;
        if (isinf(lower) && isinf(upper))
        {
            fprintf(stderr, "[spruce] error: the reduced problem has a free row\n");
            return 0;
        }
        const int two_sided = !isinf(lower) && !isinf(upper);
        layout->slack[i] = layout->blocks;
        layout->blocks += two_sided ? 2 : 1;
        layout->constraints += two_sided;
    }
    layout->row_scale = array(layout->constraints, sizeof(double));
    return 1;
}

/* The arrays of a model for the solver, filled entry by entry. */
typedef struct
{
    chainsdp_model_t model;
    chainsdp_psd_constraint_t psd;
    chainsdp_psd_objective_t objective;
    chainsdp_free_constraint_t free_part;
    double *square; /* [num_constraints] squared 2-norm of each constraint */
} builder_t;

static void builder_free(builder_t *b)
{
    free(b->psd.constraint_ind);
    free(b->psd.block_ind);
    free(b->psd.row_ind);
    free(b->psd.col_ind);
    free(b->psd.val);
    free(b->objective.block_ind);
    free(b->objective.row_ind);
    free(b->objective.col_ind);
    free(b->objective.val);
    free(b->free_part.row_ind);
    free(b->free_part.col_ind);
    free(b->free_part.val);
    free(b->model.free_objective);
    free(b->model.right_hand_side);
    free(b->model.psd_block_orders);
    free(b->model.block_stage);
    free(b->model.constraint_stage);
    free(b->square);
}

static void builder_init(builder_t *b, const SpruceProblem *reduced, const layout_t *layout)
{
    /* At most a coefficient per nonzero, two for each block of a slack and two for a two-sided bound. */
    const int64_t psd = reduced->A.nnz + 2 * (int64_t)(layout->blocks - layout->psd_blocks);
    memset(b, 0, sizeof(*b));
    b->psd = (chainsdp_psd_constraint_t){array(psd, sizeof(int)),
                                         array(psd, sizeof(int)),
                                         array(psd, sizeof(int)),
                                         array(psd, sizeof(int)),
                                         array(psd, sizeof(double))};
    b->objective = (chainsdp_psd_objective_t){array(reduced->n, sizeof(int)),
                                              array(reduced->n, sizeof(int)),
                                              array(reduced->n, sizeof(int)),
                                              array(reduced->n, sizeof(double))};
    b->free_part = (chainsdp_free_constraint_t){
        array(reduced->A.nnz, sizeof(int)), array(reduced->A.nnz, sizeof(int)), array(reduced->A.nnz, sizeof(double))};
    b->square = array(layout->constraints, sizeof(double));
    b->model.psd_constraints = &b->psd;
    b->model.psd_objective = &b->objective;
    b->model.free_constraints = &b->free_part;
    b->model.num_constraints = layout->constraints;
    b->model.num_psd_blocks = layout->blocks;
    b->model.num_free = layout->free_variables;
    b->model.free_objective = array(layout->free_variables, sizeof(double));
    b->model.right_hand_side = array(layout->constraints, sizeof(double));
    b->model.psd_block_orders = array(layout->blocks, sizeof(int));
    int k = 0;
    for (int cone = 0; cone < reduced->n_cones; ++cone)
        if (reduced->cones[cone].type == SPRUCE_PSD)
            b->model.psd_block_orders[k++] = reduced->cones[cone].order;
    for (; k < layout->blocks; ++k)
        b->model.psd_block_orders[k] = 1;
}

/* A coefficient in svec coordinates. */
static void add_coefficient(builder_t *b, int constraint, int block, int row, int column, double value)
{
    const int t = b->model.psd_constraint_nnz++;
    b->psd.constraint_ind[t] = constraint;
    b->psd.block_ind[t] = block;
    b->psd.row_ind[t] = column;
    b->psd.col_ind[t] = row;
    b->psd.val[t] = row == column ? value : value * INV_SQRT2;
    b->square[constraint] += value * value;
}

/* The constraint s + t = width of the blocks of a two-sided row or bound. */
static void add_width(builder_t *b, int constraint, int block, double width)
{
    add_coefficient(b, constraint, block, 0, 0, 1.0);
    add_coefficient(b, constraint, block + 1, 0, 0, 1.0);
    b->model.right_hand_side[constraint] = width;
}

static void add_constraints(builder_t *b, const SpruceProblem *reduced, const layout_t *layout)
{
    double *rhs = b->model.right_hand_side;
    int extra = layout->rows;
    for (int i = 0; i < layout->rows; ++i)
    {
        const double lower = reduced->row_lower[i], upper = reduced->row_upper[i];
        rhs[i] = isinf(lower) ? upper : lower;
        for (int64_t p = reduced->A.row_start[i]; p < reduced->A.row_start[i + 1]; ++p)
        {
            const int j = reduced->A.col[p];
            const double value = reduced->A.val[p];
            if (layout->kind[j] == PSD_ENTRY)
                add_coefficient(b, i, layout->block[j], layout->row[j], layout->column[j], value);
            else if (layout->kind[j] == FREE)
            {
                const int t = b->model.free_constraint_nnz++;
                b->free_part.row_ind[t] = i;
                b->free_part.col_ind[t] = layout->row[j];
                b->free_part.val[t] = value;
                b->square[i] += value * value;
            }
            else
            {
                rhs[i] -= value * shift(layout, j);
                add_coefficient(b, i, layout->block[j], 0, 0, layout->kind[j] == BELOW ? -value : value);
            }
        }
        if (layout->slack[i] < 0)
            continue;
        add_coefficient(b, i, layout->slack[i], 0, 0, isinf(lower) ? 1.0 : -1.0);
        if (!isinf(lower) && !isinf(upper))
            add_width(b, extra++, layout->slack[i], upper - lower);
    }
    for (int j = 0; j < layout->variables; ++j)
        if (layout->kind[j] == BOXED)
            add_width(b, extra++, layout->block[j], layout->upper[j] - layout->lower[j]);
}

static double norm2(const double *v, int n)
{
    double sum = 0.0;
    for (int i = 0; i < n; ++i)
        sum += v[i] * v[i];
    return sqrt(sum);
}

static void scale_constraints(builder_t *b, layout_t *layout)
{
    double *rhs = b->model.right_hand_side;
    for (int i = 0; i < layout->constraints; ++i)
    {
        layout->row_scale[i] = b->square[i] > 0.0 ? 1.0 / sqrt(b->square[i]) : 1.0;
        rhs[i] *= layout->row_scale[i];
    }
    for (int t = 0; t < b->model.psd_constraint_nnz; ++t)
        b->psd.val[t] *= layout->row_scale[b->psd.constraint_ind[t]];
    for (int t = 0; t < b->model.free_constraint_nnz; ++t)
        b->free_part.val[t] *= layout->row_scale[b->free_part.row_ind[t]];
    layout->rhs_scale = fmax(1.0, norm2(rhs, layout->constraints));
    for (int i = 0; i < layout->constraints; ++i)
        rhs[i] /= layout->rhs_scale;
}

static void add_objective(builder_t *b, const SpruceProblem *reduced, layout_t *layout)
{
    layout->objective_scale = fmax(1.0, norm2(reduced->c, layout->variables));
    layout->objective_offset = reduced->c0;
    for (int j = 0; j < layout->variables; ++j)
    {
        const double cost = reduced->c[j] / layout->objective_scale;
        if (reduced->c[j] == 0.0)
            continue;
        if (layout->kind[j] != PSD_ENTRY && layout->kind[j] != FREE)
            layout->objective_offset += reduced->c[j] * shift(layout, j);
        if (layout->kind[j] == FREE)
        {
            b->model.free_objective[layout->row[j]] = cost;
            continue;
        }
        const int t = b->model.psd_objective_nnz++;
        b->objective.block_ind[t] = layout->block[j];
        b->objective.row_ind[t] = layout->column[j];
        b->objective.col_ind[t] = layout->row[j];
        b->objective.val[t] = layout->kind[j] == BELOW ? -cost
            : layout->row[j] == layout->column[j]      ? cost
                                                       : cost * INV_SQRT2;
    }
}

/* ---- The presolve ---- */

struct chainsdp_presolved_s
{
    const chainsdp_problem_t *original;
    svec_columns_t svec; /* of Spruce's input */
    SprucePresolver *presolver;
    layout_t layout;

    /* The solver's problem, and whether it has stage labels. */
    chainsdp_problem_t *problem;
    int with_stages;
};

/* The first and the last stage of the blocks of each constraint; first > last without any. */
static void constraint_spans(const builder_t *b, const int *stage, int *first, int *last)
{
    for (int i = 0; i < b->model.num_constraints; ++i)
    {
        first[i] = INT_MAX;
        last[i] = -1;
    }
    for (int t = 0; t < b->model.psd_constraint_nnz; ++t)
    {
        const int s = stage[b->psd.block_ind[t]], i = b->psd.constraint_ind[t];
        if (s < 0)
            continue;
        first[i] = s < first[i] ? s : first[i];
        last[i] = s > last[i] ? s : last[i];
    }
}

/* The stage of each block, that of the original block its variables come from, and of each constraint, the
 * first of at most two consecutive stages, or -1. */
static void add_stages(builder_t *b, const chainsdp_presolved_t *presolved)
{
    const chainsdp_problem_t *original = presolved->original;
    const layout_t *layout = &presolved->layout;
    const int32_t *column = NULL, *row = NULL; /* of Spruce's input, by reduced variable and row */
    if (original->num_stages <= 0 || !original->block_stage ||
        spruce_reduced_indices(presolved->presolver, &column, &row) != SPRUCE_OK)
        return;
    int *stage = array(layout->blocks, sizeof(int));
    for (int k = 0; k < layout->blocks; ++k)
        stage[k] = -1;
    int mixed = 0;
    for (int j = 0; j < layout->variables; ++j)
    {
        const int k = layout->block[j];
        if (k < 0 || column[j] < original->num_free)
            continue;
        const int s = original->block_stage[block_of_column(&presolved->svec, column[j])];
        mixed |= stage[k] >= 0 && stage[k] != s;
        stage[k] = s;
    }
    if (mixed) /* Spruce joined blocks of two stages: no chain */
    {
        free(stage);
        return;
    }

    /* A slack, or a bounded variable that was free, takes the first stage of the constraints it occurs in. */
    int *first = array(layout->constraints, sizeof(int)), *last = array(layout->constraints, sizeof(int));
    int *late = array(layout->blocks, sizeof(int));
    constraint_spans(b, stage, first, last);
    for (int k = 0; k < layout->blocks; ++k)
        late[k] = stage[k] < 0 ? INT_MAX : -1;
    for (int t = 0; t < b->model.psd_constraint_nnz; ++t)
    {
        const int k = b->psd.block_ind[t], i = b->psd.constraint_ind[t];
        late[k] = first[i] < late[k] ? first[i] : late[k];
    }
    for (int k = 0; k < layout->blocks; ++k)
        if (late[k] >= 0 && late[k] < INT_MAX)
            stage[k] = late[k];
    constraint_spans(b, stage, first, last);
    for (int i = 0; i < layout->constraints; ++i)
        if (last[i] < 0 || last[i] - first[i] > 1)
            first[i] = -1;
    free(late);
    free(last);
    b->model.num_stages = original->num_stages;
    b->model.block_stage = stage;
    b->model.constraint_stage = first;
}

chainsdp_presolved_t *chainsdp_presolve(const chainsdp_problem_t *problem)
{
    chainsdp_presolved_t *presolved = safe_calloc(1, sizeof(*presolved));
    presolved->original = problem;
    SpruceStatus status = number_columns(problem, &presolved->svec)
        ? create_presolver(problem, &presolved->svec, &presolved->presolver)
        : SPRUCE_INVALID;
    if (status == SPRUCE_OK)
        status = spruce_presolve(presolved->presolver);
    if (status != SPRUCE_OK)
        fprintf(stderr, "[spruce] error: the presolve failed: %s\n", spruce_status_string(status));
    if (status == SPRUCE_OK && lay_out(spruce_reduced(presolved->presolver), &presolved->layout))
        return presolved;
    chainsdp_presolved_free(presolved);
    return NULL;
}

const chainsdp_problem_t *chainsdp_presolved_problem(chainsdp_presolved_t *presolved, int with_stages)
{
    if (presolved->problem && presolved->with_stages == with_stages)
        return presolved->problem;
    chainsdp_problem_free(presolved->problem);
    const SpruceProblem *reduced = spruce_reduced(presolved->presolver);
    layout_t *layout = &presolved->layout;
    builder_t b;
    builder_init(&b, reduced, layout);
    add_constraints(&b, reduced, layout);
    scale_constraints(&b, layout);
    add_objective(&b, reduced, layout);
    if (with_stages)
        add_stages(&b, presolved);
    presolved->problem = chainsdp_problem_create(&b.model);
    presolved->with_stages = with_stages;
    builder_free(&b);
    return presolved->problem;
}

void chainsdp_presolved_objective(const chainsdp_presolved_t *presolved, double *scale, double *offset)
{
    const layout_t *layout = &presolved->layout;
    *scale = layout->rhs_scale * layout->objective_scale;
    *offset = layout->objective_offset;
}

void chainsdp_presolved_free(chainsdp_presolved_t *presolved)
{
    if (!presolved)
        return;
    chainsdp_problem_free(presolved->problem);
    layout_free(&presolved->layout);
    free(presolved->svec.block_start);
    spruce_free(presolved->presolver);
    free(presolved);
}

/* ---- The recovery ---- */

/* Where each block starts in the vectors of a result. */
static long long *result_offsets(const chainsdp_problem_t *problem)
{
    long long *offset = array((int64_t)problem->num_psd_blocks + 1, sizeof(long long));
    for (int k = 0; k < problem->num_psd_blocks; ++k)
        offset[k + 1] = offset[k] + ipm_svec_len(problem->psd_block_orders[k]);
    return offset;
}

static int all_finite(const double *v, int n)
{
    for (int i = 0; i < n; ++i)
        if (!isfinite(v[i]))
            return 0;
    return 1;
}

/* The solver's point as one of Spruce's reduced problem, whose signs are c + A'y + z = 0; 0 when the result has
 * none. A bounded variable takes its normal z from that equation. */
static int
reduced_point(const chainsdp_presolved_t *presolved, const chainsdp_result_t *solved, double *x, double *y, double *z)
{
    const chainsdp_problem_t *problem = presolved->problem;
    const SpruceProblem *reduced = spruce_reduced(presolved->presolver);
    const layout_t *layout = &presolved->layout;
    long long *offset = result_offsets(problem);
    const double *primal = solved->primal_solution, *slack = solved->slack_solution;
    const int belongs = primal && slack && solved->dual_solution && solved->num_constraints == layout->constraints &&
        solved->psd_length == offset[problem->num_psd_blocks] && solved->num_free == layout->free_variables;
    for (int i = 0; i < layout->rows && belongs; ++i)
        y[i] = -layout->objective_scale * layout->row_scale[i] * solved->dual_solution[i];
    for (int j = 0; j < layout->variables && belongs; ++j)
    {
        const int k = layout->block[j];
        if (layout->kind[j] == FREE)
            x[j] = layout->rhs_scale * solved->free_solution[layout->row[j]];
        else if (layout->kind[j] == PSD_ENTRY)
        {
            const long long at =
                offset[k] + ipm_svec_index(problem->psd_block_orders[k], layout->row[j], layout->column[j]);
            x[j] = layout->rhs_scale * primal[at];
            z[j] = -layout->objective_scale * slack[at];
        }
        else
        {
            const double s = layout->rhs_scale * primal[offset[k]];
            x[j] = layout->kind[j] == BELOW ? shift(layout, j) - s : shift(layout, j) + s;
            z[j] = -reduced->c[j];
        }
    }
    for (int i = 0; i < layout->rows && belongs; ++i)
        for (int64_t p = reduced->A.row_start[i]; p < reduced->A.row_start[i + 1]; ++p)
        {
            const int j = reduced->A.col[p];
            if (layout->kind[j] != PSD_ENTRY && layout->kind[j] != FREE)
                z[j] -= reduced->A.val[p] * y[i];
        }
    free(offset);
    return belongs && all_finite(x, layout->variables) && all_finite(y, layout->rows) &&
        all_finite(z, layout->variables);
}

/* A point of Spruce's input as a result on the problem, with S = C - A'y. */
static chainsdp_result_t *original_result(const chainsdp_problem_t *problem, const double *x, const double *y)
{
    long long *offset = result_offsets(problem);
    const int m = problem->num_constraints, free_count = problem->num_free, blocks = problem->num_psd_blocks;
    chainsdp_result_t *result = safe_calloc(1, sizeof(*result));
    result->num_constraints = m;
    result->num_psd_blocks = blocks;
    result->num_free = free_count;
    result->psd_length = offset[blocks];
    result->primal_solution = array(result->psd_length, sizeof(double));
    result->slack_solution = array(result->psd_length, sizeof(double));
    result->dual_solution = array(m, sizeof(double));
    const double *entry = x + free_count;
    for (int k = 0; k < blocks; ++k)
    {
        const int n = problem->psd_block_orders[k];
        double *block = result->primal_solution + offset[k];
        for (int row = 0; row < n; ++row)
            for (int column = 0; column <= row; ++column)
                block[ipm_svec_index(n, row, column)] = *entry++;
    }
    for (int i = 0; i < m; ++i)
        result->dual_solution[i] = -y[i];
    chainsdp_dual_slack(problem, result->dual_solution, result->slack_solution);
    if (free_count)
    {
        result->free_solution = array(free_count, sizeof(double));
        memcpy(result->free_solution, x, (size_t)free_count * sizeof(double));
    }
    free(offset);
    return result;
}

chainsdp_result_t *chainsdp_postsolve(const chainsdp_presolved_t *presolved, const chainsdp_result_t *solved)
{
    const layout_t *layout = &presolved->layout;
    const chainsdp_problem_t *problem = presolved->original;
    const int columns = presolved->svec.columns;
    double *x_reduced = array(layout->variables, sizeof(double));
    double *y_reduced = array(layout->rows, sizeof(double));
    double *z_reduced = array(layout->variables, sizeof(double));
    double *x = array(columns, sizeof(double));
    double *y = array(problem->num_constraints, sizeof(double));
    double *z = array(columns, sizeof(double));

    chainsdp_result_t *result = NULL;
    if (!reduced_point(presolved, solved, x_reduced, y_reduced, z_reduced))
        fprintf(stderr, "[spruce] error: the solver returned no point to recover\n");
    else
    {
        /* First the stationarity of the reduced free columns is made exact (Spruce's free_stationarity). */
        const SpruceRequest request = {
            .kind = SPRUCE_PRIMAL_DUAL, .tolerance = CHAINSDP_SPRUCE_RECOVERY_TOLERANCE, .free_stationarity = 1};
        const SprucePointView from = {x_reduced, y_reduced, z_reduced, NULL};
        SprucePoint to = {x, y, z, NULL};
        const SpruceStatus status = spruce_recover(presolved->presolver, &request, &from, &to);
        if (status != SPRUCE_OK)
            fprintf(stderr, "[spruce] error: the recovery failed: %s\n", spruce_status_string(status));
        else
        {
            result = original_result(problem, x, y);
            result->status = solved->status;
            result->iterations = solved->iterations;
        }
    }
    free(x_reduced);
    free(y_reduced);
    free(z_reduced);
    free(x);
    free(y);
    free(z);
    return result;
}
