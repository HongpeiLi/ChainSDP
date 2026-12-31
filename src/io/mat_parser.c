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

#include <chainsdp/types.h>
#include "utils.h"
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef CHAINSDP_HAVE_MATIO

#include <matio.h>

/* Model entries appended so far. */
typedef struct
{
    int psd_constr;  /* entries of psd_constraints */
    int psd_obj;     /* entries of psd_objective */
    int free_constr; /* entries of free_constraints */
} entry_counts_t;

/* The nonzeros of a real double matrix, sparse or dense, column by column. */
typedef struct
{
    const matvar_t *var;
    size_t col; /* column of the next sparse entry */
    size_t pos; /* index of the next entry in the sparse arrays or in the dense data */
} nonzero_iter_t;

static size_t numel(const matvar_t *var)
{
    size_t count = 1;
    for (int d = 0; d < var->rank; d++)
        count *= var->dims[d];
    return count;
}

static double get_scalar(const matvar_t *var, size_t index)
{
    if (!var || !var->data || index >= numel(var))
        return 0.0;
    switch (var->class_type)
    {
        case MAT_C_DOUBLE:
            return ((const double *)var->data)[index];
        case MAT_C_SINGLE:
            return ((const float *)var->data)[index];
        case MAT_C_INT32:
            return ((const int *)var->data)[index];
        case MAT_C_INT64:
            return ((const long long *)var->data)[index];
        default:
            return 0.0;
    }
}

/* The sum of the entries of a vector such as K.q; 0 when it is absent. */
static double sum_entries(const matvar_t *var)
{
    double total = 0.0;
    for (size_t i = 0; var && i < numel(var); i++)
        total += get_scalar(var, i);
    return total;
}

static bool is_double_matrix(const matvar_t *var)
{
    return var && var->rank == 2 && !var->isComplex &&
        (var->class_type == MAT_C_DOUBLE || var->class_type == MAT_C_SPARSE) && (var->data || numel(var) == 0);
}

/* An upper bound of the nonzeros of a real double matrix. */
static size_t max_nonzeros(const matvar_t *var)
{
    if (var->class_type != MAT_C_SPARSE)
        return numel(var);
    const mat_sparse_t *sp = (const mat_sparse_t *)var->data;
    return sp && var->dims[1] > 0 ? (size_t)((const int *)sp->jc)[var->dims[1]] : 0;
}

/* Gives the next nonzero; returns false after the last one. */
static bool next_nonzero(nonzero_iter_t *it, size_t *row, size_t *col, double *val)
{
    const matvar_t *var = it->var;
    if (var->class_type == MAT_C_SPARSE)
    {
        const mat_sparse_t *sp = (const mat_sparse_t *)var->data;
        if (!sp)
            return false;
        const int *jc = (const int *)sp->jc;
        while (it->col < var->dims[1] && it->pos >= (size_t)jc[it->col + 1])
            it->col++;
        if (it->col >= var->dims[1])
            return false;
        *row = (size_t)((const int *)sp->ir)[it->pos];
        *col = it->col;
        *val = ((const double *)sp->data)[it->pos++];
        return true;
    }
    const double *data = (const double *)var->data;
    const size_t total = numel(var);
    while (it->pos < total && data[it->pos] == 0.0)
        it->pos++;
    if (it->pos >= total)
        return false;
    *row = it->pos % var->dims[0];
    *col = it->pos / var->dims[0];
    *val = data[it->pos++];
    return true;
}

/* The last of the n ascending offsets start[0..n) that is at most x. */
static int find_start(const size_t *start, int n, size_t x)
{
    int lo = 0, hi = n - 1;
    while (lo < hi)
    {
        const int mid = lo + (hi - lo + 1) / 2;
        if (start[mid] <= x)
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo;
}

/* A model with room for max_constr constraint and max_obj objective entries; NULL when they exceed INT_MAX. */
static chainsdp_model_t *allocate_model(int m, int n_cones, int n_free, size_t max_constr, size_t max_obj)
{
    if (max_constr > INT_MAX || max_obj > INT_MAX)
    {
        fprintf(stderr, "[parser] error: the MAT model has more than INT_MAX entries\n");
        return NULL;
    }
    max_constr = max_constr > 0 ? max_constr : 1;
    max_obj = max_obj > 0 ? max_obj : 1;

    chainsdp_model_t *sdp = (chainsdp_model_t *)safe_calloc(1, sizeof(chainsdp_model_t));
    sdp->num_constraints = m;
    sdp->num_psd_blocks = n_cones;
    sdp->num_free = n_free;
    sdp->psd_block_orders = (int *)safe_malloc((size_t)(n_cones > 0 ? n_cones : 1) * sizeof(int));
    sdp->right_hand_side = (double *)safe_calloc((size_t)m, sizeof(double));

    sdp->psd_constraints = (chainsdp_psd_constraint_t *)safe_calloc(1, sizeof(chainsdp_psd_constraint_t));
    sdp->psd_constraints->constraint_ind = (int *)safe_malloc(max_constr * sizeof(int));
    sdp->psd_constraints->block_ind = (int *)safe_malloc(max_constr * sizeof(int));
    sdp->psd_constraints->row_ind = (int *)safe_malloc(max_constr * sizeof(int));
    sdp->psd_constraints->col_ind = (int *)safe_malloc(max_constr * sizeof(int));
    sdp->psd_constraints->val = (double *)safe_malloc(max_constr * sizeof(double));

    sdp->psd_objective = (chainsdp_psd_objective_t *)safe_calloc(1, sizeof(chainsdp_psd_objective_t));
    sdp->psd_objective->block_ind = (int *)safe_malloc(max_obj * sizeof(int));
    sdp->psd_objective->row_ind = (int *)safe_malloc(max_obj * sizeof(int));
    sdp->psd_objective->col_ind = (int *)safe_malloc(max_obj * sizeof(int));
    sdp->psd_objective->val = (double *)safe_malloc(max_obj * sizeof(double));

    if (n_free > 0)
    {
        sdp->free_constraints = (chainsdp_free_constraint_t *)safe_calloc(1, sizeof(chainsdp_free_constraint_t));
        sdp->free_constraints->row_ind = (int *)safe_malloc(max_constr * sizeof(int));
        sdp->free_constraints->col_ind = (int *)safe_malloc(max_constr * sizeof(int));
        sdp->free_constraints->val = (double *)safe_malloc(max_constr * sizeof(double));
        sdp->free_objective = (double *)safe_calloc((size_t)n_free, sizeof(double));
    }
    return sdp;
}

/* b, sparse or dense, a row or a column. */
static void read_rhs(chainsdp_model_t *sdp, const matvar_t *b_var)
{
    nonzero_iter_t it = {b_var, 0, 0};
    size_t r, c;
    double v;
    while (next_nonzero(&it, &r, &c, &v))
        sdp->right_hand_side[r + c * b_var->dims[0]] = v;
}

/* Coefficient val of PSD block blk at (r, c) in constraint row, or in the objective when row < 0. */
static void add_psd_entry(chainsdp_model_t *sdp, entry_counts_t *n, int row, int blk, int r, int c, double val)
{
    if (row < 0)
    {
        chainsdp_psd_objective_t *obj = sdp->psd_objective;
        obj->block_ind[n->psd_obj] = blk;
        obj->row_ind[n->psd_obj] = r;
        obj->col_ind[n->psd_obj] = c;
        obj->val[n->psd_obj] = val;
        n->psd_obj++;
        return;
    }
    chainsdp_psd_constraint_t *a = sdp->psd_constraints;
    a->constraint_ind[n->psd_constr] = row;
    a->block_ind[n->psd_constr] = blk;
    a->row_ind[n->psd_constr] = r;
    a->col_ind[n->psd_constr] = c;
    a->val[n->psd_constr] = val;
    n->psd_constr++;
}

/* Coefficient val of a scalar variable in constraint row, or in the objective when row < 0: nonnegative
 * variable k is PSD block k, of order 1; free variable k is the model's free variable k. */
static void add_scalar_entry(chainsdp_model_t *sdp, entry_counts_t *n, int row, bool nonnegative, int k, double val)
{
    if (nonnegative)
    {
        add_psd_entry(sdp, n, row, k, 0, 0, val);
    }
    else if (row < 0)
    {
        sdp->free_objective[k] += val;
    }
    else
    {
        sdp->free_constraints->row_ind[n->free_constr] = row;
        sdp->free_constraints->col_ind[n->free_constr] = k;
        sdp->free_constraints->val[n->free_constr] = val;
        n->free_constr++;
    }
}

static void set_entry_counts(chainsdp_model_t *sdp, const entry_counts_t *n)
{
    sdp->psd_constraint_nnz = n->psd_constr;
    sdp->psd_objective_nnz = n->psd_obj;
    sdp->free_constraint_nnz = n->free_constr;
}

/* Coefficient val of SeDuMi variable var in constraint row (the objective when row < 0). The K.s
 * block b starts at s_start[b] in x and is PSD block K_l + b; a full matrix is given, of which the
 * lower triangle, with its mirror, is kept. */
static void add_sedumi_entry(chainsdp_model_t *sdp,
                             entry_counts_t *n,
                             int row,
                             size_t var,
                             double val,
                             int K_f,
                             int K_l,
                             const size_t *s_start,
                             int n_s)
{
    if (var < (size_t)K_f + (size_t)K_l)
    {
        const bool nonnegative = var >= (size_t)K_f;
        add_scalar_entry(sdp, n, row, nonnegative, (int)(nonnegative ? var - (size_t)K_f : var), val);
        return;
    }
    const int b = find_start(s_start, n_s, var);
    const size_t dim = (size_t)sdp->psd_block_orders[K_l + b];
    const size_t r = (var - s_start[b]) % dim, c = (var - s_start[b]) / dim;
    if (r >= c)
        add_psd_entry(sdp, n, row, K_l + b, (int)r, (int)c, val);
}

/* SeDuMi:  min c'x  s.t.  A x = b,  x in K,  x = [K.f free; K.l nonnegative; K.q, K.r second-order
 * cones; vec(X) of each K.s block], with A of size m x n or n x m (At: n x m). Each nonnegative
 * variable becomes a PSD block of order 1; the PSD blocks follow x: the K.l ones, then the K.s ones. */
static chainsdp_model_t *
sedumi_model(const matvar_t *A_var, bool A_is_At, const matvar_t *b_var, const matvar_t *c_var, matvar_t *K_var)
{
    if (sum_entries(Mat_VarGetStructFieldByName(K_var, "q", 0)) > 0)
    {
        fprintf(stderr, "[parser] error: second-order cones (K.q) are not supported\n");
        return NULL;
    }
    if (sum_entries(Mat_VarGetStructFieldByName(K_var, "r", 0)) > 0)
    {
        fprintf(stderr, "[parser] error: rotated second-order cones (K.r) are not supported\n");
        return NULL;
    }

    const int K_f = (int)get_scalar(Mat_VarGetStructFieldByName(K_var, "f", 0), 0);
    const int K_l = (int)get_scalar(Mat_VarGetStructFieldByName(K_var, "l", 0), 0);
    const matvar_t *K_s = Mat_VarGetStructFieldByName(K_var, "s", 0);
    const size_t n_s_raw = K_s ? numel(K_s) : 0;

    /* The K.s blocks of positive order (K.s = 0 means none) and the length of x. */
    bool negative = K_f < 0 || K_l < 0;
    int n_s = 0;
    size_t n_vars = negative ? 0 : (size_t)K_f + (size_t)K_l;
    for (size_t i = 0; i < n_s_raw; i++)
    {
        const int dim = (int)get_scalar(K_s, i);
        negative = negative || dim < 0;
        if (dim > 0)
        {
            n_s++;
            n_vars += (size_t)dim * (size_t)dim;
        }
    }
    if (negative)
    {
        fprintf(stderr, "[parser] error: SeDuMi K.f, K.l and K.s must be nonnegative\n");
        return NULL;
    }
    if (!is_double_matrix(A_var) || !is_double_matrix(b_var) || !is_double_matrix(c_var))
    {
        fprintf(stderr, "[parser] error: SeDuMi A, b and c must be real double matrices\n");
        return NULL;
    }

    /* The variables index the columns of A, or its rows when A is n x m. */
    const size_t m = numel(b_var);
    const bool transposed = A_is_At || A_var->dims[1] != n_vars;
    if (m == 0 || m > INT_MAX || A_var->dims[0] != (transposed ? n_vars : m) ||
        A_var->dims[1] != (transposed ? m : n_vars) || numel(c_var) != n_vars)
    {
        fprintf(stderr,
                "[parser] error: SeDuMi K gives %zu variables and b %zu constraints, but A is %zu x %zu and c has "
                "%zu entries\n",
                n_vars,
                m,
                A_var->dims[0],
                A_var->dims[1],
                numel(c_var));
        return NULL;
    }

    chainsdp_model_t *sdp = allocate_model((int)m, K_l + n_s, K_f, max_nonzeros(A_var), max_nonzeros(c_var));
    if (!sdp)
        return NULL;
    size_t *s_start = (size_t *)safe_malloc((size_t)(n_s > 0 ? n_s : 1) * sizeof(size_t));
    for (int k = 0; k < K_l; k++)
        sdp->psd_block_orders[k] = 1;
    size_t start = (size_t)K_f + (size_t)K_l;
    for (size_t i = 0, b = 0; i < n_s_raw; i++)
    {
        const int dim = (int)get_scalar(K_s, i);
        if (dim == 0)
            continue;
        sdp->psd_block_orders[K_l + b] = dim;
        s_start[b++] = start;
        start += (size_t)dim * (size_t)dim;
    }
    read_rhs(sdp, b_var);

    entry_counts_t n = {0, 0, 0};
    size_t r, c;
    double v;
    nonzero_iter_t it = {c_var, 0, 0};
    while (next_nonzero(&it, &r, &c, &v))
        add_sedumi_entry(sdp, &n, -1, r + c * c_var->dims[0], v, K_f, K_l, s_start, n_s);
    it = (nonzero_iter_t){A_var, 0, 0};
    while (next_nonzero(&it, &r, &c, &v))
        add_sedumi_entry(sdp, &n, (int)(transposed ? c : r), transposed ? r : c, v, K_f, K_l, s_start, n_s);
    set_entry_counts(sdp, &n);
    free(s_start);

    LOG_DBG("[parser] SeDuMi: m=%d, PSD cones=%d (%d of order 1 from K.l), free variables=%d\n",
            sdp->num_constraints,
            sdp->num_psd_blocks,
            K_l,
            sdp->num_free);
    LOG_DBG("[parser] SeDuMi nonzeros: PSD A=%d, C=%d; free A=%d\n",
            sdp->psd_constraint_nnz,
            sdp->psd_objective_nnz,
            sdp->free_constraint_nnz);
    return sdp;
}

static chainsdp_model_t *read_sedumi_mat(mat_t *matfp, matvar_t *root_struct)
{
    matvar_t *At_var = NULL, *A_var = NULL, *b_var = NULL, *c_var = NULL, *K_var = NULL;

    if (root_struct)
    {
        At_var = Mat_VarGetStructFieldByName(root_struct, "At", 0);
        A_var = Mat_VarGetStructFieldByName(root_struct, "A", 0);
        b_var = Mat_VarGetStructFieldByName(root_struct, "b", 0);
        c_var = Mat_VarGetStructFieldByName(root_struct, "c", 0);
        K_var = Mat_VarGetStructFieldByName(root_struct, "K", 0);
    }
    else
    {
        At_var = Mat_VarRead(matfp, "At");
        if (!At_var)
            A_var = Mat_VarRead(matfp, "A");
        b_var = Mat_VarRead(matfp, "b");
        c_var = Mat_VarRead(matfp, "c");
        K_var = Mat_VarRead(matfp, "K");
    }

    chainsdp_model_t *sdp = NULL;
    if ((!At_var && !A_var) || !b_var || !c_var || !K_var)
        fprintf(stderr, "[parser] error: invalid SeDuMi MAT file: At/A, b, c or K is missing\n");
    else
        sdp = sedumi_model(At_var ? At_var : A_var, At_var != NULL, b_var, c_var, K_var);

    if (!root_struct)
    {
        if (At_var)
            Mat_VarFree(At_var);
        if (A_var)
            Mat_VarFree(A_var);
        if (b_var)
            Mat_VarFree(b_var);
        if (c_var)
            Mat_VarFree(c_var);
        if (K_var)
            Mat_VarFree(K_var);
    }
    return sdp;
}

/* SDPT3:  min sum_p <C{p}, X_p>  s.t.  sum_p At{p}' x_p = b,  block p of type blk{p,1}: 's' PSD blocks
 * of the orders blk{p,2}, with x_p their svec (upper triangles by columns, off-diagonal entries times
 * sqrt(2)); 'l' nonnegative and 'u' free variables, blk{p,2} of them. Each nonnegative variable becomes
 * a PSD block of order 1; the PSD blocks follow blk. */
static chainsdp_model_t *
sdpt3_model(const matvar_t *blk_var, const matvar_t *At_var, const matvar_t *C_var, const matvar_t *b_var)
{
    if (blk_var->class_type != MAT_C_CELL || At_var->class_type != MAT_C_CELL || C_var->class_type != MAT_C_CELL ||
        blk_var->rank != 2 || blk_var->dims[1] < 2 || numel(At_var) < blk_var->dims[0] ||
        numel(C_var) < blk_var->dims[0] || !is_double_matrix(b_var) || numel(b_var) == 0 || numel(b_var) > INT_MAX)
    {
        fprintf(stderr, "[parser] error: invalid SDPT3 MAT file: blk, At and C must be cell arrays, b a vector\n");
        return NULL;
    }
    const size_t n_blk = blk_var->dims[0], m = numel(b_var);
    matvar_t *const *blk_cells = (matvar_t *const *)blk_var->data;
    matvar_t *const *At_cells = (matvar_t *const *)At_var->data;
    matvar_t *const *C_cells = (matvar_t *const *)C_var->data;

    /* Check each block; count the PSD blocks, the free variables and the entries. */
    int n_cones = 0, n_lp_cones = 0, n_free = 0;
    size_t max_constr = 0, max_obj = 0;
    for (size_t p = 0; p < n_blk; p++)
    {
        const matvar_t *type = blk_cells[p], *sizes = blk_cells[p + n_blk], *Atp = At_cells[p], *Cp = C_cells[p];
        const char t =
            type && type->class_type == MAT_C_CHAR && type->data && numel(type) > 0 ? *(const char *)type->data : '?';
        if (t == 'q' || t == 'r')
        {
            fprintf(stderr,
                    "[parser] error: %ssecond-order cones (SDPT3 '%c' blocks) are not supported\n",
                    t == 'r' ? "rotated " : "",
                    t);
            return NULL;
        }
        if (t != 's' && t != 'l' && t != 'u')
        {
            fprintf(stderr, "[parser] error: SDPT3 block %zu has the unknown type '%c'\n", p + 1, t);
            return NULL;
        }

        size_t order = 0, svec = 0; /* the sum of the orders blk{p,2}, and of their svec lengths */
        for (size_t i = 0; sizes && i < numel(sizes); i++)
        {
            const size_t d = (size_t)get_scalar(sizes, i);
            order += d;
            svec += d * (d + 1) / 2;
        }
        const bool fits = sizes && is_double_matrix(Atp) && is_double_matrix(Cp) && Atp->dims[1] == m &&
            (t == 's' ? Atp->dims[0] == svec && Cp->dims[0] == order && Cp->dims[1] == order
                      : Atp->dims[0] == order && numel(Cp) == order);
        if (!fits)
        {
            fprintf(stderr, "[parser] error: SDPT3 block %zu: At or C does not match blk and b\n", p + 1);
            return NULL;
        }

        if (t == 's')
            n_cones += (int)numel(sizes);
        else if (t == 'l')
            n_lp_cones += (int)order;
        else
            n_free += (int)order;
        max_constr += max_nonzeros(Atp);
        max_obj += max_nonzeros(Cp);
    }

    chainsdp_model_t *sdp = allocate_model((int)m, n_cones + n_lp_cones, n_free, max_constr, max_obj);
    if (!sdp)
        return NULL;
    read_rhs(sdp, b_var);

    entry_counts_t n = {0, 0, 0};
    int cone = 0, free_var = 0; /* the first PSD block and the first free variable of block p */
    for (size_t p = 0; p < n_blk; p++)
    {
        const matvar_t *sizes = blk_cells[p + n_blk];
        const char t = *(const char *)blk_cells[p]->data;
        nonzero_iter_t C_it = {C_cells[p], 0, 0}, At_it = {At_cells[p], 0, 0};
        size_t r, c;
        double v;

        if (t != 's')
        {
            /* Variable k of the block: row k of At{p}, entry k of C{p}. */
            const bool nonnegative = t == 'l';
            const int first = nonnegative ? cone : free_var;
            while (next_nonzero(&C_it, &r, &c, &v))
                add_scalar_entry(sdp, &n, -1, nonnegative, first + (int)(r + c * C_cells[p]->dims[0]), v);
            while (next_nonzero(&At_it, &r, &c, &v))
                add_scalar_entry(sdp, &n, (int)c, nonnegative, first + (int)r, v);

            const int count = (int)numel(C_cells[p]);
            if (nonnegative)
            {
                for (int k = 0; k < count; k++)
                    sdp->psd_block_orders[cone + k] = 1;
                cone += count;
            }
            else
            {
                free_var += count;
            }
            continue;
        }

        /* Where each sub-block starts in the rows and columns of C{p} and in the rows of At{p}. */
        const int n_sub = (int)numel(sizes);
        size_t *start = (size_t *)safe_malloc((size_t)(n_sub + 1) * sizeof(size_t));
        size_t *svec_start = (size_t *)safe_malloc((size_t)(n_sub + 1) * sizeof(size_t));
        start[0] = svec_start[0] = 0;
        for (int k = 0; k < n_sub; k++)
        {
            const size_t d = (size_t)get_scalar(sizes, (size_t)k);
            sdp->psd_block_orders[cone + k] = (int)d;
            start[k + 1] = start[k] + d;
            svec_start[k + 1] = svec_start[k] + d * (d + 1) / 2;
        }

        /* C{p} is block diagonal; its lower triangle, with mirrors, is kept. */
        while (next_nonzero(&C_it, &r, &c, &v))
        {
            if (r < c)
                continue;
            const int k = find_start(start, n_sub, r);
            add_psd_entry(sdp, &n, -1, cone + k, (int)(r - start[k]), (int)c - (int)start[k], v);
        }

        /* Row r of At{p} is entry (i, j), i <= j, of sub-block k: the j-th column of its upper triangle
         * starts at row j (j + 1) / 2 of the sub-block's svec. */
        while (next_nonzero(&At_it, &r, &c, &v))
        {
            const int k = find_start(svec_start, n_sub, r);
            const size_t local = r - svec_start[k];
            size_t j = (size_t)((sqrt(8.0 * (double)local + 1.0) - 1.0) / 2.0);
            while (j * (j + 1) / 2 > local)
                j--;
            while ((j + 1) * (j + 2) / 2 <= local)
                j++;
            const size_t i = local - j * (j + 1) / 2;
            add_psd_entry(sdp, &n, (int)c, cone + k, (int)j, (int)i, i == j ? v : v / sqrt(2.0));
        }

        free(start);
        free(svec_start);
        cone += n_sub;
    }
    set_entry_counts(sdp, &n);

    LOG_DBG("[parser] SDPT3: m=%d, PSD cones=%d (%d of order 1 from 'l' blocks), free variables=%d\n",
            sdp->num_constraints,
            sdp->num_psd_blocks,
            n_lp_cones,
            sdp->num_free);
    LOG_DBG("[parser] SDPT3 nonzeros: PSD A=%d, C=%d; free A=%d\n",
            sdp->psd_constraint_nnz,
            sdp->psd_objective_nnz,
            sdp->free_constraint_nnz);
    return sdp;
}

static chainsdp_model_t *read_sdpt3_mat(mat_t *matfp, matvar_t *root_struct)
{
    matvar_t *blk_var = NULL, *At_var = NULL, *C_var = NULL, *b_var = NULL;

    if (root_struct)
    {
        blk_var = Mat_VarGetStructFieldByName(root_struct, "blk", 0);
        At_var = Mat_VarGetStructFieldByName(root_struct, "At", 0);
        C_var = Mat_VarGetStructFieldByName(root_struct, "C", 0);
        b_var = Mat_VarGetStructFieldByName(root_struct, "b", 0);
    }
    else
    {
        blk_var = Mat_VarRead(matfp, "blk");
        At_var = Mat_VarRead(matfp, "At");
        C_var = Mat_VarRead(matfp, "C");
        b_var = Mat_VarRead(matfp, "b");
    }

    chainsdp_model_t *sdp = NULL;
    if (!blk_var || !At_var || !C_var || !b_var)
        fprintf(stderr, "[parser] error: invalid SDPT3 MAT file: blk, At, C or b is missing\n");
    else
        sdp = sdpt3_model(blk_var, At_var, C_var, b_var);

    if (!root_struct)
    {
        if (blk_var)
            Mat_VarFree(blk_var);
        if (At_var)
            Mat_VarFree(At_var);
        if (C_var)
            Mat_VarFree(C_var);
        if (b_var)
            Mat_VarFree(b_var);
    }
    return sdp;
}

chainsdp_model_t *read_mat_smart(const char *filename)
{
    mat_t *matfp = Mat_Open(filename, MAT_ACC_RDONLY);
    if (!matfp)
    {
        fprintf(stderr, "[parser] error: cannot open MAT file %s\n", filename);
        return NULL;
    }

    matvar_t *blk_probe = Mat_VarReadInfo(matfp, "blk");
    matvar_t *K_probe = Mat_VarReadInfo(matfp, "K");

    if (blk_probe != NULL)
    {
        LOG_DBG("[parser] MAT: SDPT3 fields at the root\n");
        Mat_VarFree(blk_probe);
        if (K_probe)
            Mat_VarFree(K_probe);
        chainsdp_model_t *sdp = read_sdpt3_mat(matfp, NULL);
        Mat_Close(matfp);
        return sdp;
    }
    else if (K_probe != NULL)
    {
        LOG_DBG("[parser] MAT: SeDuMi fields at the root\n");
        Mat_VarFree(K_probe);
        chainsdp_model_t *sdp = read_sedumi_mat(matfp, NULL);
        Mat_Close(matfp);
        return sdp;
    }

    Mat_Rewind(matfp);
    matvar_t *root_struct = NULL;

    while ((root_struct = Mat_VarReadNext(matfp)) != NULL)
    {
        if (root_struct->class_type == MAT_C_STRUCT)
        {

            if (Mat_VarGetStructFieldByName(root_struct, "blk", 0))
            {
                LOG_DBG("[parser] MAT: SDPT3 fields in struct '%s'\n", root_struct->name);
                chainsdp_model_t *sdp = read_sdpt3_mat(matfp, root_struct);
                Mat_VarFree(root_struct);
                Mat_Close(matfp);
                return sdp;
            }
            else if (Mat_VarGetStructFieldByName(root_struct, "K", 0))
            {
                LOG_DBG("[parser] MAT: SeDuMi fields in struct '%s'\n", root_struct->name);
                chainsdp_model_t *sdp = read_sedumi_mat(matfp, root_struct);
                Mat_VarFree(root_struct);
                Mat_Close(matfp);
                return sdp;
            }
        }
        Mat_VarFree(root_struct);
    }

    fprintf(stderr, "[parser] error: the MAT file holds neither an SDPT3 nor a SeDuMi model\n");
    Mat_Close(matfp);
    return NULL;
}

chainsdp_model_t *handle_mat_from_memory(const char *original_filename, char *data, size_t size)
{
    const size_t length = strlen(original_filename);
    if (length <= 3 || strcmp(original_filename + length - 3, ".gz") != 0)
        return read_mat_smart(original_filename);

    /* matio reads files only. */
    char path[] = "/tmp/chainsdp-XXXXXX.mat";
    const int file = mkstemps(path, 4);
    if (file < 0)
    {
        fprintf(stderr, "[parser] error: cannot create a temporary file in /tmp\n");
        return NULL;
    }
    const int written = write(file, data, size) == (ssize_t)size;
    close(file);
    if (!written)
        fprintf(stderr, "[parser] error: cannot write a temporary file in /tmp\n");
    chainsdp_model_t *model = written ? read_mat_smart(path) : NULL;
    unlink(path);
    return model;
}

#else

chainsdp_model_t *read_mat_smart(const char *filename)
{
    (void)filename;
    fprintf(stderr,
            "[parser] error: this build reads no MAT files; install matio and configure with "
            "-DCHAINSDP_WITH_MATIO=ON\n");
    return NULL;
}
chainsdp_model_t *handle_mat_from_memory(const char *original_filename, char *data, size_t size)
{
    (void)original_filename;
    (void)data;
    (void)size;
    fprintf(stderr,
            "[parser] error: this build reads no MAT files; install matio and configure with "
            "-DCHAINSDP_WITH_MATIO=ON\n");
    return NULL;
}
#endif
