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

#include "npz_reader.h"
#include "parser.h"
#include "utils.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The ChainSDP model file, arrays in an .npz container, with 0-based indices:
 *   tI_size  int (n_cones,)          PSD block orders
 *   b        float64 (m,)            right-hand side
 *   A        float64 (nnz_A, 5)      rows [constraint, block, col, row, value]
 *   C        float64 (nnz_C, 4)      optional, rows [block, col, row, value]
 *   c        numeric (lp_dim,)       optional, free-variable objective
 *   a        float64 (nnz_a, 3)      optional, rows [constraint, variable, value]
 *   n_cliques, cone_to_clique (n_cones,), constraint_to_clique (m,)
 *                                    optional chain metadata, stages or -1 (none,
 *                                    a border constraint)
 * Each A or C row is one value of a symmetric matrix, an off-diagonal stored
 * once; it is stored with row <= col as chainsdp_model_t expects. */

static int checked_vector_length(const npz_entry_t *entry, const char *name, int allow_empty, int *length)
{
    if (entry->n_dim != 1 || entry->shape[0] != entry->n_elements || entry->n_elements < (allow_empty ? 0 : 1) ||
        entry->n_elements > INT_MAX)
    {
        fprintf(stderr,
                "[parser] error: %s must be a %s1-D vector with length <= INT_MAX; "
                "got dim=%d shape[0]=%lld elements=%lld\n",
                name,
                allow_empty ? "" : "non-empty ",
                entry->n_dim,
                entry->shape[0],
                entry->n_elements);
        return 0;
    }
    *length = (int)entry->n_elements;
    return 1;
}

static int checked_table_rows(const npz_entry_t *entry, const char *name, int width, int *rows)
{
    if (entry->n_dim != 2 || entry->shape[0] < 0 || entry->shape[0] > INT_MAX || entry->shape[1] != width ||
        entry->n_elements != entry->shape[0] * (long long)width)
    {
        fprintf(stderr,
                "[parser] error: %s must have shape (nnz, %d), nnz <= INT_MAX; "
                "got dim=%d shape=(%lld,%lld) elements=%lld\n",
                name,
                width,
                entry->n_dim,
                entry->shape[0],
                entry->shape[1],
                entry->n_elements);
        return 0;
    }
    *rows = (int)entry->shape[0];
    return 1;
}

static int checked_vector_like_length(const npz_entry_t *entry, const char *name, int allow_empty, int *length)
{
    long long count = entry->n_elements;
    int shape_ok = (entry->n_dim == 1 && entry->shape[0] == count) ||
        (entry->n_dim == 2 && (entry->shape[0] == 1 || entry->shape[1] == 1) && entry->shape[0] >= 0 &&
         entry->shape[1] >= 0 && count == entry->shape[0] * entry->shape[1]);
    if (!shape_ok || count < (allow_empty ? 0 : 1) || count > INT_MAX)
    {
        fprintf(stderr,
                "[parser] error: %s must be a %svector or singleton-column/row matrix "
                "with length <= INT_MAX; got dim=%d shape=(%lld,%lld) "
                "elements=%lld\n",
                name,
                allow_empty ? "" : "non-empty ",
                entry->n_dim,
                entry->shape[0],
                entry->shape[1],
                count);
        return 0;
    }
    *length = (int)count;
    return 1;
}

static int decode_index(double value, int upper_bound, int *result)
{
    double integral = 0.0;
    if (!isfinite(value) || upper_bound <= 0 || value < 0.0 || value >= (double)upper_bound ||
        modf(value, &integral) != 0.0)
        return 0;
    *result = (int)integral;
    return 1;
}

chainsdp_model_t *read_model_npz(const char *filename)
{
    npz_archive_t *arc = npz_read(filename);
    if (!arc)
    {
        fprintf(stderr, "[parser] error: failed to read NPZ archive '%s'\n", filename);
        return NULL;
    }

    const npz_entry_t *e_tI = npz_find(arc, "tI_size");
    const npz_entry_t *e_b = npz_find(arc, "b");
    const npz_entry_t *e_A = npz_find(arc, "A");
    const npz_entry_t *e_C = npz_find(arc, "C");
    const npz_entry_t *e_c = npz_find(arc, "c");
    const npz_entry_t *e_a = npz_find(arc, "a");
    /* Optional chain metadata, for the STAGE Schur solver. */
    const npz_entry_t *e_c2c = npz_find(arc, "cone_to_clique");
    const npz_entry_t *e_ncl = npz_find(arc, "n_cliques");
    const npz_entry_t *e_constraint_c2c = npz_find(arc, "constraint_to_clique");

    if (!e_tI || !e_b || !e_A)
    {
        fprintf(stderr, "[parser] error: '%s' lacks one of the entries tI_size, b and A\n", filename);
        npz_free(arc);
        return NULL;
    }

    int n_cones = 0, m = 0, nnz_A = 0, nnz_C = 0, lp_dim = 0, nnz_a = 0;
    int *blk_dims = NULL;
    double *rhs = NULL;
    int *A_constr = NULL, *A_cone = NULL, *A_row = NULL, *A_col = NULL;
    double *A_val = NULL;
    int *C_cone = NULL, *C_row = NULL, *C_col = NULL;
    double *C_val = NULL;
    double *lp_obj = NULL;
    int *a_row = NULL, *a_col = NULL;
    double *a_val = NULL;
    int *cone_to_clique = NULL;
    int cone_n_cliques = 0;
    int *constraint_to_clique = NULL;
    int constraint_n_cliques = 0;

    /* PSD block orders */
    if (e_tI->dtype != NPY_DTYPE_I64 && e_tI->dtype != NPY_DTYPE_I32)
    {
        fprintf(stderr, "[parser] error: tI_size must be integer dtype\n");
        goto fail;
    }
    if (!checked_vector_length(e_tI, "tI_size", 1, &n_cones))
        goto fail;
    if (n_cones == INT_MAX)
    {
        fprintf(stderr, "[parser] error: tI_size length leaves no room for block offsets\n");
        goto fail;
    }
    blk_dims = n_cones > 0 ? (int *)safe_malloc((size_t)n_cones * sizeof(int)) : NULL;
    if (e_tI->dtype == NPY_DTYPE_I64)
    {
        const int64_t *src = (const int64_t *)e_tI->data;
        for (int k = 0; k < n_cones; k++)
        {
            if (src[k] <= 0 || src[k] > INT_MAX || src[k] > (int64_t)INT_MAX / src[k])
            {
                fprintf(stderr,
                        "[parser] error: tI_size[%d]=%lld is invalid or its dense block "
                        "size does not fit int\n",
                        k,
                        (long long)src[k]);
                goto fail;
            }
            blk_dims[k] = (int)src[k];
        }
    }
    else
    {
        const int32_t *src = (const int32_t *)e_tI->data;
        for (int k = 0; k < n_cones; k++)
        {
            if (src[k] <= 0 || src[k] > INT_MAX / src[k])
            {
                fprintf(stderr,
                        "[parser] error: tI_size[%d]=%d is invalid or its dense block "
                        "size does not fit int\n",
                        k,
                        src[k]);
                goto fail;
            }
            blk_dims[k] = src[k];
        }
    }

    /* right-hand side */
    if (e_b->dtype != NPY_DTYPE_F64)
    {
        fprintf(stderr, "[parser] error: b must be float64\n");
        goto fail;
    }
    if (!checked_vector_length(e_b, "b", 0, &m))
        goto fail;
    if (m == INT_MAX)
    {
        fprintf(stderr, "[parser] error: b length leaves no room for CSR row offsets\n");
        goto fail;
    }
    rhs = (double *)safe_malloc((size_t)m * sizeof(double));
    memcpy(rhs, e_b->data, (size_t)m * sizeof(double));
    for (int i = 0; i < m; i++)
    {
        if (!isfinite(rhs[i]))
        {
            fprintf(stderr, "[parser] error: b[%d] is not finite\n", i);
            goto fail;
        }
    }

    /* PSD constraint nnz (A) */
    if (e_A->dtype != NPY_DTYPE_F64)
    {
        fprintf(stderr, "[parser] error: A must be float64\n");
        goto fail;
    }
    if (!checked_table_rows(e_A, "A", 5, &nnz_A))
        goto fail;
    if (nnz_A > 0)
    {
        A_constr = (int *)safe_malloc((size_t)nnz_A * sizeof(int));
        A_cone = (int *)safe_malloc((size_t)nnz_A * sizeof(int));
        A_row = (int *)safe_malloc((size_t)nnz_A * sizeof(int));
        A_col = (int *)safe_malloc((size_t)nnz_A * sizeof(int));
        A_val = (double *)safe_malloc((size_t)nnz_A * sizeof(double));
    }
    const double *Asrc = (const double *)e_A->data;
    /* Shape (nnz, 5): element (i, k) is at i*5 + k in C order and at k*nnz + i
     * in Fortran order. */
    int A_fo = e_A->fortran_order;
    for (int i = 0; i < nnz_A; i++)
    {
        double v_cons, v_cone, v_col, v_row, v_val;
        if (A_fo)
        {
            v_cons = Asrc[0 * nnz_A + i];
            v_cone = Asrc[1 * nnz_A + i];
            v_col = Asrc[2 * nnz_A + i];
            v_row = Asrc[3 * nnz_A + i];
            v_val = Asrc[4 * nnz_A + i];
        }
        else
        {
            v_cons = Asrc[i * 5 + 0];
            v_cone = Asrc[i * 5 + 1];
            v_col = Asrc[i * 5 + 2];
            v_row = Asrc[i * 5 + 3];
            v_val = Asrc[i * 5 + 4];
        }
        int constr = 0, cone = 0, r = 0, c = 0;
        if (!decode_index(v_cons, m, &constr) || !decode_index(v_cone, n_cones, &cone))
        {
            fprintf(stderr,
                    "[parser] error: A[%d] has invalid constraint/cone index "
                    "(%.17g, %.17g)\n",
                    i,
                    v_cons,
                    v_cone);
            goto fail;
        }
        if (!decode_index(v_row, blk_dims[cone], &r) || !decode_index(v_col, blk_dims[cone], &c) || !isfinite(v_val))
        {
            fprintf(stderr,
                    "[parser] error: A[%d] has invalid row/col/value for cone %d "
                    "(%.17g, %.17g, %.17g)\n",
                    i,
                    cone,
                    v_row,
                    v_col,
                    v_val);
            goto fail;
        }
        if (r > c)
        {
            int t = r;
            r = c;
            c = t;
        }
        A_constr[i] = constr;
        A_cone[i] = cone;
        A_row[i] = r;
        A_col[i] = c;
        A_val[i] = v_val;
    }

    /* PSD objective nnz (C) */
    if (e_C)
    {
        if (e_C->dtype != NPY_DTYPE_F64)
        {
            fprintf(stderr, "[parser] error: C must be float64\n");
            goto fail;
        }
        if (!checked_table_rows(e_C, "C", 4, &nnz_C))
            goto fail;
        if (nnz_C > 0)
        {
            C_cone = (int *)safe_malloc((size_t)nnz_C * sizeof(int));
            C_row = (int *)safe_malloc((size_t)nnz_C * sizeof(int));
            C_col = (int *)safe_malloc((size_t)nnz_C * sizeof(int));
            C_val = (double *)safe_malloc((size_t)nnz_C * sizeof(double));
        }
        const double *Csrc = (const double *)e_C->data;
        int C_fo = e_C->fortran_order;
        for (int i = 0; i < nnz_C; i++)
        {
            double v_cone, v_col, v_row, v_val;
            if (C_fo)
            {
                v_cone = Csrc[0 * nnz_C + i];
                v_col = Csrc[1 * nnz_C + i];
                v_row = Csrc[2 * nnz_C + i];
                v_val = Csrc[3 * nnz_C + i];
            }
            else
            {
                v_cone = Csrc[i * 4 + 0];
                v_col = Csrc[i * 4 + 1];
                v_row = Csrc[i * 4 + 2];
                v_val = Csrc[i * 4 + 3];
            }
            int cone = 0, r = 0, c = 0;
            if (!decode_index(v_cone, n_cones, &cone) || !decode_index(v_row, blk_dims[cone], &r) ||
                !decode_index(v_col, blk_dims[cone], &c) || !isfinite(v_val))
            {
                fprintf(stderr,
                        "[parser] error: C[%d] has invalid cone/row/col/value "
                        "(%.17g, %.17g, %.17g, %.17g)\n",
                        i,
                        v_cone,
                        v_row,
                        v_col,
                        v_val);
                goto fail;
            }
            if (r > c)
            {
                int t = r;
                r = c;
                c = t;
            }
            C_cone[i] = cone;
            C_row[i] = r;
            C_col[i] = c;
            C_val[i] = v_val;
        }
    }

    /* Free-variable objective c. Without a PSD objective C the model is an SOS
     * problem that maximizes c'x, so c is negated for the minimizing solver; with
     * C, c is kept. c may have any numeric dtype (often uint8 0/1). */
    int negate_lp_obj = (e_c && !e_C);
    if (e_c)
    {
        if (!checked_vector_like_length(e_c, "c", 1, &lp_dim))
            goto fail;
        if (lp_dim > 0)
            lp_obj = (double *)safe_malloc((size_t)lp_dim * sizeof(double));
        switch (e_c->dtype)
        {
            case NPY_DTYPE_F64:
                if (lp_dim > 0)
                    memcpy(lp_obj, e_c->data, (size_t)lp_dim * sizeof(double));
                break;
            case NPY_DTYPE_F32:
            {
                const float *src = (const float *)e_c->data;
                for (int k = 0; k < lp_dim; k++)
                    lp_obj[k] = (double)src[k];
                break;
            }
            case NPY_DTYPE_I64:
            {
                const int64_t *src = (const int64_t *)e_c->data;
                for (int k = 0; k < lp_dim; k++)
                    lp_obj[k] = (double)src[k];
                break;
            }
            case NPY_DTYPE_I32:
            {
                const int32_t *src = (const int32_t *)e_c->data;
                for (int k = 0; k < lp_dim; k++)
                    lp_obj[k] = (double)src[k];
                break;
            }
            case NPY_DTYPE_U8:
            {
                const uint8_t *src = (const uint8_t *)e_c->data;
                for (int k = 0; k < lp_dim; k++)
                    lp_obj[k] = (double)src[k];
                break;
            }
            case NPY_DTYPE_I8:
            {
                const int8_t *src = (const int8_t *)e_c->data;
                for (int k = 0; k < lp_dim; k++)
                    lp_obj[k] = (double)src[k];
                break;
            }
            default:
                fprintf(stderr, "[parser] error: unsupported dtype for 'c'\n");
                goto fail;
        }
        for (int k = 0; k < lp_dim; k++)
        {
            if (!isfinite(lp_obj[k]))
            {
                fprintf(stderr, "[parser] error: c[%d] is not finite\n", k);
                goto fail;
            }
        }
        if (negate_lp_obj)
        {
            for (int k = 0; k < lp_dim; k++)
                lp_obj[k] = -lp_obj[k];
        }
    }

    /* LP constraint nnz (a) */
    if (e_a)
    {
        if (e_a->dtype != NPY_DTYPE_F64)
        {
            fprintf(stderr, "[parser] error: a must be float64\n");
            goto fail;
        }
        if (!checked_table_rows(e_a, "a", 3, &nnz_a))
            goto fail;
        if (nnz_a > 0)
        {
            a_row = (int *)safe_malloc((size_t)nnz_a * sizeof(int));
            a_col = (int *)safe_malloc((size_t)nnz_a * sizeof(int));
            a_val = (double *)safe_malloc((size_t)nnz_a * sizeof(double));
        }
        const double *asrc = (const double *)e_a->data;
        int a_fo = e_a->fortran_order;
        for (int i = 0; i < nnz_a; i++)
        {
            double v_cons, v_var, v_val;
            if (a_fo)
            {
                v_cons = asrc[0 * nnz_a + i];
                v_var = asrc[1 * nnz_a + i];
                v_val = asrc[2 * nnz_a + i];
            }
            else
            {
                v_cons = asrc[i * 3 + 0];
                v_var = asrc[i * 3 + 1];
                v_val = asrc[i * 3 + 2];
            }
            if (!decode_index(v_cons, m, &a_row[i]) || !decode_index(v_var, lp_dim, &a_col[i]) || !isfinite(v_val))
            {
                fprintf(stderr,
                        "[parser] error: a[%d] has invalid constraint/LP-var/value "
                        "(%.17g, %.17g, %.17g)\n",
                        i,
                        v_cons,
                        v_var,
                        v_val);
                goto fail;
            }
            a_val[i] = v_val;
        }
    }

    /* Optional cone-to-stage map, used to infer the PCR partition. A present map
     * must be valid: a truncated or out-of-range map would make the structured
     * solvers solve a different matrix. */
    if (e_c2c)
    {
        int metadata_len = 0;
        if (!e_ncl || (e_ncl->dtype != NPY_DTYPE_I64 && e_ncl->dtype != NPY_DTYPE_I32) ||
            !checked_vector_length(e_ncl, "n_cliques", 0, &metadata_len) || metadata_len != 1)
        {
            fprintf(stderr, "[parser] error: cone_to_clique requires scalar int32/int64 n_cliques\n");
            goto fail;
        }
        if (e_c2c->dtype != NPY_DTYPE_I64 && e_c2c->dtype != NPY_DTYPE_I32)
        {
            fprintf(stderr, "[parser] error: cone_to_clique must have int32 or int64 dtype\n");
            goto fail;
        }
        if (!checked_vector_length(e_c2c, "cone_to_clique", 1, &metadata_len) || metadata_len != n_cones)
        {
            fprintf(stderr, "[parser] error: cone_to_clique length %lld != n_cones %d\n", e_c2c->n_elements, n_cones);
            goto fail;
        }
        long long ncl_value = (e_ncl->dtype == NPY_DTYPE_I64) ? (long long)(*(const int64_t *)e_ncl->data)
                                                              : (long long)(*(const int32_t *)e_ncl->data);
        if (ncl_value <= 0 || ncl_value > INT_MAX)
        {
            fprintf(stderr, "[parser] error: n_cliques=%lld is invalid\n", ncl_value);
            goto fail;
        }
        cone_n_cliques = (int)ncl_value;
        cone_to_clique = n_cones > 0 ? (int *)safe_malloc((size_t)n_cones * sizeof(int)) : NULL;
        for (int k = 0; k < n_cones; k++)
        {
            long long value = (e_c2c->dtype == NPY_DTYPE_I64) ? (long long)((const int64_t *)e_c2c->data)[k]
                                                              : (long long)((const int32_t *)e_c2c->data)[k];
            if (value < -1 || value >= ncl_value)
            {
                fprintf(stderr,
                        "[parser] error: cone_to_clique[%d]=%lld outside "
                        "[-1, n_cliques=%lld)\n",
                        k,
                        value,
                        ncl_value);
                goto fail;
            }
            cone_to_clique[k] = (int)value;
        }
    }

    /* Optional constraint-to-stage map. A malformed dtype, length, clique count
     * or value rejects the archive. */
    if (e_constraint_c2c)
    {
        int metadata_len = 0;
        if (e_constraint_c2c->dtype != NPY_DTYPE_I64 && e_constraint_c2c->dtype != NPY_DTYPE_I32)
        {
            fprintf(stderr, "[parser] error: constraint_to_clique must have int32 or int64 dtype\n");
            goto fail;
        }
        if (!checked_vector_length(e_constraint_c2c, "constraint_to_clique", 1, &metadata_len) || metadata_len != m)
        {
            fprintf(
                stderr, "[parser] error: constraint_to_clique length %lld != m %d\n", e_constraint_c2c->n_elements, m);
            goto fail;
        }
        if (!e_ncl || (e_ncl->dtype != NPY_DTYPE_I64 && e_ncl->dtype != NPY_DTYPE_I32) ||
            !checked_vector_length(e_ncl, "n_cliques", 0, &metadata_len) || metadata_len != 1)
        {
            fprintf(stderr,
                    "[parser] error: constraint_to_clique requires scalar int32/int64 "
                    "n_cliques\n");
            goto fail;
        }
        long long ncl_value = (e_ncl->dtype == NPY_DTYPE_I64) ? (long long)(*(const int64_t *)e_ncl->data)
                                                              : (long long)(*(const int32_t *)e_ncl->data);
        if (ncl_value <= 0 || ncl_value > INT_MAX)
        {
            fprintf(stderr, "[parser] error: n_cliques=%lld is invalid for constraint_to_clique\n", ncl_value);
            goto fail;
        }
        constraint_n_cliques = (int)ncl_value;
        constraint_to_clique = (int *)safe_malloc((size_t)m * sizeof(int));
        for (int i = 0; i < m; i++)
        {
            long long value = (e_constraint_c2c->dtype == NPY_DTYPE_I64)
                ? (long long)((const int64_t *)e_constraint_c2c->data)[i]
                : (long long)((const int32_t *)e_constraint_c2c->data)[i];
            if (value < -1 || value >= ncl_value)
            {
                fprintf(stderr,
                        "[parser] error: constraint_to_clique[%d]=%lld outside "
                        "[-1, n_cliques=%lld)\n",
                        i,
                        value,
                        ncl_value);
                goto fail;
            }
            constraint_to_clique[i] = (int)value;
        }
    }

    /* Assemble chainsdp_model_t */
    chainsdp_model_t *sdp = (chainsdp_model_t *)safe_calloc(1, sizeof(chainsdp_model_t));
    sdp->num_constraints = m;
    sdp->num_psd_blocks = n_cones;
    sdp->psd_block_orders = blk_dims;
    sdp->right_hand_side = rhs;
    sdp->num_free = lp_dim;

    sdp->psd_constraint_nnz = (int)nnz_A;
    sdp->psd_constraints = (chainsdp_psd_constraint_t *)safe_malloc(sizeof(chainsdp_psd_constraint_t));
    sdp->psd_constraints->constraint_ind = A_constr;
    sdp->psd_constraints->block_ind = A_cone;
    sdp->psd_constraints->row_ind = A_row;
    sdp->psd_constraints->col_ind = A_col;
    sdp->psd_constraints->val = A_val;

    sdp->psd_objective_nnz = (int)nnz_C;
    if (nnz_C > 0)
    {
        sdp->psd_objective = (chainsdp_psd_objective_t *)safe_malloc(sizeof(chainsdp_psd_objective_t));
        sdp->psd_objective->block_ind = C_cone;
        sdp->psd_objective->row_ind = C_row;
        sdp->psd_objective->col_ind = C_col;
        sdp->psd_objective->val = C_val;
    }
    else
    {
        sdp->psd_objective = NULL;
    }

    sdp->free_objective = lp_obj;

    sdp->free_constraint_nnz = (int)nnz_a;
    if (nnz_a > 0)
    {
        sdp->free_constraints = (chainsdp_free_constraint_t *)safe_malloc(sizeof(chainsdp_free_constraint_t));
        sdp->free_constraints->row_ind = a_row;
        sdp->free_constraints->col_ind = a_col;
        sdp->free_constraints->val = a_val;
    }
    else
    {
        sdp->free_constraints = NULL;
    }

    /* Chain metadata; both maps take their stage count from n_cliques. */
    sdp->num_stages = constraint_to_clique ? constraint_n_cliques : cone_n_cliques;
    sdp->block_stage = cone_to_clique;
    sdp->constraint_stage = constraint_to_clique;
    if (sdp->block_stage)
        LOG_DBG("[parser] cone_to_clique present, n_cliques=%d\n", sdp->num_stages);
    if (sdp->constraint_stage)
        LOG_DBG("[parser] constraint_to_clique present (m=%d)\n", m);

    LOG_DBG("[parser] %s: cones=%d  m=%d  lp_dim=%d  "
            "nnz_A=%d  nnz_C=%d  nnz_a=%d\n",
            filename,
            n_cones,
            m,
            lp_dim,
            nnz_A,
            nnz_C,
            nnz_a);

    npz_free(arc);
    return sdp;

fail:
    free(blk_dims);
    free(rhs);
    free(A_constr);
    free(A_cone);
    free(A_row);
    free(A_col);
    free(A_val);
    free(C_cone);
    free(C_row);
    free(C_col);
    free(C_val);
    free(lp_obj);
    free(a_row);
    free(a_col);
    free(a_val);
    free(cone_to_clique);
    free(constraint_to_clique);
    npz_free(arc);
    return NULL;
}
