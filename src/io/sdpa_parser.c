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

#include "parser.h"
#include "utils.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct
{
    char *ptr;
    char *end;
} fast_scanner_t;

static inline void skip_junk(fast_scanner_t *s)
{
    while (s->ptr < s->end)
    {
        char c = *s->ptr;
        if (isspace(c) || c == ',' || c == '{' || c == '}' || c == '(' || c == ')' || c == '=' || c == ':')
        {
            s->ptr++;
            continue;
        }
        if (c == '"' || c == '*' || c == '#')
        {
            while (s->ptr < s->end && *s->ptr != '\n')
                s->ptr++;
            continue;
        }
        break;
    }
}

static inline int next_int(fast_scanner_t *s)
{
    skip_junk(s);
    if (s->ptr >= s->end)
        return 0;
    int val = 0, neg = 0;
    if (*s->ptr == '-')
    {
        neg = 1;
        s->ptr++;
    }
    else if (*s->ptr == '+')
    {
        s->ptr++;
    }

    if (s->ptr < s->end && !isdigit(*s->ptr))
    {
        s->ptr++;
        return 0;
    }

    while (s->ptr < s->end && isdigit(*s->ptr))
    {
        val = val * 10 + (*s->ptr - '0');
        s->ptr++;
    }
    return neg ? -val : val;
}

static inline double next_double(fast_scanner_t *s)
{
    skip_junk(s);
    if (s->ptr >= s->end)
        return 0.0;

    char buf[64];
    int len = 0;
    while (s->ptr < s->end && len < 63)
    {
        char c = *s->ptr;
        if (isspace(c) || c == ',' || c == '}' || c == '{' || c == '(' || c == ')')
            break;
        buf[len++] = c;
        s->ptr++;
    }
    buf[len] = '\0';

    char *next_ptr;
    return strtod(buf, &next_ptr);
}

/* An SDPA file states  max <F0, Y> s.t. <Fi, Y> = ci (i = 1..m), Y block diagonal PSD,  read as
 * min <C, X> s.t. <A_i, X> = b_i with C = -F0, A_i = Fi and b = c. A block of order -n (an LP block)
 * is diagonal: each of its n diagonal entries is a nonnegative variable, read as a PSD block of
 * order 1. The PSD blocks keep the file's block order, an LP block giving n consecutive ones. */
chainsdp_model_t *parse_sdpa_from_memory(char *data, size_t size)
{
    fast_scanner_t s = {data, data + size};
    chainsdp_model_t *sdp = (chainsdp_model_t *)calloc(1, sizeof(chainsdp_model_t));

    sdp->num_constraints = next_int(&s);
    int raw_n_blocks = next_int(&s);
    if (sdp->num_constraints <= 0 || raw_n_blocks <= 0)
    {
        fprintf(stderr, "[parser] error: invalid SDPA header: m=%d, nBlocks=%d\n", sdp->num_constraints, raw_n_blocks);
        free(sdp);
        return NULL;
    }

    /* The order of each file block, negative for an LP block, and its first PSD block. */
    int *raw_dims = (int *)safe_malloc(raw_n_blocks * sizeof(int));
    int *first_cone = (int *)safe_malloc(raw_n_blocks * sizeof(int));
    int n_cones = 0, n_lp_cones = 0;
    for (int i = 0; i < raw_n_blocks; i++)
    {
        raw_dims[i] = next_int(&s);
        first_cone[i] = n_cones;
        if (raw_dims[i] > 0)
        {
            n_cones++;
        }
        else
        {
            n_cones -= raw_dims[i];
            n_lp_cones -= raw_dims[i];
        }
    }

    sdp->num_psd_blocks = n_cones;
    sdp->psd_block_orders = (int *)safe_malloc((n_cones > 0 ? n_cones : 1) * sizeof(int));
    for (int i = 0; i < raw_n_blocks; i++)
    {
        if (raw_dims[i] > 0)
            sdp->psd_block_orders[first_cone[i]] = raw_dims[i];
        for (int j = 0; j < -raw_dims[i]; j++)
            sdp->psd_block_orders[first_cone[i] + j] = 1;
    }

    sdp->right_hand_side = (double *)safe_malloc(sdp->num_constraints * sizeof(double));
    for (int i = 0; i < sdp->num_constraints; i++)
    {
        sdp->right_hand_side[i] = next_double(&s);
    }

    char *data_start = s.ptr;
    int total_lines = 0;
    while (1)
    {
        skip_junk(&s);
        if (s.ptr >= s.end)
            break;
        for (int i = 0; i < 5; i++)
        {
            while (s.ptr < s.end && !isspace(*s.ptr) && *s.ptr != ',' && *s.ptr != '}')
                s.ptr++;
            skip_junk(&s);
        }
        total_lines++;
    }

    sdp->psd_constraints = (chainsdp_psd_constraint_t *)calloc(1, sizeof(chainsdp_psd_constraint_t));
    sdp->psd_objective = (chainsdp_psd_objective_t *)calloc(1, sizeof(chainsdp_psd_objective_t));

    sdp->psd_constraints->constraint_ind = (int *)safe_malloc(total_lines * sizeof(int));
    sdp->psd_constraints->block_ind = (int *)safe_malloc(total_lines * sizeof(int));
    sdp->psd_constraints->row_ind = (int *)safe_malloc(total_lines * sizeof(int));
    sdp->psd_constraints->col_ind = (int *)safe_malloc(total_lines * sizeof(int));
    sdp->psd_constraints->val = (double *)safe_malloc(total_lines * sizeof(double));

    sdp->psd_objective->block_ind = (int *)safe_malloc(total_lines * sizeof(int));
    sdp->psd_objective->row_ind = (int *)safe_malloc(total_lines * sizeof(int));
    sdp->psd_objective->col_ind = (int *)safe_malloc(total_lines * sizeof(int));
    sdp->psd_objective->val = (double *)safe_malloc(total_lines * sizeof(double));

    s.ptr = data_start;
    int c_count = 0, o_count = 0;

    while (s.ptr < s.end)
    {
        skip_junk(&s);
        if (s.ptr >= s.end)
            break;

        int mat_idx = next_int(&s);
        int block = next_int(&s) - 1; /* 0-based */
        int row = next_int(&s) - 1;
        int col = next_int(&s) - 1;
        double val = next_double(&s);

        if (block < 0 || block >= raw_n_blocks || raw_dims[block] == 0)
            continue;

        int cone = first_cone[block];
        if (raw_dims[block] < 0)
        {
            /* Entry (j, j) of an LP block: PSD block cone + j of order 1. */
            if (row != col || row < 0 || row >= -raw_dims[block])
            {
                fprintf(stderr,
                        "[parser] error: entry (%d, %d) of SDPA block %d is not on the diagonal of that LP block\n",
                        row + 1,
                        col + 1,
                        block + 1);
                chainsdp_model_free(sdp);
                sdp = NULL;
                break;
            }
            cone += row;
            row = col = 0;
        }

        if (mat_idx == 0)
        {
            sdp->psd_objective->block_ind[o_count] = cone;
            sdp->psd_objective->row_ind[o_count] = row;
            sdp->psd_objective->col_ind[o_count] = col;
            sdp->psd_objective->val[o_count] = -val;
            o_count++;
        }
        else
        {
            sdp->psd_constraints->constraint_ind[c_count] = mat_idx - 1;
            sdp->psd_constraints->block_ind[c_count] = cone;
            sdp->psd_constraints->row_ind[c_count] = row;
            sdp->psd_constraints->col_ind[c_count] = col;
            sdp->psd_constraints->val[c_count] = val;
            c_count++;
        }
    }

    free(raw_dims);
    free(first_cone);
    if (!sdp)
        return NULL;

    sdp->psd_constraint_nnz = c_count;
    sdp->psd_objective_nnz = o_count;

    LOG_DBG("[parser] SDPA: m=%d, PSD cones=%d, %d of them of order 1 from LP blocks\n",
            sdp->num_constraints,
            sdp->num_psd_blocks,
            n_lp_cones);
    LOG_DBG("[parser] SDPA nonzeros: A=%d, C=%d\n", sdp->psd_constraint_nnz, sdp->psd_objective_nnz);
    fflush(stdout);

    return sdp;
}
