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

#include "ipm_schur.h"
#include "ipm_chol.h"
#include "parameters.h"
#include "schur_pattern.h"
#include "utils.h"
#include "wall_clock.h"
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Per-cone restriction: the constraints touching this cone and their svec
 * entries within the cone, stored CSR over local constraint index. */
typedef struct
{
    int n;       /* PSD matrix dim (svec block) */
    int len;     /* svec length */
    int offset;  /* offset in the stacked vector */
    int ncon;    /* number of constraints touching this cone */
    int *con;    /* [ncon] global constraint (row) id */
    int *rowptr; /* [ncon+1] into (lcol,val) */
    int *lcol;   /* local svec column index */
    double *val; /* value */
} cone_restr_t;

struct ipm_schur_s
{
    int m, nd;
    int n_psd;
    cone_restr_t *psd; /* [n_psd] */

    /* SOC diagonal part: per free-var coordinate, constraints touching it. We
     * store the SOC's A restricted as CSC over free-var coords. */
    int soc_idx; /* cone index, -1 if none */
    int soc_offset;
    int soc_n; /* num_free + 1 */
    /* CSC of A over SOC coords (coord local index 1..num_free; 0 unused): for each
     * coord, the list of (constraint, value). */
    int *fv_colptr; /* [soc_n+1] */
    int *fv_row;    /* constraint id */
    double *fv_val;

    /* H upper-tri CSC pattern + values */
    int n; /* = m */
    int *Hp, *Hi;
    double *Hx;
    int Hnnz;
    int *diagpos; /* [m] CSC index of each diagonal entry */
    sparse_chol_t *chol;

    /* SMW rank-1 */
    double *u;             /* [m] */
    double *Hinv_u;        /* [m] */
    double denom;          /* 1 + u' H^-1 u */
    double ir_applied_reg; /* private actual base shift for optional original-system IR */

    /* per-thread scratch for the OpenMP-parallel assembly (one slab per thread) */
    int nthreads;
    int max_n, max_len;
    double *gbuf_t;        /* [nthreads * max_len] dense a_b */
    double *gbuf2_t;       /* [nthreads * max_len] g_b = W^2 a_b */
    double *m1_t;          /* [nthreads * max_n^2] */
    double *m2_t;          /* [nthreads * max_n^2] */
    size_t max_pairs;      /* maximum p*(p+1)/2 for one PSD cone */
    double *pair_values_t; /* [nthreads * max_pairs] ordered scatter scratch */
    int *pair_positions_t; /* matching Hx indices; NULL selects serial fallback */
    /* Fixed PSD scatter plan.  Slots have (cone,b,a) order; each Hx row owns a
     * stable list of those slots, so parallel reduction preserves that order. */
    size_t *scatter_offsets; /* [n_psd+1] cone's first contribution slot */
    int *scatter_ptr;        /* [Hnnz+1] source CSR indexed by Hx position */
    int *scatter_sources;    /* increasing slots in each row */
    double *scatter_values;  /* disjoint cone output, by slot */
    int *psd_kc;             /* [n_psd] original cone index of each PSD slot */
    double *w1;              /* [m] solve scratch */
};

/* binary search position of row r in column c of H (upper tri, r<=c). */
static int Hpos(const ipm_schur_t *S, int r, int c)
{
    int lo = S->Hp[c], hi = S->Hp[c + 1] - 1;
    while (lo <= hi)
    {
        int mid = lo + (hi - lo) / 2;
        if (S->Hi[mid] == r)
            return mid;
        if (S->Hi[mid] < r)
            lo = mid + 1;
        else
            hi = mid - 1;
    }
    return -1; /* not in pattern (shouldn't happen) */
}

/* Find the next row in a sorted CSC column. Nearby rows are common when
 * assembling a cone clique. Bound the scan so a long gap stays logarithmic. */
static inline int schur_next_row(const int *rows, int first, int end, int row)
{
    const int scan_end = end - first < 4 ? end : first + 4;
    for (; first < scan_end; ++first)
    {
        if (rows[first] >= row)
            return first;
    }
    while (first < end)
    {
        const int mid = first + (end - first) / 2;
        if (rows[mid] < row)
            first = mid + 1;
        else
            end = mid;
    }
    return first;
}

/* Fixed scatter plan, built at setup within CHAINSDP_CPU_SCHUR_WORKSPACE_BYTES
 * (the temporary cursor included). Every size is checked before allocation; on
 * any failure the caller uses the ordered scatter instead. */
static int schur_setup_scatter_plan(ipm_schur_t *S)
{
    if (S->n_psd <= 0 || S->Hnnz < 0)
        return 0;
    size_t offset_count = (size_t)S->n_psd + 1;
    size_t row_count = (size_t)S->Hnnz + 1;
    if (offset_count > CHAINSDP_CPU_SCHUR_WORKSPACE_BYTES / sizeof(size_t) ||
        row_count > CHAINSDP_CPU_SCHUR_WORKSPACE_BYTES / sizeof(int))
        return 0;
    size_t bytes = offset_count * sizeof(size_t);
    if (row_count > (CHAINSDP_CPU_SCHUR_WORKSPACE_BYTES - bytes) / sizeof(int))
        return 0;
    bytes += row_count * sizeof(int);
    if ((size_t)S->Hnnz > (CHAINSDP_CPU_SCHUR_WORKSPACE_BYTES - bytes) / sizeof(int))
        return 0;
    bytes += (size_t)S->Hnnz * sizeof(int); /* construction cursor */
    size_t total = 0;
    for (int k = 0; k < S->n_psd; ++k)
    {
        if (S->psd[k].ncon < 0)
            return 0;
        size_t a = (size_t)S->psd[k].ncon, b = a + 1;
        if (a & 1)
            b /= 2;
        else
            a /= 2;
        if (b && a > SIZE_MAX / b)
            return 0;
        size_t count = a * b;
        if (count > (size_t)INT_MAX - total)
            return 0;
        total += count;
    }
    const size_t slot_bytes = sizeof(double) + sizeof(int);
    if (!total || total > (CHAINSDP_CPU_SCHUR_WORKSPACE_BYTES - bytes) / slot_bytes)
        return 0;
    size_t *offsets = malloc(offset_count * sizeof(size_t));
    int *ptr = calloc(row_count, sizeof(int));
    int *sources = malloc(total * sizeof(int));
    double *values = malloc(total * sizeof(double));
    int *cursor = malloc((size_t)S->Hnnz * sizeof(int));
    if (!offsets || !ptr || !sources || !values || !cursor)
        goto fail;
    size_t slot = 0;
    for (int k = 0; k < S->n_psd; ++k)
    {
        const cone_restr_t *cr = &S->psd[k];
        offsets[k] = slot;
        for (int b = 0; b < cr->ncon; ++b)
        {
            int cb = cr->con[b];
            for (int a = 0; a <= b; ++a)
            {
                int ca = cr->con[a];
                int pos = Hpos(S, ca < cb ? ca : cb, ca < cb ? cb : ca);
                if (pos < 0)
                    goto fail;
                ptr[pos + 1]++;
                slot++;
            }
        }
    }
    offsets[S->n_psd] = slot;
    if (slot != total)
        goto fail;
    for (int pos = 0; pos < S->Hnnz; ++pos)
    {
        ptr[pos + 1] += ptr[pos];
        cursor[pos] = ptr[pos];
    }
    /* Scan in global slot order rather than sorting by worker or cone size. */
    slot = 0;
    for (int k = 0; k < S->n_psd; ++k)
    {
        const cone_restr_t *cr = &S->psd[k];
        for (int b = 0; b < cr->ncon; ++b)
        {
            int cb = cr->con[b];
            for (int a = 0; a <= b; ++a)
            {
                int ca = cr->con[a];
                int pos = Hpos(S, ca < cb ? ca : cb, ca < cb ? cb : ca);
                if (pos < 0)
                    goto fail;
                sources[cursor[pos]++] = (int)slot++;
            }
        }
    }
    free(cursor);
    S->scatter_offsets = offsets;
    S->scatter_ptr = ptr;
    S->scatter_sources = sources;
    S->scatter_values = values;
    return 1;
fail:
    free(offsets);
    free(ptr);
    free(sources);
    free(values);
    free(cursor);
    return 0;
}

ipm_schur_t *schur_setup(const ipm_problem_t *P)
{
    ipm_schur_t *S = (ipm_schur_t *)safe_calloc(1, sizeof(ipm_schur_t));
    int m = P->m;
    S->m = m;
    S->nd = P->total_dim;
    S->n = m;

    /* count PSD cones, find SOC */
    S->n_psd = 0;
    S->soc_idx = -1;
    for (int k = 0; k < P->n_cones; k++)
    {
        if (P->cones[k].kind == IPM_CONE_PSD)
            S->n_psd++;
        else
        {
            S->soc_idx = k;
            S->soc_offset = P->cones[k].offset;
            S->soc_n = P->cones[k].n;
        }
    }
    S->psd = (cone_restr_t *)safe_calloc((size_t)(S->n_psd > 0 ? S->n_psd : 1), sizeof(cone_restr_t));

    /* cone offset bounds for locating a column's cone */
    /* Build per-PSD-cone restriction by scanning A (CSR). */
    const chainsdp_csr_matrix_t *A = P->A;

    /* Count the entries and constraints of each PSD cone, binning each entry of A
     * to its cone by binary search over the cone offsets (not O(nnz * ncones)). */
    int ncones = P->n_cones;
    int *coff = (int *)safe_malloc((size_t)(ncones + 1) * sizeof(int));
    for (int k = 0; k < ncones; k++)
        coff[k] = P->cones[k].offset;
    coff[ncones] = P->total_dim;

    /* map cone index -> psd slot (or -1 if SOC) */
    int *psd_slot = (int *)safe_malloc((size_t)ncones * sizeof(int));
    {
        int sl = 0;
        for (int k = 0; k < ncones; k++)
            psd_slot[k] = (P->cones[k].kind == IPM_CONE_PSD) ? sl++ : -1;
    }
    for (int k = 0; k < ncones; k++)
    {
        if (psd_slot[k] < 0)
            continue;
        cone_restr_t *cr = &S->psd[psd_slot[k]];
        cr->n = P->cones[k].n;
        cr->len = P->cones[k].len;
        cr->offset = P->cones[k].offset;
    }

    /* Per cone, collect COO (constraint, local svec col, val), then group into
     * CSR. Sizes obtained by a counting pass. */
    int *cone_nnz = (int *)safe_calloc((size_t)ncones, sizeof(int));
    for (int i = 0; i < m; i++)
    {
        for (int p = A->row_ptr[i]; p < A->row_ptr[i + 1]; p++)
        {
            int col = A->col_ind[p];
            /* find cone via binary search over coff */
            int lo = 0, hi = ncones - 1, kc = 0;
            while (lo <= hi)
            {
                int mid = lo + (hi - lo) / 2;
                if (col < coff[mid])
                    hi = mid - 1;
                else if (col >= coff[mid + 1])
                    lo = mid + 1;
                else
                {
                    kc = mid;
                    break;
                }
            }
            cone_nnz[kc]++;
        }
    }

    /* allocate per-PSD-cone COO buffers */
    int **coo_con = (int **)safe_calloc((size_t)ncones, sizeof(int *));
    int **coo_lcol = (int **)safe_calloc((size_t)ncones, sizeof(int *));
    double **coo_val = (double **)safe_calloc((size_t)ncones, sizeof(double *));
    int *coo_fill = (int *)safe_calloc((size_t)ncones, sizeof(int));
    for (int k = 0; k < ncones; k++)
    {
        if (psd_slot[k] < 0)
            continue;
        coo_con[k] = (int *)safe_malloc((size_t)(cone_nnz[k] > 0 ? cone_nnz[k] : 1) * sizeof(int));
        coo_lcol[k] = (int *)safe_malloc((size_t)(cone_nnz[k] > 0 ? cone_nnz[k] : 1) * sizeof(int));
        coo_val[k] = (double *)safe_malloc((size_t)(cone_nnz[k] > 0 ? cone_nnz[k] : 1) * sizeof(double));
    }
    /* SOC free-var COO (per coord via CSC build later); collect (coord, con, val) */
    int soc_nnz = 0;
    for (int i = 0; i < m; i++)
        for (int p = A->row_ptr[i]; p < A->row_ptr[i + 1]; p++)
        {
            int col = A->col_ind[p];
            if (S->soc_idx >= 0 && col >= S->soc_offset && col < S->soc_offset + S->soc_n)
                soc_nnz++;
        }
    int *soc_coord = (int *)safe_malloc((size_t)(soc_nnz > 0 ? soc_nnz : 1) * sizeof(int));
    int *soc_con = (int *)safe_malloc((size_t)(soc_nnz > 0 ? soc_nnz : 1) * sizeof(int));
    double *soc_val = (double *)safe_malloc((size_t)(soc_nnz > 0 ? soc_nnz : 1) * sizeof(double));
    int soc_fill = 0;

    /* Pass 2: fill COO (A is row-major, so naturally grouped by constraint i and
     * increasing). */
    for (int i = 0; i < m; i++)
    {
        for (int p = A->row_ptr[i]; p < A->row_ptr[i + 1]; p++)
        {
            int col = A->col_ind[p];
            double v = A->val[p];
            int lo = 0, hi = ncones - 1, kc = 0;
            while (lo <= hi)
            {
                int mid = lo + (hi - lo) / 2;
                if (col < coff[mid])
                    hi = mid - 1;
                else if (col >= coff[mid + 1])
                    lo = mid + 1;
                else
                {
                    kc = mid;
                    break;
                }
            }
            if (psd_slot[kc] >= 0)
            {
                int f = coo_fill[kc]++;
                coo_con[kc][f] = i;
                coo_lcol[kc][f] = col - coff[kc];
                coo_val[kc][f] = v;
            }
            else
            {                                              /* SOC */
                soc_coord[soc_fill] = col - S->soc_offset; /* 0..soc_n-1 */
                soc_con[soc_fill] = i;
                soc_val[soc_fill] = v;
                soc_fill++;
            }
        }
    }

    /* Build per-PSD-cone CSR (rows = distinct constraints, in increasing order
     * since A is row-major the COO is already grouped by constraint). */
    for (int k = 0; k < ncones; k++)
    {
        if (psd_slot[k] < 0)
            continue;
        cone_restr_t *cr = &S->psd[psd_slot[k]];
        int nz = coo_fill[k];
        /* distinct constraints */
        int ncon = 0;
        for (int t = 0; t < nz; t++)
            if (t == 0 || coo_con[k][t] != coo_con[k][t - 1])
                ncon++;
        cr->ncon = ncon;
        cr->con = (int *)safe_malloc((size_t)(ncon > 0 ? ncon : 1) * sizeof(int));
        cr->rowptr = (int *)safe_malloc((size_t)(ncon + 1) * sizeof(int));
        cr->lcol = (int *)safe_malloc((size_t)(nz > 0 ? nz : 1) * sizeof(int));
        cr->val = (double *)safe_malloc((size_t)(nz > 0 ? nz : 1) * sizeof(double));
        int ci = -1;
        cr->rowptr[0] = 0;
        for (int t = 0; t < nz; t++)
        {
            if (t == 0 || coo_con[k][t] != coo_con[k][t - 1])
            {
                ci++;
                cr->con[ci] = coo_con[k][t];
                cr->rowptr[ci] = t;
            }
            cr->lcol[t] = coo_lcol[k][t];
            cr->val[t] = coo_val[k][t];
        }
        cr->rowptr[ncon] = nz;
        free(coo_con[k]);
        free(coo_lcol[k]);
        free(coo_val[k]);
    }
    free(coo_con);
    free(coo_lcol);
    free(coo_val);
    free(coo_fill);
    free(cone_nnz);

    /* Build SOC free-var CSC over coords. */
    S->fv_colptr = (int *)safe_calloc((size_t)(S->soc_n + 1), sizeof(int));
    S->fv_row = (int *)safe_malloc((size_t)(soc_fill > 0 ? soc_fill : 1) * sizeof(int));
    S->fv_val = (double *)safe_malloc((size_t)(soc_fill > 0 ? soc_fill : 1) * sizeof(double));
    for (int t = 0; t < soc_fill; t++)
        S->fv_colptr[soc_coord[t] + 1]++;
    for (int c = 0; c < S->soc_n; c++)
        S->fv_colptr[c + 1] += S->fv_colptr[c];
    {
        int *fp = (int *)safe_malloc((size_t)S->soc_n * sizeof(int));
        memcpy(fp, S->fv_colptr, (size_t)S->soc_n * sizeof(int));
        for (int t = 0; t < soc_fill; t++)
        {
            int c = soc_coord[t];
            int d = fp[c]++;
            S->fv_row[d] = soc_con[t];
            S->fv_val[d] = soc_val[t];
        }
        free(fp);
    }
    free(soc_coord);
    free(soc_con);
    free(soc_val);
    free(coff);
    free(psd_slot);

    /* ---- The upper triangle of H by columns: that of the lower one by rows ---- */
    {
        schur_clique_t *cliques = safe_malloc(((size_t)S->n_psd + (size_t)S->soc_n + 1) * sizeof(schur_clique_t));
        for (int k = 0; k < S->n_psd; k++)
            cliques[k] = (schur_clique_t){S->psd[k].con, S->psd[k].ncon};
        for (int c = 0; c < S->soc_n; c++)
            cliques[S->n_psd + c] =
                (schur_clique_t){S->fv_row + S->fv_colptr[c], S->fv_colptr[c + 1] - S->fv_colptr[c]};
        S->Hnnz = schur_pattern(m, cliques, S->n_psd + S->soc_n, SCHUR_LOWER, &S->Hp, &S->Hi);
        free(cliques);
        if (S->Hnnz < 0)
        {
            fprintf(stderr, "[schur] error: the Schur matrix has too many entries for the memory or for an int\n");
            schur_free(S);
            return NULL;
        }
        S->Hx = (double *)safe_calloc((size_t)S->Hnnz + 1, sizeof(double));
    }

    S->chol = schol_analyze(m, S->Hp, S->Hi);

    /* cache diagonal positions */
    S->diagpos = (int *)safe_malloc((size_t)(m > 0 ? m : 1) * sizeof(int));
    for (int c = 0; c < m; c++)
        S->diagpos[c] = Hpos(S, c, c);

    /* scratch */
    S->max_n = 1;
    S->max_len = 1;
    for (int k = 0; k < S->n_psd; k++)
    {
        if (S->psd[k].n > S->max_n)
            S->max_n = S->psd[k].n;
        if (S->psd[k].len > S->max_len)
            S->max_len = S->psd[k].len;
    }
    /* map each PSD slot to its original cone index (for the scaling W lookup) */
    S->psd_kc = (int *)safe_malloc((size_t)(S->n_psd > 0 ? S->n_psd : 1) * sizeof(int));
    {
        int pk = 0;
        for (int kc = 0; kc < P->n_cones; kc++)
            if (P->cones[kc].kind == IPM_CONE_PSD)
                S->psd_kc[pk++] = kc;
    }
    S->nthreads = omp_get_max_threads();
    if (S->nthreads < 1)
        S->nthreads = 1;
    size_t nt = (size_t)S->nthreads;
    S->gbuf_t = (double *)safe_malloc(nt * (size_t)S->max_len * sizeof(double));
    S->gbuf2_t = (double *)safe_malloc(nt * (size_t)S->max_len * sizeof(double));
    S->m1_t = (double *)safe_malloc(nt * (size_t)S->max_n * S->max_n * sizeof(double));
    S->m2_t = (double *)safe_malloc(nt * (size_t)S->max_n * S->max_n * sizeof(double));
    /* Optional bounded scratch: compute each cone independently in parallel,
     * then scatter its contributions in cone order.  Divide before multiplying
     * to avoid overflow in the triangular count.  Allocation failure falls back
     * to the same cone-order calculation with one assembly worker. */
    int pair_count_ok = 1;
    for (int k = 0; k < S->n_psd; ++k)
    {
        size_t a = (size_t)S->psd[k].ncon, b = a + 1;
        if (a & 1)
            b /= 2;
        else
            a /= 2;
        if (b && a > SIZE_MAX / b)
        {
            pair_count_ok = 0;
            break;
        }
        size_t pairs = a * b;
        if (pairs > S->max_pairs)
            S->max_pairs = pairs;
    }
    const size_t pair_bytes = sizeof(double) + sizeof(int);
    /* Prefer the scatter plan. Allocate the per-thread ordered-scatter buffers
     * only when the plan cannot be built, so the two are never live together. */
    const int have_scatter_plan = schur_setup_scatter_plan(S);
    if (!have_scatter_plan && pair_count_ok && S->max_pairs && S->max_pairs <= SIZE_MAX / nt / pair_bytes &&
        S->max_pairs * nt * pair_bytes <= CHAINSDP_CPU_SCHUR_WORKSPACE_BYTES)
    {
        size_t count = nt * S->max_pairs;
        S->pair_values_t = (double *)malloc(count * sizeof(double));
        S->pair_positions_t = (int *)malloc(count * sizeof(int));
        if (!S->pair_values_t || !S->pair_positions_t)
        {
            free(S->pair_values_t);
            free(S->pair_positions_t);
            S->pair_values_t = NULL;
            S->pair_positions_t = NULL;
        }
    }
    S->u = (double *)safe_calloc((size_t)m, sizeof(double));
    S->Hinv_u = (double *)safe_malloc((size_t)m * sizeof(double));
    S->w1 = (double *)safe_malloc((size_t)m * sizeof(double));
    return S;
}

/* W^2 applied to one PSD cone's svec sub-vector (dense over the cone). */
static void psd_WtW_vec(int n, const double *W, const double *v, double *out, double *m1, double *m2)
{
    ipm_svec_to_mat(n, v, m1);
    double one = 1.0, zero = 0.0;
    dgemm_("N", "N", &n, &n, &n, &one, W, &n, m1, &n, &zero, m2, &n);
    dgemm_("N", "N", &n, &n, &n, &one, m2, &n, W, &n, &zero, m1, &n);
    ipm_mat_to_svec(n, m1, out);
}

static void psd_scaled_row(const cone_restr_t *cr, int b, const double *W, double *a, double *g, double *m1, double *m2)
{
    const int start = cr->rowptr[b], end = cr->rowptr[b + 1];
    for (int e = 0; e < cr->len; ++e)
        a[e] = 0.0;
    for (int e = start; e < end; ++e)
        a[cr->lcol[e]] = cr->val[e];
    psd_WtW_vec(cr->n, W, a, g, m1, m2);
}

double g_schur_t_assemble = 0, g_schur_t_chol = 0;
int g_schur_nfac = 0;

int schur_factor(ipm_schur_t *S, const ipm_problem_t *P, const ipm_scaling_t *sc)
{
    (void)P;
    int m = S->m;
    double _ta = chainsdp_wall_seconds();
    for (int t = 0; t < S->Hnnz; t++)
        S->Hx[t] = 0.0;

    /* PSD cones: for each, gather a dense g_t = W^2(a_t) per touching constraint,
     * then H[con_s,con_t] += <a_s, g_t>. */
    /* PSD slots are in cone order and sc->cones aligns with P->cones, so psd_kc
     * gives the scaling W of each slot. */
    /* Cones are computed in parallel. Each worker buffers its cone's
     * contributions, which are added in fixed (cone, b, a) order so that Hx does
     * not depend on thread timing. */
    int maxn2 = S->max_n * S->max_n, maxlen = S->max_len;
    if (S->scatter_values)
    {
#pragma omp parallel for schedule(dynamic, 1) num_threads(S->nthreads)
        for (int pk = 0; pk < S->n_psd; ++pk)
        {
            int tid = omp_get_thread_num();
            const cone_restr_t *cr = &S->psd[pk];
            const double *W = sc->cones[S->psd_kc[pk]].W;
            int p = cr->ncon;
            double *adense = S->gbuf_t + (size_t)tid * maxlen;
            double *gb2 = S->gbuf2_t + (size_t)tid * maxlen;
            double *m1 = S->m1_t + (size_t)tid * maxn2;
            double *m2 = S->m2_t + (size_t)tid * maxn2;
            size_t slot = S->scatter_offsets[pk];
            for (int b = 0; b < p; ++b)
            {
                psd_scaled_row(cr, b, W, adense, gb2, m1, m2);
                for (int a = 0; a <= b; ++a)
                {
                    double dotv = 0.0;
                    for (int e = cr->rowptr[a]; e < cr->rowptr[a + 1]; ++e)
                        dotv += cr->val[e] * gb2[cr->lcol[e]];
                    S->scatter_values[slot++] = dotv;
                }
            }
        }
        /* Each output position has one owner and sums its sources in cone order,
         * skipping zeros like the ordered scatter below. */
#pragma omp parallel for schedule(static) num_threads(S->nthreads)
        for (int pos = 0; pos < S->Hnnz; ++pos)
        {
            double value = 0.0;
            for (int q = S->scatter_ptr[pos]; q < S->scatter_ptr[pos + 1]; ++q)
            {
                const double contribution = S->scatter_values[S->scatter_sources[q]];
                if (contribution != 0.0)
                    value += contribution;
            }
            S->Hx[pos] = value;
        }
    }
    else
    {
#pragma omp parallel for ordered schedule(dynamic, 1) num_threads(S -> nthreads) if (S->pair_values_t != NULL)
        for (int pk = 0; pk < S->n_psd; pk++)
        {
            int tid = omp_get_thread_num();
            cone_restr_t *cr = &S->psd[pk];
            const double *W = sc->cones[S->psd_kc[pk]].W;
            int p = cr->ncon;
            double *adense = S->gbuf_t + (size_t)tid * maxlen;
            double *gb2 = S->gbuf2_t + (size_t)tid * maxlen;
            double *m1 = S->m1_t + (size_t)tid * maxn2;
            double *m2 = S->m2_t + (size_t)tid * maxn2;
            double *pair_values = S->pair_values_t ? S->pair_values_t + (size_t)tid * S->max_pairs : NULL;
            int *pair_positions = S->pair_positions_t ? S->pair_positions_t + (size_t)tid * S->max_pairs : NULL;
            size_t pair_count = 0;
            for (int b = 0; b < p; b++)
            {
                psd_scaled_row(cr, b, W, adense, gb2, m1, m2);
                int cb = cr->con[b];
                /* con[] is strictly increasing, so all a2 <= b use column cb and
                 * visit its rows in ascending order. */
                int next = S->Hp[cb];
                const int end = S->Hp[cb + 1];
                for (int a2 = 0; a2 <= b; a2++)
                {
                    int ca = cr->con[a2];
                    double dotv = 0.0;
                    for (int e = cr->rowptr[a2]; e < cr->rowptr[a2 + 1]; e++)
                        dotv += cr->val[e] * gb2[cr->lcol[e]];
                    if (dotv == 0.0)
                        continue;
                    next = schur_next_row(S->Hi, next, end, ca);
                    if (next < end && S->Hi[next] == ca)
                    {
                        const int pos = next++;
                        if (pair_values)
                        {
                            pair_values[pair_count] = dotv;
                            pair_positions[pair_count++] = pos;
                        }
                        else
                        {
                            /* The parallel region's if-clause gives this path one worker. */
                            S->Hx[pos] += dotv;
                        }
                    }
                }
            }
#pragma omp ordered
            {
                for (size_t q = 0; q < pair_count; ++q)
                    S->Hx[pair_positions[q]] += pair_values[q];
            }
        }
    }

    /* SOC diagonal part: soc_scale * sum_coord (col)(col)'. */
    if (S->soc_idx >= 0)
    {
        double scale = sc->cones[S->soc_idx].soc_scale;
        for (int c = 0; c < S->soc_n; c++)
        {
            int s0 = S->fv_colptr[c], s1 = S->fv_colptr[c + 1];
            for (int b = s0; b < s1; b++)
            {
                int cb = S->fv_row[b];
                double vb = S->fv_val[b];
                for (int a2 = s0; a2 <= b; a2++)
                {
                    int ca = S->fv_row[a2];
                    double va = S->fv_val[a2];
                    double contrib = scale * va * vb;
                    int row = ca < cb ? ca : cb;
                    int col = ca < cb ? cb : ca;
                    int pos = Hpos(S, row, col);
                    if (pos >= 0)
                        S->Hx[pos] += contrib;
                }
            }
        }
        /* rank-1 vector u = sqrt(2 scale) * A_soc * wbar (over coords 1..) */
        for (int i = 0; i < m; i++)
            S->u[i] = 0.0;
        const double *wbar = sc->cones[S->soc_idx].wbar;
        double rscale = sqrt(2.0 * scale);
        for (int c = 0; c < S->soc_n; c++)
        {
            double wc = wbar[c] * rscale;
            if (wc == 0.0)
                continue;
            for (int b = S->fv_colptr[c]; b < S->fv_colptr[c + 1]; b++)
                S->u[S->fv_row[b]] += wc * S->fv_val[b];
        }
    }

    /* Diagonal regularization with escalation-on-failure: start tiny, and if the
     * Cholesky hits a non-positive pivot (late-stage ill-conditioning as mu->0),
     * bump the regularization and refactor. */
    g_schur_t_assemble += chainsdp_wall_seconds() - _ta;
    int rc = 0;
    double reg = CHAINSDP_SCHUR_REG_START;
    double prev_reg = 0.0;
    double _tc = chainsdp_wall_seconds();
    for (int attempt = 0; attempt < CHAINSDP_SCHUR_FACTOR_ATTEMPTS; attempt++)
    {
        double delta = reg - prev_reg;
        for (int c = 0; c < m; c++)
            if (S->diagpos[c] >= 0)
                S->Hx[S->diagpos[c]] += delta;
        S->ir_applied_reg = reg;
        rc = schol_factor(S->chol, S->Hp, S->Hi, S->Hx);
        g_schur_nfac++;
        if (rc == 0)
            break;
        prev_reg = reg;
        reg *= CHAINSDP_SCHUR_REG_GROWTH;
    }
    g_schur_t_chol += chainsdp_wall_seconds() - _tc;
    if (rc != 0)
        return rc;

    /* SMW prep: Hinv_u = H^-1 u ; denom = 1 + u' Hinv_u */
    if (S->soc_idx >= 0)
    {
        schol_solve(S->chol, S->u, S->Hinv_u);
        double uHu = 0.0;
        for (int i = 0; i < m; i++)
            uHu += S->u[i] * S->Hinv_u[i];
        S->denom = 1.0 + uHu;
    }
    else
    {
        S->denom = 0.0;
    }
    return 0;
}

/* Full original assembled operator: H_shift - reg*I + u*u'.  Extended
 * precision accumulation reduces evaluation cancellation without changing Hx.
 * Returns ||rhs-M*x||_2 and leaves that residual in residual (double). */
static long double cpu_schur_ir_raw_residual(
    const ipm_schur_t *S, const double *rhs, const double *solution, double *residual, long double *accum)
{
    const int m = S->m;
    long double ud = 0.0L, rr = 0.0L;
    if (!isfinite(S->ir_applied_reg) || S->ir_applied_reg < 0.0)
        return INFINITY;
    for (int i = 0; i < m; ++i)
    {
        if (!isfinite(solution[i]) || !isfinite(rhs[i]))
            return INFINITY;
        accum[i] = 0.0L;
    }
    for (int j = 0; j < m; ++j)
    {
        for (int k = S->Hp[j]; k < S->Hp[j + 1]; ++k)
        {
            const int i = S->Hi[k];
            const long double a = S->Hx[k];
            if (!isfinite(a))
                return INFINITY;
            accum[i] += a * solution[j];
            if (i != j)
                accum[j] += a * solution[i];
        }
    }
    if (S->soc_idx >= 0)
    {
        for (int i = 0; i < m; ++i)
        {
            if (!isfinite(S->u[i]))
                return INFINITY;
            ud += (long double)S->u[i] * solution[i];
        }
        if (!isfinite(ud))
            return INFINITY;
    }
    for (int i = 0; i < m; ++i)
    {
        long double v = (long double)rhs[i] - accum[i] + (long double)S->ir_applied_reg * solution[i];
        if (S->soc_idx >= 0)
            v -= (long double)S->u[i] * ud;
        residual[i] = (double)v;
        if (!isfinite(v) || !isfinite(residual[i]))
            return INFINITY;
        rr += v * v;
    }
    return isfinite(rr) ? sqrtl(rr) : INFINITY;
}

/* Apply the existing shifted factor and its existing SMW inverse, directly.
 * This does not call schur_solve, and does not touch its S->w1 scratch. */
static int cpu_schur_ir_precondition(ipm_schur_t *S, const double *rhs, double *correction)
{
    schol_solve(S->chol, rhs, correction);
    for (int i = 0; i < S->m; ++i)
        if (!isfinite(correction[i]))
            return 1;
    if (S->soc_idx >= 0)
    {
        if (!(S->denom > 0.0) || !isfinite(S->denom))
            return 1;
        double uw = 0.0;
        for (int i = 0; i < S->m; ++i)
            uw += S->u[i] * correction[i];
        const double coef = uw / S->denom;
        if (!isfinite(coef))
            return 1;
        for (int i = 0; i < S->m; ++i)
        {
            correction[i] -= coef * S->Hinv_u[i];
            if (!isfinite(correction[i]))
                return 1;
        }
    }
    return 0;
}

/* Existing factor plus SMW only: no IR, residual check, or solver status. */
int schur_apply_preconditioner(ipm_schur_t *S, const double *rhs, double *solution)
{
    if (!S || !rhs || !solution)
        return 1;
    return cpu_schur_ir_precondition(S, rhs, solution);
}

static void cpu_schur_refine_original(ipm_schur_t *S, const double *rhs, double *solution, int budget)
{
    const int m = S->m;
    long double rhs2 = 0.0L;
    for (int i = 0; i < m; ++i)
        rhs2 += (long double)rhs[i] * rhs[i];
    const long double rhsnorm = sqrtl(rhs2);
    const long double target = CHAINSDP_CPU_SCHUR_REFINE_ATOL + CHAINSDP_CPU_SCHUR_REFINE_RTOL * rhsnorm;
    double *residual = (double *)malloc((size_t)m * sizeof(double));
    double *correction = (double *)malloc((size_t)m * sizeof(double));
    double *trial = (double *)malloc((size_t)m * sizeof(double));
    long double *accum = (long double *)malloc((size_t)m * sizeof(long double));
    if (!residual || !correction || !trial || !accum)
    {
        free(residual);
        free(correction);
        free(trial);
        free(accum);
        return;
    }
    long double best = cpu_schur_ir_raw_residual(S, rhs, solution, residual, accum);
    if (!isfinite(best) || !isfinite(rhsnorm) || !isfinite(target) || best <= target)
        goto ir_done;
    for (int step = 0; step < budget; ++step)
    {
        if (cpu_schur_ir_precondition(S, residual, correction) != 0)
            break;
        int trial_finite = 1;
        for (int i = 0; i < m; ++i)
        {
            trial[i] = solution[i] + correction[i];
            if (!isfinite(trial[i]))
                trial_finite = 0;
        }
        const long double candidate =
            trial_finite ? cpu_schur_ir_raw_residual(S, rhs, trial, residual, accum) : INFINITY;
        const long double previous = best;
        /* On rejection, solution still holds the best accepted point. */
        if (!(isfinite(candidate) && candidate < best))
            break;
        memcpy(solution, trial, (size_t)m * sizeof(double));
        best = candidate;
        if (best <= target || best >= CHAINSDP_CPU_SCHUR_REFINE_CONTRACTION * previous)
            break;
    }
ir_done:
    free(residual);
    free(correction);
    free(trial);
    free(accum);
}

/* Used by the CPU solver's original-Newton refinement; the caller chooses the
 * budget and validates the recovered Newton direction. */
void schur_refine_original(ipm_schur_t *S, const double *rhs, double *solution, int budget)
{
    if (!S || !rhs || !solution || budget <= 0)
        return;
    cpu_schur_refine_original(
        S, rhs, solution, budget > CHAINSDP_CPU_SCHUR_REFINE_MAX_STEPS ? CHAINSDP_CPU_SCHUR_REFINE_MAX_STEPS : budget);
}

void schur_solve(ipm_schur_t *S, const double *rhs, double *dy)
{
    schol_solve(S->chol, rhs, S->w1); /* w1 = H^-1 rhs */
    if (S->soc_idx >= 0 && S->denom != 0.0)
    {
        double uw = 0.0;
        for (int i = 0; i < S->m; i++)
            uw += S->u[i] * S->w1[i];
        double coef = uw / S->denom;
        for (int i = 0; i < S->m; i++)
            dy[i] = S->w1[i] - coef * S->Hinv_u[i];
    }
    else
    {
        for (int i = 0; i < S->m; i++)
            dy[i] = S->w1[i];
    }
}

long long schur_fill(const ipm_schur_t *S)
{
    return schol_nnz(S->chol);
}

void schur_free(ipm_schur_t *S)
{
    if (!S)
        return;
    for (int k = 0; k < S->n_psd; k++)
    {
        free(S->psd[k].con);
        free(S->psd[k].rowptr);
        free(S->psd[k].lcol);
        free(S->psd[k].val);
    }
    free(S->psd);
    free(S->fv_colptr);
    free(S->fv_row);
    free(S->fv_val);
    free(S->Hp);
    free(S->Hi);
    free(S->Hx);
    free(S->diagpos);
    schol_free(S->chol);
    free(S->gbuf_t);
    free(S->gbuf2_t);
    free(S->m1_t);
    free(S->m2_t);
    free(S->pair_values_t);
    free(S->pair_positions_t);
    free(S->scatter_offsets);
    free(S->scatter_ptr);
    free(S->scatter_sources);
    free(S->scatter_values);
    free(S->psd_kc);
    free(S->u);
    free(S->Hinv_u);
    free(S->w1);
    free(S);
}
