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

#include "ipm_chol.h"
#include "options.h"
#include "parameters.h"
#include "utils.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#ifdef CHAINSDP_HAVE_PARDISO
/* MKL PARDISO backend (libmkl_rt). H arrives as the upper triangle in CSC;
 * PARDISO (mtype 2, real SPD) takes the upper triangle in CSR. Entry (i, j),
 * i <= j, is in CSC column j and CSR row i, so the conversion is a bucket sort
 * of the CSC entries by row (1-based, columns ascending).
 *
 * BLAS/LAPACK stay serial (the NT scaling works on small blocks); PARDISO gets
 * its own thread count, CHAINSDP_PARDISO_THREADS, through the per-domain control
 * MKL_Domain_Set_Num_Threads. */

extern void pardiso(void *pt,
                    const int *maxfct,
                    const int *mnum,
                    const int *mtype,
                    const int *phase,
                    const int *n,
                    const void *a,
                    const int *ia,
                    const int *ja,
                    int *perm,
                    const int *nrhs,
                    int *iparm,
                    const int *msglvl,
                    void *b,
                    void *x,
                    int *error);
/* C by-value entry point (the lowercase mkl_domain_set_num_threads is Fortran,
 * taking pointers). Weak so a non-MKL link just makes it a no-op. */
#pragma weak MKL_Domain_Set_Num_Threads
extern int MKL_Domain_Set_Num_Threads(int nt, int domain);
#pragma weak MKL_Domain_Get_Max_Threads
extern int MKL_Domain_Get_Max_Threads(int domain);
#pragma weak MKL_Set_Num_Threads_Local
extern int MKL_Set_Num_Threads_Local(int nt);
#define MKL_DOMAIN_PARDISO 4

struct sparse_chol_s
{
    int n;
    void *pt[64]; /* PARDISO internal handle (opaque, never touched by us) */
    int iparm[64];
    int maxfct, mnum, mtype, msglvl;
    int *ia;   /* [n+1] CSR row pointers, 1-based */
    int *ja;   /* [nnz] CSR column indices, 1-based, ascending per row */
    double *a; /* [nnz] values */
    int nnz;
    int *cscmap;        /* cscmap[t] = position in a[] for upper-CSC entry t */
    double *brhs;       /* [n] rhs scratch (PARDISO wants non-const b != x) */
    int analysis_error; /* PARDISO phase-11 status; nonzero leaves the factor unusable */
};

/* Every PARDISO call runs with MKL's thread-local thread count cleared, so it
 * uses the PARDISO domain setting even when a host process that loads the
 * solver in-process has set a thread-local count.
 * Returns the previous local value to restore, or -1 when MKL lacks the call. */
static int pardiso_local_begin(void)
{
    return MKL_Set_Num_Threads_Local ? MKL_Set_Num_Threads_Local(0) : -1;
}

static void pardiso_local_end(int old)
{
    if (old >= 0 && MKL_Set_Num_Threads_Local)
        MKL_Set_Num_Threads_Local(old);
}

static void pardiso_call(sparse_chol_t *S, int phase, double *b, double *x, int *error)
{
    int nrhs = 1;
    const int local_old = pardiso_local_begin();
    pardiso(S->pt,
            &S->maxfct,
            &S->mnum,
            &S->mtype,
            &phase,
            &S->n,
            S->a,
            S->ia,
            S->ja,
            NULL,
            &nrhs,
            S->iparm,
            &S->msglvl,
            b,
            x,
            error);
    pardiso_local_end(local_old);
}

sparse_chol_t *schol_analyze(int n, const int *Up, const int *Ui)
{
    sparse_chol_t *S = (sparse_chol_t *)safe_calloc(1, sizeof(sparse_chol_t));
    S->n = n;
    int nnz = Up[n];
    S->nnz = nnz;
    S->ia = (int *)safe_calloc((size_t)n + 1, sizeof(int));
    S->ja = (int *)safe_malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    S->a = (double *)safe_calloc((size_t)(nnz > 0 ? nnz : 1), sizeof(double));
    S->cscmap = (int *)safe_malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    S->brhs = (double *)safe_malloc((size_t)(n > 0 ? n : 1) * sizeof(double));

    /* CSC entry (i=Ui[p], col=j) with i<=j -> CSR row i. Count per row. */
    for (int j = 0; j < n; j++)
        for (int p = Up[j]; p < Up[j + 1]; p++)
            S->ia[Ui[p] + 1]++;
    for (int i = 0; i < n; i++)
        S->ia[i + 1] += S->ia[i];
    int *fillptr = (int *)safe_malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    for (int i = 0; i < n; i++)
        fillptr[i] = S->ia[i];
    /* j ascending in the outer loop => columns land in ascending order per row */
    for (int j = 0; j < n; j++)
        for (int p = Up[j]; p < Up[j + 1]; p++)
        {
            int dst = fillptr[Ui[p]]++;
            S->ja[dst] = j; /* 0-based; shifted below */
            S->cscmap[p] = dst;
        }
    free(fillptr);
    /* shift to 1-based (PARDISO default indexing) */
    for (int i = 0; i <= n; i++)
        S->ia[i]++;
    for (int t = 0; t < nnz; t++)
        S->ja[t]++;

    for (int i = 0; i < 64; i++)
    {
        S->pt[i] = 0;
        S->iparm[i] = 0;
    }
    S->maxfct = 1;
    S->mnum = 1;
    S->mtype = 2; /* real symmetric positive definite */
    S->msglvl = chainsdp_option_int(CHAINSDP_OPT_PARDISO_MSGLVL);
    S->iparm[0] = 1; /* use the iparm values below, not solver defaults */
    /* Conditional numerical reproducibility (iparm[33]) requires the serial
     * nested-dissection ordering; factorization and solves still use the PARDISO
     * thread count. The process-global C RNG and MKL CBWR state stay untouched. */
    S->iparm[1] = 2;
    S->iparm[7] = CHAINSDP_CPU_PARDISO_REFINEMENT_STEPS;   /* Full Newton residual refinement is owned by the IPM. */
    S->iparm[9] = CHAINSDP_CPU_PARDISO_PIVOT_PERTURBATION; /* pivot perturbation 10^-iparm[9] */
    S->iparm[17] = -1;                                     /* report factor nnz in iparm[17] */
    S->iparm[20] = 0;                                      /* 1x1 pivoting (SPD) */
    S->iparm[34] = 0;                                      /* one-based indexing */

    /* PARDISO thread count (per-domain, leaves BLAS/LAPACK serial). */
    const int P = chainsdp_option_int(CHAINSDP_OPT_PARDISO_THREADS);
    if (MKL_Domain_Set_Num_Threads)
        MKL_Domain_Set_Num_Threads(P, MKL_DOMAIN_PARDISO);

    /* Conditional numerical reproducibility: set the CNR budget once, before
     * analysis, to at least the requested thread count and the effective count
     * of the analysis call (queried with the thread-local override cleared). */
    int error = 0;
    const int local_old = pardiso_local_begin();
    const int effective = MKL_Domain_Get_Max_Threads ? MKL_Domain_Get_Max_Threads(MKL_DOMAIN_PARDISO) : -1;
    S->iparm[33] = effective > P ? effective : P;
    int phase = 11, nrhs = 1;
    pardiso(S->pt,
            &S->maxfct,
            &S->mnum,
            &S->mtype,
            &phase,
            &S->n,
            S->a,
            S->ia,
            S->ja,
            NULL,
            &nrhs,
            S->iparm,
            &S->msglvl,
            NULL,
            NULL,
            &error);
    pardiso_local_end(local_old);
    S->analysis_error = error;
    if (error != 0)
        fprintf(stderr, "[pardiso] error: symbolic analysis failed (error %d)\n", error);
    return S;
}

int schol_factor(sparse_chol_t *S, const int *Up, const int *Ui, const double *Ux)
{
    (void)Ui;
    /* PARDISO crashes if phase 22 follows a failed analysis; report the
     * analysis status as a factorization failure instead. */
    if (S->analysis_error != 0)
        return -S->analysis_error;
    int nnz = Up[S->n];
    for (int t = 0; t < S->nnz; t++)
        S->a[t] = 0.0;
    for (int t = 0; t < nnz; t++)
        S->a[S->cscmap[t]] += Ux[t];
    int error = 0;
    pardiso_call(S, 22, NULL, NULL, &error);
    /* error -4 = zero/negative pivot (not PD) -> nonzero triggers reg-escalation */
    return error != 0 ? -error : 0;
}

void schol_solve(sparse_chol_t *S, const double *b, double *x)
{
    int n = S->n;
    if (S->analysis_error != 0)
    {
        memset(x, 0, (size_t)n * sizeof(double));
        return;
    }
    memcpy(S->brhs, b, (size_t)n * sizeof(double));
    int error = 0;
    pardiso_call(S, 33, S->brhs, x, &error);
}

long long schol_nnz(const sparse_chol_t *S)
{
    return S ? (long long)S->iparm[17] : 0;
}

void schol_free(sparse_chol_t *S)
{
    if (!S)
        return;
    int error = 0;
    pardiso_call(S, -1, NULL, NULL, &error);
    free(S->ia);
    free(S->ja);
    free(S->a);
    free(S->cscmap);
    free(S->brhs);
    free(S);
}

#elif defined(CHAINSDP_HAVE_CHOLMOD)
/* CHOLMOD backend: supernodal sparse Cholesky on the linked BLAS, with METIS or
 * AMD ordering. H is the upper triangle in CSC (stype +1). The symbolic phase
 * runs once; each iteration refactors and solves. */
#include <cholmod.h>

struct sparse_chol_s
{
    int n;
    cholmod_common cc;
    cholmod_sparse *A; /* n x n, stype=+1 (upper), CSC, real, int32 */
    cholmod_factor *L;
    cholmod_dense *B;           /* rhs wrapper (n x 1) */
    cholmod_dense *X, *Yw, *Ew; /* cholmod_solve2 workspaces (reused) */
};

sparse_chol_t *schol_analyze(int n, const int *Up, const int *Ui)
{
    sparse_chol_t *S = (sparse_chol_t *)safe_calloc(1, sizeof(sparse_chol_t));
    S->n = n;
    cholmod_start(&S->cc);
    S->cc.print = 0;
    S->cc.error_handler = NULL;
    S->cc.supernodal = CHOLMOD_SUPERNODAL; /* force BLAS-3 supernodal factorization */
    S->cc.final_ll = 1;
    int nnz = Up[n];
    S->A = cholmod_allocate_sparse((size_t)n,
                                   (size_t)n,
                                   (size_t)(nnz > 0 ? nnz : 1),
                                   1 /*sorted*/,
                                   1 /*packed*/,
                                   1 /*stype upper*/,
                                   CHOLMOD_REAL,
                                   &S->cc);
    int *Ap = (int *)S->A->p;
    int *Ai = (int *)S->A->i;
    for (int j = 0; j <= n; j++)
        Ap[j] = Up[j];
    for (int t = 0; t < nnz; t++)
        Ai[t] = Ui[t];
    S->L = cholmod_analyze(S->A, &S->cc);
    S->B = NULL;
    S->X = S->Yw = S->Ew = NULL;
    return S;
}

int schol_factor(sparse_chol_t *S, const int *Up, const int *Ui, const double *Ux)
{
    (void)Ui;
    int nnz = Up[S->n];
    memcpy(S->A->x, Ux, (size_t)nnz * sizeof(double));
    cholmod_factorize(S->A, S->L, &S->cc);
    if (S->cc.status == CHOLMOD_NOT_POSDEF || S->L->minor < (size_t)S->n)
        return (int)S->L->minor + 1;
    return 0;
}

void schol_solve(sparse_chol_t *S, const double *b, double *x)
{
    int n = S->n;
    if (!S->B)
        S->B = cholmod_allocate_dense((size_t)n, 1, (size_t)n, CHOLMOD_REAL, &S->cc);
    memcpy(S->B->x, b, (size_t)n * sizeof(double));
    cholmod_solve2(CHOLMOD_A, S->L, S->B, NULL, &S->X, NULL, &S->Yw, &S->Ew, &S->cc);
    memcpy(x, S->X->x, (size_t)n * sizeof(double));
}

long long schol_nnz(const sparse_chol_t *S)
{
    return S && S->L ? (long long)S->L->xsize : 0;
}

void schol_free(sparse_chol_t *S)
{
    if (!S)
        return;
    cholmod_free_sparse(&S->A, &S->cc);
    cholmod_free_factor(&S->L, &S->cc);
    cholmod_free_dense(&S->B, &S->cc);
    cholmod_free_dense(&S->X, &S->cc);
    cholmod_free_dense(&S->Yw, &S->cc);
    cholmod_free_dense(&S->Ew, &S->cc);
    cholmod_finish(&S->cc);
    free(S);
}

#else /* ---- built-in scalar up-looking Cholesky (fallback) ---- */

/* AMD (SuiteSparse) — declared locally to avoid a header dependency. */
extern int amd_order(int n, const int *Ap, const int *Ai, int *P, double *Control, double *Info);
#define AMD_OK 0

struct sparse_chol_s
{
    int n;
    int *perm;  /* perm[k] = original index of k-th pivot (from AMD) */
    int *iperm; /* iperm[orig] = new index */

    /* Reordered upper-triangular matrix C (CSC), pattern only here; values are
     * scattered each factor() call via cmap. */
    int *Cp;    /* [n+1] */
    int *Ci;    /* [nnzC] */
    double *Cx; /* [nnzC] values scratch */
    int nnzC;
    int *cmap; /* cmap[t] = index in Cx for original entry t (upper-tri order) */

    int *parent; /* elimination tree */

    /* L factor (CSC, lower triangular, diagonal first in each column). */
    int *Lp;    /* [n+1] */
    int *Li;    /* [nnzL] */
    double *Lx; /* [nnzL] */
    long long nnzL;

    /* scratch */
    double *x;  /* [n] dense accumulator */
    int *s;     /* [n] ereach stack */
    int *flag;  /* [n] ereach marker */
    int *cptr;  /* [n] running column insertion pointers */
    double *yb; /* [n] permuted rhs scratch */
};

/* elimination tree of symmetric C (upper triangle in CSC). */
static void etree_sym(int n, const int *Cp, const int *Ci, int *parent, int *ancestor)
{
    for (int i = 0; i < n; i++)
    {
        parent[i] = -1;
        ancestor[i] = -1;
    }
    for (int k = 0; k < n; k++)
    {
        for (int p = Cp[k]; p < Cp[k + 1]; p++)
        {
            int i = Ci[p];
            while (i != -1 && i < k)
            {
                int inext = ancestor[i];
                ancestor[i] = k;
                if (inext == -1)
                    parent[i] = k;
                i = inext;
            }
        }
    }
}

/* nonzero pattern of L(k,:) (columns i<k). Returns top; pattern in s[top..n-1]
 * in topological order. flag != k on entry; marked with k here. */
static int ereach_n(int n, int k, const int *Cp, const int *Ci, const int *parent, int *s, int *flag)
{
    int top = n;
    flag[k] = k;
    for (int p = Cp[k]; p < Cp[k + 1]; p++)
    {
        int i = Ci[p];
        if (i > k)
            continue; /* upper triangle: only i<=k */
        int len = 0;
        while (flag[i] != k)
        {
            s[len++] = i;
            flag[i] = k;
            i = parent[i];
            if (i == -1)
                break;
        }
        while (len > 0)
            s[--top] = s[--len];
    }
    return top;
}

sparse_chol_t *schol_analyze(int n, const int *Up, const int *Ui)
{
    sparse_chol_t *S = (sparse_chol_t *)safe_calloc(1, sizeof(sparse_chol_t));
    S->n = n;
    S->perm = (int *)safe_malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    S->iperm = (int *)safe_malloc((size_t)(n > 0 ? n : 1) * sizeof(int));

    /* AMD ordering on the upper-tri pattern (AMD symmetrizes via A+A'). */
    double info[20];
    int rc = amd_order(n, Up, Ui, S->perm, NULL, info);
    if (rc != AMD_OK)
    {
        /* fall back to natural ordering */
        for (int i = 0; i < n; i++)
            S->perm[i] = i;
    }
    for (int k = 0; k < n; k++)
        S->iperm[S->perm[k]] = k;

    /* Build reordered upper-tri C (CSC) + cmap. */
    int nnz = Up[n];
    S->nnzC = nnz;
    S->Cp = (int *)safe_calloc((size_t)n + 1, sizeof(int));
    S->Ci = (int *)safe_malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    S->Cx = (double *)safe_malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    S->cmap = (int *)safe_malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));

    /* count entries per reordered column (hi index) */
    int *newcol = (int *)safe_malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    int *newrow = (int *)safe_malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    for (int j = 0; j < n; j++)
    {
        for (int p = Up[j]; p < Up[j + 1]; p++)
        {
            int i = Ui[p]; /* i <= j (upper tri) */
            int a = S->iperm[i], b = S->iperm[j];
            int lo = a < b ? a : b, hi = a < b ? b : a;
            newrow[p] = lo;
            newcol[p] = hi;
            S->Cp[hi + 1]++;
        }
    }
    for (int j = 0; j < n; j++)
        S->Cp[j + 1] += S->Cp[j];
    int *fillptr = (int *)safe_malloc((size_t)n * sizeof(int));
    memcpy(fillptr, S->Cp, (size_t)n * sizeof(int));
    for (int p = 0; p < nnz; p++)
    {
        int c = newcol[p];
        int dst = fillptr[c]++;
        S->Ci[dst] = newrow[p];
        S->cmap[p] = dst;
    }
    free(fillptr);
    free(newcol);
    free(newrow);

    /* elimination tree */
    S->parent = (int *)safe_malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    int *ancestor = (int *)safe_malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    etree_sym(n, S->Cp, S->Ci, S->parent, ancestor);
    free(ancestor);

    /* symbolic: column counts via ereach */
    S->flag = (int *)safe_malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    S->s = (int *)safe_malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    int *colcount = (int *)safe_calloc((size_t)(n > 0 ? n : 1), sizeof(int));
    for (int i = 0; i < n; i++)
    {
        S->flag[i] = -1;
        colcount[i] = 1; /* diagonal */
    }
    for (int k = 0; k < n; k++)
    {
        int top = ereach_n(n, k, S->Cp, S->Ci, S->parent, S->s, S->flag);
        for (int t = top; t < n; t++)
            colcount[S->s[t]]++;
    }
    S->Lp = (int *)safe_malloc((size_t)(n + 1) * sizeof(int));
    S->Lp[0] = 0;
    for (int i = 0; i < n; i++)
        S->Lp[i + 1] = S->Lp[i] + colcount[i];
    S->nnzL = S->Lp[n];
    free(colcount);

    S->Li = (int *)safe_malloc((size_t)(S->nnzL > 0 ? S->nnzL : 1) * sizeof(int));
    S->Lx = (double *)safe_malloc((size_t)(S->nnzL > 0 ? S->nnzL : 1) * sizeof(double));

    S->x = (double *)safe_calloc((size_t)(n > 0 ? n : 1), sizeof(double));
    S->cptr = (int *)safe_malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    S->yb = (double *)safe_malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    return S;
}

int schol_factor(sparse_chol_t *S, const int *Up, const int *Ui, const double *Ux)
{
    (void)Ui;
    int n = S->n;
    /* scatter values into Cx via cmap */
    for (int p = 0; p < S->nnzC; p++)
        S->Cx[p] = 0.0;
    int nnz = Up[n];
    for (int t = 0; t < nnz; t++)
        S->Cx[S->cmap[t]] += Ux[t];

    for (int i = 0; i < n; i++)
    {
        S->flag[i] = -1;
        S->cptr[i] = S->Lp[i];
        S->x[i] = 0.0;
    }

    for (int k = 0; k < n; k++)
    {
        int top = ereach_n(n, k, S->Cp, S->Ci, S->parent, S->s, S->flag);
        /* scatter C(:,k) (upper tri, i<=k) into x */
        double d = 0.0;
        for (int p = S->Cp[k]; p < S->Cp[k + 1]; p++)
        {
            int i = S->Ci[p];
            if (i == k)
                d = S->Cx[p];
            else if (i < k)
                S->x[i] = S->Cx[p];
        }
        /* up-looking: process pattern */
        for (int t = top; t < n; t++)
        {
            int i = S->s[t];
            double Lii = S->Lx[S->Lp[i]]; /* diagonal of column i */
            double lki = S->x[i] / Lii;
            S->x[i] = 0.0;
            for (int p = S->Lp[i] + 1; p < S->cptr[i]; p++)
                S->x[S->Li[p]] -= S->Lx[p] * lki;
            d -= lki * lki;
            int dst = S->cptr[i]++;
            S->Li[dst] = k;
            S->Lx[dst] = lki;
        }
        if (d <= 0.0)
            return k + 1; /* not PD */
        int dst = S->cptr[k]++;
        S->Li[dst] = k;
        S->Lx[dst] = sqrt(d);
    }
    return 0;
}

void schol_solve(sparse_chol_t *S, const double *b, double *x)
{
    int n = S->n;
    double *y = S->yb;
    /* permute: y = b(perm) */
    for (int k = 0; k < n; k++)
        y[k] = b[S->perm[k]];
    /* forward: L y = y  (diagonal first in each column) */
    for (int k = 0; k < n; k++)
    {
        double Lkk = S->Lx[S->Lp[k]];
        y[k] /= Lkk;
        for (int p = S->Lp[k] + 1; p < S->Lp[k + 1]; p++)
            y[S->Li[p]] -= S->Lx[p] * y[k];
    }
    /* backward: L' z = y */
    for (int k = n - 1; k >= 0; k--)
    {
        double sum = y[k];
        for (int p = S->Lp[k] + 1; p < S->Lp[k + 1]; p++)
            sum -= S->Lx[p] * y[S->Li[p]];
        y[k] = sum / S->Lx[S->Lp[k]];
    }
    /* unpermute: x(perm) = y */
    for (int k = 0; k < n; k++)
        x[S->perm[k]] = y[k];
}

long long schol_nnz(const sparse_chol_t *S)
{
    return S ? S->nnzL : 0;
}

void schol_free(sparse_chol_t *S)
{
    if (!S)
        return;
    free(S->perm);
    free(S->iperm);
    free(S->Cp);
    free(S->Ci);
    free(S->Cx);
    free(S->cmap);
    free(S->parent);
    free(S->Lp);
    free(S->Li);
    free(S->Lx);
    free(S->x);
    free(S->s);
    free(S->flag);
    free(S->cptr);
    free(S->yb);
    free(S);
}

#endif
