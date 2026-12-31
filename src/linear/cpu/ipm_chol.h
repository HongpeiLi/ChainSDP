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

#pragma once

#ifdef __cplusplus
extern "C"
{
#endif

    /* Sparse Cholesky for symmetric positive-definite H, with AMD fill-reducing
     * ordering. Symbolic phase (pattern + ordering + elimination tree + L pattern)
     * is computed once for a fixed sparsity pattern; the numeric phase refactors
     * new values on the same pattern each IPM iteration.
     *
     * Matrix input convention: H is given in CSC by its UPPER triangle (entries
     * with row <= col), columns sorted. Backends convert this storage to their
     * required representation; PARDISO uses an explicit upper-CSR conversion. */
    typedef struct sparse_chol_s sparse_chol_t;

    /* Build the symbolic factorization from the upper-triangular pattern of H
     * (Up, Ui give CSC column pointers / row indices). Returns NULL on failure. */
    sparse_chol_t *schol_analyze(int n, const int *Up, const int *Ui);

    /* Numeric factorization: Ux holds the values matching the (Up,Ui) pattern that
     * was passed to schol_analyze (same ordering of entries). Returns 0 on success,
     * nonzero if H is not positive definite (column index+1 of failure). */
    int schol_factor(sparse_chol_t *S, const int *Up, const int *Ui, const double *Ux);

    /* Solve H x = b using the current numeric factor. x may alias b. */
    void schol_solve(sparse_chol_t *S, const double *b, double *x);

    /* Number of nonzeros in L (incl diagonal), for diagnostics. */
    long long schol_nnz(const sparse_chol_t *S);

    void schol_free(sparse_chol_t *S);

#ifdef __cplusplus
}
#endif
