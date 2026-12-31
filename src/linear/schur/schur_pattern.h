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

    /* The constraints that meet in one block of a Schur matrix, ascending; one may repeat. */
    typedef struct
    {
        const int *rows;
        int count;
    } schur_clique_t;

    typedef enum
    {
        SCHUR_LOWER, /* row i has its columns j <= i */
        SCHUR_UPPER  /* ... j >= i */
    } schur_triangle_t;

    /* A triangle of the pattern of the Schur matrix of m constraints, the union of the cliques and the diagonal, in
     * compressed rows with ascending columns: (*ptr)[m + 1] and (*ind)[(*ptr)[m]], which the caller frees. Returns
     * the number of entries, or -1 when memory runs out or an int cannot count them. */
    int schur_pattern(
        int m, const schur_clique_t *cliques, int num_cliques, schur_triangle_t triangle, int **ptr, int **ind);

#ifdef __cplusplus
}
#endif
