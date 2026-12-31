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

#include "schur_pattern.h"
#include "parameters.h"

#include <limits.h>
#include <omp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* A row in a clique, by its place in the list. */
typedef struct
{
    int clique, place;
} occurrence_t;

/* The columns of the rows of one task. */
typedef struct
{
    int *ind;
    size_t count, capacity;
} columns_t;

/* The occurrences of each row, those of row i from start[i] to start[i + 1]. */
static occurrence_t *find_occurrences(int m, const schur_clique_t *cliques, int num_cliques, size_t *start)
{
    memset(start, 0, ((size_t)m + 1) * sizeof(size_t));
    for (int k = 0; k < num_cliques; ++k)
        for (int t = 0; t < cliques[k].count; ++t)
            ++start[cliques[k].rows[t] + 1];
    for (int i = 0; i < m; ++i)
        start[i + 1] += start[i];
    occurrence_t *occurrences = malloc((start[m] + 1) * sizeof(occurrence_t));
    if (!occurrences)
        return NULL;
    for (int k = 0; k < num_cliques; ++k)
        for (int t = 0; t < cliques[k].count; ++t)
            occurrences[start[cliques[k].rows[t]]++] = (occurrence_t){k, t};
    memmove(start + 1, start, (size_t)m * sizeof(size_t)); /* each start has moved on to the next one */
    start[0] = 0;
    return occurrences;
}

static int smaller(int a, int b)
{
    return a < b ? a : b;
}

static int larger(int a, int b)
{
    return a > b ? a : b;
}

/* Appends the set bits of words first to last, ascending, and clears them. Returns their number, or -1 when memory
 * runs out. */
static int take_bits(uint64_t *bits, int first, int last, columns_t *columns)
{
    int count = 0;
    for (int w = first; w <= last; ++w)
        count += __builtin_popcountll(bits[w]);
    if (columns->count + (size_t)count > columns->capacity)
    {
        const size_t capacity = 2 * columns->capacity + (size_t)count;
        int *ind = realloc(columns->ind, capacity * sizeof(int));
        if (!ind)
            return -1;
        columns->ind = ind;
        columns->capacity = capacity;
    }
    int *out = columns->ind + columns->count;
    for (int w = first; w <= last; ++w)
    {
        for (uint64_t word = bits[w]; word; word &= word - 1)
            *out++ = 64 * w + __builtin_ctzll(word);
        bits[w] = 0;
    }
    columns->count += (size_t)count;
    return count;
}

/* Appends the columns of a row, the union of its cliques on its side of the diagonal. bits is all zero before and
 * after. */
static int take_row(int row,
                    const schur_clique_t *cliques,
                    const occurrence_t *occurrences,
                    size_t num_occurrences,
                    schur_triangle_t triangle,
                    uint64_t *bits,
                    columns_t *columns)
{
    int first = row, last = row;
    bits[row / 64] |= UINT64_C(1) << (row % 64);
    for (size_t k = 0; k < num_occurrences; ++k)
    {
        const schur_clique_t *clique = &cliques[occurrences[k].clique];
        const int from = triangle == SCHUR_UPPER ? occurrences[k].place : 0;
        const int to = triangle == SCHUR_UPPER ? clique->count - 1 : occurrences[k].place;
        for (int t = from; t <= to; ++t)
            bits[clique->rows[t] / 64] |= UINT64_C(1) << (clique->rows[t] % 64);
        first = smaller(first, clique->rows[from]);
        last = larger(last, clique->rows[to]);
    }
    return take_bits(bits, first / 64, last / 64, columns);
}

/* The rows are united in a bitmap, one at a time, which leaves their columns sorted and single. Nothing holds all the
 * pairs of the cliques, which can be many times the entries. */
int schur_pattern(
    int m, const schur_clique_t *cliques, int num_cliques, schur_triangle_t triangle, int **ptr, int **ind)
{
    const int task_rows = CHAINSDP_SCHUR_PATTERN_TASK_ROWS, tasks = (m + task_rows - 1) / task_rows;
    const int threads = larger(1, smaller(tasks, smaller(omp_get_num_procs(), CHAINSDP_SCHUR_PATTERN_MAX_THREADS)));
    const size_t words = (size_t)m / 64 + 1;
    size_t *start = malloc(((size_t)m + 1) * sizeof(size_t));
    occurrence_t *occurrences = start ? find_occurrences(m, cliques, num_cliques, start) : NULL;
    uint64_t *bitmaps = calloc((size_t)threads * words, sizeof(uint64_t));
    columns_t *columns = calloc((size_t)tasks + 1, sizeof(columns_t));
    int *offset = calloc((size_t)m + 1, sizeof(int)), *index = NULL;
    int failed = !occurrences || !bitmaps || !columns || !offset;

    /* The number of columns of each row goes to offset[row + 1]. */
#pragma omp parallel for schedule(dynamic) num_threads(threads) reduction(| : failed) if (!failed)
    for (int task = 0; task < tasks; ++task)
        for (int i = task * task_rows; i < smaller(m, (task + 1) * task_rows) && !failed; ++i)
        {
            offset[i + 1] = take_row(i,
                                     cliques,
                                     occurrences + start[i],
                                     start[i + 1] - start[i],
                                     triangle,
                                     bitmaps + (size_t)omp_get_thread_num() * words,
                                     &columns[task]);
            failed |= offset[i + 1] < 0;
        }

    size_t entries = 0;
    for (int i = 0; i < m && !failed; ++i)
    {
        entries += (size_t)offset[i + 1];
        failed = entries > INT_MAX;
        offset[i + 1] = (int)entries;
    }
    if (!failed)
        index = malloc((entries + 1) * sizeof(int));
#pragma omp parallel for schedule(dynamic) num_threads(threads) if (index)
    for (int task = 0; task < (columns ? tasks : 0); ++task)
    {
        if (index && columns[task].count)
            memcpy(index + offset[task * task_rows], columns[task].ind, columns[task].count * sizeof(int));
        free(columns[task].ind);
    }
    free(start);
    free(occurrences);
    free(bitmaps);
    free(columns);
    if (!index)
    {
        free(offset);
        offset = NULL;
    }
    *ptr = offset;
    *ind = index;
    return index ? (int)entries : -1;
}
