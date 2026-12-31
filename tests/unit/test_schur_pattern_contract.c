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

/* The pattern of a Schur matrix from its cliques, against the pairs of the cliques one by one. */

#define CHAINSDP_TEST_NAME "schur pattern contract"
#include "test_require.h"

#include "parameters.h"
#include "schur_pattern.h"

#include <string.h>

static unsigned int state = 12345;

static int random_below(int n)
{
    state = state * 1103515245u + 12345u;
    return (int)((state >> 8) % (unsigned int)n);
}

/* Compares both triangles with the matrix of the pairs. */
static void compare(int m, const schur_clique_t *cliques, int count)
{
    unsigned char *meets = calloc((size_t)m * (size_t)m, 1);
    require(meets != NULL, "memory");
    for (int i = 0; i < m; ++i)
        meets[(size_t)i * m + i] = 1;
    for (int k = 0; k < count; ++k)
        for (int a = 0; a < cliques[k].count; ++a)
            for (int b = 0; b < cliques[k].count; ++b)
                meets[(size_t)cliques[k].rows[a] * m + cliques[k].rows[b]] = 1;
    for (int upper = 0; upper < 2; ++upper)
    {
        int *ptr, *ind, at = 0;
        const int entries = schur_pattern(m, cliques, count, upper ? SCHUR_UPPER : SCHUR_LOWER, &ptr, &ind);
        require(entries >= m && ptr && ind && ptr[0] == 0 && ptr[m] == entries, "a pattern");
        for (int i = 0; i < m; ++i)
        {
            require(ptr[i] == at, "offsets");
            for (int j = upper ? i : 0; j < (upper ? m : i + 1); ++j)
                if (meets[(size_t)i * m + j])
                    require(at < entries && ind[at++] == j, "the columns of a row");
        }
        require(at == entries, "no other entries");
        free(ptr);
        free(ind);
    }
    free(meets);
}

/* count cliques of up to longest rows, ascending, some of them repeated. */
static void check_random(int m, int count, int longest)
{
    schur_clique_t *cliques = calloc((size_t)count + 1, sizeof(schur_clique_t));
    int *rows = malloc(((size_t)count * (size_t)longest + 1) * sizeof(int));
    require(cliques && rows, "memory");
    for (int k = 0; k < count; ++k)
    {
        int *list = rows + (size_t)k * (size_t)longest;
        int length = 0;
        const int first = random_below(m), step = 1 + random_below(1 + 2 * m / longest);
        for (int i = first; i < m && length < longest; i += random_below(step + 1))
            list[length++] = i;
        cliques[k] = (schur_clique_t){list, k % 7 == 3 ? 0 : length};
    }
    compare(m, cliques, count);
    free(cliques);
    free(rows);
}

int main(void)
{
    compare(1, NULL, 0);
    compare(200, NULL, 0);
    const int rows[] = {0, 63, 64, 64, 127, 128, 255, 256};
    const schur_clique_t clique = {rows, 8};
    compare(257, &clique, 1); /* the ends of bitmap words, and a row twice */
    check_random(1, 3, 1);
    check_random(64, 10, 8);
    check_random(65, 40, 65);
    check_random(3 * CHAINSDP_SCHUR_PATTERN_TASK_ROWS + 5, 60, 90);
    check_random(1500, 4000, 6);
    puts("schur pattern contract: PASS");
    return 0;
}
