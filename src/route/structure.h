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

/* The structure of a problem that decides its route: sizes, block orders, the free variables and the
 * chain of stages. Counts are of the problem as given, before any presolve. */

#include <chainsdp/types.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

    typedef struct
    {
        int constraints;
        int free_variables;
        int psd_blocks;
        int max_order;            /* 0 without PSD blocks */
        double median_order;      /* of the block orders; the mean of the middle two for an even count */
        int small_groups;         /* orders up to CHAINSDP_AUTO_SMALL_ORDER with CHAINSDP_AUTO_SMALL_COUNT blocks */
        int64_t dimension;        /* svec length of the PSD blocks, and the free variables */
        int64_t psd_coefficients; /* entries of the A_ik, a mirrored pair once */
        int64_t free_coefficients;
        double cubic_work; /* sum of the cubed block orders */

        double free_only_constraints; /* fraction of the constraints with free variables alone */
        int sparse_free;              /* the sparse free structure of parameters.h */

        int stages; /* labels of the blocks; 0 when a block has none */
        /* A chain: every constraint has its PSD blocks in one stage or two consecutive ones, but for at most
         * one, which has diagonal entries alone and reaches from the first stage to the last. */
        int chain;
        double interface_constraints; /* a chain: fraction of the constraints with PSD blocks that join two stages */
        int max_stage_constraints;    /* a chain: most constraints that start in one stage */
    } chainsdp_structure_t;

    chainsdp_structure_t chainsdp_structure(const chainsdp_problem_t *problem);

#ifdef __cplusplus
}
#endif
