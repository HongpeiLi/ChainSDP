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

#include <chainsdp/types.h>

#ifdef __cplusplus
extern "C"
{
#endif

    /* Reads a model from a file: a ChainSDP model file (by the .npz extension), SDPA sparse format
     * (.dat-s, plain or gzip-compressed) or SDPT3/SeDuMi MAT (in builds with MATIO). Each nonnegative
     * variable (an SDPA LP block entry, SeDuMi K.l, SDPT3 'l') becomes a PSD block of order 1, in the
     * file's order; SeDuMi K.f and SDPT3 'u' variables are the free variables; second-order cones are
     * rejected. Returns NULL, with a message on stderr, when the file cannot be read or parsed. Release
     * it with chainsdp_model_free. */
    chainsdp_model_t *chainsdp_model_read(const char *filename);

    /* Releases a model from chainsdp_model_read, every array included. NULL is ignored. */
    void chainsdp_model_free(chainsdp_model_t *model);

    /* Validates a model and builds the compressed problem the solvers take. Returns NULL, with a message
     * on stderr, when the model is invalid. The model is only read and may be released right after.
     * Release the problem with chainsdp_problem_free. */
    chainsdp_problem_t *chainsdp_problem_create(const chainsdp_model_t *model);

    /* Releases a problem from chainsdp_problem_create. NULL is ignored. */
    void chainsdp_problem_free(chainsdp_problem_t *problem);

#ifdef __cplusplus
}
#endif
