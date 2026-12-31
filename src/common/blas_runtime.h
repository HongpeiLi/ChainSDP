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

/* Selects MKL's GNU threading layer, once per process. The solver's entry points call it
 * before their first BLAS or LAPACK call; an application that calls MKL itself before the
 * solver should call it first. Without MKL it does nothing. */
#ifdef __cplusplus
extern "C"
{
#endif

    void chainsdp_blas_runtime_init(void);

    /* Between these two calls MKL and OpenBLAS run on one thread: the parallelism comes from the solver's own
     * loops over the cones, and CHOLMOD's thin supernodes make many small BLAS calls that more threads slow down.
     * PARDISO sets its own number of threads. Solves may overlap; the last one restores the number of before. */
    void chainsdp_blas_threads_enter(void);
    void chainsdp_blas_threads_leave(void);

#ifdef __cplusplus
}
#endif
