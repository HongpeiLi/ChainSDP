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

#define _POSIX_C_SOURCE 200809L
#include "blas_runtime.h"
#include "parameters.h"

#include <pthread.h>

/* C entry points, weak, so that those of another BLAS stay NULL. */
#pragma weak MKL_Set_Threading_Layer
extern int MKL_Set_Threading_Layer(int code);
#pragma weak MKL_Get_Max_Threads
extern int MKL_Get_Max_Threads(void);
#pragma weak MKL_Set_Num_Threads
extern void MKL_Set_Num_Threads(int threads);
#pragma weak openblas_get_num_threads
extern int openblas_get_num_threads(void);
#pragma weak openblas_set_num_threads
extern void openblas_set_num_threads(int threads);

/* libmkl_rt fixes its threading layer at its first call. Its OpenMP must be the GNU runtime
 * that CHOLMOD, METIS and the solver's own OpenMP loops use: with two OpenMP runtimes in the
 * process, MKL's threaded LAPACK returns wrong results and PARDISO's analysis fails (error -3). */
enum
{
    MKL_THREADING_GNU = 3 /* mkl_service.h */
};

static pthread_once_t blas_runtime_once = PTHREAD_ONCE_INIT;

static void select_threading_layer(void)
{
    if (MKL_Set_Threading_Layer)
        (void)MKL_Set_Threading_Layer(MKL_THREADING_GNU);
}

void chainsdp_blas_runtime_init(void)
{
    (void)pthread_once(&blas_runtime_once, select_threading_layer);
}

/* The number of threads belongs to the process: the first of the solves that run saves it, and the last one
 * restores it. */
static pthread_mutex_t threads_lock = PTHREAD_MUTEX_INITIALIZER;
static int threads_users, threads_before;

static int get_threads(void)
{
    if (MKL_Get_Max_Threads)
        return MKL_Get_Max_Threads();
    return openblas_get_num_threads ? openblas_get_num_threads() : 0;
}

static void set_threads(int threads)
{
    if (MKL_Set_Num_Threads)
        MKL_Set_Num_Threads(threads);
    else if (openblas_set_num_threads)
        openblas_set_num_threads(threads);
}

void chainsdp_blas_threads_enter(void)
{
    chainsdp_blas_runtime_init(); /* before MKL's first call */
    (void)pthread_mutex_lock(&threads_lock);
    if (threads_users++ == 0)
    {
        threads_before = get_threads();
        set_threads(CHAINSDP_CPU_BLAS_THREADS);
    }
    (void)pthread_mutex_unlock(&threads_lock);
}

void chainsdp_blas_threads_leave(void)
{
    (void)pthread_mutex_lock(&threads_lock);
    if (--threads_users == 0 && threads_before > 0)
        set_threads(threads_before);
    (void)pthread_mutex_unlock(&threads_lock);
}
