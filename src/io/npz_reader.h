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

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

    typedef enum
    {
        NPY_DTYPE_UNKNOWN = 0,
        NPY_DTYPE_F64,
        NPY_DTYPE_F32,
        NPY_DTYPE_I64,
        NPY_DTYPE_I32,
        NPY_DTYPE_U8,
        NPY_DTYPE_I8,
    } npy_dtype_t;

    typedef struct
    {
        char name[256]; /* filename inside the archive (without trailing .npy) */
        npy_dtype_t dtype;
        int n_dim;          /* 1 or 2 (higher-dim ignored / flattened) */
        long long shape[2]; /* shape[0] = rows; shape[1] = cols (1 if 1D) */
        int fortran_order;  /* 1 if column-major */
        void *data;         /* raw buffer in dtype-sized elements */
        long long n_elements;
    } npz_entry_t;

    typedef struct
    {
        int n_entries;
        npz_entry_t *entries;
    } npz_archive_t;

    npz_archive_t *npz_read(const char *path);

    const npz_entry_t *npz_find(const npz_archive_t *arc, const char *name);

    void npz_free(npz_archive_t *arc);

#ifdef __cplusplus
}
#endif
