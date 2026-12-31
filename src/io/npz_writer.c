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

/* Minimal NPZ writer for solutions: a store-only ZIP archive with one NPY entry
 * per array.
 *   .npy: magic '\x93NUMPY', version, header length, ASCII header, data
 *   .zip: per entry a local file header, the file name and the raw data; then
 *         the central directory and the end-of-central-directory record
 * The archive loads with np.load. X and s hold each PSD block as a dense
 * column-major d x d span, block after block, in the order of the model. */

#include "utils.h"
#include <chainsdp/io.h>
#include <chainsdp/solver.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------- CRC32 (zip uses IEEE poly 0xEDB88320, reflected) ---------- */
static uint32_t crc32_table[256];
static int crc32_table_initialized = 0;

static void crc32_init(void)
{
    for (uint32_t i = 0; i < 256; i++)
    {
        uint32_t c = i;
        for (int j = 0; j < 8; j++)
            c = (c & 1) ? (0xEDB88320 ^ (c >> 1)) : (c >> 1);
        crc32_table[i] = c;
    }
    crc32_table_initialized = 1;
}

static uint32_t crc32_update(uint32_t crc, const uint8_t *buf, size_t len)
{
    if (!crc32_table_initialized)
        crc32_init();
    crc ^= 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++)
        crc = crc32_table[(crc ^ buf[i]) & 0xFF] ^ (crc >> 8);
    return crc ^ 0xFFFFFFFFu;
}

/* ---------- NPY writer ---------- */

/* Build an in-memory NPY blob for a 1-D float64 array (most common case).
 * Returns malloc'd buffer and length via out args. */
static int npy_pack_1d_f64(const double *data, size_t n, uint8_t **out_buf, size_t *out_len)
{
    /* Header text — must end with '\n' and total (magic+ver+hdrlen+hdr) be
     * divisible by 64 for alignment. */
    char hdr[256];
    int hdrlen_unpadded = snprintf(hdr, sizeof(hdr), "{'descr': '<f8', 'fortran_order': False, 'shape': (%zu,), }", n);
    /* preamble = 10 bytes (magic 6 + ver 2 + hdrlen 2). Pad hdr so
     * (10 + hdrlen) % 64 == 0, hdr ends with '\n'. */
    int total = 10 + hdrlen_unpadded + 1; /* +1 for trailing newline */
    int pad = (64 - (total % 64)) % 64;
    int hdrlen = hdrlen_unpadded + 1 + pad;
    /* repack with padding */
    memset(hdr + hdrlen_unpadded, ' ', pad);
    hdr[hdrlen_unpadded + pad] = '\n';
    size_t data_bytes = n * sizeof(double);
    *out_len = 10 + hdrlen + data_bytes;
    *out_buf = (uint8_t *)malloc(*out_len);
    if (!*out_buf)
        return 1;
    uint8_t *p = *out_buf;
    memcpy(p, "\x93NUMPY", 6);
    p += 6;
    *p++ = 0x01;
    *p++ = 0x00;
    *p++ = (uint8_t)(hdrlen & 0xFF);
    *p++ = (uint8_t)((hdrlen >> 8) & 0xFF);
    memcpy(p, hdr, hdrlen);
    p += hdrlen;
    memcpy(p, data, data_bytes);
    return 0;
}

/* Same but for int64 (used for tI_size etc.) */
static int npy_pack_1d_i64(const int64_t *data, size_t n, uint8_t **out_buf, size_t *out_len)
{
    char hdr[256];
    int hdrlen_unpadded = snprintf(hdr, sizeof(hdr), "{'descr': '<i8', 'fortran_order': False, 'shape': (%zu,), }", n);
    int total = 10 + hdrlen_unpadded + 1;
    int pad = (64 - (total % 64)) % 64;
    int hdrlen = hdrlen_unpadded + 1 + pad;
    memset(hdr + hdrlen_unpadded, ' ', pad);
    hdr[hdrlen_unpadded + pad] = '\n';
    size_t data_bytes = n * sizeof(int64_t);
    *out_len = 10 + hdrlen + data_bytes;
    *out_buf = (uint8_t *)malloc(*out_len);
    if (!*out_buf)
        return 1;
    uint8_t *p = *out_buf;
    memcpy(p, "\x93NUMPY", 6);
    p += 6;
    *p++ = 0x01;
    *p++ = 0x00;
    *p++ = (uint8_t)(hdrlen & 0xFF);
    *p++ = (uint8_t)((hdrlen >> 8) & 0xFF);
    memcpy(p, hdr, hdrlen);
    p += hdrlen;
    memcpy(p, data, data_bytes);
    return 0;
}

/* Scalar f64 ⇒ 0-D NPY */
static int npy_pack_scalar_f64(double v, uint8_t **out_buf, size_t *out_len)
{
    char hdr[256];
    int hdrlen_unpadded = snprintf(hdr, sizeof(hdr), "{'descr': '<f8', 'fortran_order': False, 'shape': (), }");
    int total = 10 + hdrlen_unpadded + 1;
    int pad = (64 - (total % 64)) % 64;
    int hdrlen = hdrlen_unpadded + 1 + pad;
    memset(hdr + hdrlen_unpadded, ' ', pad);
    hdr[hdrlen_unpadded + pad] = '\n';
    *out_len = 10 + hdrlen + sizeof(double);
    *out_buf = (uint8_t *)malloc(*out_len);
    if (!*out_buf)
        return 1;
    uint8_t *p = *out_buf;
    memcpy(p, "\x93NUMPY", 6);
    p += 6;
    *p++ = 0x01;
    *p++ = 0x00;
    *p++ = (uint8_t)(hdrlen & 0xFF);
    *p++ = (uint8_t)((hdrlen >> 8) & 0xFF);
    memcpy(p, hdr, hdrlen);
    p += hdrlen;
    memcpy(p, &v, sizeof(double));
    return 0;
}

static int npy_pack_scalar_i64(int64_t v, uint8_t **out_buf, size_t *out_len)
{
    char hdr[256];
    int hdrlen_unpadded = snprintf(hdr, sizeof(hdr), "{'descr': '<i8', 'fortran_order': False, 'shape': (), }");
    int total = 10 + hdrlen_unpadded + 1;
    int pad = (64 - (total % 64)) % 64;
    int hdrlen = hdrlen_unpadded + 1 + pad;
    memset(hdr + hdrlen_unpadded, ' ', pad);
    hdr[hdrlen_unpadded + pad] = '\n';
    *out_len = 10 + hdrlen + sizeof(int64_t);
    *out_buf = (uint8_t *)malloc(*out_len);
    if (!*out_buf)
        return 1;
    uint8_t *p = *out_buf;
    memcpy(p, "\x93NUMPY", 6);
    p += 6;
    *p++ = 0x01;
    *p++ = 0x00;
    *p++ = (uint8_t)(hdrlen & 0xFF);
    *p++ = (uint8_t)((hdrlen >> 8) & 0xFF);
    memcpy(p, hdr, hdrlen);
    p += hdrlen;
    memcpy(p, &v, sizeof(int64_t));
    return 0;
}

/* ---------- ZIP store-only writer ---------- */

typedef struct
{
    char name[64];
    uint8_t *data;
    size_t size;
    uint32_t crc;
    uint32_t offset; /* local header offset, filled while writing */
} zip_entry_t;

static void write_u16(FILE *f, uint16_t v)
{
    fputc(v & 0xFF, f);
    fputc((v >> 8) & 0xFF, f);
}
static void write_u32(FILE *f, uint32_t v)
{
    fputc(v & 0xFF, f);
    fputc((v >> 8) & 0xFF, f);
    fputc((v >> 16) & 0xFF, f);
    fputc((v >> 24) & 0xFF, f);
}

static int zip_write(const char *path, zip_entry_t *entries, int n_entries)
{
    FILE *f = fopen(path, "wb");
    if (!f)
        return 1;

    /* Local file headers + data */
    uint32_t cur_off = 0;
    for (int i = 0; i < n_entries; i++)
    {
        entries[i].offset = cur_off;
        uint16_t name_len = (uint16_t)strlen(entries[i].name);
        write_u32(f, 0x04034b50); /* local file header signature */
        write_u16(f, 20);         /* version needed */
        write_u16(f, 0);          /* flags */
        write_u16(f, 0);          /* method = stored */
        write_u16(f, 0);          /* time */
        write_u16(f, 0x21);       /* date (a valid 1980-01-01) */
        write_u32(f, entries[i].crc);
        write_u32(f, (uint32_t)entries[i].size); /* compressed_size = uncompressed (stored) */
        write_u32(f, (uint32_t)entries[i].size);
        write_u16(f, name_len);
        write_u16(f, 0); /* extra field length */
        fwrite(entries[i].name, 1, name_len, f);
        fwrite(entries[i].data, 1, entries[i].size, f);
        cur_off += 30 + name_len + (uint32_t)entries[i].size;
    }

    /* Central directory */
    uint32_t cd_start = cur_off;
    for (int i = 0; i < n_entries; i++)
    {
        uint16_t name_len = (uint16_t)strlen(entries[i].name);
        write_u32(f, 0x02014b50); /* central dir signature */
        write_u16(f, 20);         /* version made by */
        write_u16(f, 20);         /* version needed */
        write_u16(f, 0);
        write_u16(f, 0);
        write_u16(f, 0);
        write_u16(f, 0x21);
        write_u32(f, entries[i].crc);
        write_u32(f, (uint32_t)entries[i].size);
        write_u32(f, (uint32_t)entries[i].size);
        write_u16(f, name_len);
        write_u16(f, 0); /* extra */
        write_u16(f, 0); /* comment */
        write_u16(f, 0); /* disk number */
        write_u16(f, 0); /* internal attrs */
        write_u32(f, 0); /* external attrs */
        write_u32(f, entries[i].offset);
        fwrite(entries[i].name, 1, name_len, f);
        cur_off += 46 + name_len;
    }
    uint32_t cd_size = cur_off - cd_start;

    /* End-of-central-directory */
    write_u32(f, 0x06054b50);
    write_u16(f, 0); /* disk number */
    write_u16(f, 0); /* disk with cd */
    write_u16(f, (uint16_t)n_entries);
    write_u16(f, (uint16_t)n_entries);
    write_u32(f, cd_size);
    write_u32(f, cd_start);
    write_u16(f, 0); /* comment length */

    fclose(f);
    return 0;
}

/* ---------- Public: write an SDP solution as .npz ---------- */

/* A text, in ASCII, as a NumPy scalar of Unicode characters, which take four bytes each. */
static int npy_pack_scalar_str(const char *s, uint8_t **out_buf, size_t *out_len)
{
    size_t slen = strlen(s);
    char hdr[256];
    int hdrlen_unpadded = snprintf(hdr, sizeof(hdr), "{'descr': '<U%zu', 'fortran_order': False, 'shape': (), }", slen);
    int total = 10 + hdrlen_unpadded + 1;
    int pad = (64 - (total % 64)) % 64;
    int hdrlen = hdrlen_unpadded + 1 + pad;
    memset(hdr + hdrlen_unpadded, ' ', pad);
    hdr[hdrlen_unpadded + pad] = '\n';
    *out_len = 10 + hdrlen + 4 * slen;
    *out_buf = (uint8_t *)calloc(*out_len, 1);
    if (!*out_buf)
        return 1;
    uint8_t *p = *out_buf;
    memcpy(p, "\x93NUMPY", 6);
    p += 6;
    *p++ = 0x01;
    *p++ = 0x00;
    *p++ = (uint8_t)(hdrlen & 0xFF);
    *p++ = (uint8_t)((hdrlen >> 8) & 0xFF);
    memcpy(p, hdr, hdrlen);
    p += hdrlen;
    for (size_t i = 0; i < slen; i++)
        p[4 * i] = (uint8_t)s[i];
    return 0;
}

/* Add one named buffer (npy blob) to the entries list. */
static int add_entry(zip_entry_t *entries, int *n, const char *name, uint8_t *buf, size_t size)
{
    zip_entry_t *e = &entries[*n];
    snprintf(e->name, sizeof(e->name), "%s.npy", name);
    e->data = buf;
    e->size = size;
    e->crc = crc32_update(0, buf, size);
    e->offset = 0;
    (*n)++;
    return 0;
}

/* Expand a column-packed lower triangle, undoing sqrt(2) on off-diagonals. */
static void unpack_svec_to_dense(int n, const double *svec, double *dense)
{
    const double inv_sqrt2 = 0.7071067811865475244;
    for (int j = 0; j < n; j++)
    {
        for (int i = j; i < n; i++)
        {
            int idx = j * n - (j * (j - 1)) / 2 + (i - j); /* ipm_svec_index */
            double v = svec[idx];
            if (i != j)
                v *= inv_sqrt2; /* svec stores √2·X[i,j] off-diag */
            dense[i + j * n] = v;
            dense[j + i * n] = v;
        }
    }
}

int chainsdp_write_solution(const char *path, const chainsdp_result_t *result, const chainsdp_problem_t *prob)
{
    if (!path || !result || !prob)
        return 1;
    /* Count the packed coordinates of the result and the dense ones of the file. */
    long long psd_svec_total = 0;
    long long psd_dense_total = 0;
    for (int k = 0; k < prob->num_psd_blocks; k++)
    {
        long long d = prob->psd_block_orders[k];
        psd_svec_total += d * (d + 1) / 2;
        psd_dense_total += d * d;
    }
    if (result->psd_length != psd_svec_total || result->num_free != prob->num_free)
    {
        fprintf(stderr, "[parser] error: the result is not one of this problem\n");
        return 2;
    }
    /* Build tI_size as int64. */
    int64_t *tI = (int64_t *)malloc((size_t)prob->num_psd_blocks * sizeof(int64_t));
    for (int k = 0; k < prob->num_psd_blocks; k++)
        tI[k] = prob->psd_block_orders[k];

    /* Unpack PSD svec → dense; same for slack s. */
    double *X_dense = (double *)malloc((size_t)psd_dense_total * sizeof(double));
    double *S_dense = result->slack_solution ? (double *)malloc((size_t)psd_dense_total * sizeof(double)) : NULL;
    {
        long long src = 0, dst = 0;
        for (int k = 0; k < prob->num_psd_blocks; k++)
        {
            int d = prob->psd_block_orders[k];
            unpack_svec_to_dense(d, result->primal_solution + src, X_dense + dst);
            if (S_dense)
                unpack_svec_to_dense(d, result->slack_solution + src, S_dense + dst);
            src += d * (d + 1) / 2;
            dst += d * d;
        }
    }

    /* Pack each array as NPY into memory. */
    zip_entry_t entries[24];
    int n_e = 0;
    uint8_t *buf;
    size_t sz;

    if (npy_pack_1d_f64(X_dense, (size_t)psd_dense_total, &buf, &sz))
        goto fail;
    add_entry(entries, &n_e, "X", buf, sz);

    if (npy_pack_1d_i64(tI, (size_t)prob->num_psd_blocks, &buf, &sz))
        goto fail;
    add_entry(entries, &n_e, "tI_size", buf, sz);

    if (prob->num_free > 0)
    {
        if (npy_pack_1d_f64(result->free_solution, (size_t)prob->num_free, &buf, &sz))
            goto fail;
        add_entry(entries, &n_e, "x_lin", buf, sz);
    }

    if (result->dual_solution)
    {
        if (npy_pack_1d_f64(result->dual_solution, (size_t)result->num_constraints, &buf, &sz))
            goto fail;
        add_entry(entries, &n_e, "y", buf, sz);
    }
    if (S_dense)
    {
        if (npy_pack_1d_f64(S_dense, (size_t)psd_dense_total, &buf, &sz))
            goto fail;
        add_entry(entries, &n_e, "s", buf, sz);
    }

    const struct
    {
        const char *name;
        double value;
    } numbers[] = {{"pobj", result->primal_objective_value},
                   {"dobj", result->dual_objective_value},
                   {"rel_primal_res", result->relative_primal_residual},
                   {"rel_dual_res", result->relative_dual_residual},
                   {"rel_obj_gap", result->relative_objective_gap},
                   {"rel_primal_cone_dist", result->relative_primal_cone_distance},
                   {"rel_dual_cone_dist", result->relative_dual_cone_distance},
                   {"rel_complementarity", result->relative_complementarity},
                   {"runtime_sec", result->solve_seconds},
                   {"presolve_sec", result->presolve_seconds},
                   {"ipm_sec", result->interior_point_seconds},
                   {"check_sec", result->check_seconds}};
    for (size_t i = 0; i < sizeof(numbers) / sizeof(numbers[0]); i++)
    {
        if (npy_pack_scalar_f64(numbers[i].value, &buf, &sz))
            goto fail;
        add_entry(entries, &n_e, numbers[i].name, buf, sz);
    }
    const struct
    {
        const char *name;
        int64_t value;
    } counts[] = {{"iters", result->iterations}, {"attempts", result->attempts}};
    for (size_t i = 0; i < sizeof(counts) / sizeof(counts[0]); i++)
    {
        if (npy_pack_scalar_i64(counts[i].value, &buf, &sz))
            goto fail;
        add_entry(entries, &n_e, counts[i].name, buf, sz);
    }
    const struct
    {
        const char *name, *value;
    } texts[] = {{"status", chainsdp_status_string(result->status)},
                 {"backend", backend_name(result->backend)},
                 {"presolve", presolve_name(result->presolve)},
                 {"schur_solver", schur_solver_name(result->schur_solver)}};
    for (size_t i = 0; i < sizeof(texts) / sizeof(texts[0]); i++)
    {
        if (npy_pack_scalar_str(texts[i].value, &buf, &sz))
            goto fail;
        add_entry(entries, &n_e, texts[i].name, buf, sz);
    }

    int rc = zip_write(path, entries, n_e);

    for (int i = 0; i < n_e; i++)
        free(entries[i].data);
    free(tI);
    free(X_dense);
    free(S_dense);
    return rc;

fail:
    for (int i = 0; i < n_e; i++)
        free(entries[i].data);
    free(tI);
    free(X_dense);
    free(S_dense);
    return 3;
}
