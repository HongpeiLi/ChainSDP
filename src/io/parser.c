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

#include "parser.h"
#include "utils.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

typedef enum
{
    FORMAT_UNKNOWN = 0,
    FORMAT_SDPA,
    FORMAT_MAT,
    FORMAT_CBF
} sdp_format_t;

static char *read_file_to_memory_transparent(const char *filename, size_t *out_size)
{
    gzFile file = gzopen(filename, "rb");
    if (!file)
    {
        fprintf(stderr, "[parser] error: cannot open %s\n", filename);
        return NULL;
    }

    size_t capacity = 10 * 1024 * 1024;
    size_t total_read = 0;
    char *buffer = (char *)safe_malloc(capacity);

    while (true)
    {
        if (total_read + 1024 * 1024 > capacity)
        {
            capacity *= 2;
            char *grown = (char *)realloc(buffer, capacity);
            if (!grown)
            {
                fprintf(stderr, "[parser] error: out of memory reading %s\n", filename);
                free(buffer);
                gzclose(file);
                return NULL;
            }
            buffer = grown;
        }
        const int bytes = gzread(file, buffer + total_read, 1024 * 1024);
        int status = Z_OK;
        (void)gzerror(file, &status);
        if (bytes < 0 || status != Z_OK)
        {
            /* Z_BUF_ERROR: the file ended inside its compressed data. zlib 1.3.2 says so after this read alone. */
            fprintf(stderr, "[parser] error: %s is %s\n", filename, status == Z_BUF_ERROR ? "incomplete" : "damaged");
            free(buffer);
            gzclose(file);
            return NULL;
        }
        if (bytes == 0)
            break;
        total_read += bytes;
    }
    gzclose(file);
    *out_size = total_read;
    return buffer;
}

/* A CBF file starts with the keyword VER on its own line, after optional '#' comment lines. */
static int is_cbf(const char *data, size_t size)
{
    const char *p = data, *end = data + size;
    for (;;)
    {
        while (p < end && isspace((unsigned char)*p))
            p++;
        if (p == end || *p != '#')
            break;
        while (p < end && *p != '\n')
            p++;
    }
    return end - p >= 3 && memcmp(p, "VER", 3) == 0 && (end - p == 3 || isspace((unsigned char)p[3]));
}

static sdp_format_t detect_format_from_memory(const char *data, size_t size)
{
    if (!data || size == 0)
        return FORMAT_UNKNOWN;

    if (size >= 10 && memcmp(data, "MATLAB 5.0", 10) == 0)
    {
        return FORMAT_MAT;
    }

    if (is_cbf(data, size))
    {
        return FORMAT_CBF;
    }

    const char *p = data;
    while (p < data + size && isspace((unsigned char)*p))
        p++;
    if (p < data + size && (*p == '"' || *p == '*' || isdigit((unsigned char)*p)))
    {
        return FORMAT_SDPA;
    }

    return FORMAT_UNKNOWN;
}

static int has_suffix(const char *s, const char *suf)
{
    size_t ls = strlen(s), lt = strlen(suf);
    if (lt > ls)
        return 0;
    return strcmp(s + ls - lt, suf) == 0;
}

chainsdp_model_t *chainsdp_model_read(const char *filename)
{
    if (has_suffix(filename, ".npz"))
    {
        LOG_DBG("[parser] format: ChainSDP model file\n");
        chainsdp_model_t *sdp = read_model_npz(filename);
        if (sdp && sdp->num_constraints > 0)
        {
            LOG_DBG("[parser] loaded m=%d, n_cones=%d\n", sdp->num_constraints, sdp->num_psd_blocks);
        }
        return sdp;
    }

    size_t size = 0;
    char *data = read_file_to_memory_transparent(filename, &size);
    if (!data)
        return NULL;

    sdp_format_t format = detect_format_from_memory(data, size);
    chainsdp_model_t *sdp = NULL;

    switch (format)
    {
        case FORMAT_SDPA:
            LOG_DBG("[parser] format: SDPA\n");
            sdp = parse_sdpa_from_memory(data, size);
            break;

        case FORMAT_MAT:
            LOG_DBG("[parser] format: MATLAB v5 MAT\n");
            sdp = handle_mat_from_memory(filename, data, size);
            break;

        case FORMAT_CBF:
            fprintf(stderr, "[parser] error: CBF input is not supported: %s\n", filename);
            break;

        default:
            fprintf(stderr, "[parser] error: unknown input format: %s\n", filename);
            break;
    }

    free(data);

    if (sdp && sdp->num_constraints > 0)
    {
        LOG_DBG("[parser] loaded m=%d, n_cones=%d\n", sdp->num_constraints, sdp->num_psd_blocks);
    }

    return sdp;
}

void chainsdp_model_free(chainsdp_model_t *sdp)
{
    if (!sdp)
        return;

    if (sdp->psd_constraints)
    {
        free(sdp->psd_constraints->constraint_ind);
        free(sdp->psd_constraints->block_ind);
        free(sdp->psd_constraints->row_ind);
        free(sdp->psd_constraints->col_ind);
        free(sdp->psd_constraints->val);
        free(sdp->psd_constraints);
    }

    if (sdp->psd_objective)
    {
        free(sdp->psd_objective->block_ind);
        free(sdp->psd_objective->row_ind);
        free(sdp->psd_objective->col_ind);
        free(sdp->psd_objective->val);
        free(sdp->psd_objective);
    }

    if (sdp->free_constraints)
    {
        free(sdp->free_constraints->row_ind);
        free(sdp->free_constraints->col_ind);
        free(sdp->free_constraints->val);
        free(sdp->free_constraints);
    }

    free(sdp->free_objective);
    free(sdp->right_hand_side);
    free(sdp->psd_block_orders);
    free(sdp->block_stage);
    free(sdp->constraint_stage);
    free(sdp);
}
