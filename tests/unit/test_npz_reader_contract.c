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

#include "npz_reader.h"

#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void put_u16(unsigned char *dst, uint16_t value)
{
    dst[0] = (unsigned char)(value & 0xffu);
    dst[1] = (unsigned char)(value >> 8);
}

static void put_u32(unsigned char *dst, uint32_t value)
{
    dst[0] = (unsigned char)(value & 0xffu);
    dst[1] = (unsigned char)((value >> 8) & 0xffu);
    dst[2] = (unsigned char)((value >> 16) & 0xffu);
    dst[3] = (unsigned char)(value >> 24);
}

static int write_minimal_npz(FILE *file)
{
    static const char name[] = "x.npy";
    static const char dict[] = "{'descr': '<f8', 'fortran_order': False, 'shape': (1,), }\n";
    const uint16_t header_len = (uint16_t)(sizeof(dict) - 1);
    const uint32_t npy_size = 10u + header_len + 8u;
    unsigned char local[30] = {0};
    unsigned char central[46] = {0};
    unsigned char eocd[22] = {0};
    unsigned char prefix[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, 0, 0};
    const double value = 1.25;

    put_u32(local, 0x04034b50u);
    put_u16(local + 4, 20);
    put_u16(local + 8, 0); /* stored */
    put_u32(local + 18, npy_size);
    put_u32(local + 22, npy_size);
    put_u16(local + 26, (uint16_t)(sizeof(name) - 1));

    put_u16(prefix + 8, header_len);

    put_u32(central, 0x02014b50u);
    put_u16(central + 4, 20);
    put_u16(central + 6, 20);
    put_u16(central + 10, 0);
    put_u32(central + 20, npy_size);
    put_u32(central + 24, npy_size);
    put_u16(central + 28, (uint16_t)(sizeof(name) - 1));

    const uint32_t central_offset = (uint32_t)(sizeof(local) + sizeof(name) - 1 + npy_size);
    const uint32_t central_size = (uint32_t)(sizeof(central) + sizeof(name) - 1);
    put_u32(eocd, 0x06054b50u);
    put_u16(eocd + 8, 1);
    put_u16(eocd + 10, 1);
    put_u32(eocd + 12, central_size);
    put_u32(eocd + 16, central_offset);

    return fwrite(local, 1, sizeof(local), file) != sizeof(local) ||
        fwrite(name, 1, sizeof(name) - 1, file) != sizeof(name) - 1 ||
        fwrite(prefix, 1, sizeof(prefix), file) != sizeof(prefix) || fwrite(dict, 1, header_len, file) != header_len ||
        fwrite(&value, 1, sizeof(value), file) != sizeof(value) ||
        fwrite(central, 1, sizeof(central), file) != sizeof(central) ||
        fwrite(name, 1, sizeof(name) - 1, file) != sizeof(name) - 1 ||
        fwrite(eocd, 1, sizeof(eocd), file) != sizeof(eocd);
}

int main(void)
{
    char path[] = "/tmp/chainsdp-npz-contract-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0)
        return 1;
    FILE *file = fdopen(fd, "wb");
    if (!file)
    {
        close(fd);
        unlink(path);
        return 1;
    }
    const int write_failed = write_minimal_npz(file);
    const int close_failed = fclose(file) != 0;
    if (write_failed || close_failed)
    {
        unlink(path);
        return 1;
    }

    npz_archive_t *archive = npz_read(path);
    unlink(path);
    if (!archive)
        return 1;
    const npz_entry_t *entry = npz_find(archive, "x");
    const int failed = !entry || entry->dtype != NPY_DTYPE_F64 || entry->n_elements != 1 || !entry->data ||
        fabs(*(const double *)entry->data - 1.25) > 1e-15;
    npz_free(archive);
    return failed;
}
