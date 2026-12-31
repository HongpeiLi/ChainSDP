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

#ifndef CHAINSDP_TEST_REQUIRE_H
#define CHAINSDP_TEST_REQUIRE_H

/* The failure check of the test programs, for C, C++ and CUDA.
 *
 * With CHAINSDP_TEST_NAME defined before this header, require(condition,
 * message) prints "<name> failed: <message>" and exits with EXIT_FAILURE.
 * Without it, C++ and CUDA tests get a require() that throws
 * std::runtime_error(message), for a main that reports the error and then
 * releases its GPU resources; CUDA tests also get checked(), which throws on a
 * CUDA error. */

#include <stdio.h>
#include <stdlib.h>

#ifdef CHAINSDP_TEST_NAME
static inline void require(int condition, const char *message)
{
    if (!condition)
    {
        fprintf(stderr, "%s failed: %s\n", CHAINSDP_TEST_NAME, message);
        exit(EXIT_FAILURE);
    }
}
#elif defined(__cplusplus)
#include <stdexcept>

static inline void require(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}

#ifdef __CUDACC__
static inline void checked(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
#endif
#endif

#endif /* CHAINSDP_TEST_REQUIRE_H */
