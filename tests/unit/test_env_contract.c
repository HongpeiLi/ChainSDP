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

#include "env.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(condition)                                                                                               \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(condition))                                                                                              \
        {                                                                                                              \
            fprintf(stderr, "environment contract failed at line %d: %s\n", __LINE__, #condition);                     \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)

int main(void)
{
    const char *name = "CHAINSDP_TEST_ENV_CONTRACT";
    int integer = 17;
    double real = 3.0;

    unsetenv(name);
    CHECK(chainsdp_env_get_bool(name, &integer) == CHAINSDP_ENV_UNSET);
    CHECK(integer == 17);

    setenv(name, "on", 1);
    CHECK(chainsdp_env_get_bool(name, &integer) == CHAINSDP_ENV_SET);
    CHECK(integer == 1);
    setenv(name, "false", 1);
    CHECK(chainsdp_env_get_bool(name, &integer) == CHAINSDP_ENV_SET);
    CHECK(integer == 0);
    setenv(name, "2", 1);
    CHECK(chainsdp_env_get_bool(name, &integer) == CHAINSDP_ENV_INVALID);
    CHECK(integer == 0);

    setenv(name, "-4", 1);
    CHECK(chainsdp_env_get_int(name, -5, 5, &integer) == CHAINSDP_ENV_SET);
    CHECK(integer == -4);
    setenv(name, "6", 1);
    CHECK(chainsdp_env_get_int(name, -5, 5, &integer) == CHAINSDP_ENV_INVALID);
    setenv(name, "1trailing", 1);
    CHECK(chainsdp_env_get_int(name, INT_MIN, INT_MAX, &integer) == CHAINSDP_ENV_INVALID);
    setenv(name, " 1", 1);
    CHECK(chainsdp_env_get_int(name, INT_MIN, INT_MAX, &integer) == CHAINSDP_ENV_INVALID);

    setenv(name, "1.25e-4", 1);
    CHECK(chainsdp_env_get_double(name, 0.0, 1.0, &real) == CHAINSDP_ENV_SET);
    CHECK(fabs(real - 1.25e-4) < 1e-20);
    setenv(name, "nan", 1);
    CHECK(chainsdp_env_get_double(name, -1.0, 1.0, &real) == CHAINSDP_ENV_INVALID);
    /* DBL_TRUE_MIN..DBL_MAX accepts positive finite numbers only. */
    setenv(name, "inf", 1);
    CHECK(chainsdp_env_get_double(name, DBL_TRUE_MIN, DBL_MAX, &real) == CHAINSDP_ENV_INVALID);
    setenv(name, "0", 1);
    CHECK(chainsdp_env_get_double(name, DBL_TRUE_MIN, DBL_MAX, &real) == CHAINSDP_ENV_INVALID);
    setenv(name, "1e-300", 1);
    CHECK(chainsdp_env_get_double(name, DBL_TRUE_MIN, DBL_MAX, &real) == CHAINSDP_ENV_SET);

    setenv(name, "", 1);
    CHECK(chainsdp_env_get_bool(name, &integer) == CHAINSDP_ENV_UNSET);
    unsetenv(name);
    return 0;
}
