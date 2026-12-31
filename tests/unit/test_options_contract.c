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
/* Contract of the options table: defaults, typed parsing, invalid values,
 * runtime re-reads, and the unknown-variable check. */
#include "options.h"
#include "parameters.h"

#include <stdio.h>
#include <stdlib.h>

static int failures = 0;
#define CHECK(cond)                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(cond))                                                                                                   \
        {                                                                                                              \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);                                   \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)

int main(void)
{
    unsetenv("CHAINSDP_CPU_MULTI_CENTERING");
    unsetenv("CHAINSDP_PARDISO_THREADS");
    CHECK(chainsdp_option_bool(CHAINSDP_OPT_CPU_MULTI_CENTERING) == 0);
    CHECK(chainsdp_option_int(CHAINSDP_OPT_PARDISO_THREADS) == CHAINSDP_PARDISO_THREADS_DEFAULT);
    CHECK(chainsdp_option_state(CHAINSDP_OPT_PARDISO_THREADS) == 0);

    setenv("CHAINSDP_CPU_MULTI_CENTERING", "1", 1);
    CHECK(chainsdp_option_bool(CHAINSDP_OPT_CPU_MULTI_CENTERING) == 1);
    setenv("CHAINSDP_CPU_MULTI_CENTERING", "off", 1);
    CHECK(chainsdp_option_bool(CHAINSDP_OPT_CPU_MULTI_CENTERING) == 0);
    setenv("CHAINSDP_CPU_MULTI_CENTERING", "", 1); /* empty means unset */
    CHECK(chainsdp_option_bool(CHAINSDP_OPT_CPU_MULTI_CENTERING) == 0);
    setenv("CHAINSDP_CPU_MULTI_CENTERING", "2", 1); /* invalid: default */
    CHECK(chainsdp_option_bool(CHAINSDP_OPT_CPU_MULTI_CENTERING) == 0);
    CHECK(chainsdp_option_state(CHAINSDP_OPT_CPU_MULTI_CENTERING) == -1);

    setenv("CHAINSDP_PARDISO_THREADS", "3", 1);
    CHECK(chainsdp_option_int(CHAINSDP_OPT_PARDISO_THREADS) == 3);
    CHECK(chainsdp_option_state(CHAINSDP_OPT_PARDISO_THREADS) == 1);
    setenv("CHAINSDP_PARDISO_THREADS", "0", 1); /* out of range: default */
    CHECK(chainsdp_option_int(CHAINSDP_OPT_PARDISO_THREADS) == CHAINSDP_PARDISO_THREADS_DEFAULT);
    unsetenv("CHAINSDP_PARDISO_THREADS");

    unsetenv("CHAINSDP_GPU_NEWTON_PRIMAL_WEIGHT");
    CHECK(chainsdp_option_double(CHAINSDP_OPT_GPU_NEWTON_PRIMAL_WEIGHT) == 1.0);
    CHECK(chainsdp_option_state(CHAINSDP_OPT_GPU_NEWTON_PRIMAL_WEIGHT) == 0);
    setenv("CHAINSDP_GPU_NEWTON_PRIMAL_WEIGHT", "2.5e1", 1);
    CHECK(chainsdp_option_double(CHAINSDP_OPT_GPU_NEWTON_PRIMAL_WEIGHT) == 25.0);
    CHECK(chainsdp_option_state(CHAINSDP_OPT_GPU_NEWTON_PRIMAL_WEIGHT) == 1);
    setenv("CHAINSDP_GPU_NEWTON_PRIMAL_WEIGHT", "0.5", 1); /* out of range: default */
    CHECK(chainsdp_option_double(CHAINSDP_OPT_GPU_NEWTON_PRIMAL_WEIGHT) == 1.0);
    CHECK(chainsdp_option_state(CHAINSDP_OPT_GPU_NEWTON_PRIMAL_WEIGHT) == -1);
    unsetenv("CHAINSDP_GPU_NEWTON_PRIMAL_WEIGHT");

    /* Settings replace the defaults, below the environment, until they are taken back. */
    const chainsdp_option_setting_t items[] = {
        {CHAINSDP_OPT_CPU_MULTI_CENTERING, 1},
        {CHAINSDP_OPT_PARDISO_THREADS, 7},
        {CHAINSDP_OPT_GPU_NEWTON_PRIMAL_WEIGHT, 12.5},
    };
    const chainsdp_option_settings_t previous = chainsdp_options_apply((chainsdp_option_settings_t){items, 3});
    CHECK(previous.count == 0);
    CHECK(chainsdp_option_bool(CHAINSDP_OPT_CPU_MULTI_CENTERING) == 1);
    CHECK(chainsdp_option_int(CHAINSDP_OPT_PARDISO_THREADS) == 7);
    CHECK(chainsdp_option_double(CHAINSDP_OPT_GPU_NEWTON_PRIMAL_WEIGHT) == 12.5);
    CHECK(chainsdp_option_state(CHAINSDP_OPT_GPU_NEWTON_PRIMAL_WEIGHT) == 1);
    setenv("CHAINSDP_PARDISO_THREADS", "2", 1);
    CHECK(chainsdp_option_int(CHAINSDP_OPT_PARDISO_THREADS) == 2);
    setenv("CHAINSDP_PARDISO_THREADS", "0", 1); /* invalid: the setting */
    CHECK(chainsdp_option_int(CHAINSDP_OPT_PARDISO_THREADS) == 7);
    unsetenv("CHAINSDP_PARDISO_THREADS");
    CHECK(chainsdp_options_apply(previous).items == items);
    CHECK(chainsdp_option_int(CHAINSDP_OPT_PARDISO_THREADS) == CHAINSDP_PARDISO_THREADS_DEFAULT);
    CHECK(chainsdp_option_state(CHAINSDP_OPT_GPU_NEWTON_PRIMAL_WEIGHT) == 0);

    /* Every CHAINSDP_* variable that is not an option is reported. */
    unsetenv("CHAINSDP_CPU_MULTI_CENTERING");
    setenv("CHAINSDP_NOT_AN_OPTION_FOR_TEST", "1", 1);
    const int before = chainsdp_options_check_environment(NULL);
    CHECK(before >= 1);
    unsetenv("CHAINSDP_NOT_AN_OPTION_FOR_TEST");
    CHECK(chainsdp_options_check_environment(NULL) == before - 1);

    if (failures)
        return 1;
    puts("options contract: ok");
    return 0;
}
