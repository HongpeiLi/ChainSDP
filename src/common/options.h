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

/* Runtime options of the solver.
 *
 * Every CHAINSDP_* environment variable the solver reads is declared once, with its
 * type and accepted range, in options.def, and read only through the accessors
 * below.  Its default, like every other number of the solver, lives in
 * parameters.h.  The environment is consulted at each call, so a caller that
 * changes the environment between solves (tests do) sees the new value.  An
 * absent, empty or invalid value yields the default; an invalid value is
 * reported once per option.
 *
 * An automatic solve (src/route) gives some options other values for each of
 * its attempts: chainsdp_options_apply puts them in place of the defaults, in
 * the calling thread, and a variable of the environment still wins over them.
 */

#include <stdio.h>

#ifdef __cplusplus
extern "C"
{
#endif

    typedef enum chainsdp_option_id_e
    {
#define CHAINSDP_BOOL(id, def, doc) CHAINSDP_OPT_##id,
#define CHAINSDP_INT(id, def, lo, hi, doc) CHAINSDP_OPT_##id,
#define CHAINSDP_DOUBLE(id, def, lo, hi, doc) CHAINSDP_OPT_##id,
#include "options.def"
#undef CHAINSDP_BOOL
#undef CHAINSDP_INT
#undef CHAINSDP_DOUBLE
        CHAINSDP_OPTION_COUNT
    } chainsdp_option_id_t;

    /* The value an attempt gives a BOOL, INT or DOUBLE option. */
    typedef struct
    {
        chainsdp_option_id_t id;
        double value;
    } chainsdp_option_setting_t;

    typedef struct
    {
        const chainsdp_option_setting_t *items; /* borrowed while they apply */
        int count;
    } chainsdp_option_settings_t;

    /* Applies settings to the calling thread, in place of those that applied, which it returns.
     * The solvers read their options on the thread that calls them. */
    chainsdp_option_settings_t chainsdp_options_apply(chainsdp_option_settings_t settings);

    /* The environment variable of an option. */
    const char *chainsdp_option_name(chainsdp_option_id_t id);

    int chainsdp_option_bool(chainsdp_option_id_t id);
    int chainsdp_option_int(chainsdp_option_id_t id);
    double chainsdp_option_double(chainsdp_option_id_t id);
    /* 1 when a valid value is set, by the variable or by a setting; 0 when none is; -1 when the
     * variable is invalid. */
    int chainsdp_option_state(chainsdp_option_id_t id);

    /* Warn about CHAINSDP_* variables in the environment that are not options (for
     * example a misspelled name).  Returns the number reported. */
    int chainsdp_options_check_environment(FILE *log);

#ifdef __cplusplus
}
#endif
