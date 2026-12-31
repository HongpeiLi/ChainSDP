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
#include "options.h"

#include "env.h"
#include "parameters.h"

#include <float.h>
#include <stdlib.h>
#include <string.h>

extern char **environ;

typedef enum option_type_e
{
    OPTION_BOOL,
    OPTION_INT,
    OPTION_DOUBLE
} option_type_t;

typedef struct option_entry_s
{
    const char *name; /* environment variable, "CHAINSDP_" + id */
    option_type_t type;
    double minimum, maximum; /* numeric range (unused for BOOL) */
    int int_default;
    double double_default;
} option_entry_t;

static const option_entry_t k_options[CHAINSDP_OPTION_COUNT] = {
#define CHAINSDP_BOOL(id, def, doc) {"CHAINSDP_" #id, OPTION_BOOL, 0, 1, (def), 0.0},
#define CHAINSDP_INT(id, def, lo, hi, doc) {"CHAINSDP_" #id, OPTION_INT, (lo), (hi), (def), 0.0},
#define CHAINSDP_DOUBLE(id, def, lo, hi, doc) {"CHAINSDP_" #id, OPTION_DOUBLE, (lo), (hi), 0, (def)},
#include "options.def"
#undef CHAINSDP_BOOL
#undef CHAINSDP_INT
#undef CHAINSDP_DOUBLE
};

static unsigned char g_warned[CHAINSDP_OPTION_COUNT];
static _Thread_local chainsdp_option_settings_t t_settings;

chainsdp_option_settings_t chainsdp_options_apply(chainsdp_option_settings_t settings)
{
    const chainsdp_option_settings_t previous = t_settings;
    t_settings = settings;
    return previous;
}

static const chainsdp_option_setting_t *setting(chainsdp_option_id_t id)
{
    for (int i = 0; i < t_settings.count; ++i)
        if (t_settings.items[i].id == id)
            return &t_settings.items[i];
    return NULL;
}

const char *chainsdp_option_name(chainsdp_option_id_t id)
{
    return id >= 0 && id < CHAINSDP_OPTION_COUNT ? k_options[id].name : NULL;
}

static const option_entry_t *entry(chainsdp_option_id_t id, option_type_t type)
{
    return (id >= 0 && id < CHAINSDP_OPTION_COUNT && k_options[id].type == type) ? &k_options[id] : NULL;
}

static void warn_invalid(chainsdp_option_id_t id, const char *expected)
{
    if (g_warned[id])
        return;
    g_warned[id] = 1;
    chainsdp_env_warn_invalid("options", k_options[id].name, expected);
}

int chainsdp_option_bool(chainsdp_option_id_t id)
{
    const option_entry_t *e = entry(id, OPTION_BOOL);
    if (!e)
        return 0;
    const chainsdp_option_setting_t *set = setting(id);
    const int unset = set ? set->value != 0.0 : e->int_default;
    int value = unset;
    if (chainsdp_env_get_bool(e->name, &value) == CHAINSDP_ENV_INVALID)
    {
        warn_invalid(id, "a boolean (1/0, true/false, yes/no, on/off)");
        value = unset;
    }
    return value;
}

int chainsdp_option_int(chainsdp_option_id_t id)
{
    const option_entry_t *e = entry(id, OPTION_INT);
    if (!e)
        return 0;
    const chainsdp_option_setting_t *set = setting(id);
    const int unset = set ? (int)set->value : e->int_default;
    int value = unset;
    if (chainsdp_env_get_int(e->name, (int)e->minimum, (int)e->maximum, &value) == CHAINSDP_ENV_INVALID)
    {
        warn_invalid(id, "an integer in the documented range");
        value = unset;
    }
    return value;
}

double chainsdp_option_double(chainsdp_option_id_t id)
{
    const option_entry_t *e = entry(id, OPTION_DOUBLE);
    if (!e)
        return 0.0;
    const chainsdp_option_setting_t *set = setting(id);
    const double unset = set ? set->value : e->double_default;
    double value = unset;
    if (chainsdp_env_get_double(e->name, e->minimum, e->maximum, &value) == CHAINSDP_ENV_INVALID)
    {
        warn_invalid(id, "a finite number in the documented range");
        value = unset;
    }
    return value;
}

int chainsdp_option_state(chainsdp_option_id_t id)
{
    if (id < 0 || id >= CHAINSDP_OPTION_COUNT)
        return 0;
    const option_entry_t *e = &k_options[id];
    const char *text = getenv(e->name);
    if (!text || !*text)
        return setting(id) != NULL;
    chainsdp_env_result_t result = CHAINSDP_ENV_SET;
    int ivalue;
    double dvalue;
    switch (e->type)
    {
        case OPTION_BOOL:
            result = chainsdp_env_get_bool(e->name, &ivalue);
            break;
        case OPTION_INT:
            result = chainsdp_env_get_int(e->name, (int)e->minimum, (int)e->maximum, &ivalue);
            break;
        case OPTION_DOUBLE:
            result = chainsdp_env_get_double(e->name, e->minimum, e->maximum, &dvalue);
            break;
    }
    return result == CHAINSDP_ENV_INVALID ? -1 : 1;
}

static int known_name(const char *name, size_t length)
{
    for (int i = 0; i < CHAINSDP_OPTION_COUNT; ++i)
    {
        const char *known = k_options[i].name;
        if (strlen(known) == length && strncmp(known, name, length) == 0)
            return 1;
    }
    return 0;
}

int chainsdp_options_check_environment(FILE *log)
{
    int unknown = 0;
    for (char **item = environ; item && *item; ++item)
    {
        if (strncmp(*item, "CHAINSDP_", sizeof("CHAINSDP_") - 1) != 0)
            continue;
        const char *equals = strchr(*item, '=');
        const size_t length = equals ? (size_t)(equals - *item) : strlen(*item);
        if (known_name(*item, length))
            continue;
        ++unknown;
        if (log)
            fprintf(log, "[options] warning: %.*s is not a solver option; ignored\n", (int)length, *item);
    }
    return unknown;
}
