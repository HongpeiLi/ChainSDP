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

#include "env.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static const char *environment_text(const char *name)
{
    if (name == NULL || *name == '\0')
        return NULL;
    const char *text = getenv(name);
    return (text != NULL && *text != '\0') ? text : NULL;
}

static int has_leading_space(const char *text)
{
    return text != NULL && isspace((unsigned char)text[0]);
}

chainsdp_env_result_t chainsdp_env_get_bool(const char *name, int *value)
{
    if (value == NULL)
        return CHAINSDP_ENV_INVALID;
    const char *text = environment_text(name);
    if (text == NULL)
        return CHAINSDP_ENV_UNSET;
    if (strcmp(text, "1") == 0 || strcasecmp(text, "true") == 0 || strcasecmp(text, "yes") == 0 ||
        strcasecmp(text, "on") == 0)
    {
        *value = 1;
        return CHAINSDP_ENV_SET;
    }
    if (strcmp(text, "0") == 0 || strcasecmp(text, "false") == 0 || strcasecmp(text, "no") == 0 ||
        strcasecmp(text, "off") == 0)
    {
        *value = 0;
        return CHAINSDP_ENV_SET;
    }
    return CHAINSDP_ENV_INVALID;
}

chainsdp_env_result_t chainsdp_env_get_int(const char *name, int minimum, int maximum, int *value)
{
    if (value == NULL || minimum > maximum)
        return CHAINSDP_ENV_INVALID;
    const char *text = environment_text(name);
    if (text == NULL)
        return CHAINSDP_ENV_UNSET;
    if (has_leading_space(text))
        return CHAINSDP_ENV_INVALID;

    errno = 0;
    char *end = NULL;
    const long parsed = strtol(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0' || parsed < minimum || parsed > maximum)
        return CHAINSDP_ENV_INVALID;
    *value = (int)parsed;
    return CHAINSDP_ENV_SET;
}

chainsdp_env_result_t chainsdp_env_get_double(const char *name, double minimum, double maximum, double *value)
{
    if (value == NULL || !isfinite(minimum) || !isfinite(maximum) || minimum > maximum)
        return CHAINSDP_ENV_INVALID;
    const char *text = environment_text(name);
    if (text == NULL)
        return CHAINSDP_ENV_UNSET;
    if (has_leading_space(text))
        return CHAINSDP_ENV_INVALID;

    errno = 0;
    char *end = NULL;
    const double parsed = strtod(text, &end);
    if (errno == ERANGE || end == text || *end != '\0' || !isfinite(parsed) || parsed < minimum || parsed > maximum)
        return CHAINSDP_ENV_INVALID;
    *value = parsed;
    return CHAINSDP_ENV_SET;
}

void chainsdp_env_warn_invalid(const char *component, const char *name, const char *expected)
{
    const char *text = (name != NULL) ? getenv(name) : NULL;
    fprintf(stderr,
            "[%s] warning: ignoring invalid %s='%s' (expected %s)\n",
            component != NULL ? component : "config",
            name != NULL ? name : "environment variable",
            text != NULL ? text : "",
            expected != NULL ? expected : "a value");
}
