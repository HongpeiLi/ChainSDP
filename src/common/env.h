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

#ifdef __cplusplus
extern "C"
{
#endif

    /* Strict parsing of one environment variable, behind options.c.
     *
     * Empty or absent variables are UNSET and leave the output unchanged.
     * Malformed, non-finite, or out-of-range values are INVALID and also leave
     * the output unchanged, so callers initialize the output with the default.
     */
    typedef enum chainsdp_env_result_e
    {
        CHAINSDP_ENV_INVALID = -1,
        CHAINSDP_ENV_UNSET = 0,
        CHAINSDP_ENV_SET = 1
    } chainsdp_env_result_t;

    chainsdp_env_result_t chainsdp_env_get_bool(const char *name, int *value);
    chainsdp_env_result_t chainsdp_env_get_int(const char *name, int minimum, int maximum, int *value);
    chainsdp_env_result_t chainsdp_env_get_double(const char *name, double minimum, double maximum, double *value);

    /* Emit one consistently formatted diagnostic for a rejected setting. */
    void chainsdp_env_warn_invalid(const char *component, const char *name, const char *expected);

#ifdef __cplusplus
}
#endif
