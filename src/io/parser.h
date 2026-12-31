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

#include <chainsdp/problem.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C"
{
#endif
    chainsdp_model_t *read_mat_smart(const char *filename);
    chainsdp_model_t *parse_sdpa_from_memory(char *data, size_t size);
    chainsdp_model_t *handle_mat_from_memory(const char *original_filename, char *data, size_t size);
    chainsdp_model_t *read_model_npz(const char *filename);

#ifdef __cplusplus
}
#endif
