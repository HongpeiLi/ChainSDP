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

#include "schur_component_groups.hpp"

#include <cstddef>
#include <vector>

/* The factorization of the stage interiors: independent components, in groups of equal pattern, each a batch of
 * supernodal Cholesky factorizations. The trailing front of a component is its share of the reduced matrix. */
typedef struct gpu_component_supernodal_s gpu_component_supernodal_t;

typedef enum gpu_component_supernodal_status_e
{
    GPU_COMPONENT_SUPERNODAL_OK = 0,
    GPU_COMPONENT_SUPERNODAL_INVALID = 4301,
    GPU_COMPONENT_SUPERNODAL_MEMORY = 4302,
    GPU_COMPONENT_SUPERNODAL_VENDOR = 4303,
    GPU_COMPONENT_SUPERNODAL_OVERFLOW = 4304,
    GPU_COMPONENT_SUPERNODAL_NUMERIC = 4306
} gpu_component_supernodal_status_t;

typedef struct gpu_component_supernodal_stats_s
{
    int groups;
    int total_batches;
    std::size_t panel_bytes;
    std::size_t metadata_bytes;
    std::size_t total_bytes;
} gpu_component_supernodal_stats_t;

struct gpu_component_supernodal_create_input
{
    const std::vector<chainsdp::SchurSupernodalPlan> *plans = nullptr;
    const std::vector<int> *batch_sizes = nullptr;
    const std::vector<chainsdp::SchurSupernodalNumericSchedule> *schedules = nullptr;
    /* The entries of H between retained rows: positions in H and in the reduced matrix. */
    const std::vector<chainsdp::SchurSupernodalScaleEntry> *reduced_entries = nullptr;
    /* The retained rows of all columns: positions in the full and in the reduced vectors. */
    const std::vector<chainsdp::SchurSupernodalScaleEntry> *retained_entries = nullptr;
    int reduced_count = 0; /* entries of the reduced matrix */
    int reduced_n = 0;
    int n = 0;
    int nrhs = 0;                  /* most columns of a solve, at most three */
    std::size_t maximum_bytes = 0; /* budget of the device storage; 0 for none */
};

/* Allocates the device storage for the plans; NULL when they are invalid or exceed the budget. */
gpu_component_supernodal_t *gpu_component_supernodal_create(const gpu_component_supernodal_create_input &input);

/* Factors the components of H, scaled by powers of two, and writes the reduced matrix. One device flag covers all
 * steps: a value that is not finite or a pivot that is not positive anywhere gives NUMERIC. The first call builds the
 * CUDA graph that later ones launch again. */
int gpu_component_supernodal_factor(gpu_component_supernodal_t *backend,
                                    const double *d_source_values,
                                    double *d_reduced_values);

/* The two halves of a solve, queued on the stream: forward condenses the columns of d_full_rhs to d_reduced_rhs, and
 * backward recovers the full solutions from the reduced ones, after forward on the same columns. The caller reads the
 * status with consume_solve_status once the stream is synchronized. */
int gpu_component_supernodal_forward(gpu_component_supernodal_t *backend,
                                     const double *d_full_rhs,
                                     int active_rhs,
                                     double *d_reduced_rhs);
int gpu_component_supernodal_backward(gpu_component_supernodal_t *backend,
                                      const double *d_reduced_solution,
                                      int active_rhs,
                                      double *const *d_solutions);
int gpu_component_supernodal_consume_solve_status(gpu_component_supernodal_t *backend);

int gpu_component_supernodal_get_stats(const gpu_component_supernodal_t *backend,
                                       gpu_component_supernodal_stats_t *stats);
void gpu_component_supernodal_free(gpu_component_supernodal_t *backend);
