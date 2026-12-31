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

#include "ipm_gpu_linear_common.cuh"
#include "schur_supernodal_plan.hpp"
#include <cuda_runtime.h>
#include <cmath>

namespace chainsdp_component_updates
{

using chainsdp_gpu_linear::accumulate_product_dd;
using chainsdp_gpu_linear::subtract_dd;

/* Keep the local Cholesky factor in compensated arithmetic, but use the
 * hardware FP64 FMA path for repeated triangular transactions. Every native
 * result is certified against the complete Schur operator before the IPM can
 * consume it, so solve roundoff is handled by checked refinement/replay
 * instead of paying double-double cost in every forward/backward pass. */
__device__ __forceinline__ void accumulate_product_fp64(double lhs, double rhs, double *sum)
{
    *sum = fma(lhs, rhs, *sum);
}

__device__ __forceinline__ double subtract_fp64(double value, double sum)
{
    return value - sum;
}

__device__ __forceinline__ double assemble_supernode_entry(const double *batch_panels,
                                                           int target_offset,
                                                           int target_rows,
                                                           int row,
                                                           int column,
                                                           int task_begin,
                                                           int task_end,
                                                           const chainsdp::SchurSupernodalUpdate *__restrict__ tasks,
                                                           const int *__restrict__ task_row_maps,
                                                           const int *__restrict__ node_offsets,
                                                           const int *__restrict__ node_rows,
                                                           const int *__restrict__ node_widths)
{
    const double original = batch_panels[target_offset + column * target_rows + row];
    double update_high = 0.0;
    double update_low = 0.0;
    for (int task_index = task_begin; task_index < task_end; ++task_index)
    {
        const chainsdp::SchurSupernodalUpdate task = tasks[task_index];
        const int *mapping = task_row_maps + task.map_offset;
        const int source_column_row = mapping[column];
        const int source_target_row = mapping[row];
        if (source_column_row < 0 || source_target_row < 0)
            continue;
        const int source_rows = node_rows[task.source];
        const int source_width = node_widths[task.source];
        const double *source = batch_panels + node_offsets[task.source];
        for (int k = 0; k < source_width; ++k)
        {
            accumulate_product_dd(source[k * source_rows + source_target_row],
                                  source[k * source_rows + source_column_row],
                                  &update_high,
                                  &update_low);
        }
    }
    return subtract_dd(original, update_high, update_low);
}

__global__ void k_assemble_supernode_updates(int batch_size,
                                             int panel_stride,
                                             int target_offset,
                                             int target_rows,
                                             int target_width,
                                             int task_begin,
                                             int task_end,
                                             const chainsdp::SchurSupernodalUpdate *__restrict__ tasks,
                                             const int *__restrict__ task_row_maps,
                                             const int *__restrict__ node_offsets,
                                             const int *__restrict__ node_rows,
                                             const int *__restrict__ node_widths,
                                             double *__restrict__ panels)
{
    const std::size_t entries = static_cast<std::size_t>(target_rows) * target_width;
    const std::size_t linear = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = entries * static_cast<std::size_t>(batch_size);
    if (linear >= total)
        return;
    const int batch = static_cast<int>(linear / entries);
    const int entry = static_cast<int>(linear - batch * entries);
    const int column = entry / target_rows;
    const int row = entry - column * target_rows;
    if (row < column)
        return;

    double *batch_panels = panels + static_cast<std::size_t>(batch) * panel_stride;
    batch_panels[target_offset + entry] = assemble_supernode_entry(batch_panels,
                                                                   target_offset,
                                                                   target_rows,
                                                                   row,
                                                                   column,
                                                                   task_begin,
                                                                   task_end,
                                                                   tasks,
                                                                   task_row_maps,
                                                                   node_offsets,
                                                                   node_rows,
                                                                   node_widths);
}

} // namespace chainsdp_component_updates
