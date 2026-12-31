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

#include "ipm_gpu_component_supernodal.cuh"
#include "ipm_gpu_component_updates.cuh"
#include "schur_panel_batch_schedule.hpp"

#include "ipm_gpu_internal.cuh"
#include "ipm_gpu_linear_common.cuh"
#include "parameters.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <new>
#include <utility>
#include <vector>

namespace
{

struct NodeLaunch
{
    int panel_offset = 0;
    int first_column = 0;
    int row_offset = 0;
    int rows = 0;
    int width = 0;
    int task_begin = 0;
    int task_end = 0;
};

struct DeviceGroup
{
    int batches = 0;
    std::size_t panel_entries = 0;
    double *d_initial = nullptr;
    double *d_work = nullptr;
    void *d_metadata_arena = nullptr;
    chainsdp::SchurSupernodalUpdate *d_tasks = nullptr;
    int *d_task_row_maps = nullptr;
    int *d_node_offsets = nullptr;
    int *d_node_rows = nullptr;
    int *d_node_widths = nullptr;
    int *d_node_task_offsets = nullptr;
    int *d_node_row_offsets = nullptr;
    int *d_node_row_indices = nullptr;
    int *d_level_nodes = nullptr;
    double **d_top_pointers = nullptr;
    double **d_below_pointers = nullptr;
    double **d_rhs_pointers = nullptr;
    int *d_factor_info = nullptr;
    chainsdp::SchurSupernodalScaleEntry *d_scale_entries = nullptr;
    chainsdp::SchurSupernodalValueEntry *d_value_entries = nullptr;
    chainsdp::SchurSupernodalFrontEntry *d_front_entries = nullptr;
    int *d_front_offsets = nullptr;
    int *d_front_targets = nullptr;
    chainsdp::SchurSupernodalRhsEntry *d_rhs_entries = nullptr;
    chainsdp::SchurSupernodalRhsEntry *d_front_solution_entries = nullptr;
    chainsdp::SchurSupernodalRhsEntry *d_interior_solution_entries = nullptr;
    double *d_scales = nullptr;
    double *d_vectors = nullptr;
    int scale_entries = 0;
    int value_entries = 0;
    int front_targets = 0;
    int plan_n = 0;
    int nrhs = 0;
    int front_node = -1;
    std::vector<NodeLaunch> launches;
    std::vector<int> level_offsets;
    std::vector<int> level_nodes;
    cudaEvent_t level_gate = nullptr;
    std::vector<cudaEvent_t> level_done;
};

/* Immutable indirection used by the solve-wide packing/reduction kernels.
 * The expensive numeric graphs remain grouped by symbolic template, while
 * cheap boundary work from all groups is submitted in one launch. */
struct DeviceSolveGroup
{
    const chainsdp::SchurSupernodalRhsEntry *rhs_entries = nullptr;
    const chainsdp::SchurSupernodalRhsEntry *front_solution_entries = nullptr;
    const chainsdp::SchurSupernodalRhsEntry *interior_solution_entries = nullptr;
    const double *scales = nullptr;
    double *vectors = nullptr;
};

struct SolveGroupRange
{
    int group = 0;
    int begin = 0;
    int count = 0;
};

struct SolveCondensedEntry
{
    int group = 0;
    int source = 0;
};

/* The most columns of one solve: a pair, and the base solve of an SOC with it. */
constexpr int kMaximumRhs = 3;

enum SolveTaskKind
{
    kSolveClearVectors,
    kSolvePackRhs,
    kSolvePackFront,
    kSolveScatterInterior,
    kSolveTaskKindCount
};

enum GroupArenaSlot
{
    kArenaTasks,
    kArenaTaskRowMaps,
    kArenaNodeOffsets,
    kArenaNodeRows,
    kArenaNodeWidths,
    kArenaNodeTaskOffsets,
    kArenaNodeRowOffsets,
    kArenaNodeRowIndices,
    kArenaLevelNodes,
    kArenaTopPointers,
    kArenaBelowPointers,
    kArenaRhsPointers,
    kArenaFactorInfo,
    kArenaScaleEntries,
    kArenaValueEntries,
    kArenaFrontEntries,
    kArenaFrontOffsets,
    kArenaFrontTargets,
    kArenaRhsEntries,
    kArenaFrontSolutionEntries,
    kArenaInteriorSolutionEntries,
    kArenaScales,
    kArenaVectors,
    kArenaSlotCount
};

struct GroupArenaLayout
{
    std::array<std::size_t, kArenaSlotCount> offsets{};
    std::size_t bytes = 0;
};

using namespace chainsdp_component_updates;
using chainsdp_gpu_linear::checked_add;
using chainsdp_gpu_linear::checked_add_product;
using chainsdp_gpu_linear::checked_product;

constexpr int kSmallFactorThreads = 128;
constexpr int kSmallSolveThreads = 256;
constexpr int kLevelForwardThreads = 256;
/* The cuBLAS workspace of a lane in the graphs of one group. The graphs of the groups run at the same time and share
 * the handles of the lanes, so each has workspaces of its own. */
constexpr std::size_t kBlasWorkspaceBytes = 64U << 10;

/* One CTA owns one batch panel. The top square block is factored column by
 * column while the same column update solves every trailing row, replacing a
 * tiny batched POTRF followed by a right-side TRSM. */
__device__ __forceinline__ void factor_small_panel(
    int batch, int panel_stride, int panel_offset, int panel_rows, int panel_width, double *panels, int *factor_info)
{
    double *panel = panels + static_cast<std::size_t>(batch) * panel_stride + panel_offset;
    __shared__ double pivot;
    __shared__ int failed;
    if (threadIdx.x == 0)
    {
        factor_info[batch] = 0;
        failed = 0;
    }
    __syncthreads();
    for (int column = 0; column < panel_width; ++column)
    {
        if (threadIdx.x == 0)
        {
            double high = 0.0;
            double low = 0.0;
            for (int k = 0; k < column; ++k)
            {
                const double value = panel[k * panel_rows + column];
                accumulate_product_dd(value, value, &high, &low);
            }
            const double diagonal = subtract_dd(panel[column * panel_rows + column], high, low);
            if (!isfinite(diagonal) || diagonal <= 0.0)
            {
                factor_info[batch] = column + 1;
                failed = 1;
                pivot = 0.0;
            }
            else
            {
                pivot = sqrt(diagonal);
                panel[column * panel_rows + column] = pivot;
            }
        }
        __syncthreads();
        if (failed)
            return;
        for (int row = column + 1 + static_cast<int>(threadIdx.x); row < panel_rows;
             row += static_cast<int>(blockDim.x))
        {
            double high = 0.0;
            double low = 0.0;
            for (int k = 0; k < column; ++k)
                accumulate_product_dd(panel[k * panel_rows + row], panel[k * panel_rows + column], &high, &low);
            panel[column * panel_rows + row] = subtract_dd(panel[column * panel_rows + row], high, low) / pivot;
        }
        __syncthreads();
    }
}

/* Nodes in one symbolic level are independent. One launch packs every small
 * panel in that level into CTAs, avoiding per-stream graph nodes while
 * retaining the same per-panel arithmetic and level barrier. */
__global__ void k_assemble_factor_small_level(int batch_size,
                                              int panel_stride,
                                              int level_begin,
                                              int level_nodes,
                                              int front_node,
                                              int maximum_width,
                                              const int *__restrict__ ordered_nodes,
                                              const int *__restrict__ node_panel_offsets,
                                              const int *__restrict__ node_rows,
                                              const int *__restrict__ node_widths,
                                              const int *__restrict__ node_task_offsets,
                                              const chainsdp::SchurSupernodalUpdate *__restrict__ tasks,
                                              const int *__restrict__ task_row_maps,
                                              double *__restrict__ panels,
                                              int *__restrict__ factor_info)
{
    const int ordinal = static_cast<int>(blockIdx.x) / batch_size;
    const int batch = static_cast<int>(blockIdx.x) - ordinal * batch_size;
    if (ordinal >= level_nodes)
        return;
    const int node = ordered_nodes[level_begin + ordinal];
    const int width = node_widths[node];
    if (node == front_node || width <= 0 || width > maximum_width)
        return;
    const int rows = node_rows[node];
    const int panel_offset = node_panel_offsets[node];
    double *batch_panels = panels + static_cast<std::size_t>(batch) * panel_stride;
    const std::size_t entries = static_cast<std::size_t>(rows) * static_cast<std::size_t>(width);
    for (std::size_t entry = threadIdx.x; entry < entries; entry += blockDim.x)
    {
        const int column = static_cast<int>(entry / rows);
        const int row = static_cast<int>(entry - static_cast<std::size_t>(column) * rows);
        if (row < column)
            continue;
        batch_panels[panel_offset + entry] = assemble_supernode_entry(batch_panels,
                                                                      panel_offset,
                                                                      rows,
                                                                      row,
                                                                      column,
                                                                      node_task_offsets[node],
                                                                      node_task_offsets[node + 1],
                                                                      tasks,
                                                                      task_row_maps,
                                                                      node_panel_offsets,
                                                                      node_rows,
                                                                      node_widths);
    }
    __syncthreads();
    factor_small_panel(batch,
                       panel_stride,
                       panel_offset,
                       rows,
                       width,
                       panels,
                       factor_info + static_cast<std::size_t>(node) * batch_size);
}

/* A power of two near 1/sqrt(diagonal), so that scaling a component on both sides is exact. For every finite positive
 * diagonal, subnormal ones included, it is finite and normal, and the scaled diagonal lies in [1, 4). */
__device__ __forceinline__ double diagonal_scale(double diagonal)
{
    int exponent = 0;
    frexp(diagonal, &exponent);
    const int floor_log2 = exponent - 1;
    const int half_floor = floor_log2 >= 0 ? floor_log2 / 2 : -((-floor_log2 + 1) / 2);
    return ldexp(1.0, -half_floor);
}

__global__ void k_pack_scales(const double *__restrict__ source,
                              const chainsdp::SchurSupernodalScaleEntry *__restrict__ entries,
                              int count,
                              double *__restrict__ scales,
                              int *__restrict__ invalid)
{
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= count)
        return;
    const chainsdp::SchurSupernodalScaleEntry entry = entries[index];
    const double diagonal = source[entry.source];
    if (!isfinite(diagonal) || diagonal <= 0.0)
    {
        atomicExch(invalid, 1);
        scales[entry.destination] = 0.0;
        return;
    }
    scales[entry.destination] = diagonal_scale(diagonal);
}

/* Factor graphs write one POTRF status per interior panel.  The common case is
 * all zero, so reduce those device-side statuses to the shared invalid flag
 * instead of copying every status to pageable host memory on every IPM
 * iteration.  Detailed group/node/batch diagnostics are recovered only on
 * the exceptional path. */
__global__ void
k_detect_factor_failure(const int *__restrict__ factor_info, std::size_t count, int *__restrict__ invalid)
{
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < count;
         index += stride)
    {
        if (factor_info[index] != 0)
        {
            atomicExch(invalid, 1);
            return;
        }
    }
}

__global__ void k_pack_values(const double *__restrict__ source,
                              const chainsdp::SchurSupernodalValueEntry *__restrict__ entries,
                              int count,
                              const double *__restrict__ scales,
                              double *__restrict__ panels,
                              int *__restrict__ invalid)
{
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= count)
        return;
    const chainsdp::SchurSupernodalValueEntry entry = entries[index];
    double value = source[entry.source];
    if (!isfinite(value))
    {
        atomicExch(invalid, 1);
        value = 0.0;
    }
    value *= scales[entry.row_scale];
    if (entry.column_scale >= 0)
        value *= scales[entry.column_scale];
    if (!isfinite(value))
    {
        atomicExch(invalid, 1);
        value = 0.0;
    }
    panels[entry.destination] = value;
}

__global__ void k_gather_reduced_values(const double *__restrict__ source,
                                        const chainsdp::SchurSupernodalScaleEntry *__restrict__ entries,
                                        int count,
                                        double *__restrict__ reduced,
                                        int *__restrict__ invalid)
{
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= count)
        return;
    const chainsdp::SchurSupernodalScaleEntry entry = entries[index];
    const double value = source[entry.source];
    if (!isfinite(value))
    {
        atomicExch(invalid, 1);
        return;
    }
    reduced[entry.destination] = value;
}

__global__ void k_gather_reduced_rhs(const double *__restrict__ source,
                                     const chainsdp::SchurSupernodalScaleEntry *__restrict__ entries,
                                     int count,
                                     int active_rhs,
                                     int reduced_n,
                                     double *__restrict__ reduced,
                                     int *__restrict__ invalid)
{
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= count)
        return;
    const chainsdp::SchurSupernodalScaleEntry entry = entries[index];
    if (entry.destination / reduced_n >= active_rhs)
        return;
    const double value = source[entry.source];
    if (!isfinite(value))
    {
        atomicExch(invalid, 1);
        return;
    }
    reduced[entry.destination] = value;
}

__global__ void k_accumulate_component_fronts(const double *__restrict__ panels,
                                              const chainsdp::SchurSupernodalFrontEntry *__restrict__ entries,
                                              const int *__restrict__ offsets,
                                              const int *__restrict__ targets,
                                              int target_count,
                                              double *__restrict__ reduced,
                                              int *__restrict__ invalid)
{
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= target_count)
        return;
    double high = 0.0;
    double low = 0.0;
    for (int p = offsets[index]; p < offsets[index + 1]; ++p)
    {
        const double value = panels[entries[p].source];
        if (!isfinite(value))
        {
            atomicExch(invalid, 1);
            return;
        }
        const double sum = high + value;
        const double virtual_value = sum - high;
        const double error = (high - (sum - virtual_value)) + (value - virtual_value);
        const double combined = low + error;
        const double normalized = sum + combined;
        low = combined - (normalized - sum);
        high = normalized;
    }
    const double total = reduced[targets[index]] + (high + low);
    if (!isfinite(total))
        atomicExch(invalid, 1);
    reduced[targets[index]] = total;
}

__global__ void k_clear_group_vectors(const DeviceSolveGroup *__restrict__ groups,
                                      const SolveGroupRange *__restrict__ tasks)
{
    const SolveGroupRange task = tasks[blockIdx.x];
    const int local = static_cast<int>(threadIdx.x);
    if (local >= task.count)
        return;
    groups[task.group].vectors[task.begin + local] = 0.0;
}

__global__ void k_pack_group_rhs(const double *__restrict__ source,
                                 const DeviceSolveGroup *__restrict__ groups,
                                 const SolveGroupRange *__restrict__ tasks,
                                 int active_rhs,
                                 int *__restrict__ invalid)
{
    const SolveGroupRange task = tasks[blockIdx.x];
    const int local = static_cast<int>(threadIdx.x);
    if (local >= task.count)
        return;
    const DeviceSolveGroup group = groups[task.group];
    const chainsdp::SchurSupernodalRhsEntry entry = group.rhs_entries[task.begin + local];
    if (entry.rhs >= active_rhs)
        return;
    double value = source[entry.source] * group.scales[entry.scale];
    if (!isfinite(value))
    {
        atomicExch(invalid, 1);
        value = 0.0;
    }
    group.vectors[entry.destination] = value;
}

__global__ void k_pack_group_front_solution(const double *__restrict__ reduced_solution,
                                            const DeviceSolveGroup *__restrict__ groups,
                                            const SolveGroupRange *__restrict__ tasks,
                                            int active_rhs,
                                            int *__restrict__ invalid)
{
    const SolveGroupRange task = tasks[blockIdx.x];
    const int local = static_cast<int>(threadIdx.x);
    if (local >= task.count)
        return;
    const DeviceSolveGroup group = groups[task.group];
    const chainsdp::SchurSupernodalRhsEntry entry = group.front_solution_entries[task.begin + local];
    if (entry.rhs >= active_rhs)
        return;
    const double value = reduced_solution[entry.source];
    if (!isfinite(value))
    {
        atomicExch(invalid, 1);
        return;
    }
    group.vectors[entry.destination] = value;
}

__global__ void k_scatter_group_interior_solution(const DeviceSolveGroup *__restrict__ groups,
                                                  const SolveGroupRange *__restrict__ tasks,
                                                  int active_rhs,
                                                  double *__restrict__ full_solution,
                                                  int *__restrict__ invalid)
{
    const SolveGroupRange task = tasks[blockIdx.x];
    const int local = static_cast<int>(threadIdx.x);
    if (local >= task.count)
        return;
    const DeviceSolveGroup group = groups[task.group];
    const chainsdp::SchurSupernodalRhsEntry entry = group.interior_solution_entries[task.begin + local];
    if (entry.rhs >= active_rhs)
        return;
    const double value = group.vectors[entry.source] * group.scales[entry.scale];
    if (!isfinite(value))
    {
        atomicExch(invalid, 1);
        return;
    }
    full_solution[entry.destination] = value;
}

__global__ void k_accumulate_group_condensed_rhs(const DeviceSolveGroup *__restrict__ groups,
                                                 const SolveCondensedEntry *__restrict__ entries,
                                                 const int *__restrict__ offsets,
                                                 const int *__restrict__ targets,
                                                 int target_count,
                                                 int active_rhs,
                                                 int reduced_n,
                                                 double *__restrict__ reduced,
                                                 int *__restrict__ invalid)
{
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= target_count)
        return;
    const int target = targets[index];
    if (target / reduced_n >= active_rhs)
        return;
    double high = 0.0;
    double low = 0.0;
    for (int p = offsets[index]; p < offsets[index + 1]; ++p)
    {
        const SolveCondensedEntry entry = entries[p];
        const double value = groups[entry.group].vectors[entry.source];
        if (!isfinite(value))
        {
            atomicExch(invalid, 1);
            return;
        }
        const double sum = high + value;
        const double virtual_value = sum - high;
        const double error = (high - (sum - virtual_value)) + (value - virtual_value);
        const double combined = low + error;
        const double normalized = sum + combined;
        low = combined - (normalized - sum);
        high = normalized;
    }
    const double total = reduced[target] + (high + low);
    if (!isfinite(total))
        atomicExch(invalid, 1);
    reduced[target] = total;
}

/* Left-looking RHS update.  Each thread owns one pivot/front row of one
 * (batch,RHS) column, gathers contributions from the already-solved source
 * panels in the symbolic task order, and writes only that target row.  Nodes
 * in the same factor level therefore have disjoint writes and need neither
 * atomics nor the right-looking conflict-component serialization. */
__device__ __forceinline__ double forward_gather_value(const double *batch_panels,
                                                       const double *vector,
                                                       double original,
                                                       int target_row,
                                                       int task_begin,
                                                       int task_end,
                                                       const chainsdp::SchurSupernodalUpdate *__restrict__ tasks,
                                                       const int *__restrict__ task_row_maps,
                                                       const int *__restrict__ node_panel_offsets,
                                                       const int *__restrict__ node_rows,
                                                       const int *__restrict__ node_widths,
                                                       const int *__restrict__ node_row_offsets,
                                                       const int *__restrict__ node_row_indices)
{
    double sum = 0.0;
    for (int task_index = task_begin; task_index < task_end; ++task_index)
    {
        const chainsdp::SchurSupernodalUpdate task = tasks[task_index];
        const int source_target_row = task_row_maps[task.map_offset + target_row];
        if (source_target_row < 0)
            continue;
        const int source_rows = node_rows[task.source];
        const int source_width = node_widths[task.source];
        const int source_row_offset = node_row_offsets[task.source];
        const double *source = batch_panels + node_panel_offsets[task.source];
        for (int k = 0; k < source_width; ++k)
        {
            const int source_vector_row = node_row_indices[source_row_offset + k];
            accumulate_product_fp64(source[k * source_rows + source_target_row], vector[source_vector_row], &sum);
        }
    }
    return subtract_fp64(original, sum);
}

/* Small supernodes expose too few target rows to fill a CTA when each row is
 * owned by one thread.  Give one warp to each row and reduce every source
 * panel dot product in a fixed FP64 reduction tree. Tasks remain ordered, and
 * the scalar path below remains preferable for wider targets. */
__device__ __forceinline__ double forward_gather_value_warp(const double *batch_panels,
                                                            const double *vector,
                                                            double original,
                                                            int target_row,
                                                            int task_begin,
                                                            int task_end,
                                                            const chainsdp::SchurSupernodalUpdate *__restrict__ tasks,
                                                            const int *__restrict__ task_row_maps,
                                                            const int *__restrict__ node_panel_offsets,
                                                            const int *__restrict__ node_rows,
                                                            const int *__restrict__ node_widths,
                                                            const int *__restrict__ node_row_offsets,
                                                            const int *__restrict__ node_row_indices,
                                                            int lane)
{
    constexpr unsigned kFullWarp = 0xffffffffU;
    double sum = 0.0;
    for (int task_index = task_begin; task_index < task_end; ++task_index)
    {
        const chainsdp::SchurSupernodalUpdate task = tasks[task_index];
        int source_target_row = lane == 0 ? task_row_maps[task.map_offset + target_row] : 0;
        source_target_row = __shfl_sync(kFullWarp, source_target_row, 0, /*width=*/32);
        if (source_target_row < 0)
            continue;
        const int source_rows = node_rows[task.source];
        const int source_width = node_widths[task.source];
        const int source_row_offset = node_row_offsets[task.source];
        const double *source = batch_panels + node_panel_offsets[task.source];
        double task_sum = 0.0;
        for (int k = lane; k < source_width; k += 32)
        {
            const int source_vector_row = node_row_indices[source_row_offset + k];
            accumulate_product_fp64(source[k * source_rows + source_target_row], vector[source_vector_row], &task_sum);
        }
        for (int offset = 16; offset != 0; offset >>= 1)
        {
            const double other = __shfl_down_sync(kFullWarp, task_sum, offset, /*width=*/32);
            if (lane < offset)
                task_sum += other;
        }
        if (lane == 0)
            sum += task_sum;
    }
    return lane == 0 ? subtract_fp64(original, sum) : 0.0;
}

__device__ __forceinline__ void forward_small_solve_column(const double *panel,
                                                           int panel_rows,
                                                           int panel_width,
                                                           int row_offset,
                                                           const int *__restrict__ node_row_indices,
                                                           double *vector)
{
    for (int row = 0; row < panel_width; ++row)
    {
        double sum = 0.0;
        for (int k = 0; k < row; ++k)
            accumulate_product_fp64(panel[k * panel_rows + row], vector[node_row_indices[row_offset + k]], &sum);
        const int vector_row = node_row_indices[row_offset + row];
        vector[vector_row] = subtract_fp64(vector[vector_row], sum) / panel[row * panel_rows + row];
    }
}

__device__ __forceinline__ void forward_warp_solve_column(const double *panel,
                                                          int panel_rows,
                                                          int panel_width,
                                                          int row_offset,
                                                          const int *__restrict__ node_row_indices,
                                                          double *vector)
{
    constexpr unsigned kFullWarp = 0xffffffffU;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (threadIdx.x >= 32)
        return;
    for (int row = 0; row < panel_width; ++row)
    {
        double sum = 0.0;
        for (int k = lane; k < row; k += 32)
            accumulate_product_fp64(panel[k * panel_rows + row], vector[node_row_indices[row_offset + k]], &sum);
        for (int offset = 16; offset != 0; offset >>= 1)
        {
            const double other = __shfl_down_sync(kFullWarp, sum, offset, /*width=*/32);
            if (lane < offset)
                sum += other;
        }
        if (lane == 0)
        {
            const int vector_row = node_row_indices[row_offset + row];
            vector[vector_row] = subtract_fp64(vector[vector_row], sum) / panel[row * panel_rows + row];
        }
        __syncwarp(kFullWarp);
    }
}

/* One launch gathers every node in one symbolic level. CTAs remain
 * independent per (node,batch,RHS), so each target row retains its stable
 * task order. Small interiors finish their triangular solve in-CTA; larger
 * interiors are handed to cuBLAS after the whole level gather completes. */
__global__ void k_forward_gather_solve_level(int batch_size,
                                             int active_nrhs,
                                             int storage_nrhs,
                                             int vector_rows,
                                             int panel_stride,
                                             int level_begin,
                                             int level_nodes,
                                             int front_node,
                                             int maximum_width,
                                             const int *__restrict__ ordered_nodes,
                                             const int *__restrict__ node_panel_offsets,
                                             const int *__restrict__ node_rows,
                                             const int *__restrict__ node_widths,
                                             const int *__restrict__ node_task_offsets,
                                             const int *__restrict__ node_row_offsets,
                                             const int *__restrict__ node_row_indices,
                                             const chainsdp::SchurSupernodalUpdate *__restrict__ tasks,
                                             const int *__restrict__ task_row_maps,
                                             const double *__restrict__ panels,
                                             double *__restrict__ vectors)
{
    const std::size_t columns = static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(active_nrhs);
    const std::size_t node_ordinal = blockIdx.x / columns;
    const std::size_t column = blockIdx.x - node_ordinal * columns;
    if (node_ordinal >= static_cast<std::size_t>(level_nodes))
        return;
    const int node = ordered_nodes[level_begin + node_ordinal];
    const int width = node_widths[node];
    if (width <= 0)
        return;
    const int batch = static_cast<int>(column / active_nrhs);
    const int rhs = static_cast<int>(column - static_cast<std::size_t>(batch) * active_nrhs);
    const int row_offset = node_row_offsets[node];
    const int target_rows = node == front_node ? node_rows[node] : width;
    const double *batch_panels = panels + static_cast<std::size_t>(batch) * panel_stride;
    double *vector = vectors + (static_cast<std::size_t>(batch) * storage_nrhs + rhs) * vector_rows;
    if (width <= CHAINSDP_GPU_SUPERNODAL_WARP_FORWARD_MAX_WIDTH)
    {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        const int warps = static_cast<int>(blockDim.x) >> 5;
        for (int target_row = warp; target_row < target_rows; target_row += warps)
        {
            const int vector_row = node_row_indices[row_offset + target_row];
            const double gathered = forward_gather_value_warp(batch_panels,
                                                              vector,
                                                              vector[vector_row],
                                                              target_row,
                                                              node_task_offsets[node],
                                                              node_task_offsets[node + 1],
                                                              tasks,
                                                              task_row_maps,
                                                              node_panel_offsets,
                                                              node_rows,
                                                              node_widths,
                                                              node_row_offsets,
                                                              node_row_indices,
                                                              lane);
            if (lane == 0)
                vector[vector_row] = gathered;
        }
    }
    else
    {
        for (int target_row = static_cast<int>(threadIdx.x); target_row < target_rows;
             target_row += static_cast<int>(blockDim.x))
        {
            const int vector_row = node_row_indices[row_offset + target_row];
            vector[vector_row] = forward_gather_value(batch_panels,
                                                      vector,
                                                      vector[vector_row],
                                                      target_row,
                                                      node_task_offsets[node],
                                                      node_task_offsets[node + 1],
                                                      tasks,
                                                      task_row_maps,
                                                      node_panel_offsets,
                                                      node_rows,
                                                      node_widths,
                                                      node_row_offsets,
                                                      node_row_indices);
        }
    }
    __syncthreads();
    if (node != front_node && width <= maximum_width)
    {
        const double *panel = batch_panels + node_panel_offsets[node];
        if (width < CHAINSDP_GPU_SUPERNODAL_WARP_TRIANGULAR_MIN_WIDTH)
        {
            if (threadIdx.x == 0)
            {
                forward_small_solve_column(panel, node_rows[node], width, row_offset, node_row_indices, vector);
            }
        }
        else
        {
            forward_warp_solve_column(panel, node_rows[node], width, row_offset, node_row_indices, vector);
        }
    }
}

/* Sparse elimination trees become narrow near their root.  A single CTA per
 * node is then a poor schedule: only a handful of CTAs remain resident while
 * every target row still has a long list of source-panel products.  Expand a
 * narrow level to one warp per target row and run the short triangular solve
 * in a separate launch.  This is the same warp-granular shape used by cuDSS'
 * forward kernels, without changing the symbolic dependency order. */
/* One warp per row of the target: on the late levels a supernode of a few columns would leave most threads of a block
 * idle while each active one serializes the dot products of a source panel. The tasks keep their order; only the dot
 * product within one is parallel. */
__global__ void k_forward_gather_level_rows(int batch_size,
                                            int active_nrhs,
                                            int storage_nrhs,
                                            int vector_rows,
                                            int panel_stride,
                                            int level_begin,
                                            int level_nodes,
                                            int maximum_rows,
                                            int front_node,
                                            const int *__restrict__ ordered_nodes,
                                            const int *__restrict__ node_panel_offsets,
                                            const int *__restrict__ node_rows,
                                            const int *__restrict__ node_widths,
                                            const int *__restrict__ node_task_offsets,
                                            const int *__restrict__ node_row_offsets,
                                            const int *__restrict__ node_row_indices,
                                            const chainsdp::SchurSupernodalUpdate *__restrict__ tasks,
                                            const int *__restrict__ task_row_maps,
                                            const double *__restrict__ panels,
                                            double *__restrict__ vectors)
{
    constexpr unsigned kFullWarp = 0xffffffffU;
    const std::size_t columns = static_cast<std::size_t>(batch_size) * active_nrhs;
    const std::size_t rows_per_node = columns * static_cast<std::size_t>(maximum_rows);
    const std::size_t node_ordinal = blockIdx.x / rows_per_node;
    const std::size_t node_remainder = blockIdx.x - node_ordinal * rows_per_node;
    if (node_ordinal >= static_cast<std::size_t>(level_nodes))
        return;
    const std::size_t column = node_remainder / maximum_rows;
    const int target_row = static_cast<int>(node_remainder - column * maximum_rows);
    const int node = ordered_nodes[level_begin + node_ordinal];
    const int target_rows = node == front_node ? node_rows[node] : node_widths[node];
    if (target_row >= target_rows)
        return;
    const int batch = static_cast<int>(column / active_nrhs);
    const int rhs = static_cast<int>(column - static_cast<std::size_t>(batch) * active_nrhs);
    const double *batch_panels = panels + static_cast<std::size_t>(batch) * panel_stride;
    double *vector = vectors + (static_cast<std::size_t>(batch) * storage_nrhs + rhs) * vector_rows;
    const int row_offset = node_row_offsets[node];
    const int vector_row = node_row_indices[row_offset + target_row];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const double gathered = forward_gather_value_warp(batch_panels,
                                                      vector,
                                                      vector[vector_row],
                                                      target_row,
                                                      node_task_offsets[node],
                                                      node_task_offsets[node + 1],
                                                      tasks,
                                                      task_row_maps,
                                                      node_panel_offsets,
                                                      node_rows,
                                                      node_widths,
                                                      node_row_offsets,
                                                      node_row_indices,
                                                      lane);
    if (lane == 0)
        vector[vector_row] = gathered;
    __syncwarp(kFullWarp);
}

__global__ void k_forward_solve_level(int batch_size,
                                      int active_nrhs,
                                      int storage_nrhs,
                                      int vector_rows,
                                      int panel_stride,
                                      int level_begin,
                                      int level_nodes,
                                      int front_node,
                                      int maximum_width,
                                      const int *__restrict__ ordered_nodes,
                                      const int *__restrict__ node_panel_offsets,
                                      const int *__restrict__ node_rows,
                                      const int *__restrict__ node_widths,
                                      const int *__restrict__ node_row_offsets,
                                      const int *__restrict__ node_row_indices,
                                      const double *__restrict__ panels,
                                      double *__restrict__ vectors)
{
    const std::size_t columns = static_cast<std::size_t>(batch_size) * active_nrhs;
    const std::size_t node_ordinal = blockIdx.x / columns;
    const std::size_t column = blockIdx.x - node_ordinal * columns;
    if (node_ordinal >= static_cast<std::size_t>(level_nodes))
        return;
    const int node = ordered_nodes[level_begin + node_ordinal];
    const int width = node_widths[node];
    if (node == front_node || width <= 0 || width > maximum_width)
        return;
    const int batch = static_cast<int>(column / active_nrhs);
    const int rhs = static_cast<int>(column - static_cast<std::size_t>(batch) * active_nrhs);
    const double *panel = panels + static_cast<std::size_t>(batch) * panel_stride + node_panel_offsets[node];
    double *vector = vectors + (static_cast<std::size_t>(batch) * storage_nrhs + rhs) * vector_rows;
    const int row_offset = node_row_offsets[node];
    if (width < CHAINSDP_GPU_SUPERNODAL_WARP_TRIANGULAR_MIN_WIDTH)
    {
        if (threadIdx.x == 0)
            forward_small_solve_column(panel, node_rows[node], width, row_offset, node_row_indices, vector);
    }
    else
    {
        forward_warp_solve_column(panel, node_rows[node], width, row_offset, node_row_indices, vector);
    }
}

__device__ __forceinline__ void backward_triangular_solve_column(const double *panel,
                                                                 int panel_rows,
                                                                 int panel_width,
                                                                 int row_offset,
                                                                 const int *__restrict__ node_row_indices,
                                                                 double *vector)
{
    if (panel_width < CHAINSDP_GPU_SUPERNODAL_WARP_TRIANGULAR_MIN_WIDTH && threadIdx.x == 0)
    {
        for (int row = panel_width - 1; row >= 0; --row)
        {
            double sum = 0.0;
            for (int k = row + 1; k < panel_width; ++k)
                accumulate_product_fp64(panel[row * panel_rows + k], vector[node_row_indices[row_offset + k]], &sum);
            const int vector_row = node_row_indices[row_offset + row];
            vector[vector_row] = subtract_fp64(vector[vector_row], sum) / panel[row * panel_rows + row];
        }
    }
    if (panel_width >= CHAINSDP_GPU_SUPERNODAL_WARP_TRIANGULAR_MIN_WIDTH && threadIdx.x < 32)
    {
        constexpr unsigned kFullWarp = 0xffffffffU;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        for (int row = panel_width - 1; row >= 0; --row)
        {
            double sum = 0.0;
            for (int k = row + 1 + lane; k < panel_width; k += 32)
                accumulate_product_fp64(panel[row * panel_rows + k], vector[node_row_indices[row_offset + k]], &sum);
            for (int offset = 16; offset != 0; offset >>= 1)
            {
                const double other = __shfl_down_sync(kFullWarp, sum, offset, /*width=*/32);
                if (lane < offset)
                    sum += other;
            }
            if (lane == 0)
            {
                const int vector_row = node_row_indices[row_offset + row];
                vector[vector_row] = subtract_fp64(vector[vector_row], sum) / panel[row * panel_rows + row];
            }
            __syncwarp(kFullWarp);
        }
    }
}

/* Backward application mirrors the forward kernel. Threads first accumulate
 * trailing-row contributions into the short pivot vector and then perform the
 * ordered L' solve. */
__device__ __forceinline__ void backward_panel_column(const double *panel,
                                                      int panel_rows,
                                                      int panel_width,
                                                      int row_offset,
                                                      const int *__restrict__ node_row_indices,
                                                      double *vector,
                                                      bool solve_pivot)
{
    for (int pivot = static_cast<int>(threadIdx.x); pivot < panel_width; pivot += static_cast<int>(blockDim.x))
    {
        double sum = 0.0;
        for (int row = panel_width; row < panel_rows; ++row)
            accumulate_product_fp64(panel[pivot * panel_rows + row], vector[node_row_indices[row_offset + row]], &sum);
        const int vector_row = node_row_indices[row_offset + pivot];
        vector[vector_row] = subtract_fp64(vector[vector_row], sum);
    }
    __syncthreads();
    if (solve_pivot)
        backward_triangular_solve_column(panel, panel_rows, panel_width, row_offset, node_row_indices, vector);
}

__global__ void k_backward_update_solve_level(int batch_size,
                                              int active_nrhs,
                                              int storage_nrhs,
                                              int vector_rows,
                                              int panel_stride,
                                              int level_begin,
                                              int level_nodes,
                                              int front_node,
                                              int maximum_width,
                                              const int *__restrict__ ordered_nodes,
                                              const int *__restrict__ node_panel_offsets,
                                              const int *__restrict__ node_rows,
                                              const int *__restrict__ node_widths,
                                              const int *__restrict__ node_row_offsets,
                                              const int *__restrict__ node_row_indices,
                                              const double *__restrict__ panels,
                                              double *__restrict__ vectors)
{
    const std::size_t columns = static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(active_nrhs);
    const std::size_t node_ordinal = blockIdx.x / columns;
    const std::size_t column = blockIdx.x - node_ordinal * columns;
    if (node_ordinal >= static_cast<std::size_t>(level_nodes))
        return;
    const int node = ordered_nodes[level_begin + node_ordinal];
    const int width = node_widths[node];
    if (node == front_node || width <= 0)
        return;
    const int batch = static_cast<int>(column / active_nrhs);
    const int rhs = static_cast<int>(column - static_cast<std::size_t>(batch) * active_nrhs);
    const double *panel = panels + static_cast<std::size_t>(batch) * panel_stride + node_panel_offsets[node];
    double *vector = vectors + (static_cast<std::size_t>(batch) * storage_nrhs + rhs) * vector_rows;
    backward_panel_column(
        panel, node_rows[node], width, node_row_offsets[node], node_row_indices, vector, width <= maximum_width);
}

__global__ void k_backward_update_level_rows(int batch_size,
                                             int active_nrhs,
                                             int storage_nrhs,
                                             int vector_rows,
                                             int panel_stride,
                                             int level_begin,
                                             int level_nodes,
                                             int maximum_width,
                                             int front_node,
                                             const int *__restrict__ ordered_nodes,
                                             const int *__restrict__ node_panel_offsets,
                                             const int *__restrict__ node_rows,
                                             const int *__restrict__ node_widths,
                                             const int *__restrict__ node_row_offsets,
                                             const int *__restrict__ node_row_indices,
                                             const double *__restrict__ panels,
                                             double *__restrict__ vectors)
{
    constexpr unsigned kFullWarp = 0xffffffffU;
    const std::size_t columns = static_cast<std::size_t>(batch_size) * active_nrhs;
    const std::size_t pivots_per_node = columns * static_cast<std::size_t>(maximum_width);
    const std::size_t node_ordinal = blockIdx.x / pivots_per_node;
    const std::size_t node_remainder = blockIdx.x - node_ordinal * pivots_per_node;
    if (node_ordinal >= static_cast<std::size_t>(level_nodes))
        return;
    const std::size_t column = node_remainder / maximum_width;
    const int pivot = static_cast<int>(node_remainder - column * maximum_width);
    const int node = ordered_nodes[level_begin + node_ordinal];
    const int width = node_widths[node];
    if (node == front_node || pivot >= width)
        return;
    const int batch = static_cast<int>(column / active_nrhs);
    const int rhs = static_cast<int>(column - static_cast<std::size_t>(batch) * active_nrhs);
    const int rows = node_rows[node];
    const int row_offset = node_row_offsets[node];
    const double *panel = panels + static_cast<std::size_t>(batch) * panel_stride + node_panel_offsets[node];
    double *vector = vectors + (static_cast<std::size_t>(batch) * storage_nrhs + rhs) * vector_rows;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    double sum = 0.0;
    for (int row = width + lane; row < rows; row += 32)
        accumulate_product_fp64(panel[pivot * rows + row], vector[node_row_indices[row_offset + row]], &sum);
    for (int offset = 16; offset != 0; offset >>= 1)
    {
        const double other = __shfl_down_sync(kFullWarp, sum, offset, 32);
        if (lane < offset)
            sum += other;
    }
    if (lane == 0)
    {
        const int vector_row = node_row_indices[row_offset + pivot];
        vector[vector_row] = subtract_fp64(vector[vector_row], sum);
    }
}

__global__ void k_backward_solve_level(int batch_size,
                                       int active_nrhs,
                                       int storage_nrhs,
                                       int vector_rows,
                                       int panel_stride,
                                       int level_begin,
                                       int level_nodes,
                                       int front_node,
                                       int maximum_width,
                                       const int *__restrict__ ordered_nodes,
                                       const int *__restrict__ node_panel_offsets,
                                       const int *__restrict__ node_rows,
                                       const int *__restrict__ node_widths,
                                       const int *__restrict__ node_row_offsets,
                                       const int *__restrict__ node_row_indices,
                                       const double *__restrict__ panels,
                                       double *__restrict__ vectors)
{
    const std::size_t columns = static_cast<std::size_t>(batch_size) * active_nrhs;
    const std::size_t node_ordinal = blockIdx.x / columns;
    const std::size_t column = blockIdx.x - node_ordinal * columns;
    if (node_ordinal >= static_cast<std::size_t>(level_nodes))
        return;
    const int node = ordered_nodes[level_begin + node_ordinal];
    const int width = node_widths[node];
    if (node == front_node || width <= 0 || width > maximum_width)
        return;
    const int batch = static_cast<int>(column / active_nrhs);
    const int rhs = static_cast<int>(column - static_cast<std::size_t>(batch) * active_nrhs);
    const double *panel = panels + static_cast<std::size_t>(batch) * panel_stride + node_panel_offsets[node];
    double *vector = vectors + (static_cast<std::size_t>(batch) * storage_nrhs + rhs) * vector_rows;
    backward_triangular_solve_column(panel, node_rows[node], width, node_row_offsets[node], node_row_indices, vector);
}

/* The inverse of k_gather_reduced_rhs: the retained rows of the solution. */
__global__ void k_scatter_retained_solution(const double *__restrict__ reduced_solution,
                                            const chainsdp::SchurSupernodalScaleEntry *__restrict__ entries,
                                            int count,
                                            int active_rhs,
                                            int reduced_n,
                                            double *__restrict__ full_solution,
                                            int *__restrict__ invalid)
{
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= count)
        return;
    const chainsdp::SchurSupernodalScaleEntry entry = entries[index];
    if (entry.destination / reduced_n >= active_rhs)
        return;
    const double value = reduced_solution[entry.destination];
    if (!isfinite(value))
    {
        atomicExch(invalid, 1);
        return;
    }
    full_solution[entry.source] = value;
}

template <typename T> bool append_arena_array(GroupArenaLayout *layout, GroupArenaSlot slot, std::size_t count)
{
    if (!layout || slot < 0 || slot >= kArenaSlotCount)
        return false;
    if (count == 0)
    {
        layout->offsets[slot] = std::numeric_limits<std::size_t>::max();
        return true;
    }
    const std::size_t alignment = alignof(T);
    const std::size_t remainder = layout->bytes % alignment;
    const std::size_t padding = remainder == 0 ? 0 : alignment - remainder;
    std::size_t aligned = 0;
    std::size_t array_bytes = 0;
    if (!checked_add(layout->bytes, padding, &aligned) || !checked_product(count, sizeof(T), &array_bytes) ||
        !checked_add(aligned, array_bytes, &layout->bytes))
        return false;
    layout->offsets[slot] = aligned;
    return true;
}

template <typename T> T *arena_view(void *arena, const GroupArenaLayout &layout, GroupArenaSlot slot)
{
    const std::size_t offset = layout.offsets[slot];
    if (!arena || offset == std::numeric_limits<std::size_t>::max())
        return nullptr;
    return reinterpret_cast<T *>(static_cast<unsigned char *>(arena) + offset);
}

int allocate(void **pointer, std::size_t bytes)
{
    if (!pointer)
        return GPU_COMPONENT_SUPERNODAL_INVALID;
    *pointer = nullptr;
    if (bytes == 0)
        return GPU_COMPONENT_SUPERNODAL_OK;
    const cudaError_t status = cudaMalloc(pointer, bytes);
    if (status == cudaSuccess)
        return GPU_COMPONENT_SUPERNODAL_OK;
    std::fprintf(stderr, "[stage] error: cudaMalloc of %zu bytes failed: %s\n", bytes, cudaGetErrorString(status));
    return status == cudaErrorMemoryAllocation ? GPU_COMPONENT_SUPERNODAL_MEMORY : GPU_COMPONENT_SUPERNODAL_VENDOR;
}

template <typename T> int upload(T *destination, const std::vector<T> &source, cudaStream_t stream)
{
    if (source.empty())
        return GPU_COMPONENT_SUPERNODAL_OK;
    if (!destination)
        return GPU_COMPONENT_SUPERNODAL_INVALID;
    const cudaError_t status =
        cudaMemcpyAsync(destination, source.data(), source.size() * sizeof(T), cudaMemcpyHostToDevice, stream);
    if (status == cudaSuccess)
        return GPU_COMPONENT_SUPERNODAL_OK;
    std::fprintf(stderr, "[stage] error: metadata upload failed: %s\n", cudaGetErrorString(status));
    return GPU_COMPONENT_SUPERNODAL_VENDOR;
}

/* The streams on which the graphs of the groups are captured. */
int lane_count(std::size_t groups)
{
    return static_cast<int>(std::min<std::size_t>(CHAINSDP_GPU_STAGE_COMPONENT_FACTOR_STREAMS, groups));
}

void free_group(DeviceGroup *group)
{
    if (!group)
        return;
    for (cudaEvent_t event : group->level_done)
    {
        if (event)
            cudaEventDestroy(event);
    }
    if (group->level_gate)
        cudaEventDestroy(group->level_gate);
    cudaFree(group->d_initial);
    cudaFree(group->d_work);
    cudaFree(group->d_metadata_arena);
    *group = DeviceGroup{};
}

} // namespace

struct gpu_component_supernodal_s
{
    int factored = 0;
    int condensed = 0;            /* a forward solve has left what the backward one needs */
    int solve_status_pending = 0; /* a backward solve is under way */
    cudaStream_t stream = nullptr;
    gpu_component_supernodal_stats_t stats{};
    std::vector<DeviceGroup> groups;
    int *d_invalid = nullptr;
    int *h_solve_invalid = nullptr;
    chainsdp::SchurSupernodalScaleEntry *d_reduced_entries = nullptr;
    chainsdp::SchurSupernodalScaleEntry *d_retained_entries = nullptr;
    double *d_full_solution = nullptr;
    int reduced_entries = 0;
    int retained_entries = 0;
    int reduced_count = 0;
    int reduced_n = 0;
    int n = 0;
    int nrhs = 0;
    /* The factorization and the solves by their number of columns, less one, built when first needed. The nodes of a
     * graph are the graphs of the groups, which one launch runs side by side. */
    cudaGraphExec_t factor_graph = nullptr;
    std::array<cudaGraphExec_t, kMaximumRhs> forward_graphs{}, backward_graphs{};
    DeviceSolveGroup *d_solve_groups = nullptr;
    SolveGroupRange *d_solve_tasks = nullptr;
    std::array<int, kSolveTaskKindCount> solve_task_offsets{};
    std::array<int, kSolveTaskKindCount> solve_task_counts{};
    SolveCondensedEntry *d_solve_condensed_entries = nullptr;
    int *d_solve_condensed_offsets = nullptr;
    int *d_solve_condensed_targets = nullptr;
    int solve_condensed_targets = 0;
    /* The lanes of the captures: what they hold side by side runs side by side in the graph. */
    std::vector<cudaStream_t> factor_streams;
    std::vector<cublasHandle_t> factor_blas;
    std::vector<void *> factor_blas_workspace;
    void *d_factor_blas_workspace = nullptr;
    std::vector<cusolverDnHandle_t> factor_solver;
};

namespace
{

void discard_capture(cudaStream_t stream)
{
    cudaGraph_t discarded = nullptr;
    const cudaError_t status = cudaStreamEndCapture(stream, &discarded);
    if (status == cudaSuccess && discarded)
        (void)cudaGraphDestroy(discarded);
    (void)cudaGetLastError();
}

/* Ends a capture and makes what it captured a node of the graph of all groups. */
int finish_capture(cudaStream_t stream, cudaGraph_t all)
{
    cudaGraph_t captured = nullptr;
    cudaGraphNode_t node = nullptr;
    cudaError_t status = cudaStreamEndCapture(stream, &captured);
    if (status == cudaSuccess && captured)
        status = cudaGraphAddChildGraphNode(&node, all, nullptr, 0, captured); /* a copy */
    if (captured)
        (void)cudaGraphDestroy(captured);
    return status == cudaSuccess && node ? GPU_COMPONENT_SUPERNODAL_OK : GPU_COMPONENT_SUPERNODAL_VENDOR;
}

/* Marks the factorization invalid when a panel of the group failed. */
cudaError_t enqueue_factor_check(const DeviceGroup *group, cudaStream_t stream, int *d_invalid)
{
    constexpr std::size_t threads = 256, maximum_blocks = 65535;
    const std::size_t count = static_cast<std::size_t>(group->front_node) * static_cast<std::size_t>(group->batches);
    if (count == 0)
        return cudaSuccess;
    const auto blocks = static_cast<unsigned>(std::min(1 + (count - 1) / threads, maximum_blocks));
    k_detect_factor_failure<<<blocks, threads, 0, stream>>>(group->d_factor_info, count, d_invalid);
    return cudaGetLastError();
}

cublasStatus_t enqueue_panel_factor_trsm(DeviceGroup *group, int node_index, cublasHandle_t blas)
{
    if (!group || !blas || node_index < 0 || node_index >= static_cast<int>(group->launches.size()))
        return CUBLAS_STATUS_INVALID_VALUE;
    const NodeLaunch &node = group->launches[node_index];
    const int trailing_rows = node.rows - node.width;
    if (trailing_rows <= 0)
        return CUBLAS_STATUS_SUCCESS;
    const double one = 1.0;
    if (group->batches == 1)
    {
        const double *top = group->d_work + node.panel_offset;
        double *below = group->d_work + node.panel_offset + node.width;
        return cublasDtrsm(blas,
                           CUBLAS_SIDE_RIGHT,
                           CUBLAS_FILL_MODE_LOWER,
                           CUBLAS_OP_T,
                           CUBLAS_DIAG_NON_UNIT,
                           trailing_rows,
                           node.width,
                           &one,
                           top,
                           node.rows,
                           below,
                           node.rows);
    }
    double **top = group->d_top_pointers + static_cast<std::size_t>(node_index) * group->batches;
    double **below = group->d_below_pointers + static_cast<std::size_t>(node_index) * group->batches;
    return cublasDtrsmBatched(blas,
                              CUBLAS_SIDE_RIGHT,
                              CUBLAS_FILL_MODE_LOWER,
                              CUBLAS_OP_T,
                              CUBLAS_DIAG_NON_UNIT,
                              trailing_rows,
                              node.width,
                              &one,
                              const_cast<const double **>(top),
                              node.rows,
                              below,
                              node.rows,
                              group->batches);
}

int ensure_level_events(DeviceGroup *group, std::size_t lanes)
{
    if (!group || lanes == 0)
        return GPU_COMPONENT_SUPERNODAL_INVALID;
    if (group->level_gate && group->level_done.size() == lanes)
        return GPU_COMPONENT_SUPERNODAL_OK;
    if (group->level_gate || !group->level_done.empty())
        return GPU_COMPONENT_SUPERNODAL_INVALID;
    try
    {
        group->level_done.assign(lanes, nullptr);
    }
    catch (const std::bad_alloc &)
    {
        return GPU_COMPONENT_SUPERNODAL_MEMORY;
    }
    auto cleanup = [&]()
    {
        for (cudaEvent_t event : group->level_done)
        {
            if (event)
                (void)cudaEventDestroy(event);
        }
        group->level_done.clear();
        if (group->level_gate)
            (void)cudaEventDestroy(group->level_gate);
        group->level_gate = nullptr;
    };
    if (cudaEventCreateWithFlags(&group->level_gate, cudaEventDisableTiming) != cudaSuccess)
    {
        cleanup();
        return GPU_COMPONENT_SUPERNODAL_VENDOR;
    }
    for (cudaEvent_t &event : group->level_done)
    {
        if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess)
        {
            cleanup();
            return GPU_COMPONENT_SUPERNODAL_VENDOR;
        }
    }
    return GPU_COMPONENT_SUPERNODAL_OK;
}

int capture_factor_graph(DeviceGroup *group, gpu_component_supernodal_t *backend, cudaGraph_t all)
{
    if (!group || !backend || group->launches.empty() || group->front_node < 0 ||
        group->front_node >= static_cast<int>(group->launches.size()) || group->level_offsets.empty() ||
        group->level_nodes.size() != group->launches.size() || !group->d_level_nodes || !group->d_node_task_offsets ||
        backend->factor_streams.empty() || backend->factor_blas.size() != backend->factor_streams.size() ||
        backend->factor_solver.size() != backend->factor_streams.size())
    {
        return GPU_COMPONENT_SUPERNODAL_INVALID;
    }
    const std::size_t lanes = backend->factor_streams.size();
    const int event_status = ensure_level_events(group, lanes);
    if (event_status != GPU_COMPONENT_SUPERNODAL_OK)
        return event_status;
    std::size_t panel_values = 0;
    std::size_t info_values = 0;
    if (!checked_product(group->panel_entries, static_cast<std::size_t>(group->batches), &panel_values) ||
        !checked_product(group->launches.size(), static_cast<std::size_t>(group->batches), &info_values))
        return GPU_COMPONENT_SUPERNODAL_OVERFLOW;

    cudaStream_t origin = backend->factor_streams.front();
    cudaError_t cuda_status = cudaStreamBeginCapture(origin, cudaStreamCaptureModeGlobal);
    if (cuda_status != cudaSuccess)
        return GPU_COMPONENT_SUPERNODAL_VENDOR;
    bool capturing = true;
    auto fail = [&](const char *operation, int vendor_status)
    {
        std::fprintf(stderr, "[stage] error: level factorization %s failed with status %d\n", operation, vendor_status);
        if (capturing)
        {
            discard_capture(origin);
            capturing = false;
        }
        return GPU_COMPONENT_SUPERNODAL_VENDOR;
    };

    cuda_status = cudaMemcpyAsync(
        group->d_work, group->d_initial, panel_values * sizeof(double), cudaMemcpyDeviceToDevice, origin);
    if (cuda_status != cudaSuccess)
        return fail("panel reset", static_cast<int>(cuda_status));
    cuda_status = cudaMemsetAsync(group->d_factor_info, 0, info_values * sizeof(int), origin);
    if (cuda_status != cudaSuccess)
        return fail("factor-info reset", static_cast<int>(cuda_status));
    cuda_status = cudaEventRecord(group->level_gate, origin);
    if (cuda_status != cudaSuccess)
        return fail("initial gate record", static_cast<int>(cuda_status));
    for (std::size_t lane = 1; lane < lanes; ++lane)
    {
        cuda_status = cudaStreamWaitEvent(backend->factor_streams[lane], group->level_gate, 0);
        if (cuda_status != cudaSuccess)
            return fail("initial gate wait", static_cast<int>(cuda_status));
    }

    constexpr int threads = 256;
    const int level_count = static_cast<int>(group->level_offsets.size()) - 1;
    for (int level = 0; level < level_count; ++level)
    {
        bool level_has_small = false;
        std::vector<std::size_t> lane_load(lanes, 0);
        std::size_t ordinal = 0;
        for (int p = group->level_offsets[level]; p < group->level_offsets[level + 1]; ++p)
        {
            const int node_index = group->level_nodes[p];
            if (node_index < 0 || node_index > group->front_node)
                return fail("node schedule", GPU_COMPONENT_SUPERNODAL_INVALID);
            const std::size_t lane = ordinal % lanes;
            ++ordinal;
            cudaStream_t stream = backend->factor_streams[lane];
            const NodeLaunch &node = group->launches[node_index];
            if (node_index != group->front_node && node.width <= CHAINSDP_GPU_COMPONENT_SMALL_FACTOR_WIDTH)
            {
                level_has_small = true;
                continue;
            }
            std::size_t entries = 0;
            std::size_t total = 0;
            if (!checked_product(static_cast<std::size_t>(node.rows), static_cast<std::size_t>(node.width), &entries) ||
                !checked_product(entries, static_cast<std::size_t>(group->batches), &total) || total == 0)
            {
                discard_capture(origin);
                capturing = false;
                return GPU_COMPONENT_SUPERNODAL_OVERFLOW;
            }
            const std::size_t blocks = 1 + (total - 1) / threads;
            if (blocks > static_cast<std::size_t>(std::numeric_limits<unsigned>::max()))
            {
                discard_capture(origin);
                capturing = false;
                return GPU_COMPONENT_SUPERNODAL_OVERFLOW;
            }
            k_assemble_supernode_updates<<<static_cast<unsigned>(blocks), threads, 0, stream>>>(
                group->batches,
                static_cast<int>(group->panel_entries),
                node.panel_offset,
                node.rows,
                node.width,
                node.task_begin,
                node.task_end,
                group->d_tasks,
                group->d_task_row_maps,
                group->d_node_offsets,
                group->d_node_rows,
                group->d_node_widths,
                group->d_work);
            cuda_status = cudaGetLastError();
            if (cuda_status != cudaSuccess)
                return fail("panel update", static_cast<int>(cuda_status));

            if (node_index == group->front_node)
                continue;

            int *info = group->d_factor_info + static_cast<std::size_t>(node_index) * group->batches;
            double **top = group->d_top_pointers + static_cast<std::size_t>(node_index) * group->batches;
            const cusolverStatus_t solver_status = cusolverDnDpotrfBatched(
                backend->factor_solver[lane], CUBLAS_FILL_MODE_LOWER, node.width, top, node.rows, info, group->batches);
            if (solver_status != CUSOLVER_STATUS_SUCCESS)
                return fail("batched POTRF", static_cast<int>(solver_status));
            const int trailing_rows = node.rows - node.width;
            if (trailing_rows > 0)
            {
                const cublasStatus_t blas_status =
                    enqueue_panel_factor_trsm(group, node_index, backend->factor_blas[lane]);
                if (blas_status != CUBLAS_STATUS_SUCCESS)
                    return fail("factor TRSM", static_cast<int>(blas_status));
            }
            std::size_t work = 0;
            if (!checked_product(entries, static_cast<std::size_t>(node.width), &work) ||
                !checked_add(lane_load[lane], work, &lane_load[lane]))
            {
                discard_capture(origin);
                capturing = false;
                return GPU_COMPONENT_SUPERNODAL_OVERFLOW;
            }
        }

        const int level_begin = group->level_offsets[level];
        const int level_nodes = group->level_offsets[level + 1] - level_begin;
        if (level_has_small)
        {
            const std::size_t small_lane = static_cast<std::size_t>(
                std::distance(lane_load.begin(), std::min_element(lane_load.begin(), lane_load.end())));
            std::size_t blocks = 0;
            if (!checked_product(
                    static_cast<std::size_t>(level_nodes), static_cast<std::size_t>(group->batches), &blocks) ||
                blocks == 0 || blocks > static_cast<std::size_t>(std::numeric_limits<unsigned>::max()))
            {
                discard_capture(origin);
                capturing = false;
                return GPU_COMPONENT_SUPERNODAL_OVERFLOW;
            }
            k_assemble_factor_small_level<<<static_cast<unsigned>(blocks),
                                            kSmallFactorThreads,
                                            0,
                                            backend->factor_streams[small_lane]>>>(
                group->batches,
                static_cast<int>(group->panel_entries),
                level_begin,
                level_nodes,
                group->front_node,
                CHAINSDP_GPU_COMPONENT_SMALL_FACTOR_WIDTH,
                group->d_level_nodes,
                group->d_node_offsets,
                group->d_node_rows,
                group->d_node_widths,
                group->d_node_task_offsets,
                group->d_tasks,
                group->d_task_row_maps,
                group->d_work,
                group->d_factor_info);
            cuda_status = cudaGetLastError();
            if (cuda_status != cudaSuccess)
                return fail("fused native small factor", static_cast<int>(cuda_status));
        }

        for (std::size_t lane = 0; lane < lanes; ++lane)
        {
            cuda_status = cudaEventRecord(group->level_done[lane], backend->factor_streams[lane]);
            if (cuda_status != cudaSuccess)
                return fail("level completion record", static_cast<int>(cuda_status));
        }
        for (std::size_t lane = 1; lane < lanes; ++lane)
        {
            cuda_status = cudaStreamWaitEvent(origin, group->level_done[lane], 0);
            if (cuda_status != cudaSuccess)
                return fail("level completion wait", static_cast<int>(cuda_status));
        }
        if (level + 1 < level_count)
        {
            cuda_status = cudaEventRecord(group->level_gate, origin);
            if (cuda_status != cudaSuccess)
                return fail("level gate record", static_cast<int>(cuda_status));
            for (std::size_t lane = 1; lane < lanes; ++lane)
            {
                cuda_status = cudaStreamWaitEvent(backend->factor_streams[lane], group->level_gate, 0);
                if (cuda_status != cudaSuccess)
                    return fail("level gate wait", static_cast<int>(cuda_status));
            }
        }
    }

    cuda_status = enqueue_factor_check(group, origin, backend->d_invalid);
    if (cuda_status != cudaSuccess)
        return fail("factor check", static_cast<int>(cuda_status));
    capturing = false;
    return finish_capture(origin, all);
}

/* cuBLAS's pointer-array path has measurable setup overhead when a pattern
 * group contains one component.  Its panel and RHS bases are already known to
 * the owner, so use ordinary TRSM for batch size one and retain the batched
 * call for repeated component templates. */
cublasStatus_t enqueue_panel_solve(
    DeviceGroup *group, int node_index, cublasHandle_t blas, cublasOperation_t transpose, int solve_nrhs)
{
    if (!group || !blas || node_index < 0 || node_index >= static_cast<int>(group->launches.size()))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (solve_nrhs <= 0 || solve_nrhs > group->nrhs)
        return CUBLAS_STATUS_INVALID_VALUE;
    const NodeLaunch &node = group->launches[node_index];
    const double one = 1.0;
    if (group->batches == 1)
    {
        const double *top = group->d_work + node.panel_offset;
        double *rhs = group->d_vectors + node.first_column;
        return cublasDtrsm(blas,
                           CUBLAS_SIDE_LEFT,
                           CUBLAS_FILL_MODE_LOWER,
                           transpose,
                           CUBLAS_DIAG_NON_UNIT,
                           node.width,
                           solve_nrhs,
                           &one,
                           top,
                           node.rows,
                           rhs,
                           group->plan_n);
    }
    double **top = group->d_top_pointers + static_cast<std::size_t>(node_index) * group->batches;
    double **rhs = group->d_rhs_pointers + static_cast<std::size_t>(node_index) * group->batches;
    return cublasDtrsmBatched(blas,
                              CUBLAS_SIDE_LEFT,
                              CUBLAS_FILL_MODE_LOWER,
                              transpose,
                              CUBLAS_DIAG_NON_UNIT,
                              node.width,
                              solve_nrhs,
                              &one,
                              const_cast<const double **>(top),
                              node.rows,
                              rhs,
                              group->plan_n,
                              group->batches);
}

int capture_forward_graph(DeviceGroup *group, gpu_component_supernodal_t *backend, int active_nrhs, cudaGraph_t all)
{
    if (!group || !backend || !group->d_vectors || !group->d_rhs_pointers || !group->d_node_offsets ||
        !group->d_node_rows || !group->d_node_widths || !group->d_node_task_offsets || !group->d_node_row_offsets ||
        !group->d_node_row_indices || !group->d_level_nodes || active_nrhs <= 0 || active_nrhs > group->nrhs ||
        group->nrhs <= 0 || group->plan_n <= 0 || group->launches.empty() || group->front_node <= 0 ||
        group->front_node >= static_cast<int>(group->launches.size()) || group->level_offsets.size() < 2 ||
        group->level_nodes.size() != group->launches.size() || backend->factor_streams.empty() ||
        backend->factor_blas.size() != backend->factor_streams.size())
        return GPU_COMPONENT_SUPERNODAL_INVALID;
    const std::size_t lanes = backend->factor_streams.size();
    const int event_status = ensure_level_events(group, lanes);
    if (event_status != GPU_COMPONENT_SUPERNODAL_OK)
        return event_status;
    cudaStream_t origin = backend->factor_streams.front();
    cudaError_t cuda_status = cudaStreamBeginCapture(origin, cudaStreamCaptureModeGlobal);
    if (cuda_status != cudaSuccess)
        return GPU_COMPONENT_SUPERNODAL_VENDOR;
    bool capturing = true;
    auto fail = [&](const char *operation, int vendor_status)
    {
        std::fprintf(stderr, "[stage] error: level forward %s failed with status %d\n", operation, vendor_status);
        if (capturing)
        {
            discard_capture(origin);
            capturing = false;
        }
        return GPU_COMPONENT_SUPERNODAL_VENDOR;
    };
    cuda_status = cudaEventRecord(group->level_gate, origin);
    if (cuda_status != cudaSuccess)
        return fail("initial gate record", static_cast<int>(cuda_status));
    for (std::size_t lane = 1; lane < lanes; ++lane)
    {
        cuda_status = cudaStreamWaitEvent(backend->factor_streams[lane], group->level_gate, 0);
        if (cuda_status != cudaSuccess)
            return fail("initial gate wait", static_cast<int>(cuda_status));
    }

    const int level_count = static_cast<int>(group->level_offsets.size()) - 1;
    for (int level = 0; level < level_count; ++level)
    {
        const int level_begin = group->level_offsets[level];
        const int level_nodes = group->level_offsets[level + 1] - level_begin;
        int maximum_target_rows = 0;
        for (int p = level_begin; p < group->level_offsets[level + 1]; ++p)
        {
            const int node_index = group->level_nodes[p];
            if (node_index < 0 || node_index > group->front_node)
                return fail("node schedule", GPU_COMPONENT_SUPERNODAL_INVALID);
            const NodeLaunch &node = group->launches[node_index];
            const int target_rows = node_index == group->front_node ? node.rows : node.width;
            maximum_target_rows = std::max(maximum_target_rows, target_rows);
            if (target_rows <= 0)
            {
                discard_capture(origin);
                capturing = false;
                return GPU_COMPONENT_SUPERNODAL_OVERFLOW;
            }
        }
        std::size_t blocks = 0;
        if (!checked_product(
                static_cast<std::size_t>(level_nodes), static_cast<std::size_t>(group->batches), &blocks) ||
            !checked_product(blocks, static_cast<std::size_t>(active_nrhs), &blocks) || blocks == 0 ||
            blocks > static_cast<std::size_t>(std::numeric_limits<unsigned>::max()))
        {
            discard_capture(origin);
            capturing = false;
            return GPU_COMPONENT_SUPERNODAL_OVERFLOW;
        }
        std::size_t expanded_blocks = 0;
        if (!checked_product(blocks, static_cast<std::size_t>(maximum_target_rows), &expanded_blocks))
        {
            discard_capture(origin);
            capturing = false;
            return GPU_COMPONENT_SUPERNODAL_OVERFLOW;
        }
        const bool row_parallel = blocks <= CHAINSDP_GPU_SUPERNODAL_ROW_PARALLEL_MAX_NODE_BLOCKS &&
            maximum_target_rows >= CHAINSDP_GPU_SUPERNODAL_WARP_TRIANGULAR_MIN_WIDTH &&
            expanded_blocks <= CHAINSDP_GPU_SUPERNODAL_ROW_PARALLEL_MAX_EXPANDED_BLOCKS;
        if (row_parallel)
        {
            const std::size_t row_blocks = expanded_blocks;
            if (row_blocks == 0 || row_blocks > static_cast<std::size_t>(std::numeric_limits<unsigned>::max()))
            {
                discard_capture(origin);
                capturing = false;
                return GPU_COMPONENT_SUPERNODAL_OVERFLOW;
            }
            k_forward_gather_level_rows<<<static_cast<unsigned>(row_blocks), 32, 0, origin>>>(
                group->batches,
                active_nrhs,
                group->nrhs,
                group->plan_n,
                static_cast<int>(group->panel_entries),
                level_begin,
                level_nodes,
                maximum_target_rows,
                group->front_node,
                group->d_level_nodes,
                group->d_node_offsets,
                group->d_node_rows,
                group->d_node_widths,
                group->d_node_task_offsets,
                group->d_node_row_offsets,
                group->d_node_row_indices,
                group->d_tasks,
                group->d_task_row_maps,
                group->d_work,
                group->d_vectors);
            cuda_status = cudaGetLastError();
            if (cuda_status != cudaSuccess)
                return fail("row-parallel level gather", static_cast<int>(cuda_status));
            k_forward_solve_level<<<static_cast<unsigned>(blocks), 32, 0, origin>>>(
                group->batches,
                active_nrhs,
                group->nrhs,
                group->plan_n,
                static_cast<int>(group->panel_entries),
                level_begin,
                level_nodes,
                group->front_node,
                CHAINSDP_GPU_COMPONENT_SMALL_SOLVE_WIDTH,
                group->d_level_nodes,
                group->d_node_offsets,
                group->d_node_rows,
                group->d_node_widths,
                group->d_node_row_offsets,
                group->d_node_row_indices,
                group->d_work,
                group->d_vectors);
        }
        else
        {
            k_forward_gather_solve_level<<<static_cast<unsigned>(blocks), kLevelForwardThreads, 0, origin>>>(
                group->batches,
                active_nrhs,
                group->nrhs,
                group->plan_n,
                static_cast<int>(group->panel_entries),
                level_begin,
                level_nodes,
                group->front_node,
                CHAINSDP_GPU_COMPONENT_SMALL_SOLVE_WIDTH,
                group->d_level_nodes,
                group->d_node_offsets,
                group->d_node_rows,
                group->d_node_widths,
                group->d_node_task_offsets,
                group->d_node_row_offsets,
                group->d_node_row_indices,
                group->d_tasks,
                group->d_task_row_maps,
                group->d_work,
                group->d_vectors);
        }
        cuda_status = cudaGetLastError();
        if (cuda_status != cudaSuccess)
            return fail("fused level gather/solve", static_cast<int>(cuda_status));

        cuda_status = cudaEventRecord(group->level_gate, origin);
        if (cuda_status != cudaSuccess)
            return fail("gather gate record", static_cast<int>(cuda_status));
        for (std::size_t lane = 1; lane < lanes; ++lane)
        {
            cuda_status = cudaStreamWaitEvent(backend->factor_streams[lane], group->level_gate, 0);
            if (cuda_status != cudaSuccess)
                return fail("gather gate wait", static_cast<int>(cuda_status));
        }

        std::vector<std::size_t> lane_load(lanes, 0);
        for (int p = level_begin; p < group->level_offsets[level + 1]; ++p)
        {
            const int node_index = group->level_nodes[p];
            const NodeLaunch &node = group->launches[node_index];
            if (node_index == group->front_node || node.width <= CHAINSDP_GPU_COMPONENT_SMALL_SOLVE_WIDTH)
                continue;
            const std::size_t lane = static_cast<std::size_t>(
                std::distance(lane_load.begin(), std::min_element(lane_load.begin(), lane_load.end())));
            const cublasStatus_t blas_status =
                enqueue_panel_solve(group, node_index, backend->factor_blas[lane], CUBLAS_OP_N, active_nrhs);
            if (blas_status != CUBLAS_STATUS_SUCCESS)
                return fail("forward TRSM", static_cast<int>(blas_status));
            std::size_t work = 0;
            if (!checked_product(static_cast<std::size_t>(node.width), static_cast<std::size_t>(node.width), &work) ||
                !checked_add(lane_load[lane], work, &lane_load[lane]))
            {
                discard_capture(origin);
                capturing = false;
                return GPU_COMPONENT_SUPERNODAL_OVERFLOW;
            }
        }
        for (std::size_t lane = 0; lane < lanes; ++lane)
        {
            cuda_status = cudaEventRecord(group->level_done[lane], backend->factor_streams[lane]);
            if (cuda_status != cudaSuccess)
                return fail("level completion record", static_cast<int>(cuda_status));
        }
        for (std::size_t lane = 1; lane < lanes; ++lane)
        {
            cuda_status = cudaStreamWaitEvent(origin, group->level_done[lane], 0);
            if (cuda_status != cudaSuccess)
                return fail("level completion wait", static_cast<int>(cuda_status));
        }
    }
    capturing = false;
    return finish_capture(origin, all);
}

int capture_backward_graph(DeviceGroup *group, gpu_component_supernodal_t *backend, int active_nrhs, cudaGraph_t all)
{
    if (!group || !backend || !group->d_vectors || !group->d_rhs_pointers || !group->d_node_offsets ||
        !group->d_node_rows || !group->d_node_widths || !group->d_node_row_offsets || !group->d_node_row_indices ||
        !group->d_level_nodes || active_nrhs <= 0 || active_nrhs > group->nrhs || group->nrhs <= 0 ||
        group->plan_n <= 0 || group->launches.empty() || group->front_node <= 0 ||
        group->front_node >= static_cast<int>(group->launches.size()) || group->level_offsets.empty() ||
        group->level_nodes.size() != group->launches.size() || backend->factor_streams.empty() ||
        backend->factor_blas.size() != backend->factor_streams.size())
    {
        return GPU_COMPONENT_SUPERNODAL_INVALID;
    }
    const std::size_t lanes = backend->factor_streams.size();
    const int event_status = ensure_level_events(group, lanes);
    if (event_status != GPU_COMPONENT_SUPERNODAL_OK)
        return event_status;
    cudaStream_t origin = backend->factor_streams.front();
    cudaError_t cuda_status = cudaStreamBeginCapture(origin, cudaStreamCaptureModeGlobal);
    if (cuda_status != cudaSuccess)
        return GPU_COMPONENT_SUPERNODAL_VENDOR;
    bool capturing = true;
    auto fail = [&](const char *operation, int vendor_status)
    {
        std::fprintf(stderr, "[stage] error: level backward %s failed with status %d\n", operation, vendor_status);
        if (capturing)
        {
            discard_capture(origin);
            capturing = false;
        }
        return GPU_COMPONENT_SUPERNODAL_VENDOR;
    };
    cuda_status = cudaEventRecord(group->level_gate, origin);
    if (cuda_status != cudaSuccess)
        return fail("initial gate record", static_cast<int>(cuda_status));
    for (std::size_t lane = 1; lane < lanes; ++lane)
    {
        cuda_status = cudaStreamWaitEvent(backend->factor_streams[lane], group->level_gate, 0);
        if (cuda_status != cudaSuccess)
            return fail("initial gate wait", static_cast<int>(cuda_status));
    }

    const int level_count = static_cast<int>(group->level_offsets.size()) - 1;
    for (int level = level_count - 1; level >= 0; --level)
    {
        const int level_begin = group->level_offsets[level];
        const int level_nodes = group->level_offsets[level + 1] - level_begin;
        int maximum_width = 0;
        for (int p = level_begin; p < group->level_offsets[level + 1]; ++p)
        {
            const int node_index = group->level_nodes[p];
            if (node_index < 0 || node_index > group->front_node)
                return fail("node schedule", GPU_COMPONENT_SUPERNODAL_INVALID);
            if (node_index != group->front_node)
            {
                const int width = group->launches[node_index].width;
                maximum_width = std::max(maximum_width, width);
                if (width <= 0)
                {
                    discard_capture(origin);
                    capturing = false;
                    return GPU_COMPONENT_SUPERNODAL_OVERFLOW;
                }
            }
        }
        std::size_t blocks = 0;
        if (!checked_product(
                static_cast<std::size_t>(level_nodes), static_cast<std::size_t>(group->batches), &blocks) ||
            !checked_product(blocks, static_cast<std::size_t>(active_nrhs), &blocks) || blocks == 0 ||
            blocks > static_cast<std::size_t>(std::numeric_limits<unsigned>::max()))
        {
            discard_capture(origin);
            capturing = false;
            return GPU_COMPONENT_SUPERNODAL_OVERFLOW;
        }
        std::size_t expanded_blocks = 0;
        if (!checked_product(blocks, static_cast<std::size_t>(maximum_width), &expanded_blocks))
        {
            discard_capture(origin);
            capturing = false;
            return GPU_COMPONENT_SUPERNODAL_OVERFLOW;
        }
        const bool row_parallel = blocks <= CHAINSDP_GPU_SUPERNODAL_ROW_PARALLEL_MAX_NODE_BLOCKS &&
            maximum_width >= CHAINSDP_GPU_SUPERNODAL_WARP_TRIANGULAR_MIN_WIDTH &&
            expanded_blocks <= CHAINSDP_GPU_SUPERNODAL_ROW_PARALLEL_MAX_EXPANDED_BLOCKS;
        if (row_parallel)
        {
            const std::size_t row_blocks = expanded_blocks;
            if (row_blocks == 0 || row_blocks > static_cast<std::size_t>(std::numeric_limits<unsigned>::max()))
            {
                discard_capture(origin);
                capturing = false;
                return GPU_COMPONENT_SUPERNODAL_OVERFLOW;
            }
            k_backward_update_level_rows<<<static_cast<unsigned>(row_blocks), 32, 0, origin>>>(
                group->batches,
                active_nrhs,
                group->nrhs,
                group->plan_n,
                static_cast<int>(group->panel_entries),
                level_begin,
                level_nodes,
                maximum_width,
                group->front_node,
                group->d_level_nodes,
                group->d_node_offsets,
                group->d_node_rows,
                group->d_node_widths,
                group->d_node_row_offsets,
                group->d_node_row_indices,
                group->d_work,
                group->d_vectors);
            cuda_status = cudaGetLastError();
            if (cuda_status != cudaSuccess)
                return fail("row-parallel backward update", static_cast<int>(cuda_status));
            k_backward_solve_level<<<static_cast<unsigned>(blocks), 32, 0, origin>>>(
                group->batches,
                active_nrhs,
                group->nrhs,
                group->plan_n,
                static_cast<int>(group->panel_entries),
                level_begin,
                level_nodes,
                group->front_node,
                CHAINSDP_GPU_COMPONENT_SMALL_SOLVE_WIDTH,
                group->d_level_nodes,
                group->d_node_offsets,
                group->d_node_rows,
                group->d_node_widths,
                group->d_node_row_offsets,
                group->d_node_row_indices,
                group->d_work,
                group->d_vectors);
        }
        else
        {
            k_backward_update_solve_level<<<static_cast<unsigned>(blocks), kSmallSolveThreads, 0, origin>>>(
                group->batches,
                active_nrhs,
                group->nrhs,
                group->plan_n,
                static_cast<int>(group->panel_entries),
                level_begin,
                level_nodes,
                group->front_node,
                CHAINSDP_GPU_COMPONENT_SMALL_SOLVE_WIDTH,
                group->d_level_nodes,
                group->d_node_offsets,
                group->d_node_rows,
                group->d_node_widths,
                group->d_node_row_offsets,
                group->d_node_row_indices,
                group->d_work,
                group->d_vectors);
        }
        cuda_status = cudaGetLastError();
        if (cuda_status != cudaSuccess)
            return fail("fused level backward update", static_cast<int>(cuda_status));

        cuda_status = cudaEventRecord(group->level_gate, origin);
        if (cuda_status != cudaSuccess)
            return fail("backward update gate record", static_cast<int>(cuda_status));

        for (std::size_t lane = 1; lane < lanes; ++lane)
        {
            cuda_status = cudaStreamWaitEvent(backend->factor_streams[lane], group->level_gate, 0);
            if (cuda_status != cudaSuccess)
                return fail("backward update gate wait", static_cast<int>(cuda_status));
        }

        std::vector<std::size_t> lane_load(lanes, 0);
        for (int p = level_begin; p < group->level_offsets[level + 1]; ++p)
        {
            const int node_index = group->level_nodes[p];
            const NodeLaunch &node = group->launches[node_index];
            if (node_index == group->front_node || node.width <= CHAINSDP_GPU_COMPONENT_SMALL_SOLVE_WIDTH)
                continue;
            const std::size_t lane = static_cast<std::size_t>(
                std::distance(lane_load.begin(), std::min_element(lane_load.begin(), lane_load.end())));
            const cublasStatus_t blas_status =
                enqueue_panel_solve(group, node_index, backend->factor_blas[lane], CUBLAS_OP_T, active_nrhs);
            if (blas_status != CUBLAS_STATUS_SUCCESS)
                return fail("backward TRSM", static_cast<int>(blas_status));
            std::size_t work = 0;
            if (!checked_product(static_cast<std::size_t>(node.width), static_cast<std::size_t>(node.width), &work) ||
                !checked_add(lane_load[lane], work, &lane_load[lane]))
            {
                discard_capture(origin);
                capturing = false;
                return GPU_COMPONENT_SUPERNODAL_OVERFLOW;
            }
        }
        for (std::size_t lane = 0; lane < lanes; ++lane)
        {
            cuda_status = cudaEventRecord(group->level_done[lane], backend->factor_streams[lane]);
            if (cuda_status != cudaSuccess)
                return fail("level completion record", static_cast<int>(cuda_status));
        }
        for (std::size_t lane = 1; lane < lanes; ++lane)
        {
            cuda_status = cudaStreamWaitEvent(origin, group->level_done[lane], 0);
            if (cuda_status != cudaSuccess)
                return fail("level completion wait", static_cast<int>(cuda_status));
        }
    }
    capturing = false;
    return finish_capture(origin, all);
}

int ensure_factor_streams(gpu_component_supernodal_t *backend)
{
    if (!backend->factor_streams.empty())
        return GPU_COMPONENT_SUPERNODAL_OK;
    const auto lanes = static_cast<std::size_t>(lane_count(backend->groups.size()));
    try
    {
        backend->factor_streams.assign(lanes, nullptr);
        backend->factor_blas.assign(lanes, nullptr);
        backend->factor_blas_workspace.assign(lanes * backend->groups.size(), nullptr);
        backend->factor_solver.assign(lanes, nullptr);
    }
    catch (const std::bad_alloc &)
    {
        return GPU_COMPONENT_SUPERNODAL_MEMORY;
    }
    auto cleanup = [&]()
    {
        for (cublasHandle_t handle : backend->factor_blas)
        {
            if (handle)
                (void)cublasDestroy(handle);
        }
        cudaFree(backend->d_factor_blas_workspace);
        backend->d_factor_blas_workspace = nullptr;
        for (cusolverDnHandle_t handle : backend->factor_solver)
        {
            if (handle)
                (void)cusolverDnDestroy(handle);
        }
        for (cudaStream_t stream : backend->factor_streams)
        {
            if (stream)
                (void)cudaStreamDestroy(stream);
        }
        backend->factor_streams.clear();
        backend->factor_blas.clear();
        backend->factor_blas_workspace.clear();
        backend->factor_solver.clear();
    };
    if (cudaMalloc(&backend->d_factor_blas_workspace, backend->factor_blas_workspace.size() * kBlasWorkspaceBytes) !=
        cudaSuccess)
    {
        cleanup();
        return GPU_COMPONENT_SUPERNODAL_MEMORY;
    }
    for (std::size_t index = 0; index < backend->factor_blas_workspace.size(); ++index)
        backend->factor_blas_workspace[index] =
            static_cast<unsigned char *>(backend->d_factor_blas_workspace) + index * kBlasWorkspaceBytes;
    for (std::size_t lane = 0; lane < lanes; ++lane)
    {
        if (cudaStreamCreateWithFlags(&backend->factor_streams[lane], cudaStreamNonBlocking) != cudaSuccess ||
            create_handle(&backend->factor_blas[lane]) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(backend->factor_blas[lane], backend->factor_streams[lane]) != CUBLAS_STATUS_SUCCESS ||
            create_handle(&backend->factor_solver[lane]) != CUSOLVER_STATUS_SUCCESS ||
            cusolverDnSetStream(backend->factor_solver[lane], backend->factor_streams[lane]) != CUSOLVER_STATUS_SUCCESS)
        {
            cleanup();
            return GPU_COMPONENT_SUPERNODAL_VENDOR;
        }
    }
    return GPU_COMPONENT_SUPERNODAL_OK;
}

int select_group_blas_workspaces(gpu_component_supernodal_t *backend, std::size_t group_index)
{
    const std::size_t lanes = backend->factor_blas.size();
    for (std::size_t lane = 0; lane < lanes; ++lane)
    {
        if (cublasSetWorkspace(backend->factor_blas[lane],
                               backend->factor_blas_workspace[group_index * lanes + lane],
                               kBlasWorkspaceBytes) != CUBLAS_STATUS_SUCCESS)
            return GPU_COMPONENT_SUPERNODAL_VENDOR;
    }
    return GPU_COMPONENT_SUPERNODAL_OK;
}

/* Builds the graph of all groups the first time it is needed: capture(group, all) adds the node of a group. */
template <typename Capture>
int build_graph(gpu_component_supernodal_t *backend, cudaGraphExec_t *executable, Capture capture)
{
    if (*executable)
        return GPU_COMPONENT_SUPERNODAL_OK;
    cudaGraph_t all = nullptr;
    if (cudaGraphCreate(&all, 0) != cudaSuccess)
        return GPU_COMPONENT_SUPERNODAL_VENDOR;
    int status = GPU_COMPONENT_SUPERNODAL_OK;
    for (std::size_t index = 0; status == GPU_COMPONENT_SUPERNODAL_OK && index < backend->groups.size(); ++index)
    {
        status = select_group_blas_workspaces(backend, index);
        if (status == GPU_COMPONENT_SUPERNODAL_OK)
            status = capture(&backend->groups[index], all);
    }
    if (status == GPU_COMPONENT_SUPERNODAL_OK && cudaGraphInstantiate(executable, all, 0) != cudaSuccess)
    {
        *executable = nullptr;
        status = GPU_COMPONENT_SUPERNODAL_VENDOR;
    }
    (void)cudaGraphDestroy(all);
    return status;
}

} // namespace

namespace
{

/* Checks the plans and the schedules, allocates the device storage and fills it. */
bool setup(gpu_component_supernodal_t *backend, const gpu_component_supernodal_create_input &input)
{
    if (!input.plans || !input.batch_sizes || !input.schedules || !input.reduced_entries || !input.retained_entries ||
        input.plans->empty() || input.plans->size() != input.batch_sizes->size() ||
        input.plans->size() != input.schedules->size() || g_gpu.stream == nullptr || input.reduced_count <= 0 ||
        input.reduced_n <= 0 || input.n <= 0 || input.nrhs <= 0 || input.nrhs > kMaximumRhs ||
        input.reduced_n > std::numeric_limits<int>::max() / input.nrhs ||
        input.n > std::numeric_limits<int>::max() / input.nrhs || input.reduced_entries->empty() ||
        input.reduced_entries->size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    {
        std::fprintf(stderr, "[stage] error: invalid supernodal plan or batch input\n");
        return false;
    }
    const auto &plans = *input.plans;
    const auto &batch_sizes = *input.batch_sizes;
    const auto &schedules = *input.schedules;
    const auto &reduced_entries = *input.reduced_entries;
    const auto &retained_entries = *input.retained_entries;
    const int nrhs = input.nrhs;
    const int reduced_count = input.reduced_count;
    const int reduced_rhs_count = nrhs * input.reduced_n;
    const int full_solution_count = nrhs * input.n;
    backend->stream = g_gpu.stream;
    backend->reduced_entries = static_cast<int>(reduced_entries.size());
    backend->retained_entries = static_cast<int>(retained_entries.size());
    backend->reduced_count = reduced_count;
    backend->reduced_n = input.reduced_n;
    backend->n = input.n;
    backend->nrhs = nrhs;
    backend->groups.resize(plans.size());
    backend->stats.groups = static_cast<int>(plans.size());

    std::size_t panel_bytes = 0;
    std::size_t metadata_bytes = 0;
    std::vector<GroupArenaLayout> arena_layouts(plans.size());
    for (std::size_t group_index = 0; group_index < plans.size(); ++group_index)
    {
        const chainsdp::SchurSupernodalPlan &plan = plans[group_index];
        const chainsdp::SchurSupernodalNumericSchedule &schedule = schedules[group_index];
        const int batches = batch_sizes[group_index];
        std::size_t expected_scales = 0;
        std::size_t expected_vectors = 0;
        std::size_t expected_rhs_entries = 0;
        const bool valid_scale_product = checked_product(static_cast<std::size_t>(batches),
                                                         static_cast<std::size_t>(std::max(0, plan.interior_n)),
                                                         &expected_scales);
        const bool valid_vector_product =
            checked_product(static_cast<std::size_t>(batches), static_cast<std::size_t>(nrhs), &expected_vectors) &&
            checked_product(expected_vectors, static_cast<std::size_t>(std::max(0, plan.n)), &expected_vectors);
        const bool valid_rhs_product =
            checked_product(expected_scales, static_cast<std::size_t>(nrhs), &expected_rhs_entries);
        if (batches <= 0 || plan.n <= 0 || plan.interior_n <= 0 || plan.interior_n >= plan.n || plan.front_node < 0 ||
            plan.front_node >= static_cast<int>(plan.nodes.size()) ||
            plan.front_node + 1 != static_cast<int>(plan.nodes.size()) || plan.panel_entries == 0 ||
            plan.entry_scatter.empty() ||
            plan.panel_entries > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            plan.tasks.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            plan.task_row_maps.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            plan.task_offsets.size() != plan.nodes.size() + 1 || plan.task_offsets.front() != 0 ||
            plan.task_offsets.back() != static_cast<int>(plan.tasks.size()) || !valid_scale_product ||
            !valid_vector_product || !valid_rhs_product ||
            expected_scales > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            expected_vectors > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            schedule.scale_count != static_cast<int>(expected_scales) ||
            schedule.vector_count != static_cast<int>(expected_vectors) ||
            schedule.scale_entries.size() != static_cast<std::size_t>(schedule.scale_count) ||
            schedule.value_entries.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            schedule.front_entries.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            schedule.front_offsets.size() != schedule.front_targets.size() + 1 || schedule.front_offsets.front() != 0 ||
            schedule.front_offsets.back() != static_cast<int>(schedule.front_entries.size()) ||
            (schedule.front_entries.empty() != schedule.front_targets.empty()) || schedule.rhs_entries.empty() ||
            schedule.rhs_entries.size() != expected_rhs_entries ||
            schedule.rhs_entries.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            schedule.condensed_rhs_entries.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            schedule.condensed_rhs_offsets.size() != schedule.condensed_rhs_targets.size() + 1 ||
            schedule.condensed_rhs_offsets.front() != 0 ||
            schedule.condensed_rhs_offsets.back() != static_cast<int>(schedule.condensed_rhs_entries.size()) ||
            (schedule.condensed_rhs_entries.empty() != schedule.condensed_rhs_targets.empty()) ||
            schedule.front_solution_entries.size() != schedule.condensed_rhs_entries.size() ||
            schedule.interior_solution_entries.size() != expected_rhs_entries ||
            schedule.front_solution_entries.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            schedule.interior_solution_entries.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        {
            std::fprintf(stderr, "[stage] error: invalid plan for group %zu\n", group_index);
            return false;
        }
        for (std::size_t node_index = 0; node_index < plan.nodes.size(); ++node_index)
        {
            const chainsdp::SchurSupernodalPanel &node = plan.nodes[node_index];
            const std::size_t rows = node.rows.size();
            std::size_t entries = 0;
            if (node.width <= 0 || rows < static_cast<std::size_t>(node.width) ||
                rows > static_cast<std::size_t>(std::numeric_limits<int>::max()) || node.first_column < 0 ||
                node.first_column > plan.n - node.width || node.value_offset < 0 ||
                !checked_product(rows, static_cast<std::size_t>(node.width), &entries) ||
                static_cast<std::size_t>(node.value_offset) > plan.panel_entries ||
                entries > plan.panel_entries - node.value_offset || plan.task_offsets[node_index] < 0 ||
                plan.task_offsets[node_index] > plan.task_offsets[node_index + 1] ||
                plan.task_offsets[node_index + 1] > static_cast<int>(plan.tasks.size()))
            {
                std::fprintf(stderr, "[stage] error: group %zu has an invalid node %zu\n", group_index, node_index);
                return false;
            }
            for (int row : node.rows)
            {
                if (row < 0 || row >= plan.n)
                {
                    std::fprintf(stderr, "[stage] error: invalid node row in group %zu\n", group_index);
                    return false;
                }
            }
            for (int column = 0; column < node.width; ++column)
            {
                if (node.rows[static_cast<std::size_t>(column)] != node.first_column + column)
                {
                    std::fprintf(stderr, "[stage] error: non-canonical node pivot row in group %zu\n", group_index);
                    return false;
                }
            }
            for (int task_index = plan.task_offsets[node_index]; task_index < plan.task_offsets[node_index + 1];
                 ++task_index)
            {
                const chainsdp::SchurSupernodalUpdate &task = plan.tasks[task_index];
                if (task.source < 0 || task.source >= static_cast<int>(plan.nodes.size()) ||
                    task.target != static_cast<int>(node_index) || task.map_offset < 0 ||
                    static_cast<std::size_t>(task.map_offset) > plan.task_row_maps.size() ||
                    rows > plan.task_row_maps.size() - task.map_offset)
                {
                    std::fprintf(stderr, "[stage] error: group %zu has an invalid task %d\n", group_index, task_index);
                    return false;
                }
                const int source_rows = static_cast<int>(plan.nodes[task.source].rows.size());
                for (std::size_t row = 0; row < rows; ++row)
                {
                    const int mapping = plan.task_row_maps[task.map_offset + row];
                    if (mapping < -1 || mapping >= source_rows)
                    {
                        std::fprintf(stderr, "[stage] error: invalid task-row mapping in group %zu\n", group_index);
                        return false;
                    }
                }
            }
        }
        if (plans.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            plan.nodes.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            backend->stats.total_batches > std::numeric_limits<int>::max() - batches)
        {
            return false;
        }
        backend->stats.total_batches += batches;
        std::size_t group_panel_doubles = 0;
        if (!checked_product(plan.panel_entries, static_cast<std::size_t>(batches), &group_panel_doubles) ||
            !checked_add_product(group_panel_doubles, 2 * sizeof(double), &panel_bytes))
        {
            return false;
        }
        std::vector<unsigned char> scale_written(expected_scales, 0);
        for (const chainsdp::SchurSupernodalScaleEntry &entry : schedule.scale_entries)
        {
            if (entry.source < 0 || entry.destination < 0 ||
                static_cast<std::size_t>(entry.destination) >= expected_scales || scale_written[entry.destination]++)
            {
                std::fprintf(stderr, "[stage] error: invalid scale schedule in group %zu\n", group_index);
                return false;
            }
        }
        std::vector<unsigned char> value_written(group_panel_doubles, 0);
        for (const chainsdp::SchurSupernodalValueEntry &entry : schedule.value_entries)
        {
            if (entry.source < 0 || entry.destination < 0 || entry.row_scale < 0 ||
                static_cast<std::size_t>(entry.destination) >= group_panel_doubles ||
                entry.row_scale >= schedule.scale_count || entry.column_scale < -1 ||
                entry.column_scale >= schedule.scale_count || value_written[entry.destination]++)
            {
                std::fprintf(stderr, "[stage] error: invalid value schedule in group %zu\n", group_index);
                return false;
            }
        }
        for (const chainsdp::SchurSupernodalFrontEntry &entry : schedule.front_entries)
        {
            if (entry.source < 0 || entry.destination < 0 ||
                static_cast<std::size_t>(entry.source) >= group_panel_doubles || entry.destination >= reduced_count)
            {
                std::fprintf(stderr, "[stage] error: invalid front schedule in group %zu\n", group_index);
                return false;
            }
        }
        for (std::size_t target_index = 0; target_index < schedule.front_targets.size(); ++target_index)
        {
            const int target = schedule.front_targets[target_index];
            const int begin = schedule.front_offsets[target_index];
            const int end = schedule.front_offsets[target_index + 1];
            if (target < 0 || target >= reduced_count || begin < 0 || begin >= end ||
                end > static_cast<int>(schedule.front_entries.size()) ||
                (target_index > 0 && schedule.front_targets[target_index - 1] >= target))
            {
                std::fprintf(stderr, "[stage] error: invalid front reduction in group %zu\n", group_index);
                return false;
            }
            for (int p = begin; p < end; ++p)
            {
                if (schedule.front_entries[p].destination != target)
                {
                    std::fprintf(stderr, "[stage] error: front target mismatch in group %zu\n", group_index);
                    return false;
                }
            }
        }
        std::vector<unsigned char> rhs_written(expected_vectors, 0);
        for (const chainsdp::SchurSupernodalRhsEntry &entry : schedule.rhs_entries)
        {
            if (entry.source < 0 || entry.destination < 0 || entry.scale < 0 || entry.rhs < 0 || entry.rhs >= nrhs ||
                static_cast<std::size_t>(entry.destination) >= expected_vectors ||
                entry.scale >= schedule.scale_count || rhs_written[entry.destination]++)
            {
                std::fprintf(stderr, "[stage] error: invalid RHS schedule in group %zu\n", group_index);
                return false;
            }
        }
        for (const chainsdp::SchurSupernodalRhsEntry &entry : schedule.front_solution_entries)
        {
            if (entry.source < 0 || entry.source >= reduced_rhs_count || entry.destination < 0 ||
                static_cast<std::size_t>(entry.destination) >= expected_vectors || entry.scale != -1 || entry.rhs < 0 ||
                entry.rhs >= nrhs || rhs_written[entry.destination]++)
            {
                std::fprintf(stderr, "[stage] error: invalid front solution schedule in group %zu\n", group_index);
                return false;
            }
        }
        for (std::size_t destination = 0; destination < rhs_written.size(); ++destination)
        {
            const int local = static_cast<int>(destination % plan.n);
            const unsigned char written = rhs_written[destination];
            if (written != 1 && !(written == 0 && local >= plan.interior_n))
            {
                std::fprintf(stderr, "[stage] error: incomplete vector schedule in group %zu\n", group_index);
                return false;
            }
        }
        for (const chainsdp::SchurSupernodalRhsEntry &entry : schedule.interior_solution_entries)
        {
            if (entry.source < 0 || static_cast<std::size_t>(entry.source) >= expected_vectors ||
                entry.destination < 0 || entry.destination >= full_solution_count || entry.scale < 0 ||
                entry.scale >= schedule.scale_count || entry.rhs < 0 || entry.rhs >= nrhs)
            {
                std::fprintf(stderr, "[stage] error: invalid interior solution schedule in group %zu\n", group_index);
                return false;
            }
        }
        for (const chainsdp::SchurSupernodalFrontEntry &entry : schedule.condensed_rhs_entries)
        {
            if (entry.source < 0 || entry.destination < 0 ||
                static_cast<std::size_t>(entry.source) >= expected_vectors || entry.destination >= reduced_rhs_count)
            {
                std::fprintf(stderr, "[stage] error: invalid condensed RHS schedule in group %zu\n", group_index);
                return false;
            }
        }
        for (std::size_t target_index = 0; target_index < schedule.condensed_rhs_targets.size(); ++target_index)
        {
            const int target = schedule.condensed_rhs_targets[target_index];
            const int begin = schedule.condensed_rhs_offsets[target_index];
            const int end = schedule.condensed_rhs_offsets[target_index + 1];
            if (target < 0 || target >= reduced_rhs_count || begin < 0 || begin >= end ||
                end > static_cast<int>(schedule.condensed_rhs_entries.size()) ||
                (target_index > 0 && schedule.condensed_rhs_targets[target_index - 1] >= target))
            {
                std::fprintf(stderr, "[stage] error: invalid condensed RHS reduction in group %zu\n", group_index);
                return false;
            }
            for (int p = begin; p < end; ++p)
            {
                if (schedule.condensed_rhs_entries[p].destination != target)
                {
                    std::fprintf(stderr, "[stage] error: condensed RHS target mismatch in group %zu\n", group_index);
                    return false;
                }
            }
        }
        const std::size_t nodes = plan.nodes.size();
        std::size_t node_row_count = 0;
        for (const chainsdp::SchurSupernodalPanel &node : plan.nodes)
        {
            if (!checked_add(node_row_count, node.rows.size(), &node_row_count))
            {
                return false;
            }
        }
        std::size_t pointer_count = 0;
        if (!checked_product(nodes, static_cast<std::size_t>(batches), &pointer_count))
        {
            return false;
        }
        GroupArenaLayout &layout = arena_layouts[group_index];
        layout.offsets.fill(std::numeric_limits<std::size_t>::max());
        if (!append_arena_array<chainsdp::SchurSupernodalUpdate>(&layout, kArenaTasks, plan.tasks.size()) ||
            !append_arena_array<int>(&layout, kArenaTaskRowMaps, plan.task_row_maps.size()) ||
            !append_arena_array<int>(&layout, kArenaNodeOffsets, nodes) ||
            !append_arena_array<int>(&layout, kArenaNodeRows, nodes) ||
            !append_arena_array<int>(&layout, kArenaNodeWidths, nodes) ||
            !append_arena_array<int>(&layout, kArenaNodeTaskOffsets, plan.task_offsets.size()) ||
            !append_arena_array<int>(&layout, kArenaNodeRowOffsets, nodes) ||
            !append_arena_array<int>(&layout, kArenaNodeRowIndices, node_row_count) ||
            !append_arena_array<int>(&layout, kArenaLevelNodes, nodes) ||
            !append_arena_array<double *>(&layout, kArenaTopPointers, pointer_count) ||
            !append_arena_array<double *>(&layout, kArenaBelowPointers, pointer_count) ||
            !append_arena_array<double *>(&layout, kArenaRhsPointers, pointer_count) ||
            !append_arena_array<int>(&layout, kArenaFactorInfo, pointer_count) ||
            !append_arena_array<chainsdp::SchurSupernodalScaleEntry>(
                &layout, kArenaScaleEntries, schedule.scale_entries.size()) ||
            !append_arena_array<chainsdp::SchurSupernodalValueEntry>(
                &layout, kArenaValueEntries, schedule.value_entries.size()) ||
            !append_arena_array<chainsdp::SchurSupernodalFrontEntry>(
                &layout, kArenaFrontEntries, schedule.front_entries.size()) ||
            !append_arena_array<int>(&layout, kArenaFrontOffsets, schedule.front_offsets.size()) ||
            !append_arena_array<int>(&layout, kArenaFrontTargets, schedule.front_targets.size()) ||
            !append_arena_array<chainsdp::SchurSupernodalRhsEntry>(
                &layout, kArenaRhsEntries, schedule.rhs_entries.size()) ||
            !append_arena_array<chainsdp::SchurSupernodalRhsEntry>(
                &layout, kArenaFrontSolutionEntries, schedule.front_solution_entries.size()) ||
            !append_arena_array<chainsdp::SchurSupernodalRhsEntry>(
                &layout, kArenaInteriorSolutionEntries, schedule.interior_solution_entries.size()) ||
            !append_arena_array<double>(&layout, kArenaScales, static_cast<std::size_t>(schedule.scale_count)) ||
            !append_arena_array<double>(&layout, kArenaVectors, static_cast<std::size_t>(schedule.vector_count)) ||
            !checked_add(metadata_bytes, layout.bytes, &metadata_bytes))
        {
            return false;
        }
    }

    constexpr int kSolveTaskChunk = 256;
    std::vector<SolveGroupRange> solve_tasks;
    for (int kind = 0; kind < kSolveTaskKindCount; ++kind)
    {
        if (solve_tasks.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        {
            return false;
        }
        backend->solve_task_offsets[kind] = static_cast<int>(solve_tasks.size());
        for (std::size_t group_index = 0; group_index < schedules.size(); ++group_index)
        {
            const chainsdp::SchurSupernodalNumericSchedule &schedule = schedules[group_index];
            if (kind == kSolveClearVectors)
            {
                const chainsdp::SchurSupernodalPlan &plan = plans[group_index];
                const int front = plan.n - plan.interior_n;
                const int columns = batch_sizes[group_index] * nrhs;
                for (int column = 0; column < columns; ++column)
                {
                    const int base = column * plan.n + plan.interior_n;
                    for (int offset = 0; offset < front; offset += kSolveTaskChunk)
                    {
                        solve_tasks.push_back(
                            {static_cast<int>(group_index), base + offset, std::min(kSolveTaskChunk, front - offset)});
                    }
                }
                continue;
            }
            int entries = 0;
            switch (kind)
            {
                case kSolvePackRhs:
                    entries = static_cast<int>(schedule.rhs_entries.size());
                    break;
                case kSolvePackFront:
                    entries = static_cast<int>(schedule.front_solution_entries.size());
                    break;
                case kSolveScatterInterior:
                    entries = static_cast<int>(schedule.interior_solution_entries.size());
                    break;
                default:
                    return false;
            }
            for (int begin = 0; begin < entries; begin += kSolveTaskChunk)
            {
                solve_tasks.push_back(
                    {static_cast<int>(group_index), begin, std::min(kSolveTaskChunk, entries - begin)});
            }
        }
        if (solve_tasks.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        {
            return false;
        }
        backend->solve_task_counts[kind] = static_cast<int>(solve_tasks.size()) - backend->solve_task_offsets[kind];
    }

    std::vector<std::vector<SolveCondensedEntry>> condensed_by_target(static_cast<std::size_t>(reduced_rhs_count));
    for (std::size_t group_index = 0; group_index < schedules.size(); ++group_index)
    {
        const chainsdp::SchurSupernodalNumericSchedule &schedule = schedules[group_index];
        for (std::size_t target_index = 0; target_index < schedule.condensed_rhs_targets.size(); ++target_index)
        {
            const int target = schedule.condensed_rhs_targets[target_index];
            std::vector<SolveCondensedEntry> &bucket = condensed_by_target[static_cast<std::size_t>(target)];
            for (int p = schedule.condensed_rhs_offsets[target_index];
                 p < schedule.condensed_rhs_offsets[target_index + 1];
                 ++p)
            {
                bucket.push_back({static_cast<int>(group_index), schedule.condensed_rhs_entries[p].source});
            }
        }
    }
    std::vector<SolveCondensedEntry> solve_condensed_entries;
    std::vector<int> solve_condensed_offsets(1, 0);
    std::vector<int> solve_condensed_targets;
    for (int target = 0; target < reduced_rhs_count; ++target)
    {
        const std::vector<SolveCondensedEntry> &bucket = condensed_by_target[static_cast<std::size_t>(target)];
        if (bucket.empty())
            continue;
        std::size_t combined_entries = 0;
        if (!checked_add(solve_condensed_entries.size(), bucket.size(), &combined_entries) ||
            combined_entries > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        {
            return false;
        }
        solve_condensed_entries.insert(solve_condensed_entries.end(), bucket.begin(), bucket.end());
        solve_condensed_targets.push_back(target);
        solve_condensed_offsets.push_back(static_cast<int>(solve_condensed_entries.size()));
    }
    backend->solve_condensed_targets = static_cast<int>(solve_condensed_targets.size());

    backend->stats.panel_bytes = panel_bytes;
    std::vector<unsigned char> reduced_written(static_cast<std::size_t>(reduced_count), 0);
    for (const chainsdp::SchurSupernodalScaleEntry &entry : reduced_entries)
    {
        if (entry.source < 0 || entry.destination < 0 || entry.destination >= reduced_count ||
            reduced_written[entry.destination]++)
        {
            std::fprintf(stderr, "[stage] error: invalid reduced gather schedule\n");
            return false;
        }
    }
    std::vector<unsigned char> reduced_rhs_written(static_cast<std::size_t>(reduced_rhs_count), 0);
    std::vector<unsigned char> full_solution_written(static_cast<std::size_t>(full_solution_count), 0);
    for (const chainsdp::SchurSupernodalScaleEntry &entry : retained_entries)
    {
        if (entry.source < 0 || entry.source >= full_solution_count || entry.destination < 0 ||
            entry.destination >= reduced_rhs_count || reduced_rhs_written[entry.destination]++ ||
            full_solution_written[entry.source]++)
        {
            std::fprintf(stderr, "[stage] error: invalid schedule of the retained rows\n");
            return false;
        }
    }
    if (retained_entries.size() != static_cast<std::size_t>(reduced_rhs_count))
    {
        std::fprintf(stderr, "[stage] error: incomplete schedule of the retained rows\n");
        return false;
    }
    for (const chainsdp::SchurSupernodalNumericSchedule &schedule : schedules)
    {
        for (const chainsdp::SchurSupernodalRhsEntry &entry : schedule.interior_solution_entries)
        {
            if (full_solution_written[entry.destination]++)
            {
                std::fprintf(stderr, "[stage] error: duplicate full solution destination\n");
                return false;
            }
        }
    }
    if (std::count(full_solution_written.begin(), full_solution_written.end(), static_cast<unsigned char>(0)) != 0)
    {
        std::fprintf(stderr, "[stage] error: incomplete full solution schedule\n");
        return false;
    }
    if (!checked_add_product(1, sizeof(int), &metadata_bytes) ||
        !checked_add_product(reduced_entries.size(), sizeof(chainsdp::SchurSupernodalScaleEntry), &metadata_bytes) ||
        !checked_add_product(retained_entries.size(), sizeof(chainsdp::SchurSupernodalScaleEntry), &metadata_bytes) ||
        !checked_add_product(static_cast<std::size_t>(full_solution_count), sizeof(double), &metadata_bytes) ||
        !checked_add_product(plans.size(), sizeof(DeviceSolveGroup), &metadata_bytes) ||
        !checked_add_product(solve_tasks.size(), sizeof(SolveGroupRange), &metadata_bytes) ||
        !checked_add_product(solve_condensed_entries.size(), sizeof(SolveCondensedEntry), &metadata_bytes) ||
        !checked_add_product(solve_condensed_offsets.size(), sizeof(int), &metadata_bytes) ||
        !checked_add_product(solve_condensed_targets.size(), sizeof(int), &metadata_bytes))
    {
        return false;
    }
    std::size_t workspaces = 0;
    if (!checked_product(static_cast<std::size_t>(lane_count(plans.size())), plans.size(), &workspaces) ||
        !checked_add_product(workspaces, kBlasWorkspaceBytes, &metadata_bytes))
        return false;
    backend->stats.metadata_bytes = metadata_bytes;
    if (!checked_add(panel_bytes, metadata_bytes, &backend->stats.total_bytes) ||
        (input.maximum_bytes != 0 && backend->stats.total_bytes > input.maximum_bytes))
    {
        if (input.maximum_bytes != 0)
            std::fprintf(stderr,
                         "[stage] error: supernodal storage needs %zu bytes (budget %zu)\n",
                         backend->stats.total_bytes,
                         input.maximum_bytes);
        return false;
    }

    for (std::size_t group_index = 0; group_index < plans.size(); ++group_index)
    {
        const chainsdp::SchurSupernodalPlan &plan = plans[group_index];
        const chainsdp::SchurSupernodalNumericSchedule &schedule = schedules[group_index];
        DeviceGroup &group = backend->groups[group_index];
        group.batches = batch_sizes[group_index];
        group.panel_entries = plan.panel_entries;
        group.scale_entries = static_cast<int>(schedule.scale_entries.size());
        group.value_entries = static_cast<int>(schedule.value_entries.size());
        group.front_targets = static_cast<int>(schedule.front_targets.size());
        group.plan_n = plan.n;
        group.nrhs = nrhs;
        group.front_node = plan.front_node;
        if (!chainsdp::valid_panel_level_schedule(static_cast<int>(plan.nodes.size()),
                                                  plan.node_levels,
                                                  plan.level_offsets,
                                                  plan.level_nodes,
                                                  plan.tasks))
        {
            std::fprintf(stderr, "[stage] error: invalid node-level schedule\n");
            return false;
        }
        group.level_offsets = plan.level_offsets;
        group.level_nodes = plan.level_nodes;
        std::size_t group_panel_doubles = 0;
        std::size_t group_panel_bytes = 0;
        checked_product(plan.panel_entries, static_cast<std::size_t>(group.batches), &group_panel_doubles);
        checked_product(group_panel_doubles, sizeof(double), &group_panel_bytes);
        std::size_t pointer_count = 0;
        checked_product(plan.nodes.size(), static_cast<std::size_t>(group.batches), &pointer_count);
        const GroupArenaLayout &arena_layout = arena_layouts[group_index];
        int status = allocate(reinterpret_cast<void **>(&group.d_initial), group_panel_bytes);
        if (status == 0)
            status = allocate(reinterpret_cast<void **>(&group.d_work), group_panel_bytes);
        if (status == 0)
            status = allocate(&group.d_metadata_arena, arena_layout.bytes);
        if (status == 0)
        {
            group.d_tasks =
                arena_view<chainsdp::SchurSupernodalUpdate>(group.d_metadata_arena, arena_layout, kArenaTasks);
            group.d_task_row_maps = arena_view<int>(group.d_metadata_arena, arena_layout, kArenaTaskRowMaps);
            group.d_node_offsets = arena_view<int>(group.d_metadata_arena, arena_layout, kArenaNodeOffsets);
            group.d_node_rows = arena_view<int>(group.d_metadata_arena, arena_layout, kArenaNodeRows);
            group.d_node_widths = arena_view<int>(group.d_metadata_arena, arena_layout, kArenaNodeWidths);
            group.d_node_task_offsets = arena_view<int>(group.d_metadata_arena, arena_layout, kArenaNodeTaskOffsets);
            group.d_node_row_offsets = arena_view<int>(group.d_metadata_arena, arena_layout, kArenaNodeRowOffsets);
            group.d_node_row_indices = arena_view<int>(group.d_metadata_arena, arena_layout, kArenaNodeRowIndices);
            group.d_level_nodes = arena_view<int>(group.d_metadata_arena, arena_layout, kArenaLevelNodes);
            group.d_top_pointers = arena_view<double *>(group.d_metadata_arena, arena_layout, kArenaTopPointers);
            group.d_below_pointers = arena_view<double *>(group.d_metadata_arena, arena_layout, kArenaBelowPointers);
            group.d_rhs_pointers = arena_view<double *>(group.d_metadata_arena, arena_layout, kArenaRhsPointers);
            group.d_factor_info = arena_view<int>(group.d_metadata_arena, arena_layout, kArenaFactorInfo);
            group.d_scale_entries = arena_view<chainsdp::SchurSupernodalScaleEntry>(
                group.d_metadata_arena, arena_layout, kArenaScaleEntries);
            group.d_value_entries = arena_view<chainsdp::SchurSupernodalValueEntry>(
                group.d_metadata_arena, arena_layout, kArenaValueEntries);
            group.d_front_entries = arena_view<chainsdp::SchurSupernodalFrontEntry>(
                group.d_metadata_arena, arena_layout, kArenaFrontEntries);
            group.d_front_offsets = arena_view<int>(group.d_metadata_arena, arena_layout, kArenaFrontOffsets);
            group.d_front_targets = arena_view<int>(group.d_metadata_arena, arena_layout, kArenaFrontTargets);
            group.d_rhs_entries =
                arena_view<chainsdp::SchurSupernodalRhsEntry>(group.d_metadata_arena, arena_layout, kArenaRhsEntries);
            group.d_front_solution_entries = arena_view<chainsdp::SchurSupernodalRhsEntry>(
                group.d_metadata_arena, arena_layout, kArenaFrontSolutionEntries);
            group.d_interior_solution_entries = arena_view<chainsdp::SchurSupernodalRhsEntry>(
                group.d_metadata_arena, arena_layout, kArenaInteriorSolutionEntries);
            group.d_scales = arena_view<double>(group.d_metadata_arena, arena_layout, kArenaScales);
            group.d_vectors = arena_view<double>(group.d_metadata_arena, arena_layout, kArenaVectors);
        }
        std::size_t node_row_count = 0;
        for (const chainsdp::SchurSupernodalPanel &node : plan.nodes)
            checked_add(node_row_count, node.rows.size(), &node_row_count);
        if (status != 0)
        {
            return false;
        }

        std::vector<int> node_offsets;
        std::vector<int> node_rows;
        std::vector<int> node_widths;
        std::vector<int> node_row_offsets;
        std::vector<int> node_row_indices;
        std::vector<double *> top_pointers;
        std::vector<double *> below_pointers;
        std::vector<double *> rhs_pointers;
        node_offsets.reserve(plan.nodes.size());
        node_rows.reserve(plan.nodes.size());
        node_widths.reserve(plan.nodes.size());
        node_row_offsets.reserve(plan.nodes.size());
        node_row_indices.reserve(node_row_count);
        group.launches.reserve(plan.nodes.size());
        top_pointers.reserve(pointer_count);
        below_pointers.reserve(pointer_count);
        rhs_pointers.reserve(pointer_count);
        for (std::size_t node_index = 0; node_index < plan.nodes.size(); ++node_index)
        {
            const chainsdp::SchurSupernodalPanel &node = plan.nodes[node_index];
            const int row_offset = static_cast<int>(node_row_indices.size());
            node_offsets.push_back(node.value_offset);
            node_rows.push_back(static_cast<int>(node.rows.size()));
            node_widths.push_back(node.width);
            node_row_offsets.push_back(row_offset);
            node_row_indices.insert(node_row_indices.end(), node.rows.begin(), node.rows.end());
            group.launches.push_back({node.value_offset,
                                      node.first_column,
                                      row_offset,
                                      static_cast<int>(node.rows.size()),
                                      node.width,
                                      plan.task_offsets[node_index],
                                      plan.task_offsets[node_index + 1]});
            for (int batch = 0; batch < group.batches; ++batch)
            {
                double *base = group.d_work + static_cast<std::size_t>(batch) * plan.panel_entries + node.value_offset;
                top_pointers.push_back(base);
                below_pointers.push_back(base + node.width);
                rhs_pointers.push_back(group.d_vectors + static_cast<std::size_t>(batch) * nrhs * plan.n +
                                       node.first_column);
            }
        }
        status = upload(group.d_tasks, plan.tasks, backend->stream);
        if (status == 0)
            status = upload(group.d_task_row_maps, plan.task_row_maps, backend->stream);
        if (status == 0)
            status = upload(group.d_node_offsets, node_offsets, backend->stream);
        if (status == 0)
            status = upload(group.d_node_rows, node_rows, backend->stream);
        if (status == 0)
            status = upload(group.d_node_widths, node_widths, backend->stream);
        if (status == 0)
            status = upload(group.d_node_task_offsets, plan.task_offsets, backend->stream);
        if (status == 0)
            status = upload(group.d_node_row_offsets, node_row_offsets, backend->stream);
        if (status == 0)
            status = upload(group.d_node_row_indices, node_row_indices, backend->stream);
        if (status == 0)
            status = upload(group.d_level_nodes, plan.level_nodes, backend->stream);
        if (status == 0)
            status = upload(group.d_top_pointers, top_pointers, backend->stream);
        if (status == 0)
            status = upload(group.d_below_pointers, below_pointers, backend->stream);
        if (status == 0)
            status = upload(group.d_rhs_pointers, rhs_pointers, backend->stream);
        if (status == 0)
            status = upload(group.d_scale_entries, schedule.scale_entries, backend->stream);
        if (status == 0)
            status = upload(group.d_value_entries, schedule.value_entries, backend->stream);
        if (status == 0)
            status = upload(group.d_front_entries, schedule.front_entries, backend->stream);
        if (status == 0)
            status = upload(group.d_front_offsets, schedule.front_offsets, backend->stream);
        if (status == 0)
            status = upload(group.d_front_targets, schedule.front_targets, backend->stream);
        if (status == 0)
            status = upload(group.d_rhs_entries, schedule.rhs_entries, backend->stream);
        if (status == 0)
            status = upload(group.d_front_solution_entries, schedule.front_solution_entries, backend->stream);
        if (status == 0)
            status = upload(group.d_interior_solution_entries, schedule.interior_solution_entries, backend->stream);
        if (status != 0)
        {
            return false;
        }
    }

    std::vector<DeviceSolveGroup> solve_groups;
    solve_groups.reserve(backend->groups.size());
    for (const DeviceGroup &group : backend->groups)
    {
        solve_groups.push_back({group.d_rhs_entries,
                                group.d_front_solution_entries,
                                group.d_interior_solution_entries,
                                group.d_scales,
                                group.d_vectors});
    }
    int solve_status = allocate(reinterpret_cast<void **>(&backend->d_solve_groups),
                                solve_groups.size() * sizeof(*backend->d_solve_groups));
    if (solve_status == 0)
        solve_status = allocate(reinterpret_cast<void **>(&backend->d_solve_tasks),
                                solve_tasks.size() * sizeof(*backend->d_solve_tasks));
    if (solve_status == 0)
        solve_status = allocate(reinterpret_cast<void **>(&backend->d_solve_condensed_entries),
                                solve_condensed_entries.size() * sizeof(*backend->d_solve_condensed_entries));
    if (solve_status == 0)
        solve_status = allocate(reinterpret_cast<void **>(&backend->d_solve_condensed_offsets),
                                solve_condensed_offsets.size() * sizeof(*backend->d_solve_condensed_offsets));
    if (solve_status == 0)
        solve_status = allocate(reinterpret_cast<void **>(&backend->d_solve_condensed_targets),
                                solve_condensed_targets.size() * sizeof(*backend->d_solve_condensed_targets));
    if (solve_status == 0)
        solve_status = upload(backend->d_solve_groups, solve_groups, backend->stream);
    if (solve_status == 0)
        solve_status = upload(backend->d_solve_tasks, solve_tasks, backend->stream);
    if (solve_status == 0)
        solve_status = upload(backend->d_solve_condensed_entries, solve_condensed_entries, backend->stream);
    if (solve_status == 0)
        solve_status = upload(backend->d_solve_condensed_offsets, solve_condensed_offsets, backend->stream);
    if (solve_status == 0)
        solve_status = upload(backend->d_solve_condensed_targets, solve_condensed_targets, backend->stream);
    if (solve_status != 0)
    {
        return false;
    }
    if (allocate(reinterpret_cast<void **>(&backend->d_invalid), sizeof(int)) != GPU_COMPONENT_SUPERNODAL_OK ||
        cudaHostAlloc(&backend->h_solve_invalid, sizeof(int), cudaHostAllocPortable) != cudaSuccess)
    {
        return false;
    }
    int reduced_status = allocate(reinterpret_cast<void **>(&backend->d_reduced_entries),
                                  reduced_entries.size() * sizeof(*backend->d_reduced_entries));
    if (reduced_status == 0)
        reduced_status = upload(backend->d_reduced_entries, reduced_entries, backend->stream);
    if (reduced_status == 0)
        reduced_status = allocate(reinterpret_cast<void **>(&backend->d_retained_entries),
                                  retained_entries.size() * sizeof(*backend->d_retained_entries));
    if (reduced_status == 0)
        reduced_status = upload(backend->d_retained_entries, retained_entries, backend->stream);
    if (reduced_status == 0)
        reduced_status = allocate(reinterpret_cast<void **>(&backend->d_full_solution),
                                  static_cast<std::size_t>(full_solution_count) * sizeof(*backend->d_full_solution));
    if (reduced_status != 0)
    {
        return false;
    }
    const cudaError_t sync_status = cudaStreamSynchronize(backend->stream);
    if (sync_status != cudaSuccess)
    {
        std::fprintf(stderr, "[stage] error: setup synchronization failed: %s\n", cudaGetErrorString(sync_status));
        return false;
    }
    return true;
}

} // namespace

gpu_component_supernodal_t *gpu_component_supernodal_create(const gpu_component_supernodal_create_input &input)
{
    gpu_context_guard_t context_guard;
    auto *backend = new (std::nothrow) gpu_component_supernodal_t;
    if (!backend)
        return nullptr;
    try
    {
        if (setup(backend, input))
            return backend;
    }
    catch (const std::bad_alloc &)
    {
        std::fprintf(stderr, "[stage] error: host allocation failed during supernodal setup\n");
    }
    catch (...)
    {
        std::fprintf(stderr, "[stage] error: unexpected supernodal setup failure\n");
    }
    gpu_component_supernodal_free(backend);
    return nullptr;
}

int gpu_component_supernodal_get_stats(const gpu_component_supernodal_t *backend,
                                       gpu_component_supernodal_stats_t *stats)
{
    if (!backend || !stats)
        return GPU_COMPONENT_SUPERNODAL_INVALID;
    *stats = backend->stats;
    return GPU_COMPONENT_SUPERNODAL_OK;
}

namespace
{

/* The panels before elimination: the equilibrated values of each component. */
int launch_pack(gpu_component_supernodal_t *backend, const double *d_source_values)
{
    cudaError_t status = cudaMemsetAsync(backend->d_invalid, 0, sizeof(int), backend->stream);
    constexpr int threads = 256;
    for (DeviceGroup &group : backend->groups)
    {
        const std::size_t panel_values = group.panel_entries * static_cast<std::size_t>(group.batches);
        if (status == cudaSuccess)
            status = cudaMemsetAsync(group.d_initial, 0, panel_values * sizeof(double), backend->stream);
        if (status != cudaSuccess)
            break;
        k_pack_scales<<<1 + (group.scale_entries - 1) / threads, threads, 0, backend->stream>>>(
            d_source_values, group.d_scale_entries, group.scale_entries, group.d_scales, backend->d_invalid);
        status = cudaGetLastError();
        if (status == cudaSuccess && group.value_entries > 0)
        {
            k_pack_values<<<1 + (group.value_entries - 1) / threads, threads, 0, backend->stream>>>(
                d_source_values,
                group.d_value_entries,
                group.value_entries,
                group.d_scales,
                group.d_initial,
                backend->d_invalid);
            status = cudaGetLastError();
        }
        if (status != cudaSuccess)
            break;
    }
    if (status == cudaSuccess)
        return GPU_COMPONENT_SUPERNODAL_OK;
    std::fprintf(stderr, "[stage] error: numeric pack launch failed: %s\n", cudaGetErrorString(status));
    return GPU_COMPONENT_SUPERNODAL_VENDOR;
}

int launch_factor(gpu_component_supernodal_t *backend)
{
    int status = ensure_factor_streams(backend);
    if (status == GPU_COMPONENT_SUPERNODAL_OK)
        status =
            build_graph(backend,
                        &backend->factor_graph,
                        [&](DeviceGroup *group, cudaGraph_t all) { return capture_factor_graph(group, backend, all); });
    if (status != GPU_COMPONENT_SUPERNODAL_OK)
        return status;
    const cudaError_t cuda_status = cudaGraphLaunch(backend->factor_graph, backend->stream);
    if (cuda_status == cudaSuccess)
        return GPU_COMPONENT_SUPERNODAL_OK;
    std::fprintf(stderr, "[stage] error: factor graph launch failed: %s\n", cudaGetErrorString(cuda_status));
    return GPU_COMPONENT_SUPERNODAL_VENDOR;
}

/* The reduced values: the entries of H between retained rows, and the fronts of the components. */
int launch_assemble_reduced(gpu_component_supernodal_t *backend,
                            const double *d_source_values,
                            double *d_reduced_values)
{
    cudaError_t status = cudaMemsetAsync(
        d_reduced_values, 0, static_cast<std::size_t>(backend->reduced_count) * sizeof(double), backend->stream);
    constexpr int threads = 256;
    if (status == cudaSuccess)
    {
        k_gather_reduced_values<<<1 + (backend->reduced_entries - 1) / threads, threads, 0, backend->stream>>>(
            d_source_values,
            backend->d_reduced_entries,
            backend->reduced_entries,
            d_reduced_values,
            backend->d_invalid);
        status = cudaGetLastError();
    }
    for (const DeviceGroup &group : backend->groups)
    {
        if (status != cudaSuccess)
            break;
        if (group.front_targets == 0)
            continue;
        k_accumulate_component_fronts<<<1 + (group.front_targets - 1) / threads, threads, 0, backend->stream>>>(
            group.d_work,
            group.d_front_entries,
            group.d_front_offsets,
            group.d_front_targets,
            group.front_targets,
            d_reduced_values,
            backend->d_invalid);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess)
        return GPU_COMPONENT_SUPERNODAL_OK;
    std::fprintf(stderr, "[stage] error: reduced assembly launch failed: %s\n", cudaGetErrorString(status));
    return GPU_COMPONENT_SUPERNODAL_VENDOR;
}

} // namespace

int gpu_component_supernodal_factor(gpu_component_supernodal_t *backend,
                                    const double *d_source_values,
                                    double *d_reduced_values)
{
    gpu_context_guard_t context_guard;
    if (!backend || !d_source_values || !d_reduced_values || backend->solve_status_pending)
        return GPU_COMPONENT_SUPERNODAL_INVALID;
    backend->factored = 0;
    backend->condensed = 0;
    int status = launch_pack(backend, d_source_values);
    if (status == GPU_COMPONENT_SUPERNODAL_OK)
        status = launch_factor(backend);
    if (status == GPU_COMPONENT_SUPERNODAL_OK)
        status = launch_assemble_reduced(backend, d_source_values, d_reduced_values);
    if (status != GPU_COMPONENT_SUPERNODAL_OK)
        return status;

    int invalid = 1;
    cudaError_t cuda_status =
        cudaMemcpyAsync(&invalid, backend->d_invalid, sizeof(int), cudaMemcpyDeviceToHost, backend->stream);
    if (cuda_status == cudaSuccess)
        cuda_status = cudaStreamSynchronize(backend->stream);
    if (cuda_status != cudaSuccess)
    {
        std::fprintf(stderr, "[stage] error: component factorization failed: %s\n", cudaGetErrorString(cuda_status));
        return GPU_COMPONENT_SUPERNODAL_VENDOR;
    }
    if (invalid != 0)
    {
        std::fprintf(stderr, "[stage] error: factorization rejected a non-finite input, local factor or output\n");
        return GPU_COMPONENT_SUPERNODAL_NUMERIC;
    }
    backend->factored = 1;
    return GPU_COMPONENT_SUPERNODAL_OK;
}

int gpu_component_supernodal_forward(gpu_component_supernodal_t *backend,
                                     const double *d_full_rhs,
                                     int active_rhs,
                                     double *d_reduced_rhs)
{
    gpu_context_guard_t context_guard;
    if (!backend || !backend->factored || !d_full_rhs || !d_reduced_rhs || backend->solve_status_pending ||
        active_rhs <= 0 || active_rhs > backend->nrhs)
        return GPU_COMPONENT_SUPERNODAL_INVALID;
    backend->condensed = 0;
    cudaGraphExec_t &graph = backend->forward_graphs[active_rhs - 1];
    const int status = build_graph(backend,
                                   &graph,
                                   [&](DeviceGroup *group, cudaGraph_t all)
                                   { return capture_forward_graph(group, backend, active_rhs, all); });
    if (status != GPU_COMPONENT_SUPERNODAL_OK)
        return status;

    cudaError_t cuda_status = cudaMemsetAsync(backend->d_invalid, 0, sizeof(int), backend->stream);
    constexpr int threads = 256;
    const int clear_tasks = backend->solve_task_counts[kSolveClearVectors];
    const int pack_tasks = backend->solve_task_counts[kSolvePackRhs];
    if (cuda_status == cudaSuccess && clear_tasks > 0)
    {
        k_clear_group_vectors<<<clear_tasks, threads, 0, backend->stream>>>(
            backend->d_solve_groups, backend->d_solve_tasks + backend->solve_task_offsets[kSolveClearVectors]);
        cuda_status = cudaGetLastError();
    }
    if (cuda_status == cudaSuccess && pack_tasks > 0)
    {
        k_pack_group_rhs<<<pack_tasks, threads, 0, backend->stream>>>(d_full_rhs,
                                                                      backend->d_solve_groups,
                                                                      backend->d_solve_tasks +
                                                                          backend->solve_task_offsets[kSolvePackRhs],
                                                                      active_rhs,
                                                                      backend->d_invalid);
        cuda_status = cudaGetLastError();
    }
    if (cuda_status == cudaSuccess)
        cuda_status = cudaGraphLaunch(graph, backend->stream);
    if (cuda_status == cudaSuccess)
        cuda_status = cudaMemsetAsync(d_reduced_rhs,
                                      0,
                                      static_cast<std::size_t>(active_rhs) * backend->reduced_n * sizeof(double),
                                      backend->stream);
    if (cuda_status == cudaSuccess)
    {
        k_gather_reduced_rhs<<<1 + (backend->retained_entries - 1) / threads, threads, 0, backend->stream>>>(
            d_full_rhs,
            backend->d_retained_entries,
            backend->retained_entries,
            active_rhs,
            backend->reduced_n,
            d_reduced_rhs,
            backend->d_invalid);
        cuda_status = cudaGetLastError();
    }
    if (cuda_status == cudaSuccess && backend->solve_condensed_targets > 0)
    {
        k_accumulate_group_condensed_rhs<<<1 + (backend->solve_condensed_targets - 1) / threads,
                                           threads,
                                           0,
                                           backend->stream>>>(backend->d_solve_groups,
                                                              backend->d_solve_condensed_entries,
                                                              backend->d_solve_condensed_offsets,
                                                              backend->d_solve_condensed_targets,
                                                              backend->solve_condensed_targets,
                                                              active_rhs,
                                                              backend->reduced_n,
                                                              d_reduced_rhs,
                                                              backend->d_invalid);
        cuda_status = cudaGetLastError();
    }
    if (cuda_status != cudaSuccess)
    {
        std::fprintf(stderr, "[stage] error: forward launch failed: %s\n", cudaGetErrorString(cuda_status));
        return GPU_COMPONENT_SUPERNODAL_VENDOR;
    }
    backend->condensed = 1;
    return GPU_COMPONENT_SUPERNODAL_OK;
}

int gpu_component_supernodal_backward(gpu_component_supernodal_t *backend,
                                      const double *d_reduced_solution,
                                      int active_rhs,
                                      double *const *d_solutions)
{
    gpu_context_guard_t context_guard;
    if (!backend || !backend->factored || !backend->condensed || !d_reduced_solution || backend->solve_status_pending ||
        active_rhs <= 0 || active_rhs > backend->nrhs || !d_solutions)
        return GPU_COMPONENT_SUPERNODAL_INVALID;
    for (int column = 0; column < active_rhs; ++column)
        for (int other = 0; other <= column; ++other)
            if (!d_solutions[column] || (other < column && d_solutions[other] == d_solutions[column]))
                return GPU_COMPONENT_SUPERNODAL_INVALID;
    cudaGraphExec_t &graph = backend->backward_graphs[active_rhs - 1];
    const int status = build_graph(backend,
                                   &graph,
                                   [&](DeviceGroup *group, cudaGraph_t all)
                                   { return capture_backward_graph(group, backend, active_rhs, all); });
    if (status != GPU_COMPONENT_SUPERNODAL_OK)
        return status;

    cudaError_t cuda_status = cudaSuccess;
    constexpr int threads = 256;
    const int front_tasks = backend->solve_task_counts[kSolvePackFront];
    if (front_tasks > 0)
    {
        k_pack_group_front_solution<<<front_tasks, threads, 0, backend->stream>>>(
            d_reduced_solution,
            backend->d_solve_groups,
            backend->d_solve_tasks + backend->solve_task_offsets[kSolvePackFront],
            active_rhs,
            backend->d_invalid);
        cuda_status = cudaGetLastError();
    }
    if (cuda_status == cudaSuccess)
        cuda_status = cudaGraphLaunch(graph, backend->stream);
    /* The setup has checked that the retained and the interior rows write each entry of a column once. */
    if (cuda_status == cudaSuccess)
    {
        k_scatter_retained_solution<<<1 + (backend->retained_entries - 1) / threads, threads, 0, backend->stream>>>(
            d_reduced_solution,
            backend->d_retained_entries,
            backend->retained_entries,
            active_rhs,
            backend->reduced_n,
            backend->d_full_solution,
            backend->d_invalid);
        cuda_status = cudaGetLastError();
    }
    const int interior_tasks = backend->solve_task_counts[kSolveScatterInterior];
    if (cuda_status == cudaSuccess && interior_tasks > 0)
    {
        k_scatter_group_interior_solution<<<interior_tasks, threads, 0, backend->stream>>>(
            backend->d_solve_groups,
            backend->d_solve_tasks + backend->solve_task_offsets[kSolveScatterInterior],
            active_rhs,
            backend->d_full_solution,
            backend->d_invalid);
        cuda_status = cudaGetLastError();
    }
    for (int column = 0; cuda_status == cudaSuccess && column < active_rhs; ++column)
        cuda_status = cudaMemcpyAsync(d_solutions[column],
                                      backend->d_full_solution + static_cast<std::size_t>(column) * backend->n,
                                      static_cast<std::size_t>(backend->n) * sizeof(double),
                                      cudaMemcpyDeviceToDevice,
                                      backend->stream);
    *backend->h_solve_invalid = -1;
    if (cuda_status == cudaSuccess)
        cuda_status = cudaMemcpyAsync(
            backend->h_solve_invalid, backend->d_invalid, sizeof(int), cudaMemcpyDeviceToHost, backend->stream);
    if (cuda_status != cudaSuccess)
    {
        std::fprintf(stderr, "[stage] error: backward launch failed: %s\n", cudaGetErrorString(cuda_status));
        (void)cudaStreamSynchronize(backend->stream);
        return GPU_COMPONENT_SUPERNODAL_VENDOR;
    }
    backend->solve_status_pending = 1;
    return GPU_COMPONENT_SUPERNODAL_OK;
}

int gpu_component_supernodal_consume_solve_status(gpu_component_supernodal_t *backend)
{
    gpu_context_guard_t context_guard;
    if (!backend)
        return GPU_COMPONENT_SUPERNODAL_INVALID;
    if (!backend->solve_status_pending)
        return GPU_COMPONENT_SUPERNODAL_OK;
    backend->solve_status_pending = 0;
    const int invalid = *backend->h_solve_invalid;
    if (invalid == 0)
        return GPU_COMPONENT_SUPERNODAL_OK;
    backend->condensed = 0;
    if (invalid < 0)
    {
        std::fprintf(stderr, "[stage] error: solve status read before the stream was synchronized\n");
        return GPU_COMPONENT_SUPERNODAL_VENDOR;
    }
    std::fprintf(stderr, "[stage] error: component solve rejected a non-finite value\n");
    return GPU_COMPONENT_SUPERNODAL_NUMERIC;
}

void gpu_component_supernodal_free(gpu_component_supernodal_t *backend)
{
    if (!backend)
        return;
    gpu_context_guard_t context_guard;
    if (backend->stream)
        (void)cudaStreamSynchronize(backend->stream);
    if (backend->factor_graph)
        (void)cudaGraphExecDestroy(backend->factor_graph);
    for (const auto &graphs : {backend->forward_graphs, backend->backward_graphs})
        for (cudaGraphExec_t graph : graphs)
            if (graph)
                (void)cudaGraphExecDestroy(graph);
    for (DeviceGroup &group : backend->groups)
        free_group(&group);
    for (cublasHandle_t handle : backend->factor_blas)
        (void)cublasDestroy(handle);
    cudaFree(backend->d_factor_blas_workspace);
    for (cusolverDnHandle_t handle : backend->factor_solver)
        (void)cusolverDnDestroy(handle);
    for (cudaStream_t stream : backend->factor_streams)
        (void)cudaStreamDestroy(stream);
    cudaFree(backend->d_solve_groups);
    cudaFree(backend->d_solve_tasks);
    cudaFree(backend->d_solve_condensed_entries);
    cudaFree(backend->d_solve_condensed_offsets);
    cudaFree(backend->d_solve_condensed_targets);
    cudaFree(backend->d_reduced_entries);
    cudaFree(backend->d_retained_entries);
    cudaFree(backend->d_full_solution);
    cudaFree(backend->d_invalid);
    if (backend->h_solve_invalid)
        (void)cudaFreeHost(backend->h_solve_invalid);
    delete backend;
}
