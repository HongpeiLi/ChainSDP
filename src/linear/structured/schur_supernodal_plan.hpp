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

#include <cstddef>
#include <string>
#include <vector>

namespace chainsdp
{

/* Implementation-owned symbolic plan for a left-looking supernodal LL'.
 * CHOLMOD is used only while constructing this plan; numeric CUDA code sees
 * these plain arrays and has no SuiteSparse object lifetime dependency. */
struct SchurSupernodalPanel
{
    int first_column = 0;
    int width = 0;
    int value_offset = 0;
    std::vector<int> rows;
};

struct SchurSupernodalUpdate
{
    int source = -1;
    int target = -1;
    int map_offset = 0;
};

struct SchurSupernodalPlan
{
    int n = 0;
    int interior_n = 0;
    int front_n = 0;
    int front_node = -1;
    std::vector<int> permutation;
    std::vector<int> inverse_permutation;
    std::vector<int> column_node;
    std::vector<SchurSupernodalPanel> nodes;
    std::vector<int> entry_scatter;
    std::vector<int> task_offsets;
    std::vector<SchurSupernodalUpdate> tasks;
    std::vector<int> task_row_maps;
    /* Longest-path level in the numeric update DAG. Every task source is in a
     * strictly earlier level than its target. level_offsets/level_nodes form a
     * stable level-major permutation of all nodes for parallel schedulers. */
    std::vector<int> node_levels;
    std::vector<int> level_offsets;
    std::vector<int> level_nodes;
    std::size_t panel_entries = 0;
};

/* Sorted upper-triangular CSC. The retained front is the final
 * `n-interior_n` columns and must contain a structurally dense upper triangle.
 * Numeric values are deliberately absent. */
struct SchurSupernodalPatternView
{
    int n = 0;
    int nnz = 0;
    int interior_n = 0;
    const int *column_ptr = nullptr;
    const int *row_ind = nullptr;
};

enum class SchurSupernodalPlanStatus
{
    kOk = 0,
    kInvalidArgument,
    kInvalidCsc,
    kOrderingFailure,
    kSymbolicFailure,
    kFrontContract,
    kOverflow,
    kOutOfMemory,
};

struct SchurSupernodalPlanError
{
    SchurSupernodalPlanStatus status = SchurSupernodalPlanStatus::kOk;
    std::string message;
    int column = -1;
    int row = -1;
    int node = -1;
};

const char *schur_supernodal_plan_status_string(SchurSupernodalPlanStatus status);

SchurSupernodalPlanStatus build_schur_supernodal_plan(const SchurSupernodalPatternView &pattern,
                                                      SchurSupernodalPlan *output,
                                                      SchurSupernodalPlanError *error = nullptr) noexcept;

} /* namespace chainsdp */
