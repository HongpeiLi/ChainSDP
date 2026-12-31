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

#include "schur_supernodal_plan.hpp"

#define CHAINSDP_TEST_NAME "supernodal-plan contract"
#include "test_require.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace
{

void test_valid_plan()
{
    // Four interior columns followed by a structurally dense two-column front.
    // Storage is sorted upper CSC.
    const std::vector<int> columns{0, 1, 3, 6, 9, 13, 19};
    const std::vector<int> rows{
        0, // column 0
        0,
        1, // column 1
        0,
        1,
        2, // column 2
        1,
        2,
        3, // column 3
        0,
        2,
        3,
        4, // front column 4
        0,
        1,
        2,
        3,
        4,
        5 // front column 5
    };
    const chainsdp::SchurSupernodalPatternView pattern{
        6, static_cast<int>(rows.size()), 4, columns.data(), rows.data()};
    chainsdp::SchurSupernodalPlan plan;
    chainsdp::SchurSupernodalPlanError error;
    const auto status = chainsdp::build_schur_supernodal_plan(pattern, &plan, &error);
    if (status != chainsdp::SchurSupernodalPlanStatus::kOk)
        std::fprintf(stderr,
                     "unexpected plan error: %s (%s)\n",
                     chainsdp::schur_supernodal_plan_status_string(status),
                     error.message.c_str());
    require(status == chainsdp::SchurSupernodalPlanStatus::kOk, "valid pattern was rejected");
    require(plan.n == 6 && plan.interior_n == 4 && plan.front_n == 2, "plan dimensions are wrong");
    require(plan.permutation.size() == 6 && plan.permutation[4] == 4 && plan.permutation[5] == 5,
            "retained front moved out of the permutation tail");
    require(plan.front_node >= 0 && plan.front_node + 1 == static_cast<int>(plan.nodes.size()),
            "front is not the final node");
    const auto &front = plan.nodes[plan.front_node];
    require(front.first_column == 4 && front.width == 2 && front.rows == std::vector<int>({4, 5}),
            "front is not one final dense panel");
    require(plan.entry_scatter.size() == rows.size(), "entry scatter size is wrong");
    for (int destination : plan.entry_scatter)
        require(destination >= 0 && static_cast<std::size_t>(destination) < plan.panel_entries,
                "entry scatter target is invalid");
    require(plan.task_offsets.size() == plan.nodes.size() + 1 && plan.task_offsets.front() == 0 &&
                plan.task_offsets.back() == static_cast<int>(plan.tasks.size()),
            "update task offsets are invalid");
    for (const auto &task : plan.tasks)
    {
        require(task.source >= 0 && task.source < task.target && task.target < static_cast<int>(plan.nodes.size()),
                "update dependency is not topological");
        require(task.map_offset >= 0 && static_cast<std::size_t>(task.map_offset) < plan.task_row_maps.size(),
                "update row map is invalid");
    }
    require(plan.node_levels.size() == plan.nodes.size() && !plan.level_offsets.empty() &&
                plan.level_offsets.front() == 0 && plan.level_offsets.back() == static_cast<int>(plan.nodes.size()) &&
                plan.level_nodes.size() == plan.nodes.size(),
            "parallel level schedule has invalid dimensions");
    std::vector<unsigned char> level_seen(plan.nodes.size(), 0);
    for (int level = 0; level + 1 < static_cast<int>(plan.level_offsets.size()); ++level)
    {
        for (int p = plan.level_offsets[level]; p < plan.level_offsets[level + 1]; ++p)
        {
            const int node = plan.level_nodes[p];
            require(node >= 0 && node < static_cast<int>(plan.nodes.size()) && !level_seen[node]++ &&
                        plan.node_levels[node] == level,
                    "parallel level schedule is not a stable permutation");
        }
    }
    for (const auto &task : plan.tasks)
        require(plan.node_levels[task.source] < plan.node_levels[task.target],
                "update dependency does not cross a level boundary");
}

void test_failure_contracts()
{
    std::vector<int> columns{0, 1, 3, 6, 9, 13, 19};
    std::vector<int> rows{0, 0, 1, 0, 1, 2, 1, 2, 3, 0, 2, 3, 4, 0, 1, 2, 3, 4, 5};
    chainsdp::SchurSupernodalPlan plan;
    chainsdp::SchurSupernodalPlanError error;

    rows.erase(rows.begin() + 17); // remove front (4,5), leaving its diagonal
    for (std::size_t k = 6; k < columns.size(); ++k)
        --columns[k];
    chainsdp::SchurSupernodalPatternView pattern{6, static_cast<int>(rows.size()), 4, columns.data(), rows.data()};
    auto status = chainsdp::build_schur_supernodal_plan(pattern, &plan, &error);
    require(status == chainsdp::SchurSupernodalPlanStatus::kFrontContract, "non-dense retained front was accepted");

    rows = {0, 0, 1, 0, 1, 2, 1, 2, 3, 0, 2, 3, 4, 0, 1, 2, 3, 4, 5};
    columns = {0, 1, 3, 6, 9, 13, 19};
    rows[2] = 0; // duplicate row in column 1
    pattern = {6, static_cast<int>(rows.size()), 4, columns.data(), rows.data()};
    status = chainsdp::build_schur_supernodal_plan(pattern, &plan, &error);
    require(status == chainsdp::SchurSupernodalPlanStatus::kInvalidCsc, "malformed CSC was accepted");

    status = chainsdp::build_schur_supernodal_plan(pattern, nullptr, &error);
    require(status == chainsdp::SchurSupernodalPlanStatus::kInvalidArgument, "null output was accepted");
}

void test_sparse_dependencies_against_exhaustive_oracle()
{
    // Independent exhaustive discovery checks both missing dependencies and
    // the exact update/map order consumed by compensated numerical kernels.
    for (int interior : {37, 128, 257})
    {
        for (int front : {1, 3, 9})
        {
            const int n = interior + front;
            std::vector<int> columns{0}, rows;
            for (int col = 0; col < n; ++col)
            {
                for (int row = 0; row <= col; ++row)
                {
                    bool present = row == col;
                    if (col < interior)
                        present = present || col - row <= 2 || (col - row < 19 && (row * 17 + col * 11) % 23 == 0);
                    else
                        present = present || row >= interior || (row + 3 * col) % 7 == 0;
                    if (present)
                        rows.push_back(row);
                }
                columns.push_back(static_cast<int>(rows.size()));
            }
            chainsdp::SchurSupernodalPlan plan;
            chainsdp::SchurSupernodalPlanError error;
            const chainsdp::SchurSupernodalPatternView pattern{
                n, static_cast<int>(rows.size()), interior, columns.data(), rows.data()};
            require(chainsdp::build_schur_supernodal_plan(pattern, &plan, &error) ==
                        chainsdp::SchurSupernodalPlanStatus::kOk,
                    "oracle fixture rejected");
            std::size_t task_index = 0, map_index = 0;
            for (int target = 0; target < static_cast<int>(plan.nodes.size()); ++target)
            {
                require(plan.task_offsets[target] == static_cast<int>(task_index),
                        "target task offset differs from exhaustive oracle");
                const auto &dst = plan.nodes[target];
                for (int source = 0; source < target; ++source)
                {
                    const auto &src = plan.nodes[source];
                    bool reaches_pivot = false;
                    for (int col = 0; col < dst.width; ++col)
                        reaches_pivot |= std::binary_search(src.rows.begin(), src.rows.end(), dst.first_column + col);
                    if (!reaches_pivot)
                        continue;
                    require(task_index < plan.tasks.size(), "missing update edge");
                    const auto &task = plan.tasks[task_index++];
                    require(task.source == source && task.target == target &&
                                task.map_offset == static_cast<int>(map_index),
                            "update ordering differs from exhaustive oracle");
                    for (int row : dst.rows)
                    {
                        const auto found = std::find(src.rows.begin(), src.rows.end(), row);
                        const int expected = found == src.rows.end() ? -1 : static_cast<int>(found - src.rows.begin());
                        require(map_index < plan.task_row_maps.size() && plan.task_row_maps[map_index++] == expected,
                                "update row map differs from exhaustive oracle");
                    }
                }
            }
            require(task_index == plan.tasks.size() && map_index == plan.task_row_maps.size(),
                    "spurious symbolic update or map entry");
        }
    }
}

} // namespace

int main()
{
    test_valid_plan();
    test_failure_contracts();
    test_sparse_dependencies_against_exhaustive_oracle();
    std::printf("schur supernodal symbolic plan contract: PASS\n");
    return EXIT_SUCCESS;
}
