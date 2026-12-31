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

/* The host setup of the stage solver on shuffled chains: separators, layouts, supernodal plans and schedules, each
 * checked for what it must hold, whatever thread built it; and the threads themselves. */

#include "schur_component_groups.hpp"
#include "schur_panel_batch_schedule.hpp"
#include "schur_stage_separator.hpp"

#define CHAINSDP_TEST_NAME "parallel setup contract"
#include "test_require.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

namespace
{
bool is_empty(const chainsdp::SchurStageSeparator &separator)
{
    return separator.rows.empty() && separator.mask.empty() && separator.stage_sizes.empty() &&
        separator.reduced_stages == 0 && separator.maximum_fill_stage_gap == 0;
}

/* The plan as a left-looking factorization of the pattern: the panels cover the columns, every entry has its place, a
 * panel takes an update from every earlier one that reaches its columns and from no other, each update names the rows
 * of the source, none of which falls outside the target, and sources come in earlier levels. */
void require_plan(const chainsdp::SchurSupernodalPatternView &view, const chainsdp::SchurSupernodalPlan &plan)
{
    require(plan.n == view.n && plan.interior_n == view.interior_n &&
                plan.front_node + 1 == static_cast<int>(plan.nodes.size()),
            "plan dimensions");
    for (int column = 0; column < view.n; ++column)
        require(plan.permutation[plan.inverse_permutation[column]] == column &&
                    (column < view.interior_n || plan.permutation[column] == column),
                "the order is a permutation that leaves the front last");
    std::vector<int> owner;
    std::size_t entries = 0;
    for (std::size_t k = 0; k < plan.nodes.size(); ++k)
    {
        const chainsdp::SchurSupernodalPanel &node = plan.nodes[k];
        require(node.first_column == static_cast<int>(owner.size()) && node.width > 0 &&
                    node.value_offset == static_cast<int>(entries) &&
                    std::is_sorted(node.rows.begin(), node.rows.end()),
                "panels follow each other");
        for (int column = 0; column < node.width; ++column)
            require(node.rows[column] == node.first_column + column, "a panel starts with its own columns");
        owner.insert(owner.end(), static_cast<std::size_t>(node.width), static_cast<int>(k));
        entries += node.rows.size() * static_cast<std::size_t>(node.width);
    }
    require(static_cast<int>(owner.size()) == view.n && entries == plan.panel_entries, "the panels cover the matrix");
    auto position = [](const std::vector<int> &rows, int row)
    {
        const auto found = std::lower_bound(rows.begin(), rows.end(), row);
        return found != rows.end() && *found == row ? static_cast<int>(found - rows.begin()) : -1;
    };
    for (int column = 0; column < view.n; ++column)
    {
        for (int p = view.column_ptr[column]; p < view.column_ptr[column + 1]; ++p)
        {
            const int a = plan.inverse_permutation[column], b = plan.inverse_permutation[view.row_ind[p]];
            const chainsdp::SchurSupernodalPanel &node = plan.nodes[owner[std::min(a, b)]];
            const int row = position(node.rows, std::max(a, b));
            require(row >= 0 &&
                        plan.entry_scatter[p] ==
                            node.value_offset +
                                (std::min(a, b) - node.first_column) * static_cast<int>(node.rows.size()) + row,
                    "an entry has another place");
        }
    }
    int task = 0;
    for (int target = 0; target < static_cast<int>(plan.nodes.size()); ++target)
    {
        const chainsdp::SchurSupernodalPanel &to = plan.nodes[target];
        require(plan.task_offsets[target] == task, "tasks are grouped by target");
        for (int source = 0; source < target; ++source)
        {
            const std::vector<int> &from = plan.nodes[source].rows;
            const auto first = std::lower_bound(from.begin(), from.end(), to.first_column);
            if (first == from.end() || *first >= to.first_column + to.width)
                continue;
            require(task < plan.task_offsets[target + 1] && plan.tasks[task].source == source &&
                        plan.tasks[task].target == target,
                    "an update is missing or out of order");
            for (auto row = first; row != from.end(); ++row)
                require(position(to.rows, *row) >= 0, "an update falls outside its target");
            for (std::size_t row = 0; row < to.rows.size(); ++row)
                require(plan.task_row_maps[plan.tasks[task].map_offset + row] == position(from, to.rows[row]),
                        "a row map is wrong");
            ++task;
        }
        require(plan.task_offsets[target + 1] == task, "an update without effect");
    }
    require(
        chainsdp::valid_panel_level_schedule(
            static_cast<int>(plan.nodes.size()), plan.node_levels, plan.level_offsets, plan.level_nodes, plan.tasks),
        "levels do not respect the updates");
}

struct Fixture
{
    int stages = 9;
    std::vector<int> stage, rows, columns;
    // Nine connected stages, each with a mandatory path between its two ports.
    // Extra same-stage edges vary local fill; shuffled labels test interleaving.
    explicit Fixture(unsigned seed)
    {
        constexpr int width = 6;
        const int n = stages * width + 1;
        std::mt19937 rng(seed);
        std::vector<int> permutation(n);
        std::iota(permutation.begin(), permutation.end(), 0);
        if (seed != 0)
            std::shuffle(permutation.begin(), permutation.end(), rng);
        stage.assign(n, -1);
        std::vector<std::set<int>> upper(n);
        auto edge = [&](int x, int y)
        {
            x = permutation[x];
            y = permutation[y];
            upper[std::min(x, y)].insert(std::max(x, y));
        };
        for (int i = 0; i < n; ++i)
            upper[i].insert(i);
        for (int s = 0; s < stages; ++s)
        {
            for (int i = 0; i < width; ++i)
            {
                stage[permutation[s * width + i]] = s;
                if (i + 1 < width)
                    edge(s * width + i, s * width + i + 1);
                for (int j = i + 2; j < width; ++j)
                {
                    if (rng() % 4 == 0)
                        edge(s * width + i, s * width + j);
                }
            }
            edge(s * width + 2, n - 1); // global border, never a core bridge
            if (s + 1 < stages)
                edge(s * width + width - 1, (s + 1) * width);
        }
        rows.push_back(0);
        for (const auto &row : upper)
        {
            columns.insert(columns.end(), row.begin(), row.end());
            rows.push_back(static_cast<int>(columns.size()));
        }
    }
};

void test_fixture(unsigned seed)
{
    const Fixture f(seed);
    const int n = static_cast<int>(f.stage.size());
    const int nnz = static_cast<int>(f.columns.size());
    chainsdp::SchurEdgePorts ports;
    require(
        chainsdp::select_schur_edge_ports(n, f.stages, f.stage.data(), nnz, f.rows.data(), f.columns.data(), &ports) ==
            chainsdp::SchurEdgePortStatus::kOk,
        "fixture ports rejected");
    chainsdp::SchurStageSeparator minimum, carry;
    chainsdp::SchurStageSeparatorStatus carry_status;
    require(chainsdp::select_stage_separators(n,
                                              f.stages,
                                              f.stage.data(),
                                              nnz,
                                              f.rows.data(),
                                              f.columns.data(),
                                              ports,
                                              &minimum,
                                              &carry,
                                              &carry_status) == chainsdp::SchurStageSeparatorStatus::kOk &&
                carry_status == chainsdp::SchurStageSeparatorStatus::kOk,
            "fixture separators rejected");
    // A connected path joins each incoming/outgoing terminal, so zero is
    // impossible; deleting its single incoming terminal is a size-one cut.
    require(minimum.rows.size() == static_cast<std::size_t>(f.stages - 2) &&
                minimum.stage_sizes == std::vector<int>(static_cast<std::size_t>(f.stages - 2), 1),
            "minimum cut is not the known size-one cut per interior stage");
    require(std::includes(minimum.rows.begin(), minimum.rows.end(), carry.rows.begin(), carry.rows.end()),
            "a carried row is not in the cut");
    std::vector<int> retained = carry.rows;
    retained.insert(retained.end(), ports.border_rows.begin(), ports.border_rows.end());
    std::vector<int> retained_stage;
    for (int original : retained)
        retained_stage.push_back(f.stage[original] < 0 ? -1 : f.stage[original] - carry.physical_stage_offset);
    const chainsdp::SchurComponentLayoutInput input{n,
                                                    nnz,
                                                    3,
                                                    f.stages,
                                                    f.rows.data(),
                                                    f.columns.data(),
                                                    f.stage.data(),
                                                    retained.data(),
                                                    retained_stage.data(),
                                                    static_cast<int>(retained.size()),
                                                    carry.reduced_stages};
    chainsdp::SchurComponentLayout layout;
    require(chainsdp::build_schur_component_layout(input, &layout) == chainsdp::SchurComponentLayoutStatus::kOk,
            "layout rejected");
    std::vector<chainsdp::SchurComponentPatternGroup> groups;
    require(chainsdp::build_schur_component_groups(layout, &groups) == chainsdp::SchurComponentGroupStatus::kOk,
            "grouping rejected");
    require(groups.size() >= 2, "fixture does not exercise schedule parallelism");
    std::vector<chainsdp::SchurSupernodalPlan> plans(groups.size());
    chainsdp::setup_parallel_detail::for_each(
        groups.size(),
        [&](int, std::size_t i)
        {
            chainsdp::SchurAugmentedPattern pattern;
            require(chainsdp::build_schur_augmented_pattern(groups[i].pattern, &pattern) ==
                        chainsdp::SchurComponentGroupStatus::kOk,
                    "augmented pattern rejected");
            const chainsdp::SchurSupernodalPatternView view{pattern.n,
                                                            static_cast<int>(pattern.rows.size()),
                                                            pattern.interior_n,
                                                            pattern.columns.data(),
                                                            pattern.rows.data()};
            require(chainsdp::build_schur_supernodal_plan(view, &plans[i]) == chainsdp::SchurSupernodalPlanStatus::kOk,
                    "symbolic plan rejected");
            require_plan(view, plans[i]);
        });
    std::vector<chainsdp::SchurSupernodalNumericSchedule> schedules;
    require(chainsdp::build_schur_supernodal_numeric_schedules(layout, groups, plans, &schedules) ==
                chainsdp::SchurComponentGroupStatus::kOk,
            "schedules rejected");
    std::size_t placed = 0;
    for (const auto &schedule : schedules)
        placed += schedule.value_entries.size();
    require(placed == layout.a_sources.size() + layout.g_sources.size(), "schedules lost an entry");
    // Of several malformed groups the first is reported, whatever thread meets it.
    for (auto &plan : plans)
        plan.inverse_permutation.clear();
    chainsdp::SchurComponentGroupError error;
    require(chainsdp::build_schur_supernodal_numeric_schedules(layout, groups, plans, &schedules, &error) !=
                    chainsdp::SchurComponentGroupStatus::kOk &&
                error.component == groups.front().pattern.component && schedules.empty(),
            "the error of the first malformed group");
}

void test_vertex_cuts_against_exhaustive_oracle()
{
    // Independent vertex-subset enumeration checks the flow result, including
    // removable terminals, overlapping terminals and disconnected vertices.
    for (int n : {1, 2, 4, 8})
    {
        for (unsigned seed = 0; seed < 24; ++seed)
        {
            std::mt19937 rng(71 * seed + n);
            std::vector<std::vector<int>> adjacency(n);
            std::vector<std::size_t> degrees(n, 0);
            std::vector<int> rows{0}, columns;
            for (int row = 0; row < n; ++row)
            {
                for (int col = row; col < n; ++col)
                {
                    const bool present = row == col || seed == 0 || (seed > 1 && rng() % 4 == 0);
                    if (!present)
                        continue;
                    columns.push_back(col);
                    if (row != col)
                    {
                        adjacency[row].push_back(col);
                        adjacency[col].push_back(row);
                        ++degrees[row];
                        ++degrees[col];
                    }
                }
                rows.push_back(static_cast<int>(columns.size()));
            }
            chainsdp::stage_separator_detail::StageAdjacency graph(degrees);
            graph.fill(n, rows.data(), columns.data());
            for (int row = 0; row < n; ++row)
            {
                const auto neighbors = graph[row];
                require(std::vector<int>(neighbors.begin(), neighbors.end()) == adjacency[row],
                        "the neighbors of a row are not in ascending order");
            }
            std::vector<std::uint8_t> incoming(n, 0), outgoing(n, 0);
            for (int row = 0; row < n; ++row)
            {
                incoming[row] = rng() % 3 == 0;
                outgoing[row] = rng() % 3 == 0;
            }
            incoming[0] = 1;
            outgoing[n - 1] = 1;
            if (seed % 3 == 0)
                outgoing[0] = 1;
            auto disconnects = [&](unsigned removed)
            {
                std::vector<unsigned char> reached(n, 0);
                std::vector<int> queue;
                for (int row = 0; row < n; ++row)
                {
                    if (incoming[row] && !(removed & (1U << row)))
                    {
                        queue.push_back(row);
                        reached[row] = 1;
                    }
                }
                for (std::size_t k = 0; k < queue.size(); ++k)
                {
                    const int row = queue[k];
                    if (outgoing[row])
                        return false;
                    for (int neighbor : adjacency[row])
                    {
                        if (!reached[neighbor] && !(removed & (1U << neighbor)))
                        {
                            reached[neighbor] = 1;
                            queue.push_back(neighbor);
                        }
                    }
                }
                return true;
            };
            int best = n;
            for (unsigned removed = 0; removed < (1U << n); ++removed)
            {
                int count = 0;
                for (int row = 0; row < n; ++row)
                    count += (removed >> row) & 1U;
                if (count < best && disconnects(removed))
                    best = count;
            }
            std::vector<int> component(n), map(n, -1), actual;
            std::iota(component.begin(), component.end(), 0);
            std::shuffle(component.begin(), component.end(), rng);
            require(chainsdp::stage_separator_detail::minimum_vertex_cut(
                        component, graph, incoming, outgoing, &map, &actual),
                    "the flow rejected a fixture");
            require(static_cast<int>(actual.size()) == best, "the cut is not a minimum one");
            require(std::all_of(map.begin(), map.end(), [](int x) { return x == -1; }), "stale local indices");
            unsigned removed = 0;
            for (int row : actual)
                removed |= 1U << row;
            require(disconnects(removed), "reported cut retains a terminal path");
        }
    }
}

void test_separator_failures()
{
    for (int mutation = 0; mutation < 7; ++mutation)
    {
        Fixture f(3);
        const int n = static_cast<int>(f.stage.size());
        chainsdp::SchurEdgePorts ports;
        require(chainsdp::select_schur_edge_ports(n,
                                                  f.stages,
                                                  f.stage.data(),
                                                  static_cast<int>(f.columns.size()),
                                                  f.rows.data(),
                                                  f.columns.data(),
                                                  &ports) == chainsdp::SchurEdgePortStatus::kOk,
                "failure fixture ports rejected");
        if (mutation == 0)
            f.columns[0] = -1;
        if (mutation == 1)
            --f.rows.back();
        if (mutation == 2)
            f.stage[0] = f.stages;
        if (mutation == 3)
            f.columns[1] = f.columns[0];
        if (mutation == 4)
            --ports.num_rows;
        if (mutation == 5)
            ports.right_port_mask.clear();
        if (mutation == 6)
        {
            f.columns.clear();
            f.rows.assign(1, 0);
            for (int row = 0; row < n; ++row)
            {
                f.columns.push_back(row);
                f.rows.push_back(row + 1);
            }
            require(chainsdp::select_schur_edge_ports(
                        n, f.stages, f.stage.data(), n, f.rows.data(), f.columns.data(), &ports) ==
                        chainsdp::SchurEdgePortStatus::kOk,
                    "isolated ports rejected");
        }
        chainsdp::SchurStageSeparator minimum, carry;
        minimum.rows = {99};
        minimum.reduced_stages = 99;
        carry.mask = {1};
        carry.maximum_fill_stage_gap = 99;
        chainsdp::SchurStageSeparatorStatus carry_status{};
        require(chainsdp::select_stage_separators(n,
                                                  f.stages,
                                                  f.stage.data(),
                                                  static_cast<int>(f.columns.size()),
                                                  f.rows.data(),
                                                  f.columns.data(),
                                                  ports,
                                                  &minimum,
                                                  &carry,
                                                  &carry_status) != chainsdp::SchurStageSeparatorStatus::kOk,
                "malformed or isolated graph accepted");
        require(is_empty(minimum) && is_empty(carry), "a rejected separator left a result");
    }
}

void test_plan_boundaries()
{
    for (int interior : {1, 2, 17, 129})
    {
        for (int front : {1, 3, 9})
        {
            for (int shape = 0; shape < 3; ++shape)
            {
                const int n = interior + front;
                std::vector<int> columns{0}, rows;
                for (int col = 0; col < n; ++col)
                {
                    for (int row = 0; row <= col; ++row)
                    {
                        bool present = row == col || (col >= interior && row >= interior);
                        if (shape == 1)
                            present |= col - row < 4;
                        if (shape == 2)
                            present |= col - row < 3 || (row + col) % 7 == 0;
                        if (present)
                            rows.push_back(row);
                    }
                    columns.push_back(static_cast<int>(rows.size()));
                }
                chainsdp::SchurSupernodalPatternView view{
                    n, static_cast<int>(rows.size()), interior, columns.data(), rows.data()};
                chainsdp::SchurSupernodalPlan plan;
                require(chainsdp::build_schur_supernodal_plan(view, &plan) == chainsdp::SchurSupernodalPlanStatus::kOk,
                        "boundary plan rejected");
                require_plan(view, plan);
                if (shape == 0)
                    require(plan.tasks.empty(), "isolated plan has tasks");
                for (int mutation = 0; mutation < 4; ++mutation)
                {
                    auto invalid = view;
                    if (mutation == 0)
                        invalid.interior_n = n;
                    if (mutation == 1)
                        invalid.column_ptr = nullptr;
                    if (mutation == 2)
                        --invalid.nnz;
                    if (mutation == 3)
                        invalid.row_ind = nullptr;
                    chainsdp::SchurSupernodalPlanError error;
                    const auto status = chainsdp::build_schur_supernodal_plan(invalid, &plan, &error);
                    require(status != chainsdp::SchurSupernodalPlanStatus::kOk && status == error.status &&
                                plan.nodes.empty() && plan.n == 0,
                            "an invalid pattern was accepted or left a plan");
                }
            }
        }
    }
}

void test_rejections_and_worker_bound()
{
    const std::vector<int> rows{0, 2, 5, 6, 7};
    const std::vector<int> columns{0, 1, 1, 2, 3, 2, 3};
    const std::vector<int> stage{0, 1, 2, -1}, retained{0, 2, 3}, compact{0, 2, -1};
    const chainsdp::SchurComponentLayoutInput input{
        4, 7, 2, 3, rows.data(), columns.data(), stage.data(), retained.data(), compact.data(), 3, 3};
    chainsdp::SchurComponentLayout rejected;
    require(chainsdp::build_schur_component_layout(input, &rejected) ==
                chainsdp::SchurComponentLayoutStatus::kNonChainFill,
            "nonadjacent separator fill was accepted");
    require(rejected.blocks.empty(), "failed layout leaked partial result");
    const Fixture fixture(1);
    auto invalid_columns = fixture.columns;
    invalid_columns.front() = -1;
    chainsdp::SchurEdgePorts ports;
    chainsdp::SchurStageSeparator minimum, carry;
    chainsdp::SchurStageSeparatorStatus carry_status;
    require(chainsdp::select_stage_separators(static_cast<int>(fixture.stage.size()),
                                              fixture.stages,
                                              fixture.stage.data(),
                                              static_cast<int>(invalid_columns.size()),
                                              fixture.rows.data(),
                                              invalid_columns.data(),
                                              ports,
                                              &minimum,
                                              &carry,
                                              &carry_status) == chainsdp::SchurStageSeparatorStatus::kInvalidArgument,
            "malformed CSR accepted");
    std::vector<int> visits(37, 0);
    std::atomic<int> active{0}, peak{0};
    chainsdp::setup_parallel_detail::for_each(visits.size(),
                                              [&](int worker, std::size_t item)
                                              {
                                                  require(worker >= 0 && worker < 4, "worker cap exceeded");
                                                  const int now = active.fetch_add(1) + 1;
                                                  int previous = peak.load();
                                                  while (previous < now && !peak.compare_exchange_weak(previous, now))
                                                  {
                                                  }
                                                  ++visits[item];
                                                  active.fetch_sub(1);
                                              });
    require(peak.load() <= 4 && active.load() == 0, "workers did not join within cap");
    for (int count : visits)
        require(count == 1, "item missing or duplicated");
    try
    {
        chainsdp::setup_parallel_detail::for_each(11,
                                                  [&](int, std::size_t item)
                                                  {
                                                      if (item == 3 || item == 7)
                                                          throw std::runtime_error(std::to_string(item));
                                                  });
        require(false, "worker exception disappeared");
    }
    catch (const std::runtime_error &error)
    {
        require(std::string(error.what()) == "3", "worker errors reordered");
    }
}
} // namespace

int main()
{
    for (unsigned seed = 0; seed < 12; ++seed)
        test_fixture(seed);
    test_vertex_cuts_against_exhaustive_oracle();
    test_separator_failures();
    test_plan_boundaries();
    test_rejections_and_worker_bound();
    std::printf("parallel setup contract: PASS\n");
    return EXIT_SUCCESS;
}
