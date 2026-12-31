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

#include "schur_component_groups.hpp"
#include "schur_component_layout.hpp"

#define CHAINSDP_TEST_NAME "component-layout contract"
#include "test_require.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <set>
#include <vector>

namespace
{

struct Fixture
{
    int n = 7;
    std::vector<int> rows{0, 7, 9, 11, 14, 16, 18, 19};
    std::vector<int> columns{0,
                             1,
                             2,
                             3,
                             4,
                             5,
                             6, // border row
                             1,
                             2, // stage-0 interior/front
                             2,
                             3, // retained adjacent-stage edge
                             3,
                             4,
                             5, // stage-1 retained/interior/next front
                             4,
                             5, // stage-1 interior/front
                             5,
                             6, // stage-2 front/interior
                             6};
    std::vector<int> stage{-1, 0, 0, 1, 1, 2, 2};
    std::vector<int> retained{2, 3, 5, 0};
    std::vector<int> reduced_stage{0, 1, 2, -1};
};

chainsdp::SchurComponentLayoutInput input_for(const Fixture &fixture)
{
    chainsdp::SchurComponentLayoutInput input;
    input.n = fixture.n;
    input.nnz = static_cast<int>(fixture.columns.size());
    input.nrhs = 2;
    input.physical_stages = 3;
    input.upper_row_ptr = fixture.rows.data();
    input.upper_col_ind = fixture.columns.data();
    input.stage_of_row = fixture.stage.data();
    input.retained_original = fixture.retained.data();
    input.retained_stage = fixture.reduced_stage.data();
    input.retained_count = static_cast<int>(fixture.retained.size());
    input.reduced_stages = 3;
    return input;
}

/* Every entry of H belongs to one of A, G and D, and the entry of A keeps its place: rows and columns of the component,
 * in ascending order, are those of the source. */
void require_partition(const chainsdp::SchurComponentLayoutInput &input, const chainsdp::SchurComponentLayout &layout)
{
    std::vector<int> source_row(static_cast<std::size_t>(input.nnz));
    for (int row = 0; row < input.n; ++row)
        for (int p = input.upper_row_ptr[row]; p < input.upper_row_ptr[row + 1]; ++p)
            source_row[p] = row;
    std::vector<int> times(static_cast<std::size_t>(input.nnz), 0);
    for (const auto *sources : {&layout.a_sources, &layout.g_sources, &layout.d_sources})
        for (int source : *sources)
            ++times[source];
    require(std::all_of(times.begin(), times.end(), [](int count) { return count == 1; }),
            "an entry of H was lost or taken twice");
    std::vector<int> owner(static_cast<std::size_t>(input.n), 0);
    for (int index = 0; index < input.retained_count; ++index)
        ++owner[input.retained_original[index]];
    for (const auto &block : layout.blocks)
    {
        require(std::is_sorted(block.interior_original.begin(), block.interior_original.end()), "component rows");
        for (int row : block.interior_original)
            ++owner[row];
        for (int row = 0; row < block.n; ++row)
        {
            const int begin = layout.a_rows[block.row_offset + row], end = layout.a_rows[block.row_offset + row + 1];
            require(end > begin && layout.a_columns[block.nnz_offset + begin] == row,
                    "a component row lacks its diagonal");
            for (int p = begin; p < end; ++p)
            {
                const int column = layout.a_columns[block.nnz_offset + p];
                const int source = layout.a_sources[block.nnz_offset + p];
                require((p == begin || column > layout.a_columns[block.nnz_offset + p - 1]) &&
                            source_row[source] == block.interior_original[row] &&
                            input.upper_col_ind[source] == block.interior_original[column],
                        "an entry of A changed its place");
            }
        }
    }
    require(std::all_of(owner.begin(), owner.end(), [](int count) { return count == 1; }),
            "a row is neither retained nor in one component");
}

void test_partition_of_interleaved_components()
{
    /* Interleaved component rows and irregular sparse edges, with the retained rows in descending order. */
    for (int n : {2, 17, 64, 129})
    {
        for (int seed = 0; seed < 4; ++seed)
        {
            std::vector<int> rowptr{0}, columns, stages(n), retained, retained_stage;
            std::vector<unsigned char> is_retained(n, 0);
            for (int row = 0; row < n; ++row)
            {
                stages[row] = row == 0 ? -1 : (row * 7 + seed) % 3;
                if (row == 0 || (row + seed) % 9 == 0)
                {
                    is_retained[row] = 1;
                    retained.push_back(row);
                    retained_stage.push_back(row == 0 ? -1 : 0);
                }
            }
            std::reverse(retained.begin(), retained.end());
            std::reverse(retained_stage.begin(), retained_stage.end());
            for (int row = 0; row < n; ++row)
            {
                for (int col = row; col < n; ++col)
                {
                    const bool eligible = is_retained[row] || is_retained[col] || row % 5 == col % 5;
                    if (row == col || (eligible && (row * 31 + col * 17 + seed) % 7 <= 1))
                        columns.push_back(col);
                }
                rowptr.push_back(static_cast<int>(columns.size()));
            }
            const chainsdp::SchurComponentLayoutInput input{n,
                                                            static_cast<int>(columns.size()),
                                                            3,
                                                            3,
                                                            rowptr.data(),
                                                            columns.data(),
                                                            stages.data(),
                                                            retained.data(),
                                                            retained_stage.data(),
                                                            static_cast<int>(retained.size()),
                                                            1};
            chainsdp::SchurComponentLayout layout;
            require(chainsdp::build_schur_component_layout(input, &layout) == chainsdp::SchurComponentLayoutStatus::kOk,
                    "a valid layout was rejected");
            require_partition(input, layout);
        }
    }
}

void test_exact_partition_and_maps()
{
    const Fixture fixture;
    chainsdp::SchurComponentLayout layout;
    chainsdp::SchurComponentLayoutError error;
    const auto status = chainsdp::build_schur_component_layout(input_for(fixture), &layout, &error);
    if (status != chainsdp::SchurComponentLayoutStatus::kOk)
        std::fprintf(stderr,
                     "unexpected build error: %s (%s)\n",
                     chainsdp::schur_component_layout_status_string(status),
                     error.message.c_str());
    require(status == chainsdp::SchurComponentLayoutStatus::kOk, "valid chain was rejected");
    require(layout.original_n == 7 && layout.nrhs == 2, "source dimensions were not retained");
    require(layout.reduced_n == 4 && layout.reduced_stages == 3, "reduced dimensions are wrong");
    require(layout.blocks.size() == 3, "interior component count is wrong");
    for (int k = 0; k < 3; ++k)
        require(layout.blocks[k].n == 1 && layout.blocks[k].f == (k == 1 ? 3 : 2), "component dimensions are wrong");
    require_partition(input_for(fixture), layout);

    require(layout.reduced_rows.front() == 0 &&
                layout.reduced_rows.back() == static_cast<int>(layout.reduced_columns.size()),
            "reduced CSR endpoints are wrong");
    for (std::size_t component = 0; component < layout.blocks.size(); ++component)
    {
        const auto &block = layout.blocks[component];
        require(block.correction_begin <= block.correction_end, "invalid correction range");
        for (int p = block.correction_begin; p < block.correction_end; ++p)
            require(layout.correction_targets[p] >= 0 && layout.correction_targets[p] < layout.reduced_rows.back(),
                    "correction target is outside reduced CSR");
    }

    std::vector<chainsdp::SchurComponentPatternGroup> groups;
    chainsdp::SchurComponentGroupError group_error;
    auto group_status = chainsdp::build_schur_component_groups(layout, &groups, &group_error);
    require(group_status == chainsdp::SchurComponentGroupStatus::kOk, "component grouping failed");
    require(groups.size() == 2 && groups.front().components.size() == 2,
            "equivalent component patterns were not grouped");
    chainsdp::SchurAugmentedPattern augmented;
    group_status = chainsdp::build_schur_augmented_pattern(groups.front().pattern, &augmented, &group_error);
    require(group_status == chainsdp::SchurComponentGroupStatus::kOk, "augmented group pattern failed");
    require(augmented.n == 3 && augmented.interior_n == 1 && augmented.columns == std::vector<int>({0, 1, 3, 6}) &&
                augmented.rows == std::vector<int>({0, 0, 1, 0, 1, 2}),
            "augmented [A G; G' 0] CSC is wrong");

    std::vector<chainsdp::SchurSupernodalPlan> plans;
    for (const chainsdp::SchurComponentPatternGroup &group : groups)
    {
        chainsdp::SchurAugmentedPattern pattern;
        group_status = chainsdp::build_schur_augmented_pattern(group.pattern, &pattern, &group_error);
        require(group_status == chainsdp::SchurComponentGroupStatus::kOk, "numeric schedule pattern build failed");
        chainsdp::SchurSupernodalPlan plan;
        plan.n = pattern.n;
        plan.interior_n = pattern.interior_n;
        plan.front_n = pattern.n - pattern.interior_n;
        plan.permutation.resize(static_cast<std::size_t>(plan.n));
        plan.inverse_permutation.resize(static_cast<std::size_t>(plan.n));
        std::iota(plan.permutation.begin(), plan.permutation.end(), 0);
        std::iota(plan.inverse_permutation.begin(), plan.inverse_permutation.end(), 0);
        plan.front_node = 0;
        plan.nodes.resize(1);
        plan.nodes[0].first_column = plan.interior_n;
        plan.nodes[0].width = plan.front_n;
        plan.nodes[0].value_offset = static_cast<int>(pattern.rows.size());
        for (int row = 0; row < plan.front_n; ++row)
            plan.nodes[0].rows.push_back(plan.interior_n + row);
        plan.panel_entries = pattern.rows.size() + static_cast<std::size_t>(plan.front_n) * plan.front_n;
        plan.entry_scatter.resize(pattern.rows.size());
        for (std::size_t entry = 0; entry < pattern.rows.size(); ++entry)
            plan.entry_scatter[entry] = static_cast<int>(entry);
        plans.push_back(std::move(plan));
    }
    std::vector<chainsdp::SchurSupernodalNumericSchedule> schedules;
    group_status = chainsdp::build_schur_supernodal_numeric_schedules(layout, groups, plans, &schedules, &group_error);
    require(group_status == chainsdp::SchurComponentGroupStatus::kOk && schedules.size() == groups.size(),
            "valid numeric schedules were rejected");
    std::multiset<int> numeric_sources;
    std::multiset<int> rhs_sources;
    std::size_t numeric_scales = 0;
    std::size_t vector_values = 0;
    for (const auto &schedule : schedules)
    {
        numeric_scales += schedule.scale_entries.size();
        vector_values += static_cast<std::size_t>(schedule.vector_count);
        std::set<int> destinations;
        for (const auto &entry : schedule.value_entries)
        {
            numeric_sources.insert(entry.source);
            require(destinations.insert(entry.destination).second, "numeric panel destination was written twice");
        }
        std::set<int> rhs_destinations;
        for (const auto &entry : schedule.rhs_entries)
        {
            rhs_sources.insert(entry.source);
            require(rhs_destinations.insert(entry.destination).second, "numeric RHS destination was written twice");
            require(entry.rhs >= 0 && entry.rhs < layout.nrhs, "numeric RHS column tag is invalid");
        }
        require(schedule.condensed_rhs_offsets.size() == schedule.condensed_rhs_targets.size() + 1 &&
                    schedule.condensed_rhs_offsets.front() == 0 &&
                    schedule.condensed_rhs_offsets.back() == static_cast<int>(schedule.condensed_rhs_entries.size()),
                "condensed RHS reduction segments are incomplete");
    }
    std::multiset<int> expected_numeric_sources;
    expected_numeric_sources.insert(layout.a_sources.begin(), layout.a_sources.end());
    expected_numeric_sources.insert(layout.g_sources.begin(), layout.g_sources.end());
    require(numeric_sources == expected_numeric_sources, "numeric schedule lost or duplicated an A/G source");
    require(numeric_scales == 3, "numeric schedule has the wrong diagonal scale count");
    std::multiset<int> interior_rhs;
    for (const auto &block : layout.blocks)
        for (int rhs = 0; rhs < layout.nrhs; ++rhs)
            for (int row : block.interior_original)
                interior_rhs.insert(rhs * layout.original_n + row);
    require(rhs_sources == interior_rhs, "numeric schedule lost or duplicated an interior RHS source");
    std::size_t expected_vector_values = 0;
    for (const auto &group : groups)
        expected_vector_values += group.components.size() * layout.nrhs *
            static_cast<std::size_t>(group.pattern.n + std::max(1, group.pattern.f));
    require(vector_values == expected_vector_values, "numeric schedule has the wrong RHS workspace size");

    plans.front().entry_scatter.pop_back();
    group_status = chainsdp::build_schur_supernodal_numeric_schedules(layout, groups, plans, &schedules, &group_error);
    require(group_status == chainsdp::SchurComponentGroupStatus::kInvalidMapping,
            "mismatched symbolic scatter was accepted");
}

void test_non_chain_fill_is_rejected()
{
    Fixture fixture;
    // The stage-1 interior touches retained rows labelled 0 and 2.  Its dense
    // local Schur update would create an illegal two-stage jump.
    fixture.reduced_stage = {0, 0, 2, -1};
    chainsdp::SchurComponentLayout layout;
    chainsdp::SchurComponentLayoutError error;
    const auto status = chainsdp::build_schur_component_layout(input_for(fixture), &layout, &error);
    require(status == chainsdp::SchurComponentLayoutStatus::kNonChainFill, "non-chain retained labelling was accepted");
    require(!error.message.empty(), "non-chain failure lacks a diagnostic");
}

void test_disconnected_component_gets_symbolic_front()
{
    chainsdp::SchurComponentPattern pattern;
    pattern.component = 0;
    pattern.n = 2;
    pattern.f = 0;
    pattern.nnz = 3;
    pattern.a_rows = {0, 2, 3};
    pattern.a_columns = {0, 1, 1};
    chainsdp::SchurAugmentedPattern augmented;
    chainsdp::SchurComponentGroupError error;
    const auto status = chainsdp::build_schur_augmented_pattern(pattern, &augmented, &error);
    require(status == chainsdp::SchurComponentGroupStatus::kOk,
            "separator-disconnected component pattern was rejected");
    require(augmented.n == 3 && augmented.interior_n == 2 && augmented.columns == std::vector<int>({0, 1, 3, 4}) &&
                augmented.rows == std::vector<int>({0, 0, 1, 2}),
            "separator-disconnected component lacks an isolated dummy front");
}

void test_border_and_csr_contracts()
{
    Fixture fixture;
    fixture.retained.pop_back();
    fixture.reduced_stage.pop_back();
    chainsdp::SchurComponentLayout layout;
    chainsdp::SchurComponentLayoutError error;
    auto status = chainsdp::build_schur_component_layout(input_for(fixture), &layout, &error);
    require(status == chainsdp::SchurComponentLayoutStatus::kInvalidRetainedSet, "unretained border row was accepted");

    fixture = Fixture{};
    fixture.columns[8] = 1; // duplicate/below the required row-1 diagonal order
    status = chainsdp::build_schur_component_layout(input_for(fixture), &layout, &error);
    require(status == chainsdp::SchurComponentLayoutStatus::kInvalidCsr, "malformed upper CSR was accepted");

    const Fixture valid_fixture;
    status = chainsdp::build_schur_component_layout(input_for(valid_fixture), nullptr, &error);
    require(status == chainsdp::SchurComponentLayoutStatus::kInvalidArgument, "null output was accepted");
}

} // namespace

int main()
{
    test_exact_partition_and_maps();
    test_disconnected_component_gets_symbolic_front();
    test_non_chain_fill_is_rejected();
    test_border_and_csr_contracts();
    test_partition_of_interleaved_components();
    std::printf("schur component layout contract: PASS\n");
    return EXIT_SUCCESS;
}
