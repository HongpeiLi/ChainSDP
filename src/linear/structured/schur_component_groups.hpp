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

#include "schur_component_layout.hpp"
#include "schur_supernodal_plan.hpp"
#include "schur_setup_parallel.hpp"
#include "schur_upper_csr.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace chainsdp
{

struct SchurComponentPattern
{
    int component = -1;
    int n = 0;
    int f = 0;
    int nnz = 0;
    std::vector<int> a_rows;
    std::vector<int> a_columns;
    /* Dense column-major n-by-f lookup into the source Schur CSR. -1 denotes a
     * structural zero for this component. The pattern of a group holds the union
     * of its members' G; a source from another member only marks an occupied entry. */
    std::vector<int> g_sources;
};

struct SchurComponentPatternGroup
{
    SchurComponentPattern pattern;
    std::vector<int> components;
    std::int64_t score = 0;
};

struct SchurAugmentedPattern
{
    int n = 0;
    int interior_n = 0;
    std::vector<int> columns;
    std::vector<int> rows;
};

/* Immutable numeric packing schedule for one repeated-component group.
 * Sources index the original upper Schur CSR. Destinations index the group's
 * batch-major supernodal panel buffer. Scaling indices address the packed
 * batch-major interior diagonal scales; column_scale==-1 denotes a G entry
 * whose retained-front column is deliberately left unscaled. */
struct SchurSupernodalScaleEntry
{
    int source = -1;
    int destination = -1;
};

struct SchurSupernodalValueEntry
{
    int source = -1;
    int destination = -1;
    int row_scale = -1;
    int column_scale = -1;
};

struct SchurSupernodalFrontEntry
{
    int source = -1;
    int destination = -1;
};

struct SchurSupernodalRhsEntry
{
    int source = -1;
    int destination = -1;
    int scale = -1;
    int rhs = -1;
};

struct SchurSupernodalNumericSchedule
{
    int scale_count = 0;
    std::vector<SchurSupernodalScaleEntry> scale_entries;
    std::vector<SchurSupernodalValueEntry> value_entries;
    std::vector<SchurSupernodalFrontEntry> front_entries;
    std::vector<int> front_offsets;
    std::vector<int> front_targets;
    int vector_count = 0;
    std::vector<SchurSupernodalRhsEntry> rhs_entries;
    std::vector<SchurSupernodalFrontEntry> condensed_rhs_entries;
    std::vector<int> condensed_rhs_offsets;
    std::vector<int> condensed_rhs_targets;
    std::vector<SchurSupernodalRhsEntry> front_solution_entries;
    std::vector<SchurSupernodalRhsEntry> interior_solution_entries;
};

enum class SchurComponentGroupStatus
{
    kOk = 0,
    kInvalidLayout,
    kInvalidComponent,
    kInvalidMapping,
    kNoGroups,
    kOverflow,
    kOutOfMemory,
};

struct SchurComponentGroupError
{
    SchurComponentGroupStatus status = SchurComponentGroupStatus::kOk;
    std::string message;
    int component = -1;
    int index = -1;
};

inline const char *schur_component_group_status_string(SchurComponentGroupStatus status)
{
    switch (status)
    {
        case SchurComponentGroupStatus::kOk:
            return "ok";
        case SchurComponentGroupStatus::kInvalidLayout:
            return "invalid component layout";
        case SchurComponentGroupStatus::kInvalidComponent:
            return "invalid component";
        case SchurComponentGroupStatus::kInvalidMapping:
            return "invalid source mapping";
        case SchurComponentGroupStatus::kNoGroups:
            return "no separator-touching groups";
        case SchurComponentGroupStatus::kOverflow:
            return "group size overflow";
        case SchurComponentGroupStatus::kOutOfMemory:
            return "group allocation failed";
    }
    return "unknown";
}

namespace component_group_detail
{

class GroupFailure : public std::runtime_error
{
  public:
    GroupFailure(SchurComponentGroupStatus status, const std::string &message, int component = -1, int index = -1)
        : std::runtime_error(message), status(status), component(component), index(index)
    {
    }
    SchurComponentGroupStatus status;
    int component;
    int index;
};

inline int checked_size(std::size_t value, const char *label)
{
    if (value > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw GroupFailure(SchurComponentGroupStatus::kOverflow, std::string(label) + " exceeds INT_MAX");
    return static_cast<int>(value);
}

inline std::size_t mix(std::size_t seed, std::size_t value)
{
    return seed ^ (value + static_cast<std::size_t>(0x9e3779b9U) + (seed << 6U) + (seed >> 2U));
}

inline std::size_t hash_pattern(const SchurComponentPattern &pattern)
{
    std::size_t result = 0;
    result = mix(result, static_cast<std::size_t>(pattern.n));
    result = mix(result, static_cast<std::size_t>(pattern.f));
    result = mix(result, static_cast<std::size_t>(pattern.nnz));
    for (int value : pattern.a_rows)
        result = mix(result, static_cast<std::size_t>(value));
    for (int value : pattern.a_columns)
        result = mix(result, static_cast<std::size_t>(value));
    return result;
}

inline bool same_interior(const SchurComponentPattern &lhs, const SchurComponentPattern &rhs)
{
    return lhs.n == rhs.n && lhs.f == rhs.f && lhs.nnz == rhs.nnz && lhs.a_rows == rhs.a_rows &&
        lhs.a_columns == rhs.a_columns;
}

inline std::vector<int> dense_g_sources(const SchurComponentLayout &layout)
{
    if (layout.total_g > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw GroupFailure(SchurComponentGroupStatus::kOverflow, "dense G lookup exceeds INT_MAX");
    if (layout.g_sources.size() != layout.g_destinations.size())
        throw GroupFailure(SchurComponentGroupStatus::kInvalidLayout, "G source/destination sizes differ");
    std::vector<int> result(layout.total_g, -1);
    for (std::size_t entry = 0; entry < layout.g_sources.size(); ++entry)
    {
        const int destination = layout.g_destinations[entry];
        if (destination < 0 || static_cast<std::size_t>(destination) >= result.size() || result[destination] >= 0 ||
            layout.g_sources[entry] < 0)
            throw GroupFailure(SchurComponentGroupStatus::kInvalidMapping,
                               "invalid or duplicate dense G destination",
                               -1,
                               static_cast<int>(entry));
        result[destination] = layout.g_sources[entry];
    }
    return result;
}

inline SchurComponentPattern
pattern_for(const SchurComponentLayout &layout, int component, const std::vector<int> &dense_g_source)
{
    if (component < 0 || component >= static_cast<int>(layout.blocks.size()))
        throw GroupFailure(SchurComponentGroupStatus::kInvalidComponent, "component index is out of range", component);
    const SchurComponentBlock &block = layout.blocks[component];
    if (block.n <= 0 || block.f < 0 || block.row_offset < 0 || block.nnz_offset < 0 || block.g_offset < 0 ||
        component >= static_cast<int>(layout.batch_nnz.size()))
        throw GroupFailure(SchurComponentGroupStatus::kInvalidLayout, "component offsets are invalid", component);
    SchurComponentPattern result;
    result.component = component;
    result.n = block.n;
    result.f = block.f;
    result.nnz = layout.batch_nnz[component];
    const std::size_t row_begin = static_cast<std::size_t>(block.row_offset);
    const std::size_t row_end = row_begin + static_cast<std::size_t>(block.n) + 1;
    const std::size_t nnz_begin = static_cast<std::size_t>(block.nnz_offset);
    const std::size_t nnz_end = nnz_begin + static_cast<std::size_t>(result.nnz);
    const std::size_t g_begin = static_cast<std::size_t>(block.g_offset);
    const std::size_t g_count = static_cast<std::size_t>(block.n) * static_cast<std::size_t>(block.f);
    if (row_end > layout.a_rows.size() || nnz_end > layout.a_columns.size() || g_begin > dense_g_source.size() ||
        g_count > dense_g_source.size() - g_begin)
        throw GroupFailure(
            SchurComponentGroupStatus::kInvalidLayout, "component slice exceeds packed arrays", component);
    result.a_rows.assign(layout.a_rows.begin() + row_begin, layout.a_rows.begin() + row_end);
    result.a_columns.assign(layout.a_columns.begin() + nnz_begin, layout.a_columns.begin() + nnz_end);
    result.g_sources.assign(dense_g_source.begin() + g_begin, dense_g_source.begin() + g_begin + g_count);
    return result;
}

inline std::vector<SchurComponentPatternGroup> build_groups(const SchurComponentLayout &layout)
{
    const std::vector<int> dense_g_source = dense_g_sources(layout);
    std::vector<SchurComponentPatternGroup> groups;
    std::unordered_map<std::size_t, std::vector<int>> buckets;
    for (int component = 0; component < static_cast<int>(layout.blocks.size()); ++component)
    {
        SchurComponentPattern current = pattern_for(layout, component, dense_g_source);
        const std::size_t hash = hash_pattern(current);
        int selected = -1;
        for (int candidate : buckets[hash])
        {
            if (same_interior(groups[candidate].pattern, current))
            {
                selected = candidate;
                break;
            }
        }
        if (selected < 0)
        {
            selected = checked_size(groups.size(), "pattern groups");
            SchurComponentPatternGroup group;
            group.pattern = current;
            groups.push_back(std::move(group));
            buckets[hash].push_back(selected);
        }
        else
        {
            SchurComponentPattern &structure = groups[selected].pattern;
            for (std::size_t index = 0; index < structure.g_sources.size(); ++index)
            {
                if (structure.g_sources[index] < 0 && current.g_sources[index] >= 0)
                    structure.g_sources[index] = current.g_sources[index];
            }
        }
        groups[selected].components.push_back(component);
    }
    if (groups.empty())
        throw GroupFailure(SchurComponentGroupStatus::kNoGroups, "no interior component group found");
    for (SchurComponentPatternGroup &group : groups)
    {
        const std::int64_t count = static_cast<std::int64_t>(group.components.size());
        const std::int64_t front = group.pattern.f;
        const std::int64_t nnz = group.pattern.nnz;
        if (front != 0 && nnz > std::numeric_limits<std::int64_t>::max() / front)
            throw GroupFailure(SchurComponentGroupStatus::kOverflow, "pattern score overflows int64");
        const std::int64_t per_component = front * nnz;
        if (per_component != 0 && count > std::numeric_limits<std::int64_t>::max() / per_component)
            throw GroupFailure(SchurComponentGroupStatus::kOverflow, "pattern score overflows int64");
        group.score = count * per_component;
    }
    std::stable_sort(groups.begin(),
                     groups.end(),
                     [](const SchurComponentPatternGroup &lhs, const SchurComponentPatternGroup &rhs)
                     {
                         if (lhs.score != rhs.score)
                             return lhs.score > rhs.score;
                         return lhs.pattern.n > rhs.pattern.n;
                     });
    return groups;
}

inline SchurAugmentedPattern build_augmented(const SchurComponentPattern &pattern)
{
    if (pattern.n <= 0 || pattern.f < 0 || pattern.nnz <= 0 ||
        pattern.a_rows.size() != static_cast<std::size_t>(pattern.n) + 1 ||
        pattern.a_columns.size() != static_cast<std::size_t>(pattern.nnz) ||
        pattern.g_sources.size() != static_cast<std::size_t>(pattern.n) * pattern.f)
        throw GroupFailure(SchurComponentGroupStatus::kInvalidComponent,
                           "component pattern dimensions are inconsistent",
                           pattern.component);
    SchurAugmentedPattern result;
    const int symbolic_front = std::max(1, pattern.f);
    result.n = pattern.n + symbolic_front;
    result.interior_n = pattern.n;
    result.columns.assign(static_cast<std::size_t>(result.n) + 1, 0);
    for (int row = 0; row < pattern.n; ++row)
    {
        if (pattern.a_rows[row] < 0 || pattern.a_rows[row] > pattern.a_rows[row + 1] ||
            pattern.a_rows[row + 1] > pattern.nnz)
            throw GroupFailure(SchurComponentGroupStatus::kInvalidComponent,
                               "invalid component A row pointer",
                               pattern.component,
                               row);
        const int begin = pattern.a_rows[row], end = pattern.a_rows[row + 1];
        const int bad = upper_csr_row_violation(pattern.a_columns.data(), begin, end, row, pattern.n);
        if (bad != end)
            throw GroupFailure(SchurComponentGroupStatus::kInvalidComponent,
                               "component A is not sorted upper CSR",
                               pattern.component,
                               bad);
        if (begin == end || pattern.a_columns[begin] != row)
            throw GroupFailure(SchurComponentGroupStatus::kInvalidComponent,
                               "component A row lacks a diagonal",
                               pattern.component,
                               row);
        for (int p = begin; p < end; ++p)
            ++result.columns[pattern.a_columns[p] + 1];
    }
    std::partial_sum(result.columns.begin(), result.columns.begin() + pattern.n + 1, result.columns.begin());
    std::vector<int> next(result.columns.begin(), result.columns.begin() + pattern.n + 1);
    result.rows.resize(static_cast<std::size_t>(pattern.nnz));
    for (int row = 0; row < pattern.n; ++row)
    {
        for (int p = pattern.a_rows[row]; p < pattern.a_rows[row + 1]; ++p)
            result.rows[next[pattern.a_columns[p]]++] = row;
    }
    for (int front = 0; front < symbolic_front; ++front)
    {
        int count = 0;
        if (front < pattern.f)
        {
            for (int row = 0; row < pattern.n; ++row)
                count += pattern.g_sources[front * pattern.n + row] >= 0 ? 1 : 0;
        }
        const std::size_t next_count = result.rows.size() + static_cast<std::size_t>(count) + front + 1;
        result.columns[pattern.n + front + 1] = checked_size(next_count, "augmented CSC entries");
        if (front < pattern.f)
        {
            for (int row = 0; row < pattern.n; ++row)
            {
                if (pattern.g_sources[front * pattern.n + row] >= 0)
                    result.rows.push_back(row);
            }
        }
        for (int previous = 0; previous <= front; ++previous)
            result.rows.push_back(pattern.n + previous);
    }
    return result;
}

inline std::vector<SchurSupernodalNumericSchedule>
build_numeric_schedules(const SchurComponentLayout &layout,
                        const std::vector<SchurComponentPatternGroup> &groups,
                        const std::vector<SchurSupernodalPlan> &plans)
{
    if (groups.empty() || groups.size() != plans.size())
        throw GroupFailure(SchurComponentGroupStatus::kInvalidLayout, "numeric schedule group/plan sizes differ");
    const std::vector<int> dense_g_source = dense_g_sources(layout);
    std::vector<SchurSupernodalNumericSchedule> schedules(groups.size());
    setup_parallel_detail::for_each(
        groups.size(),
        [&](int, std::size_t group_index)
        {
            const SchurComponentPatternGroup &group = groups[group_index];
            const SchurComponentPattern &structure = group.pattern;
            const SchurSupernodalPlan &plan = plans[group_index];
            const int symbolic_front = std::max(1, structure.f);
            if (group.components.empty() || structure.n <= 0 || structure.f < 0 || structure.nnz <= 0 ||
                plan.interior_n != structure.n || plan.n != structure.n + symbolic_front || plan.panel_entries == 0 ||
                plan.inverse_permutation.size() != static_cast<std::size_t>(plan.n))
                throw GroupFailure(SchurComponentGroupStatus::kInvalidComponent,
                                   "numeric schedule dimensions are inconsistent",
                                   structure.component);
            std::vector<unsigned char> inverse_seen(static_cast<std::size_t>(structure.n), 0);
            for (int local = 0; local < structure.n; ++local)
            {
                const int permuted = plan.inverse_permutation[local];
                if (permuted < 0 || permuted >= structure.n || inverse_seen[permuted]++)
                    throw GroupFailure(SchurComponentGroupStatus::kInvalidMapping,
                                       "plan interior inverse permutation is invalid",
                                       structure.component,
                                       local);
            }
            const SchurAugmentedPattern augmented = build_augmented(structure);
            if (plan.entry_scatter.size() != augmented.rows.size())
                throw GroupFailure(SchurComponentGroupStatus::kInvalidMapping,
                                   "plan scatter does not match augmented pattern",
                                   structure.component);
            if (plan.front_node < 0 || plan.front_node >= static_cast<int>(plan.nodes.size()))
                throw GroupFailure(
                    SchurComponentGroupStatus::kInvalidMapping, "plan front node is invalid", structure.component);
            const SchurSupernodalPanel &front_panel = plan.nodes[plan.front_node];
            if (front_panel.first_column != structure.n || front_panel.width != symbolic_front ||
                front_panel.rows.size() != static_cast<std::size_t>(symbolic_front))
                throw GroupFailure(SchurComponentGroupStatus::kInvalidMapping,
                                   "plan front panel does not match component front",
                                   structure.component);

            const std::size_t batches = group.components.size();
            if (batches > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(structure.n) ||
                plan.panel_entries > std::numeric_limits<std::size_t>::max() / batches)
                throw GroupFailure(SchurComponentGroupStatus::kOverflow,
                                   "numeric schedule size overflows size_t",
                                   structure.component);
            const std::size_t scale_count = batches * static_cast<std::size_t>(structure.n);
            const std::size_t panel_count = batches * plan.panel_entries;
            if (static_cast<std::size_t>(layout.nrhs) >
                    std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(plan.n) ||
                batches > std::numeric_limits<std::size_t>::max() / (static_cast<std::size_t>(layout.nrhs) * plan.n))
                throw GroupFailure(
                    SchurComponentGroupStatus::kOverflow, "numeric RHS schedule overflows size_t", structure.component);
            const std::size_t vector_count = batches * static_cast<std::size_t>(layout.nrhs) * plan.n;
            if (scale_count > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                panel_count > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                vector_count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
                throw GroupFailure(
                    SchurComponentGroupStatus::kOverflow, "numeric schedule exceeds INT_MAX", structure.component);
            SchurSupernodalNumericSchedule &schedule = schedules[group_index];
            schedule.scale_count = static_cast<int>(scale_count);
            schedule.vector_count = static_cast<int>(vector_count);
            schedule.scale_entries.reserve(scale_count);
            const std::size_t values_per_batch = static_cast<std::size_t>(structure.nnz) + structure.g_sources.size();
            if (values_per_batch < static_cast<std::size_t>(structure.nnz) ||
                values_per_batch > std::numeric_limits<std::size_t>::max() / batches)
                throw GroupFailure(SchurComponentGroupStatus::kOverflow,
                                   "numeric value schedule overflows size_t",
                                   structure.component);
            schedule.value_entries.reserve(batches * values_per_batch);
            std::vector<unsigned char> written(panel_count, 0);

            /* build_augmented transposes the upper CSR into the leading CSC slice.
             * Record the exact CSC slot corresponding to each local CSR position. */
            std::vector<int> next(augmented.columns.begin(), augmented.columns.begin() + structure.n + 1);
            std::vector<int> csc_from_csr(static_cast<std::size_t>(structure.nnz), -1);
            for (int row = 0; row < structure.n; ++row)
            {
                for (int p = structure.a_rows[row]; p < structure.a_rows[row + 1]; ++p)
                    csc_from_csr[p] = next[structure.a_columns[p]]++;
            }

            for (std::size_t batch = 0; batch < batches; ++batch)
            {
                const int component = group.components[batch];
                const SchurComponentPattern current = pattern_for(layout, component, dense_g_source);
                if (!same_interior(structure, current))
                    throw GroupFailure(SchurComponentGroupStatus::kInvalidComponent,
                                       "group member interior pattern changed",
                                       component);
                const SchurComponentBlock &block = layout.blocks[component];
                const std::size_t scale_base = batch * structure.n;
                const std::size_t panel_base = batch * plan.panel_entries;

                for (int row = 0; row < structure.n; ++row)
                {
                    int diagonal = -1;
                    for (int p = structure.a_rows[row]; p < structure.a_rows[row + 1]; ++p)
                    {
                        if (structure.a_columns[p] == row)
                        {
                            diagonal = p;
                            break;
                        }
                    }
                    if (diagonal < 0)
                        throw GroupFailure(SchurComponentGroupStatus::kInvalidComponent,
                                           "numeric component row lacks a diagonal",
                                           component,
                                           row);
                    schedule.scale_entries.push_back(
                        {layout.a_sources[static_cast<std::size_t>(block.nnz_offset) + diagonal],
                         static_cast<int>(scale_base + row)});
                }

                for (int row = 0; row < structure.n; ++row)
                {
                    for (int p = structure.a_rows[row]; p < structure.a_rows[row + 1]; ++p)
                    {
                        const int column = structure.a_columns[p];
                        const int csc = csc_from_csr[p];
                        if (csc < 0 || csc >= static_cast<int>(plan.entry_scatter.size()))
                            throw GroupFailure(SchurComponentGroupStatus::kInvalidMapping,
                                               "invalid local A CSC mapping",
                                               component,
                                               p);
                        const std::size_t destination = panel_base + static_cast<std::size_t>(plan.entry_scatter[csc]);
                        if (destination >= written.size() || written[destination]++)
                            throw GroupFailure(SchurComponentGroupStatus::kInvalidMapping,
                                               "duplicate local A panel destination",
                                               component,
                                               p);
                        schedule.value_entries.push_back(
                            {layout.a_sources[static_cast<std::size_t>(block.nnz_offset) + p],
                             static_cast<int>(destination),
                             static_cast<int>(scale_base + row),
                             static_cast<int>(scale_base + column)});
                    }
                }

                int augmented_entry = structure.nnz;
                for (int front = 0; front < symbolic_front; ++front)
                {
                    if (front < structure.f)
                    {
                        for (int row = 0; row < structure.n; ++row)
                        {
                            const std::size_t g_index = static_cast<std::size_t>(front) * structure.n + row;
                            if (structure.g_sources[g_index] < 0)
                                continue;
                            if (augmented_entry >= static_cast<int>(plan.entry_scatter.size()))
                                throw GroupFailure(SchurComponentGroupStatus::kInvalidMapping,
                                                   "local G mapping exceeds augmented pattern",
                                                   component,
                                                   augmented_entry);
                            const std::size_t destination =
                                panel_base + static_cast<std::size_t>(plan.entry_scatter[augmented_entry]);
                            if (destination >= written.size() || written[destination]++)
                                throw GroupFailure(SchurComponentGroupStatus::kInvalidMapping,
                                                   "duplicate local G panel destination",
                                                   component,
                                                   augmented_entry);
                            const int source = current.g_sources[g_index];
                            if (source >= 0)
                            {
                                schedule.value_entries.push_back(
                                    {source, static_cast<int>(destination), static_cast<int>(scale_base + row), -1});
                            }
                            ++augmented_entry;
                        }
                    }
                    augmented_entry += front + 1; /* structural zero front triangle */
                }
                if (augmented_entry != static_cast<int>(plan.entry_scatter.size()))
                    throw GroupFailure(SchurComponentGroupStatus::kInvalidMapping,
                                       "numeric schedule did not consume augmented CSC",
                                       component,
                                       augmented_entry);
                int correction = block.correction_begin;
                for (int a = 0; a < structure.f; ++a)
                {
                    for (int b = a; b < structure.f; ++b)
                    {
                        if (correction >= block.correction_end ||
                            correction >= static_cast<int>(layout.correction_targets.size()))
                            throw GroupFailure(SchurComponentGroupStatus::kInvalidMapping,
                                               "component correction range is incomplete",
                                               component,
                                               correction);
                        const std::size_t source = panel_base + static_cast<std::size_t>(front_panel.value_offset) +
                            static_cast<std::size_t>(a) * structure.f + b;
                        if (source >= panel_count)
                            throw GroupFailure(SchurComponentGroupStatus::kInvalidMapping,
                                               "component front source exceeds panels",
                                               component,
                                               correction);
                        schedule.front_entries.push_back(
                            {static_cast<int>(source), layout.correction_targets[correction++]});
                    }
                }
                if (correction != block.correction_end)
                    throw GroupFailure(SchurComponentGroupStatus::kInvalidMapping,
                                       "component correction range has extra entries",
                                       component,
                                       correction);
                for (int rhs = 0; rhs < layout.nrhs; ++rhs)
                {
                    const std::size_t vector_base = (batch * layout.nrhs + rhs) * static_cast<std::size_t>(plan.n);
                    const std::size_t source_base = static_cast<std::size_t>(rhs) * layout.original_n;
                    for (int local = 0; local < structure.n; ++local)
                    {
                        const int permuted = plan.inverse_permutation[local];
                        if (permuted < 0 || permuted >= structure.n)
                            throw GroupFailure(SchurComponentGroupStatus::kInvalidMapping,
                                               "invalid interior RHS permutation",
                                               component,
                                               local);
                        schedule.rhs_entries.push_back({static_cast<int>(source_base + block.interior_original[local]),
                                                        static_cast<int>(vector_base + permuted),
                                                        static_cast<int>(scale_base + local),
                                                        rhs});
                        schedule.interior_solution_entries.push_back(
                            {static_cast<int>(vector_base + permuted),
                             static_cast<int>(source_base + block.interior_original[local]),
                             static_cast<int>(scale_base + local),
                             rhs});
                    }
                    for (int local_front = 0; local_front < structure.f; ++local_front)
                    {
                        schedule.condensed_rhs_entries.push_back(
                            {static_cast<int>(vector_base + structure.n + local_front),
                             rhs * layout.reduced_n + block.front_reduced[local_front]});
                        schedule.front_solution_entries.push_back(
                            {rhs * layout.reduced_n + block.front_reduced[local_front],
                             static_cast<int>(vector_base + structure.n + local_front),
                             -1,
                             rhs});
                    }
                }
            }
            if (schedule.scale_entries.size() != scale_count)
                throw GroupFailure(SchurComponentGroupStatus::kInvalidMapping,
                                   "numeric scale schedule is incomplete",
                                   structure.component);
            std::stable_sort(schedule.front_entries.begin(),
                             schedule.front_entries.end(),
                             [](const SchurSupernodalFrontEntry &lhs, const SchurSupernodalFrontEntry &rhs)
                             {
                                 if (lhs.destination != rhs.destination)
                                     return lhs.destination < rhs.destination;
                                 return lhs.source < rhs.source;
                             });
            schedule.front_offsets.push_back(0);
            for (std::size_t entry = 0; entry < schedule.front_entries.size();)
            {
                const int target = schedule.front_entries[entry].destination;
                schedule.front_targets.push_back(target);
                do
                {
                    ++entry;
                } while (entry < schedule.front_entries.size() && schedule.front_entries[entry].destination == target);
                schedule.front_offsets.push_back(checked_size(entry, "front reduction entries"));
            }
            std::stable_sort(schedule.condensed_rhs_entries.begin(),
                             schedule.condensed_rhs_entries.end(),
                             [](const SchurSupernodalFrontEntry &lhs, const SchurSupernodalFrontEntry &rhs)
                             {
                                 if (lhs.destination != rhs.destination)
                                     return lhs.destination < rhs.destination;
                                 return lhs.source < rhs.source;
                             });
            schedule.condensed_rhs_offsets.push_back(0);
            for (std::size_t entry = 0; entry < schedule.condensed_rhs_entries.size();)
            {
                const int target = schedule.condensed_rhs_entries[entry].destination;
                schedule.condensed_rhs_targets.push_back(target);
                do
                {
                    ++entry;
                } while (entry < schedule.condensed_rhs_entries.size() &&
                         schedule.condensed_rhs_entries[entry].destination == target);
                schedule.condensed_rhs_offsets.push_back(checked_size(entry, "condensed RHS entries"));
            }
        });
    return schedules;
}

template <typename Function>
inline SchurComponentGroupStatus call_checked(Function &&function, SchurComponentGroupError *error) noexcept
{
    if (error)
        *error = SchurComponentGroupError{};
    try
    {
        function();
        return SchurComponentGroupStatus::kOk;
    }
    catch (const GroupFailure &failure)
    {
        if (error)
        {
            error->status = failure.status;
            error->message = failure.what();
            error->component = failure.component;
            error->index = failure.index;
        }
        return failure.status;
    }
    catch (const std::bad_alloc &)
    {
        if (error)
        {
            error->status = SchurComponentGroupStatus::kOutOfMemory;
            error->message = "group allocation failed";
        }
        return SchurComponentGroupStatus::kOutOfMemory;
    }
    catch (...)
    {
        if (error)
        {
            error->status = SchurComponentGroupStatus::kInvalidLayout;
            error->message = "unexpected component-group failure";
        }
        return SchurComponentGroupStatus::kInvalidLayout;
    }
}

} /* namespace component_group_detail */

inline SchurComponentGroupStatus build_schur_component_groups(const SchurComponentLayout &layout,
                                                              std::vector<SchurComponentPatternGroup> *output,
                                                              SchurComponentGroupError *error = nullptr) noexcept
{
    if (output)
        output->clear();
    if (!output)
    {
        if (error)
        {
            error->status = SchurComponentGroupStatus::kInvalidLayout;
            error->message = "output is null";
        }
        return SchurComponentGroupStatus::kInvalidLayout;
    }
    return component_group_detail::call_checked([&] { *output = component_group_detail::build_groups(layout); }, error);
}

inline SchurComponentGroupStatus build_schur_augmented_pattern(const SchurComponentPattern &pattern,
                                                               SchurAugmentedPattern *output,
                                                               SchurComponentGroupError *error = nullptr) noexcept
{
    if (output)
        *output = SchurAugmentedPattern{};
    if (!output)
    {
        if (error)
        {
            error->status = SchurComponentGroupStatus::kInvalidLayout;
            error->message = "output is null";
        }
        return SchurComponentGroupStatus::kInvalidLayout;
    }
    return component_group_detail::call_checked([&] { *output = component_group_detail::build_augmented(pattern); },
                                                error);
}

inline SchurComponentGroupStatus
build_schur_supernodal_numeric_schedules(const SchurComponentLayout &layout,
                                         const std::vector<SchurComponentPatternGroup> &groups,
                                         const std::vector<SchurSupernodalPlan> &plans,
                                         std::vector<SchurSupernodalNumericSchedule> *output,
                                         SchurComponentGroupError *error = nullptr) noexcept
{
    if (output)
        output->clear();
    if (!output)
    {
        if (error)
        {
            error->status = SchurComponentGroupStatus::kInvalidLayout;
            error->message = "output is null";
        }
        return SchurComponentGroupStatus::kInvalidLayout;
    }
    return component_group_detail::call_checked(
        [&] { *output = component_group_detail::build_numeric_schedules(layout, groups, plans); }, error);
}

} /* namespace chainsdp */
