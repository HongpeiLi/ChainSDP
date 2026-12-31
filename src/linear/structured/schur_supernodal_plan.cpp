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

#include <cholmod.h>

#include <algorithm>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace chainsdp
{
namespace
{

class PlanFailure : public std::runtime_error
{
  public:
    PlanFailure(
        SchurSupernodalPlanStatus status, const std::string &message, int column = -1, int row = -1, int node = -1)
        : std::runtime_error(message), status(status), column(column), row(row), node(node)
    {
    }
    SchurSupernodalPlanStatus status;
    int column;
    int row;
    int node;
};

class CholmodContext
{
  public:
    CholmodContext()
    {
        if (!cholmod_start(&common_))
            throw PlanFailure(SchurSupernodalPlanStatus::kSymbolicFailure, "cholmod_start failed");
        started_ = true;
        common_.nmethods = 1;
        common_.method[0].ordering = CHOLMOD_AMD;
        common_.postorder = 1;
        common_.supernodal = CHOLMOD_SUPERNODAL;
        common_.final_ll = 1;
    }
    ~CholmodContext()
    {
        if (started_)
            cholmod_finish(&common_);
    }
    cholmod_common *get()
    {
        return &common_;
    }

  private:
    cholmod_common common_{};
    bool started_ = false;
};

class SparseOwner
{
  public:
    SparseOwner(cholmod_sparse *value, cholmod_common *common) : value_(value), common_(common)
    {
    }
    ~SparseOwner()
    {
        if (value_)
            cholmod_free_sparse(&value_, common_);
    }
    SparseOwner(const SparseOwner &) = delete;
    SparseOwner &operator=(const SparseOwner &) = delete;
    cholmod_sparse *get() const
    {
        return value_;
    }

  private:
    cholmod_sparse *value_ = nullptr;
    cholmod_common *common_ = nullptr;
};

class FactorOwner
{
  public:
    FactorOwner(cholmod_factor *value, cholmod_common *common) : value_(value), common_(common)
    {
    }
    ~FactorOwner()
    {
        if (value_)
            cholmod_free_factor(&value_, common_);
    }
    FactorOwner(const FactorOwner &) = delete;
    FactorOwner &operator=(const FactorOwner &) = delete;
    cholmod_factor *get() const
    {
        return value_;
    }

  private:
    cholmod_factor *value_ = nullptr;
    cholmod_common *common_ = nullptr;
};

int checked_size(std::size_t value, const char *label)
{
    if (value > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw PlanFailure(SchurSupernodalPlanStatus::kOverflow, std::string(label) + " exceeds INT_MAX");
    return static_cast<int>(value);
}

std::size_t checked_product(std::size_t lhs, std::size_t rhs, const char *label)
{
    if (lhs != 0 && rhs > std::numeric_limits<std::size_t>::max() / lhs)
        throw PlanFailure(SchurSupernodalPlanStatus::kOverflow, std::string(label) + " overflows size_t");
    return lhs * rhs;
}

void validate(const SchurSupernodalPatternView &pattern)
{
    if (pattern.n <= 1 || pattern.nnz <= 0 || pattern.interior_n <= 0 || pattern.interior_n >= pattern.n ||
        pattern.column_ptr == nullptr || pattern.row_ind == nullptr)
        throw PlanFailure(SchurSupernodalPlanStatus::kInvalidArgument,
                          "invalid symbolic pattern dimensions or pointers");
    if (pattern.column_ptr[0] != 0 || pattern.column_ptr[pattern.n] != pattern.nnz)
        throw PlanFailure(SchurSupernodalPlanStatus::kInvalidCsc, "CSC endpoints do not match nnz");
    for (int column = 0; column < pattern.n; ++column)
    {
        if (pattern.column_ptr[column] < 0 || pattern.column_ptr[column] > pattern.column_ptr[column + 1] ||
            pattern.column_ptr[column + 1] > pattern.nnz)
            throw PlanFailure(SchurSupernodalPlanStatus::kInvalidCsc, "invalid CSC column pointer", column);
        int previous = -1;
        bool diagonal = false;
        for (int p = pattern.column_ptr[column]; p < pattern.column_ptr[column + 1]; ++p)
        {
            const int row = pattern.row_ind[p];
            if (row < 0 || row > column || row <= previous)
                throw PlanFailure(
                    SchurSupernodalPlanStatus::kInvalidCsc, "column is not sorted upper CSC", column, row);
            previous = row;
            diagonal = diagonal || row == column;
        }
        if (!diagonal)
            throw PlanFailure(SchurSupernodalPlanStatus::kInvalidCsc, "CSC column lacks a diagonal", column);
    }
    for (int column = pattern.interior_n; column < pattern.n; ++column)
    {
        const int expected_front_rows = column - pattern.interior_n + 1;
        int actual_front_rows = 0;
        for (int p = pattern.column_ptr[column]; p < pattern.column_ptr[column + 1]; ++p)
            actual_front_rows += pattern.row_ind[p] >= pattern.interior_n ? 1 : 0;
        if (actual_front_rows != expected_front_rows)
            throw PlanFailure(
                SchurSupernodalPlanStatus::kFrontContract, "retained front is not structurally dense", column);
    }
}

SparseOwner make_sparse(int n, int nnz, const int *column_ptr, const int *row_ind, cholmod_common *common)
{
    cholmod_sparse *matrix = cholmod_allocate_sparse(n,
                                                     n,
                                                     nnz,
                                                     /*sorted=*/1,
                                                     /*packed=*/1,
                                                     /*stype=*/1,
                                                     CHOLMOD_PATTERN,
                                                     common);
    if (!matrix)
        throw PlanFailure(SchurSupernodalPlanStatus::kOutOfMemory, "CHOLMOD sparse allocation failed");
    std::copy(column_ptr, column_ptr + n + 1, static_cast<int *>(matrix->p));
    std::copy(row_ind, row_ind + nnz, static_cast<int *>(matrix->i));
    return SparseOwner(matrix, common);
}

std::vector<int> interior_order(const SchurSupernodalPatternView &pattern, cholmod_common *common)
{
    const int interior_nnz = pattern.column_ptr[pattern.interior_n];
    for (int p = 0; p < interior_nnz; ++p)
    {
        if (pattern.row_ind[p] >= pattern.interior_n)
            throw PlanFailure(SchurSupernodalPlanStatus::kInvalidCsc, "interior CSC contains a front row");
    }
    SparseOwner matrix = make_sparse(pattern.interior_n, interior_nnz, pattern.column_ptr, pattern.row_ind, common);
    FactorOwner factor(cholmod_analyze(matrix.get(), common), common);
    if (!factor.get() || common->status != CHOLMOD_OK || factor.get()->itype != CHOLMOD_INT ||
        factor.get()->Perm == nullptr)
        throw PlanFailure(SchurSupernodalPlanStatus::kOrderingFailure, "CHOLMOD interior AMD analysis failed");
    const int *permutation = static_cast<const int *>(factor.get()->Perm);
    return std::vector<int>(permutation, permutation + pattern.interior_n);
}

SchurSupernodalPlan build(const SchurSupernodalPatternView &pattern)
{
    validate(pattern);
    CholmodContext context;
    cholmod_common *common = context.get();
    SchurSupernodalPlan plan;
    plan.n = pattern.n;
    plan.interior_n = pattern.interior_n;
    plan.front_n = pattern.n - pattern.interior_n;
    plan.permutation = interior_order(pattern, common);
    for (int front = 0; front < plan.front_n; ++front)
        plan.permutation.push_back(pattern.interior_n + front);

    SparseOwner matrix = make_sparse(pattern.n, pattern.nnz, pattern.column_ptr, pattern.row_ind, common);
    const int saved_postorder = common->postorder;
    const int saved_ordering = common->method[0].ordering;
    common->postorder = 0;
    common->method[0].ordering = CHOLMOD_GIVEN;
    FactorOwner factor(cholmod_analyze_p(matrix.get(), plan.permutation.data(), nullptr, 0, common), common);
    common->postorder = saved_postorder;
    common->method[0].ordering = saved_ordering;
    cholmod_factor *raw = factor.get();
    if (!raw || common->status != CHOLMOD_OK || !raw->is_super || raw->itype != CHOLMOD_INT || raw->Perm == nullptr ||
        raw->super == nullptr || raw->pi == nullptr || raw->s == nullptr)
        throw PlanFailure(SchurSupernodalPlanStatus::kSymbolicFailure, "CHOLMOD augmented supernodal analysis failed");
    const int *actual_permutation = static_cast<const int *>(raw->Perm);
    if (!std::equal(plan.permutation.begin(), plan.permutation.end(), actual_permutation))
        throw PlanFailure(SchurSupernodalPlanStatus::kSymbolicFailure, "CHOLMOD changed the given permutation");

    plan.inverse_permutation.assign(static_cast<std::size_t>(plan.n), -1);
    for (int permuted = 0; permuted < plan.n; ++permuted)
    {
        const int original = plan.permutation[permuted];
        if (original < 0 || original >= plan.n || plan.inverse_permutation[original] >= 0)
            throw PlanFailure(SchurSupernodalPlanStatus::kSymbolicFailure, "invalid symbolic permutation");
        plan.inverse_permutation[original] = permuted;
    }

    const int *super = static_cast<const int *>(raw->super);
    const int *pi = static_cast<const int *>(raw->pi);
    const int *rows = static_cast<const int *>(raw->s);
    plan.column_node.assign(static_cast<std::size_t>(plan.n), -1);
    plan.nodes.reserve(raw->nsuper + 1);
    auto append_node = [&](int first_column, int width, const int *row_begin, const int *row_end)
    {
        SchurSupernodalPanel node;
        node.first_column = first_column;
        node.width = width;
        node.value_offset = checked_size(plan.panel_entries, "panel entries");
        node.rows.assign(row_begin, row_end);
        if (node.width <= 0 || static_cast<int>(node.rows.size()) < node.width)
            throw PlanFailure(SchurSupernodalPlanStatus::kSymbolicFailure, "invalid supernode extent");
        const int node_index = checked_size(plan.nodes.size(), "supernode count");
        for (int local = 0; local < node.width; ++local)
        {
            if (node.rows[local] != node.first_column + local)
                throw PlanFailure(SchurSupernodalPlanStatus::kSymbolicFailure,
                                  "supernode does not start with its columns");
            plan.column_node[node.first_column + local] = node_index;
        }
        plan.panel_entries += checked_product(node.rows.size(), static_cast<std::size_t>(node.width), "panel entries");
        plan.nodes.push_back(std::move(node));
    };
    for (std::size_t node_index = 0; node_index < raw->nsuper; ++node_index)
    {
        const int first = super[node_index];
        const int end = super[node_index + 1];
        const int *row_begin = rows + pi[node_index];
        const int *row_end = rows + pi[node_index + 1];
        if (first < plan.interior_n && end > plan.interior_n)
        {
            append_node(first, plan.interior_n - first, row_begin, row_end);
            const int *front_rows = std::lower_bound(row_begin, row_end, plan.interior_n);
            append_node(plan.interior_n, end - plan.interior_n, front_rows, row_end);
        }
        else
        {
            append_node(first, end - first, row_begin, row_end);
        }
    }

    plan.front_node = plan.column_node[plan.interior_n];
    if (plan.front_node < 0 || plan.nodes[plan.front_node].first_column != plan.interior_n ||
        plan.nodes[plan.front_node].width != plan.front_n ||
        static_cast<int>(plan.nodes[plan.front_node].rows.size()) != plan.front_n ||
        plan.front_node + 1 != static_cast<int>(plan.nodes.size()))
        throw PlanFailure(SchurSupernodalPlanStatus::kFrontContract,
                          "retained front is not one final dense supernode",
                          -1,
                          -1,
                          plan.front_node);
    for (int node = 0; node < plan.front_node; ++node)
    {
        if (plan.nodes[node].first_column + plan.nodes[node].width > plan.interior_n)
            throw PlanFailure(SchurSupernodalPlanStatus::kFrontContract,
                              "a supernode crosses the interior/front boundary",
                              -1,
                              -1,
                              node);
    }

    plan.entry_scatter.assign(static_cast<std::size_t>(pattern.nnz), -1);
    for (int original_column = 0; original_column < plan.n; ++original_column)
    {
        for (int p = pattern.column_ptr[original_column]; p < pattern.column_ptr[original_column + 1]; ++p)
        {
            const int original_row = pattern.row_ind[p];
            int column = plan.inverse_permutation[original_column];
            int row = plan.inverse_permutation[original_row];
            if (row < column)
                std::swap(row, column);
            const int node_index = plan.column_node[column];
            const SchurSupernodalPanel &node = plan.nodes[node_index];
            const auto found = std::lower_bound(node.rows.begin(), node.rows.end(), row);
            if (found == node.rows.end() || *found != row)
                throw PlanFailure(SchurSupernodalPlanStatus::kSymbolicFailure,
                                  "matrix entry is missing from a panel",
                                  original_column,
                                  original_row,
                                  node_index);
            const int row_position = static_cast<int>(found - node.rows.begin());
            const int local_column = column - node.first_column;
            plan.entry_scatter[p] =
                node.value_offset + local_column * static_cast<int>(node.rows.size()) + row_position;
        }
    }

    /* A source contributes exactly to the nodes owning its trailing rows.
     * Discover those edges without allocating/intersecting a map for every
     * unrelated node pair. Source-major insertion keeps the target-major,
     * increasing-source arithmetic order. */
    std::vector<std::vector<int>> incoming(plan.nodes.size());
    std::vector<int> seen(plan.nodes.size(), -1);
    for (int source = 0; source < static_cast<int>(plan.nodes.size()); ++source)
    {
        const SchurSupernodalPanel &panel = plan.nodes[source];
        for (std::size_t r = static_cast<std::size_t>(panel.width); r < panel.rows.size(); ++r)
        {
            const int target = plan.column_node[panel.rows[r]];
            if (target <= source || target >= static_cast<int>(plan.nodes.size()))
                throw PlanFailure(SchurSupernodalPlanStatus::kSymbolicFailure,
                                  "invalid trailing-row node owner",
                                  -1,
                                  panel.rows[r],
                                  source);
            if (seen[target] != source)
            {
                incoming[target].push_back(source);
                seen[target] = source;
            }
        }
    }
    plan.task_offsets.assign(plan.nodes.size() + 1, 0);
    /* The dependencies give the extent of the maps, whose slices are filled in place. */
    std::size_t task_count = 0;
    std::size_t map_count = 0;
    for (std::size_t target = 0; target < plan.nodes.size(); ++target)
    {
        const std::size_t count = incoming[target].size();
        const std::size_t entries = checked_product(count, plan.nodes[target].rows.size(), "update row maps");
        if (count > std::numeric_limits<std::size_t>::max() - task_count ||
            entries > std::numeric_limits<std::size_t>::max() - map_count)
            throw PlanFailure(SchurSupernodalPlanStatus::kOverflow, "update schedule extent overflows size_t");
        task_count += count;
        map_count += entries;
    }
    checked_size(task_count, "supernode update tasks");
    checked_size(map_count, "update row maps");
    plan.tasks.reserve(task_count);
    plan.task_row_maps.assign(map_count, -1);
    std::size_t map_cursor = 0;
    for (int target = 0; target < static_cast<int>(plan.nodes.size()); ++target)
    {
        const SchurSupernodalPanel &target_node = plan.nodes[target];
        for (int source : incoming[target])
        {
            const SchurSupernodalPanel &source_node = plan.nodes[source];
            int *mapping = plan.task_row_maps.data() + map_cursor;
            std::size_t source_position = 0;
            std::size_t target_position = 0;
            while (source_position < source_node.rows.size() && target_position < target_node.rows.size())
            {
                if (source_node.rows[source_position] < target_node.rows[target_position])
                {
                    ++source_position;
                }
                else if (source_node.rows[source_position] > target_node.rows[target_position])
                {
                    ++target_position;
                }
                else
                {
                    mapping[target_position] = static_cast<int>(source_position);
                    ++source_position;
                    ++target_position;
                }
            }
            SchurSupernodalUpdate task;
            task.source = source;
            task.target = target;
            task.map_offset = static_cast<int>(map_cursor);
            map_cursor += target_node.rows.size();
            plan.tasks.push_back(task);
        }
        plan.task_offsets[target + 1] = checked_size(plan.tasks.size(), "supernode update tasks");
    }

    plan.node_levels.assign(plan.nodes.size(), 0);
    int level_count = 0;
    for (int target = 0; target < static_cast<int>(plan.nodes.size()); ++target)
    {
        int level = 0;
        for (int task = plan.task_offsets[target]; task < plan.task_offsets[target + 1]; ++task)
        {
            const int source = plan.tasks[task].source;
            level = std::max(level, plan.node_levels[source] + 1);
        }
        plan.node_levels[target] = level;
        level_count = std::max(level_count, level + 1);
    }
    plan.level_offsets.assign(static_cast<std::size_t>(level_count) + 1, 0);
    for (int level : plan.node_levels)
        ++plan.level_offsets[level + 1];
    for (int level = 0; level < level_count; ++level)
        plan.level_offsets[level + 1] += plan.level_offsets[level];
    plan.level_nodes.assign(plan.nodes.size(), -1);
    std::vector<int> level_cursor = plan.level_offsets;
    for (int node = 0; node < static_cast<int>(plan.nodes.size()); ++node)
        plan.level_nodes[level_cursor[plan.node_levels[node]]++] = node;

    return plan;
}

} /* namespace */

const char *schur_supernodal_plan_status_string(SchurSupernodalPlanStatus status)
{
    switch (status)
    {
        case SchurSupernodalPlanStatus::kOk:
            return "ok";
        case SchurSupernodalPlanStatus::kInvalidArgument:
            return "invalid argument";
        case SchurSupernodalPlanStatus::kInvalidCsc:
            return "invalid upper CSC";
        case SchurSupernodalPlanStatus::kOrderingFailure:
            return "ordering failure";
        case SchurSupernodalPlanStatus::kSymbolicFailure:
            return "symbolic analysis failure";
        case SchurSupernodalPlanStatus::kFrontContract:
            return "retained-front contract failure";
        case SchurSupernodalPlanStatus::kOverflow:
            return "plan size overflow";
        case SchurSupernodalPlanStatus::kOutOfMemory:
            return "plan allocation failed";
    }
    return "unknown";
}

SchurSupernodalPlanStatus build_schur_supernodal_plan(const SchurSupernodalPatternView &pattern,
                                                      SchurSupernodalPlan *output,
                                                      SchurSupernodalPlanError *error) noexcept
{
    if (output)
        *output = SchurSupernodalPlan{};
    if (error)
        *error = SchurSupernodalPlanError{};
    if (!output)
    {
        if (error)
        {
            error->status = SchurSupernodalPlanStatus::kInvalidArgument;
            error->message = "output is null";
        }
        return SchurSupernodalPlanStatus::kInvalidArgument;
    }
    try
    {
        *output = build(pattern);
        return SchurSupernodalPlanStatus::kOk;
    }
    catch (const PlanFailure &failure)
    {
        if (error)
        {
            error->status = failure.status;
            error->message = failure.what();
            error->column = failure.column;
            error->row = failure.row;
            error->node = failure.node;
        }
        return failure.status;
    }
    catch (const std::bad_alloc &)
    {
        if (error)
        {
            error->status = SchurSupernodalPlanStatus::kOutOfMemory;
            error->message = "plan allocation failed";
        }
        return SchurSupernodalPlanStatus::kOutOfMemory;
    }
    catch (...)
    {
        if (error)
        {
            error->status = SchurSupernodalPlanStatus::kSymbolicFailure;
            error->message = "unexpected symbolic-plan failure";
        }
        return SchurSupernodalPlanStatus::kSymbolicFailure;
    }
}

} /* namespace chainsdp */
