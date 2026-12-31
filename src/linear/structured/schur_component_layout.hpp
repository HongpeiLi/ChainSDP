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

#include "schur_upper_csr.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace chainsdp
{

/* Value-independent component layout for exact local Schur condensation. The
 * caller selects the rows kept by the reduced chain; this builder finds the
 * connected components of the remaining H_II graph and exports every index map
 * of a batched S = H_RR - sum_k G_k' A_k^-1 G_k. Source indices refer to the
 * caller's upper CSR; the reduced matrix is upper CSR too and holds the
 * complete block-chain envelope, explicit zeros included. Structural fill
 * outside that envelope is rejected. */
struct SchurComponentBlock
{
    int n = 0;
    int f = 0;
    int row_offset = 0;
    int nnz_offset = 0;
    int g_offset = 0;
    int correction_begin = 0;
    int correction_end = 0;
    std::vector<int> interior_original;
    std::vector<int> front_reduced;
};

struct SchurComponentLayout
{
    int original_n = 0;
    int nrhs = 0;
    int reduced_n = 0;
    int reduced_stages = 0;
    std::vector<int> reduced_stage;
    std::vector<int> reduced_rows;
    std::vector<int> reduced_columns;

    std::vector<SchurComponentBlock> blocks;
    std::vector<int> batch_nnz;
    std::vector<int> a_rows;
    std::vector<int> a_columns;
    std::vector<int> a_sources;
    std::vector<int> g_sources;
    std::vector<int> g_destinations;
    std::vector<int> d_sources;
    std::vector<int> d_destinations;
    std::vector<int> correction_targets;

    std::size_t total_g = 0;
};

struct SchurComponentLayoutInput
{
    int n = 0;
    int nnz = 0;
    int nrhs = 0;
    int physical_stages = 0;
    const int *upper_row_ptr = nullptr;
    const int *upper_col_ind = nullptr;
    const int *stage_of_row = nullptr;
    const int *retained_original = nullptr;
    const int *retained_stage = nullptr;
    int retained_count = 0;
    int reduced_stages = 0;
};

enum class SchurComponentLayoutStatus
{
    kOk = 0,
    kInvalidArgument,
    kInvalidCsr,
    kInvalidRetainedSet,
    kEmptyInterior,
    kNonChainFill,
    kOverflow,
    kOutOfMemory,
};

struct SchurComponentLayoutError
{
    SchurComponentLayoutStatus status = SchurComponentLayoutStatus::kOk;
    std::string message;
    int row = -1;
    int column = -1;
    int component = -1;
};

inline const char *schur_component_layout_status_string(SchurComponentLayoutStatus status)
{
    switch (status)
    {
        case SchurComponentLayoutStatus::kOk:
            return "ok";
        case SchurComponentLayoutStatus::kInvalidArgument:
            return "invalid argument";
        case SchurComponentLayoutStatus::kInvalidCsr:
            return "invalid upper CSR";
        case SchurComponentLayoutStatus::kInvalidRetainedSet:
            return "invalid retained set";
        case SchurComponentLayoutStatus::kEmptyInterior:
            return "separator leaves no interior";
        case SchurComponentLayoutStatus::kNonChainFill:
            return "condensation creates non-chain fill";
        case SchurComponentLayoutStatus::kOverflow:
            return "layout size overflow";
        case SchurComponentLayoutStatus::kOutOfMemory:
            return "layout allocation failed";
    }
    return "unknown";
}

namespace component_layout_detail
{

class BuildError : public std::runtime_error
{
  public:
    BuildError(SchurComponentLayoutStatus status,
               const std::string &message,
               int row = -1,
               int column = -1,
               int component = -1)
        : std::runtime_error(message), status(status), row(row), column(column), component(component)
    {
    }

    SchurComponentLayoutStatus status;
    int row;
    int column;
    int component;
};

inline int checked_size(std::size_t value, const char *label)
{
    if (value > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw BuildError(SchurComponentLayoutStatus::kOverflow, std::string(label) + " exceeds INT_MAX");
    return static_cast<int>(value);
}

inline int append_index(std::size_t size, const char *label)
{
    if (size >= static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw BuildError(SchurComponentLayoutStatus::kOverflow, std::string(label) + " cannot grow further");
    return static_cast<int>(size);
}

inline int checked_add(int lhs, int rhs, const char *label)
{
    if (lhs < 0 || rhs < 0 || rhs > std::numeric_limits<int>::max() - lhs)
        throw BuildError(SchurComponentLayoutStatus::kOverflow, std::string(label) + " overflows int");
    return lhs + rhs;
}

inline int checked_product(int lhs, int rhs, const char *label)
{
    if (lhs < 0 || rhs < 0 || (lhs != 0 && rhs > std::numeric_limits<int>::max() / lhs))
        throw BuildError(SchurComponentLayoutStatus::kOverflow, std::string(label) + " overflows int");
    return lhs * rhs;
}

inline std::size_t checked_product(std::size_t lhs, std::size_t rhs, const char *label)
{
    if (lhs != 0 && rhs > std::numeric_limits<std::size_t>::max() / lhs)
        throw BuildError(SchurComponentLayoutStatus::kOverflow, std::string(label) + " overflows size_t");
    return lhs * rhs;
}

inline void validate_input(const SchurComponentLayoutInput &input)
{
    if (input.n <= 0 || input.nnz <= 0 || input.nrhs <= 0 || input.physical_stages <= 0 ||
        input.upper_row_ptr == nullptr || input.upper_col_ind == nullptr || input.stage_of_row == nullptr ||
        input.retained_original == nullptr || input.retained_stage == nullptr || input.retained_count <= 0 ||
        input.reduced_stages <= 0)
        throw BuildError(SchurComponentLayoutStatus::kInvalidArgument, "missing or non-positive layout input");
    if (input.upper_row_ptr[0] != 0 || input.upper_row_ptr[input.n] != input.nnz)
        throw BuildError(SchurComponentLayoutStatus::kInvalidCsr, "CSR endpoints do not match nnz");
    for (int row = 0; row < input.n; ++row)
    {
        if (input.stage_of_row[row] < -1 || input.stage_of_row[row] >= input.physical_stages ||
            input.upper_row_ptr[row] < 0 || input.upper_row_ptr[row] > input.upper_row_ptr[row + 1] ||
            input.upper_row_ptr[row + 1] > input.nnz)
            throw BuildError(SchurComponentLayoutStatus::kInvalidCsr, "invalid row pointer or stage", row);
        const int begin = input.upper_row_ptr[row], end = input.upper_row_ptr[row + 1];
        const int bad = upper_csr_row_violation(input.upper_col_ind, begin, end, row, input.n);
        if (bad != end)
            throw BuildError(
                SchurComponentLayoutStatus::kInvalidCsr, "row is not sorted upper CSR", row, input.upper_col_ind[bad]);
        if (begin == end || input.upper_col_ind[begin] != row)
            throw BuildError(SchurComponentLayoutStatus::kInvalidCsr, "CSR row lacks a diagonal", row);
    }
}

inline SchurComponentLayout build(const SchurComponentLayoutInput &input)
{
    validate_input(input);
    SchurComponentLayout layout;
    layout.original_n = input.n;
    layout.nrhs = input.nrhs;
    layout.reduced_stages = input.reduced_stages;
    layout.reduced_n = input.retained_count;
    std::vector<int> reduced_index(static_cast<std::size_t>(input.n), -1);
    for (int index = 0; index < input.retained_count; ++index)
    {
        const int original = input.retained_original[index];
        const int stage = input.retained_stage[index];
        if (original < 0 || original >= input.n || reduced_index[original] >= 0 || stage < -1 ||
            stage >= input.reduced_stages)
            throw BuildError(
                SchurComponentLayoutStatus::kInvalidRetainedSet, "invalid or duplicate retained row", original);
        if ((input.stage_of_row[original] < 0) != (stage < 0))
            throw BuildError(
                SchurComponentLayoutStatus::kInvalidRetainedSet, "border/chain retained-stage mismatch", original);
        reduced_index[original] = index;
        layout.reduced_stage.push_back(stage);
    }
    for (int row = 0; row < input.n; ++row)
    {
        if (input.stage_of_row[row] < 0 && reduced_index[row] < 0)
            throw BuildError(SchurComponentLayoutStatus::kInvalidRetainedSet, "every border row must be retained", row);
    }

    const std::size_t square = checked_product(
        static_cast<std::size_t>(layout.reduced_n), static_cast<std::size_t>(layout.reduced_n), "reduced pair map");
    std::vector<int> pair_position(square, -1);
    layout.reduced_rows.assign(static_cast<std::size_t>(layout.reduced_n) + 1, 0);
    for (int row = 0; row < layout.reduced_n; ++row)
    {
        for (int column = row; column < layout.reduced_n; ++column)
        {
            const int row_stage = layout.reduced_stage[row];
            const int column_stage = layout.reduced_stage[column];
            if (row_stage >= 0 && column_stage >= 0 && std::abs(row_stage - column_stage) > 1)
                continue;
            const int position = append_index(layout.reduced_columns.size(), "reduced CSR nnz");
            layout.reduced_columns.push_back(column);
            pair_position[static_cast<std::size_t>(row) * layout.reduced_n + column] = position;
        }
        layout.reduced_rows[row + 1] = checked_size(layout.reduced_columns.size(), "reduced CSR nnz");
    }

    std::vector<int> parent(static_cast<std::size_t>(input.n), -1);
    for (int original = 0; original < input.n; ++original)
    {
        if (input.stage_of_row[original] >= 0 && reduced_index[original] < 0)
            parent[original] = original;
    }
    auto find_root = [&](int value)
    {
        int root = value;
        while (parent[root] != root)
            root = parent[root];
        while (parent[value] != value)
        {
            const int next = parent[value];
            parent[value] = root;
            value = next;
        }
        return root;
    };
    auto join = [&](int lhs, int rhs)
    {
        int lhs_root = find_root(lhs);
        int rhs_root = find_root(rhs);
        if (lhs_root != rhs_root)
            parent[std::max(lhs_root, rhs_root)] = std::min(lhs_root, rhs_root);
    };
    for (int row = 0; row < input.n; ++row)
    {
        if (parent[row] < 0)
            continue;
        for (int p = input.upper_row_ptr[row]; p < input.upper_row_ptr[row + 1]; ++p)
        {
            const int column = input.upper_col_ind[p];
            if (parent[column] >= 0 && column != row)
                join(row, column);
        }
    }

    std::vector<int> root_to_block(static_cast<std::size_t>(input.n), -1);
    std::vector<int> interior_block(static_cast<std::size_t>(input.n), -1);
    std::vector<int> interior_local(static_cast<std::size_t>(input.n), -1);
    for (int original = 0; original < input.n; ++original)
    {
        if (parent[original] < 0)
            continue;
        const int root = find_root(original);
        int &block_index = root_to_block[root];
        if (block_index < 0)
        {
            block_index = append_index(layout.blocks.size(), "local components");
            layout.blocks.emplace_back();
        }
        SchurComponentBlock &block = layout.blocks[block_index];
        interior_block[original] = block_index;
        interior_local[original] = append_index(block.interior_original.size(), "component rows");
        block.interior_original.push_back(original);
    }
    if (layout.blocks.empty())
        throw BuildError(SchurComponentLayoutStatus::kEmptyInterior, "separator leaves no interior components");

    std::size_t interior_nnz = 0;
    auto classify_entry = [&](int row, int p)
    {
        const int column = input.upper_col_ind[p];
        const int rr = reduced_index[row];
        const int rc = reduced_index[column];
        const int ir = interior_local[row];
        const int ic = interior_local[column];
        if (rr >= 0 && rc >= 0)
        {
            const int reduced_row = std::min(rr, rc);
            const int reduced_column = std::max(rr, rc);
            const int target = pair_position[static_cast<std::size_t>(reduced_row) * layout.reduced_n + reduced_column];
            if (target < 0)
                throw BuildError(
                    SchurComponentLayoutStatus::kNonChainFill, "H_RR entry lies outside chain envelope", row, column);
            layout.d_sources.push_back(p);
            layout.d_destinations.push_back(target);
        }
        else if (ir >= 0 && ic >= 0)
        {
            const int component = interior_block[row];
            if (component != interior_block[column])
                throw BuildError(SchurComponentLayoutStatus::kNonChainFill,
                                 "interior edge crosses components",
                                 row,
                                 column,
                                 component);
            ++interior_nnz;
        }
    };

    std::vector<std::vector<std::uint8_t>> front_masks(layout.blocks.size());
    for (auto &mask : front_masks)
        mask.assign(static_cast<std::size_t>(layout.reduced_n), 0);
    for (int row = 0; row < input.n; ++row)
    {
        for (int p = input.upper_row_ptr[row]; p < input.upper_row_ptr[row + 1]; ++p)
        {
            const int column = input.upper_col_ind[p];
            const int reduced_row = reduced_index[row];
            const int reduced_column = reduced_index[column];
            const bool row_interior = interior_local[row] >= 0;
            const bool column_interior = interior_local[column] >= 0;
            if (row_interior && column_interior && interior_block[row] != interior_block[column])
                throw BuildError(SchurComponentLayoutStatus::kNonChainFill,
                                 "interior edge crosses connected components",
                                 row,
                                 column,
                                 interior_block[row]);
            if (row_interior && reduced_column >= 0)
                front_masks[interior_block[row]][reduced_column] = 1;
            if (column_interior && reduced_row >= 0)
                front_masks[interior_block[column]][reduced_row] = 1;
            classify_entry(row, p);
        }
    }

    std::vector<std::vector<int>> front_columns(layout.blocks.size(),
                                                std::vector<int>(static_cast<std::size_t>(layout.reduced_n), -1));
    for (std::size_t component = 0; component < layout.blocks.size(); ++component)
    {
        SchurComponentBlock &block = layout.blocks[component];
        block.n = checked_size(block.interior_original.size(), "component rows");
        for (int reduced = 0; reduced < layout.reduced_n; ++reduced)
        {
            if (front_masks[component][reduced])
            {
                front_columns[component][reduced] = append_index(block.front_reduced.size(), "local front columns");
                block.front_reduced.push_back(reduced);
            }
        }
        block.f = checked_size(block.front_reduced.size(), "local front columns");
    }

    int row_offset = 0;
    int nnz_offset = 0;
    int g_offset = 0;
    /* A component holds its rows in ascending order, so filtering the sorted rows of the source gives its CSR. */
    layout.a_columns.reserve(interior_nnz);
    layout.a_sources.reserve(interior_nnz);
    layout.a_rows.reserve(static_cast<std::size_t>(input.n) + layout.blocks.size());
    for (std::size_t component = 0; component < layout.blocks.size(); ++component)
    {
        SchurComponentBlock &block = layout.blocks[component];
        block.row_offset = row_offset;
        block.nnz_offset = nnz_offset;
        block.g_offset = g_offset;
        layout.a_rows.push_back(0);
        int local_nnz = 0;
        for (int local_row = 0; local_row < block.n; ++local_row)
        {
            bool diagonal = false;
            int previous = local_row - 1;
            auto append_entry = [&](int column, int source)
            {
                if (column < local_row || column <= previous)
                    throw BuildError(SchurComponentLayoutStatus::kInvalidCsr,
                                     "invalid local upper CSR ordering",
                                     local_row,
                                     column,
                                     static_cast<int>(component));
                previous = column;
                diagonal = diagonal || column == local_row;
                layout.a_columns.push_back(column);
                layout.a_sources.push_back(source);
                local_nnz = checked_add(local_nnz, 1, "local CSR nnz");
            };
            const int original = block.interior_original[local_row];
            for (int p = input.upper_row_ptr[original]; p < input.upper_row_ptr[original + 1]; ++p)
            {
                const int column = input.upper_col_ind[p];
                if (interior_local[column] >= 0)
                    append_entry(interior_local[column], p);
            }
            if (!diagonal)
                throw BuildError(SchurComponentLayoutStatus::kInvalidCsr,
                                 "local interior row lacks a diagonal",
                                 local_row,
                                 -1,
                                 static_cast<int>(component));
            layout.a_rows.push_back(local_nnz);
        }
        layout.batch_nnz.push_back(local_nnz);
        const int solve_columns = std::max(1, block.f);
        row_offset = checked_add(row_offset, checked_add(block.n, 1, "local CSR rows"), "batched CSR row offsets");
        nnz_offset = checked_add(nnz_offset, local_nnz, "batched CSR nnz offsets");
        g_offset = checked_add(g_offset, checked_product(block.n, solve_columns, "local G size"), "batched G offsets");
    }
    layout.total_g = static_cast<std::size_t>(g_offset);

    for (int row = 0; row < input.n; ++row)
    {
        for (int p = input.upper_row_ptr[row]; p < input.upper_row_ptr[row + 1]; ++p)
        {
            const int column = input.upper_col_ind[p];
            const int rr = reduced_index[row];
            const int rc = reduced_index[column];
            const int ir = interior_local[row];
            const int ic = interior_local[column];
            if (ir >= 0 && rc >= 0)
            {
                const int component = interior_block[row];
                const SchurComponentBlock &block = layout.blocks[component];
                const int front = front_columns[component][rc];
                layout.g_sources.push_back(p);
                layout.g_destinations.push_back(
                    checked_add(block.g_offset,
                                checked_add(checked_product(front, block.n, "local G index"), ir, "local G index"),
                                "batched G index"));
            }
            else if (ic >= 0 && rr >= 0)
            {
                const int component = interior_block[column];
                const SchurComponentBlock &block = layout.blocks[component];
                const int front = front_columns[component][rr];
                layout.g_sources.push_back(p);
                layout.g_destinations.push_back(
                    checked_add(block.g_offset,
                                checked_add(checked_product(front, block.n, "local G index"), ic, "local G index"),
                                "batched G index"));
            }
        }
    }

    for (SchurComponentBlock &block : layout.blocks)
    {
        block.correction_begin = checked_size(layout.correction_targets.size(), "local corrections");
        for (int a = 0; a < block.f; ++a)
        {
            for (int b = a; b < block.f; ++b)
            {
                const int reduced_a = block.front_reduced[a];
                const int reduced_b = block.front_reduced[b];
                const int row = std::min(reduced_a, reduced_b);
                const int column = std::max(reduced_a, reduced_b);
                const int target = pair_position[static_cast<std::size_t>(row) * layout.reduced_n + column];
                if (target < 0)
                    throw BuildError(SchurComponentLayoutStatus::kNonChainFill,
                                     "local Schur fill lies outside chain envelope",
                                     row,
                                     column);
                layout.correction_targets.push_back(target);
            }
        }
        block.correction_end = checked_size(layout.correction_targets.size(), "local corrections");
    }
    return layout;
}

} /* namespace component_layout_detail */

inline SchurComponentLayoutStatus build_schur_component_layout(const SchurComponentLayoutInput &input,
                                                               SchurComponentLayout *output,
                                                               SchurComponentLayoutError *error = nullptr) noexcept
{
    if (output)
        *output = SchurComponentLayout{};
    if (error)
        *error = SchurComponentLayoutError{};
    if (output == nullptr)
    {
        if (error)
        {
            error->status = SchurComponentLayoutStatus::kInvalidArgument;
            error->message = "output is null";
        }
        return SchurComponentLayoutStatus::kInvalidArgument;
    }
    try
    {
        *output = component_layout_detail::build(input);
        return SchurComponentLayoutStatus::kOk;
    }
    catch (const component_layout_detail::BuildError &failure)
    {
        if (error)
        {
            error->status = failure.status;
            error->message = failure.what();
            error->row = failure.row;
            error->column = failure.column;
            error->component = failure.component;
        }
        return failure.status;
    }
    catch (const std::bad_alloc &)
    {
        if (error)
        {
            error->status = SchurComponentLayoutStatus::kOutOfMemory;
            error->message = "layout allocation failed";
        }
        return SchurComponentLayoutStatus::kOutOfMemory;
    }
    catch (...)
    {
        if (error)
        {
            error->status = SchurComponentLayoutStatus::kInvalidArgument;
            error->message = "unexpected layout construction failure";
        }
        return SchurComponentLayoutStatus::kInvalidArgument;
    }
}

} /* namespace chainsdp */
