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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace chainsdp
{

/* Host-side structural description of a stage-chain Schur pattern. Edge e joins
 * stages e and e+1; its rows are
 *   edge_left_rows [edge_left_offsets[e]  .. edge_left_offsets[e+1])
 *   edge_right_rows[edge_right_offsets[e] .. edge_right_offsets[e+1]),
 * sorted by original Schur row, each row once per side. `left_port_mask` and
 * `right_port_mask` are O(1) membership tests. Border rows (stage_of_row[row] ==
 * -1) and their couplings are excluded from the chain test. */
struct SchurEdgePorts
{
    int num_rows = 0;
    int num_stages = 0;

    std::vector<int> edge_left_offsets;
    std::vector<int> edge_left_rows;
    std::vector<int> edge_right_offsets;
    std::vector<int> edge_right_rows;

    std::vector<int> border_rows;
    std::vector<std::uint8_t> left_port_mask;
    std::vector<std::uint8_t> right_port_mask;
    std::vector<std::uint8_t> border_mask;

    std::size_t adjacent_nnz = 0;
    std::size_t border_touch_nnz = 0;
    std::size_t long_range_nnz = 0;

    struct Coupling
    {
        int row = -1;
        int col = -1;
        int row_stage = -1;
        int col_stage = -1;
    };
    Coupling first_long_range;

    int num_edges() const
    {
        return num_stages > 0 ? num_stages - 1 : 0;
    }

    int left_port_count(int edge) const
    {
        if (edge < 0 || edge >= num_edges() || edge_left_offsets.size() != static_cast<std::size_t>(num_stages))
            return 0;
        return edge_left_offsets[edge + 1] - edge_left_offsets[edge];
    }

    int right_port_count(int edge) const
    {
        if (edge < 0 || edge >= num_edges() || edge_right_offsets.size() != static_cast<std::size_t>(num_stages))
            return 0;
        return edge_right_offsets[edge + 1] - edge_right_offsets[edge];
    }

    bool exact_stage_chain() const
    {
        return long_range_nnz == 0;
    }
};

enum class SchurEdgePortStatus
{
    kOk = 0,
    kInvalidArgument,
    kInvalidStage,
    kInvalidRowPointer,
    kInvalidColumn,
    kNotUpperCsr,
};

struct SchurEdgePortError
{
    SchurEdgePortStatus status = SchurEdgePortStatus::kOk;
    int row = -1;
    int position = -1;
    int column = -1;
    int stage = -1;
};

inline const char *schur_edge_port_status_string(SchurEdgePortStatus status)
{
    switch (status)
    {
        case SchurEdgePortStatus::kOk:
            return "ok";
        case SchurEdgePortStatus::kInvalidArgument:
            return "invalid argument";
        case SchurEdgePortStatus::kInvalidStage:
            return "invalid stage metadata";
        case SchurEdgePortStatus::kInvalidRowPointer:
            return "invalid CSR row pointer";
        case SchurEdgePortStatus::kInvalidColumn:
            return "invalid CSR column";
        case SchurEdgePortStatus::kNotUpperCsr:
            return "CSR entry is below the diagonal";
    }
    return "unknown";
}

/* Select every endpoint of an adjacent-stage structural nonzero in an upper CSR
 * Schur pattern. Value-independent and without permutation: the indices are
 * original constraint indices, rows need not be stage-sorted and the two
 * endpoints may come in either row order. Long-range non-border entries are
 * counted in `long_range_nnz` with status kOk; exact_stage_chain() checks for an
 * exact block-tridiagonal structure. */
inline SchurEdgePortStatus select_schur_edge_ports(int num_rows,
                                                   int num_stages,
                                                   const int *stage_of_row,
                                                   int nnz,
                                                   const int *upper_row_ptr,
                                                   const int *upper_col_ind,
                                                   SchurEdgePorts *out,
                                                   SchurEdgePortError *error = nullptr)
{
    if (out)
        *out = SchurEdgePorts{};
    if (error)
        *error = SchurEdgePortError{};

    auto fail = [&](SchurEdgePortStatus status, int row, int position, int column, int stage)
    {
        if (error)
        {
            error->status = status;
            error->row = row;
            error->position = position;
            error->column = column;
            error->stage = stage;
        }
        return status;
    };

    if (!out || num_rows < 0 || num_stages <= 0 || nnz < 0 || !upper_row_ptr || (num_rows > 0 && !stage_of_row) ||
        (nnz > 0 && !upper_col_ind))
    {
        return fail(SchurEdgePortStatus::kInvalidArgument, -1, -1, -1, -1);
    }

    if (upper_row_ptr[0] != 0 || upper_row_ptr[num_rows] != nnz)
    {
        return fail(SchurEdgePortStatus::kInvalidRowPointer, -1, -1, -1, -1);
    }
    for (int row = 0; row < num_rows; ++row)
    {
        if (upper_row_ptr[row] < 0 || upper_row_ptr[row] > upper_row_ptr[row + 1] || upper_row_ptr[row + 1] > nnz)
        {
            return fail(SchurEdgePortStatus::kInvalidRowPointer, row, -1, -1, -1);
        }
    }

    out->num_rows = num_rows;
    out->num_stages = num_stages;
    out->left_port_mask.assign(static_cast<std::size_t>(num_rows), 0);
    out->right_port_mask.assign(static_cast<std::size_t>(num_rows), 0);
    out->border_mask.assign(static_cast<std::size_t>(num_rows), 0);

    for (int row = 0; row < num_rows; ++row)
    {
        const int stage = stage_of_row[row];
        if (stage < -1 || stage >= num_stages)
        {
            *out = SchurEdgePorts{};
            return fail(SchurEdgePortStatus::kInvalidStage, row, -1, -1, stage);
        }
        if (stage == -1)
        {
            out->border_rows.push_back(row);
            out->border_mask[row] = 1;
        }
    }

    for (int row = 0; row < num_rows; ++row)
    {
        for (int position = upper_row_ptr[row]; position < upper_row_ptr[row + 1]; ++position)
        {
            const int col = upper_col_ind[position];
            if (col < 0 || col >= num_rows)
            {
                *out = SchurEdgePorts{};
                return fail(SchurEdgePortStatus::kInvalidColumn, row, position, col, -1);
            }
            if (col < row)
            {
                *out = SchurEdgePorts{};
                return fail(SchurEdgePortStatus::kNotUpperCsr, row, position, col, -1);
            }

            const int row_stage = stage_of_row[row];
            const int col_stage = stage_of_row[col];
            if (row_stage < 0 || col_stage < 0)
            {
                ++out->border_touch_nnz;
                continue;
            }

            const int distance = row_stage > col_stage ? row_stage - col_stage : col_stage - row_stage;
            if (distance == 0)
                continue;
            if (distance > 1)
            {
                if (out->long_range_nnz == 0)
                {
                    out->first_long_range = SchurEdgePorts::Coupling{row, col, row_stage, col_stage};
                }
                ++out->long_range_nnz;
                continue;
            }

            ++out->adjacent_nnz;
            const int left_row = row_stage < col_stage ? row : col;
            const int right_row = row_stage < col_stage ? col : row;
            out->left_port_mask[left_row] = 1;
            out->right_port_mask[right_row] = 1;
        }
    }

    /* One count slot per edge plus the terminal prefix-sum slot.  Since there
     * are num_stages-1 edges, both offset arrays have num_stages entries. */
    out->edge_left_offsets.assign(static_cast<std::size_t>(num_stages), 0);
    out->edge_right_offsets.assign(static_cast<std::size_t>(num_stages), 0);
    for (int row = 0; row < num_rows; ++row)
    {
        if (out->left_port_mask[row])
        {
            const int edge = stage_of_row[row];
            ++out->edge_left_offsets[edge + 1];
        }
        if (out->right_port_mask[row])
        {
            const int edge = stage_of_row[row] - 1;
            ++out->edge_right_offsets[edge + 1];
        }
    }
    for (int edge = 0; edge < num_stages - 1; ++edge)
    {
        out->edge_left_offsets[edge + 1] += out->edge_left_offsets[edge];
        out->edge_right_offsets[edge + 1] += out->edge_right_offsets[edge];
    }

    out->edge_left_rows.resize(static_cast<std::size_t>(out->edge_left_offsets.back()));
    out->edge_right_rows.resize(static_cast<std::size_t>(out->edge_right_offsets.back()));
    std::vector<int> left_cursor = out->edge_left_offsets;
    std::vector<int> right_cursor = out->edge_right_offsets;
    for (int row = 0; row < num_rows; ++row)
    {
        if (out->left_port_mask[row])
        {
            const int edge = stage_of_row[row];
            out->edge_left_rows[left_cursor[edge]++] = row;
        }
        if (out->right_port_mask[row])
        {
            const int edge = stage_of_row[row] - 1;
            out->edge_right_rows[right_cursor[edge]++] = row;
        }
    }
    return SchurEdgePortStatus::kOk;
}

} /* namespace chainsdp */
