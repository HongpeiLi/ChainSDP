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

#include "parameters.h"
#include "schur_edge_ports.hpp"
#include "schur_setup_parallel.hpp"
#include "schur_upper_csr.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>
#include <vector>

namespace chainsdp
{

/* A structural nested-dissection separator for a stage-chain Schur pattern. In
 * each physical stage, the rows touching the previous stage (incoming terminals)
 * and the next stage (outgoing terminals) are separated by a deterministic
 * unit-capacity minimum vertex cut inside each same-stage connected component.
 * Eliminating the other non-border rows is legal only when each eliminated
 * component touches cut rows of at most two adjacent physical stages.
 * `rows` excludes the border rows, which callers keep as well; `stage_sizes` is
 * compact, its entry zero belonging to `physical_stage_offset`. */
struct SchurStageSeparator
{
    std::vector<int> rows;
    std::vector<std::uint8_t> mask;
    std::vector<int> stage_sizes;
    int physical_stage_offset = 0;
    int reduced_stages = 0;
    int maximum_fill_stage_gap = 0;
};

enum class SchurStageSeparatorStatus
{
    kOk = 0,
    kInvalidArgument,
    kNoSeparator,
    kFlowFailure,
    kEmptyStage,
    kNonChainFill,
};

inline const char *schur_stage_separator_status_string(SchurStageSeparatorStatus status)
{
    switch (status)
    {
        case SchurStageSeparatorStatus::kOk:
            return "ok";
        case SchurStageSeparatorStatus::kInvalidArgument:
            return "invalid argument";
        case SchurStageSeparatorStatus::kNoSeparator:
            return "no separator";
        case SchurStageSeparatorStatus::kFlowFailure:
            return "minimum-flow failure";
        case SchurStageSeparatorStatus::kEmptyStage:
            return "non-contiguous separator stages";
        case SchurStageSeparatorStatus::kNonChainFill:
            return "elimination creates non-chain fill";
    }
    return "unknown";
}

namespace stage_separator_detail
{

/* The neighbors of each row in ascending order, in one array. */
class StageAdjacency
{
  public:
    explicit StageAdjacency(const std::vector<std::size_t> &degrees) : offsets_(degrees.size() + 1, 0)
    {
        for (std::size_t row = 0; row < degrees.size(); ++row)
        {
            if (degrees[row] > neighbors_.max_size() - offsets_[row])
                throw std::length_error("stage adjacency exceeds vector capacity");
            offsets_[row + 1] = offsets_[row] + degrees[row];
        }
        neighbors_.resize(offsets_.back());
    }

    void fill(int num_rows, const int *upper_row_ptr, const int *upper_col_ind)
    {
        std::vector<std::size_t> next = offsets_;
        for (int row = 0; row < num_rows; ++row)
        {
            for (int p = upper_row_ptr[row]; p < upper_row_ptr[row + 1]; ++p)
            {
                const int column = upper_col_ind[p];
                if (column != row)
                {
                    neighbors_[next[row]++] = column;
                    neighbors_[next[column]++] = row;
                }
            }
        }
    }

    struct Row
    {
        std::vector<int>::const_iterator first, last;
        std::vector<int>::const_iterator begin() const
        {
            return first;
        }
        std::vector<int>::const_iterator end() const
        {
            return last;
        }
    };
    Row operator[](std::size_t row) const
    {
        return {neighbors_.begin() + offsets_[row], neighbors_.begin() + offsets_[row + 1]};
    }

  private:
    std::vector<std::size_t> offsets_;
    std::vector<int> neighbors_;
};

struct FlowEdge
{
    int to = -1;
    int reverse = -1;
    int capacity = 0;
};

class DeterministicDinic
{
  public:
    explicit DeterministicDinic(int nodes)
        : graph_(static_cast<std::size_t>(nodes)), level_(static_cast<std::size_t>(nodes), -1),
          cursor_(static_cast<std::size_t>(nodes), 0)
    {
    }

    void reserve_degrees(const std::vector<std::size_t> &degrees)
    {
        for (std::size_t node = 0; node < graph_.size(); ++node)
            graph_[node].reserve(degrees[node]);
    }

    void add_edge(int from, int to, int capacity)
    {
        const int from_reverse = static_cast<int>(graph_[to].size());
        const int to_reverse = static_cast<int>(graph_[from].size());
        graph_[from].push_back(FlowEdge{to, from_reverse, capacity});
        graph_[to].push_back(FlowEdge{from, to_reverse, 0});
    }

    int maximum_flow(int source, int sink, int limit)
    {
        int flow = 0;
        while (flow < limit && build_levels(source, sink))
        {
            std::fill(cursor_.begin(), cursor_.end(), 0);
            while (flow < limit)
            {
                const int pushed = send(source, sink, limit - flow);
                if (pushed == 0)
                    break;
                flow += pushed;
            }
        }
        return flow;
    }

    std::vector<std::uint8_t> reachable(int source) const
    {
        std::vector<std::uint8_t> seen(graph_.size(), 0);
        std::queue<int> pending;
        seen[source] = 1;
        pending.push(source);
        while (!pending.empty())
        {
            const int node = pending.front();
            pending.pop();
            for (const FlowEdge &edge : graph_[node])
            {
                if (edge.capacity <= 0 || seen[edge.to])
                    continue;
                seen[edge.to] = 1;
                pending.push(edge.to);
            }
        }
        return seen;
    }

  private:
    bool build_levels(int source, int sink)
    {
        std::fill(level_.begin(), level_.end(), -1);
        std::queue<int> pending;
        level_[source] = 0;
        pending.push(source);
        while (!pending.empty())
        {
            const int node = pending.front();
            pending.pop();
            for (const FlowEdge &edge : graph_[node])
            {
                if (edge.capacity <= 0 || level_[edge.to] >= 0)
                    continue;
                level_[edge.to] = level_[node] + 1;
                pending.push(edge.to);
            }
        }
        return level_[sink] >= 0;
    }

    int send(int node, int sink, int amount)
    {
        if (node == sink)
            return amount;
        int &next = cursor_[node];
        while (next < static_cast<int>(graph_[node].size()))
        {
            FlowEdge &edge = graph_[node][next];
            if (edge.capacity > 0 && level_[edge.to] == level_[node] + 1)
            {
                const int pushed = send(edge.to, sink, std::min(amount, edge.capacity));
                if (pushed > 0)
                {
                    edge.capacity -= pushed;
                    graph_[edge.to][edge.reverse].capacity += pushed;
                    return pushed;
                }
            }
            ++next;
        }
        return 0;
    }

    std::vector<std::vector<FlowEdge>> graph_;
    std::vector<int> level_;
    std::vector<int> cursor_;
};

inline bool minimum_vertex_cut(const std::vector<int> &component,
                               const StageAdjacency &adjacency,
                               const std::vector<std::uint8_t> &incoming,
                               const std::vector<std::uint8_t> &outgoing,
                               std::vector<int> *global_to_local,
                               std::vector<int> *cut_rows)
{
    if (component.empty() || global_to_local == nullptr || cut_rows == nullptr)
        return false;
    const int count = static_cast<int>(component.size());
    if (count > (std::numeric_limits<int>::max() - 2) / 2)
        return false;
    const int source = 2 * count;
    const int sink = source + 1;
    const int infinity = count + 1;
    DeterministicDinic flow(sink + 1);

    /* A worker may continue with another stage after an allocation failure.
     * Clear every installed index on both ordinary and exceptional exits;
     * otherwise a later stage could mistake a cross-stage neighbor for local. */
    struct LocalMapReset
    {
        const std::vector<int> &component;
        std::vector<int> *map;
        ~LocalMapReset() noexcept
        {
            for (int global : component)
                (*map)[global] = -1;
        }
    } reset{component, global_to_local};

    for (int local = 0; local < count; ++local)
        (*global_to_local)[component[local]] = local;
    std::vector<std::size_t> degrees(static_cast<std::size_t>(sink) + 1, 0);
    auto count_edge = [&](int from, int to)
    {
        ++degrees[from];
        ++degrees[to];
    };
    for (int local = 0; local < count; ++local)
    {
        const int global = component[local];
        count_edge(2 * local, 2 * local + 1);
        if (incoming[global])
            count_edge(source, 2 * local);
        if (outgoing[global])
            count_edge(2 * local + 1, sink);
        for (int neighbor : adjacency[global])
        {
            const int neighbor_local = (*global_to_local)[neighbor];
            if (neighbor_local >= 0)
                count_edge(2 * local + 1, 2 * neighbor_local);
        }
    }
    flow.reserve_degrees(degrees);
    for (int local = 0; local < count; ++local)
    {
        const int global = component[local];
        flow.add_edge(2 * local, 2 * local + 1, 1);
        if (incoming[global])
            flow.add_edge(source, 2 * local, infinity);
        if (outgoing[global])
            flow.add_edge(2 * local + 1, sink, infinity);
        for (int neighbor : adjacency[global])
        {
            const int neighbor_local = (*global_to_local)[neighbor];
            if (neighbor_local >= 0)
                flow.add_edge(2 * local + 1, 2 * neighbor_local, infinity);
        }
    }

    const int value = flow.maximum_flow(source, sink, infinity);
    const std::vector<std::uint8_t> reachable = flow.reachable(source);
    const std::size_t old_size = cut_rows->size();
    for (int local = 0; local < count; ++local)
    {
        if (reachable[2 * local] && !reachable[2 * local + 1])
            cut_rows->push_back(component[local]);
    }
    return value < infinity && value == static_cast<int>(cut_rows->size() - old_size);
}

inline SchurStageSeparatorStatus select_minimum(int num_rows,
                                                int num_stages,
                                                const int *stage_of_row,
                                                const SchurEdgePorts &ports,
                                                const StageAdjacency &adjacency,
                                                SchurStageSeparator *out)
{
    std::vector<std::vector<int>> stage_rows(static_cast<std::size_t>(num_stages));
    for (int row = 0; row < num_rows; ++row)
    {
        const int stage = stage_of_row[row];
        if (stage >= 0)
            stage_rows[stage].push_back(row);
    }

    std::vector<std::uint8_t> seen(static_cast<std::size_t>(num_rows), 0);
    std::vector<int> cut_rows;
    const int workers = setup_parallel_detail::worker_count(static_cast<std::size_t>(num_stages - 2));
    std::vector<std::vector<int>> local_maps(static_cast<std::size_t>(workers),
                                             std::vector<int>(static_cast<std::size_t>(num_rows), -1));
    std::vector<std::vector<int>> stage_cuts(static_cast<std::size_t>(num_stages));
    std::vector<SchurStageSeparatorStatus> stage_status(static_cast<std::size_t>(num_stages),
                                                        SchurStageSeparatorStatus::kOk);
    setup_parallel_detail::for_each(static_cast<std::size_t>(num_stages - 2),
                                    [&](int worker, std::size_t stage_index)
                                    {
                                        const int stage = static_cast<int>(stage_index) + 1;
                                        std::vector<int> &global_to_local = local_maps[worker];
                                        std::vector<int> pending;
                                        std::vector<int> component;
                                        for (int seed : stage_rows[stage])
                                        {
                                            if (seen[seed])
                                                continue;
                                            pending.clear();
                                            component.clear();
                                            pending.push_back(seed);
                                            seen[seed] = 1;
                                            bool has_incoming = false;
                                            bool has_outgoing = false;
                                            for (std::size_t cursor = 0; cursor < pending.size(); ++cursor)
                                            {
                                                const int row = pending[cursor];
                                                component.push_back(row);
                                                has_incoming = has_incoming || ports.right_port_mask[row] != 0;
                                                has_outgoing = has_outgoing || ports.left_port_mask[row] != 0;
                                                for (int neighbor : adjacency[row])
                                                {
                                                    if (stage_of_row[neighbor] != stage || seen[neighbor])
                                                        continue;
                                                    seen[neighbor] = 1;
                                                    pending.push_back(neighbor);
                                                }
                                            }
                                            if (has_incoming && has_outgoing &&
                                                !minimum_vertex_cut(component,
                                                                    adjacency,
                                                                    ports.right_port_mask,
                                                                    ports.left_port_mask,
                                                                    &global_to_local,
                                                                    &stage_cuts[stage]))
                                            {
                                                stage_status[stage] = SchurStageSeparatorStatus::kFlowFailure;
                                                return;
                                            }
                                        }
                                    });
    for (int stage = 1; stage + 1 < num_stages; ++stage)
    {
        if (stage_status[stage] != SchurStageSeparatorStatus::kOk)
            return stage_status[stage];
        cut_rows.insert(cut_rows.end(), stage_cuts[stage].begin(), stage_cuts[stage].end());
    }
    if (cut_rows.empty())
        return SchurStageSeparatorStatus::kNoSeparator;

    std::sort(cut_rows.begin(), cut_rows.end());
    if (std::adjacent_find(cut_rows.begin(), cut_rows.end()) != cut_rows.end())
        return SchurStageSeparatorStatus::kFlowFailure;

    out->mask.assign(static_cast<std::size_t>(num_rows), 0);
    std::vector<int> physical_stage_sizes(static_cast<std::size_t>(num_stages), 0);
    int first_stage = num_stages;
    int last_stage = -1;
    for (int row : cut_rows)
    {
        out->mask[row] = 1;
        const int stage = stage_of_row[row];
        ++physical_stage_sizes[stage];
        first_stage = std::min(first_stage, stage);
        last_stage = std::max(last_stage, stage);
    }
    if (first_stage < 0 || last_stage < first_stage)
        return SchurStageSeparatorStatus::kNoSeparator;
    for (int stage = first_stage; stage <= last_stage; ++stage)
    {
        if (physical_stage_sizes[stage] == 0)
            return SchurStageSeparatorStatus::kEmptyStage;
    }

    /* Symbolically eliminate each non-separator core component.  Its boundary
     * becomes a clique, so a boundary stage span above one would create an
     * illegal long-range block in the reduced Schur matrix. */
    std::fill(seen.begin(), seen.end(), 0);
    std::vector<int> pending;
    int maximum_gap = 0;
    for (int seed = 0; seed < num_rows; ++seed)
    {
        if (stage_of_row[seed] < 0 || out->mask[seed] || seen[seed])
            continue;
        pending.clear();
        pending.push_back(seed);
        seen[seed] = 1;
        int minimum_boundary_stage = num_stages;
        int maximum_boundary_stage = -1;
        for (std::size_t cursor = 0; cursor < pending.size(); ++cursor)
        {
            const int row = pending[cursor];
            for (int neighbor : adjacency[row])
            {
                if (stage_of_row[neighbor] < 0)
                    continue;
                if (out->mask[neighbor])
                {
                    minimum_boundary_stage = std::min(minimum_boundary_stage, stage_of_row[neighbor]);
                    maximum_boundary_stage = std::max(maximum_boundary_stage, stage_of_row[neighbor]);
                }
                else if (!seen[neighbor])
                {
                    seen[neighbor] = 1;
                    pending.push_back(neighbor);
                }
            }
        }
        if (maximum_boundary_stage >= 0)
        {
            const int gap = maximum_boundary_stage - minimum_boundary_stage;
            maximum_gap = std::max(maximum_gap, gap);
            if (gap > 1)
                return SchurStageSeparatorStatus::kNonChainFill;
        }
    }

    out->rows = std::move(cut_rows);
    out->physical_stage_offset = first_stage;
    out->reduced_stages = last_stage - first_stage + 1;
    out->maximum_fill_stage_gap = maximum_gap;
    out->stage_sizes.assign(physical_stage_sizes.begin() + first_stage, physical_stage_sizes.begin() + last_stage + 1);
    return SchurStageSeparatorStatus::kOk;
}

/* Remove the dead rows of a separator `base` (normally the minimum separator
 * above): a row that arrives from the previous interior component but does not
 * continue into a later one is eliminated with that interior. The result is kept only
 * after symbolically eliminating the whole complement again shows that every
 * fill clique touches at most two adjacent retained stages, so a wrong guess
 * is rejected and never changes the reduced operator. The last physical cut
 * may vanish, so callers use `physical_stage_offset` and `reduced_stages`. */
inline SchurStageSeparatorStatus prune_dead(int num_rows,
                                            int num_stages,
                                            const int *stage_of_row,
                                            const StageAdjacency &adjacency,
                                            const SchurStageSeparator &base,
                                            SchurStageSeparator *out)
{
    std::vector<std::uint8_t> seen(static_cast<std::size_t>(num_rows), 0);
    std::vector<std::uint8_t> carry_mask(static_cast<std::size_t>(num_rows), 0);
    std::vector<int> boundary_stamp(static_cast<std::size_t>(num_rows), -1);
    std::vector<int> pending;
    std::vector<int> boundary;
    int component_id = 0;
    for (int seed = 0; seed < num_rows; ++seed)
    {
        if (stage_of_row[seed] < 0 || base.mask[seed] || seen[seed])
            continue;
        pending.clear();
        boundary.clear();
        pending.push_back(seed);
        seen[seed] = 1;
        int minimum_boundary_stage = num_stages;
        int maximum_boundary_stage = -1;
        for (std::size_t cursor = 0; cursor < pending.size(); ++cursor)
        {
            const int row = pending[cursor];
            for (int neighbor : adjacency[row])
            {
                if (stage_of_row[neighbor] < 0)
                    continue;
                if (base.mask[neighbor])
                {
                    if (boundary_stamp[neighbor] != component_id)
                    {
                        boundary_stamp[neighbor] = component_id;
                        boundary.push_back(neighbor);
                    }
                    minimum_boundary_stage = std::min(minimum_boundary_stage, stage_of_row[neighbor]);
                    maximum_boundary_stage = std::max(maximum_boundary_stage, stage_of_row[neighbor]);
                }
                else if (!seen[neighbor])
                {
                    seen[neighbor] = 1;
                    pending.push_back(neighbor);
                }
            }
        }
        ++component_id;
        if (maximum_boundary_stage < 0)
            continue;
        if (maximum_boundary_stage - minimum_boundary_stage > 1)
            return SchurStageSeparatorStatus::kNonChainFill;
        if (maximum_boundary_stage == minimum_boundary_stage)
            continue;
        for (int row : boundary)
        {
            if (stage_of_row[row] == minimum_boundary_stage)
                carry_mask[row] = 1;
        }
    }

    std::vector<int> carry_rows;
    std::vector<int> physical_stage_sizes(static_cast<std::size_t>(num_stages), 0);
    int first_stage = num_stages;
    int last_stage = -1;
    for (int row = 0; row < num_rows; ++row)
    {
        if (!carry_mask[row])
            continue;
        carry_rows.push_back(row);
        const int stage = stage_of_row[row];
        ++physical_stage_sizes[stage];
        first_stage = std::min(first_stage, stage);
        last_stage = std::max(last_stage, stage);
    }
    if (carry_rows.empty() || first_stage < 0 || last_stage < first_stage)
        return SchurStageSeparatorStatus::kNoSeparator;
    for (int stage = first_stage; stage <= last_stage; ++stage)
    {
        if (physical_stage_sizes[stage] == 0)
            return SchurStageSeparatorStatus::kEmptyStage;
    }

    /* Exact post-pruning fill contract.  Removed base rows are ordinary
     * interior vertices here, so this catches chains that reconnect through a
     * supposedly dead branch. */
    std::fill(seen.begin(), seen.end(), 0);
    int maximum_gap = 0;
    for (int seed = 0; seed < num_rows; ++seed)
    {
        if (stage_of_row[seed] < 0 || carry_mask[seed] || seen[seed])
            continue;
        pending.clear();
        pending.push_back(seed);
        seen[seed] = 1;
        int minimum_boundary_stage = num_stages;
        int maximum_boundary_stage = -1;
        for (std::size_t cursor = 0; cursor < pending.size(); ++cursor)
        {
            const int row = pending[cursor];
            for (int neighbor : adjacency[row])
            {
                if (stage_of_row[neighbor] < 0)
                    continue;
                if (carry_mask[neighbor])
                {
                    minimum_boundary_stage = std::min(minimum_boundary_stage, stage_of_row[neighbor]);
                    maximum_boundary_stage = std::max(maximum_boundary_stage, stage_of_row[neighbor]);
                }
                else if (!seen[neighbor])
                {
                    seen[neighbor] = 1;
                    pending.push_back(neighbor);
                }
            }
        }
        if (maximum_boundary_stage >= 0)
        {
            const int gap = maximum_boundary_stage - minimum_boundary_stage;
            maximum_gap = std::max(maximum_gap, gap);
            if (gap > 1)
                return SchurStageSeparatorStatus::kNonChainFill;
        }
    }

    out->rows = std::move(carry_rows);
    out->mask = std::move(carry_mask);
    out->physical_stage_offset = first_stage;
    out->reduced_stages = last_stage - first_stage + 1;
    out->maximum_fill_stage_gap = maximum_gap;
    out->stage_sizes.assign(physical_stage_sizes.begin() + first_stage, physical_stage_sizes.begin() + last_stage + 1);
    return SchurStageSeparatorStatus::kOk;
}

} /* namespace stage_separator_detail */

/* The minimum separator, and in `carry` the rows of it that carry on, when both can be had: `carry_status` tells about
 * the second. The CSR must be sorted and upper. The stages share a few threads; the cuts are gathered in stage order. */
inline SchurStageSeparatorStatus select_stage_separators(int num_rows,
                                                         int num_stages,
                                                         const int *stage_of_row,
                                                         int nnz,
                                                         const int *upper_row_ptr,
                                                         const int *upper_col_ind,
                                                         const SchurEdgePorts &ports,
                                                         SchurStageSeparator *minimum,
                                                         SchurStageSeparator *carry,
                                                         SchurStageSeparatorStatus *carry_status)
{
    if (minimum)
        *minimum = SchurStageSeparator{};
    if (carry)
        *carry = SchurStageSeparator{};
    if (carry_status)
        *carry_status = SchurStageSeparatorStatus::kNoSeparator;
    if (!minimum || !carry || !carry_status || minimum == carry || num_rows <= 0 || num_stages < 3 || !stage_of_row ||
        !upper_row_ptr || nnz < 0 || (nnz > 0 && !upper_col_ind) || upper_row_ptr[0] != 0 ||
        upper_row_ptr[num_rows] != nnz || ports.num_rows != num_rows || ports.num_stages != num_stages ||
        ports.left_port_mask.size() != static_cast<std::size_t>(num_rows) ||
        ports.right_port_mask.size() != static_cast<std::size_t>(num_rows))
        return SchurStageSeparatorStatus::kInvalidArgument;
    std::vector<std::size_t> degrees(static_cast<std::size_t>(num_rows), 0);
    for (int row = 0; row < num_rows; ++row)
    {
        if (stage_of_row[row] < -1 || stage_of_row[row] >= num_stages || upper_row_ptr[row] < 0 ||
            upper_row_ptr[row] > upper_row_ptr[row + 1] || upper_row_ptr[row + 1] > nnz)
            return SchurStageSeparatorStatus::kInvalidArgument;
        const int begin = upper_row_ptr[row], end = upper_row_ptr[row + 1];
        if (upper_csr_row_violation(upper_col_ind, begin, end, row, num_rows) != end)
            return SchurStageSeparatorStatus::kInvalidArgument;
        for (int position = begin; position < end; ++position)
        {
            const int column = upper_col_ind[position];
            if (column != row)
            {
                ++degrees[row];
                ++degrees[column];
            }
        }
    }
    stage_separator_detail::StageAdjacency adjacency(degrees);
    adjacency.fill(num_rows, upper_row_ptr, upper_col_ind);
    const auto status =
        stage_separator_detail::select_minimum(num_rows, num_stages, stage_of_row, ports, adjacency, minimum);
    if (status == SchurStageSeparatorStatus::kOk)
        *carry_status =
            stage_separator_detail::prune_dead(num_rows, num_stages, stage_of_row, adjacency, *minimum, carry);
    return status;
}

} /* namespace chainsdp */
