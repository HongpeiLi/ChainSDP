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

#include "schur_edge_ports.hpp"
#include "schur_stage_separator.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace
{

using chainsdp::SchurEdgePortError;
using chainsdp::SchurEdgePorts;
using chainsdp::SchurEdgePortStatus;
using chainsdp::SchurStageSeparator;
using chainsdp::SchurStageSeparatorStatus;
using chainsdp::select_schur_edge_ports;
using chainsdp::stage_separator_detail::StageAdjacency;

bool check(bool condition, const char *message)
{
    if (!condition)
        std::fprintf(stderr, "FAIL: %s\n", message);
    return condition;
}

struct UpperCsr
{
    std::vector<int> row_ptr;
    std::vector<int> col_ind;
};

UpperCsr make_upper_csr(int n, const std::vector<std::pair<int, int>> &input_entries)
{
    std::vector<std::pair<int, int>> entries = input_entries;
    for (int row = 0; row < n; ++row)
        entries.emplace_back(row, row);
    for (auto &entry : entries)
    {
        if (entry.first > entry.second)
            std::swap(entry.first, entry.second);
    }
    std::sort(entries.begin(), entries.end());
    entries.erase(std::unique(entries.begin(), entries.end()), entries.end());

    UpperCsr csr;
    csr.row_ptr.assign(static_cast<std::size_t>(n + 1), 0);
    csr.col_ind.reserve(entries.size());
    for (const auto &entry : entries)
    {
        ++csr.row_ptr[entry.first + 1];
        csr.col_ind.push_back(entry.second);
    }
    for (int row = 0; row < n; ++row)
        csr.row_ptr[row + 1] += csr.row_ptr[row];
    return csr;
}

StageAdjacency adjacency_of(const UpperCsr &csr)
{
    const int n = static_cast<int>(csr.row_ptr.size()) - 1;
    std::vector<std::size_t> degrees(static_cast<std::size_t>(n), 0);
    for (int row = 0; row < n; ++row)
    {
        for (int p = csr.row_ptr[row]; p < csr.row_ptr[row + 1]; ++p)
        {
            degrees[row] += csr.col_ind[p] != row;
            degrees[csr.col_ind[p]] += csr.col_ind[p] != row;
        }
    }
    StageAdjacency adjacency(degrees);
    adjacency.fill(n, csr.row_ptr.data(), csr.col_ind.data());
    return adjacency;
}

std::vector<int> edge_rows(const std::vector<int> &offsets, const std::vector<int> &rows, int edge)
{
    return std::vector<int>(rows.begin() + offsets[edge], rows.begin() + offsets[edge + 1]);
}

bool synthetic_contract()
{
    /* Deliberately interleave stages in row-index order.  In particular, CSR
     * entry (1,2) has stages (1,0), proving that "left" means the lower stage,
     * not the CSR row endpoint. */
    const std::vector<int> stage = {0, 1, 0, -1, 2, 1, 2, 0};
    const UpperCsr csr = make_upper_csr(static_cast<int>(stage.size()),
                                        {
                                            {0, 2}, /* within stage 0 */
                                            {0, 1}, /* edge 0: left row 0, right row 1 */
                                            {1, 2}, /* edge 0: left row 2, right row 1 */
                                            {5, 7}, /* edge 0: left row 7, right row 5 */
                                            {1, 4}, /* edge 1: left row 1, right row 4 */
                                            {4, 5}, /* edge 1: left row 5, right row 4 */
                                            {5, 6}, /* edge 1: left row 5, right row 6 */
                                            {0, 3}, /* arbitrary border touch */
                                            {3, 6}, /* arbitrary border touch */
                                        });

    SchurEdgePorts ports;
    SchurEdgePortError error;
    const auto status = select_schur_edge_ports(static_cast<int>(stage.size()),
                                                3,
                                                stage.data(),
                                                static_cast<int>(csr.col_ind.size()),
                                                csr.row_ptr.data(),
                                                csr.col_ind.data(),
                                                &ports,
                                                &error);

    bool ok = true;
    ok &= check(status == SchurEdgePortStatus::kOk, "valid synthetic CSR was rejected");
    ok &= check(ports.exact_stage_chain(), "adjacent synthetic graph was marked long-range");
    ok &= check(ports.border_rows == std::vector<int>{3}, "border row selection mismatch");
    ok &= check(edge_rows(ports.edge_left_offsets, ports.edge_left_rows, 0) == std::vector<int>({0, 2, 7}),
                "edge 0 left ports mismatch");
    ok &= check(edge_rows(ports.edge_right_offsets, ports.edge_right_rows, 0) == std::vector<int>({1, 5}),
                "edge 0 right ports mismatch");
    ok &= check(edge_rows(ports.edge_left_offsets, ports.edge_left_rows, 1) == std::vector<int>({1, 5}),
                "edge 1 left ports mismatch");
    ok &= check(edge_rows(ports.edge_right_offsets, ports.edge_right_rows, 1) == std::vector<int>({4, 6}),
                "edge 1 right ports mismatch");
    ok &= check(ports.adjacent_nnz == 6, "adjacent structural-nnz count mismatch");
    ok &= check(ports.border_touch_nnz == 3, "border-touch count must include the border diagonal");

    SchurStageSeparator separator, carried;
    SchurStageSeparatorStatus carried_status;
    const auto separator_status = chainsdp::select_stage_separators(static_cast<int>(stage.size()),
                                                                    3,
                                                                    stage.data(),
                                                                    static_cast<int>(csr.col_ind.size()),
                                                                    csr.row_ptr.data(),
                                                                    csr.col_ind.data(),
                                                                    ports,
                                                                    &separator,
                                                                    &carried,
                                                                    &carried_status);
    ok &= check(separator_status == SchurStageSeparatorStatus::kOk,
                chainsdp::schur_stage_separator_status_string(separator_status));
    ok &= check(separator.rows == std::vector<int>({1, 5}), "synthetic minimum separator rows mismatch");
    ok &= check(separator.physical_stage_offset == 1 && separator.reduced_stages == 1 &&
                    separator.stage_sizes == std::vector<int>({2}) && separator.maximum_fill_stage_gap == 0,
                "synthetic compact separator metadata mismatch");

    /* A directional chain with two dead separator branches.  Base rows 2 and
     * 4 arrive from the previous range but never reach the next one; the final
     * base stage is absorbed into the tail.  The exact post-pruning contract
     * must retain only rows 1 and 3. */
    const std::vector<int> carry_stage = {0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3, 4};
    const UpperCsr carry_csr = make_upper_csr(
        static_cast<int>(carry_stage.size()),
        {{0, 1}, {0, 2}, {1, 7}, {7, 3}, {7, 4}, {2, 8}, {3, 9}, {9, 5}, {9, 6}, {4, 10}, {5, 11}, {6, 11}});
    SchurStageSeparator base_separator;
    base_separator.rows = {1, 2, 3, 4, 5, 6};
    base_separator.mask.assign(carry_stage.size(), 0);
    for (int row : base_separator.rows)
        base_separator.mask[row] = 1;
    base_separator.physical_stage_offset = 1;
    base_separator.reduced_stages = 3;
    base_separator.stage_sizes = {2, 2, 2};
    base_separator.maximum_fill_stage_gap = 1;
    SchurStageSeparator carry_separator;
    const auto carry_status = chainsdp::stage_separator_detail::prune_dead(static_cast<int>(carry_stage.size()),
                                                                           5,
                                                                           carry_stage.data(),
                                                                           adjacency_of(carry_csr),
                                                                           base_separator,
                                                                           &carry_separator);
    ok &= check(carry_status == SchurStageSeparatorStatus::kOk,
                chainsdp::schur_stage_separator_status_string(carry_status));
    ok &= check(carry_separator.rows == std::vector<int>({1, 3}), "dead stage branches were not pruned exactly");
    ok &= check(carry_separator.physical_stage_offset == 1 && carry_separator.reduced_stages == 2 &&
                    carry_separator.stage_sizes == std::vector<int>({1, 1}) &&
                    carry_separator.maximum_fill_stage_gap == 1,
                "carry separator metadata mismatch");

    const UpperCsr long_csr = make_upper_csr(static_cast<int>(stage.size()), {{2, 6}});
    const auto long_status = select_schur_edge_ports(static_cast<int>(stage.size()),
                                                     3,
                                                     stage.data(),
                                                     static_cast<int>(long_csr.col_ind.size()),
                                                     long_csr.row_ptr.data(),
                                                     long_csr.col_ind.data(),
                                                     &ports,
                                                     &error);
    ok &= check(long_status == SchurEdgePortStatus::kOk, "well-formed long-range graph must remain inspectable");
    ok &= check(!ports.exact_stage_chain() && ports.long_range_nnz == 1, "long-range coupling was not reported");
    ok &= check(ports.first_long_range.row == 2 && ports.first_long_range.col == 6 &&
                    ports.first_long_range.row_stage == 0 && ports.first_long_range.col_stage == 2,
                "first long-range diagnostic mismatch");

    std::vector<int> invalid_stage = stage;
    invalid_stage[2] = -2;
    auto bad_status = select_schur_edge_ports(static_cast<int>(stage.size()),
                                              3,
                                              invalid_stage.data(),
                                              static_cast<int>(csr.col_ind.size()),
                                              csr.row_ptr.data(),
                                              csr.col_ind.data(),
                                              &ports,
                                              &error);
    ok &= check(bad_status == SchurEdgePortStatus::kInvalidStage && error.row == 2 && error.stage == -2,
                "invalid stage metadata was not rejected precisely");

    std::vector<int> bad_row_ptr = csr.row_ptr;
    bad_row_ptr[2] = bad_row_ptr[1] - 1;
    bad_status = select_schur_edge_ports(static_cast<int>(stage.size()),
                                         3,
                                         stage.data(),
                                         static_cast<int>(csr.col_ind.size()),
                                         bad_row_ptr.data(),
                                         csr.col_ind.data(),
                                         &ports,
                                         &error);
    ok &= check(bad_status == SchurEdgePortStatus::kInvalidRowPointer, "non-monotone CSR row pointer was accepted");

    const int lower_row_ptr[] = {0, 1, 2};
    const int lower_col_ind[] = {0, 0};
    const int lower_stage[] = {0, 1};
    bad_status = select_schur_edge_ports(2, 2, lower_stage, 2, lower_row_ptr, lower_col_ind, &ports, &error);
    ok &= check(bad_status == SchurEdgePortStatus::kNotUpperCsr && error.row == 1 && error.column == 0,
                "below-diagonal CSR entry was accepted");
    return ok;
}

} // namespace

int main()
{
    const bool ok = synthetic_contract();
    std::printf("Schur edge-port contract: %s\n", ok ? "PASS" : "FAIL");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
