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

#include "ipm_types.h"

#include <climits>
#include <cstdint>
#include <vector>

namespace chainsdp
{

/* The PSD cones as groups for batched work: group g is
 *   members[start[g] .. start[g+1]),
 * cones of one order in increasing index; the groups come by increasing order. */
struct PsdGroups
{
    std::vector<int> start{0};
    std::vector<int> members;

    int count() const
    {
        return static_cast<int>(start.size()) - 1;
    }
};

/* Cones of one order share a group unless its int offsets would pass `limit`.
 * With c the constraints that touch a cone, the Schur assembly of a group
 * indexes by int its dense columns (sum of c * len), its local Schur blocks
 * (sum of c * c) and its entries; a group takes cones while the three stay
 * within `limit`. A cone beyond it alone gets its own group, which the Schur
 * setup then rejects. */
inline PsdGroups group_psd_cones(const ipm_problem_t &problem, std::int64_t limit = INT_MAX)
{
    const int cones = problem.n_cones;
    std::vector<int> owner(problem.total_dim); /* cone of each coordinate */
    int max_order = 0;
    for (int k = 0; k < cones; ++k)
    {
        const ipm_cone_t &cone = problem.cones[k];
        for (int j = 0; j < cone.len; ++j)
            owner[cone.offset + j] = k;
        if (cone.kind == IPM_CONE_PSD && cone.n > max_order)
            max_order = cone.n;
    }

    std::vector<std::int64_t> constraints(cones, 0), entries(cones, 0);
    std::vector<int> last_row(cones, -1);
    const chainsdp_csr_matrix_t &A = *problem.A;
    for (int row = 0; row < A.num_rows; ++row)
        for (int e = A.row_ptr[row]; e < A.row_ptr[row + 1]; ++e)
        {
            const int k = owner[A.col_ind[e]];
            constraints[k] += last_row[k] != row;
            last_row[k] = row;
            ++entries[k];
        }

    std::vector<std::vector<int>> by_order(max_order + 1);
    for (int k = 0; k < cones; ++k)
        if (problem.cones[k].kind == IPM_CONE_PSD)
            by_order[problem.cones[k].n].push_back(k);

    PsdGroups groups;
    for (const std::vector<int> &same : by_order)
    {
        std::int64_t dense = 0, square = 0, total = 0;
        for (std::size_t i = 0; i < same.size(); ++i)
        {
            const int k = same[i];
            const std::int64_t c = constraints[k], columns = c * problem.cones[k].len;
            if (i > 0 && (dense + columns > limit || square + c * c > limit || total + entries[k] > limit))
            {
                groups.start.push_back(static_cast<int>(groups.members.size()));
                dense = square = total = 0;
            }
            dense += columns;
            square += c * c;
            total += entries[k];
            groups.members.push_back(k);
        }
        if (!same.empty())
            groups.start.push_back(static_cast<int>(groups.members.size()));
    }
    return groups;
}

} // namespace chainsdp
