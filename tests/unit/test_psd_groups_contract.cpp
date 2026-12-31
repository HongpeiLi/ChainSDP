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

#include "ipm_psd_groups.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace
{

using chainsdp::group_psd_cones;
using chainsdp::PsdGroups;

bool same(const PsdGroups &groups, const std::vector<int> &start, const std::vector<int> &members, const char *what)
{
    if (groups.start == start && groups.members == members)
        return true;
    std::fprintf(stderr, "FAIL: %s: groups", what);
    for (int g = 0; g < groups.count(); ++g)
    {
        std::fprintf(stderr, " {");
        for (int i = groups.start[g]; i < groups.start[g + 1]; ++i)
            std::fprintf(stderr, " %d", groups.members[i]);
        std::fprintf(stderr, " }");
    }
    std::fprintf(stderr, "\n");
    return false;
}

/* Cones: PSD of orders 2, 1, 2, 2 and a second-order cone of length 3. Each of three rows
 * has two entries in every cone of order 2, one in the cone of order 1 and one in the last. */
bool contract()
{
    ipm_cone_t cones[] = {{IPM_CONE_PSD, 2, 3, 0},
                          {IPM_CONE_PSD, 1, 1, 3},
                          {IPM_CONE_PSD, 2, 3, 4},
                          {IPM_CONE_PSD, 2, 3, 7},
                          {IPM_CONE_SOC, 3, 3, 10}};
    std::vector<int> row_ptr{0}, col_ind;
    for (int row = 0; row < 3; ++row)
    {
        for (int col : {0, 2, 3, 4, 5, 7, 9, 10})
            col_ind.push_back(col);
        row_ptr.push_back(static_cast<int>(col_ind.size()));
    }
    std::vector<double> val(col_ind.size(), 1.0);
    chainsdp_csr_matrix_t A{};
    A.num_rows = 3;
    A.num_cols = 13;
    A.num_nonzeros = static_cast<int>(col_ind.size());
    A.row_ptr = row_ptr.data();
    A.col_ind = col_ind.data();
    A.val = val.data();
    ipm_problem_t problem{};
    problem.m = 3;
    problem.n_cones = 5;
    problem.cones = cones;
    problem.total_dim = 13;
    problem.A = &A;

    /* A cone of order 2 has c = 3: 9 dense entries, 9 local entries, 6 coefficients. */
    bool ok = same(group_psd_cones(problem), {0, 1, 4}, {1, 0, 2, 3}, "one group per order");
    ok &= same(group_psd_cones(problem, 27), {0, 1, 4}, {1, 0, 2, 3}, "a group that just fits");
    ok &= same(group_psd_cones(problem, 26), {0, 1, 3, 4}, {1, 0, 2, 3}, "a group split in two");
    ok &= same(group_psd_cones(problem, 5), {0, 1, 2, 3, 4}, {1, 0, 2, 3}, "cones beyond the limit alone");
    return ok;
}

} // namespace

int main()
{
    const bool ok = contract();
    std::printf("PSD group contract: %s\n", ok ? "PASS" : "FAIL");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
