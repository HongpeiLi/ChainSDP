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

#ifndef CHAINSDP_PCR_TEST_UTILS_CUH
#define CHAINSDP_PCR_TEST_UTILS_CUH

#include "ipm_gpu_internal.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

struct pcr_test_problem_t
{
    int K = 0;
    int n = 0;
    int n_border = 0;
    std::vector<int> block_size;
    std::vector<int> block_offset;

    std::vector<int> Hp;
    std::vector<int> Hi;
    std::vector<double> Hx;
    std::vector<double> rhs;

    std::vector<int> stage; /* of each row, -1 on the border */
};

static inline pcr_test_problem_t pcr_make_problem(const std::vector<int> &sizes,
                                                  int n_border = 0,
                                                  bool add_oob = false,
                                                  bool non_spd = false,
                                                  bool diagonal_only = false,
                                                  uint64_t seed = 42)
{
    pcr_test_problem_t P;
    P.K = static_cast<int>(sizes.size());
    P.n_border = n_border;
    P.block_size = sizes;
    P.block_offset.assign(P.K + 1, 0);
    for (int k = 0; k < P.K; ++k)
        P.block_offset[k + 1] = P.block_offset[k] + sizes[k];
    const int n_nb = P.block_offset.back();
    P.n = n_nb + n_border;

    std::vector<std::vector<std::pair<int, double>>> rows(P.n);
    std::vector<double> abs_sum(P.n, 0.0);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(-1.0, 1.0);

    auto add_upper = [&](int i, int j, double v)
    {
        if (i > j)
            std::swap(i, j);
        rows[i].push_back({j, v});
        if (i != j)
        {
            abs_sum[i] += std::fabs(v);
            abs_sum[j] += std::fabs(v);
        }
    };

    if (!diagonal_only)
    {
        for (int k = 0; k < P.K; ++k)
        {
            const int off = P.block_offset[k];
            const int b = sizes[k];
            for (int i = 0; i < b; ++i)
                for (int j = i + 1; j < b; ++j)
                    add_upper(off + i, off + j, 0.04 * u(rng));
            if (k + 1 < P.K)
            {
                const int off2 = P.block_offset[k + 1];
                const int b2 = sizes[k + 1];
                for (int i = 0; i < b; ++i)
                    for (int j = 0; j < b2; ++j)
                        add_upper(off + i, off2 + j, 0.015 * u(rng));
            }
        }
    }

    if (add_oob && P.K >= 3 && sizes[0] > 0 && sizes[2] > 0)
        add_upper(P.block_offset[0], P.block_offset[2], 0.125);

    for (int bi = 0; bi < n_border; ++bi)
    {
        const int r = n_nb + bi;
        for (int i = 0; i < n_nb; ++i)
            if (!diagonal_only && ((i + bi) % 3 == 0))
                add_upper(i, r, 0.01 * u(rng));
    }
    /* Exercise a genuinely dense D block, not merely a dense Schur complement
     * induced by Q. Diagonal dominance below keeps the generated matrix SPD. */
    if (!diagonal_only)
    {
        for (int bi = 0; bi < n_border; ++bi)
            for (int bj = bi + 1; bj < n_border; ++bj)
                add_upper(n_nb + bi, n_nb + bj, 0.005 * u(rng));
    }

    for (int i = 0; i < P.n; ++i)
        add_upper(i, i, 1.0 + abs_sum[i]);
    if (non_spd && P.n > 0)
    {
        for (auto &entry : rows[0])
            if (entry.first == 0)
                entry.second = -1.0;
    }

    P.Hp.assign(P.n + 1, 0);
    for (int i = 0; i < P.n; ++i)
    {
        std::sort(rows[i].begin(), rows[i].end(), [](const auto &a, const auto &b) { return a.first < b.first; });
        P.Hp[i + 1] = P.Hp[i] + static_cast<int>(rows[i].size());
        for (const auto &entry : rows[i])
        {
            P.Hi.push_back(entry.first);
            P.Hx.push_back(entry.second);
        }
    }

    P.rhs.resize(P.n);
    std::normal_distribution<double> normal(0.0, 1.0);
    for (double &v : P.rhs)
        v = normal(rng);

    P.stage.assign(P.n, -1);
    for (int k = 0; k < P.K; ++k)
        std::fill(P.stage.begin() + P.block_offset[k], P.stage.begin() + P.block_offset[k + 1], k);

    return P;
}

/* Preserve the exact chain sparsity and positive definiteness of the regular
 * generator while making every block strongly ill-conditioned.  Congruence
 * scaling H <- S H S is useful here: unlike ad-hoc tiny diagonals it cannot
 * accidentally create an indefinite test, and it reproduces the large
 * within-block dynamic range seen late in an IPM solve. */
static inline pcr_test_problem_t
pcr_make_ill_conditioned_problem(const std::vector<int> &sizes, double scale_decades = 5.0, uint64_t seed = 314159)
{
    pcr_test_problem_t P = pcr_make_problem(sizes, 0, false, false, false, seed);
    std::vector<double> scale((size_t)P.n, 1.0);
    for (int k = 0; k < P.K; ++k)
    {
        const int b = sizes[k];
        for (int local = 0; local < b; ++local)
        {
            /* Rotate the geometric ordering between neighboring blocks so PCR also
             * sees mixed-scale cross couplings rather than identical coordinates. */
            const int rank = b > 0 ? (local + 3 * k) % b : 0;
            const double t = b > 1 ? static_cast<double>(rank) / (b - 1) : 0.0;
            scale[(size_t)P.block_offset[k] + local] = std::pow(10.0, -scale_decades * t);
        }
    }
    for (int r = 0; r < P.n; ++r)
        for (int pos = P.Hp[r]; pos < P.Hp[r + 1]; ++pos)
            P.Hx[pos] *= scale[r] * scale[P.Hi[pos]];

    /* A general O(1) right-hand side deliberately forces large components in
     * the small-scale directions.  This is the regime where explicitly
     * materializing B^{-1} loses orders of backward accuracy, while applying
     * the Cholesky factors remains stable. */
    std::mt19937_64 rng(seed ^ UINT64_C(0x9e3779b97f4a7c15));
    std::normal_distribution<double> normal(0.0, 1.0);
    for (double &v : P.rhs)
        v = normal(rng);
    return P;
}

static inline double
pcr_relative_residual(const pcr_test_problem_t &P, const double *values, const std::vector<double> &x)
{
    std::vector<double> y(P.n, 0.0);
    for (int r = 0; r < P.n; ++r)
    {
        for (int p = P.Hp[r]; p < P.Hp[r + 1]; ++p)
        {
            const int c = P.Hi[p];
            const double v = values[p];
            y[r] += v * x[c];
            if (c != r)
                y[c] += v * x[r];
        }
    }
    double err2 = 0.0;
    double rhs2 = 0.0;
    for (int i = 0; i < P.n; ++i)
    {
        const double d = y[i] - P.rhs[i];
        err2 += d * d;
        rhs2 += P.rhs[i] * P.rhs[i];
    }
    return std::sqrt(err2 / std::max(1e-300, rhs2));
}

#endif
