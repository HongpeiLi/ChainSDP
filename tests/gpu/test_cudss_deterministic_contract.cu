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

#include "ipm_gpu_internal.cuh"
#include "test_require.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace
{

/* Fixed nontrivial SPD band-plus-border input. Diagonal dominance and dyadic
 * coefficients make its independent mathematical contract easy to audit. */
struct Fixture
{
    static constexpr int n = 97;
    std::vector<double> dense, rhs;
    std::vector<int> rows, cols;
    std::vector<double> values;
    int *d_rows = nullptr, *d_cols = nullptr;
    double *d_values = nullptr, *d_rhs = nullptr, *d_x = nullptr;
    Fixture() : dense((size_t)n * n, 0.0), rhs(n, 0.0), rows(n + 1)
    {
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j)
                if (j - i <= 4 || j >= n - 4)
                {
                    const double value = -0.125 * (1 + (i + 2 * j) % 5);
                    dense[(size_t)i * n + j] = dense[(size_t)j * n + i] = value;
                }
        for (int i = 0; i < n; ++i)
        {
            double diagonal = 1.0;
            for (int j = 0; j < n; ++j)
                diagonal += std::fabs(dense[(size_t)i * n + j]);
            dense[(size_t)i * n + i] = diagonal;
            for (int j = i; j < n; ++j)
                if (dense[(size_t)i * n + j] != 0.0)
                {
                    cols.push_back(j);
                    values.push_back(dense[(size_t)i * n + j]);
                }
            rows[i + 1] = (int)values.size();
            long double b = 0.0L;
            for (int j = 0; j < n; ++j)
                b += (long double)dense[(size_t)i * n + j] * ((j % 7 - 3) / 8.0);
            rhs[i] = (double)b;
        }
        CUDA_CHECK(cudaMalloc(&d_rows, rows.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_cols, cols.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_values, values.size() * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_rhs, n * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_x, n * sizeof(double)));
        CUDA_CHECK(cudaMemcpy(d_rows, rows.data(), rows.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cols, cols.data(), cols.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_values, values.data(), values.size() * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rhs, rhs.data(), n * sizeof(double), cudaMemcpyHostToDevice));
    }
    ~Fixture()
    {
        cudaFree(d_rows);
        cudaFree(d_cols);
        cudaFree(d_values);
        cudaFree(d_rhs);
        cudaFree(d_x);
    }
    std::vector<double> answer() const
    {
        std::vector<double> x(n);
        CUDA_CHECK(cudaStreamSynchronize(g_gpu.stream));
        CUDA_CHECK(cudaMemcpy(x.data(), d_x, n * sizeof(double), cudaMemcpyDeviceToHost));
        return x;
    }
    double residual(const std::vector<double> &x) const
    {
        long double sum = 0.0L, rhs_sum = 0.0L;
        for (int i = 0; i < n; ++i)
        {
            long double r = rhs[i];
            for (int j = 0; j < n; ++j)
                r -= (long double)dense[(size_t)i * n + j] * x[j];
            sum += r * r;
            rhs_sum += (long double)rhs[i] * rhs[i];
        }
        return std::sqrt((double)(sum / rhs_sum));
    }
};

void run_case(Fixture &f, bool deterministic)
{
    setenv("CHAINSDP_GPU_CUDSS_DETERMINISTIC", deterministic ? "1" : "0", 1);
    std::vector<double> first;
    for (int run = 0; run < 3; ++run)
    {
        std::unique_ptr<gpu_chol_t, decltype(&gpu_chol_free)> C(
            gpu_chol_create(f.n, (int)f.values.size(), f.d_rows, f.d_cols, f.d_values), gpu_chol_free);
        require(C != nullptr, "independent factor construction failed");
        require(C->deterministic_mode == (deterministic ? 1 : 0), "requested deterministic mode was not retained");
        require(gpu_chol_factor(C.get()) == 0, "numeric factor failed");
        require(gpu_chol_solve(C.get(), f.d_rhs, f.d_x) == 0, "single RHS solve failed");
        const auto x = f.answer();
        const double residual = f.residual(x);
        require(std::isfinite(residual) && residual < 1e-12, "original-matrix residual failed");
        if (deterministic)
        {
            if (run == 0)
                first = x;
            else
                require(std::memcmp(first.data(), x.data(), x.size() * sizeof(double)) == 0,
                        "independent same-input deterministic solves differ bitwise");
        }
        std::printf("cuDSS deterministic=%d independent-run=%d residual=%.3e\n", deterministic, run, residual);
    }
}

} // namespace

int main()
{
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        return 77;
    int result = 0;
    try
    {
        gpu_handles_init();
        Fixture fixture;
        run_case(fixture, false);
        run_case(fixture, true);
    }
    catch (const std::exception &e)
    {
        std::fprintf(stderr, "cuDSS deterministic contract: %s\n", e.what());
        result = 1;
    }
    gpu_handles_destroy();
    return result;
}
