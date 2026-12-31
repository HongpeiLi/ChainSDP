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
#include "parameters.h"
#include "test_fixture_utils.cuh"
#include "test_require.h"
#include "utils.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

/* The factorization and the solves of the direct backend against an independent host product with the full Schur
 * operator, including a nonzero SOC rank-one term: for two scalings, after right-hand sides that are not finite, with a
 * large shift, and for a singular matrix, whose shift has to grow. */
namespace
{

template <typename T> std::vector<T> download(const T *source, size_t count)
{
    std::vector<T> result(count);
    checked(cudaStreamSynchronize(g_gpu.stream));
    checked(cudaMemcpy(result.data(), source, count * sizeof(T), cudaMemcpyDeviceToHost));
    return result;
}

void upload(double *target, const std::vector<double> &values)
{
    checked(
        cudaMemcpyAsync(target, values.data(), values.size() * sizeof(double), cudaMemcpyHostToDevice, g_gpu.stream));
}

struct Resources
{
    gpu_problem_t *P = nullptr;
    gpu_schur_t *S = nullptr;
    gpu_chol_t *C = nullptr;
    double *x = nullptr, *s = nullptr;
    double *rhs = nullptr, *solution = nullptr;
    ~Resources()
    {
        if (C)
            gpu_chol_free(C);
        cudaFree(rhs);
        cudaFree(solution);
        cudaFree(x);
        cudaFree(s);
        if (S)
            gpu_schur_free(S);
        if (P)
            gpu_problem_free(P);
    }
};

void set_scaling(Resources &r, int generation)
{
    gpu_cone_identity(r.P, r.x);
    gpu_cone_identity(r.P, r.s);
    auto x = download(r.x, r.P->total_dim);
    auto s = download(r.s, r.P->total_dim);
    for (int k = 0; k < r.P->n_cones; ++k)
    {
        const ipm_cone_t &cone = r.P->h_cones[k];
        if (cone.kind == IPM_CONE_SOC)
        {
            x[cone.offset] = 2.0 + 0.1 * generation;
            s[cone.offset] = 1.5;
            for (int i = 1; i < cone.n; ++i)
            {
                x[cone.offset + i] = 0.10 * i;
                s[cone.offset + i] = -0.08 * i;
            }
        }
        else
        {
            for (int j = 0; j < cone.n; ++j)
            {
                const int diagonal = cone.offset + j * cone.n - j * (j - 1) / 2;
                x[diagonal] = 1.2 + 0.1 * j + 0.2 * generation;
                s[diagonal] = 1.0 + 0.06 * j;
            }
        }
    }
    upload(r.x, x);
    upload(r.s, s);
    checked(cudaStreamSynchronize(g_gpu.stream));
    require(gpu_compute_scaling(r.P, r.x, r.s) == 0, "fixture NT scaling failed");
}

/* The matrix that is factored, its shift included, plus the SOC term. */
std::vector<double> full_matrix(Resources &r)
{
    const int n = r.S->m;
    const auto rows = download(r.S->d_Hp, (size_t)n + 1);
    const auto cols = download(r.S->d_Hi, r.S->Hnnz);
    const auto values = download(r.S->d_Hx, r.S->Hnnz);
    const auto u = r.S->soc_present ? download(r.S->d_u, n) : std::vector<double>(n, 0.0);
    if (r.S->soc_present)
    {
        double u_norm = 0.0;
        for (double value : u)
            u_norm = std::hypot(u_norm, value);
        require(u_norm > 1e-3, "fixture must exercise a nonzero SMW column");
    }
    std::vector<double> matrix((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i)
    {
        for (int p = rows[i]; p < rows[i + 1]; ++p)
        {
            matrix[(size_t)i * n + cols[p]] += values[p];
            if (cols[p] != i)
                matrix[(size_t)cols[p] * n + i] += values[p];
        }
        for (int j = 0; j < n; ++j)
            matrix[(size_t)i * n + j] += u[i] * u[j];
    }
    return matrix;
}

std::vector<double> multiply(const std::vector<double> &matrix, const std::vector<double> &x)
{
    const int n = (int)x.size();
    std::vector<double> result(n);
    for (int i = 0; i < n; ++i)
    {
        long double value = 0.0L;
        for (int j = 0; j < n; ++j)
            value += (long double)matrix[(size_t)i * n + j] * x[j];
        result[i] = (double)value;
    }
    return result;
}

double residual(const std::vector<double> &matrix, const std::vector<double> &rhs, const std::vector<double> &solution)
{
    const auto product = multiply(matrix, solution);
    double numerator = 0.0, denominator = 0.0;
    for (size_t i = 0; i < rhs.size(); ++i)
    {
        numerator = std::hypot(numerator, rhs[i] - product[i]);
        denominator = std::hypot(denominator, rhs[i]);
    }
    return denominator > 1e-300 ? numerator / denominator : numerator;
}

void build(Resources &r, chainsdp_problem_t *problem)
{
    require(problem != nullptr, "fixture construction failed");
    r.P = gpu_problem_build(problem);
    chainsdp_problem_free(problem);
    require(r.P != nullptr, "GPU problem build failed");
    checked(cudaMalloc(&r.x, (size_t)r.P->total_dim * sizeof(double)));
    checked(cudaMalloc(&r.s, (size_t)r.P->total_dim * sizeof(double)));
    set_scaling(r, 0);
    r.S = gpu_schur_setup(r.P);
    require(r.S != nullptr, "GPU Schur setup failed");
    r.C = gpu_chol_create(r.S->m, r.S->Hnnz, r.S->d_Hp, r.S->d_Hi, r.S->d_Hx);
    require(r.C != nullptr, "cuDSS state construction failed");
    checked(cudaMalloc(&r.rhs, (size_t)r.S->m * sizeof(double)));
    checked(cudaMalloc(&r.solution, (size_t)r.S->m * sizeof(double)));
}

/* Solves for the right-hand side of a known solution; the residual of what comes out. */
double solve_residual(Resources &r, const std::vector<double> &matrix, int column)
{
    std::vector<double> exact(r.S->m);
    for (int i = 0; i < r.S->m; ++i)
        exact[i] = (i % 2 ? -0.25 : 0.5) * (i + 1 + 2 * column);
    const auto rhs = multiply(matrix, exact);
    upload(r.rhs, rhs);
    require(gpu_schur_solve(r.S, r.C, r.rhs, r.solution) == 0, "a solve failed");
    return residual(matrix, rhs, download(r.solution, r.S->m));
}

void run_case(chainsdp_problem_t *problem, const char *name)
{
    Resources r;
    build(r, problem);
    for (int generation = 0; generation < 2; ++generation)
    {
        set_scaling(r, generation);
        require(gpu_schur_factor(r.S, r.P, r.C) == 0, "Schur factor failed");
        require(r.S->applied_reg == CHAINSDP_SCHUR_REG_START, "a well-conditioned matrix needs no larger shift");
        const auto matrix = full_matrix(r);
        for (int column = 0; column < 2; ++column)
        {
            const double error = solve_residual(r, matrix, column);
            std::printf("cuDSS %s generation=%d column=%d residual=%.3e\n", name, generation, column, error);
            require(error < 1e-10, "the solution misses the system");
        }
    }
    const auto matrix = full_matrix(r);
    for (double invalid : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
    {
        upload(r.rhs, std::vector<double>(r.S->m, invalid));
        (void)gpu_schur_solve(r.S, r.C, r.rhs, r.solution);
        require(solve_residual(r, matrix, 0) < 1e-10, "a right-hand side that is not finite poisoned the next solve");
    }
    const double diagonal = matrix[0];
    r.S->min_reg = 1024.0;
    require(gpu_schur_factor(r.S, r.P, r.C) == 0, "large-shift factor failed");
    const auto shifted = full_matrix(r);
    require(std::fabs(shifted[0] - diagonal - 1024.0) < 1e-9, "the matrix does not hold the shift");
    require(solve_residual(r, shifted, 1) < 1e-10, "the solution misses the shifted system");
}

/* Two equal constraints make H singular. The first shift is lost in the rounding of its entries. */
void check_singular()
{
    int constraint[] = {0, 1, 2}, block[] = {0, 0, 0}, row[] = {0, 0, 1}, column[] = {0, 0, 1}, order[] = {2};
    double value[] = {1000.0, 1000.0, 1.0}, right[] = {1.0, 1.0, 1.0};
    chainsdp_psd_constraint_t psd = {constraint, block, row, column, value};
    chainsdp_model_t model = {};
    model.psd_constraints = &psd;
    model.right_hand_side = right;
    model.psd_block_orders = order;
    model.num_constraints = 3;
    model.num_psd_blocks = 1;
    model.psd_constraint_nnz = 3;
    Resources r;
    build(r, chainsdp_problem_create(&model));
    const double start = 1e-30;
    r.S->min_reg = start;
    require(gpu_schur_factor(r.S, r.P, r.C) == 0, "no shift made the singular matrix positive definite");
    std::printf("cuDSS singular: shift %.0e after %d factorizations\n", r.S->applied_reg, r.S->nfac);
    require(r.S->nfac > 1 && r.S->applied_reg > start && r.S->applied_reg <= CHAINSDP_GPU_FACTOR_REG_MAX &&
                r.S->min_reg == r.S->applied_reg,
            "the shift must grow until the pivots are positive");
    require(solve_residual(r, full_matrix(r), 0) < 1e-10, "the solution misses the shifted singular system");
    const int before = r.S->nfac;
    require(gpu_schur_factor(r.S, r.P, r.C) == 0 && r.S->nfac == before + 1,
            "the next factorization starts from the shift that was needed");
}

/* The factorization counts the pivots that are not positive, and the next matrix is not affected. */
void check_pivots()
{
    int rows[] = {0, 2, 3}, cols[] = {0, 1, 1}, *d_rows = nullptr, *d_cols = nullptr;
    double *d_values = nullptr, *d_rhs = nullptr, *d_x = nullptr;
    checked(cudaMalloc(&d_rows, sizeof(rows)));
    checked(cudaMalloc(&d_cols, sizeof(cols)));
    checked(cudaMalloc(&d_values, 3 * sizeof(double)));
    checked(cudaMalloc(&d_rhs, 2 * sizeof(double)));
    checked(cudaMalloc(&d_x, 2 * sizeof(double)));
    checked(cudaMemcpy(d_rows, rows, sizeof(rows), cudaMemcpyHostToDevice));
    checked(cudaMemcpy(d_cols, cols, sizeof(cols), cudaMemcpyHostToDevice));
    gpu_chol_t *C = gpu_chol_create(2, 3, d_rows, d_cols, d_values);
    require(C != nullptr, "cuDSS state construction failed");
    upload(d_values, {1.0, 2.0, 1.0});
    require(gpu_chol_factor(C) == 1, "an indefinite matrix of order 2 has one negative pivot");
    upload(d_values, {1.0, 1.0, 1.0});
    require(gpu_chol_factor(C) == 1, "a singular matrix of order 2 has one pivot that is zero");
    upload(d_values, {4.0, 1.0, 3.0});
    upload(d_rhs, {5.0, 4.0});
    require(gpu_chol_factor(C) == 0 && gpu_chol_solve(C, d_rhs, d_x) == 0,
            "the positive definite matrix after an indefinite one failed");
    const auto x = download(d_x, 2);
    require(std::fabs(x[0] - 1.0) < 1e-14 && std::fabs(x[1] - 1.0) < 1e-14, "the solution of order 2 is wrong");
    gpu_chol_free(C);
    for (void *array : {(void *)d_rows, (void *)d_cols, (void *)d_values, (void *)d_rhs, (void *)d_x})
        cudaFree(array);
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
        run_case(chainsdp_gpu_test_fixture::make_selector_problem(), "PSD");
        run_case(chainsdp_gpu_test_fixture::make_mixed_problem(), "SOC");
        check_singular();
        check_pivots();
    }
    catch (const std::exception &error)
    {
        std::fprintf(stderr, "cuDSS solve contract: %s\n", error.what());
        result = 1;
    }
    gpu_handles_destroy();
    return result;
}
