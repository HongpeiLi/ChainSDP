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
#include "test_fixture_utils.cuh"
#include "test_require.h"
#include "utils.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

// Exercise the products with H through both residual-check entry points, for
// the upper triangle of the stage backend and the lower one of cuDSS alone.
// No cuDSS factor or linear solve is needed: x is prescribed and rhs is formed
// on the host from the downloaded CSR, including its actual shift.
// A non-diagonal H makes dropping/corrupting a triangle observable. Repeated
// calls and changing dense-vector pointers exercise descriptor/buffer state.
// The default also builds a 4,892-row sparse case, which takes cuSPARSE
// paths the four-row fixture does not reach.
namespace
{

constexpr double kTolerance = 2e-11;
constexpr int kLargeRows = 4892;

template <typename T> T *allocate(size_t count)
{
    T *result = nullptr;
    checked(cudaMalloc(&result, count * sizeof(T)));
    return result;
}

template <typename T> std::vector<T> download(const T *source, size_t count)
{
    std::vector<T> values(count);
    checked(cudaStreamSynchronize(g_gpu.stream));
    checked(cudaMemcpy(values.data(), source, count * sizeof(T), cudaMemcpyDeviceToHost));
    return values;
}

void upload(double *target, const std::vector<double> &values)
{
    checked(
        cudaMemcpyAsync(target, values.data(), values.size() * sizeof(double), cudaMemcpyHostToDevice, g_gpu.stream));
}

double norm(const std::vector<double> &values)
{
    double value = 0.0;
    for (double item : values)
        value = std::hypot(value, item);
    return value;
}

chainsdp_problem_t *make_large_problem()
{
    // Each scalar PSD block supplies one column of A. Identity columns make
    // H=A*A' positive definite. Short bands and unequal local cliques give a
    // sparse upper CSR with variable row lengths and signed offdiagonals.
    // There is no optimization or cuDSS factorization in this operator test.
    std::vector<int> dimensions, constraint, cone;
    std::vector<double> coefficient;
    auto add_column = [&](const std::vector<std::pair<int, double>> &entries)
    {
        const int column = static_cast<int>(dimensions.size());
        dimensions.push_back(1);
        for (const auto &entry : entries)
        {
            constraint.push_back(entry.first);
            cone.push_back(column);
            coefficient.push_back(entry.second);
        }
    };
    for (int row = 0; row < kLargeRows; ++row)
    {
        add_column({{row, 1.0 + 0.05 * (row % 7)}});
        std::vector<std::pair<int, double>> band = {{row, 0.35}};
        if (row + 1 < kLargeRows)
            band.push_back({row + 1, -0.22});
        if (row % 3 == 0 && row + 3 < kLargeRows)
            band.push_back({row + 3, 0.18});
        if (row % 11 == 0 && row + 17 < kLargeRows)
            band.push_back({row + 17, -0.11});
        add_column(band);
    }
    for (int first = 0, group = 0; first < kLargeRows; first += 48, ++group)
    {
        const int count = std::min(8 + 8 * (group % 8), kLargeRows - first);
        std::vector<std::pair<int, double>> entries;
        for (int offset = 0; offset < count; ++offset)
        {
            const double magnitude = 0.08 + 0.025 * (offset % 5);
            entries.push_back({first + offset, offset % 2 ? -magnitude : magnitude});
        }
        add_column(entries);
    }
    std::vector<int> zeros(coefficient.size(), 0);
    std::vector<double> rhs(kLargeRows, 0.0);
    chainsdp_psd_constraint_t psd = {constraint.data(), cone.data(), zeros.data(), zeros.data(), coefficient.data()};
    chainsdp_model_t basic = {};
    basic.num_constraints = kLargeRows;
    basic.num_psd_blocks = static_cast<int>(dimensions.size());
    basic.psd_constraint_nnz = static_cast<int>(coefficient.size());
    basic.psd_block_orders = dimensions.data();
    basic.right_hand_side = rhs.data();
    basic.psd_constraints = &psd;
    return chainsdp_problem_create(&basic);
}

struct Resources
{
    gpu_problem_t *problem = nullptr;
    gpu_schur_t *schur = nullptr;
    double *cone_x = nullptr, *cone_s = nullptr;
    double *solution[2] = {}, *rhs[2] = {};

    ~Resources()
    {
        cudaFree(cone_x);
        cudaFree(cone_s);
        for (int column = 0; column < 2; ++column)
        {
            cudaFree(solution[column]);
            cudaFree(rhs[column]);
        }
        if (schur)
            gpu_schur_free(schur);
        if (problem)
            gpu_problem_free(problem);
    }
};

struct Operator
{
    int n = 0;
    std::vector<int> rowptr, colind;
    std::vector<double> values; // CSR of a triangle of the shifted base H.
    std::vector<double> u;      // Separate SOC rank-one column.

    std::vector<double> multiply(const std::vector<double> &x, bool full) const
    {
        std::vector<double> result(n, 0.0);
        std::vector<long double> accumulator(n, 0.0L);
        long double ux = 0.0L;
        if (full)
            for (int i = 0; i < n; ++i)
                ux += (long double)u[i] * x[i];
        for (int row = 0; row < n; ++row)
            for (int p = rowptr[row]; p < rowptr[row + 1]; ++p)
            {
                const int column = colind[p];
                accumulator[row] += (long double)values[p] * x[column];
                if (column != row)
                    accumulator[column] += (long double)values[p] * x[row];
            }
        for (int i = 0; i < n; ++i)
            result[i] = (double)(accumulator[i] + (full ? (long double)u[i] * ux : 0.0L));
        return result;
    }
};

Operator read_operator(gpu_schur_t *S)
{
    require(S->m >= 4, "operator fixture must have at least four rows");
    require(S->applied_reg == 1e-3, "skip_chol must put the shift on the diagonal");
    const auto rowptr = download(S->d_Hp, (size_t)S->m + 1);
    const auto colind = download(S->d_Hi, (size_t)S->Hnnz);
    const auto values = download(S->d_Hx, (size_t)S->Hnnz);
    const auto original_diagonal = download(S->d_unregularized_diag, (size_t)S->m);
    require(rowptr.front() == 0 && rowptr.back() == S->Hnnz, "invalid CSR row pointers");

    Operator op;
    op.n = S->m;
    op.rowptr = rowptr;
    op.colind = colind;
    op.values = values;
    op.u = S->soc_present ? download(S->d_u, (size_t)S->m) : std::vector<double>(S->m, 0.0);
    double largest_offdiagonal = 0.0;
    int minimum_row_length = S->Hnnz, maximum_row_length = 0;
    for (int row = 0; row < op.n; ++row)
    {
        require(rowptr[row] <= rowptr[row + 1], "decreasing CSR row pointer");
        require(rowptr[row] >= 0 && rowptr[row + 1] <= S->Hnnz, "CSR row extends beyond values");
        const int row_length = rowptr[row + 1] - rowptr[row];
        minimum_row_length = std::min(minimum_row_length, row_length);
        maximum_row_length = std::max(maximum_row_length, row_length);
        double diagonal = 0.0;
        for (int p = rowptr[row]; p < rowptr[row + 1]; ++p)
        {
            const int column = colind[p];
            const double value = values[p];
            require(column >= 0 && column < op.n && std::isfinite(value) &&
                        (S->triangle == SCHUR_UPPER ? column >= row : column <= row),
                    "CSR is not finite triangular storage");
            if (column == row)
            {
                diagonal += value;
            }
            else
            {
                largest_offdiagonal = std::max(largest_offdiagonal, std::fabs(value));
            }
        }
        const double shift_error = std::fabs(diagonal - original_diagonal[row] - S->applied_reg);
        require(shift_error <= 1e-12 * (1.0 + std::fabs(original_diagonal[row])),
                "host reference does not include exactly the materialized shift");
    }
    require(largest_offdiagonal > 1e-3, "diagonal-only fixture would hide a broken transpose contribution");
    if (op.n >= 4096)
    {
        require(S->Hnnz > 10 * op.n && maximum_row_length >= 32 && maximum_row_length > 4 * minimum_row_length,
                "large fixture must retain nontrivial, variable-degree sparsity");
    }
    std::printf("Schur host oracle: n=%d nnz=%d row-lengths=%d..%d "
                "largest-offdiag=%.3e\n",
                op.n,
                S->Hnnz,
                minimum_row_length,
                maximum_row_length,
                largest_offdiagonal);
    for (double value : op.u)
        require(std::isfinite(value), "non-finite SOC column");
    return op;
}

bool check_residual(const char *label,
                    int generation,
                    int round,
                    int status,
                    double reported,
                    const std::vector<double> &device_residual,
                    const Operator &op,
                    const std::vector<double> &rhs,
                    const std::vector<double> &solution,
                    bool full)
{
    const auto product = op.multiply(solution, full);
    std::vector<double> expected(op.n), difference(op.n);
    for (int i = 0; i < op.n; ++i)
    {
        expected[i] = rhs[i] - product[i];
        difference[i] = device_residual[i] - expected[i];
    }
    const double rhs_norm = norm(rhs), expected_norm = norm(expected);
    const double reference = rhs_norm < 1e-300 ? expected_norm : expected_norm / rhs_norm;
    const int expected_status = reference <= kTolerance ? GPU_SCHUR_OK : GPU_SCHUR_IR_BUDGET_EXHAUSTED;
    const double vector_error = norm(difference) / std::max(1.0, rhs_norm);
    const bool ok = status == expected_status && std::isfinite(reported) &&
        std::fabs(reported - reference) <= kTolerance * (1.0 + reference) && std::isfinite(vector_error) &&
        vector_error <= kTolerance;
    std::printf("Schur operator %s n=%d generation=%d round=%d: %s "
                "rc=%d expected-rc=%d reported=%.3e host=%.3e vector-error=%.3e\n",
                label,
                op.n,
                generation,
                round,
                ok ? "PASS" : "FAIL",
                status,
                expected_status,
                reported,
                reference,
                vector_error);
    return ok;
}

bool check_base(Resources &r,
                const Operator &op,
                int generation,
                int round,
                int column,
                const std::vector<double> &x,
                const std::vector<double> &rhs)
{
    upload(r.solution[column], x);
    upload(r.rhs[column], rhs);
    double residual = std::numeric_limits<double>::infinity();
    const int status = gpu_schur_check_base_solution(r.schur, r.rhs[column], r.solution[column], kTolerance, &residual);
    const auto actual = download(r.schur->d_ir_r, (size_t)op.n);
    return check_residual("base", generation, round, status, residual, actual, op, rhs, x, false);
}

bool check_pair(Resources &r,
                const Operator &op,
                int generation,
                int round,
                const std::vector<double> &x0,
                const std::vector<double> &x1,
                const std::vector<double> &rhs0,
                const std::vector<double> &rhs1)
{
    upload(r.solution[0], x0);
    upload(r.solution[1], x1);
    upload(r.rhs[0], rhs0);
    upload(r.rhs[1], rhs1);
    double residual0 = std::numeric_limits<double>::infinity();
    double residual1 = std::numeric_limits<double>::infinity();
    const int status = gpu_schur_check_solution_pair(
        r.schur, r.rhs[0], r.solution[0], r.rhs[1], r.solution[1], kTolerance, &residual0, &residual1);
    const auto actual = download(r.schur->d_ir_pair_r, (size_t)op.n * 2);
    const std::vector<double> actual0(actual.begin(), actual.begin() + op.n);
    const std::vector<double> actual1(actual.begin() + op.n, actual.end());
    // Pair status aggregates both columns, so check each norm/vector separately.
    const auto product0 = op.multiply(x0, true), product1 = op.multiply(x1, true);
    std::vector<double> error0(op.n), error1(op.n);
    for (int i = 0; i < op.n; ++i)
    {
        error0[i] = rhs0[i] - product0[i];
        error1[i] = rhs1[i] - product1[i];
    }
    const double relative0 = norm(error0) / std::max(norm(rhs0), 1e-300);
    const double relative1 = norm(error1) / std::max(norm(rhs1), 1e-300);
    const int status0 = relative0 <= kTolerance ? GPU_SCHUR_OK : GPU_SCHUR_IR_BUDGET_EXHAUSTED;
    const int status1 = relative1 <= kTolerance ? GPU_SCHUR_OK : GPU_SCHUR_IR_BUDGET_EXHAUSTED;
    bool ok = status == (status0 != 0 ? status0 : status1);
    if (!ok)
        std::fprintf(stderr, "pair aggregate status=%d expected=%d\n", status, status0 != 0 ? status0 : status1);
    ok &= check_residual("pair-0", generation, round, status0, residual0, actual0, op, rhs0, x0, true);
    ok &= check_residual("pair-1", generation, round, status1, residual1, actual1, op, rhs1, x1, true);
    return ok;
}

void set_scaling(Resources &r, int generation)
{
    const int count = r.problem->total_dim;
    if (generation == 0)
    {
        gpu_cone_identity(r.problem, r.cone_x);
        gpu_cone_identity(r.problem, r.cone_s);
    }
    else
    {
        std::vector<double> x(count, 0.0), s(count, 0.0);
        for (int k = 0; k < r.problem->n_cones; ++k)
        {
            const ipm_cone_t &cone = r.problem->h_cones[k];
            if (cone.kind == IPM_CONE_SOC)
            {
                x[cone.offset] = 2.0;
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
                    for (int i = j; i < cone.n; ++i)
                    {
                        const int offset = cone.offset + ipm_svec_index(cone.n, i, j);
                        const int phase = k % 11;
                        x[offset] = i == j ? 1.8 + 0.12 * i + 0.03 * phase : std::sqrt(2.0) * 0.015 * (i + j + 1);
                        s[offset] = i == j ? 1.1 + 0.09 * i + 0.02 * phase : -std::sqrt(2.0) * 0.012 * (i + j + 1);
                    }
            }
        }
        upload(r.cone_x, x);
        upload(r.cone_s, s);
        // Keep the pageable host vectors alive until both asynchronous copies end.
        checked(cudaStreamSynchronize(g_gpu.stream));
    }
    require(gpu_compute_scaling(r.problem, r.cone_x, r.cone_s) == 0, "fixture scaling failed");
    require(gpu_schur_factor(r.schur, r.problem, nullptr) == 0, "assembly-only Schur factor failed");
}

bool run_case(bool large, schur_triangle_t triangle)
{
    Resources r;
    chainsdp_problem_t *fixture = large ? make_large_problem() : chainsdp_gpu_test_fixture::make_mixed_problem();
    require(fixture != nullptr, "operator fixture construction failed");
    r.problem = gpu_problem_build(fixture);
    chainsdp_problem_free(fixture);
    require(r.problem != nullptr, "GPU problem construction failed");
    require(r.problem->m == (large ? kLargeRows : 4), "operator fixture has unexpected row count");
    r.schur = gpu_schur_setup(r.problem, triangle);
    require(r.schur != nullptr, "GPU Schur setup failed");
    r.schur->skip_chol = 1;
    r.schur->min_reg = 1e-3;
    r.schur->use_assemble_graph = 0; // Isolate the residual operator from graphs.
    require(gpu_schur_prepare_pair_check(r.schur) == GPU_SCHUR_OK, "pair-check workspace allocation failed");
    r.cone_x = allocate<double>((size_t)r.problem->total_dim);
    r.cone_s = allocate<double>((size_t)r.problem->total_dim);
    for (int column = 0; column < 2; ++column)
    {
        r.solution[column] = allocate<double>((size_t)r.schur->m);
        r.rhs[column] = allocate<double>((size_t)r.schur->m);
    }

    bool ok = true;
    std::vector<double> previous_matrix;
    for (int generation = 0; generation < 2; ++generation)
    {
        set_scaling(r, generation);
        const Operator op = read_operator(r.schur);
        if (generation == 0)
            require(norm(op.u) <= 1e-14, "identity free-SOC scaling must give u=0");
        else
        {
            if (r.schur->soc_present)
                require(norm(op.u) > 1e-3, "changed scaling must exercise nonzero SOC u");
            require(op.values.size() == previous_matrix.size(), "numeric reassembly changed the symbolic CSR pattern");
            std::vector<double> change(op.values.size());
            for (size_t i = 0; i < change.size(); ++i)
                change[i] = op.values[i] - previous_matrix[i];
            require(norm(change) > 1e-3, "second assembly did not change numeric H");
        }
        previous_matrix = op.values;
        std::vector<double> x[2] = {std::vector<double>(op.n), std::vector<double>(op.n)};
        for (int i = 0; i < op.n; ++i)
        {
            x[0][i] = (i % 2 ? -1.0 : 1.0) * (0.7 + 0.03 * (i % 17));
            x[1][i] = (i % 3 ? 1.0 : -1.0) * (0.4 + 0.05 * (i % 13));
        }
        const std::vector<double> base_rhs[2] = {op.multiply(x[0], false), op.multiply(x[1], false)};
        const std::vector<double> full_rhs[2] = {op.multiply(x[0], true), op.multiply(x[1], true)};
        const int order[] = {0, 0, 1, 0, 1, 1};
        for (int round = 0; round < 6; ++round)
        {
            const int column = order[round];
            ok &= check_base(r, op, generation, round, column, x[column], base_rhs[column]);
        }
        ok &= check_pair(r, op, generation, 0, x[0], x[1], full_rhs[0], full_rhs[1]);
        ok &= check_pair(r, op, generation, 1, x[1], x[0], full_rhs[1], full_rhs[0]);
        ok &= check_base(r, op, generation, 6, 0, x[0], base_rhs[0]);

        // A nonzero reference residual must also be measured correctly, followed
        // by successful checks with restored vectors (no sticky check state).
        auto wrong_x = x[1];
        wrong_x[1] += 0.125;
        auto wrong_product = op.multiply(wrong_x, false);
        for (int i = 0; i < op.n; ++i)
            wrong_product[i] -= base_rhs[1][i];
        require(norm(wrong_product) > 1e-3, "negative solution control is degenerate");
        ok &= check_base(r, op, generation, 7, 1, wrong_x, base_rhs[1]);

        // Explicit wrong-RHS controls prevent an always-successful checker from
        // passing, even if the prescribed solution is left completely unchanged.
        auto wrong_base_rhs = base_rhs[1], wrong_full_rhs = full_rhs[1];
        wrong_base_rhs[2] += 0.25;
        wrong_full_rhs[2] += 0.25;
        require(0.25 / norm(wrong_base_rhs) > 100.0 * kTolerance && 0.25 / norm(wrong_full_rhs) > 100.0 * kTolerance,
                "wrong-RHS controls must have clearly rejectable residuals");
        ok &= check_base(r, op, generation, 8, 1, x[1], wrong_base_rhs);
        ok &= check_pair(r, op, generation, 2, x[0], x[1], full_rhs[0], wrong_full_rhs);
        ok &= check_pair(r, op, generation, 3, x[0], x[1], full_rhs[0], full_rhs[1]);
        ok &= check_base(r, op, generation, 9, 1, x[1], base_rhs[1]);

        // The stage backend refines with the residual: the same input must give
        // the same bits.
        if (triangle == SCHUR_UPPER)
        {
            const auto first = download(r.schur->d_ir_r, (size_t)op.n);
            for (int repeat = 0; repeat < 20; ++repeat)
            {
                ok &= check_base(r, op, generation, 10 + repeat, 1, x[1], base_rhs[1]);
                const auto again = download(r.schur->d_ir_r, (size_t)op.n);
                require(std::memcmp(first.data(), again.data(), first.size() * sizeof(double)) == 0,
                        "a repeated residual differs");
            }
        }
    }
    return ok;
}

} // namespace

int main(int argc, char **argv)
{
    const bool large_only = argc == 2 && std::strcmp(argv[1], "--large-only") == 0;
    const bool small_only = argc == 2 && std::strcmp(argv[1], "--small-only") == 0;
    if (argc != 1 && !large_only && !small_only)
    {
        std::fprintf(stderr, "usage: %s [--large-only | --small-only]\n", argv[0]);
        return 2;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
    {
        std::fprintf(stderr, "Schur operator contract: SKIP (no CUDA device)\n");
        return 77;
    }
    gpu_context_guard_t guard;
    bool ok = false;
    try
    {
        ok = true;
        for (const schur_triangle_t triangle : {SCHUR_UPPER, SCHUR_LOWER})
        {
            ok = (large_only || run_case(false, triangle)) && ok;
            ok = (small_only || run_case(true, triangle)) && ok;
        }
    }
    catch (const std::exception &error)
    {
        std::fprintf(stderr, "Schur operator contract: %s\n", error.what());
    }
    gpu_handles_destroy();
    std::printf("Schur operator contract: %s\n", ok ? "PASS" : "FAIL");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
