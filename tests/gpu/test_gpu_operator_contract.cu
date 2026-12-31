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

#include <cmath>
#include <cstdio>
#include <vector>

struct OperatorCall
{
    bool transpose;
    double alpha;
    double beta;
};

static bool check_operator(gpu_problem_t *P, const char *phase, const OperatorCall &call, int seed)
{
    const int input_size = call.transpose ? P->m : P->total_dim;
    const int output_size = call.transpose ? P->total_dim : P->m;
    std::vector<double> input(input_size), output(output_size);
    std::vector<double> expected(output_size), actual(output_size);
    for (int i = 0; i < input_size; ++i)
        input[i] = 0.25 * (1 + i + seed) * (i % 2 ? -1.0 : 1.0);
    for (int i = 0; i < output_size; ++i)
    {
        output[i] = 0.5 * (1 + i + seed) * (i % 2 ? 1.0 : -1.0);
        expected[i] = call.beta * output[i];
    }

    // Use the host CSR built by the front-end as an independent
    // oracle for both directions, including PSD off-diagonal and free columns.
    for (int row = 0; row < P->m; ++row)
    {
        for (int j = P->h_A_rowptr[row]; j < P->h_A_rowptr[row + 1]; ++j)
        {
            const int col = P->h_A_colind[j];
            const double value = call.alpha * P->h_A_val[j];
            if (call.transpose)
                expected[col] += value * input[row];
            else
                expected[row] += value * input[col];
        }
    }

    // Allocate and initialize fresh vectors on every call. Neither descriptor
    // may retain the input/output vector values from a previous invocation.
    double *d_input = nullptr, *d_output = nullptr;
    CUDA_CHECK(cudaMalloc(&d_input, (size_t)input_size * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_output, (size_t)output_size * sizeof(double)));
    CUDA_CHECK(cudaMemcpyAsync(
        d_input, input.data(), (size_t)input_size * sizeof(double), cudaMemcpyHostToDevice, g_gpu.stream));
    CUDA_CHECK(cudaMemcpyAsync(
        d_output, output.data(), (size_t)output_size * sizeof(double), cudaMemcpyHostToDevice, g_gpu.stream));
    if (call.transpose)
        gpu_At_mul(P, call.alpha, d_input, call.beta, d_output);
    else
        gpu_A_mul(P, call.alpha, d_input, call.beta, d_output);
    CUDA_CHECK(cudaMemcpyAsync(
        actual.data(), d_output, (size_t)output_size * sizeof(double), cudaMemcpyDeviceToHost, g_gpu.stream));
    CUDA_CHECK(cudaStreamSynchronize(g_gpu.stream));

    bool ok = true;
    for (int i = 0; i < output_size; ++i)
    {
        const double tolerance = 1e-12 * (1.0 + std::fabs(expected[i]));
        if (!std::isfinite(actual[i]) || std::fabs(actual[i] - expected[i]) > tolerance)
        {
            std::fprintf(stderr,
                         "operator %s %s seed=%d alpha=%.3g beta=%.3g "
                         "coordinate=%d actual=%.17g expected=%.17g\n",
                         phase,
                         call.transpose ? "At" : "A",
                         seed,
                         call.alpha,
                         call.beta,
                         i,
                         actual[i],
                         expected[i]);
            ok = false;
        }
    }
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    return ok;
}

static bool check_sequence(gpu_problem_t *P, const char *phase, int seed_offset)
{
    // The initial A -> A -> At -> A sequence checks that A and At do not share
    // a workspace (A would then return only beta*y after At ran). Repeat with
    // zero/nonzero beta, negative alpha and alpha=0 so neither the matrix
    // product nor the output-vector term can mask the other.
    static const OperatorCall kCalls[] = {
        {false, 1.25, 0.0},
        {false, 1.25, -0.5},
        {true, 1.25, -0.5},
        {false, 1.25, 0.0},
        {false, -1.0, 0.0},
        {false, 0.0, -0.5},
        {true, -1.0, 0.0},
        {false, 1.25, 0.75},
        {true, 0.0, 0.0},
        {false, 0.0, 0.0},
        {true, 0.0, 0.75},
        {false, -0.75, -0.5},
    };
    bool ok = true;
    for (size_t i = 0; i < sizeof(kCalls) / sizeof(kCalls[0]); ++i)
        ok = check_operator(P, phase, kCalls[i], seed_offset + (int)i) && ok;
    return ok;
}

static bool check_mixed_problem()
{
    chainsdp_problem_t *problem = chainsdp_gpu_test_fixture::make_mixed_problem();
    if (!problem)
        return false;
    gpu_problem_t *P = gpu_problem_build(problem);
    chainsdp_problem_free(problem);
    if (!P)
        return false;

    bool ok = check_sequence(P, "mixed before Schur setup", 0);
    gpu_schur_t *S = gpu_schur_setup(P);
    if (!S)
    {
        std::fprintf(stderr, "operator contract: mixed Schur setup failed\n");
        ok = false;
    }
    else
    {
        // Assemble without requiring an unrelated Cholesky backend in this
        // linear-operator contract test.
        S->skip_chol = 1;
    }
    ok = check_sequence(P, "mixed after Schur setup", 12) && ok;

    double *d_x = nullptr, *d_s = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, (size_t)P->total_dim * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_s, (size_t)P->total_dim * sizeof(double)));
    gpu_cone_identity(P, d_x);
    gpu_cone_identity(P, d_s);
    const int scaling_status = gpu_compute_scaling(P, d_x, d_s);
    if (scaling_status != 0)
    {
        std::fprintf(stderr, "operator contract: mixed scaling failed (%d)\n", scaling_status);
        ok = false;
    }
    else if (S && gpu_schur_factor(S, P, nullptr) != 0)
    {
        std::fprintf(stderr, "operator contract: mixed Schur assembly failed\n");
        ok = false;
    }
    ok = check_sequence(P, "mixed after Schur assembly", 24) && ok;

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_s));
    if (S)
        gpu_schur_free(S);
    gpu_problem_free(P);
    return ok;
}

static chainsdp_problem_t *make_zero_problem(bool stored_zeros)
{
    // Both fixtures go through the ordinary basic -> compressed -> IPM
    // front-end. The first has no stored entries; the second has explicit zero
    // PSD (including off-diagonal) and free coefficients retained in CSR.
    int block_dims[] = {2};
    double rhs[] = {0.0, 0.0, 0.0};
    int constraint[] = {0, 2}, cone[] = {0, 0};
    int row[] = {0, 1}, col[] = {0, 0};
    double value[] = {0.0, 0.0};
    chainsdp_psd_constraint_t psd = {constraint, cone, row, col, value};
    int lp_row[] = {1}, lp_col[] = {0};
    double lp_value[] = {0.0};
    chainsdp_free_constraint_t lp = {lp_row, lp_col, lp_value};

    chainsdp_model_t basic = {};
    basic.num_constraints = 3;
    basic.num_psd_blocks = 1;
    basic.num_free = 2;
    basic.psd_block_orders = block_dims;
    basic.right_hand_side = rhs;
    if (stored_zeros)
    {
        basic.psd_constraint_nnz = 2;
        basic.psd_constraints = &psd;
        basic.free_constraint_nnz = 1;
        basic.free_constraints = &lp;
    }
    return chainsdp_problem_create(&basic);
}

static bool check_zero_problem(bool stored_zeros)
{
    const char *phase = stored_zeros ? "stored-zero CSR" : "empty CSR";
    chainsdp_problem_t *problem = make_zero_problem(stored_zeros);
    if (!problem)
    {
        std::fprintf(stderr, "operator contract: %s front-end failed\n", phase);
        return false;
    }
    const int frontend_nnz = problem->constraint_matrix->num_nonzeros;
    gpu_problem_t *P = gpu_problem_build(problem);
    chainsdp_problem_free(problem);
    if (!P)
        return false;

    bool ok = stored_zeros ? frontend_nnz > 0 && P->A_nnz > 0 : frontend_nnz == 0 && P->A_nnz == 0;
    for (int i = 0; i < P->A_nnz; ++i)
        ok = P->h_A_val[i] == 0.0 && ok;
    if (!ok)
        std::fprintf(stderr, "operator contract: %s fixture was not retained\n", phase);
    ok = check_sequence(P, phase, 36) && ok;
    ok = check_sequence(P, phase, 48) && ok;
    gpu_problem_free(P);
    return ok;
}

int main()
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
        return 77;
    gpu_context_guard_t guard;

    bool ok = check_mixed_problem();
    ok = check_zero_problem(false) && ok;
    ok = check_zero_problem(true) && ok;
    gpu_handles_destroy();
    std::printf("GPU operator contract: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
