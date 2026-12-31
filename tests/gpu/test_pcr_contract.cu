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

/* Contract of the gpu_pcr_t API: small CSR systems go through
 * gpu_pcr_create/factor/solve, and each case checks the residual or the
 * required rejection.  The test has no PCR implementation of its own. */

#include "ipm_gpu_internal.cuh"
#include "pcr_test_utils.cuh"

#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#define TCUDA_CHECK(x)                                                                                                 \
    do                                                                                                                 \
    {                                                                                                                  \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess)                                                                                         \
        {                                                                                                              \
            std::fprintf(stderr, "%s:%d CUDA: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));                      \
            return false;                                                                                              \
        }                                                                                                              \
    } while (0)

enum class expectation_t
{
    solve,
    reject_inactive,
    reject_oob,
    reject_or_solve,
    factor_failure,
};

struct device_problem_t
{
    int *Hp = nullptr;
    int *Hi = nullptr;
    double *Hx = nullptr;
    double *rhs = nullptr;
    double *x = nullptr;
};

static void free_device_problem(device_problem_t &D)
{
    cudaFree(D.Hp);
    cudaFree(D.Hi);
    cudaFree(D.Hx);
    cudaFree(D.rhs);
    cudaFree(D.x);
    D = {};
}

static bool upload_problem(const pcr_test_problem_t &P, device_problem_t &D)
{
    TCUDA_CHECK(cudaMalloc(&D.Hp, (P.n + 1) * sizeof(int)));
    TCUDA_CHECK(cudaMalloc(&D.Hi, P.Hi.size() * sizeof(int)));
    TCUDA_CHECK(cudaMalloc(&D.Hx, P.Hx.size() * sizeof(double)));
    TCUDA_CHECK(cudaMalloc(&D.rhs, P.n * sizeof(double)));
    TCUDA_CHECK(cudaMalloc(&D.x, P.n * sizeof(double)));
    TCUDA_CHECK(cudaMemcpyAsync(D.Hp, P.Hp.data(), (P.n + 1) * sizeof(int), cudaMemcpyHostToDevice, g_gpu.stream));
    TCUDA_CHECK(cudaMemcpyAsync(D.Hi, P.Hi.data(), P.Hi.size() * sizeof(int), cudaMemcpyHostToDevice, g_gpu.stream));
    TCUDA_CHECK(cudaMemcpyAsync(D.Hx, P.Hx.data(), P.Hx.size() * sizeof(double), cudaMemcpyHostToDevice, g_gpu.stream));
    TCUDA_CHECK(cudaMemcpyAsync(D.rhs, P.rhs.data(), P.n * sizeof(double), cudaMemcpyHostToDevice, g_gpu.stream));
    TCUDA_CHECK(cudaStreamSynchronize(g_gpu.stream));
    return true;
}

static gpu_pcr_t *create(const pcr_test_problem_t &P, const device_problem_t &D)
{
    return gpu_pcr_create(P.n, static_cast<int>(P.Hi.size()), D.Hp, D.Hi, D.Hx, P.K, P.stage.data());
}

static bool run_contract_case(const char *name,
                              pcr_test_problem_t P,
                              expectation_t expectation,
                              int factor_solve_repetitions = 1,
                              std::vector<double> *solution_out = nullptr,
                              double residual_tolerance = 1e-9)
{
    std::printf("[PCR contract] case=%s n=%d K=%d max_b=%d border=%d nnz=%zu\n",
                name,
                P.n,
                P.K,
                *std::max_element(P.block_size.begin(), P.block_size.end()),
                P.n_border,
                P.Hi.size());
    device_problem_t D;
    if (!upload_problem(P, D))
    {
        free_device_problem(D);
        return false;
    }

    gpu_pcr_t *PCR = create(P, D);
    if (!PCR)
    {
        std::fprintf(stderr, "  FAIL: gpu_pcr_create returned null\n");
        free_device_problem(D);
        return false;
    }

    const bool active = gpu_pcr_is_active(PCR) != 0;
    if (expectation == expectation_t::reject_inactive)
    {
        const bool rejected = !active;
        std::printf("  %s: backend %s unsupported border size\n",
                    rejected ? "PASS" : "FAIL",
                    rejected ? "rejected" : "accepted");
        gpu_pcr_free(PCR);
        free_device_problem(D);
        return rejected;
    }
    if (expectation == expectation_t::reject_oob)
    {
        bool rejected = !active;
        if (active)
            rejected = gpu_pcr_factor(PCR) != 0;
        std::printf("  %s: out-of-band coupling %s\n",
                    rejected ? "PASS" : "FAIL",
                    rejected ? "rejected" : "was silently accepted");
        gpu_pcr_free(PCR);
        free_device_problem(D);
        return rejected;
    }

    if (expectation == expectation_t::factor_failure)
    {
        if (!active)
        {
            std::fprintf(stderr,
                         "  FAIL: structurally valid non-SPD input was inactive"
                         " before factorization\n");
            gpu_pcr_free(PCR);
            free_device_problem(D);
            return false;
        }
        const int info = gpu_pcr_factor(PCR);
        const bool failed = info != 0;
        std::printf("  %s: non-SPD factor info=%d\n", failed ? "PASS" : "FAIL", info);
        gpu_pcr_free(PCR);
        free_device_problem(D);
        return failed;
    }

    if (!active)
    {
        const bool allowed = expectation == expectation_t::reject_or_solve;
        std::printf("  %s: backend explicitly rejected this size\n", allowed ? "PASS" : "FAIL");
        gpu_pcr_free(PCR);
        free_device_problem(D);
        return allowed;
    }

    std::vector<double> x(P.n);
    double worst_residual = 0.0;
    for (int repetition = 0; repetition < factor_solve_repetitions; ++repetition)
    {
        const int info = gpu_pcr_factor(PCR);
        if (info != 0)
        {
            const bool allowed = expectation == expectation_t::reject_or_solve;
            std::printf("  %s: factor explicitly rejected this size (info=%d)\n", allowed ? "PASS" : "FAIL", info);
            gpu_pcr_free(PCR);
            free_device_problem(D);
            return allowed;
        }

        if (gpu_pcr_solve_checked(PCR, D.rhs, D.x) != 0 || cudaStreamSynchronize(g_gpu.stream) != cudaSuccess)
        {
            std::fprintf(stderr, "  FAIL: solve failed\n");
            gpu_pcr_free(PCR);
            free_device_problem(D);
            return false;
        }
        if (cudaMemcpy(x.data(), D.x, P.n * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess)
        {
            std::fprintf(stderr, "  FAIL: solution copy failed\n");
            gpu_pcr_free(PCR);
            free_device_problem(D);
            return false;
        }
        const double residual = pcr_relative_residual(P, P.Hx.data(), x);
        worst_residual = std::max(worst_residual, residual);
    }
    const bool solved = std::isfinite(worst_residual) && worst_residual <= residual_tolerance;
    std::printf("  %s: worst relative residual=%.3e (tol %.1e) over %d "
                "factor/solve(s)\n",
                solved ? "PASS" : "FAIL",
                worst_residual,
                residual_tolerance,
                factor_solve_repetitions);
    if (solved && solution_out)
        *solution_out = x;
    gpu_pcr_free(PCR);
    free_device_problem(D);
    return solved;
}

static bool run_pair_rhs_compare_one(const char *name, pcr_test_problem_t P)
{
    device_problem_t D;
    if (!upload_problem(P, D))
    {
        free_device_problem(D);
        return false;
    }
    double *d_rhs1 = nullptr, *d_ref0 = nullptr, *d_ref1 = nullptr;
    double *d_pair0 = nullptr, *d_pair1 = nullptr;
    auto cleanup = [&]()
    {
        cudaFree(d_rhs1);
        cudaFree(d_ref0);
        cudaFree(d_ref1);
        cudaFree(d_pair0);
        cudaFree(d_pair1);
        free_device_problem(D);
    };
    if (cudaMalloc(&d_rhs1, (size_t)P.n * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_ref0, (size_t)P.n * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_ref1, (size_t)P.n * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_pair0, (size_t)P.n * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_pair1, (size_t)P.n * sizeof(double)) != cudaSuccess)
    {
        cleanup();
        return false;
    }
    std::vector<double> rhs1((size_t)P.n);
    for (int i = 0; i < P.n; ++i)
        rhs1[(size_t)i] = std::sin(0.17 * (i + 1)) + 0.25 * std::cos(0.031 * (i + 3));
    if (cudaMemcpyAsync(d_rhs1, rhs1.data(), (size_t)P.n * sizeof(double), cudaMemcpyHostToDevice, g_gpu.stream) !=
        cudaSuccess)
    {
        cleanup();
        return false;
    }

    gpu_pcr_t *PCR = create(P, D);
    if (!PCR || !gpu_pcr_is_active(PCR) || gpu_pcr_factor(PCR) != 0)
    {
        gpu_pcr_free(PCR);
        cleanup();
        return false;
    }

    int rc = gpu_pcr_solve_checked(PCR, D.rhs, d_ref0);
    if (rc == 0)
        rc = gpu_pcr_solve_checked(PCR, d_rhs1, d_ref1);
    /* Warm-up, capture/instantiate, then steady launch for the pair graph. */
    for (int rep = 0; rep < 3 && rc == 0; ++rep)
        rc = gpu_pcr_solve_pair_checked(PCR, D.rhs, d_rhs1, d_pair0, d_pair1);
    if (rc != 0 || cudaStreamSynchronize(g_gpu.stream) != cudaSuccess)
    {
        gpu_pcr_free(PCR);
        cleanup();
        return false;
    }

    std::vector<double> ref0((size_t)P.n), ref1((size_t)P.n);
    std::vector<double> pair0((size_t)P.n), pair1((size_t)P.n);
    bool copies_ok =
        cudaMemcpy(ref0.data(), d_ref0, (size_t)P.n * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess &&
        cudaMemcpy(ref1.data(), d_ref1, (size_t)P.n * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess &&
        cudaMemcpy(pair0.data(), d_pair0, (size_t)P.n * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess &&
        cudaMemcpy(pair1.data(), d_pair1, (size_t)P.n * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess;
    gpu_pcr_free(PCR);
    cleanup();
    if (!copies_ok)
        return false;

    auto relative_difference = [](const std::vector<double> &a, const std::vector<double> &b)
    {
        double d2 = 0.0, b2 = 0.0;
        for (size_t i = 0; i < a.size(); ++i)
        {
            const double d = a[i] - b[i];
            d2 += d * d;
            b2 += b[i] * b[i];
        }
        return std::sqrt(d2 / std::max(1e-300, b2));
    };
    const double diff0 = relative_difference(pair0, ref0);
    const double diff1 = relative_difference(pair1, ref1);
    const double residual0 = pcr_relative_residual(P, P.Hx.data(), pair0);
    P.rhs = rhs1;
    const double residual1 = pcr_relative_residual(P, P.Hx.data(), pair1);
    const bool ok = std::isfinite(diff0) && std::isfinite(diff1) && std::isfinite(residual0) &&
        std::isfinite(residual1) && diff0 <= 1e-12 && diff1 <= 1e-12 && residual0 <= 1e-9 && residual1 <= 1e-9;
    std::printf("  %s: %s pair-vs-serial=(%.3e, %.3e) residual=(%.3e, %.3e)\n",
                ok ? "PASS" : "FAIL",
                name,
                diff0,
                diff1,
                residual0,
                residual1);
    return ok;
}

static bool run_pair_rhs_compare()
{
    bool ok = run_pair_rhs_compare_one("graph+dense-border", pcr_make_problem({37, 39, 38, 36, 39, 35, 38}, 5));
    ok = run_pair_rhs_compare_one("graph+no-border", pcr_make_problem({39, 39, 39, 39, 39, 39, 39})) && ok;
    return ok;
}

/* A map that does not fit the matrix leaves the solver inactive before anything is allocated by its numbers. */
static bool run_bad_map_case()
{
    const pcr_test_problem_t P = pcr_make_problem({2, 2, 2});
    device_problem_t D;
    if (!upload_problem(P, D))
    {
        free_device_problem(D);
        return false;
    }
    std::vector<int> outside = P.stage, empty = P.stage;
    outside[0] = P.K;
    std::replace(empty.begin(), empty.end(), 1, 0);
    const struct
    {
        const char *name;
        int n, stages;
        const int *map;
    } cases[] = {{"more stages than rows", P.n, INT_MAX, P.stage.data()},
                 {"too many rows", INT_MAX, P.K, P.stage.data()},
                 {"a stage out of range", P.n, P.K, outside.data()},
                 {"an empty stage", P.n, P.K, empty.data()},
                 {"no map", P.n, P.K, nullptr}};
    bool ok = true;
    for (const auto &test : cases)
    {
        gpu_pcr_t *PCR = gpu_pcr_create(test.n, static_cast<int>(P.Hi.size()), D.Hp, D.Hi, D.Hx, test.stages, test.map);
        const bool rejected = PCR && !gpu_pcr_is_active(PCR);
        std::printf("  %s: %s %s\n", rejected ? "PASS" : "FAIL", test.name, rejected ? "rejected" : "accepted");
        gpu_pcr_free(PCR);
        ok = ok && rejected;
    }
    free_device_problem(D);
    return ok;
}

static bool run_named_case(const std::string &name)
{
    if (name == "uniform")
        return run_contract_case("uniform", pcr_make_problem({4, 4, 4, 4, 4, 4, 4}), expectation_t::solve);
    if (name == "ragged")
        return run_contract_case("ragged", pcr_make_problem({2, 5, 3, 6, 4, 2, 7}), expectation_t::solve);
    if (name == "oob")
        return run_contract_case("oob", pcr_make_problem({3, 3, 3, 3}, 0, true), expectation_t::reject_oob);
    if (name == "border")
        return run_contract_case("border", pcr_make_problem({3, 4, 2, 5}, 1), expectation_t::solve);
    if (name == "border4")
        return run_contract_case("border4", pcr_make_problem({7, 9, 8, 10, 6}, 4), expectation_t::solve, 3);
    if (name == "multi_border")
        return run_contract_case("multi_border", pcr_make_problem({3, 4, 2, 5, 3}, 37), expectation_t::solve, 3);
    if (name == "pair_rhs_compare")
        return run_pair_rhs_compare();
    if (name == "fused_root_only")
        return run_contract_case("fused_root_only", pcr_make_problem({39}), expectation_t::solve, 3);
    if (name == "border128")
        return run_contract_case("border128", pcr_make_problem({2, 3, 2}, 128), expectation_t::solve);
    if (name == "border129")
        return run_contract_case("border129", pcr_make_problem({2, 3, 2}, 129), expectation_t::reject_inactive);
    if (name == "border_nonspd")
    {
        pcr_test_problem_t P = pcr_make_problem({3, 4}, 2);
        const int last = P.n - 1;
        for (int pos = P.Hp[last]; pos < P.Hp[last + 1]; ++pos)
            if (P.Hi[pos] == last)
                P.Hx[pos] = -1.0;
        return run_contract_case("border_nonspd", std::move(P), expectation_t::factor_failure);
    }
    if (name == "b513")
        return run_contract_case(
            "b513", pcr_make_problem({513}, 0, false, false, true), expectation_t::reject_or_solve);
    if (name == "b128")
        return run_contract_case(
            "b128", pcr_make_problem({128, 128, 128, 128, 128}, 0, false, false, true), expectation_t::solve, 3);
    if (name == "b64")
        return run_contract_case("b64", pcr_make_problem({64, 61, 63, 60, 64}, 0), expectation_t::solve, 3);
    if (name == "b256")
        return run_contract_case(
            "b256", pcr_make_problem({256, 256, 256}, 0, false, false, true), expectation_t::solve, 3);
    if (name == "nonspd")
        return run_contract_case("nonspd", pcr_make_problem({4, 4}, 0, false, true), expectation_t::factor_failure);
    if (name == "nonfinite")
    {
        pcr_test_problem_t P = pcr_make_problem({4, 4, 4});
        P.Hx[P.Hp[0]] = std::numeric_limits<double>::infinity();
        return run_contract_case("nonfinite", std::move(P), expectation_t::factor_failure);
    }
    if (name == "bad_map")
        return run_bad_map_case();
    /* Three repetitions: warm-up, graph capture/instantiate, steady launch. */
    if (name == "ill_conditioned")
        return run_contract_case("ill_conditioned",
                                 pcr_make_ill_conditioned_problem({16, 16, 16, 16, 16, 16, 16, 16, 16}, 7.0),
                                 expectation_t::solve,
                                 3,
                                 nullptr,
                                 1e-9);
    std::fprintf(stderr,
                 "unknown case '%s' "
                 "(uniform|ragged|oob|border|border4|multi_border|"
                 "pair_rhs_compare|fused_root_only|"
                 "border128|border129|border_nonspd|"
                 "b64|b128|b256|b513|nonspd|"
                 "nonfinite|bad_map|ill_conditioned)\n",
                 name.c_str());
    return false;
}

int main(int argc, char **argv)
{
    int count = 0;
    const cudaError_t count_status = cudaGetDeviceCount(&count);
    if (count_status != cudaSuccess || count == 0)
    {
        std::fprintf(stderr, "SKIP: no CUDA device available\n");
        return 77;
    }
    gpu_handles_init();

    bool ok = true;
    if (argc > 1)
    {
        ok = run_named_case(argv[1]);
    }
    else
    {
        for (const char *name : {"uniform",
                                 "ragged",
                                 "oob",
                                 "border",
                                 "border4",
                                 "multi_border",
                                 "pair_rhs_compare",
                                 "fused_root_only",
                                 "border128",
                                 "border129",
                                 "border_nonspd",
                                 "b64",
                                 "b128",
                                 "b256",
                                 "b513",
                                 "nonspd",
                                 "nonfinite",
                                 "bad_map",
                                 "ill_conditioned"})
            ok = run_named_case(name) && ok;
    }

    gpu_handles_destroy();
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
