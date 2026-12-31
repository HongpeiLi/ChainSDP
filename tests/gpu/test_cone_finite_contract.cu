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
#include "parser.h"
#include "test_fixture_utils.cuh"
#include "utils.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

__global__ static void negate_vector(double *values, int count)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
        values[index] = -values[index];
}

static chainsdp_problem_t *load_problem(const char *path)
{
    chainsdp_model_t *basic = chainsdp_model_read(path);
    if (!basic)
        return nullptr;
    chainsdp_problem_t *prob = chainsdp_problem_create(basic);
    chainsdp_model_free(basic);
    return prob;
}

static int first_psd_offset(const gpu_problem_t *P, int n)
{
    for (int k = 0; k < P->n_cones; ++k)
        if (P->h_cones[k].kind == IPM_CONE_PSD && P->h_cones[k].n == n)
            return P->h_cones[k].offset;
    return -1;
}

static bool reset_identity(gpu_problem_t *P, double *d_x, double *d_s)
{
    gpu_cone_identity(P, d_x);
    gpu_cone_identity(P, d_s);
    return gpu_compute_scaling(P, d_x, d_s) == 0;
}

static bool check_n1_overflow(const chainsdp_problem_t *prob)
{
    gpu_problem_t *P = gpu_problem_build(prob);
    if (!P)
        return false;
    double *d_x = nullptr, *d_s = nullptr;
    cudaMalloc(&d_x, (size_t)P->total_dim * sizeof(double));
    cudaMalloc(&d_s, (size_t)P->total_dim * sizeof(double));
    int off = first_psd_offset(P, 1);
    bool ok = off >= 0 && reset_identity(P, d_x, d_s);
    if (ok)
    {
        const double huge = std::numeric_limits<double>::max();
        const double tiny = std::numeric_limits<double>::denorm_min(); /* x / s has a root that overflows */
        cudaMemcpyAsync(d_x + off, &huge, sizeof(double), cudaMemcpyHostToDevice, g_gpu.stream);
        cudaMemcpyAsync(d_s + off, &tiny, sizeof(double), cudaMemcpyHostToDevice, g_gpu.stream);
        ok = gpu_compute_scaling(P, d_x, d_s) != 0;
    }
    cudaFree(d_x);
    cudaFree(d_s);
    gpu_problem_free(P);
    return ok;
}

static bool check_n2_and_soc(const chainsdp_problem_t *prob)
{
    gpu_problem_t *P = gpu_problem_build(prob);
    if (!P)
        return false;
    double *d_x = nullptr, *d_s = nullptr, *d_out = nullptr;
    cudaMalloc(&d_x, (size_t)P->total_dim * sizeof(double));
    cudaMalloc(&d_s, (size_t)P->total_dim * sizeof(double));
    cudaMalloc(&d_out, (size_t)P->total_dim * sizeof(double));
    int off2 = first_psd_offset(P, 2);
    bool ok = off2 >= 0 && P->soc.present && P->soc.n >= 2 && reset_identity(P, d_x, d_s);

    /* The grouped status reduction and the full-block SOC kernels must preserve
     * the successful-path values, not merely reject non-finite inputs.  Cone
     * identity is self-inverse; moving along -identity reaches every cone
     * boundary at alpha=1 (the public SOC fraction-to-boundary guard is .9995). */
    if (ok)
    {
        gpu_cone_identity(P, d_x);
        ok = gpu_cone_inverse(P, d_x, d_out) == 0;
        std::vector<double> identity((size_t)P->total_dim);
        std::vector<double> inverse((size_t)P->total_dim);
        if (ok)
        {
            cudaMemcpy(identity.data(), d_x, identity.size() * sizeof(double), cudaMemcpyDeviceToHost);
            cudaMemcpy(inverse.data(), d_out, inverse.size() * sizeof(double), cudaMemcpyDeviceToHost);
            for (int i = 0; i < P->total_dim; ++i)
                ok = ok && std::isfinite(inverse[i]) && std::fabs(identity[i] - inverse[i]) <= 1e-12;
        }
        gpu_cone_identity(P, d_s);
        negate_vector<<<(P->total_dim + 255) / 256, 256, 0, g_gpu.stream>>>(d_s, P->total_dim);
        const double step = gpu_max_step(P, d_x, d_s);
        ok = ok && std::isfinite(step) && std::fabs(step - 0.9995) <= 1e-10;
    }

    if (ok)
    {
        const double inf = std::numeric_limits<double>::infinity();
        cudaMemcpyAsync(d_x + off2 + 2, &inf, sizeof(double), cudaMemcpyHostToDevice, g_gpu.stream);
        ok = gpu_compute_scaling(P, d_x, d_s) != 0;
    }
    if (ok)
    {
        ok = reset_identity(P, d_x, d_s);
        const double nan = std::numeric_limits<double>::quiet_NaN();
        cudaMemcpyAsync(d_s + P->soc.offset + 1, &nan, sizeof(double), cudaMemcpyHostToDevice, g_gpu.stream);
        ok = gpu_compute_scaling(P, d_x, d_s) != 0;
    }
    if (ok)
    {
        gpu_cone_identity(P, d_x);
        const double inf = std::numeric_limits<double>::infinity();
        cudaMemcpyAsync(d_x + P->soc.offset + 1, &inf, sizeof(double), cudaMemcpyHostToDevice, g_gpu.stream);
        ok = gpu_cone_inverse(P, d_x, d_out) != 0;
    }

    cudaFree(d_x);
    cudaFree(d_s);
    cudaFree(d_out);
    gpu_problem_free(P);
    return ok;
}

static bool check_n3_post_vendor_finite(const chainsdp_problem_t *prob)
{
    gpu_problem_t *P = gpu_problem_build(prob);
    if (!P)
        return false;
    double *d_x = nullptr, *d_s = nullptr, *d_out = nullptr;
    cudaMalloc(&d_x, (size_t)P->total_dim * sizeof(double));
    cudaMalloc(&d_s, (size_t)P->total_dim * sizeof(double));
    cudaMalloc(&d_out, (size_t)P->total_dim * sizeof(double));
    const int off = first_psd_offset(P, 3);
    bool ok = off >= 0 && reset_identity(P, d_x, d_s);

    /* A device POTRF/eigen positivity failure is recorded asynchronously and
     * the rest of that group's vendor pipeline is allowed to drain.  Verify the
     * continuation remains fail-closed instead of turning a numerical info code
     * into a process-level CUDA/vendor error. */
    if (ok)
    {
        gpu_cone_identity(P, d_x);
        gpu_cone_identity(P, d_s);
        const double negative = -1.0;
        cudaMemcpyAsync(d_s + off, &negative, sizeof(double), cudaMemcpyHostToDevice, g_gpu.stream);
        ok = gpu_compute_scaling(P, d_x, d_s) != 0;
    }
    if (ok)
    {
        gpu_cone_identity(P, d_x);
        gpu_cone_identity(P, d_s);
        const double negative = -1.0;
        cudaMemcpyAsync(d_x + off, &negative, sizeof(double), cudaMemcpyHostToDevice, g_gpu.stream);
        ok = gpu_compute_scaling(P, d_x, d_s) != 0;
    }
    if (ok)
    {
        gpu_cone_identity(P, d_x);
        const double negative = -1.0;
        cudaMemcpyAsync(d_x + off, &negative, sizeof(double), cudaMemcpyHostToDevice, g_gpu.stream);
        ok = gpu_cone_inverse(P, d_x, d_out) != 0;
    }

    /* All inputs are finite and strictly positive, but this dynamic range makes
     * the inverse overflow after a successful POTRF.  The post-TRSM finite scan
     * must reject it rather than exposing Inf to the Newton equations. */
    if (ok)
    {
        gpu_cone_identity(P, d_x);
        const double tiny = std::numeric_limits<double>::denorm_min();
        const int diag_indices[] = {0, 3, 5};
        for (int diag : diag_indices)
            cudaMemcpyAsync(d_x + off + diag, &tiny, sizeof(double), cudaMemcpyHostToDevice, g_gpu.stream);
        ok = gpu_cone_inverse(P, d_x, d_out) != 0;
    }

    cudaFree(d_x);
    cudaFree(d_s);
    cudaFree(d_out);
    gpu_problem_free(P);
    return ok;
}

int main(int argc, char **argv)
{
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        return 77;
    if (argc != 1 && argc != 2 && argc != 4)
    {
        std::fprintf(stderr,
                     "usage: %s [mixed_problem.npz | "
                     "problem_with_n1.npz mixed_n2_soc.npz psd3.npz]\n",
                     argv[0]);
        return 2;
    }

    chainsdp_problem_t *shared_prob = nullptr;
    chainsdp_problem_t *n1_prob = nullptr;
    chainsdp_problem_t *mixed_prob = nullptr;
    chainsdp_problem_t *n3_prob = nullptr;
    if (argc == 1)
    {
        shared_prob = chainsdp_gpu_test_fixture::make_mixed_problem();
        n1_prob = mixed_prob = n3_prob = shared_prob;
    }
    else if (argc == 2)
    {
        shared_prob = load_problem(argv[1]);
        n1_prob = mixed_prob = n3_prob = shared_prob;
    }
    else
    {
        n1_prob = load_problem(argv[1]);
        mixed_prob = load_problem(argv[2]);
        n3_prob = load_problem(argv[3]);
    }
    if (!n1_prob || !mixed_prob || !n3_prob)
    {
        if (shared_prob)
        {
            chainsdp_problem_free(shared_prob);
        }
        else
        {
            chainsdp_problem_free(n1_prob);
            chainsdp_problem_free(mixed_prob);
            chainsdp_problem_free(n3_prob);
        }
        return 2;
    }
    const bool n1_ok = check_n1_overflow(n1_prob);
    const bool mixed_ok = check_n2_and_soc(mixed_prob);
    const bool n3_ok = check_n3_post_vendor_finite(n3_prob);
    if (shared_prob)
    {
        chainsdp_problem_free(shared_prob);
    }
    else
    {
        chainsdp_problem_free(n1_prob);
        chainsdp_problem_free(mixed_prob);
        chainsdp_problem_free(n3_prob);
    }
    gpu_handles_destroy();

    std::printf("cone finite contract: n1=%s n2+soc=%s n3-post-vendor=%s\n",
                n1_ok ? "PASS" : "FAIL",
                mixed_ok ? "PASS" : "FAIL",
                n3_ok ? "PASS" : "FAIL");
    return (n1_ok && mixed_ok && n3_ok) ? EXIT_SUCCESS : EXIT_FAILURE;
}
