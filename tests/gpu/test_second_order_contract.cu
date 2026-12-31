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

/* The second-order term of the corrector on blocks of all kinds, against the formula with W^1/2 on the CPU, and its
 * failures. */

#include "ipm_gpu_internal.cuh"
#include "ipm_internal.h"
#include "test_fixture_utils.cuh"
#include "test_require.h"
#include "utils.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace
{

using vector_t = std::vector<double>;

/* Sets the entry (i, j), i >= j, in the vector of a symmetric matrix. */
void set_psd(double *v, int n, int i, int j, double value)
{
    v[j * n - (j * (j - 1)) / 2 + (i - j)] = i == j ? value : CHAINSDP_SQRT2 * value;
}

struct fixture_t
{
    gpu_problem_t *P;
    double *d_x, *d_s, *d_dx, *d_ds, *d_out;

    explicit fixture_t(gpu_problem_t *P) : P(P)
    {
        for (double **vector : {&d_x, &d_s, &d_dx, &d_ds, &d_out})
            checked(cudaMalloc(vector, P->total_dim * sizeof(double)));
    }
    ~fixture_t()
    {
        for (double *vector : {d_x, d_s, d_dx, d_ds, d_out})
            cudaFree(vector);
    }
    void upload(double *vector, const vector_t &v)
    {
        checked(cudaStreamSynchronize(g_gpu.stream));
        checked(cudaMemcpy(vector, v.data(), v.size() * sizeof(double), cudaMemcpyHostToDevice));
    }
    bool solve(const vector_t &dx, const vector_t &ds, vector_t *out)
    {
        upload(d_dx, dx);
        upload(d_ds, ds);
        const bool ok = gpu_second_order_term(P, d_dx, d_ds, d_out) == 0;
        checked(cudaStreamSynchronize(g_gpu.stream));
        checked(cudaMemcpy(out->data(), d_out, out->size() * sizeof(double), cudaMemcpyDeviceToHost));
        return ok;
    }
};

/* S(z) with lambda o z = S^-1(dx) o S(ds), where S is the congruence by W^1/2. */
vector_t on_the_cpu(gpu_problem_t *P, const vector_t &x, const vector_t &s, const vector_t &dx, const vector_t &ds)
{
    ipm_problem_t host = {};
    host.n_cones = P->n_cones;
    host.cones = P->h_cones;
    host.total_dim = P->total_dim;
    ipm_scaling_t *scaling = ipm_scaling_alloc(&host);
    require(scaling && ipm_compute_scaling(&host, x.data(), s.data(), scaling) == 0, "the scaling failed on the CPU");
    vector_t p(P->total_dim), q(p), product(p), lambda(p), z(p), out(p);
    ipm_apply_Si(&host, scaling, dx.data(), p.data());
    ipm_apply_S(&host, scaling, ds.data(), q.data());
    ipm_jordan_product(&host, p.data(), q.data(), product.data());
    ipm_apply_S(&host, scaling, s.data(), lambda.data());
    const int status = ipm_jordan_product_inverse(&host, lambda.data(), product.data(), z.data());
    ipm_apply_S(&host, scaling, z.data(), out.data());
    ipm_scaling_free(scaling);
    require(status == 0, "the Jordan quotient failed on the CPU");
    return out;
}

/* The largest relative difference over the cones. */
double difference(const gpu_problem_t *P, const vector_t &actual, const vector_t &expected)
{
    double worst = 0.0;
    for (int k = 0; k < P->n_cones; ++k)
    {
        double sum = 0.0, scale = 0.0;
        for (int i = P->h_cones[k].offset; i < P->h_cones[k].offset + P->h_cones[k].len; ++i)
        {
            sum += std::pow(actual[i] - expected[i], 2);
            scale += std::pow(expected[i], 2);
        }
        const double relative = std::sqrt(sum / scale);
        worst = relative <= worst ? worst : relative;
    }
    return worst;
}

void check(gpu_problem_t *P)
{
    require(P->soc.present && P->soc.n >= 2, "the fixture has no SOC");
    fixture_t f(P);
    /* Two points that do not commute, and two directions. */
    vector_t x(P->total_dim), s(x), dx(x), ds(x), out(x);
    for (int k = 0; k < P->n_cones; ++k)
    {
        const ipm_cone_t &cone = P->h_cones[k];
        const int at = cone.offset, n = cone.n;
        if (cone.kind != IPM_CONE_PSD)
        {
            for (int i = 0; i < n; ++i)
            {
                x[at + i] = i == 0 ? 2.2 : 0.15 * (i % 2 ? i : -i);
                s[at + i] = i == 0 ? 1.9 : -0.12 * (i % 3 ? i : -i);
                dx[at + i] = 0.25 - 0.08 * i;
                ds[at + i] = -0.4 + 0.11 * i;
            }
            continue;
        }
        for (int j = 0; j < n; ++j)
            for (int i = j; i < n; ++i)
            {
                set_psd(&x[at], n, i, j, i == j ? 2.4 + 0.3 * i + 0.05 * k : 0.15 * (i + j + 1));
                set_psd(&s[at], n, i, j, i == j ? 1.8 + 0.2 * i + 0.04 * k : -0.11 * (i + 2 * j + 1));
                set_psd(&dx[at], n, i, j, i == j ? -0.3 + 0.2 * i - 0.05 * k : -0.11 + 0.03 * (i + 2 * j));
                set_psd(&ds[at], n, i, j, i == j ? 0.5 - 0.1 * i + 0.02 * k : 0.07 - 0.05 * (2 * i + j));
            }
    }
    f.upload(f.d_x, x);
    f.upload(f.d_s, s);
    require(gpu_compute_scaling(P, f.d_x, f.d_s) == 0, "the scaling failed");
    const vector_t expected = on_the_cpu(P, x, s, dx, ds);
    require(f.solve(dx, ds, &out), "the second-order term failed");
    require(difference(P, out, expected) < 1e-11, "the CPU and the GPU differ");

    /* A direction that is not finite, in each cone, and no failure that outlives its operation. */
    for (int k = 0; k < P->n_cones; ++k)
        for (vector_t *direction : {&dx, &ds})
        {
            double &entry = (*direction)[P->h_cones[k].offset];
            const double value = entry;
            entry = std::numeric_limits<double>::quiet_NaN();
            require(!f.solve(dx, ds, &out), "the term of a NaN");
            entry = value;
        }
    require(f.solve(dx, ds, &out) && difference(P, out, expected) < 1e-11, "the term after a failure differs");

    /* The SOC alone: a scaling point whose square overflows or underflows, and one on the boundary. */
    const int n = P->soc.n;
    vector_t lambda(n), scaled(n);
    checked(cudaMemcpy(lambda.data(), P->soc.d_lambda, n * sizeof(double), cudaMemcpyDeviceToHost));
    for (double size : {1e200, 1e-200})
    {
        for (int i = 0; i < n; ++i)
            scaled[i] = lambda[i] * size;
        checked(cudaMemcpy(P->soc.d_lambda, scaled.data(), n * sizeof(double), cudaMemcpyHostToDevice));
        require(f.solve(dx, ds, &out), "the term with a large or small scaling point failed");
        for (int i = P->soc.offset; i < P->soc.offset + n; ++i)
            out[i] *= size;
        require(difference(P, out, expected) < 1e-11, "the term does not follow the size of the scaling point");
    }
    for (int i = 0; i < n; ++i)
        scaled[i] = i < 2 ? 1.0 : 0.0;
    checked(cudaMemcpy(P->soc.d_lambda, scaled.data(), n * sizeof(double), cudaMemcpyHostToDevice));
    require(!f.solve(dx, ds, &out), "a quotient by a point on the boundary");
}

} // namespace

int main()
{
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        return 77;
    try
    {
        chainsdp_problem_t *problem = chainsdp_gpu_test_fixture::make_mixed_problem();
        require(problem, "no problem");
        gpu_problem_t *P = gpu_problem_build(problem);
        chainsdp_problem_free(problem);
        require(P, "no GPU problem");
        check(P);
        gpu_problem_free(P);
        gpu_handles_destroy();
    }
    catch (const std::exception &error)
    {
        std::printf("second-order term: %s\n", error.what());
        return 1;
    }
    std::printf("second-order term: PASS\n");
    return 0;
}
