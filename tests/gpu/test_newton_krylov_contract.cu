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

#include "ipm_gpu_newton_krylov.cuh"
#include "test_fixture_utils.cuh"
#include "test_require.h"
#include "utils.h"

#include <limits>
#include <stdexcept>
#include <vector>

struct DeviceArrays
{
    std::vector<double *> allocations;
    ~DeviceArrays()
    {
        for (double *p : allocations)
            cudaFree(p);
    }
    double *allocate(int n, const std::vector<double> &value = {})
    {
        double *p = nullptr;
        checked(cudaMalloc(&p, (size_t)n * sizeof(double)));
        allocations.push_back(p);
        if (!value.empty())
            checked(cudaMemcpy(p, value.data(), (size_t)n * sizeof(double), cudaMemcpyHostToDevice));
        else
            checked(cudaMemset(p, 0, (size_t)n * sizeof(double)));
        return p;
    }
};
static std::vector<double> download(const double *p, int n)
{
    std::vector<double> value(n);
    checked(cudaStreamSynchronize(g_gpu.stream));
    checked(cudaMemcpy(value.data(), p, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost));
    return value;
}
static std::vector<double> dense_solve(std::vector<double> a, std::vector<double> b)
{
    const int n = (int)b.size();
    for (int k = 0; k < n; ++k)
    {
        int pivot = k;
        for (int i = k + 1; i < n; ++i)
            if (std::fabs(a[(size_t)i * n + k]) > std::fabs(a[(size_t)pivot * n + k]))
                pivot = i;
        require(std::fabs(a[(size_t)pivot * n + k]) > 1e-14, "singular independent dense oracle");
        for (int j = 0; j < n; ++j)
            std::swap(a[(size_t)k * n + j], a[(size_t)pivot * n + j]);
        std::swap(b[k], b[pivot]);
        for (int i = k + 1; i < n; ++i)
        {
            const double factor = a[(size_t)i * n + k] / a[(size_t)k * n + k];
            for (int j = k; j < n; ++j)
                a[(size_t)i * n + j] -= factor * a[(size_t)k * n + j];
            b[i] -= factor * b[k];
        }
    }
    for (int i = n - 1; i >= 0; --i)
    {
        for (int j = i + 1; j < n; ++j)
            b[i] -= a[(size_t)i * n + j] * b[j];
        b[i] /= a[(size_t)i * n + i];
    }
    return b;
}
static double dot(const std::vector<double> &a, const std::vector<double> &b)
{
    long double value = 0.0L;
    for (size_t i = 0; i < a.size(); ++i)
        value += (long double)a[i] * b[i];
    return (double)value;
}

struct newton_case_t
{
    bool nonidentity;     /* x is not s */
    double shift;         /* what the matrix of the solves has on its diagonal in addition */
    double primal_weight; /* that of the primal residual */
    double residual;      /* the size of the primal residual, 0 for that of the fixture */
    double offset;        /* c has the part offset A'1 and y the part offset tau: they cancel and leave rounding */
};

/* Refines the direction zero, or with a shift the one that the shifted matrix gives, and compares it with that of the
 * whole linear system. */
static void run_case(const newton_case_t &test)
{
    const double shift = test.shift, offset = test.offset;
    auto *input = chainsdp_gpu_test_fixture::make_mixed_problem();
    require(input != nullptr, "mixed PSD/SOC fixture failed");
    gpu_problem_t *P = gpu_problem_build(input);
    chainsdp_problem_free(input);
    require(P != nullptr, "GPU build failed");
    try
    {
        DeviceArrays d;
        const int m = P->m, n = P->total_dim, total = 2 * n + m + 2;
        double *x = d.allocate(n), *s = d.allocate(n);
        gpu_cone_identity(P, x);
        gpu_cone_identity(P, s);
        const auto identity = download(s, n);
        std::vector<double> xhost = identity, wdiag(n, 1.0);
        if (test.nonidentity)
        {
            for (int k = 0; k < P->n_cones; ++k)
            {
                const double scale = 0.6 + 0.3 * (k + 1);
                const auto &cone = P->h_cones[k];
                for (int j = 0; j < cone.len; ++j)
                {
                    xhost[cone.offset + j] *= scale;
                    wdiag[cone.offset + j] = scale;
                }
            }
            checked(cudaMemcpy(x, xhost.data(), (size_t)n * sizeof(double), cudaMemcpyHostToDevice));
        }
        require(gpu_compute_scaling(P, x, s) == 0, "test scaling failed");
        std::vector<double> A((size_t)m * n, 0.0), H((size_t)m * m, 0.0);
        for (int i = 0; i < m; ++i)
            for (int p = P->h_A_rowptr[i]; p < P->h_A_rowptr[i + 1]; ++p)
                A[(size_t)i * n + P->h_A_colind[p]] += P->h_A_val[p];
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
                for (int k = 0; k < n; ++k)
                    H[(size_t)i * m + j] += A[(size_t)i * n + k] * wdiag[k] * A[(size_t)j * n + k];
        auto b = download(P->d_b, m);
        std::vector<double> c(n), y(m), rp(m), rd(n), f(n), corr(n), Ac(m, 0.0), pv(m), qv(m);
        const double tau = 1.3, kappa = 0.7, smu = 0.15, rcT = -0.6;
        if (test.residual > 0.0)
        {
            for (int i = 0; i < m; ++i)
            {
                double value = test.residual * (0.2 * i - 0.5);
                for (int j = 0; j < n; ++j)
                    value += A[(size_t)i * n + j] * xhost[j];
                b[i] = value / tau;
            }
            checked(cudaMemcpy(P->d_b, b.data(), (size_t)m * sizeof(double), cudaMemcpyHostToDevice));
        }
        for (int j = 0; j < n; ++j)
        {
            c[j] = 0.07 * std::sin(j + 1.0);
            for (int i = 0; i < m; ++i)
                c[j] += offset * A[(size_t)i * n + j];
            corr[j] = 0.025 * xhost[j];
            f[j] = -xhost[j] + smu * identity[j] - corr[j];
        }
        for (int i = 0; i < m; ++i)
            y[i] = 0.03 * (i + 1) + offset * tau;
        for (int i = 0; i < m; ++i)
        {
            rp[i] = b[i] * tau;
            for (int j = 0; j < n; ++j)
            {
                rp[i] -= A[(size_t)i * n + j] * xhost[j];
                Ac[i] += A[(size_t)i * n + j] * wdiag[j] * c[j];
            }
            qv[i] = Ac[i] + b[i];
            pv[i] = Ac[i] - b[i];
        }
        for (int j = 0; j < n; ++j)
        {
            rd[j] = c[j] * tau - identity[j];
            for (int i = 0; i < m; ++i)
                rd[j] -= A[(size_t)i * n + j] * y[i];
        }
        std::vector<double> shifted = H;
        for (int i = 0; i < m; ++i)
            shifted[(size_t)i * m + i] += shift;
        const auto u2 = dense_solve(shifted, qv);
        const double rg = kappa + dot(c, xhost) - dot(b, y);
        double cwc = 0.0;
        for (int j = 0; j < n; ++j)
            cwc += c[j] * wdiag[j] * c[j];
        const double denominator = dot(pv, u2) - cwc - kappa / tau;
        checked(cudaMemcpy(P->d_c, c.data(), (size_t)n * sizeof(double), cudaMemcpyHostToDevice));

        // Independent monolithic KKT, assembled without Schur elimination.
        std::vector<double> K((size_t)total * total, 0.0), rhs(total, 0.0);
        const int dx0 = 0, ds0 = n, dy0 = 2 * n, dt = 2 * n + m, dk = dt + 1;
        int row = 0;
        for (int i = 0; i < m; ++i, ++row)
        {
            for (int j = 0; j < n; ++j)
                K[(size_t)row * total + dx0 + j] = A[(size_t)i * n + j];
            K[(size_t)row * total + dt] = -b[i];
            rhs[row] = rp[i];
        }
        for (int j = 0; j < n; ++j, ++row)
        {
            for (int i = 0; i < m; ++i)
                K[(size_t)row * total + dy0 + i] = A[(size_t)i * n + j];
            K[(size_t)row * total + ds0 + j] = 1.0;
            K[(size_t)row * total + dt] = -c[j];
            rhs[row] = rd[j];
        }
        for (int j = 0; j < n; ++j, ++row)
        {
            K[(size_t)row * total + dx0 + j] = 1.0;
            K[(size_t)row * total + ds0 + j] = wdiag[j];
            rhs[row] = f[j];
        }
        for (int j = 0; j < n; ++j)
            K[(size_t)row * total + dx0 + j] = c[j];
        for (int i = 0; i < m; ++i)
            K[(size_t)row * total + dy0 + i] = -b[i];
        K[(size_t)row * total + dk] = 1.0;
        rhs[row++] = -rg;
        K[(size_t)row * total + dt] = kappa;
        K[(size_t)row * total + dk] = tau;
        rhs[row] = rcT;
        const auto exact = dense_solve(K, rhs);
        std::vector<double> start(total, 0.0);
        if (shift > 0.0)
        {
            std::vector<double> with_shift = K;
            for (int i = 0; i < m; ++i)
                with_shift[(size_t)i * total + dy0 + i] = shift;
            start = dense_solve(with_shift, rhs);
        }

        gpu_newton_kr_context_t q{};
        q.P = P;
        q.x = x;
        q.rp = d.allocate(m, rp);
        q.rd = d.allocate(n, rd);
        q.sinv = s;
        q.corr = d.allocate(n, corr);
        q.tau_column = d.allocate(m, u2);
        q.pv = d.allocate(m, pv);
        q.dx = d.allocate(n, {start.begin() + dx0, start.begin() + dx0 + n});
        q.ds = d.allocate(n, {start.begin() + ds0, start.begin() + ds0 + n});
        q.dy = d.allocate(m, {start.begin() + dy0, start.begin() + dy0 + m});
        q.ep = d.allocate(m);
        q.wed = d.allocate(n);
        q.at = d.allocate(n);
        q.awed = d.allocate(m);
        q.aec = d.allocate(m);
        q.rhs = d.allocate(m);
        q.sol = d.allocate(m);
        q.tau = tau;
        q.kappa = kappa;
        q.rg = rg;
        q.complementarity_rhs = rcT;
        q.smu = smu;
        q.denominator = denominator;

        gpu_newton_kr_workspace_t w;
        double dtau = start[dt], dkappa = start[dk];
        const double tolerance = 1e-11, rp_norm = std::sqrt(dot(rp, rp));
        auto refine = [&](auto solve)
        {
            gpu_refine_newton_fgmres(q,
                                     solve,
                                     w,
                                     CHAINSDP_GPU_NEWTON_KRYLOV_STEPS,
                                     tolerance,
                                     tolerance,
                                     P->norm_b,
                                     rp_norm,
                                     &dtau,
                                     &dkappa,
                                     0,
                                     test.primal_weight);
        };
        auto direction = [&]()
        {
            std::vector<double> value;
            for (auto part : {download(q.dx, n), download(q.ds, n), download(q.dy, m)})
                value.insert(value.end(), part.begin(), part.end());
            value.push_back(dtau);
            value.push_back(dkappa);
            return value;
        };

        /* A solve that fails or gives no number leaves the direction as it is. */
        refine([](const double *, double *) { return GPU_SCHUR_RESTART_ITERATION; });
        refine(
            [&](const double *, double *output)
            {
                const std::vector<double> bad(m, NAN);
                checked(cudaMemcpy(output, bad.data(), (size_t)m * sizeof(double), cudaMemcpyHostToDevice));
                return 0;
            });
        require(w.preconditioner_failures == 2 && w.improved == 0, "failed solves were not noticed");
        require(direction() == start, "a failed solve changed the direction");

        /* The solves of the shifted matrix precondition the original equations, which decide. */
        refine(
            [&](const double *input_rhs, double *output)
            {
                const auto solution = dense_solve(shifted, download(input_rhs, m));
                checked(cudaMemcpy(output, solution.data(), (size_t)m * sizeof(double), cudaMemcpyHostToDevice));
                return 0;
            });
        const std::vector<double> answer = direction();
        double error = 0.0, size = 1.0, defect = 0.0, primal = 0.0;
        for (int i = 0; i < total; ++i)
        {
            error = std::max(error, std::fabs(answer[i] - exact[i]));
            size = std::max(size, std::fabs(exact[i]));
            long double residual = rhs[i];
            for (int j = 0; j < total; ++j)
                residual -= (long double)K[(size_t)i * total + j] * answer[j];
            defect = std::max(defect, std::fabs((double)residual));
            if (i < m)
                primal += (double)(residual * residual);
        }
        primal = std::sqrt(primal);
        std::printf("Newton FGMRES nonidentity=%d shift=%g weight=%g offset=%g: steps=%llu certified=%llu "
                    "oracle-error=%.3e of %.3e defect=%.3e primal=%.3e\n",
                    test.nonidentity ? 1 : 0,
                    shift,
                    test.primal_weight,
                    offset,
                    w.total_steps,
                    w.certified,
                    error,
                    size,
                    defect,
                    primal);
        require(w.improved == 1, "no step was kept");
        if (offset > 0.0)
        {
            /* Rounding keeps an equation above the tolerance: the steps are kept, and no more of them are tried. */
            require(w.certified == 0 && w.total_steps <= 3 && primal < 1e-3 * rp_norm, "refinement down to rounding");
            require(error < 1e-8 * size, "independent KKT oracle disagrees with rounding");
        }
        else
        {
            require(w.certified == 1 && defect < 1e-10, "the original Newton equations were not solved");
            require(error < 1e-10, "independent KKT oracle disagrees");
            require(primal <= 1.01 * tolerance * (1.0 + rp_norm) / test.primal_weight,
                    "the weight of the primal residual");
        }

        /* A direction that is accurate enough is left alone. */
        refine([](const double *, double *) { return GPU_SCHUR_RESTART_ITERATION; });
        require(w.forcing_skips == 1 && w.preconditioner_failures == 2 && direction() == answer,
                "an accurate direction was refined again");
    }
    catch (...)
    {
        gpu_problem_free(P);
        throw;
    }
    gpu_problem_free(P);
}

int main()
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
        return 77;
    int result = 0;
    try
    {
        gpu_handles_init();
        run_case({false, 0.0, 1.0, 0.0, 0.0});
        run_case({true, 0.0, 1.0, 0.0, 0.0});
        run_case({true, 0.3, 1.0, 0.0, 0.0});
        run_case({true, 0.3, CHAINSDP_AUTO_SPARSE_FREE_PRIMAL_WEIGHT, 0.0, 0.0});
        run_case({true, 1e-8, 1.0, 1e-6, 1e6});
    }
    catch (const std::exception &e)
    {
        std::fprintf(stderr, "Newton FGMRES contract: %s\n", e.what());
        result = 1;
    }
    gpu_handles_destroy();
    return result;
}
