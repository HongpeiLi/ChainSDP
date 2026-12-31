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

/* Every operation on PSD blocks against its definition, for orders on both sides of each change of method: a thread per
 * block up to order 4, a warp up to CHAINSDP_GPU_SMALL_CONE_MAX_ORDER, the batched libraries above, but the step length
 * by a kernel of our own up to CHAINSDP_GPU_TRIDIAGONAL_STEP_MAX_ORDER. The pairs X and S look like those of a late
 * iteration: eigenvalues far apart, and X S near a multiple of the identity. */

#include "ipm_gpu_internal.cuh"
#include "test_require.h"
#include "utils.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace
{

constexpr int kLimit = CHAINSDP_GPU_SMALL_CONE_MAX_ORDER;
constexpr int kOrders[] = {
    1, 2, 3, 4, 5, 8, kLimit - 1, kLimit, kLimit + 1, 40, CHAINSDP_GPU_TRIDIAGONAL_STEP_MAX_ORDER + 4};

using vector_t = std::vector<double>;

std::mt19937_64 generator(20261230);

double uniform(double low, double high)
{
    return std::uniform_real_distribution<double>(low, high)(generator);
}

/* A symmetric or general matrix by columns. */
struct matrix_t
{
    int n;
    vector_t entry;
    explicit matrix_t(int n) : n(n), entry((size_t)n * n)
    {
    }
    double &operator()(int i, int j)
    {
        return entry[i + (size_t)j * n];
    }
    double operator()(int i, int j) const
    {
        return entry[i + (size_t)j * n];
    }
};

matrix_t operator*(const matrix_t &A, const matrix_t &B)
{
    matrix_t C(A.n);
    for (int j = 0; j < A.n; ++j)
        for (int k = 0; k < A.n; ++k)
            for (int i = 0; i < A.n; ++i)
                C(i, j) += A(i, k) * B(k, j);
    return C;
}

matrix_t combine(double a, const matrix_t &A, double b, const matrix_t &B)
{
    matrix_t C(A.n);
    for (size_t t = 0; t < C.entry.size(); ++t)
        C.entry[t] = a * A.entry[t] + b * B.entry[t];
    return C;
}

matrix_t transpose(const matrix_t &A)
{
    matrix_t C(A.n);
    for (int j = 0; j < A.n; ++j)
        for (int i = 0; i < A.n; ++i)
            C(i, j) = A(j, i);
    return C;
}

matrix_t diagonal(const double *d, int n)
{
    matrix_t C(n);
    for (int i = 0; i < n; ++i)
        C(i, i) = d[i];
    return C;
}

double norm(const matrix_t &A)
{
    double sum = 0.0;
    for (double value : A.entry)
        sum += value * value;
    return std::sqrt(sum);
}

matrix_t random_orthogonal(int n)
{
    matrix_t Q(n);
    for (double &value : Q.entry)
        value = uniform(-1.0, 1.0);
    for (int pass = 0; pass < 2; ++pass)
        for (int j = 0; j < n; ++j)
        {
            for (int k = 0; k <= j; ++k)
            {
                double dot = 0.0;
                for (int i = 0; i < n; ++i)
                    dot += Q(i, j) * Q(i, k);
                for (int i = 0; i < n; ++i)
                    Q(i, j) = k < j ? Q(i, j) - dot * Q(i, k) : Q(i, j) / std::sqrt(dot);
            }
        }
    return Q;
}

/* The vector of a symmetric matrix, as in the solver: the lower triangle by columns, times sqrt(2) off the diagonal. */
void pack(const matrix_t &A, double *v)
{
    for (int j = 0; j < A.n; ++j)
        for (int i = j; i < A.n; ++i)
            *v++ = i == j ? A(i, i) : 0.5 * CHAINSDP_SQRT2 * (A(i, j) + A(j, i));
}

matrix_t unpack(const double *v, int n)
{
    matrix_t A(n);
    for (int j = 0; j < n; ++j)
        for (int i = j; i < n; ++i)
            A(i, j) = A(j, i) = i == j ? *v++ : *v++ * CHAINSDP_INV_SQRT2;
    return A;
}

/* Blocks of all orders; more than a thread block of those that take a thread. */
chainsdp_problem_t *make_blocks()
{
    std::vector<int> order, constraint, block, zero;
    vector_t value;
    for (int copy = 0; copy < 300; ++copy)
        for (int n : kOrders)
            if (n <= 4 || copy < (n <= 40 ? 12 : 2))
            {
                block.push_back((int)order.size());
                order.push_back(n);
                constraint.push_back(0);
                zero.push_back(0);
                value.push_back(1.0);
            }
    double rhs = 1.0;
    chainsdp_psd_constraint_t psd = {constraint.data(), block.data(), zero.data(), zero.data(), value.data()};
    chainsdp_model_t model = {};
    model.psd_constraints = &psd;
    model.right_hand_side = &rhs;
    model.psd_block_orders = order.data();
    model.num_constraints = 1;
    model.num_psd_blocks = (int)order.size();
    model.psd_constraint_nnz = (int)value.size();
    return chainsdp_problem_create(&model);
}

struct device_vector_t
{
    double *data = nullptr;
    int size;
    explicit device_vector_t(int size) : size(size)
    {
        checked(cudaMalloc(&data, size * sizeof(double)));
    }
    device_vector_t(const device_vector_t &) = delete;
    ~device_vector_t()
    {
        cudaFree(data);
    }
    void set(const vector_t &v)
    {
        checked(cudaStreamSynchronize(g_gpu.stream));
        checked(cudaMemcpy(data, v.data(), size * sizeof(double), cudaMemcpyHostToDevice));
    }
};

vector_t download(const double *data, size_t size)
{
    vector_t v(size);
    checked(cudaStreamSynchronize(g_gpu.stream));
    checked(cudaMemcpy(v.data(), data, size * sizeof(double), cudaMemcpyDeviceToHost));
    return v;
}

/* The largest relative error of each identity over the blocks of an order. */
struct errors_t
{
    static constexpr int count = 6;
    static constexpr const char *name[count] = {
        "W S W = X", "G' H = I", "G' S G = lambda", "the product with W", "the second-order term", "the inverse"};
    double value[count] = {};
    void see(int k, double error)
    {
        if (!(error <= value[k]))
            value[k] = error;
    }
};

struct fixture_t
{
    gpu_problem_t *P;
    vector_t x, s, v, d;
    std::vector<matrix_t> X, S, V, D;
    std::vector<double> step; /* where X + step D meets the boundary */

    explicit fixture_t(gpu_problem_t *P) : P(P), x(P->total_dim), s(x), v(x), d(x)
    {
        for (int k = 0; k < P->n_cones; ++k)
        {
            const int n = P->h_cones[k].n, at = P->h_cones[k].offset;
            const matrix_t U = random_orthogonal(n), R = random_orthogonal(n);
            vector_t root(n), inverse_root(n), mu(n), move(n);
            double lowest = 0.0;
            for (int i = 0; i < n; ++i)
            {
                root[i] = std::pow(10.0, uniform(-1.0, 1.0));
                inverse_root[i] = 1.0 / root[i];
                mu[i] = 1e-4 * uniform(0.5, 1.5);
                move[i] = uniform(-2.0, 2.0);
                lowest = std::fmin(lowest, move[i]);
            }
            /* X = C C', S = C^-T diag(mu) C^-1 and D = C diag(move) C'. */
            const matrix_t C = U * diagonal(root.data(), n) * R;
            const matrix_t inverse_C = transpose(R) * diagonal(inverse_root.data(), n) * transpose(U);
            pack(C * transpose(C), &x[at]);
            pack(transpose(inverse_C) * diagonal(mu.data(), n) * inverse_C, &s[at]);
            pack(C * diagonal(move.data(), n) * transpose(C), &d[at]);
            for (int t = 0; t < P->h_cones[k].len; ++t)
                v[at + t] = uniform(-1.0, 1.0);
            X.push_back(unpack(&x[at], n));
            S.push_back(unpack(&s[at], n));
            V.push_back(unpack(&v[at], n));
            D.push_back(unpack(&d[at], n));
            step.push_back(lowest < 0.0 ? -1.0 / lowest : 1e30);
        }
    }
};

void check_identities(const fixture_t &f, device_vector_t &x, device_vector_t &s, device_vector_t &v)
{
    gpu_problem_t *P = f.P;
    device_vector_t out(P->total_dim), d(P->total_dim);
    x.set(f.x);
    s.set(f.s);
    v.set(f.v);
    d.set(f.d);
    require(gpu_compute_scaling(P, x.data, s.data) == 0, "the scaling failed");
    gpu_apply_WtW(P, v.data, out.data);
    const vector_t product = download(out.data, P->total_dim);
    require(gpu_second_order_term(P, d.data, v.data, out.data) == 0, "the second-order term failed");
    const vector_t second_order = download(out.data, P->total_dim);
    require(gpu_cone_inverse(P, s.data, out.data) == 0, "the inverse failed");
    const vector_t inverse = download(out.data, P->total_dim);

    bool ok = true;
    for (int gi = 0; gi < P->n_groups; ++gi)
    {
        const gpu_psd_group_t &g = P->groups[gi];
        const int n = g.n;
        const size_t matrices = (size_t)g.ncones * g.n2;
        const vector_t all_W = download(g.d_W, matrices), all_G = download(g.d_G, matrices);
        const vector_t all_H = download(g.d_H, matrices), all_lambda = download(g.d_lambda, (size_t)g.ncones * n);
        errors_t errors;
        for (int k = 0; k < P->n_cones; ++k)
        {
            if (P->cone_group[k] != gi)
                continue;
            const auto matrix = [&](const vector_t &all)
            {
                matrix_t A(n);
                const auto start = all.begin() + (size_t)P->cone_slot[k] * g.n2;
                A.entry.assign(start, start + g.n2);
                return A;
            };
            const auto difference = [](const matrix_t &A, const matrix_t &B) { return norm(combine(1.0, A, -1.0, B)); };
            const int at = P->h_cones[k].offset;
            const matrix_t &X = f.X[k], &S = f.S[k], &V = f.V[k], &D = f.D[k];
            const matrix_t W = matrix(all_W), G = matrix(all_G), H = matrix(all_H);
            const matrix_t lambda = diagonal(&all_lambda[(size_t)P->cone_slot[k] * n], n);
            const matrix_t identity = diagonal(vector_t(n, 1.0).data(), n);
            errors.see(0, difference(W * S * W, X) / (norm(W) * norm(W) * norm(S)));
            errors.see(1, difference(transpose(G) * H, identity) / (norm(G) * norm(H)));
            errors.see(2, difference(transpose(G) * S * G, lambda) / (norm(W) * norm(S)));
            errors.see(3, difference(unpack(&product[at], n), W * V * W) / (norm(W) * norm(W) * norm(V)));
            /* C with W S C + C S W = D V W + W V D, and the size of the terms that make it. */
            const matrix_t C = unpack(&second_order[at], n), left = W * S * C, right = D * V * W;
            const double scaled_D = norm(transpose(H) * D * H), scaled_V = norm(transpose(G) * V * G);
            errors.see(
                4,
                difference(combine(1.0, left, 1.0, transpose(left)), combine(1.0, right, 1.0, transpose(right))) /
                    (norm(W) * (scaled_D * scaled_V + norm(H) * norm(H) * norm(D) * norm(G) * norm(G) * norm(V))));
            const matrix_t inverse_S = unpack(&inverse[at], n);
            errors.see(5, difference(inverse_S * S, identity) / (norm(inverse_S) * norm(S)));
        }
        const double tolerance = g.small ? 1e-14 * n + 2e-14 : 1e-11;
        for (int k = 0; k < errors_t::count; ++k)
            if (!(errors.value[k] <= tolerance))
            {
                std::printf("order %d: %s has the error %.1e\n", n, errors_t::name[k], errors.value[k]);
                ok = false;
            }
    }
    require(ok, "an identity does not hold");
}

/* The steps of one order at a time; the directions of the other blocks are zero. */
void check_steps(const fixture_t &f, device_vector_t &x, device_vector_t &d)
{
    gpu_problem_t *P = f.P;
    x.set(f.x);
    d.set(vector_t(P->total_dim, 0.0));
    require(gpu_max_step(P, x.data, d.data) == 1e30, "a zero direction has a step");
    for (int n : kOrders)
    {
        vector_t direction(P->total_dim, 0.0);
        double expected = 1e30;
        for (int k = 0; k < P->n_cones; ++k)
            if (P->h_cones[k].n == n)
            {
                const auto start = f.d.begin() + P->h_cones[k].offset;
                std::copy(start, start + P->h_cones[k].len, direction.begin() + P->h_cones[k].offset);
                expected = std::fmin(expected, f.step[k]);
            }
        d.set(direction);
        const double step = gpu_max_step(P, x.data, d.data);
        if (!(std::fabs(step - expected) <= 1e-11 * expected))
        {
            std::printf("order %d: the step is %.17g instead of %.17g\n", n, step, expected);
            require(false, "a wrong step");
        }
    }
}

/* One bad block of each order fails the operation, and only that one. */
void check_failures(const fixture_t &f, device_vector_t &x, device_vector_t &s, device_vector_t &v)
{
    gpu_problem_t *P = f.P;
    device_vector_t out(P->total_dim);
    for (int n : kOrders)
    {
        int k = P->n_cones - 1;
        while (P->h_cones[k].n != n)
            --k;
        const int last = P->h_cones[k].offset + P->h_cones[k].len - 1; /* the entry (n, n) */
        vector_t bad = f.x;
        bad[last] = -1.0;
        x.set(bad);
        s.set(f.s);
        require(gpu_compute_scaling(P, x.data, s.data) != 0, "a scaling of an indefinite block");
        require(gpu_cone_inverse(P, x.data, out.data) != 0, "an inverse of an indefinite block");
        require(gpu_max_step(P, x.data, s.data) == 0.0, "a step from an indefinite block");
        bad[last] = std::numeric_limits<double>::quiet_NaN();
        x.set(bad);
        require(gpu_compute_scaling(P, x.data, s.data) != 0, "a scaling of a block with a NaN");
        x.set(f.x);
        bad = f.s;
        bad[last] = -1.0;
        s.set(bad);
        require(gpu_compute_scaling(P, x.data, s.data) != 0, "a scaling with an indefinite slack");
        s.set(f.s);
        require(gpu_compute_scaling(P, x.data, s.data) == 0, "a failure outlives its operation");
        bad = f.v;
        bad[last] = std::numeric_limits<double>::infinity();
        v.set(bad);
        require(gpu_second_order_term(P, v.data, s.data, out.data) != 0, "a second-order term that is not finite");
        require(gpu_max_step(P, x.data, v.data) == 0.0, "a step along a direction that is not finite");
    }
}

} // namespace

int main()
{
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        return 77;
    try
    {
        chainsdp_problem_t *problem = make_blocks();
        require(problem, "no problem");
        gpu_problem_t *P = gpu_problem_build(problem);
        chainsdp_problem_free(problem);
        require(P, "no GPU problem");
        {
            const fixture_t fixture(P);
            device_vector_t a(P->total_dim), b(P->total_dim), c(P->total_dim);
            check_identities(fixture, a, b, c);
            check_steps(fixture, a, b);
            check_failures(fixture, a, b, c);
        }
        gpu_problem_free(P);
        gpu_handles_destroy();
    }
    catch (const std::exception &error)
    {
        std::printf("cone algebra: %s\n", error.what());
        return 1;
    }
    std::printf("cone algebra: PASS\n");
    return 0;
}
