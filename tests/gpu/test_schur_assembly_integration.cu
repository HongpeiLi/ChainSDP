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

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct AssemblySnapshot
{
    std::vector<int> rowptr;
    std::vector<int> colind;
    std::vector<double> values;
    bool repeat_bitwise = true;
    double definition_error = 0.0; /* of a problem without free variables */
};

/* The way a fixture is made for. PER_CONE is a grouped one without its maps, as when the memory for them is missing. */
enum Path
{
    ANY,
    SELECTOR,
    GROUPED,
    GROUPED_SELECTOR,
    PER_CONE
};

/* Whether a group takes the path; PER_CONE takes the maps away. */
static bool takes_path(gpu_schur_t *S, Path path)
{
    bool found = path == ANY;
    for (int gi = 0; gi < S->ngroups; ++gi)
    {
        gpu_schur_group_t *group = &S->groups[gi];
        const bool mapped = group->d_ordered_scatter_targets != nullptr;
        found |= path == SELECTOR && group->use_selector_direct;
        found |= path == GROUPED && mapped && !group->use_selector_direct;
        found |= path == GROUPED_SELECTOR && mapped && group->use_selector_direct;
        found |= path == PER_CONE && mapped;
        if (path != PER_CONE)
            continue;
        cudaFree(group->d_ordered_scatter_targets);
        cudaFree(group->d_ordered_scatter_items);
        cudaFree(group->d_item_cones);
        group->d_ordered_scatter_targets = group->d_ordered_scatter_items = nullptr;
        group->d_item_cones = nullptr;
    }
    return found;
}

/* The largest error of H, over its largest entry, against its definition: H_ij is the sum of <A_i, W A_j W> over the
 * cones. */
static double definition_error(const gpu_problem_t *P, const gpu_schur_t *S, const AssemblySnapshot &H)
{
    const int m = P->m;
    std::vector<double> reference((size_t)m * m, 0.0), diagonal((size_t)m);
    for (int k = 0; k < P->n_cones; ++k)
    {
        const ipm_cone_t &cone = P->h_cones[k];
        const int n = cone.n;
        const size_t n2 = (size_t)n * n;
        const auto product = [n, n2](const std::vector<double> &A, const std::vector<double> &B)
        {
            std::vector<double> C(n2, 0.0);
            for (int j = 0; j < n; ++j)
                for (int l = 0; l < n; ++l)
                    for (int i = 0; i < n; ++i)
                        C[i + j * n] += A[i + l * n] * B[l + j * n];
            return C;
        };
        std::vector<double> W(n2);
        cudaMemcpy(W.data(),
                   P->groups[P->cone_group[k]].d_W + (size_t)P->cone_slot[k] * n2,
                   n2 * sizeof(double),
                   cudaMemcpyDeviceToHost);
        std::vector<int> rows;
        std::vector<std::vector<double>> A;
        for (int row = 0; row < m; ++row)
        {
            std::vector<double> coefficient(n2, 0.0);
            bool touches = false;
            for (int p = P->h_A_rowptr[row]; p < P->h_A_rowptr[row + 1]; ++p)
                for (int j = 0; j < n; ++j)
                    for (int i = j; i < n; ++i)
                        if (P->h_A_colind[p] == cone.offset + ipm_svec_index(n, i, j))
                        {
                            const double value = i == j ? P->h_A_val[p] : P->h_A_val[p] / std::sqrt(2.0);
                            coefficient[i + j * n] = coefficient[j + i * n] = value;
                            touches = true;
                        }
            if (!touches)
                continue;
            rows.push_back(row);
            A.push_back(coefficient);
        }
        for (size_t b = 0; b < rows.size(); ++b)
        {
            const std::vector<double> image = product(product(W, A[b]), W);
            for (size_t a = 0; a < rows.size(); ++a)
                for (size_t t = 0; t < n2; ++t)
                    reference[(size_t)rows[a] * m + rows[b]] += A[a][t] * image[t];
        }
    }
    cudaMemcpy(diagonal.data(), S->d_unregularized_diag, diagonal.size() * sizeof(double), cudaMemcpyDeviceToHost);
    double largest = 0.0, error = 0.0;
    for (int row = 0; row < m; ++row)
        for (int p = H.rowptr[row]; p < H.rowptr[row + 1]; ++p)
        {
            const double expected = reference[(size_t)row * m + H.colind[p]];
            const double value = H.colind[p] == row ? diagonal[row] : H.values[p];
            largest = std::max(largest, std::fabs(expected));
            error = std::max(error, std::fabs(value - expected));
        }
    return error / largest;
}

static bool assemble(const chainsdp_problem_t *prob,
                     schur_triangle_t triangle,
                     Path path,
                     bool graph,
                     bool verify_repeat,
                     bool nontrivial_psd_scaling,
                     AssemblySnapshot *out)
{
    gpu_problem_t *P = gpu_problem_build(prob);
    if (!P)
        return false;
    gpu_schur_t *S = gpu_schur_setup(P, triangle);
    if (!S)
    {
        gpu_problem_free(P);
        return false;
    }
    S->use_assemble_graph = graph ? 1 : 0;
    if (!takes_path(S, path))
    {
        std::fprintf(stderr, "no group of the fixture takes path %d\n", (int)path);
        gpu_schur_free(S);
        gpu_problem_free(P);
        return false;
    }

    double *d_x = nullptr, *d_s = nullptr;
    cudaMalloc(&d_x, (size_t)P->total_dim * sizeof(double));
    cudaMalloc(&d_s, (size_t)P->total_dim * sizeof(double));
    gpu_cone_identity(P, d_x);
    gpu_cone_identity(P, d_s);
    if (nontrivial_psd_scaling)
    {
        std::vector<double> h_x((size_t)P->total_dim, 0.0);
        std::vector<double> h_s((size_t)P->total_dim, 0.0);
        const double sqrt_two = std::sqrt(2.0);
        for (int k = 0; k < P->n_cones; ++k)
        {
            const ipm_cone_t &cone = P->h_cones[k];
            if (cone.kind == IPM_CONE_SOC)
            {
                h_x[(size_t)cone.offset] = 1.0;
                h_s[(size_t)cone.offset] = 1.0;
                continue;
            }
            for (int j = 0; j < cone.n; ++j)
            {
                for (int i = j; i < cone.n; ++i)
                {
                    const bool diagonal = i == j;
                    /* Strictly diagonally dominant, distinct X/S matrices produce a
                     * dense non-scalar NT scaling W while remaining comfortably SPD. */
                    const int t = k % 8;
                    const double xv = diagonal ? 1.5 + 0.12 * i + 0.03 * t : 0.012 * (1 + i + 2 * j + t);
                    const double sv = diagonal ? 1.1 + 0.09 * i + 0.02 * t : -0.007 * (1 + 2 * i + j + t);
                    const size_t pos = (size_t)cone.offset + (size_t)ipm_svec_index(cone.n, i, j);
                    h_x[pos] = diagonal ? xv : sqrt_two * xv;
                    h_s[pos] = diagonal ? sv : sqrt_two * sv;
                }
            }
        }
        cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(double), cudaMemcpyHostToDevice, g_gpu.stream);
        cudaMemcpyAsync(d_s, h_s.data(), h_s.size() * sizeof(double), cudaMemcpyHostToDevice, g_gpu.stream);
    }
    if (gpu_compute_scaling(P, d_x, d_s) != 0)
    {
        cudaFree(d_x);
        cudaFree(d_s);
        gpu_schur_free(S);
        gpu_problem_free(P);
        return false;
    }

    /* Assembly plus the same tiny diagonal shift, without constructing cuDSS. */
    S->skip_chol = 1;
    if (gpu_schur_factor(S, P, nullptr) != 0)
    {
        cudaFree(d_x);
        cudaFree(d_s);
        gpu_schur_free(S);
        gpu_problem_free(P);
        return false;
    }
    /* Change the scaling matrices, then factor again.  With graph=true this is
     * the replay path (not merely capture+first launch), and verifies that the
     * captured graph reads current W values rather than stale setup data. */
    const double x_scale = 1.7;
    const double s_scale = 0.6;
    if (cublasDscal(g_gpu.cublas, P->total_dim, &x_scale, d_x, 1) != CUBLAS_STATUS_SUCCESS ||
        cublasDscal(g_gpu.cublas, P->total_dim, &s_scale, d_s, 1) != CUBLAS_STATUS_SUCCESS ||
        gpu_compute_scaling(P, d_x, d_s) != 0)
    {
        cudaFree(d_x);
        cudaFree(d_s);
        gpu_schur_free(S);
        gpu_problem_free(P);
        return false;
    }
    if (gpu_schur_factor(S, P, nullptr) != 0)
    {
        cudaFree(d_x);
        cudaFree(d_s);
        gpu_schur_free(S);
        gpu_problem_free(P);
        return false;
    }
    cudaStreamSynchronize(g_gpu.stream);

    out->rowptr.resize((size_t)S->m + 1);
    out->colind.resize(S->Hnnz);
    out->values.resize(S->Hnnz);
    std::vector<double> first_u;
    cudaMemcpy(out->rowptr.data(), S->d_Hp, ((size_t)S->m + 1) * sizeof(int), cudaMemcpyDeviceToHost);
    if (S->Hnnz > 0)
    {
        cudaMemcpy(out->colind.data(), S->d_Hi, (size_t)S->Hnnz * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(out->values.data(), S->d_Hx, (size_t)S->Hnnz * sizeof(double), cudaMemcpyDeviceToHost);
    }
    if (!S->soc_present)
        out->definition_error = definition_error(P, S, *out);
    if (verify_repeat && S->soc_present)
    {
        first_u.resize((size_t)S->m);
        cudaMemcpy(first_u.data(), S->d_u, first_u.size() * sizeof(double), cudaMemcpyDeviceToHost);
    }
    if (verify_repeat)
    {
        /* Assemble once more with the identical W.  This exercises both a normal
         * repeated launch and, for graph=true, repeated graph replay. */
        if (gpu_schur_factor(S, P, nullptr) != 0 || cudaStreamSynchronize(g_gpu.stream) != cudaSuccess)
        {
            cudaFree(d_x);
            cudaFree(d_s);
            gpu_schur_free(S);
            gpu_problem_free(P);
            return false;
        }
        std::vector<double> repeated((size_t)S->Hnnz);
        if (S->Hnnz > 0)
        {
            cudaMemcpy(repeated.data(), S->d_Hx, (size_t)S->Hnnz * sizeof(double), cudaMemcpyDeviceToHost);
            out->repeat_bitwise =
                std::memcmp(out->values.data(), repeated.data(), repeated.size() * sizeof(double)) == 0;
        }
        if (S->soc_present)
        {
            std::vector<double> repeated_u((size_t)S->m);
            cudaMemcpy(repeated_u.data(), S->d_u, repeated_u.size() * sizeof(double), cudaMemcpyDeviceToHost);
            out->repeat_bitwise = out->repeat_bitwise &&
                std::memcmp(first_u.data(), repeated_u.data(), repeated_u.size() * sizeof(double)) == 0;
        }
    }

    cudaFree(d_x);
    cudaFree(d_s);
    gpu_schur_free(S);
    gpu_problem_free(P);
    return cudaGetLastError() == cudaSuccess;
}

/* Whether a lower triangle holds the entries of an upper one, transposed. */
static bool is_transpose(const AssemblySnapshot &lower, const AssemblySnapshot &upper)
{
    if (lower.rowptr.size() != upper.rowptr.size() || lower.values.size() != upper.values.size())
        return false;
    double largest = 1.0;
    for (double value : upper.values)
        largest = std::max(largest, std::fabs(value));
    std::vector<int> next(upper.rowptr.begin(), upper.rowptr.end() - 1);
    for (int row = 0; row + 1 < (int)lower.rowptr.size(); ++row)
        for (int p = lower.rowptr[row]; p < lower.rowptr[row + 1]; ++p)
        {
            const int column = lower.colind[p];
            if (column > row || column < 0 || next[column] == upper.rowptr[column + 1])
                return false;
            const int q = next[column]++; /* the rows of a column come in order */
            if (upper.colind[q] != row || !(std::fabs(lower.values[p] - upper.values[q]) <= 2e-12 * largest))
                return false;
        }
    return true;
}

/* A group of cones gives the same bits in one launch as cone by cone, and the sums of the definition. */
static bool check_grouped(int order, bool full)
{
    chainsdp_problem_t *prob = chainsdp_gpu_test_fixture::make_many_blocks_problem(40, full, order);
    const Path path = full && order >= CHAINSDP_GPU_SCHUR_SELECTOR_MIN_ORDER ? GROUPED : GROUPED_SELECTOR;
    bool ok = prob != nullptr;
    for (schur_triangle_t triangle : {SCHUR_UPPER, SCHUR_LOWER})
    {
        AssemblySnapshot grouped, per_cone;
        ok = ok && assemble(prob, triangle, path, true, true, true, &grouped) &&
            assemble(prob, triangle, PER_CONE, true, true, true, &per_cone) && grouped.repeat_bitwise &&
            per_cone.repeat_bitwise && grouped.values.size() == per_cone.values.size() &&
            std::memcmp(grouped.values.data(), per_cone.values.data(), grouped.values.size() * sizeof(double)) == 0 &&
            grouped.definition_error <= 1e-13;
        if (!ok)
            std::fprintf(stderr, "order %d: error %.1e against the definition\n", order, grouped.definition_error);
    }
    chainsdp_problem_free(prob);
    return ok;
}

int main(int argc, char **argv)
{
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        return 77;
    if (argc > 2)
    {
        std::fprintf(stderr, "usage: %s [problem.npz]\n", argv[0]);
        return 2;
    }

    chainsdp_problem_t *prob = nullptr;
    if (argc == 1)
    {
        prob = chainsdp_gpu_test_fixture::make_mixed_problem();
    }
    else
    {
        chainsdp_model_t *basic = chainsdp_model_read(argv[1]);
        if (!basic)
            return 2;
        prob = chainsdp_problem_create(basic);
        chainsdp_model_free(basic);
    }
    if (!prob)
        return 2;

    AssemblySnapshot live, graph, lower;
    bool ok = assemble(prob, SCHUR_UPPER, ANY, false, true, false, &live) &&
        assemble(prob, SCHUR_UPPER, ANY, true, true, false, &graph) &&
        assemble(prob, SCHUR_LOWER, ANY, false, true, false, &lower);
    chainsdp_problem_free(prob);
    if (!ok || live.rowptr != graph.rowptr || live.colind != graph.colind ||
        live.values.size() != graph.values.size() || !live.repeat_bitwise || !graph.repeat_bitwise)
    {
        std::fprintf(stderr,
                     "Schur assembly setup/pattern/determinism mismatch "
                     "(live_repeat=%d graph_repeat=%d)\n",
                     (int)live.repeat_bitwise,
                     (int)graph.repeat_bitwise);
        gpu_handles_destroy();
        return 1;
    }

    chainsdp_problem_t *selector_prob = chainsdp_gpu_test_fixture::make_selector_problem();
    AssemblySnapshot selector_live, selector_graph, selector_lower;
    bool selector_ok = selector_prob &&
        assemble(selector_prob, SCHUR_UPPER, SELECTOR, false, true, true, &selector_live) &&
        assemble(selector_prob, SCHUR_UPPER, SELECTOR, true, true, true, &selector_graph) &&
        assemble(selector_prob, SCHUR_LOWER, SELECTOR, false, true, true, &selector_lower);
    chainsdp_problem_free(selector_prob);
    bool grouped_ok = check_grouped(6, false);
    for (int order : {1, 2, 3, 4, 6})
        grouped_ok = check_grouped(order, true) && grouped_ok;
    gpu_handles_destroy();
    if (!grouped_ok)
    {
        std::fprintf(stderr, "a group assembled at once differs from its cones one by one or from the definition\n");
        return 1;
    }
    if (!is_transpose(lower, live) || (selector_ok && !is_transpose(selector_lower, selector_live)))
    {
        std::fprintf(stderr, "the lower triangle differs from the upper one\n");
        return 1;
    }
    if (!selector_ok || selector_live.rowptr != selector_graph.rowptr ||
        selector_live.colind != selector_graph.colind || selector_live.values.size() != selector_graph.values.size() ||
        !selector_live.repeat_bitwise || !selector_graph.repeat_bitwise)
    {
        std::fprintf(stderr,
                     "selector Schur setup/pattern/determinism mismatch "
                     "(live_repeat=%d graph_repeat=%d)\n",
                     (int)selector_live.repeat_bitwise,
                     (int)selector_graph.repeat_bitwise);
        return 1;
    }

    double max_ref = 0.0, graph_max_abs = 0.0;
    for (size_t i = 0; i < live.values.size(); i++)
    {
        max_ref = std::max(max_ref, std::fabs(live.values[i]));
        graph_max_abs = std::max(graph_max_abs, std::fabs(live.values[i] - graph.values[i]));
    }
    double selector_max_ref = 0.0, selector_graph_max_abs = 0.0;
    for (size_t i = 0; i < selector_live.values.size(); ++i)
    {
        selector_max_ref = std::max(selector_max_ref, std::fabs(selector_live.values[i]));
        selector_graph_max_abs =
            std::max(selector_graph_max_abs, std::fabs(selector_live.values[i] - selector_graph.values[i]));
    }
    std::printf("Schur integration: nnz=%zu graph_max_abs=%.3e "
                "repeat_H_and_u_bitwise=yes graph_repeat_H_and_u_bitwise=yes\n",
                live.values.size(),
                graph_max_abs);
    std::printf("Schur selector integration: nnz=%zu graph_max_abs=%.3e "
                "repeat_H_bitwise=yes graph_repeat_H_bitwise=yes\n",
                selector_live.values.size(),
                selector_graph_max_abs);
    return (graph_max_abs <= 2e-12 * std::max(max_ref, 1.0) &&
            selector_graph_max_abs <= 2e-12 * std::max(selector_max_ref, 1.0))
        ? 0
        : 1;
}
