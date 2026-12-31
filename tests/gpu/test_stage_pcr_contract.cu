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

/*
 * The stage backend, gpu_stage_pcr_t, and the component solver below it.
 *
 * The tiny system has three physical stages, a one-row exact middle-stage
 * vertex cut and one global border.  With PCR and with the dense reduced solver
 * it must reproduce two exact full-system solutions, also with the rank-one
 * term of an SOC.  A separate six-stage chain keeps one cut per stage: three,
 * as nothing carries on from the cut of the last interior stage.
 */

#include "ipm_gpu_component_supernodal.cuh"
#include "ipm_gpu_internal.cuh"
#include "ipm_gpu_stage_pcr.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace
{

void check_cuda(cudaError_t status, const char *operation)
{
    if (status != cudaSuccess)
    {
        std::fprintf(
            stderr, "%s: CUDA status=%d (%s)\n", operation, static_cast<int>(status), cudaGetErrorString(status));
        throw std::runtime_error(operation);
    }
}

template <typename T> class DeviceBuffer
{
  public:
    explicit DeviceBuffer(size_t count) : count_(count)
    {
        if (count_ != 0)
        {
            check_cuda(cudaMalloc(reinterpret_cast<void **>(&data_), count_ * sizeof(T)), "cudaMalloc");
        }
    }
    ~DeviceBuffer()
    {
        cudaFree(data_);
    }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    T *get()
    {
        return data_;
    }

    void upload(const std::vector<T> &host)
    {
        if (host.size() != count_)
            throw std::runtime_error("upload size mismatch");
        check_cuda(cudaMemcpy(data_, host.data(), count_ * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    }

    std::vector<T> download() const
    {
        std::vector<T> host(count_);
        check_cuda(cudaMemcpy(host.data(), data_, count_ * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
        return host;
    }

  private:
    T *data_ = nullptr;
    size_t count_ = 0;
};

struct Handles
{
    Handles()
    {
        gpu_handles_init();
    }
    ~Handles()
    {
        gpu_handles_destroy();
    }
};

void connect(std::vector<double> *matrix, int n, int row, int column, double value)
{
    (*matrix)[static_cast<size_t>(row) * n + column] = value;
    (*matrix)[static_cast<size_t>(column) * n + row] = value;
}

std::vector<double> multiply(const std::vector<double> &matrix, const std::vector<double> &x, int n)
{
    std::vector<double> result(n, 0.0);
    for (int row = 0; row < n; ++row)
    {
        for (int column = 0; column < n; ++column)
        {
            result[row] += matrix[static_cast<size_t>(row) * n + column] * x[column];
        }
    }
    return result;
}

double relative_residual(const std::vector<double> &matrix,
                         const std::vector<double> &rhs,
                         const std::vector<double> &x,
                         int n)
{
    const std::vector<double> product = multiply(matrix, x, n);
    long double residual_squared = 0.0;
    long double rhs_squared = 0.0;
    for (int i = 0; i < n; ++i)
    {
        const long double residual = product[i] - rhs[i];
        residual_squared += residual * residual;
        rhs_squared += static_cast<long double>(rhs[i]) * rhs[i];
    }
    return static_cast<double>(std::sqrt(residual_squared) / (1.0L + std::sqrt(rhs_squared)));
}

double max_difference(const std::vector<double> &lhs, const std::vector<double> &rhs)
{
    double result = 0.0;
    for (size_t i = 0; i < lhs.size(); ++i)
        result = std::max(result, std::abs(lhs[i] - rhs[i]));
    return result;
}

const char *mode_name(gpu_stage_pcr_reduced_solver_t mode)
{
    return mode == GPU_STAGE_PCR_REDUCED_PCR ? "PCR" : mode == GPU_STAGE_PCR_REDUCED_DENSE ? "dense" : "AUTO";
}

bool run_chain_contract(gpu_stage_pcr_reduced_solver_t mode)
{
    constexpr int stages = 6;
    constexpr int rows_per_stage = 2;
    constexpr int n = stages * rows_per_stage + 1;
    constexpr int border = n - 1;
    std::vector<double> dense(static_cast<size_t>(n) * n, 0.0);
    std::vector<int> stage(n, -1);
    for (int physical = 0; physical < stages; ++physical)
    {
        const int incoming = rows_per_stage * physical;
        const int outgoing = incoming + 1;
        stage[incoming] = physical;
        stage[outgoing] = physical;
        connect(&dense, n, incoming, outgoing, -0.30);
        connect(&dense, n, incoming, border, 0.01 * (physical + 1));
        if (physical + 1 < stages)
            connect(&dense, n, outgoing, incoming + rows_per_stage, -0.20);
    }
    for (int row = 0; row < n; ++row)
    {
        double radius = 0.0;
        for (int column = 0; column < n; ++column)
            radius += std::abs(dense[static_cast<size_t>(row) * n + column]);
        dense[static_cast<size_t>(row) * n + row] = 2.0 + radius;
    }

    std::vector<int> row_ptr;
    std::vector<int> col_ind;
    std::vector<double> values;
    for (int row = 0; row < n; ++row)
    {
        row_ptr.push_back(static_cast<int>(col_ind.size()));
        for (int column = row; column < n; ++column)
        {
            const double value = dense[static_cast<size_t>(row) * n + column];
            if (value != 0.0)
            {
                col_ind.push_back(column);
                values.push_back(value);
            }
        }
    }
    row_ptr.push_back(static_cast<int>(col_ind.size()));

    std::vector<double> exact0(n);
    std::vector<double> exact1(n);
    for (int row = 0; row < n; ++row)
    {
        exact0[row] = 0.125 * (row - 4);
        exact1[row] = -0.075 * (row + 2);
    }
    const std::vector<double> rhs0 = multiply(dense, exact0, n);
    const std::vector<double> rhs1 = multiply(dense, exact1, n);

    Handles handles;
    DeviceBuffer<int> d_row_ptr(row_ptr.size());
    DeviceBuffer<int> d_col_ind(col_ind.size());
    DeviceBuffer<double> d_values(values.size());
    DeviceBuffer<double> d_rhs0(rhs0.size());
    DeviceBuffer<double> d_rhs1(rhs1.size());
    DeviceBuffer<double> d_x0(n);
    DeviceBuffer<double> d_x1(n);
    d_row_ptr.upload(row_ptr);
    d_col_ind.upload(col_ind);
    d_values.upload(values);
    d_rhs0.upload(rhs0);
    d_rhs1.upload(rhs1);

    gpu_schur_t source = {};
    source.m = n;
    source.Hnnz = static_cast<int>(values.size());
    source.d_Hp = d_row_ptr.get();
    source.d_Hi = d_col_ind.get();
    source.d_Hx = d_values.get();
    gpu_stage_pcr_t *backend = gpu_stage_pcr_create(&source, stage.data(), stages, mode);
    gpu_stage_pcr_stats_t stats = {};
    const bool created =
        backend != nullptr && gpu_stage_pcr_is_active(backend) && gpu_stage_pcr_get_stats(backend, &stats) == 0;
    const int factor_status = created ? gpu_stage_pcr_factor(backend) : GPU_STAGE_PCR_INVALID;
    const double *const rhs[] = {d_rhs0.get(), d_rhs1.get()};
    double *const solutions[] = {d_x0.get(), d_x1.get()};
    const int solve_status = factor_status == 0 ? gpu_stage_pcr_solve_base(backend, 2, rhs, solutions) : factor_status;
    const std::vector<double> solution0 = d_x0.download();
    const std::vector<double> solution1 = d_x1.download();
    const double residual0 = relative_residual(dense, rhs0, solution0, n);
    const double residual1 = relative_residual(dense, rhs1, solution1, n);
    const double difference0 = max_difference(exact0, solution0);
    const double difference1 = max_difference(exact1, solution1);
    const bool passed = created && stats.separator_kind == GPU_STAGE_PCR_SEPARATOR_CARRY_CUT &&
        stats.reduced_solver == mode && stats.reduced_stages == 3 && stats.reduced_dimension == 4 &&
        stats.border_rows == 1 && stats.minimum_cut_rows == 4 && stats.carry_cut_rows == 3 &&
        stats.left_port_rows == 5 && stats.separator_physical_stage_offset == 1 && stats.components == 4 &&
        stats.component_groups > 0 && stats.maximum_component_dimension > 0 && stats.maximum_component_front > 0 &&
        stats.component_device_bytes > 0 && factor_status == 0 && solve_status == 0 && residual0 < 1e-11 &&
        residual1 < 1e-11 && difference0 < 1e-10 && difference1 < 1e-10;
    std::printf("six stages, %-5s: create=%d kind=%d reduced=%d/%d offset=%d components=%d "
                "factor=%d solve=%d residuals=(%.3e,%.3e) => %s\n",
                mode_name(mode),
                created ? 1 : 0,
                stats.separator_kind,
                stats.reduced_dimension,
                stats.reduced_stages,
                stats.separator_physical_stage_offset,
                stats.components,
                factor_status,
                solve_status,
                residual0,
                residual1,
                passed ? "PASS" : "FAIL");
    gpu_stage_pcr_free(backend);
    return passed;
}

/* Two components of one interior row each, [a g; g d] with d and a second front of its own: the reduced matrix is
 * diagonal, and powers of two scale the components, so every value below is exact. */
struct ComponentFixture
{
    chainsdp::SchurSupernodalPlan plan;
    chainsdp::SchurSupernodalNumericSchedule schedule;
    std::vector<chainsdp::SchurSupernodalPlan> plans;
    std::vector<int> batches{2};
    std::vector<chainsdp::SchurSupernodalNumericSchedule> schedules;
    std::vector<chainsdp::SchurSupernodalScaleEntry> reduced_entries{{4, 0}, {5, 1}};
    std::vector<chainsdp::SchurSupernodalScaleEntry> retained_entries{{2, 0}, {3, 1}, {6, 2}, {7, 3}};
    gpu_component_supernodal_create_input input;

    ComponentFixture()
    {
        plan.n = 2;
        plan.interior_n = 1;
        plan.front_n = 1;
        plan.front_node = 1;
        plan.panel_entries = 3;
        plan.nodes.resize(2);
        plan.nodes[0].first_column = 0;
        plan.nodes[0].width = 1;
        plan.nodes[0].value_offset = 0;
        plan.nodes[0].rows = {0, 1};
        plan.nodes[1].first_column = 1;
        plan.nodes[1].width = 1;
        plan.nodes[1].value_offset = 2;
        plan.nodes[1].rows = {1};
        plan.entry_scatter = {0, 2};
        plan.tasks = {{0, 1, 0}};
        plan.task_row_maps = {1};
        plan.task_offsets = {0, 0, 1};
        plan.node_levels = {0, 1};
        plan.level_offsets = {0, 1, 2};
        plan.level_nodes = {0, 1};
        schedule.scale_count = 2;
        schedule.scale_entries = {{0, 0}, {2, 1}};
        schedule.value_entries = {{0, 0, 0, 0}, {1, 1, 0, -1}, {2, 3, 1, 1}, {3, 4, 1, -1}};
        schedule.front_entries = {{2, 0}, {5, 1}};
        schedule.front_offsets = {0, 1, 2};
        schedule.front_targets = {0, 1};
        schedule.vector_count = 8;
        schedule.rhs_entries = {{0, 0, 0, 0}, {4, 2, 0, 1}, {1, 4, 1, 0}, {5, 6, 1, 1}};
        schedule.condensed_rhs_entries = {{1, 0}, {5, 1}, {3, 2}, {7, 3}};
        schedule.condensed_rhs_offsets = {0, 1, 2, 3, 4};
        schedule.condensed_rhs_targets = {0, 1, 2, 3};
        schedule.front_solution_entries = {{0, 1, -1, 0}, {2, 3, -1, 1}, {1, 5, -1, 0}, {3, 7, -1, 1}};
        schedule.interior_solution_entries = {{0, 0, 0, 0}, {2, 4, 0, 1}, {4, 1, 1, 0}, {6, 5, 1, 1}};
        plans = {plan};
        schedules = {schedule};
        input.plans = &plans;
        input.batch_sizes = &batches;
        input.schedules = &schedules;
        input.reduced_entries = &reduced_entries;
        input.retained_entries = &retained_entries;
        input.reduced_count = 2;
        input.reduced_n = 2;
        input.n = 4;
        input.nrhs = 2;
        input.maximum_bytes = 1024 * 1024;
    }
};

bool run_component_contract()
{
    Handles handles;
    ComponentFixture fixture;
    gpu_component_supernodal_t *backend = gpu_component_supernodal_create(fixture.input);
    gpu_component_supernodal_stats_t stats{};
    const bool created = gpu_component_supernodal_get_stats(backend, &stats) == GPU_COMPONENT_SUPERNODAL_OK &&
        stats.groups == 1 && stats.total_batches == 2 && stats.panel_bytes == 96 && stats.metadata_bytes > 0 &&
        stats.total_bytes == stats.panel_bytes + stats.metadata_bytes;

    /* a = 4, 9; g = 6, 12; d = 10, 20: d - g^2 / a = 1, 4. */
    const std::vector<double> values{4.0, 6.0, 9.0, 12.0, 10.0, 20.0};
    DeviceBuffer<double> source(6), reduced(2), full_rhs(8), reduced_rhs(4), reduced_solution(4), x0(4), x1(4);
    source.upload(values);
    const bool factored =
        gpu_component_supernodal_factor(backend, source.get(), reduced.get()) == GPU_COMPONENT_SUPERNODAL_OK &&
        reduced.download() == std::vector<double>({1.0, 4.0});

    /* The rows are the interiors, then the retained ones: r - (g / a) b, and x = (b - g y) / a. */
    auto solve = [&](int columns)
    {
        double *const solutions[] = {x0.get(), x1.get()};
        int status = gpu_component_supernodal_forward(backend, full_rhs.get(), columns, reduced_rhs.get());
        if (status == GPU_COMPONENT_SUPERNODAL_OK)
            status = gpu_component_supernodal_backward(backend, reduced_solution.get(), columns, solutions);
        check_cuda(cudaStreamSynchronize(g_gpu.stream), "cudaStreamSynchronize");
        return status == GPU_COMPONENT_SUPERNODAL_OK ? gpu_component_supernodal_consume_solve_status(backend) : status;
    };
    full_rhs.upload({8.0, 18.0, 100.0, 200.0, 4.0, 9.0, 50.0, 80.0});
    reduced_solution.upload({2.0, 3.0, 1.0, 4.0});
    const bool solved = solve(2) == GPU_COMPONENT_SUPERNODAL_OK &&
        reduced_rhs.download() == std::vector<double>({88.0, 176.0, 44.0, 68.0}) &&
        max_difference(x0.download(), {-1.0, -2.0, 2.0, 3.0}) < 1e-15 &&
        max_difference(x1.download(), {-0.5, -13.0 / 3.0, 1.0, 4.0}) < 1e-15;

    /* One column neither reads nor writes the second. */
    const double nan = std::numeric_limits<double>::quiet_NaN();
    full_rhs.upload({8.0, 18.0, 100.0, 200.0, nan, nan, nan, nan});
    reduced_rhs.upload({0.0, 0.0, 7.0, 7.0});
    const bool one_column = solve(1) == GPU_COMPONENT_SUPERNODAL_OK &&
        reduced_rhs.download() == std::vector<double>({88.0, 176.0, 7.0, 7.0});
    const bool invalid_rhs = solve(2) == GPU_COMPONENT_SUPERNODAL_NUMERIC;

    source.upload({-4.0, 6.0, 9.0, 12.0, 10.0, 20.0});
    const bool invalid_diagonal =
        gpu_component_supernodal_factor(backend, source.get(), reduced.get()) == GPU_COMPONENT_SUPERNODAL_NUMERIC &&
        solve(1) == GPU_COMPONENT_SUPERNODAL_INVALID;
    source.upload({4.0, 6.0, 9.0, 12.0, 10.0, nan});
    const bool invalid_value =
        gpu_component_supernodal_factor(backend, source.get(), reduced.get()) == GPU_COMPONENT_SUPERNODAL_NUMERIC;
    source.upload(values);
    const bool factored_again =
        gpu_component_supernodal_factor(backend, source.get(), reduced.get()) == GPU_COMPONENT_SUPERNODAL_OK &&
        reduced.download() == std::vector<double>({1.0, 4.0});
    gpu_component_supernodal_free(backend);

    fixture.input.maximum_bytes = 64;
    backend = gpu_component_supernodal_create(fixture.input);
    const bool budget_rejected = backend == nullptr;
    gpu_component_supernodal_free(backend);
    fixture.input.maximum_bytes = 0;
    fixture.retained_entries.pop_back();
    backend = gpu_component_supernodal_create(fixture.input);
    const bool incomplete_rejected = backend == nullptr;
    gpu_component_supernodal_free(backend);

    const bool passed = created && factored && solved && one_column && invalid_rhs && invalid_diagonal &&
        invalid_value && factored_again && budget_rejected && incomplete_rejected;
    std::printf("components: created=%d factor=%d solve=%d one-column=%d invalid=(%d,%d,%d) again=%d rejected=(%d,%d) "
                "=> %s\n",
                created,
                factored,
                solved,
                one_column,
                invalid_rhs,
                invalid_diagonal,
                invalid_value,
                factored_again,
                budget_rejected,
                incomplete_rejected,
                passed ? "PASS" : "FAIL");
    return passed;
}

/* The interior [1 2; 2 1] has positive diagonals and is not definite. */
bool run_component_factor_failure_contract()
{
    Handles handles;
    chainsdp::SchurSupernodalPlan plan;
    plan.n = 3;
    plan.interior_n = 2;
    plan.front_n = 1;
    plan.front_node = 1;
    plan.panel_entries = 7;
    plan.nodes.resize(2);
    plan.nodes[0].first_column = 0;
    plan.nodes[0].width = 2;
    plan.nodes[0].value_offset = 0;
    plan.nodes[0].rows = {0, 1, 2};
    plan.nodes[1].first_column = 2;
    plan.nodes[1].width = 1;
    plan.nodes[1].value_offset = 6;
    plan.nodes[1].rows = {2};
    plan.entry_scatter = {0};
    plan.tasks = {{0, 1, 0}};
    plan.task_row_maps = {2};
    plan.task_offsets = {0, 0, 1};
    plan.node_levels = {0, 1};
    plan.level_offsets = {0, 1, 2};
    plan.level_nodes = {0, 1};
    const std::vector<chainsdp::SchurSupernodalPlan> plans{plan};
    const std::vector<int> batches{1};

    chainsdp::SchurSupernodalNumericSchedule schedule;
    schedule.scale_count = 2;
    schedule.scale_entries = {{0, 0}, {2, 1}};
    schedule.value_entries = {{0, 0, 0, 0}, {1, 1, 1, 0}, {2, 4, 1, 1}};
    schedule.front_entries = {{6, 0}};
    schedule.front_offsets = {0, 1};
    schedule.front_targets = {0};
    schedule.vector_count = 3;
    schedule.rhs_entries = {{0, 0, 0, 0}, {1, 1, 1, 0}};
    schedule.condensed_rhs_entries = {{2, 0}};
    schedule.condensed_rhs_offsets = {0, 1};
    schedule.condensed_rhs_targets = {0};
    schedule.front_solution_entries = {{0, 2, -1, 0}};
    schedule.interior_solution_entries = {{0, 0, 0, 0}, {1, 1, 1, 0}};
    const std::vector<chainsdp::SchurSupernodalNumericSchedule> schedules{schedule};
    const std::vector<chainsdp::SchurSupernodalScaleEntry> reduced_entries{{3, 0}};
    const std::vector<chainsdp::SchurSupernodalScaleEntry> retained_entries{{2, 0}};

    gpu_component_supernodal_create_input input;
    input.plans = &plans;
    input.batch_sizes = &batches;
    input.schedules = &schedules;
    input.reduced_entries = &reduced_entries;
    input.retained_entries = &retained_entries;
    input.reduced_count = 1;
    input.reduced_n = 1;
    input.n = 3;
    input.nrhs = 1;
    gpu_component_supernodal_t *backend = gpu_component_supernodal_create(input);
    DeviceBuffer<double> source(4), reduced(1);
    source.upload({1.0, 2.0, 1.0, 0.0});
    const int factor_status = gpu_component_supernodal_factor(backend, source.get(), reduced.get());
    gpu_component_supernodal_free(backend);
    const bool passed = factor_status == GPU_COMPONENT_SUPERNODAL_NUMERIC;
    std::printf("component factor failure: factor=%d => %s\n", factor_status, passed ? "PASS" : "FAIL");
    return passed;
}

} // namespace

int main()
{
    try
    {
        int device_count = 0;
        const cudaError_t device_status = cudaGetDeviceCount(&device_count);
        if (device_status != cudaSuccess || device_count == 0)
        {
            std::printf("SKIP: no CUDA device\n");
            return 77;
        }
        if (!run_component_contract())
            return 1;
        if (!run_component_factor_failure_contract())
            return 1;
        for (const auto mode : {GPU_STAGE_PCR_REDUCED_PCR, GPU_STAGE_PCR_REDUCED_DENSE})
            if (!run_chain_contract(mode))
                return 1;

        constexpr int n = 9;
        std::vector<double> dense(static_cast<size_t>(n) * n, 0.0);
        connect(&dense, n, 0, 6, -0.25);
        connect(&dense, n, 0, 4, -0.65);
        connect(&dense, n, 6, 4, +0.28);
        connect(&dense, n, 0, 3, +0.20);
        connect(&dense, n, 6, 3, -0.15);

        connect(&dense, n, 2, 7, -0.22);
        connect(&dense, n, 2, 4, -0.45);
        connect(&dense, n, 7, 4, +0.12);
        connect(&dense, n, 2, 1, +0.35);
        connect(&dense, n, 7, 1, -0.52);
        connect(&dense, n, 2, 3, +0.18);
        connect(&dense, n, 7, 3, +0.30);

        connect(&dense, n, 5, 8, -0.20);
        connect(&dense, n, 5, 1, -0.55);
        connect(&dense, n, 8, 1, +0.26);
        connect(&dense, n, 5, 3, +0.22);
        connect(&dense, n, 8, 3, -0.34);

        connect(&dense, n, 4, 1, -0.10);
        connect(&dense, n, 4, 3, +0.05);
        connect(&dense, n, 1, 3, -0.08);
        for (int row = 0; row < n; ++row)
        {
            double radius = 0.0;
            for (int column = 0; column < n; ++column)
                radius += std::abs(dense[static_cast<size_t>(row) * n + column]);
            dense[static_cast<size_t>(row) * n + row] = 2.0 + radius;
        }

        std::vector<int> row_ptr;
        std::vector<int> col_ind;
        std::vector<double> values;
        for (int row = 0; row < n; ++row)
        {
            row_ptr.push_back(static_cast<int>(col_ind.size()));
            for (int column = row; column < n; ++column)
            {
                const double value = dense[static_cast<size_t>(row) * n + column];
                if (value != 0.0)
                {
                    col_ind.push_back(column);
                    values.push_back(value);
                }
            }
        }
        row_ptr.push_back(static_cast<int>(col_ind.size()));

        /* p0=row4 belongs to stage0, p1=row1 belongs to stage1, and row3 is
         * the retained global border. */
        const std::vector<int> stage = {0, 1, 1, -1, 0, 2, 0, 1, 2};
        const std::vector<double> exact0 = {+0.50, -1.25, +2.00, +0.75, -0.40, +1.10, -0.80, +0.30, -1.60};
        const std::vector<double> exact1 = {-1.10, +0.25, -0.75, +1.30, +0.60, -0.20, +0.45, -1.40, +0.90};
        const std::vector<double> rhs0 = multiply(dense, exact0, n);
        const std::vector<double> rhs1 = multiply(dense, exact1, n);

        Handles handles;
        DeviceBuffer<int> d_row_ptr(row_ptr.size());
        DeviceBuffer<int> d_col_ind(col_ind.size());
        DeviceBuffer<double> d_values(values.size());
        DeviceBuffer<double> d_rhs0(rhs0.size());
        DeviceBuffer<double> d_rhs1(rhs1.size());
        DeviceBuffer<double> d_x0(n);
        DeviceBuffer<double> d_x1(n);
        d_row_ptr.upload(row_ptr);
        d_col_ind.upload(col_ind);
        d_values.upload(values);
        d_rhs0.upload(rhs0);
        d_rhs1.upload(rhs1);

        gpu_schur_t source = {};
        source.m = n;
        source.Hnnz = static_cast<int>(values.size());
        source.d_Hp = d_row_ptr.get();
        source.d_Hi = d_col_ind.get();
        source.d_Hx = d_values.get();

        bool passed = true;
        for (const auto mode : {GPU_STAGE_PCR_REDUCED_PCR, GPU_STAGE_PCR_REDUCED_DENSE, GPU_STAGE_PCR_REDUCED_AUTO})
        {
            gpu_stage_pcr_t *backend = gpu_stage_pcr_create(&source, stage.data(), 3, mode);
            if (backend == nullptr || !gpu_stage_pcr_is_active(backend))
            {
                std::fprintf(stderr, "%s create failed\n", mode_name(mode));
                gpu_stage_pcr_free(backend);
                return 1;
            }
            gpu_stage_pcr_stats_t stats = {};
            if (gpu_stage_pcr_get_stats(backend, &stats) != 0 || stats.reduced_dimension != 2 ||
                stats.reduced_stages != 1 || stats.border_rows != 1 || stats.reduced_nnz != 3 ||
                stats.separator_kind != GPU_STAGE_PCR_SEPARATOR_MINIMUM_CUT ||
                stats.separator_physical_stage_offset != 1 || stats.left_port_rows != 2 ||
                stats.minimum_cut_rows != 1 || stats.carry_cut_rows != 0 ||
                stats.reduced_solver !=
                    (mode == GPU_STAGE_PCR_REDUCED_PCR ? GPU_STAGE_PCR_REDUCED_PCR : GPU_STAGE_PCR_REDUCED_DENSE))
            {
                std::fprintf(stderr, "%s stats contract failed\n", mode_name(mode));
                gpu_stage_pcr_free(backend);
                return 1;
            }
            const int factor_status = gpu_stage_pcr_factor(backend);
            const double *const rhs[] = {d_rhs0.get(), d_rhs1.get()};
            double *const solutions[] = {d_x0.get(), d_x1.get()};
            const int scalar_status =
                factor_status == 0 ? gpu_stage_pcr_solve_base(backend, 1, rhs, solutions) : factor_status;
            const std::vector<double> scalar_solution = d_x0.download();
            const double scalar_residual = relative_residual(dense, rhs0, scalar_solution, n);
            const double scalar_difference = max_difference(exact0, scalar_solution);
            const int solve_status =
                factor_status == 0 ? gpu_stage_pcr_solve_base(backend, 2, rhs, solutions) : factor_status;
            const std::vector<double> solution0 = d_x0.download();
            const std::vector<double> solution1 = d_x1.download();
            const double residual0 = relative_residual(dense, rhs0, solution0, n);
            const double residual1 = relative_residual(dense, rhs1, solution1, n);
            const double difference0 = max_difference(exact0, solution0);
            const double difference1 = max_difference(exact1, solution1);
            std::printf("stage-PCR %-5s: factor=%d solve1=%d solve2=%d "
                        "residuals=(%.3e,%.3e,%.3e) "
                        "maxdiff=(%.3e,%.3e,%.3e)\n",
                        mode_name(mode),
                        factor_status,
                        scalar_status,
                        solve_status,
                        scalar_residual,
                        residual0,
                        residual1,
                        scalar_difference,
                        difference0,
                        difference1);
            passed = passed && factor_status == 0 && scalar_status == 0 && solve_status == 0 &&
                scalar_residual < 1e-11 && scalar_difference < 1e-10 && residual0 < 1e-11 && residual1 < 1e-11 &&
                difference0 < 1e-10 && difference1 < 1e-10;

            /* A large entry between the two retained rows makes the reduced matrix indefinite, with a positive
             * diagonal: a numerical failure, after which the next matrix factors again. */
            std::vector<double> indefinite = values;
            for (int p = row_ptr[1]; p < row_ptr[2]; ++p)
                if (col_ind[p] == 3)
                    indefinite[p] = 100.0;
            d_values.upload(indefinite);
            const int indefinite_status = gpu_stage_pcr_factor(backend);
            d_values.upload(values);
            const int later_status = gpu_stage_pcr_factor(backend);
            std::printf(
                "stage-PCR %-5s: indefinite factor=%d, then %d\n", mode_name(mode), indefinite_status, later_status);
            passed = passed && indefinite_status == GPU_STAGE_PCR_NUMERIC && later_status == GPU_STAGE_PCR_OK;
            gpu_stage_pcr_free(backend);
        }

        /* With an SOC: prepare H^-1 u, publish the SMW denominator, solve (H+u*u')
         * for two columns and validate through the sparse-H residual helpers. The
         * dense reduced solver takes H^-1 u along with the pair. */
        std::vector<int> diagonal_position(n, -1);
        for (int row = 0; row < n; ++row)
        {
            for (int p = row_ptr[row]; p < row_ptr[row + 1]; ++p)
            {
                if (col_ind[p] == row)
                    diagonal_position[row] = p;
            }
        }
        const std::vector<double> u = {+0.12, -0.07, +0.04, +0.09, -0.11, +0.03, +0.08, -0.05, +0.06};
        std::vector<double> dense_soc = dense;
        for (int row = 0; row < n; ++row)
        {
            for (int column = 0; column < n; ++column)
            {
                dense_soc[static_cast<size_t>(row) * n + column] += u[row] * u[column];
            }
        }
        const std::vector<double> rhs_soc0 = multiply(dense_soc, exact0, n);
        const std::vector<double> rhs_soc1 = multiply(dense_soc, exact1, n);

        DeviceBuffer<int> d_diagonal_position(diagonal_position.size());
        DeviceBuffer<double> d_w1(n);
        DeviceBuffer<double> d_ir_r(n);
        DeviceBuffer<double> d_ir_delta(n);
        DeviceBuffer<double> d_u(n);
        DeviceBuffer<double> d_Hinv_u(n);
        DeviceBuffer<double> d_smw_dot(1);
        DeviceBuffer<double> d_smw_coef(1);
        DeviceBuffer<double> d_denom_h(1);
        DeviceBuffer<double> d_rhs_soc0(n);
        DeviceBuffer<double> d_rhs_soc1(n);
        d_diagonal_position.upload(diagonal_position);
        d_u.upload(u);
        d_rhs_soc0.upload(rhs_soc0);
        d_rhs_soc1.upload(rhs_soc1);
        source.d_diagpos = d_diagonal_position.get();
        source.d_w1 = d_w1.get();
        source.d_ir_r = d_ir_r.get();
        source.d_ir_delta = d_ir_delta.get();
        source.soc_present = 1;
        source.d_u = d_u.get();
        source.d_Hinv_u = d_Hinv_u.get();
        source.d_smw_dot = d_smw_dot.get();
        source.d_smw_coef = d_smw_coef.get();
        source.d_denom_h = d_denom_h.get();
        check_cuda(cudaMallocHost(reinterpret_cast<void **>(&source.h_smw_dot), sizeof(double)),
                   "cudaMallocHost SMW scalar");

        check_cuda(gpu_schur_index_columns(&source), "gpu_schur_index_columns");

        for (const auto mode : {GPU_STAGE_PCR_REDUCED_PCR, GPU_STAGE_PCR_REDUCED_DENSE})
        {
            gpu_stage_pcr_t *checked_backend = gpu_stage_pcr_create(&source, stage.data(), 3, mode);
            const int checked_factor = checked_backend ? gpu_stage_pcr_factor(checked_backend) : GPU_STAGE_PCR_INVALID;
            double unprepared_residual = 0.0;
            const int unprepared_solve = checked_factor == 0
                ? gpu_stage_pcr_solve_checked(
                      checked_backend, d_rhs_soc0.get(), d_x0.get(), 2, 1e-12, &unprepared_residual)
                : checked_factor;
            const bool fused = checked_factor == 0 && gpu_stage_pcr_supports_fused_smw_pair(checked_backend) != 0;
            double smw_residual = fused ? 0.0 : INFINITY;
            const int smw_prepare = checked_factor != 0 ? checked_factor
                : fused                                 ? 0
                        : gpu_stage_pcr_prepare_smw(checked_backend, 2, 1e-12, &smw_residual);
            double checked_residual0 = INFINITY;
            double checked_residual1 = INFINITY;
            const int checked_solve = smw_prepare == 0 ? gpu_stage_pcr_solve_pair_checked(checked_backend,
                                                                                          d_rhs_soc0.get(),
                                                                                          d_rhs_soc1.get(),
                                                                                          d_x0.get(),
                                                                                          d_x1.get(),
                                                                                          2,
                                                                                          1e-12,
                                                                                          &checked_residual0,
                                                                                          &checked_residual1)
                                                       : smw_prepare;
            const std::vector<double> checked_solution0 = d_x0.download();
            const std::vector<double> checked_solution1 = d_x1.download();
            /* The pair has prepared the correction for the single solves that follow. */
            double single_residual = INFINITY;
            const int single_solve = checked_solve == 0
                ? gpu_stage_pcr_solve_checked(checked_backend, d_rhs_soc1.get(), d_x0.get(), 2, 1e-12, &single_residual)
                : checked_solve;
            const double single_difference = max_difference(exact1, d_x0.download());
            const double checked_difference0 = max_difference(exact0, checked_solution0);
            const double checked_difference1 = max_difference(exact1, checked_solution1);
            const double checked_direct_residual0 = relative_residual(dense_soc, rhs_soc0, checked_solution0, n);
            const double checked_direct_residual1 = relative_residual(dense_soc, rhs_soc1, checked_solution1, n);
            std::printf("stage-PCR SOC %-5s: factor=%d fused=%d unprepared=%d prepare=%d "
                        "solve=%d,%d base-u=%.3e checked=(%.3e,%.3e,%.3e) "
                        "direct=(%.3e,%.3e) maxdiff=(%.3e,%.3e,%.3e)\n",
                        mode_name(mode),
                        checked_factor,
                        fused ? 1 : 0,
                        unprepared_solve,
                        smw_prepare,
                        checked_solve,
                        single_solve,
                        smw_residual,
                        checked_residual0,
                        checked_residual1,
                        single_residual,
                        checked_direct_residual0,
                        checked_direct_residual1,
                        checked_difference0,
                        checked_difference1,
                        single_difference);
            passed = passed && checked_factor == 0 && fused == (mode == GPU_STAGE_PCR_REDUCED_DENSE) &&
                unprepared_solve == GPU_STAGE_PCR_CONTRACT && std::isinf(unprepared_residual) && smw_prepare == 0 &&
                checked_solve == 0 && single_solve == 0 && smw_residual < 1e-12 && checked_residual0 < 1e-12 &&
                checked_residual1 < 1e-12 && single_residual < 1e-12 && checked_direct_residual0 < 1e-11 &&
                checked_direct_residual1 < 1e-11 && checked_difference0 < 1e-10 && checked_difference1 < 1e-10 &&
                single_difference < 1e-10;
            gpu_stage_pcr_free(checked_backend);
        }
        cudaFree(source.d_column_start);
        cudaFree(source.d_column_entry);
        cudaFree(source.d_ir_pair_r);
        cudaFree(source.d_ir_pair_metrics);
        cudaFreeHost(source.h_ir_pair_metrics);
        cudaFreeHost(source.h_smw_dot);

        std::printf("stage-PCR contract: %s\n", passed ? "PASS" : "FAIL");
        return passed ? 0 : 1;
    }
    catch (const std::exception &error)
    {
        std::fprintf(stderr, "stage-PCR contract: ERROR: %s\n", error.what());
        return 1;
    }
}
