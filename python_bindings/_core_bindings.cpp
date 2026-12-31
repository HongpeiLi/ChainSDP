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

/* The C API for Python: models and results as dictionaries of NumPy arrays, parameters as a dictionary under
 * the names of chainsdp_parameters_t. */

#include <chainsdp/chainsdp.h>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace
{

using indices_t = py::array_t<int, py::array::c_style | py::array::forcecast>;
using numbers_t = py::array_t<double, py::array::c_style | py::array::forcecast>;
using model_ptr = std::unique_ptr<chainsdp_model_t, decltype(&chainsdp_model_free)>;
using problem_ptr = std::unique_ptr<chainsdp_problem_t, decltype(&chainsdp_problem_free)>;
using result_ptr = std::unique_ptr<chainsdp_result_t, decltype(&chainsdp_result_free)>;

/* The choices in the order of their enumerations in types.h. */
constexpr const char *BACKENDS[] = {"auto", "cpu", "gpu"};
constexpr const char *PRESOLVES[] = {"auto", "off", "spruce"};
constexpr const char *SCHUR_SOLVERS[] = {"auto", "direct", "stage"};

template <typename T, std::size_t N> T choice(const py::handle &value, const char *const (&names)[N], const char *what)
{
    const std::string name = py::str(value);
    const auto found = std::find(std::begin(names), std::end(names), name);
    if (found == std::end(names))
        throw std::invalid_argument(std::string(what) + " cannot be '" + name + "'");
    return static_cast<T>(found - std::begin(names));
}

py::dict parameters_dict()
{
    chainsdp_parameters_t p;
    if (chainsdp_parameters_init(&p, sizeof(p)) != 0)
        throw std::runtime_error("the default parameters are not available");
    py::dict d;
    d["eps_optimal_relative"] = p.termination.eps_optimal_relative;
    d["eps_feasible_relative"] = p.termination.eps_feasible_relative;
    d["time_sec_limit"] = p.termination.time_sec_limit;
    d["iteration_limit"] = p.termination.iteration_limit;
    d["backend"] = BACKENDS[p.backend];
    d["presolve"] = PRESOLVES[p.presolve];
    d["schur_solver"] = SCHUR_SOLVERS[p.schur_solver];
    d["mehrotra_gamma"] = p.mehrotra_gamma;
    d["verbose"] = p.verbose;
    return d;
}

chainsdp_parameters_t parameters_of(const py::dict &values)
{
    chainsdp_parameters_t p;
    if (chainsdp_parameters_init(&p, sizeof(p)) != 0)
        throw std::runtime_error("the default parameters are not available");
    for (const auto &item : values)
    {
        const std::string name = py::str(item.first);
        const py::handle value = item.second;
        if (name == "eps_optimal_relative")
            p.termination.eps_optimal_relative = value.cast<double>();
        else if (name == "eps_feasible_relative")
            p.termination.eps_feasible_relative = value.cast<double>();
        else if (name == "time_sec_limit")
            p.termination.time_sec_limit = value.cast<double>();
        else if (name == "iteration_limit")
            p.termination.iteration_limit = value.cast<int>();
        else if (name == "backend")
            p.backend = choice<chainsdp_backend_t>(value, BACKENDS, "backend");
        else if (name == "presolve")
            p.presolve = choice<chainsdp_presolve_t>(value, PRESOLVES, "presolve");
        else if (name == "schur_solver")
            p.schur_solver = choice<chainsdp_schur_solver_t>(value, SCHUR_SOLVERS, "schur_solver");
        else if (name == "mehrotra_gamma")
            p.mehrotra_gamma = value.cast<double>();
        else if (name == "verbose")
            p.verbose = value.cast<int>();
        else
            throw std::invalid_argument("there is no parameter '" + name + "'");
    }
    return p;
}

template <typename T> py::object copied(const T *values, py::ssize_t count)
{
    if (!values)
        return py::none();
    return py::array_t<T>(count, values);
}

/* ---- Models ---- */

py::dict read_model(const std::string &path)
{
    const model_ptr model(chainsdp_model_read(path.c_str()), &chainsdp_model_free);
    if (!model)
        throw std::runtime_error("cannot read " + path + "; the message on stderr tells why");
    const chainsdp_psd_constraint_t *A = model->psd_constraints;
    const chainsdp_psd_objective_t *C = model->psd_objective;
    const chainsdp_free_constraint_t *a = model->free_constraints;
    py::dict d;
    d["block_orders"] = copied(model->psd_block_orders, model->num_psd_blocks);
    d["b"] = copied(model->right_hand_side, model->num_constraints);
    if (A)
        d["A"] = py::make_tuple(copied(A->constraint_ind, model->psd_constraint_nnz),
                                copied(A->block_ind, model->psd_constraint_nnz),
                                copied(A->row_ind, model->psd_constraint_nnz),
                                copied(A->col_ind, model->psd_constraint_nnz),
                                copied(A->val, model->psd_constraint_nnz));
    if (C)
        d["C"] = py::make_tuple(copied(C->block_ind, model->psd_objective_nnz),
                                copied(C->row_ind, model->psd_objective_nnz),
                                copied(C->col_ind, model->psd_objective_nnz),
                                copied(C->val, model->psd_objective_nnz));
    if (a)
        d["a"] = py::make_tuple(copied(a->row_ind, model->free_constraint_nnz),
                                copied(a->col_ind, model->free_constraint_nnz),
                                copied(a->val, model->free_constraint_nnz));
    d["num_free"] = model->num_free;
    d["c"] = copied(model->free_objective, model->num_free);
    d["num_stages"] = model->num_stages;
    d["block_stages"] = copied(model->block_stage, model->num_psd_blocks);
    d["constraint_stages"] = copied(model->constraint_stage, model->num_constraints);
    return d;
}

/* The C API takes arrays it could write to, and only reads those of a model. */
template <typename T, int flags> T *pointer(const py::array_t<T, flags> &array)
{
    return const_cast<T *>(array.data());
}

/* The arrays of a model, which stay alive as long as this does. */
struct arrays_t
{
    indices_t orders, i, k, row, col, objective_k, objective_row, objective_col, free_i, free_j;
    numbers_t b, value, objective_value, free_value, c;
    indices_t block_stages, constraint_stages;
    chainsdp_psd_constraint_t A{};
    chainsdp_psd_objective_t C{};
    chainsdp_free_constraint_t a{};
    chainsdp_model_t model{};
};

/* The entries of a tuple of index arrays and one array of values, all of one length. */
template <typename... Arrays> int take(const py::object &entries, const char *name, Arrays &...arrays)
{
    const py::tuple parts = entries.cast<py::tuple>();
    if (parts.size() != sizeof...(arrays))
        throw std::invalid_argument(std::string(name) + " has the wrong number of columns");
    std::size_t next = 0;
    ((arrays = parts[next++].template cast<Arrays>()), ...);
    const py::ssize_t count = py::len(parts[0]);
    if (((arrays.ndim() != 1 || arrays.shape(0) != count) || ...))
        throw std::invalid_argument("the columns of " + std::string(name) + " differ in length");
    return static_cast<int>(count);
}

void fill(arrays_t &m, const py::dict &data)
{
    m.orders = data["block_orders"].cast<indices_t>();
    m.b = data["b"].cast<numbers_t>();
    m.model.num_psd_blocks = static_cast<int>(m.orders.size());
    m.model.psd_block_orders = pointer(m.orders);
    m.model.num_constraints = static_cast<int>(m.b.size());
    m.model.right_hand_side = pointer(m.b);
    if (data.contains("A"))
    {
        m.model.psd_constraint_nnz = take(data["A"], "A", m.i, m.k, m.row, m.col, m.value);
        m.A = {pointer(m.i), pointer(m.k), pointer(m.row), pointer(m.col), pointer(m.value)};
        m.model.psd_constraints = &m.A;
    }
    if (data.contains("C"))
    {
        m.model.psd_objective_nnz =
            take(data["C"], "C", m.objective_k, m.objective_row, m.objective_col, m.objective_value);
        m.C = {pointer(m.objective_k), pointer(m.objective_row), pointer(m.objective_col), pointer(m.objective_value)};
        m.model.psd_objective = &m.C;
    }
    if (data.contains("a"))
    {
        m.model.free_constraint_nnz = take(data["a"], "a", m.free_i, m.free_j, m.free_value);
        m.a = {pointer(m.free_i), pointer(m.free_j), pointer(m.free_value)};
        m.model.free_constraints = &m.a;
    }
    m.model.num_free = data["num_free"].cast<int>();
    if (!data["c"].is_none())
    {
        m.c = data["c"].cast<numbers_t>();
        if (m.c.size() != m.model.num_free)
            throw std::invalid_argument("c has another length than there are free variables");
        m.model.free_objective = pointer(m.c);
    }
    m.model.num_stages = data["num_stages"].cast<int>();
    if (!data["block_stages"].is_none())
    {
        m.block_stages = data["block_stages"].cast<indices_t>();
        if (m.block_stages.size() != m.orders.size())
            throw std::invalid_argument("block_stages has another length than there are blocks");
        m.model.block_stage = pointer(m.block_stages);
    }
    if (!data["constraint_stages"].is_none())
    {
        m.constraint_stages = data["constraint_stages"].cast<indices_t>();
        if (m.constraint_stages.size() != m.b.size())
            throw std::invalid_argument("constraint_stages has another length than there are constraints");
        m.model.constraint_stage = pointer(m.constraint_stages);
    }
}

/* ---- Solves ---- */

/* The blocks of a vector in svec form as symmetric matrices, one after another. */
numbers_t dense_blocks(const indices_t &orders, const double *packed)
{
    constexpr double INVERSE_SQRT2 = 0.7071067811865475244;
    py::ssize_t length = 0;
    for (py::ssize_t k = 0; k < orders.size(); ++k)
        length += static_cast<py::ssize_t>(orders.at(k)) * orders.at(k);
    numbers_t dense(length);
    double *block = dense.mutable_data();
    for (py::ssize_t k = 0; k < orders.size(); ++k)
    {
        const py::ssize_t n = orders.at(k);
        for (py::ssize_t j = 0; j < n; ++j)
        {
            block[j * n + j] = *packed++;
            for (py::ssize_t i = j + 1; i < n; ++i)
                block[j * n + i] = block[i * n + j] = INVERSE_SQRT2 * *packed++;
        }
        block += n * n;
    }
    return dense;
}

py::dict solve(const py::dict &data, const py::dict &values)
{
    arrays_t arrays;
    fill(arrays, data);
    const chainsdp_parameters_t parameters = parameters_of(values);
    problem_ptr problem(nullptr, &chainsdp_problem_free);
    result_ptr result(nullptr, &chainsdp_result_free);
    {
        const py::gil_scoped_release release;
        problem.reset(chainsdp_problem_create(&arrays.model));
        if (problem)
            result.reset(chainsdp_solve(problem.get(), &parameters));
    }
    if (!problem)
        throw std::invalid_argument("the model is invalid; the message on stderr tells why");
    if (!result)
        throw std::runtime_error("the solve gave no point; the message on stderr tells why");

    py::dict d;
    d["status"] = chainsdp_status_string(result->status);
    d["X"] = dense_blocks(arrays.orders, result->primal_solution);
    d["S"] = dense_blocks(arrays.orders, result->slack_solution);
    d["x"] = numbers_t(result->num_free, result->free_solution);
    d["y"] = numbers_t(result->num_constraints, result->dual_solution);
    d["primal_objective"] = result->primal_objective_value;
    d["dual_objective"] = result->dual_objective_value;
    d["relative_primal_residual"] = result->relative_primal_residual;
    d["relative_dual_residual"] = result->relative_dual_residual;
    d["relative_objective_gap"] = result->relative_objective_gap;
    d["relative_primal_cone_distance"] = result->relative_primal_cone_distance;
    d["relative_dual_cone_distance"] = result->relative_dual_cone_distance;
    d["relative_complementarity"] = result->relative_complementarity;
    d["iterations"] = result->iterations;
    d["seconds"] = result->solve_seconds;
    d["backend"] = BACKENDS[result->backend];
    d["presolve"] = PRESOLVES[result->presolve];
    d["schur_solver"] = SCHUR_SOLVERS[result->schur_solver];
    return d;
}

} // namespace

PYBIND11_MODULE(_chainsdp_core, module)
{
    module.attr("__version__") = CHAINSDP_VERSION;
#ifdef CHAINSDP_HAS_GPU
    module.attr("backends") = py::make_tuple("cpu", "gpu");
#else
    module.attr("backends") = py::make_tuple("cpu");
#endif
    module.def("default_parameters", &parameters_dict);
    module.def("check_parameters", [](const py::dict &values) { (void)parameters_of(values); });
    module.def("read_model", &read_model);
    module.def("solve", &solve);
}
