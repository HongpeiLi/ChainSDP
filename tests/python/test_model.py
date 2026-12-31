# Copyright 2026 Hongpei Li
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The Python module against optima worked out by hand, on every backend that was built and has a device."""

from pathlib import Path

import numpy as np
import pytest

import chainsdp
from chainsdp import Model

FIXTURES = Path(__file__).parents[1] / "fixtures"


def eigenvalue_model():
    """The smallest eigenvalue of [2 1; 1 2], which is 1, with the eigenvector (1, -1) / sqrt(2)."""
    return Model(
        block_orders=[2],
        A=[[0, 0, 0, 0, 1.0], [0, 0, 1, 1, 1.0]],
        b=[1.0],
        C=[[0, 0, 0, 2.0], [0, 1, 0, 1.0], [0, 1, 1, 2.0]],
    )


def has_gpu():
    if "gpu" not in chainsdp.backends:
        return False
    model = eigenvalue_model()
    model.setParams(Backend="gpu", LogLevel=0)
    try:
        model.optimize()
    except RuntimeError:
        return False
    return True


BACKENDS = [
    "cpu",
    pytest.param("gpu", marks=pytest.mark.skipif(not has_gpu(), reason="no GPU backend, or no device")),
]


def solved(model, backend="cpu", **params):
    model.setParams(Backend=backend, LogLevel=0, **params)
    model.optimize()
    return model


@pytest.mark.parametrize("backend", BACKENDS)
def test_blocks_and_multipliers(backend):
    model = solved(eigenvalue_model(), backend, FeasibilityTol=1e-8, OptimalityTol=1e-8)
    assert model.Status == "OPTIMAL"
    assert model.Route["backend"] == backend
    assert model.ObjVal == pytest.approx(1.0, abs=1e-6) and model.DualObj == pytest.approx(1.0, abs=1e-6)
    (X,), (S,) = model.X, model.S
    np.testing.assert_allclose(X, [[0.5, -0.5], [-0.5, 0.5]], atol=1e-3)
    np.testing.assert_allclose(S, np.array([[2, 1], [1, 2]]) - model.Pi[0] * np.eye(2), atol=1e-6)
    assert model.XFree.size == 0 and model.IterCount > 0 and model.Runtime > 0
    errors = (model.RelGap, model.RelPrimalResidual, model.RelDualResidual, model.RelComplementarity)
    assert max(*errors, model.RelPrimalConeDistance, model.RelDualConeDistance) < 1e-8


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("sparse", [False, True])
def test_free_variable(backend, sparse):
    """The largest r with 1 + u^2 - r = (1, u) X (1, u)': r = 1."""
    a = [[0, 0, 1.0]]
    if sparse:
        a = pytest.importorskip("scipy.sparse").csr_matrix([[1.0], [0.0], [0.0]])
    model = Model([2], A=[[0, 0, 0, 0, 1], [1, 0, 1, 0, 1], [2, 0, 1, 1, 1]], b=[1, 0, 1], a=a, c=[-1.0])
    solved(model, backend)
    assert model.Status == "OPTIMAL"
    assert model.XFree == pytest.approx([1.0], abs=1e-4) and model.ObjVal == pytest.approx(-1.0, abs=1e-4)


def test_blocks_of_several_orders():
    """min tr X_k with (X_k)_00 = k + 1, for orders 1, 3 and 2: X_k = (k + 1) e_0 e_0'."""
    orders = np.array([1, 3, 2])
    k = np.arange(3)
    zero = np.zeros(3, dtype=int)
    block = np.repeat(k, orders)
    entry = np.concatenate([np.arange(n) for n in orders])
    model = Model(orders, A=(k, k, zero, zero, np.ones(3)), b=k + 1.0, C=(block, entry, entry, np.ones(6)))
    solved(model)
    assert model.Status == "OPTIMAL" and [X.shape for X in model.X] == [(1, 1), (3, 3), (2, 2)]
    for n, X in enumerate(model.X):
        assert X[0, 0] == pytest.approx(n + 1, abs=1e-4) and np.abs(X).sum() == pytest.approx(n + 1, abs=1e-2)


@pytest.mark.parametrize("name, optimum", [("tiny_identity.dat-s", 1.0), ("lp_block.dat-s", -0.65)])
def test_sdpa_files(name, optimum):
    assert solved(Model.read_file(FIXTURES / name)).ObjVal == pytest.approx(optimum, abs=1e-5)


def test_model_file(tmp_path):
    """ChainSDP's own file, here with stage labels, gives the model of the same arrays."""
    A = np.array([[0, 0, 0, 0, 1.0], [0, 0, 1, 1, 1.0], [1, 0, 0, 0, 1.0], [1, 1, 0, 0, -1.0]])
    C = np.array([[0, 0, 0, 2.0], [0, 0, 1, 1.0], [0, 1, 1, 2.0], [1, 0, 0, 1.0]])
    stages = {"n_cliques": 2, "cone_to_clique": np.array([0, 1]), "constraint_to_clique": np.array([0, 0])}
    np.savez(tmp_path / "model.npz", tI_size=np.array([2, 1]), A=A, b=np.array([1.0, 0.0]), C=C, **stages)
    read = solved(Model.read_file(tmp_path / "model.npz"))
    given = solved(Model([2, 1], A, [1.0, 0.0], C, block_stages=[0, 1], constraint_stages=[0, 0]))
    assert read.Status == given.Status == "OPTIMAL" and read.ObjVal == given.ObjVal
    assert all(np.array_equal(X, Y) for X, Y in zip(read.X, given.X))


def test_read_only_arrays():
    b = np.array([1.0])
    b.setflags(write=False)
    model = Model([2], [[0, 0, 0, 0, 1.0], [0, 0, 1, 1, 1.0]], b, [[0, 0, 0, 2.0], [0, 1, 1, 3.0]])
    assert solved(model).ObjVal == pytest.approx(2.0, abs=1e-5)


def test_parameters():
    model = eigenvalue_model()
    assert model.Params.FeasibilityTol == model.getParam("eps_feasible_relative") == 1e-6
    model.Params.TimeLimit = 60
    assert model.getParam("time_sec_limit") == 60
    for wrong in ({"Backend": "tpu"}, {"Speed": 11}):
        with pytest.raises(ValueError):
            model.setParams(TimeLimit=1, **wrong)
    assert model.Params.TimeLimit == 60 and model.Params.Backend == "auto"
    with pytest.raises(AttributeError):
        model.Params.Speed
    assert solved(model, IterationLimit=1).Status == "ITERATION_LIMIT"


def test_no_solution_before_a_solve():
    model = eigenvalue_model()
    assert model.Status is None and model.X is None and model.ObjVal is None and model.Route is None


@pytest.mark.parametrize(
    "arguments",
    [
        {"A": [[0, 0, 0, 0]]},  # a column short
        {"A": [[0, 0, 0, 0.5, 1.0]]},  # not an index
        {"A": [[0, 0, 0, 2, 1.0]]},  # outside its block
        {"A": [[1, 0, 0, 0, 1.0]]},  # no such constraint
        {"A": ([0], [0], [0, 1], [0], [1.0])},  # columns of two lengths
        {"block_orders": [0]},
        {"b": [np.nan]},
        {"a": [[0, 0, 1.0]], "c": [1.0], "block_stages": [0, 0]},  # more labels than blocks
    ],
)
def test_invalid_models(arguments):
    valid = {"block_orders": [2], "A": [[0, 0, 0, 0, 1.0]], "b": [1.0]}
    with pytest.raises(ValueError):
        solved(Model(**{**valid, **arguments}))


def test_missing_file():
    with pytest.raises(RuntimeError):
        Model.read_file("no such file.npz")
