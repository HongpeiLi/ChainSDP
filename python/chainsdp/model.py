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

"""Semidefinite programs as NumPy arrays, and their solutions."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from . import _chainsdp_core as _core

# Other names of the parameters, those of PDHCG and Gurobi where they have one
_PARAM_ALIAS = {
    "TimeLimit": "time_sec_limit",
    "IterationLimit": "iteration_limit",
    "OptimalityTol": "eps_optimal_relative",
    "FeasibilityTol": "eps_feasible_relative",
    "LogLevel": "verbose",
    "OutputFlag": "verbose",
    "Backend": "backend",
    "Presolve": "presolve",
    "SchurSolver": "schur_solver",
}


def _indices(values, name: str) -> np.ndarray:
    values = np.asarray(values)
    indices = values.astype(np.int32)
    if not np.array_equal(indices, values):
        raise ValueError(f"{name} must hold whole numbers below 2^31")
    return indices


def _entries(table, name: str, num_indices: int) -> tuple:
    """The columns of a table whose rows are some indices and a value; also taken as a tuple of columns."""
    if isinstance(table, tuple):
        columns = table
    else:
        table = np.asarray(table, dtype=np.float64)
        if table.ndim != 2 or table.shape[1] != num_indices + 1:
            raise ValueError(f"{name} must have the shape (entries, {num_indices + 1})")
        columns = tuple(table.T)
    if len(columns) != num_indices + 1:
        raise ValueError(f"{name} must have {num_indices + 1} columns")
    return (*(_indices(column, name) for column in columns[:-1]), np.asarray(columns[-1], dtype=np.float64))


class _Params:
    """The parameters of a model as attributes, under either of their names."""

    def __init__(self, model: Model):
        object.__setattr__(self, "_model", model)

    def __getattr__(self, name: str):
        return self._model.getParam(name)

    def __setattr__(self, name: str, value) -> None:
        self._model.setParam(name, value)


class Model:
    """The semidefinite program

        minimize    sum_k <C_k, X_k> + c'x
        subject to  sum_k <A_ik, X_k> + a_i'x = b_i  for every i,
                    X_k positive semidefinite, x free.

    Indices are 0-based. Each C_k and A_ik is given by one triangle: an entry off the diagonal stands
    for its mirror image too, and entries at the same position add up.

    Args:
        block_orders: the orders of the blocks X_k.
        A: the entries of the A_ik, an array with the rows [i, k, row, column, value].
        b: the right-hand side.
        C: the entries of the C_k, an array with the rows [k, row, column, value].
        a: the a_i, an array with the rows [i, j, value] or a SciPy sparse matrix with the rows a_i'.
        c: the objective of the free variables.
        block_stages: the stage of each block, for problems along a chain.
        constraint_stages: the stage of each constraint, -1 for one that couples stages far apart.

    A, C and a may also be tuples of their columns, which saves memory for large problems.
    """

    def __init__(self, block_orders, A, b, C=None, a=None, c=None, *, block_stages=None, constraint_stages=None):
        data = {
            "block_orders": _indices(block_orders, "block_orders"),
            "A": _entries(A, "A", 4),
            "b": np.asarray(b, dtype=np.float64),
            "num_free": 0,
            "c": None if c is None else np.asarray(c, dtype=np.float64),
            "num_stages": 0,
            "block_stages": None,
            "constraint_stages": None,
        }
        if C is not None:
            data["C"] = _entries(C, "C", 3)
        if a is not None:
            if hasattr(a, "tocoo"):
                data["num_free"] = a.shape[1]
                a = a.tocoo()
                a = (a.row, a.col, a.data)
            data["a"] = _entries(a, "a", 2)
            if len(data["a"][1]):
                data["num_free"] = max(data["num_free"], int(data["a"][1].max()) + 1)
        if c is not None:
            data["num_free"] = max(data["num_free"], len(data["c"]))
        for name, stages in (("block_stages", block_stages), ("constraint_stages", constraint_stages)):
            if stages is not None:
                data[name] = _indices(stages, name)
                data["num_stages"] = max(data["num_stages"], int(data[name].max(initial=-1)) + 1)
        self._setup(data)

    def _setup(self, data: dict) -> None:
        self._data = data
        self._params = _core.default_parameters()
        self.Params = _Params(self)
        self._clear()

    @classmethod
    def read_file(cls, path) -> Model:
        """The model of a file: ChainSDP's .npz, SDPA .dat-s or .dat-s.gz, or SDPT3 and SeDuMi .mat."""
        model = cls.__new__(cls)
        model._setup(_core.read_model(str(path)))
        return model

    # ---- Parameters ----

    def setParam(self, name: str, value: Any) -> None:
        self.setParams(**{name: value})

    def setParams(self, **values) -> None:
        """Sets parameters by name, for example FeasibilityTol=1e-8, TimeLimit=600 or Backend="cpu"."""
        params = {**self._params, **{_PARAM_ALIAS.get(name, name): value for name, value in values.items()}}
        _core.check_parameters(params)
        self._params = params

    def getParam(self, name: str) -> Any:
        try:
            return self._params[_PARAM_ALIAS.get(name, name)]
        except KeyError:
            raise AttributeError(f"there is no parameter '{name}'") from None

    # ---- The solve ----

    def optimize(self) -> None:
        """Solves the model. Status and the other attributes below then describe the best point found."""
        self._clear()
        result = _core.solve(self._data, self._params)
        self._result = result
        ends = np.cumsum(self._data["block_orders"].astype(np.int64) ** 2)[:-1]
        for name in ("X", "S"):
            blocks = np.split(result[name], ends)
            self._blocks[name] = [block.reshape(n, n) for block, n in zip(blocks, self._data["block_orders"])]

    def _clear(self) -> None:
        self._result: dict = {}
        self._blocks: dict = {}

    @property
    def Status(self) -> Optional[str]:
        """OPTIMAL when the point meets the tolerances, else TIME_LIMIT, ITERATION_LIMIT, SLOW_PROGRESS or
        NUMERICAL_ERROR; None before a solve, as the other attributes."""
        return self._result.get("status")

    @property
    def X(self) -> Optional[list]:
        """The blocks X_k."""
        return self._blocks.get("X")

    @property
    def XFree(self) -> Optional[np.ndarray]:
        """The free variables x."""
        return self._result.get("x")

    @property
    def Pi(self) -> Optional[np.ndarray]:
        """The multipliers y of the constraints."""
        return self._result.get("y")

    @property
    def S(self) -> Optional[list]:
        """The dual slacks S_k = C_k - sum_i y_i A_ik."""
        return self._blocks.get("S")

    @property
    def ObjVal(self) -> Optional[float]:
        return self._result.get("primal_objective")

    @property
    def DualObj(self) -> Optional[float]:
        return self._result.get("dual_objective")

    @property
    def RelGap(self) -> Optional[float]:
        return self._result.get("relative_objective_gap")

    @property
    def RelPrimalResidual(self) -> Optional[float]:
        return self._result.get("relative_primal_residual")

    @property
    def RelDualResidual(self) -> Optional[float]:
        return self._result.get("relative_dual_residual")

    @property
    def RelPrimalConeDistance(self) -> Optional[float]:
        """The distance of X from the semidefinite cone."""
        return self._result.get("relative_primal_cone_distance")

    @property
    def RelDualConeDistance(self) -> Optional[float]:
        """The distance of S from the semidefinite cone."""
        return self._result.get("relative_dual_cone_distance")

    @property
    def RelComplementarity(self) -> Optional[float]:
        return self._result.get("relative_complementarity")

    @property
    def IterCount(self) -> Optional[int]:
        return self._result.get("iterations")

    @property
    def Runtime(self) -> Optional[float]:
        """Seconds of the solve."""
        return self._result.get("seconds")

    @property
    def Route(self) -> Optional[dict]:
        """What the point came by: backend, presolve and schur_solver."""
        return {name: self._result[name] for name in ("backend", "presolve", "schur_solver")} if self._result else None
