#!/usr/bin/env python3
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

"""Writes the lp_block fixtures and computes their optimum with Clarabel.

lp_block.dat-s (SDPA) has a PSD block X of order 2 between the LP blocks (y1, y2) and (y3):

    min  -2 X12 + 3 y1 + 1.5 y2 + 2 y3
    s.t. X11 + X22 + y1 = 1,  X11 - y2 + y3 = 0.1,  X PSD,  y >= 0.

The optimum is X = [0.2 0.4; 0.4 0.8], y = (0, 0.1, 0), value -0.65; with y free the problem is
unbounded. lp_block_sedumi.mat (SeDuMi) and lp_block_sdpt3.mat (SDPT3) add a free variable z and
the constraint X22 + z = 0.5, met by z = -0.3, which leaves the optimum unchanged.
Usage: lp_block.py [directory]   (default: this script's directory; needs NumPy, SciPy, Clarabel)
"""

from pathlib import Path
import sys

import clarabel
import numpy as np
import scipy.io
import scipy.sparse as sp

C_X = np.array([[0.0, -1.0], [-1.0, 0.0]])  # objective of X
A_X = [np.diag([1.0, 1.0]), np.diag([1.0, 0.0]), np.diag([0.0, 1.0])]  # X part of each constraint
c_y = np.array([3.0, 1.5, 2.0])
a_y = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 1.0], [0.0, 0.0, 0.0]])
c_z = 0.0
a_z = np.array([0.0, 0.0, 1.0])
b = np.array([1.0, 0.1, 0.5])
SQRT2 = np.sqrt(2.0)


def svec(M):
    """Upper triangle by columns, off-diagonal entries times sqrt(2): Clarabel's and SDPT3's order."""
    return np.array([M[i, j] * (1.0 if i == j else SQRT2) for j in range(2) for i in range(j + 1)])


def optimum(with_z, y_free):
    """Clarabel on the variables [svec(X), y, z]: <C, X> = svec(C)'svec(X)."""
    m = 3 if with_z else 2
    q = np.concatenate([svec(C_X), c_y, [c_z] if with_z else []])
    n = len(q)
    rows = [np.concatenate([svec(A_X[i]), a_y[i], a_z[i:i + 1] if with_z else []]) for i in range(m)]
    blocks = [sp.csc_matrix(np.array(rows)), -sp.eye(3, n)]  # equalities; s = svec(X)
    cones = [clarabel.ZeroConeT(m), clarabel.PSDTriangleConeT(2)]
    if not y_free:
        blocks.append(-sp.eye(3, n, k=3))  # s = y
        cones.append(clarabel.NonnegativeConeT(3))
    A = sp.vstack(blocks).tocsc()
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-10
    rhs = np.concatenate([b[:m], np.zeros(A.shape[0] - m)])
    solution = clarabel.DefaultSolver(sp.csc_matrix((n, n)), q, A, rhs, cones, settings).solve()
    return solution.status, solution.obj_val


def write_sdpa(path):
    """max <F0, Y> s.t. <Fi, Y> = b_i over Y = blkdiag(diag(y1, y2), X, y3), with F0 = -C and Fi = A_i."""
    lines = ["* lp_block: LP blocks (y1, y2) and (y3) around a PSD block of order 2. ChainSDP reads",
             "* min <-F0, Y>, with optimum -0.65. Written by lp_block.py, which states the problem.",
             "2", "3", "-2 2 -1", " ".join(f"{v:g}" for v in b[:2])]
    for i, (sign, X_part, y_part) in enumerate([(-1.0, C_X, c_y), (1.0, A_X[0], a_y[0]), (1.0, A_X[1], a_y[1])]):
        entries = ([(1, k, k, y_part[k]) for k in range(2)] +
                   [(2, r, c, X_part[r, c]) for r in range(2) for c in range(r, 2)] + [(3, 0, 0, y_part[2])])
        lines += [f"{i} {block} {r + 1} {c + 1} {sign * v:g}" for block, r, c, v in entries if v != 0.0]
    path.write_text("\n".join(lines) + "\n")


def write_sedumi(path):
    """x = [z; y; vec(X)], K.f = 1, K.l = 3, K.s = 2."""
    A = np.column_stack([a_z, a_y, np.array([M.flatten(order="F") for M in A_X])])
    c = np.concatenate([[c_z], c_y, C_X.flatten(order="F")])
    K = {"f": 1.0, "l": 3.0, "s": 2.0}
    scipy.io.savemat(path, {"A": sp.csc_matrix(A), "b": b.reshape(-1, 1), "c": c.reshape(-1, 1), "K": K})


def write_sdpt3(path):
    """Blocks 'l' (y1, y2), 's' X, 'u' z, 'l' y3; At{p} is n_p x m."""
    blk = np.empty((4, 2), dtype=object)
    blk[:, 0] = ["l", "s", "u", "l"]
    blk[:, 1] = [2.0, 2.0, 1.0, 1.0]
    At = np.empty((4, 1), dtype=object)
    At[:, 0] = [sp.csc_matrix(a_y[:, :2].T), sp.csc_matrix(np.array([svec(M) for M in A_X]).T),
                sp.csc_matrix(a_z.reshape(1, -1)), sp.csc_matrix(a_y[:, 2:].T)]
    C = np.empty((4, 1), dtype=object)
    C[:, 0] = [c_y[:2].reshape(-1, 1), sp.csc_matrix(C_X), np.array([[c_z]]), c_y[2:].reshape(-1, 1)]
    scipy.io.savemat(path, {"blk": blk, "At": At, "C": C, "b": b.reshape(-1, 1)})


def main():
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    write_sdpa(directory / "lp_block.dat-s")
    write_sedumi(directory / "lp_block_sedumi.mat")
    write_sdpt3(directory / "lp_block_sdpt3.mat")
    for with_z in (False, True):
        status, value = optimum(with_z, y_free=False)
        free_status, _ = optimum(with_z, y_free=True)
        print(f"{'MAT' if with_z else 'SDPA'}: y >= 0: {status} {value:.12g}; y free: {free_status}")


if __name__ == "__main__":
    main()
