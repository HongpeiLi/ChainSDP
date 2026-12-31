# ChainSDP: A GPU Interior-Point Solver for Certifiable Trajectory Optimization

[![arXiv](https://img.shields.io/badge/arXiv-2612.47725-b31b1b.svg)](https://arxiv.org/abs/2612.47725)
[![PyPI version](https://badge.fury.io/py/chainsdp.svg)](https://pypi.org/project/chainsdp/)
[![Backend](https://img.shields.io/badge/backend-CPU%20%2F%20GPU-blue.svg)](#usage)

**ChainSDP** is an open-source interior-point solver for semidefinite programming (SDP) with CPU and
CUDA backends. It is designed for problems whose constraints form a chain of stages, such as the
moment–sum-of-squares (SOS) relaxations arising in certifiable trajectory optimization, and also
solves general SDPs.

Our work is presented in
[**ChainSDP: A GPU Interior-Point Solver for Certifiable Trajectory Optimization**](https://arxiv.org/abs/2612.47725).

## Problem format

ChainSDP solves the primal–dual pair

```math
\begin{aligned}
\text{(P)} \quad & \min_{X, x} \ \sum_{k=1}^{K} \langle C_k, X_k \rangle + c^\top x
  && \text{s.t.} \quad \sum_{k=1}^{K} \langle A_{ik}, X_k \rangle + a_i^\top x = b_i \ \ \forall i,
  \quad X_k \succeq 0, \\
\text{(D)} \quad & \max_{y, S} \ b^\top y
  && \text{s.t.} \quad S_k = C_k - \sum_{i=1}^{m} y_i A_{ik} \succeq 0 \ \ \forall k,
  \quad \sum_{i=1}^{m} y_i a_i = c .
\end{aligned}
```

- $X_1, \dots, X_K$ are symmetric matrices, each of its own order, and $C_k$, $A_{ik}$ are sparse
  symmetric matrices of the same order.
- $x$ is a vector of free variables, with sparse coefficient vectors $a_i$; $m$ is the number of
  equality constraints.
- A nonnegative variable is a block of order 1, and an inequality is an equality with such a
  variable as its slack. Second-order cones are not supported.

### SOS relaxations

The main application is polynomial optimization over a trajectory, where $\xi_t$ holds the
variables of stage $t$ and every term couples at most two consecutive stages:

```math
\min_{\xi}\ \ell(\xi) = \sum_{t=0}^{N-1} \ell_t(\xi_t, \xi_{t+1})
\quad \text{s.t.} \quad
g_j(\xi_{t_j}, \xi_{t_j+1}) \ge 0, \qquad h_j(\xi_{t_j}, \xi_{t_j+1}) = 0 .
```

Its sparse SOS relaxation looks for the largest $\gamma$ with

```math
\ell - \gamma = \sum_t \sigma_t + \sum_j \sigma_j \, g_j + \sum_j \tau_j \, h_j,
\qquad \sigma_t, \sigma_j \ \text{sums of squares},
```

where each multiplier is a polynomial in the variables of one window $(\xi_t, \xi_{t+1})$.
Comparing coefficients gives (P) with $C_k = 0$: one constraint per monomial, with $b_i$ the
coefficient of the monomial in $\ell$; the Gram matrices of the sums of squares as the blocks
$X_k$; and $\gamma$ and the coefficients of the $\tau_j$ as the free variables $x$. The dual (D) is
the moment relaxation. The optimal $\gamma$ is a certified lower bound on the cost of every
feasible trajectory.

## Installation

### Python package

The package is distributed as source code and compiled during installation. On Ubuntu:

```sh
sudo apt install g++ python3-dev libopenblas-dev liblapack-dev libsuitesparse-dev zlib1g-dev
pip install chainsdp
```

The CUDA backend is included when `nvcc` and cuDSS are found. cuDSS is available as the package
`nvidia-cudss-cu12` or `nvidia-cudss-cu13`; an installation elsewhere is specified by `CUDSS_ROOT`.

```sh
pip install nvidia-cudss-cu12
pip install --no-cache-dir --force-reinstall chainsdp   # also rebuilds a CPU-only installation
python -c "import chainsdp; print(chainsdp.backends)"   # ('cpu', 'gpu')
```

### Command-line executable and C library

Requirements:

- Linux, GCC with OpenMP, CMake 3.20 or newer, and git, which CMake uses to download Spruce
- zlib, BLAS, LAPACK and SuiteSparse (AMD and CHOLMOD)
- Intel MKL, located by `MKLROOT`, for PARDISO on the CPU (recommended)
- CUDA 12.6.2 or newer and cuDSS 0.7 or newer for the CUDA backend
- MATIO for `.mat` files (optional)

CPU build:

```sh
cmake -S . -B build/cpu
cmake --build build/cpu --parallel
```

GPU build, where `CUDSS_ROOT` is the cuDSS installation and `CMAKE_CUDA_ARCHITECTURES` the
architecture of the GPU, e.g. 80 for A100 or 90 for H100:

```sh
cmake -S . -B build/gpu -DCHAINSDP_USE_GPU=ON \
      -DCMAKE_CUDA_ARCHITECTURES=90 -DcuDSS_ROOT="$CUDSS_ROOT"
cmake --build build/gpu --parallel
```

## Usage

The following examples solve

```math
\min_{X} \ \langle C, X \rangle
\quad \text{s.t.} \quad \mathrm{tr}(X) = 1, \quad X \succeq 0,
\qquad C = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix},
```

whose optimal value is the smallest eigenvalue of $C$, equal to 1.

### Python

```python
from chainsdp import Model

model = Model(
    block_orders=[2],
    A=[[0, 0, 0, 0, 1.0], [0, 0, 1, 1, 1.0]],             # [constraint, block, row, column, value]
    b=[1.0],
    C=[[0, 0, 0, 2.0], [0, 1, 0, 1.0], [0, 1, 1, 2.0]],   # [block, row, column, value]
)
model.optimize()
print(model.Status, model.ObjVal, model.X[0])
```

Free variables are defined by the arguments `a` and `c`, and stage labels by `block_stages` and
`constraint_stages`. Models can also be read from files. The backend is selected automatically unless
it is set explicitly:

```python
model = Model.read_file("problem.dat-s")   # SDPA; also .npz (ChainSDP) and .mat (SDPT3, SeDuMi)
model.setParams(Backend="gpu")             # or "cpu"
model.optimize()
```

### Command line

The same problem as a [ChainSDP model file](#model-file):

```python
import numpy as np

np.savez("model.npz",
         tI_size=np.array([2]),
         A=np.array([[0, 0, 0, 0, 1.0], [0, 0, 1, 1, 1.0]]),
         b=np.array([1.0]),
         C=np.array([[0, 0, 0, 2.0], [0, 0, 1, 1.0], [0, 1, 1, 2.0]]))
```

The executable is `build/gpu/chainsdp` or, for a CPU build, `build/cpu/chainsdp`:

```sh
build/gpu/chainsdp -f model.npz -o solution.npz       # ChainSDP model file
build/gpu/chainsdp -f problem.dat-s -o solution.npz   # SDPA, also compressed (.dat-s.gz)
build/gpu/chainsdp -f problem.mat -o solution.npz     # SDPT3 or SeDuMi

build/gpu/chainsdp -f model.npz --cpu                 # CPU backend
build/gpu/chainsdp -f model.npz --gpu                 # CUDA backend
build/gpu/chainsdp -f model.npz -e 1e-8 -t 600        # tolerance, and time limit in seconds
```

By default, small problems are solved on the CPU and larger ones on the GPU.

The solution is written to an `.npz` file:

```python
solution = np.load("solution.npz")
print(solution["status"], solution["pobj"])
```

It contains the primal blocks `X`, the free variables `x_lin`, the dual `y` and the slack `s`, together
with the status, the iteration count, the objectives, the relative errors and the times. The signs are
those of (P) and (D): for an SOS model, the objectives are $-\gamma$, and `y` holds the negated moments.

The status is `OPTIMAL` if the residuals, the distances to the cones, the gap and the complementarity,
measured on the original problem, are below the tolerance, and otherwise `TIME_LIMIT`,
`ITERATION_LIMIT`, `SLOW_PROGRESS` or `NUMERICAL_ERROR`. The exit status of the executable is 0 if the
tolerance is met, 2 if it is not, and 1 on an error.

### C library

`cmake --install build/gpu --prefix <path>` installs ChainSDP as a CMake package, which applications find
through `CMAKE_PREFIX_PATH`:

```cmake
find_package(ChainSDP CONFIG REQUIRED COMPONENTS CUDA)  # without COMPONENTS: the CPU backend only
target_link_libraries(app PRIVATE ChainSDP::Core ChainSDP::CUDA)
```

```c
#include <chainsdp/chainsdp.h>

chainsdp_model_t *model = chainsdp_model_read("model.npz"); /* or fill in the arrays of (P) */
chainsdp_problem_t *problem = chainsdp_problem_create(model);

chainsdp_parameters_t params;
chainsdp_parameters_init(&params, sizeof(params));
params.backend = CHAINSDP_BACKEND_GPU; /* or CHAINSDP_BACKEND_CPU; automatic by default */
chainsdp_result_t *result = chainsdp_solve(problem, &params);
```

`chainsdp_solve(problem, NULL)` uses the default parameters.

### Model file

The ChainSDP model file stores the data of (P) as the arrays below in NumPy's `.npz` container, as
written by `numpy.savez`. It is the only file format with stage labels, which are required to exploit
the chain structure. Indices are 0-based; `tI_size` and the stage labels are int32 or int64, and `A`,
`a`, `b` and `C` are float64.

| Array | Shape | Contents |
|---|---|---|
| `tI_size` | $K$ | orders of the blocks $X_k$ |
| `A` | entries × 5 | rows `[i, k, col, row, value]` of the $A_{ik}$; an off-diagonal entry is given once |
| `a` | entries × 3 | rows `[i, j, value]` of the $a_i$ (optional) |
| `b` | $m$ | right-hand side |
| `C` | entries × 4 | rows `[k, col, row, value]` of the $C_k$ (optional) |
| `c` | number of free variables | objective of $x$; **maximized** when the file has no `C`, as in an SOS program |
| `n_cliques` | scalar | number of stages (optional; required with the labels below) |
| `constraint_to_clique` | $m$ | stage of each constraint; -1 if it couples stages that are not consecutive (optional) |
| `cone_to_clique` | $K$ | stage of each block (optional) |

### Parameters

By default, ChainSDP selects the backend, the presolve and the linear solver from the structure of the
problem. If the solution misses the tolerance on the original problem, another configuration is tried
within the time limit.

| Command line | Python | Default | Meaning |
|---|---|---|---|
| `-e`, `--eps` | `FeasibilityTol`, `OptimalityTol` | `1e-6` | tolerance of the relative errors |
| `-t`, `--time` | `TimeLimit` | `3600` | time limit in seconds; `0` for none |
| `-i`, `--iters` | `IterationLimit` | `200` | iteration limit of one interior-point solve |
| `-v`, `--verbose` | `LogLevel` | `2` | 0: silent; 1: summary; 2: iterations; 3: debug |
| `--cpu`, `--gpu` | `Backend` | `auto` | backend: `cpu` or `gpu` |
| `--presolve` | `Presolve` | `auto` | [presolve](#presolve): `spruce` or `off` |
| `--schur` | `SchurSolver` | `auto` | linear solver: `direct` or, for chains on the GPU, `stage` |

`chainsdp --help` lists all command-line options. In C, the parameters are the fields of
`chainsdp_parameters_t`. ChainSDP uses at most 4 OpenMP threads unless `OMP_NUM_THREADS` is set.

### Presolve

ChainSDP integrates [Spruce](https://github.com/HongpeiLi/spruce) for presolving. Spruce eliminates free
variables, removes linearly dependent equality constraints, and merges rows and columns that are
equivalent by symmetry. The solution of the reduced problem is mapped back to the original one.

By default, the presolve is applied to large problems with many free variables, which are typical of SOS
relaxations. `--presolve spruce` always applies it, and `--presolve off` disables it.

## Citation

If you use ChainSDP in your research, please cite:

**Yicheng Huang, Hongpei Li, Shucheng Kang, Dongdong Ge, Huikang Liu, and Heng Yang.**
[*ChainSDP: A GPU Interior-Point Solver for Certifiable Trajectory Optimization*](https://arxiv.org/abs/2612.47725).
arXiv:2612.47725, 2026.

```bibtex
@misc{huang2026chainsdp,
  title         = {{ChainSDP}: A {GPU} Interior-Point Solver for Certifiable Trajectory Optimization},
  author        = {Yicheng Huang and Hongpei Li and Shucheng Kang and Dongdong Ge and Huikang Liu and Heng Yang},
  year          = {2026},
  eprint        = {2612.47725},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.47725}
}
```

## License

Copyright 2026 Hongpei Li.

Licensed under the Apache License, Version 2.0. See the [LICENSE](LICENSE) file for details. ChainSDP
links [Spruce](https://github.com/HongpeiLi/spruce), which is distributed under the same license.
