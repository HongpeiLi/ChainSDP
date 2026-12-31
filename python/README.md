# ChainSDP

**ChainSDP** is an open-source interior-point solver for semidefinite programming (SDP) with CPU and
CUDA backends. It is designed for problems whose constraints form a chain of stages, such as the
moment-sum-of-squares (SOS) relaxations arising in certifiable trajectory optimization, and also solves
general SDPs.

Our work is presented in
[**ChainSDP: A GPU Interior-Point Solver for Certifiable Trajectory Optimization**](https://arxiv.org/abs/2612.47725).

Source code and documentation: [github.com/HongpeiLi/ChainSDP](https://github.com/HongpeiLi/ChainSDP)

## Installation

The package is distributed as source code and compiled during installation. It requires Linux, GCC,
BLAS, LAPACK, SuiteSparse and zlib. On Ubuntu:

```sh
sudo apt install g++ python3-dev libopenblas-dev liblapack-dev libsuitesparse-dev zlib1g-dev
pip install chainsdp
```

The CUDA backend is included when `nvcc` (CUDA 12.6.2 or newer) and cuDSS are found. cuDSS is
available as the package `nvidia-cudss-cu12` or, for CUDA 13, `nvidia-cudss-cu13`; an installation
elsewhere is specified by `CUDSS_ROOT`.

```sh
pip install nvidia-cudss-cu12
pip install --no-cache-dir --force-reinstall chainsdp   # also rebuilds a CPU-only installation
python -c "import chainsdp; print(chainsdp.backends)"   # ('cpu', 'gpu')
```

## Quick start

The smallest eigenvalue of a symmetric matrix C is the optimal value of min <C, X> subject to
tr(X) = 1 and X positive semidefinite:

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

Models can also be read from files. The backend is selected automatically unless it is set explicitly:

```python
model = Model.read_file("problem.dat-s")   # SDPA; also .npz (ChainSDP) and .mat (SDPT3, SeDuMi)
model.setParams(Backend="gpu")             # or "cpu"
model.optimize()
```

Further parameters, including `FeasibilityTol`, `OptimalityTol`, `TimeLimit`, `LogLevel` and `Presolve`,
are described in the [documentation](https://github.com/HongpeiLi/ChainSDP#parameters).

## License

Apache License 2.0. The package includes the presolver [Spruce](https://github.com/HongpeiLi/spruce)
(Apache License 2.0).
