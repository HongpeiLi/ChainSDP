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

#pragma once

/* Every fixed number of the solver: tolerances, thresholds, limits, step
 * factors, memory budgets, thread counts and the size thresholds that choose
 * an algorithm or a backend, together with the defaults of the public
 * parameters, the command line and the runtime options.
 *
 * This file holds every number; options.def lists which of them an
 * environment variable may override.  Each macro keeps the literal exactly as
 * the code uses it (its type and suffix), so C, C++ and CUDA device code see
 * the same value.  Mathematical constants, CUDA launch geometry, file-format
 * fields and array layouts stay in the code that uses them.
 */

#include <stddef.h>
#include <stdint.h>

/* ---- Defaults of the public parameters (chainsdp_parameters_init) and the CLI ---- */
#define CHAINSDP_DEFAULT_EPS 1e-6            /* relative feasibility and optimality tolerance (-e) */
#define CHAINSDP_DEFAULT_ITERATION_LIMIT 200 /* IPM iteration cap (-i) */
#define CHAINSDP_DEFAULT_TIME_LIMIT 3600.0   /* time limit in seconds; 0 disables (-t) */
#define CHAINSDP_DEFAULT_VERBOSE 2           /* log level (-v) */
#define CHAINSDP_DEFAULT_MEHROTRA_GAMMA 0.90 /* fraction of the step to the cone boundary */

/* ---- IPM iteration, CPU and GPU ---- */
#define CHAINSDP_IPM_STALL_LIMIT 12      /* iterations without progress before the best iterate is returned */
#define CHAINSDP_IPM_STALL_REL_DROP 1e-3 /* relative decrease of the merit that counts as progress */
/* Iterations after the first point that meets the tolerances on the solver's own measures but not on the problem
 * asked for (ipm_request_t.accept). */
#define CHAINSDP_IPM_REFUSED_STEPS 20
/* The rest of a residual is rounding when the recurrence of FGMRES has less than this part of it. */
#define CHAINSDP_IPM_KRYLOV_ROUNDING 0.5

/* ---- CPU IPM ---- */
#define CHAINSDP_CPU_NEWTON_REFINE_STEPS 2 /* original-Newton refinement steps per right-hand side */
/* The original-Newton refinement starts when the primal defect exceeds this
 * fraction of max(||rp||, eps * tau * ||b||). */
#define CHAINSDP_CPU_NEWTON_REFINE_FORCING 0.5
#define CHAINSDP_CPU_CENTERING_MERIT_GATE 1e-5 /* CPU_MULTI_CENTERING tries other sigmas below this merit */
#define CHAINSDP_CPU_CENTERING_SHRINK 0.2      /* CPU_MULTI_CENTERING trial: sigma times this */
#define CHAINSDP_CPU_CENTERING_GROW 3.0        /* CPU_MULTI_CENTERING trial: sigma times this, at most 1 */
#define CHAINSDP_CPU_CENTERING_MIN_GAIN 1.001  /* a trial sigma is kept when its step score is this much larger */
#define CHAINSDP_CPU_KRYLOV_STEPS 8            /* FGMRES steps of the CPU Newton refinement */
#define CHAINSDP_CPU_KRYLOV_MAX_STEPS 12       /* capacity of the CPU FGMRES Hessenberg storage */
#define CHAINSDP_CPU_KRYLOV_TOL 1e-8           /* relative tolerance of the CPU FGMRES */
/* The CPU FGMRES is skipped while the primal defect of the direction is below this
 * fraction of max(||rp||, eps * tau * ||b||). */
#define CHAINSDP_CPU_KRYLOV_FORCING 0.5
#define CHAINSDP_CPU_KRYLOV_BREAKDOWN_EPS_MULTIPLE 64.0 /* CPU FGMRES breakdown, in units of DBL_EPSILON */

/* ---- CPU cones ---- */
#define CHAINSDP_CPU_SOC_STEP_MARGIN 0.9995L    /* SOC step length: this fraction of the distance to the boundary */
#define CHAINSDP_CPU_CONE_PARALLEL_MIN_CONES 64 /* OpenMP over cones from this many cones on */
#define CHAINSDP_CPU_CONE_PARALLEL_MAX_ORDER 64 /* ... when no PSD block is larger than this */

/* ---- Schur regularization, CPU and GPU ---- */
#define CHAINSDP_SCHUR_REG_START 1e-12   /* first diagonal shift of a Schur factorization */
#define CHAINSDP_SCHUR_REG_GROWTH 100.0  /* factor by which a failed factorization raises the shift */
#define CHAINSDP_SCHUR_REG_MAX 1e-4      /* largest shift after a stall or a recovery (GPU) */
#define CHAINSDP_SCHUR_FACTOR_ATTEMPTS 8 /* factorizations tried with growing shifts (CPU) */

/* ---- Pattern of the Schur matrix, CPU and GPU (src/linear/schur/schur_pattern.c) ---- */
#define CHAINSDP_SCHUR_PATTERN_MAX_THREADS 32 /* OpenMP threads, at most one per processor */
#define CHAINSDP_SCHUR_PATTERN_TASK_ROWS 256  /* rows a thread takes at a time */

/* ---- CPU linear algebra ---- */
#define CHAINSDP_CPU_BLAS_THREADS 1               /* MKL BLAS/LAPACK threads (PARDISO sets its own) */
#define CHAINSDP_CPU_PARDISO_PIVOT_PERTURBATION 8 /* iparm[9]: perturb small pivots to 10^-8 */
#define CHAINSDP_CPU_PARDISO_REFINEMENT_STEPS 0   /* iparm[7]: PARDISO's own refinement; the IPM refines */
#define CHAINSDP_CPU_SCHUR_WORKSPACE_BYTES ((size_t)256 * 1024 * 1024) /* Schur scatter plan and pair buffers */
#define CHAINSDP_CPU_SCHUR_REFINE_MAX_STEPS 8                          /* original-Schur refinement steps per solve */
#define CHAINSDP_CPU_SCHUR_REFINE_ATOL 1e-10L                          /* refinement stops at ATOL + RTOL * ||rhs|| */
#define CHAINSDP_CPU_SCHUR_REFINE_RTOL 1e-14L                          /* ... (relative part) */
#define CHAINSDP_CPU_SCHUR_REFINE_CONTRACTION 0.9L /* refinement stops when a step gains less than this */

/* ---- GPU IPM ---- */
#define CHAINSDP_GPU_NEWTON_GATE_RESIDUAL 1e-2    /* FGMRES runs below this primal and dual residual */
#define CHAINSDP_GPU_NEWTON_KRYLOV_STEPS 12       /* GPU_NEWTON_KRYLOV FGMRES steps */
#define CHAINSDP_GPU_NEWTON_KRYLOV_TOL_MAX 1e-7   /* FGMRES tolerance: min(TOL_MAX, TOL_FACTOR * eps) */
#define CHAINSDP_GPU_NEWTON_KRYLOV_TOL_FACTOR 0.1 /* ... (factor of eps) */
/* FGMRES is skipped while the primal defect of the direction is below this fraction of ||rp||, so that the residual
 * falls as fast as the gap over many iterations, or below that one of eps * tau * ||b||. */
#define CHAINSDP_GPU_NEWTON_KRYLOV_FORCING 0.005
#define CHAINSDP_GPU_NEWTON_KRYLOV_TOL_SHARE 0.5
#define CHAINSDP_GPU_NEWTON_KRYLOV_FREE_MEMORY_DIVISOR 4       /* FGMRES workspace: at most free memory / this */
#define CHAINSDP_GPU_NEWTON_KRYLOV_MAX_BYTES ((size_t)1 << 30) /* ... and at most this many bytes */
#define CHAINSDP_GPU_KRYLOV_BREAKDOWN_EPS_MULTIPLE 128.        /* GPU FGMRES breakdown, in units of DBL_EPSILON */
#define CHAINSDP_GPU_SMALL_CONE_MAX_ORDER 24  /* PSD blocks up to this order (at most 32) have their own kernels */
#define CHAINSDP_GPU_SMALL_CONE_MAX_SWEEPS 30 /* ... and the sweep limit of the Jacobi iterations in them */
#define CHAINSDP_GPU_SOC_STEP_MARGIN 0.9995   /* SOC step length: this fraction of the distance to the boundary */
#define CHAINSDP_GPU_TRIDIAGONAL_STEP_MAX_ORDER 256   /* step lengths of larger PSD blocks come from cuSOLVER */
#define CHAINSDP_GPU_RECOVERY_ATTEMPTS 3              /* consecutive recoveries from the best iterate */
#define CHAINSDP_GPU_RECOVERY_BETAS {0.0, 0.05, 0.15} /* weight of the cone center at recoveries 1, 2, 3 */
#define CHAINSDP_GPU_RECOVERY_COOLDOWN 5              /* iterations after a recovery without decreasing the shift */
#define CHAINSDP_GPU_HANDLE_BYTES ((size_t)128 << 20) /* free GPU memory for a cuBLAS or cuDSS handle (66 MiB) */
#define CHAINSDP_GPU_SOLVER_HANDLE_BYTES ((size_t)384 << 20) /* ... and for one of cuSOLVER (292 MiB) */

/* ---- GPU Schur regularization ---- */
#define CHAINSDP_GPU_REG_RELATIVE_SLACK 1e-12    /* two shifts closer than this, relatively, are equal */
#define CHAINSDP_GPU_REG_STALL_ITERS 4           /* stalled iterations before the stage solver raises the shift */
#define CHAINSDP_GPU_REG_HOLD_ITERS 5            /* iterations a raised shift is kept */
#define CHAINSDP_GPU_REG_DECAY_MIN 1e-10         /* the shift decreases on progress while above this */
#define CHAINSDP_GPU_REG_DECAY_FACTOR 10.0       /* ... by this factor */
#define CHAINSDP_GPU_STAGE_REG_FLOOR_MAX 1e-6    /* stage solver: shift >= min(FLOOR_MAX, FLOOR_FACTOR * eps) */
#define CHAINSDP_GPU_STAGE_REG_FLOOR_FACTOR 0.01 /* ... (factor of eps) */
/* ... and in each row at least this fraction (DBL_EPSILON) of the diagonal entry. */
#define CHAINSDP_GPU_STAGE_REG_RELATIVE 2.220446049250313e-16
/* Direct solver: the largest shift tried to make the pivots positive, that of the last attempt on the CPU. */
#define CHAINSDP_GPU_FACTOR_REG_MAX 1e2

/* ---- GPU Schur solves ---- */
#define CHAINSDP_GPU_SCHUR_SOLVE_TOL_MIN 1e-12   /* stage residual: FACTOR * eps within [MIN, MAX] */
#define CHAINSDP_GPU_SCHUR_SOLVE_TOL_MAX 1e-8    /* ... (upper bound) */
#define CHAINSDP_GPU_SCHUR_SOLVE_TOL_FACTOR 0.01 /* ... (factor of eps) */
#define CHAINSDP_GPU_SCHUR_DEFAULT_TOL 1e-8      /* Schur residual tolerance when a caller passes none */
#define CHAINSDP_GPU_STAGE_IR_STEPS 2            /* refinement steps of a stage-backend solve */

/* ---- cuDSS ---- */
#define CHAINSDP_GPU_CUDSS_PIVOT_EPS 1e-300 /* cuDSS replaces pivots below this, which count as failures */

/* ---- GPU Schur assembly ---- */
#define CHAINSDP_GPU_SCHUR_SELECTOR_MIN_ORDER 5           /* selector assembly: smaller PSD blocks, and others with */
#define CHAINSDP_GPU_SCHUR_SELECTOR_MAX_ROW_NNZ 16        /* ... at most this many entries per constraint */
#define CHAINSDP_GPU_SCHUR_SELECTOR_MAX_WORK_RATIO 0.05   /* ... and at most this fraction of the GEMM work */
#define CHAINSDP_GPU_SCHUR_SPARSE_CONGRUENCE_MIN_ORDER 96 /* GPU_SPARSE_CONGRUENCE for PSD blocks this large */
#define CHAINSDP_GPU_SCHUR_ORDERED_MIN_CONES 128          /* groups this large: one launch for all their cones */
#define CHAINSDP_GPU_SCHUR_ORDERED_SMALL_PAIRS 10000      /* ... and smaller ones with so few pairs in a cone */
#define CHAINSDP_GPU_SCHUR_ASSEMBLY_CHUNK_BYTES                                                                        \
    ((uint64_t)(UINT64_C(4) * 1024 * 1024 * 1024)) /* generic assembly scratch */
#define CHAINSDP_GPU_SCHUR_HOST_MEMORY_DIVISOR 2   /* Schur setup host budget: available memory / this */
#define CHAINSDP_GPU_SCHUR_HOST_BUDGET_FALLBACK_BYTES                                                                  \
    ((uint64_t)(UINT64_C(8) * 1024 * 1024 * 1024))       /* ... when unknown */
#define CHAINSDP_GPU_SCHUR_FREE_MEMORY_RESERVE_DIVISOR 5 /* Schur setup leaves free GPU memory / this unused */

/* ---- GPU block PCR ---- */
#define CHAINSDP_GPU_PCR_MAX_BLOCK 512            /* PCR is declined for larger chain blocks */
#define CHAINSDP_GPU_PCR_SINGLE_WARP_MAX_BLOCK 32 /* single-warp kernels up to this block size */
#define CHAINSDP_GPU_PCR_FUSED_MAX_BLOCK 64       /* fused small solves up to this block size */
#define CHAINSDP_GPU_PCR_FUSED_MAX_RHS 4          /* ... and this many right-hand sides */
#define CHAINSDP_GPU_PCR_MAX_DENSE_BORDER 128     /* PCR is declined for more border constraints */
#define CHAINSDP_GPU_PCR_MEMORY_FRACTION 0.70     /* PCR state may use this fraction of the free GPU memory */
#define CHAINSDP_GPU_PCR_BORDER_SHIFTS {1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4} /* relative border shifts tried */
#define CHAINSDP_GPU_PCR_BORDER_MAX_SHIFT 1e-8 /* largest relative border shift accepted */

/* ---- GPU stage solver ---- */
#define CHAINSDP_GPU_STAGE_RETRY_REG 1e-8         /* shift of the one retry after a factor fails */
#define CHAINSDP_GPU_STAGE_REG_GROWTH 100.0       /* shift growth per replay and to reactivate */
#define CHAINSDP_GPU_STAGE_REG_MAX 1e-4           /* largest replay shift */
#define CHAINSDP_GPU_STAGE_DENSE_MAX_REDUCED 1024 /* the chain left is factored densely up to this order */
#define CHAINSDP_GPU_STAGE_SUPERNODAL_BUDGET_MIB ((uint64_t)1024) /* GPU memory for the components */
#define CHAINSDP_GPU_STAGE_COMPONENT_FACTOR_STREAMS 8             /* lanes of the component graphs */
#define CHAINSDP_STAGE_SETUP_THREADS 4                            /* host threads of the setup, the caller included */

/* ---- GPU component factorization ---- */
#define CHAINSDP_GPU_COMPONENT_SMALL_FACTOR_WIDTH 16        /* small-panel factor kernels up to this width */
#define CHAINSDP_GPU_COMPONENT_SMALL_SOLVE_WIDTH 64         /* small-panel solve kernels up to this width */
#define CHAINSDP_GPU_SUPERNODAL_WARP_FORWARD_MAX_WIDTH 32   /* one warp per row up to this supernode width */
#define CHAINSDP_GPU_SUPERNODAL_WARP_TRIANGULAR_MIN_WIDTH 9 /* warp triangular solves from this width on */
#define CHAINSDP_GPU_SUPERNODAL_ROW_PARALLEL_MAX_NODE_BLOCKS ((size_t)512) /* row-parallel levels: node blocks */
#define CHAINSDP_GPU_SUPERNODAL_ROW_PARALLEL_MAX_EXPANDED_BLOCKS ((size_t)(1U << 20)) /* ... and row blocks */

/* ---- Automatic solves: the model's structure (src/route/structure.c) ---- */
#define CHAINSDP_AUTO_SMALL_ORDER 4   /* a small PSD block has at most this order, */
#define CHAINSDP_AUTO_SMALL_COUNT 128 /* ... and a group of equal small blocks at least this many */
/* Sparse free structure: at most one PSD coefficient per constraint on average, and */
#define CHAINSDP_AUTO_SPARSE_FREE_MIN_CONSTRAINTS 24000 /* at least this many constraints, */
#define CHAINSDP_AUTO_SPARSE_FREE_MAX_ORDER 32          /* ... blocks of at most this order */
#define CHAINSDP_AUTO_SPARSE_FREE_MIN_FREE 0.5          /* ... and this many free variables per constraint */

/* ---- Automatic solves: the choice of a route (src/route/route.c) ---- */
/* The GPU from this many stages on, or once a size of the model reaches its limit. */
#define CHAINSDP_AUTO_GPU_MIN_STAGES 10
#define CHAINSDP_AUTO_GPU_MIN_CONSTRAINTS 24000
#define CHAINSDP_AUTO_GPU_MIN_DIMENSION 60000     /* svec length of the PSD blocks, and the free variables */
#define CHAINSDP_AUTO_GPU_MIN_COEFFICIENTS 120000 /* a mirrored pair counts once */
#define CHAINSDP_AUTO_GPU_MIN_CUBIC_WORK 3e6      /* sum of the cubed block orders */
/* Spruce's presolve: at least this many constraints, blocks below the order limit of the backend, and
 * free variables for at least this fraction of the constraints, or this fraction of the constraints
 * with free variables alone. */
#define CHAINSDP_AUTO_SPRUCE_MIN_CONSTRAINTS 4096
#define CHAINSDP_AUTO_SPRUCE_CPU_ORDER_LIMIT 96
#define CHAINSDP_AUTO_SPRUCE_GPU_ORDER_LIMIT 256
#define CHAINSDP_AUTO_SPRUCE_MIN_FREE 0.15
#define CHAINSDP_AUTO_SPRUCE_MIN_FREE_ONLY 0.2
/* After it on the GPU, small blocks: a small median order and no block above this one. */
#define CHAINSDP_AUTO_SMALL_MAX_ORDER 32
/* Small blocks along a chain of stages go to the stage backend: at least this many stages, at most this
 * many constraints, in one stage at most this many (and on average), and at most this fraction of them
 * on an interface of two stages. */
#define CHAINSDP_AUTO_STAGE_MIN_STAGES 5
#define CHAINSDP_AUTO_STAGE_MAX_CONSTRAINTS 400000
#define CHAINSDP_AUTO_STAGE_MAX_STAGE_CONSTRAINTS 4096
#define CHAINSDP_AUTO_STAGE_MAX_INTERFACE 0.1
/* Wide blocks, of at least this order in a model with at most this fraction of constraints with free
 * variables alone: the slack starts at this multiple of the identity. */
#define CHAINSDP_AUTO_WIDE_MIN_ORDER 16
#define CHAINSDP_AUTO_WIDE_MAX_FREE_ONLY 0.15
#define CHAINSDP_AUTO_WIDE_DUAL_START 80.0
/* Without the presolve on the GPU, wide blocks from this order on. */
#define CHAINSDP_AUTO_DIRECT_WIDE_ORDER 96

/* ---- Automatic solves: the attempts (src/route/route.c, solve.c) ---- */
/* The accuracy of the Newton steps on a presolved problem, as a share of the tolerance: the recovery enlarges their
 * errors. Without the presolve it is the tolerance itself, for wide blocks at most the limit. */
#define CHAINSDP_AUTO_SPRUCE_NEWTON_SHARE 0.03
#define CHAINSDP_AUTO_DIRECT_WIDE_NEWTON_LIMIT 2e-8
/* The attempt on the presolved problem ends by this share of the time limit. */
#define CHAINSDP_AUTO_SPRUCE_TIME_SHARE 0.8
#define CHAINSDP_AUTO_OMP_THREADS 4            /* OpenMP threads, unless OMP_NUM_THREADS is set */
#define CHAINSDP_AUTO_SPRUCE_PARDISO_THREADS 1 /* PARDISO threads on a presolved problem (PARDISO_THREADS) */
/* Values of the options (options.def) a route sets; the switches it turns on are in route.c. */
#define CHAINSDP_AUTO_SPARSE_FREE_PRIMAL_WEIGHT 10 /* GPU_NEWTON_PRIMAL_WEIGHT, sparse free structure, second attempt */

/* ---- Spruce's presolve (src/presolve) ---- */
#define CHAINSDP_SPRUCE_RECOVERY_TOLERANCE 1e-6 /* SpruceRequest.tolerance of the recovery */
/* Spruce's elimination limits, wider than its interior-point preset: the free variables that remain
 * share one second-order cone, which costs the late iterations their accuracy. The fill of one elimination
 * stays limited: along a chain, those with much fill leave rows that reach more and more stages, and the
 * Schur matrix grows with the square of the stages. */
#define CHAINSDP_SPRUCE_ELIMINATION_FILL 32         /* nonzeros an elimination may add per entry of its row */
#define CHAINSDP_SPRUCE_ELIMINATION_FILL_BUDGET 1e9 /* ... and all of them, in units of the model's nonzeros */
#define CHAINSDP_SPRUCE_ELIMINATION_FILL_TINY 1e-4  /* smallest entry one may write, relative to its row */
#define CHAINSDP_SPRUCE_ELIMINATION_GROWTH 1e4      /* largest coefficient sum of a substitution over its pivot */

/* ---- Defaults of the runtime options (options.def) ---- */
/* CPU worker */
#define CHAINSDP_CPU_MULTI_CENTERING_DEFAULT 0
#define CHAINSDP_PARDISO_MSGLVL_DEFAULT 0
#define CHAINSDP_PARDISO_THREADS_DEFAULT 4
/* GPU, direct route */
#define CHAINSDP_GPU_CUDSS_DETERMINISTIC_DEFAULT 0
#define CHAINSDP_GPU_NEWTON_KRYLOV_DEFAULT 1
#define CHAINSDP_GPU_NEWTON_PRIMAL_WEIGHT_DEFAULT 1.0
#define CHAINSDP_GPU_SPARSE_CONGRUENCE_DEFAULT 0
