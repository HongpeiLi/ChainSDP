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

/* Device-side state of the GPU IPM, mirroring the host state:
 *   ipm_problem_t <-> gpu_problem_t (A, b, c and the cone metadata)
 *   ipm_scaling_t <-> the NT scaling held in the PSD groups of gpu_problem_t
 *   ipm_schur_t   <-> gpu_schur_t (the Schur complement H and its assembly maps)
 *   sparse_chol_t <-> gpu_chol_t (cuDSS)
 * PSD cones are grouped by order, so each group takes one batched cuBLAS or
 * cuSOLVER call instead of one launch per cone. */

#include "cuda_helpers.cuh"
#include "ipm_gpu_status.cuh"
#include "ipm_types.h"
#include "schur_pattern.h"
#include <cublas_v2.h>
#include <cudss.h>
#include <cusolverDn.h>
#include <cusparse.h>
#include <stdint.h>

/* ---------------------- per-size PSD group --------------------------------- */

/* A "group" holds all PSD cones sharing the same matrix dimension n. Per-cone
 * data (the scaling and the work matrices) is stored contiguous as [ncones, n, n]
 * strided arrays so cuBLAS batched and cuSOLVER batched routines see it natively. */
typedef struct gpu_psd_group_s
{
    int n;      /* matrix dim shared by every cone in the group */
    int len;    /* svec length = n(n+1)/2 */
    int ncones; /* number of cones in this group */
    int n2;     /* n*n */
    bool small; /* the kernels of ipm_gpu_cone_small.cuh do the work, without the buffers below */
    /* device: per-cone metadata */
    int *d_offset_x; /* [ncones] start of this cone's svec in stacked x/s */
    /* device: the NT scaling, one (n,n) matrix per cone, stored contiguous:
     * W = G G' with W S W = X, H = G^-T, and the scaling point
     * G' S G = H' X H = diag(lambda). */
    double *d_W;      /* [ncones * n * n], also owns the allocation of the next three */
    double *d_G;      /* [ncones * n * n] */
    double *d_H;      /* [ncones * n * n] */
    double *d_lambda; /* [ncones * n] */
    /* device: per-cone work buffers (sized n*n each) reused across operations */
    double *d_wa, *d_wb, *d_wc, *d_wd, *d_we;
    double *d_eig; /* [ncones * n] */
    /* device: the matrices of d_G, d_wa and d_wb by cone, for the *Batched APIs;
     * the last two are slices of the first. */
    double **d_G_ptrs, **d_wa_ptrs, **d_wb_ptrs;
    int *d_info; /* [ncones] return-codes for batched ops */
    /* workspace of the eigendecompositions, on the device and on the host */
    cusolverDnParams_t eig_params;
    void *d_eig_work, *h_eig_work;
    size_t d_eig_bytes, h_eig_bytes;
    double *d_step; /* [ncones] per-cone max step */
} gpu_psd_group_t;

/* ---------------------- SOC cone (single) ---------------------------------- */

typedef struct gpu_soc_s
{
    int present; /* 0/1 */
    int offset;  /* offset in stacked vec */
    int n;       /* cone len */
    /* per-iteration scaling values, on device */
    double *d_wbar;         /* [n] normalized scaling point */
    double *d_wbar_h;       /* [n] wbar^{1/2} */
    double *d_soc_scale;    /* [1] scalar */
    double *d_lambda;       /* [n] scaling point S(s) */
    double *d_work;         /* [4 n] for the second-order term */
    double *d_scale_params; /* [5] SOC scaling kernel parameters */
} gpu_soc_t;

/* ---------------------- problem on device --------------------------------- */

typedef struct gpu_problem_s
{
    int m;         /* # constraints */
    int total_dim; /* stacked cone dim */
    int n_cones;
    /* host-side cone array (small, kept on host for orchestration) */
    ipm_cone_t *h_cones;
    /* PSD cones in groups of one order (several for an order past the int offsets) */
    int n_groups;
    gpu_psd_group_t *groups; /* [n_groups] */
    /* SOC cone (at most one in this codebase) */
    gpu_soc_t soc;
    /* The blocks of the small groups together. */
    struct gpu_small_blocks_s *small;
    /* Where a cone operation leaves its status and the max step, so that the
     * host waits for the device and copies once: a slot per PSD group, then
     * soc_slot and small_slot. */
    int n_slots;
    int *d_status;  /* [n_slots] */
    double *d_step; /* [n_slots] */
    int *h_status;  /* pinned, same layout */
    double *h_step;
    /* constraint matrix A on device: CSR (rows are constraints, cols are vars) */
    int *d_A_rowptr, *d_A_colind;
    double *d_A_val;
    int A_nnz;
    /* Host mirror for the setup of the Schur matrix.
     * Owned by gpu_problem_t; avoids downloading A immediately after upload. */
    int *h_A_rowptr, *h_A_colind;
    double *h_A_val;
    /* transpose A^T also in CSR for matvec speed */
    int *d_At_rowptr, *d_At_colind;
    double *d_At_val;
    /* RHS / objective */
    double *d_b;   /* [m] */
    double *d_c;   /* [total_dim] */
    double norm_b; /* host scalar: 1 + ||b||_1 */
    double norm_c; /* host scalar: 1 + ||c||_1 */
    /* cuSPARSE descriptors/workspace (reused per matvec) */
    cusparseSpMatDescr_t A_desc, At_desc;
    cusparseDnVecDescr_t A_x_desc, A_y_desc;
    cusparseDnVecDescr_t At_y_desc, At_x_desc;
    void *d_spmv_buf_A;
    void *d_spmv_buf_At;
    /* host: the place of each cone in the groups */
    int *cone_group; /* [n_cones] group index, -1 if SOC */
    int *cone_slot;  /* [n_cones] slot within its group */
} gpu_problem_t;

static inline int soc_slot(const gpu_problem_t *P)
{
    return P->n_groups;
}
static inline int small_slot(const gpu_problem_t *P)
{
    return P->n_groups + 1;
}

/* The NT scaling lives in the PSD groups (d_W, d_G, d_H, d_lambda) and the SOC of
 * gpu_problem_t; gpu_compute_scaling(P, d_x, d_s) refreshes it in place. */

/* ---------------------- Schur complement on device ------------------------- */

struct gpu_soc_diag_record_s;
struct gpu_soc_u_record_s;

/* Schur assembly state of one PSD group. The c_k constraints touching cone k
 * define its restriction of A, kept as cone-local CSR packed over the group.
 * Assembly applies W^2 with batched GEMMs and forms each cone's local Schur
 * block; d_scatter_idx maps each of its c_k (c_k + 1) / 2 (col, row) pairs to
 * the position in Hx. */
typedef struct gpu_schur_group_s
{
    /* per-cone packed restrictions, one block per cone, all in this group */
    int ncones;       /* = problem.groups[gi].ncones */
    int *h_c_k;       /* [ncones] # constraints per cone */
    int *d_c_k;       /* device copy */
    int *h_acone_off; /* [ncones+1] offsets into d_acone_vals (cols) */
    int *d_acone_off;
    int *h_con_off; /* [ncones+1] offsets into d_acone_con */
    int *d_con_off;
    /* Cone-local CSR restrictions packed over the group: cone k's row pointers
     * are d_acone_rowptr[h_rowptr_off[k] .. h_rowptr_off[k] + c_k], its entries
     * start at h_nnz_off[k]. d_acone_i and d_acone_j give each entry's matrix
     * position; d_acone_val_scaled holds its value times sqrt(2) off the
     * diagonal. Storage is O(nnz(A)), not a dense svec_len x c_k block per cone. */
    int *d_acone_con;           /* [sum_k c_k] global constraint id per column */
    int *d_acone_rowptr;        /* packed per-cone CSR rowptr (sum_k (ncon_k+1)) */
    int *d_acone_i;             /* [total_nnz] row index in the n×n matrix */
    int *d_acone_j;             /* [total_nnz] col index in the n×n matrix */
    double *d_acone_val_scaled; /* [total_nnz] val × (√2 off-diag, 1 diag) */
    int *h_rowptr_off;          /* [B+1] start of cone k's rowptr in d_acone_rowptr */
    int *h_nnz_off;             /* [B+1] start of cone k's nnz block */
    int *d_rowptr_off;          /* device copy of h_rowptr_off */
    int *d_nnz_off;
    /* sizes (host scalars), used to compute global-scratch peak in setup */
    size_t col_mats_total; /* = total_c * n2 for this group */
    int *h_scatter_off, *d_scatter_off;
    int *d_scatter_idx; /* [sum_k c_k*(c_k+1)/2] target Hx position */
    double **d_W_ptrs;  /* [total_c] the matrix of gpu_psd_group.d_W of each item */
    int total_c;        /* sum_k c_k */
    /* In a group of many cones, or of small ones: the cone of each item, and
     * the pairs of each chunk in the order of their Schur targets, so that one
     * launch serves all cones of a chunk. */
    int *d_item_cones; /* [total_c] */
    uint32_t *d_ordered_scatter_targets;
    uint32_t *d_ordered_scatter_items;
    /* Cross-cone batched GEMM schedule: the items of several cones are packed
     * into chunks of chunk_c scratch slots, each multiplied by one pointer-array
     * cublasDgemmBatched (every item has its own W), so small cones cost
     * O(total_c / chunk_c) GEMM calls instead of O(ncones). */
    int n_chunks; /* host: # of chunks for this group */
    /* Per-chunk: start (in global item index) and size. Items are ordered by
     * (cone_idx, b_local_within_cone) — the same order as d_W_ptrs already uses.
     * chunk c covers items [h_chunk_start[c] .. h_chunk_start[c] + h_chunk_size[c]). */
    int *h_chunk_start; /* [n_chunks+1] */
    int *h_chunk_size;  /* [n_chunks] */
    int *h_chunk_pair;  /* [n_chunks+1] first pair of constraints, in the order of d_scatter_idx */
    /* Per-chunk: gather/scatter dispatch — for each cone touching chunk c, the
     * range of items belonging to it (b_start in the cone, chunk size). Packed
     * as parallel arrays of length sum over chunks of cones_in_chunk. */
    int *h_chunk_seg_off; /* [n_chunks+1] start of each chunk's segments */
    int *h_seg_cone;      /* [total_segs] which cone index (in group) */
    int *h_seg_b_start;   /* [total_segs] b_local start in that cone */
    int *h_seg_chunk;     /* [total_segs] # items contributed by that cone */
    int *h_seg_slot;      /* [total_segs] scratch slot start (within chunk) */
    /* Per-group scratch pointer arrays: d_scratch_in + i*n2 for i=0..chunk_c-1.
     * Built once at setup and reused across all chunks. */
    double **d_scratch_in_ptrs;  /* [chunk_c] */
    double **d_scratch_mid_ptrs; /* [chunk_c] */
    int sparse_congruence_inner;
    double **d_scratch_mid_right_ptrs;
    /* Exact sparse-selector assembly.  For SOS moment/localizing blocks each
     * local coefficient matrix usually contains only a handful of coordinates.
     * The direct kernel evaluates <A_a, W A_b W> from those row pairs and skips
     * the dense W*A_b*W intermediates entirely.  A conservative setup-time
     * support/work model selects this path. */
    int use_selector_direct;
    int selector_max_c;
} gpu_schur_group_t;

typedef struct gpu_schur_s
{
    int m;
    /* One triangle of H on the device, as CSR: the upper one for the stage
     * backend, which reads it, and the lower one for cuDSS alone, whose
     * symbolic factorization of it takes a fraction of the time. */
    schur_triangle_t triangle;
    int *d_Hp;    /* [m+1] CSR row pointers */
    int *d_Hi;    /* [Hnnz] col indices in each row */
    double *d_Hx; /* [Hnnz] values */
    int Hnnz;
    int *d_diagpos;               /* [m] CSR position of each diagonal entry (for reg) */
    double *d_unregularized_diag; /* [m], captured after every fresh assembly */
    /* For products with the upper triangle: the row and the position in d_Hx
     * of each entry, column by column. */
    int *d_column_start;  /* [m+1] */
    int2 *d_column_entry; /* [Hnnz] */
    /* For products with the lower one, by cuSPARSE. */
    cusparseSpMatDescr_t H_desc, H_transpose_desc;
    cusparseDnVecDescr_t H_x_desc, H_y_desc;
    void *d_spmv_buf_h;
    void *d_spmv_buf_ht;
    /* per-PSD-group assembly state */
    int ngroups;
    gpu_schur_group_t *groups;
    /* Per-iteration scratch shared by the groups, which are processed one after
     * another; sized to the largest group. */
    double *d_scratch_in;  /* gather target + step C output */
    double *d_scratch_mid; /* step B output */
    size_t scratch_in_n;   /* # doubles in d_scratch_in/_mid (each) */
    /* SOC rank-1 (free-var part); same layout as CPU */
    int soc_present;
    int soc_n;
    double *d_fv_val; /* [soc_nnz] A over the SOC coordinates, by column */
    /* Deterministic SOC schedules, stably grouped by destination.  A single
     * group-head thread performs all additions for one H entry / constraint
     * row in fixed setup order, so neither path needs atomicAdd. */
    struct gpu_soc_diag_record_s *d_soc_diag_records;
    struct gpu_soc_u_record_s *d_soc_u_records;
    int soc_diag_nrecords;
    int soc_u_nrecords;
    int soc_nnz; /* # nonzeros of A in SOC coords (host scalar) */
    /* pointer to the per-iter SOC scaling values (alias to gpu_problem) */
    const double *d_soc_scale_ref;
    const double *d_wbar_ref;
    /* SOC rank-1 vector u and SMW prep */
    double *d_u;      /* [m] */
    double *d_Hinv_u; /* [m] */
    double denom_h;   /* host copy of 1 + u'H^-1 u, refreshed each factor */
    /* Persistent scalars on device so SMW correction in solve doesn't malloc/free
     * per call and doesn't need a host-sync to fetch h_dot. The coef d_smw_coef
     * = (u'w1) / denom_h is computed on-stream and consumed by k_smw_correct_dev. */
    double *d_smw_dot;  /* [1] persistent dot accumulator */
    double *d_smw_coef; /* [1] persistent coefficient */
    double *d_denom_h;  /* [1] persistent denom_h on device */
    double *h_smw_dot;  /* [1] pinned staging; folds denom D2H into IR sync */
    /* Solve scratch */
    double *d_w1;       /* [m] */
    double *d_ir_r;     /* [m], iterative-refinement residual */
    double *d_ir_delta; /* [m], iterative-refinement correction */
    /* Two-column checked-solve scratch.  Keeping residuals and norm outputs on
     * device lets paired Newton directions share one host synchronization. */
    double *d_ir_pair_r;       /* [2*m], column-major residuals */
    double *d_ir_pair_metrics; /* [6]: SOC dots, rhs/residual norms */
    double *h_ir_pair_metrics; /* [6], pinned staging */
    /* When 1, gpu_schur_factor skips the ordinary cuDSS factor step and only
     * assembles/regularizes H.  The stage backend then owns the
     * rank-0 factor and prepares SOC SMW state explicitly. */
    int skip_chol;
    int nfac; /* full cuDSS factorizations */
    /* The shift that the next factorization adds to the diagonal of H, at least.
     * gpu_schur_factor raises it when H needs more, and the IPM lowers it again. */
    double min_reg;
    double applied_reg; /* the shift that d_Hx holds */
    /* CUDA graph capture for the H-assembly phase. The assembly is a fixed
     * sequence of kernel launches + cuBLAS calls operating on fixed device
     * pointers; only the values inside d_Hx and d_W change per IPM iter. We
     * capture once on the first factor call and replay each iter, cutting
     * kernel-launch overhead from O(n_cones) to one. cuDSS factor is NOT in
     * the graph (cudssExecute has CPU work). A failed capture turns it off. */
    int use_assemble_graph;
    cudaGraph_t assemble_graph;
    cudaGraphExec_t assemble_exec;
    int assemble_graph_built;
} gpu_schur_t;

/* ---------------------- cuDSS factor wrapper ------------------------------- */

typedef struct gpu_chol_s
{
    int n;
    cudssHandle_t handle;
    cudssConfig_t config;
    cudssData_t data;
    cudssMatrix_t Amat; /* references H */
    cudssMatrix_t bmat; /* references rhs (rebound per solve) */
    cudssMatrix_t xmat;
    int deterministic_mode; /* the same input gives the same factor and solution, bit for bit */
    /* CSR pointers shared with gpu_schur (don't free here) */
    int *d_Hp, *d_Hi;
    double *d_Hx;
    int Hnnz;
    schur_triangle_t triangle; /* that these arrays hold */
    int has_factored;          /* cuDSS has completed a factorization */
} gpu_chol_t;

/* ---------------------- global library handles ----------------------------- */

typedef struct gpu_handles_s
{
    cublasHandle_t cublas;
    cusolverDnHandle_t cusolver;
    cusparseHandle_t cusparse;
    cudaStream_t stream;
    int device; /* CUDA device to which the global serial context is bound */
} gpu_handles_t;

extern gpu_handles_t g_gpu;

/* Process-wide serialization for the single global CUDA stream and vendor
 * handles.  The lock is recursive because public entry points hold it for the
 * complete object lifetime and then call helpers such as gpu_handles_init().
 * Keep the RAII guard in this C++-only internal header so every early return
 * releases the context lock. */
void gpu_context_lock(void);
void gpu_context_unlock(void);
class gpu_context_guard_t
{
  public:
    gpu_context_guard_t()
    {
        gpu_context_lock();
    }
    ~gpu_context_guard_t()
    {
        gpu_context_unlock();
    }
    gpu_context_guard_t(const gpu_context_guard_t &) = delete;
    gpu_context_guard_t &operator=(const gpu_context_guard_t &) = delete;
};

void gpu_handles_init(void);
void gpu_handles_destroy(void);

/* ---------------------- gpu_problem lifecycle ------------------------------ */

gpu_problem_t *gpu_problem_build(const chainsdp_problem_t *prob);
/* Release the setup-only host CSR mirror once the Schur setup has consumed
 * it. Device SpMV descriptors remain valid. Safe to call more than once. */
void gpu_problem_release_host_csr(gpu_problem_t *P);
void gpu_problem_free(gpu_problem_t *P);

/* spmv on device. y := a*A*x + b*y. */
void gpu_A_mul(gpu_problem_t *P, double a, const double *d_x, double b, double *d_y);
void gpu_At_mul(gpu_problem_t *P, double a, const double *d_y, double b, double *d_x);

/* ---------------------- cone ops (gpu_cone.cu) ----------------------------- */

void gpu_cone_identity(gpu_problem_t *P, double *d_x);
double gpu_cone_degree(gpu_problem_t *P);
/* These return nonzero when an argument is not in the interior of the cone or a
 * result is not finite; the output is unspecified then. */
int gpu_compute_scaling(gpu_problem_t *P, const double *d_x, const double *d_s);
int gpu_cone_inverse(gpu_problem_t *P, const double *d_v, double *d_out);
/* The second-order term of the corrector for the last scaling: S(z), where
 * lambda o z = S^-1(dx) o S(ds) and lambda = S(s) is the scaling point. */
int gpu_second_order_term(gpu_problem_t *P, const double *d_dx, const double *d_ds, double *d_out);
void gpu_apply_WtW(gpu_problem_t *P, const double *d_v, double *d_out);
/* The largest step from x along dx in the cone, 1e30 without a limit; zero after
 * a failure. */
double gpu_max_step(gpu_problem_t *P, const double *d_x, const double *d_dx);

/* ---------------------- Schur (gpu_schur.cu) ------------------------------- */

gpu_schur_t *gpu_schur_setup(gpu_problem_t *P, schur_triangle_t triangle = SCHUR_UPPER);
/* d_column_start and d_column_entry of an upper triangle; part of the setup. */
cudaError_t gpu_schur_index_columns(gpu_schur_t *S);
/* Assembles H at the last scaling and factors H + shift I. */
int gpu_schur_factor(gpu_schur_t *S, gpu_problem_t *P, struct gpu_chol_s *C);
/* The solution of (H + shift I + u u') dy = rhs. */
int gpu_schur_solve(gpu_schur_t *S, struct gpu_chol_s *C, const double *d_rhs, double *d_dy);
/* Helpers for structured rank-0 backends.  After such a backend has solved
 * H * d_Hinv_u = u, prepare the SOC Sherman-Morrison denominator once; each
 * ordinary rank-0 solution can then be corrected in place.  The checked
 * residual is evaluated against the complete M = H + u*u' operator so a
 * structured backend can fail closed to cuDSS before an IPM direction is
 * consumed. */
int gpu_schur_prepare_smw_from_base(gpu_schur_t *S);
void gpu_schur_apply_smw_inplace(gpu_schur_t *S, double *d_solution);
int gpu_schur_check_base_solution(
    gpu_schur_t *S, const double *d_rhs, const double *d_solution, double tolerance, double *out_relative_residual);
int gpu_schur_check_solution(
    gpu_schur_t *S, const double *d_rhs, const double *d_solution, double tolerance, double *out_relative_residual);
int gpu_schur_prepare_pair_check(gpu_schur_t *S);
int gpu_schur_check_solution_pair(gpu_schur_t *S,
                                  const double *d_rhs0,
                                  const double *d_solution0,
                                  const double *d_rhs1,
                                  const double *d_solution1,
                                  double tolerance,
                                  double *out_relative_residual0,
                                  double *out_relative_residual1);
void gpu_schur_free(gpu_schur_t *S);
void gpu_schur_free_on_stream(gpu_schur_t *S, cudaStream_t cleanup_stream);

/* ---------------------- PCR (gpu_pcr.cu) ---------------------------------- */
/* The solver of the chain that the stage backend leaves. Its matrix is
 * block-tridiagonal over the stages and solved by batched PCR in O(log K)
 * parallel depth; a small dense border (at most CHAINSDP_GPU_PCR_MAX_DENSE_BORDER
 * constraints) goes through its Schur complement. */

typedef struct gpu_pcr_s gpu_pcr_t;

/* h_constraint_to_clique maps each of the n constraints to its stage in
 * 0..n_cliques-1, or to -1 for the border; a map that does not fit H, or that
 * leaves a stage empty, gives an inactive PCR. */
gpu_pcr_t *
gpu_pcr_create(int n, int Hnnz, int *d_Hp, int *d_Hi, double *d_Hx, int n_cliques, const int *h_constraint_to_clique);
int gpu_pcr_factor(gpu_pcr_t *P);
int gpu_pcr_solve_checked(gpu_pcr_t *P, const double *d_b, double *d_x);
/* Solve two independent columns through one PCR tree traversal.  The cached
 * factor is shared, while dense-border elimination is applied as a genuine
 * two-column GEMM/TRSM operation. */
int gpu_pcr_solve_pair_checked(gpu_pcr_t *P, const double *d_b0, const double *d_b1, double *d_x0, double *d_x1);
void gpu_pcr_free(gpu_pcr_t *P);
int gpu_pcr_is_active(const gpu_pcr_t *P);

/* ---------------------- chol (gpu_chol.cu) --------------------------------- */

gpu_chol_t *
gpu_chol_create(int n, int Hnnz, int *d_Hp, int *d_Hi, double *d_Hx, schur_triangle_t triangle = SCHUR_UPPER);
/* Zero, the number of pivots that are not positive, or a negative code when cuDSS
 * fails. The factor is of no use unless it is zero. */
int gpu_chol_factor(gpu_chol_t *C);
int gpu_chol_solve(gpu_chol_t *C, const double *d_b, double *d_x);
void gpu_chol_free(gpu_chol_t *C);
