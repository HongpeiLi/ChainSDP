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

/* Batched block-tridiagonal parallel cyclic reduction (PCR) for the Schur
 * complement that the stage solver leaves along the chain. A clique is a stage
 * of that chain.
 *
 *   create: take the clique of each constraint (or the dense border) from the
 *           caller, plan log2(K) reduction rounds, and allocate the padded
 *           batched workspace.
 *   factor: scatter H into the dense diagonal blocks B, couplings C and border
 *           blocks Q, D, then eliminate with batched Cholesky factorizations.
 *   solve:  permute b, run the reduction and back substitution to get
 *           z = H_nb^{-1} b_nb, then with S = D - Q^T Z (Z = H_nb^{-1} Q) set
 *           x_b = S^{-1}(b_b - Q^T z), x_nb = z - Z x_b, and unpermute.
 *
 * Blocks are padded to max_b with an identity diagonal and zero couplings, so
 * the padding factors to the identity and receives no updates. */

#include "cuda_helpers.cuh"
#include "ipm_gpu_internal.cuh"
#include "parameters.h"
#include "utils.h"
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <vector>

struct PcrGatherTarget
{
    int block;
    int left_contribution;  /* C_left,i y_i; applied first */
    int right_contribution; /* C_i,right^T y_i; applied second */
};

struct PcrRound
{
    std::vector<int> elim, left, right;
    int factor_info_offset = 0;

    /* ---- Pre-baked SOLVE_ONLY pointer arrays (populated by bake_solve_pointers).
     * Each array is on device, sized exactly to its sub-batch count. */
    int n_elim = 0, n_LR = 0, n_L = 0, n_R = 0;
    /* potrs over all elim blocks */
    double **d_B_all = nullptr, **d_r_i_all = nullptr;
    /* LR cross-edge factor update. */
    double **d_C_li_LR = nullptr;
    double **d_C_lr_LR_f = nullptr; /* one ptr per LR, points into d_C_extra */

    /* Persistent Y = B^{-1} C^T storage (computed once at factor, reused at
     * every solve's back-sub). Removes the matrix-solve from the solve hot path.
     * Y_li[e] is b×b column-major. Each (buf, ptr-array) pair: buf is contiguous
     * device data, *_p is a device array of ptrs into buf. */
    double *d_Y_li_LR_buf = nullptr;
    double *d_Y_ir_LR_buf = nullptr;
    double **d_Y_ir_LR_p = nullptr;
    double *d_Y_li_L_buf = nullptr;
    double *d_Y_ir_R_buf = nullptr;

    /* Unified FACTOR_ONLY views.  All left and right matrix RHS solves in one
     * PCR round share a single batched POTRS submission; the left and right
     * Schur updates are likewise each submitted as one GEMM batch. */
    int n_factor_Y = 0, n_factor_left = 0, n_factor_right = 0;
    double **d_factor_Y_src = nullptr;
    double **d_factor_Y_dst = nullptr;
    double **d_factor_Y_B = nullptr;
    double **d_factor_left_C = nullptr;
    double **d_factor_left_Y = nullptr;
    double **d_factor_left_B = nullptr;
    double **d_factor_right_C = nullptr;
    double **d_factor_right_Y = nullptr;
    double **d_factor_right_B = nullptr;

    /* UNIFIED per-elim pointer arrays (size n_elim) for fused round kernels.
     * Entry e is nullptr if elim e has no left/right neighbor. */
    double **d_C_li_all = nullptr; /* per elim, b×b matrix ptr or null */
    double **d_C_ir_all = nullptr;
    double **d_r_left_all = nullptr; /* per elim, b-vector ptr or null */
    double **d_r_right_all = nullptr;
    double **d_Y_li_all = nullptr; /* per elim, points into Y_li_LR_buf or Y_li_L_buf */
    double **d_Y_ir_all = nullptr;

    /* Dense-border multi-RHS solve views.  Each array has n_elim*n_border
     * entries: matrix pointers are repeated per RHS while vector pointers
     * address columns of d_smw_z1 (padded_nb-by-n_border, column-major). */
    int mrhs_batch = 0;
    double **d_mrhs_B = nullptr;
    double **d_mrhs_C_li = nullptr;
    double **d_mrhs_C_ir = nullptr;
    double **d_mrhs_Y_li = nullptr;
    double **d_mrhs_Y_ir = nullptr;
    double **d_mrhs_r_i = nullptr;
    double **d_mrhs_r_left = nullptr;
    double **d_mrhs_r_right = nullptr;

    /* Two-column Newton solve views.  The two RHS columns live in
     * d_r_pair with rhs_size leading dimension.  Repeating the immutable
     * factor/coupling pointers across columns lets every PCR round issue one
     * batched triangular solve instead of traversing the reduction tree twice. */
    int pair_batch = 0;
    double **d_pair_B = nullptr;
    double **d_pair_C_li = nullptr;
    double **d_pair_C_ir = nullptr;
    double **d_pair_Y_li = nullptr;
    double **d_pair_Y_ir = nullptr;
    double **d_pair_r_i = nullptr;
    double **d_pair_r_left = nullptr;
    double **d_pair_r_right = nullptr;

    /* Stable small-block vector-solve plan.  Unlike the repeated pointer views
     * above, the fused kernels keep RHS columns in their regular column-major
     * arenas and address them through block indices. */
    int *d_fused_elim = nullptr;
    int n_fused_gather = 0;
    PcrGatherTarget *d_fused_gather = nullptr;
};

struct Edge
{
    int left, right, slot;
};

struct gpu_pcr_s
{
    int m;
    int K;
    int n_border;
    int n_nb;
    int max_b;
    int padded_nb; /* K * max_b */
    int rhs_size;  /* padded_nb + n_border */

    std::vector<int> block_size;
    std::vector<int> block_offset;
    std::vector<int> border_idx;
    std::vector<int> perm;
    std::vector<int> rhs_perm; /* original index -> padded RHS slot */
    std::vector<int> iperm;
    std::vector<int> rowidx_host;   /* [Hnnz]: row index of each H nnz */
    std::vector<int> block_of_host; /* [m]: permuted_idx → block (0..K-1) or -1 */

    std::vector<PcrRound> rounds;
    int max_n_elim;
    int extra_cap;

    /* Refs (not owned) */
    int n;
    int Hnnz;
    int *d_Hp, *d_Hi;
    double *d_Hx;

    /* Device metadata */
    int *d_Hrowidx, *d_perm, *d_rhs_perm, *d_block_of, *d_block_offset;

    /* Dense blocks */
    double *d_B, *d_C, *d_C_extra;
    /* Factor cache: B holds Cholesky factors of Schur-complemented blocks and
     * C/C_extra hold reduced couplings.  The baked solve is read-only, so these
     * arrays themselves are the cache; no duplicate snapshot is required. */
    int factor_cached; /* 1 after gpu_pcr_factor; 0 otherwise */
    double *d_Q;       /* [padded_nb * n_border] coupling */
    double *d_D;       /* [n_border * n_border] border-border */
    double *d_smw_z1;  /* [padded_nb * n_border] H_nb^-1 Q */
    double *d_smw_S;   /* [n_border * n_border] Cholesky factor of Schur */

    /* RHS / scratch */
    double *d_r_perm;
    double *d_r_pair; /* [rhs_size x 2], column-major */
    double *d_fused_delta_left = nullptr;
    double *d_fused_delta_right = nullptr;

    /* cuSOLVER workspace */
    double *d_work;
    int lwork;
    int *d_info_single;
    int *d_factor_status;    /* [code, round, batch], set on device */
    int *d_factor_info;      /* one non-overlapping cuSOLVER info slot/item */
    double **d_factor_B_all; /* flattened eliminated blocks + root */
    int *d_factor_round_all;
    int *d_factor_batch_all;
    int *d_factor_first_failure;
    int factor_item_count = 0;
    int root_info_offset = 0;
    cublasHandle_t blas;
    cusolverDnHandle_t solver;

    /* CUDA Graph capture for SOLVE_ONLY hot path.
     * State machine:
     *   0 = no graph yet (the first call runs live, then the state becomes 1)
     *   1 = warmed up (next call captures, instantiates, launches; goes to 2)
     *   2 = captured (subsequent calls just cudaGraphLaunch) */
    cudaStream_t stream;
    cudaGraph_t solve_graph;
    cudaGraphExec_t solve_graph_exec;
    int solve_graph_state;
    cudaGraph_t pair_graph;
    cudaGraphExec_t pair_graph_exec;
    int pair_graph_state;
    int graph_disabled;
    /* Factor graph (same state machine semantics as solve_graph). */
    cudaGraph_t factor_graph;
    cudaGraphExec_t factor_graph_exec;
    int factor_graph_state;
    /* Kernel dispatch by block size b (parameters.h): single-warp kernels up to
     * CHAINSDP_GPU_PCR_SINGLE_WARP_MAX_BLOCK, multi-warp (_mw) kernels up to
     * CHAINSDP_GPU_PCR_MAX_BLOCK; larger blocks are rejected at create.  Block
     * solves always apply the Cholesky factors (POTRS/TRSM): explicit inverses
     * lose backward stability on late-IPM Schur systems. */
    int fused_small_solve = 0; /* custom vector POTRS, b <= CHAINSDP_GPU_PCR_FUSED_MAX_BLOCK */
    int root_idx = -1;         /* clique index of root, found at create */
    double **d_mrhs_root_B = nullptr;
    double **d_mrhs_root_r = nullptr;
    double **d_pair_root_B = nullptr;
    double **d_pair_root_r = nullptr;

    /* The rows are in the order of their padded slots, so that k_permute_vec and
     * k_unpermute_vec reduce to copies. */
    int rhs_perm_is_identity = 0;

    int active;
    int last_error = 0;
    int disable_reason = 0;
};

static inline int ceil_div_positive(int value, int divisor)
{
    return 1 + (value - 1) / divisor;
}

enum
{
    PCR_DISABLE_NONE = 0,
    PCR_DISABLE_TOO_MANY_BORDERS = 1,
    PCR_DISABLE_INVALID_LAYOUT = 2,
    PCR_DISABLE_LONG_RANGE = 3,
    PCR_DISABLE_BLOCK_TOO_LARGE = 4,
    PCR_DISABLE_MEMORY = 5
};

/* =========================== helpers =================================== */

static std::vector<PcrRound> build_pcr_plan(int K)
{
    std::vector<PcrRound> rounds;
    if (K <= 1)
        return rounds;
    std::vector<char> active(K, 1);
    size_t h = 1;
    while (true)
    {
        std::vector<int> alive;
        for (size_t i = 0; i < (size_t)K; i += h)
            if (active[i])
                alive.push_back((int)i);
        if ((int)alive.size() <= 1)
            break;
        PcrRound r;
        for (size_t j = 1; j < alive.size(); j += 2)
        {
            int i = alive[j];
            int l = alive[j - 1];
            int rt = (j + 1 < alive.size()) ? alive[j + 1] : -1;
            r.elim.push_back(i);
            r.left.push_back(l);
            r.right.push_back(rt);
            active[i] = 0;
        }
        rounds.push_back(std::move(r));
        /* Avoid signed or size_t wrap for hostile direct-API metadata.  Once the
         * stride reaches K the next alive set contains at most the root. */
        h = (h > (size_t)K / 2) ? (size_t)K : h * 2;
    }
    return rounds;
}

/* =========================== kernels =================================== */

/* k_set_B_identity: initialize B[K, max_b, max_b] to identity (diagonal=1, rest=0). */
__global__ void k_set_B_identity(double *B, int K, int max_b)
{
    int blk = blockIdx.x;
    if (blk >= K)
        return;
    double *Bp = B + (size_t)blk * max_b * max_b;
    int tid = threadIdx.x;
    int n_elem = max_b * max_b;
    for (int t = tid; t < n_elem; t += blockDim.x)
    {
        int i = t % max_b, j = t / max_b;
        Bp[t] = (i == j) ? 1.0 : 0.0;
    }
}

/* k_extract: for each H nnz entry (r, c, val), scatter to dense block layout.
 *   - If both r, c map to same block k (non-border): B[k][i, j] (active region)
 *   - If r in block k, c in block k+1 (or vice versa): C[k][active region]
 *   - If one in border: Q (coupling) and D (border × border)
 * Each thread handles one H nnz entry. H is upper-tri stored (r <= c). */
__global__ void k_extract(int Hnnz,
                          const int *Hp,
                          const int *Hi,
                          const double *Hx,
                          const int *rowidx,
                          const int *perm,
                          const int *block_of,
                          const int *block_offset,
                          int max_b,
                          int K,
                          int n_nb,
                          int padded_nb,
                          int n_border,
                          double *B,
                          double *C,
                          double *Q,
                          double *D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Hnnz)
        return;
    int r = rowidx[idx];
    int c = Hi[idx];
    double v = Hx[idx];
    int pr = perm[r], pc = perm[c];
    int br = block_of[pr], bc = block_of[pc];
    /* Convert (br, bc) to (bmin, bmax) so we always look at block order */
    if (br >= 0 && bc >= 0)
    {
        int bmin = br, bmax = bc;
        int pmin = pr, pmax = pc;
        if (br > bc)
        {
            bmin = bc;
            bmax = br;
            pmin = pc;
            pmax = pr;
        }
        int i_in = pmin - block_offset[bmin]; /* row index within bmin block */
        int j_in = pmax - block_offset[bmax]; /* col index within bmax block */
        if (bmax == bmin)
        {
            /* Diagonal block: write both (i,j) and (j,i) for symmetry. */
            double *Bp = B + (size_t)bmin * max_b * max_b;
            Bp[i_in + j_in * max_b] = v;
            if (i_in != j_in)
                Bp[j_in + i_in * max_b] = v;
        }
        else if (bmax == bmin + 1)
        {
            /* Off-diag C_bmin: rows in bmin, cols in bmax. */
            double *Cp = C + (size_t)bmin * max_b * max_b;
            Cp[i_in + j_in * max_b] = v;
        }
        /* bmax > bmin + 1 is a long-range coupling, rejected at create. */
    }
    else if (br < 0 && bc >= 0)
    {
        /* r is border, c is non-border: Q row r-th-border × col pc */
        int bi = pr - n_nb; /* border index */
        if (bi >= 0 && bi < n_border)
        {
            int qrow = bc * max_b + (pc - block_offset[bc]);
            Q[qrow + bi * (size_t)padded_nb] = v;
        }
    }
    else if (bc < 0 && br >= 0)
    {
        int bi = pc - n_nb;
        if (bi >= 0 && bi < n_border)
        {
            int qrow = br * max_b + (pr - block_offset[br]);
            Q[qrow + bi * (size_t)padded_nb] = v;
        }
    }
    else
    {
        /* Both border: D entry */
        int bi = pr - n_nb, bj = pc - n_nb;
        if (bi >= 0 && bi < n_border && bj >= 0 && bj < n_border)
        {
            D[bi + bj * (size_t)n_border] = v;
            if (bi != bj)
                D[bj + bi * (size_t)n_border] = v;
        }
    }
}

/* k_permute_vec: x_perm[perm[i]] = x[i] for i in [0, m). */
__global__ void k_permute_vec(int m, const int *perm, const double *src, double *dst)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m)
        dst[perm[i]] = src[i];
}
/* k_unpermute_vec: x[i] = x_perm[perm[i]]. */
__global__ void k_unpermute_vec(int m, const int *perm, const double *src, double *dst)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m)
        dst[i] = src[perm[i]];
}

/* The baked factor path gives every round a distinct devInfo slice, so all
 * Cholesky results can be validated with one launch after the root factor.
 * cuSOLVER can report info==0 for an input whose arithmetic overflowed to Inf,
 * so a non-finite or non-positive factor diagonal is also a failure.
 * atomicMin selects the same earliest (round,batch) item deterministically;
 * it only touches failure metadata and never participates in numeric work. */
__global__ void
k_find_baked_factor_failure(int *info, const double *const *factors, int count, int b, int *first_failure)
{
    int item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= count)
        return;
    int code = info[item];
    const double *L = factors[item];
    if (code == 0)
    {
        for (int i = 0; i < b; ++i)
        {
            const double d = L[i + (size_t)i * b];
            if (!(d > 0.0) || !isfinite(d))
            {
                code = -1000000 - (i + 1);
                info[item] = code;
                break;
            }
        }
    }
    if (code != 0)
        atomicMin(first_failure, item);
}

__global__ void k_finalize_baked_factor_failure(
    const int *info, const int *round_of, const int *batch_of, int count, const int *first_failure, int *factor_status)
{
    if (blockIdx.x != 0 || threadIdx.x != 0)
        return;
    const int item = *first_failure;
    if (item < count)
    {
        factor_status[0] = info[item];
        factor_status[1] = round_of[item];
        factor_status[2] = batch_of[item];
    }
}

/* Dense-border Cholesky safety helpers.  cuSOLVER reports loss of positive
 * definiteness through devInfo, but a non-finite factor can still escape with
 * devInfo == 0 on sufficiently ill-scaled input. */
__global__ void k_add_dense_diag(double *A, int n, double shift)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        A[i + (size_t)i * n] += shift;
}

__global__ void k_validate_cholesky_diag(const double *L, int n, int *info)
{
    if (blockIdx.x != 0 || threadIdx.x != 0 || info[0] != 0)
        return;
    for (int i = 0; i < n; i++)
    {
        const double d = L[i + (size_t)i * n];
        if (!(d > 0.0) || !isfinite(d))
        {
            /* Keep this distinct from positive cuSOLVER leading-minor indices and
             * negative cuSOLVER argument errors. */
            info[0] = -1000000 - (i + 1);
            return;
        }
    }
}

/* Prepare one unified matrix-RHS batch.  Left-neighbor entries are first and
 * need C_li^T; right-neighbor entries follow and need C_ir unchanged. */
__global__ void k_batch_prepare_factor_y(const double *const *src, double *const *dst, int b, int n_transpose)
{
    const int batch = blockIdx.x;
    const int n_elem = b * b;
    const double *s = src[batch];
    double *d = dst[batch];
    if (batch < n_transpose)
    {
        for (int tid = threadIdx.x; tid < n_elem; tid += blockDim.x)
        {
            const int row = tid % b, col = tid / b;
            d[col + row * b] = s[row + col * b];
        }
    }
    else
    {
        for (int tid = threadIdx.x; tid < n_elem; tid += blockDim.x)
            d[tid] = s[tid];
    }
}

/* Back substitution of one round, multi-warp variant of k_round_back_fused. */
__global__ void k_round_back_fused_mw(const double *const *Y_li_ptrs,
                                      const double *const *r_left_ptrs,
                                      const double *const *Y_ir_ptrs,
                                      const double *const *r_right_ptrs,
                                      double *const *r_i_ptrs,
                                      int b)
{
    int e = blockIdx.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    double *r_i = r_i_ptrs[e];
    const double *Y_li = Y_li_ptrs[e];
    const double *Y_ir = Y_ir_ptrs[e];
    const double *r_l = (Y_li != nullptr) ? r_left_ptrs[e] : nullptr;
    const double *r_r = (Y_ir != nullptr) ? r_right_ptrs[e] : nullptr;
    for (int out = tid; out < b; out += bdim)
    {
        double delta = 0;
        if (Y_li != nullptr)
        {
            for (int j = 0; j < b; j++)
                delta += Y_li[out + j * b] * r_l[j];
        }
        if (Y_ir != nullptr)
        {
            for (int j = 0; j < b; j++)
                delta += Y_ir[out + j * b] * r_r[j];
        }
        r_i[out] -= delta;
    }
}

/* ===== Ordered neighbor updates (no atomicAdd) =====
 * Within one PCR round every eliminated block has a distinct left and a
 * distinct right neighbor, so each of the two kernels writes distinct memory.
 * The right neighbor of block i and the left neighbor of block i+2 coincide,
 * but the left kernel completes before the right one on the stream, so plain
 * subtractions accumulate in a fixed order. */

/* Pass B (left): r_left -= C_li * r_i. No atomic — unique r_left per elim. */
__global__ void
k_round_fwd_left_mw(const double *const *C_li_ptrs, const double *const *r_i_ptrs, double *const *r_left_ptrs, int b)
{
    int e = blockIdx.x;
    const double *C_li = C_li_ptrs[e];
    if (C_li == nullptr)
        return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    const double *r = r_i_ptrs[e];
    double *r_left = r_left_ptrs[e];
    for (int out = tid; out < b; out += bdim)
    {
        double s = 0;
        for (int j = 0; j < b; j++)
            s += C_li[out + j * b] * r[j];
        r_left[out] -= s;
    }
}

/* Pass C (right): r_right -= C_ir^T * r_i. No atomic. */
__global__ void
k_round_fwd_right_mw(const double *const *C_ir_ptrs, const double *const *r_i_ptrs, double *const *r_right_ptrs, int b)
{
    int e = blockIdx.x;
    const double *C_ir = C_ir_ptrs[e];
    if (C_ir == nullptr)
        return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    const double *r = r_i_ptrs[e];
    double *r_right = r_right_ptrs[e];
    for (int out = tid; out < b; out += bdim)
    {
        double s = 0;
        for (int j = 0; j < b; j++)
            s += C_ir[j + out * b] * r[j];
        r_right[out] -= s;
    }
}

/* Solve L L^T y = rhs in shared memory without forming an inverse.  The
 * factor is traversed in fixed eight-row panels.  Lane zero performs the tiny
 * triangular solve inside a panel while the warp updates every remaining row
 * in parallel.  This avoids both a serial full-block substitution and the
 * hundreds of dependent shuffle instructions required by a row-wise warp
 * reduction. */
__device__ __forceinline__ void warp_cholesky_solve(const double *L_row_major, int ld, double *y, int b, int lane)
{
    constexpr int panel = 8;
    for (int first = 0; first < b; first += panel)
    {
        const int last = min(first + panel, b);
        if (lane == 0)
        {
            for (int i = first; i < last; ++i)
            {
                double value = y[i];
                for (int j = first; j < i; ++j)
                    value = fma(-L_row_major[(size_t)i * ld + j], y[j], value);
                y[i] = value / L_row_major[(size_t)i * ld + i];
            }
        }
        __syncwarp();
        for (int i = last + lane; i < b; i += 32)
        {
            double value = y[i];
            for (int j = first; j < last; ++j)
                value = fma(-L_row_major[(size_t)i * ld + j], y[j], value);
            y[i] = value;
        }
        __syncwarp();
    }

    for (int last = b; last > 0;)
    {
        const int first = max(0, last - panel);
        if (lane == 0)
        {
            for (int i = last - 1; i >= first; --i)
            {
                double value = y[i];
                for (int j = i + 1; j < last; ++j)
                    value = fma(-L_row_major[(size_t)j * ld + i], y[j], value);
                y[i] = value / L_row_major[(size_t)i * ld + i];
            }
        }
        __syncwarp();
        for (int i = first - 1 - lane; i >= 0; i -= 32)
        {
            double value = y[i];
            for (int j = first; j < last; ++j)
                value = fma(-L_row_major[(size_t)j * ld + i], y[j], value);
            y[i] = value;
        }
        __syncwarp();
        last = first;
    }
}

/* One CTA owns one eliminated block and up to four RHS columns.  It loads the
 * Cholesky factor once, applies a stable POTRS to every column, then emits
 * both neighbor contributions.  Contributions are staged rather than written
 * to neighbors here: two adjacent eliminated blocks can target the same
 * survivor, and atomics would make that sum non-deterministic. */
__global__ void k_fused_small_forward_emit(const double *const *L_ptrs,
                                           const double *const *C_left_ptrs,
                                           const double *const *C_right_ptrs,
                                           const int *elim_blocks,
                                           int n_elim,
                                           double *rhs,
                                           int rhs_ld,
                                           int nrhs,
                                           double *delta_left,
                                           double *delta_right,
                                           int delta_elim_stride,
                                           int b)
{
    const int e = blockIdx.x;
    if (e >= n_elim)
        return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int matrix_ld = b + 1;
    const int matrix_elems = b * matrix_ld;
    extern __shared__ double shared[];
    double *matrix = shared;
    double *warp_y = shared + matrix_elems;

    const double *L = L_ptrs[e];
    for (int t = tid; t < b * b; t += blockDim.x)
    {
        const int row = t % b;
        const int col = t / b;
        matrix[(size_t)row * matrix_ld + col] = L[t];
    }
    __syncthreads();

    double *y = warp_y + (size_t)warp * b;
    double *r_i = rhs + (size_t)warp * rhs_ld + (size_t)elim_blocks[e] * b;
    for (int i = lane; i < b; i += 32)
        y[i] = r_i[i];
    __syncwarp();
    warp_cholesky_solve(matrix, matrix_ld, y, b, lane);
    for (int i = lane; i < b; i += 32)
        r_i[i] = y[i];

    /* No warp may overwrite the shared factor until every RHS has completed
     * both triangular substitutions. */
    __syncthreads();

    const double *C_left = C_left_ptrs[e];
    const double *C_right = C_right_ptrs[e];
    if (nrhs == 1)
    {
        /* A scalar RHS cannot amortize staging either coupling matrix.  The
         * left access is coalesced across output lanes and both matrices remain
         * hot in L2, so direct reads avoid two barriers and two shared copies. */
        if (C_left != nullptr)
        {
            double *out = delta_left + (size_t)e * b;
            for (int row = lane; row < b; row += 32)
            {
                double sum = 0.0;
                for (int j = 0; j < b; ++j)
                    sum = fma(C_left[row + (size_t)j * b], y[j], sum);
                out[row] = sum;
            }
        }
        if (C_right != nullptr)
        {
            double *out = delta_right + (size_t)e * b;
            for (int row = lane; row < b; row += 32)
            {
                double sum = 0.0;
                for (int j = 0; j < b; ++j)
                    sum = fma(C_right[j + (size_t)row * b], y[j], sum);
                out[row] = sum;
            }
        }
        return;
    }

    if (C_left != nullptr)
    {
        for (int t = tid; t < b * b; t += blockDim.x)
        {
            const int row = t % b;
            const int col = t / b;
            matrix[(size_t)row * matrix_ld + col] = C_left[t];
        }
        __syncthreads();
        double *out = delta_left + ((size_t)warp * delta_elim_stride + e) * b;
        for (int row = lane; row < b; row += 32)
        {
            double sum = 0.0;
            for (int j = 0; j < b; ++j)
                sum = fma(matrix[(size_t)row * matrix_ld + j], y[j], sum);
            out[row] = sum;
        }
        __syncthreads();
    }

    if (C_right != nullptr)
    {
        /* C_right is stored as rows in the eliminated block and columns in the
         * right survivor.  Transpose while staging so each output owns one
         * contiguous shared-memory row. */
        for (int t = tid; t < b * b; t += blockDim.x)
        {
            const int row = t % b;
            const int col = t / b;
            matrix[(size_t)col * matrix_ld + row] = C_right[t];
        }
        __syncthreads();
        double *out = delta_right + ((size_t)warp * delta_elim_stride + e) * b;
        for (int row = lane; row < b; row += 32)
        {
            double sum = 0.0;
            for (int j = 0; j < b; ++j)
                sum = fma(matrix[(size_t)row * matrix_ld + j], y[j], sum);
            out[row] = sum;
        }
    }
}

/* Apply the staged updates with one writer per survivor, in the order of the
 * k_round_fwd_left_mw / k_round_fwd_right_mw pair: every C_left,i y_i
 * contribution is subtracted before the C_i,right^T y_i contribution. */
__global__ void k_fused_small_gather(const PcrGatherTarget *targets,
                                     int n_targets,
                                     double *rhs,
                                     int rhs_ld,
                                     int nrhs,
                                     const double *delta_left,
                                     const double *delta_right,
                                     int delta_elim_stride,
                                     int b)
{
    const int target_idx = blockIdx.x;
    if (target_idx >= n_targets)
        return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const PcrGatherTarget target = targets[target_idx];
    double *dst = rhs + (size_t)warp * rhs_ld + (size_t)target.block * b;
    for (int i = lane; i < b; i += 32)
    {
        double value = dst[i];
        if (target.left_contribution >= 0)
        {
            value -= delta_left[((size_t)warp * delta_elim_stride + target.left_contribution) * b + i];
        }
        if (target.right_contribution >= 0)
        {
            value -= delta_right[((size_t)warp * delta_elim_stride + target.right_contribution) * b + i];
        }
        dst[i] = value;
    }
}

/* The final reduced block is small as well.  Keeping its vector POTRS in a
 * custom kernel removes the otherwise dominant pair of single-vector cuBLAS
 * launches in the last PCR level. */
__global__ void k_fused_small_root_solve(const double *L, double *rhs, int rhs_ld, int root_block, int nrhs, int b)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int matrix_ld = b + 1;
    const int matrix_elems = b * matrix_ld;
    extern __shared__ double shared[];
    double *matrix = shared;
    double *warp_y = shared + matrix_elems;
    for (int t = tid; t < b * b; t += blockDim.x)
    {
        const int row = t % b;
        const int col = t / b;
        matrix[(size_t)row * matrix_ld + col] = L[t];
    }
    __syncthreads();
    double *y = warp_y + (size_t)warp * b;
    double *r = rhs + (size_t)warp * rhs_ld + (size_t)root_block * b;
    for (int i = lane; i < b; i += 32)
        y[i] = r[i];
    __syncwarp();
    warp_cholesky_solve(matrix, matrix_ld, y, b, lane);
    for (int i = lane; i < b; i += 32)
        r[i] = y[i];
}

__global__ void k_round_back_fused(const double *const *Y_li_ptrs, /* nullptr if no left */
                                   const double *const *r_left_ptrs,
                                   const double *const *Y_ir_ptrs, /* nullptr if no right */
                                   const double *const *r_right_ptrs,
                                   double *const *r_i_ptrs,
                                   int b)
{
    int e = blockIdx.x;
    int tid = threadIdx.x;
    double *r_i = r_i_ptrs[e];
    const double *Y_li = Y_li_ptrs[e];
    const double *Y_ir = Y_ir_ptrs[e];
    const double *r_l = (Y_li != nullptr) ? r_left_ptrs[e] : nullptr;
    const double *r_r = (Y_ir != nullptr) ? r_right_ptrs[e] : nullptr;
    for (int out = tid; out < b; out += 32)
    {
        double delta = 0;
        if (Y_li != nullptr)
        {
            for (int j = 0; j < b; j++)
                delta += Y_li[out + j * b] * r_l[j];
        }
        if (Y_ir != nullptr)
        {
            for (int j = 0; j < b; j++)
                delta += Y_ir[out + j * b] * r_r[j];
        }
        r_i[out] -= delta;
    }
}

/* =========================== PCR core ================================== */

/* Graph capture is optional, so factor-only vendor failures must be
 * recoverable instead of terminating the process.  This variant lets the
 * graph wrapper invalidate capture and retry the same work live. */
static int batched_potrs_matrix_recoverable(
    cublasHandle_t blas, int b, int nrhs, double **d_B_ptrs, double **d_RHS_ptrs, int batch)
{
    const double one = 1.0;
    cublasStatus_t status = cublasDtrsmBatched(blas,
                                               CUBLAS_SIDE_LEFT,
                                               CUBLAS_FILL_MODE_LOWER,
                                               CUBLAS_OP_N,
                                               CUBLAS_DIAG_NON_UNIT,
                                               b,
                                               nrhs,
                                               &one,
                                               (const double **)d_B_ptrs,
                                               b,
                                               d_RHS_ptrs,
                                               b,
                                               batch);
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        if (LOG_V(1))
            fprintf(stderr, "[pcr] warning: cuBLAS TRSM (N) failed with status %d\n", (int)status);
        return 4100 + (int)status;
    }
    status = cublasDtrsmBatched(blas,
                                CUBLAS_SIDE_LEFT,
                                CUBLAS_FILL_MODE_LOWER,
                                CUBLAS_OP_T,
                                CUBLAS_DIAG_NON_UNIT,
                                b,
                                nrhs,
                                &one,
                                (const double **)d_B_ptrs,
                                b,
                                d_RHS_ptrs,
                                b,
                                batch);
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        if (LOG_V(1))
            fprintf(stderr, "[pcr] warning: cuBLAS TRSM (T) failed with status %d\n", (int)status);
        return 4100 + (int)status;
    }
    return 0;
}

static inline double *r_perm_block(gpu_pcr_t *P, int k)
{
    return P->d_r_perm + (size_t)k * P->max_b;
}

/* Allocate + upload one device pointer array from a host vector. */
static double **upload_ptrs(const std::vector<double *> &h)
{
    if (h.empty())
        return nullptr;
    double **d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(double *)));
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(double *), cudaMemcpyHostToDevice));
    return d;
}

static int *upload_ints(const std::vector<int> &h)
{
    if (h.empty())
        return nullptr;
    int *d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(int), cudaMemcpyHostToDevice));
    return d;
}

static PcrGatherTarget *upload_gather_targets(const std::vector<PcrGatherTarget> &h)
{
    if (h.empty())
        return nullptr;
    PcrGatherTarget *d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(PcrGatherTarget)));
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(PcrGatherTarget), cudaMemcpyHostToDevice));
    return d;
}

/* Synchronize once at the factor API boundary and turn the device-side
 * first-failure record into a stable return code and diagnostic. */
static int read_factor_status(gpu_pcr_t *P, const char *where)
{
    int status[3] = {0, -1, -1};
    CUDA_CHECK(cudaMemcpyAsync(status, P->d_factor_status, sizeof(status), cudaMemcpyDeviceToHost, P->stream));
    CUDA_CHECK(cudaStreamSynchronize(P->stream));
    if (status[0] == 0)
        return 0;
    P->last_error = status[0];
    fprintf(stderr,
            "[pcr] error: %s failed: potrf info %d in round %d, batch item %d\n",
            where,
            status[0],
            status[1],
            status[2]);
    return status[0] > 0 ? status[0] : 1;
}

/* Pre-compute slot mapping for cross-edges that PCR creates during forward
 * elimination. Deterministic from plan only. */
struct EdgeMap
{
    std::vector<Edge> edges; /* all (left, right, slot) tuples in alloc order */
};
static EdgeMap compute_edge_map(const std::vector<PcrRound> &rounds)
{
    EdgeMap em;
    int next_slot = 0;
    for (const auto &round : rounds)
    {
        int n_elim = (int)round.elim.size();
        for (int e = 0; e < n_elim; e++)
        {
            bool hl = round.left[e] >= 0, hr = round.right[e] >= 0;
            if (hl && hr)
            {
                em.edges.push_back({round.left[e], round.right[e], next_slot++});
            }
        }
    }
    return em;
}
static double *edge_ptr_from_map(const EdgeMap &em, double *d_C, double *d_C_extra, int max_b, int i, int j)
{
    if (j == i + 1)
        return d_C + (size_t)i * max_b * max_b;
    for (const auto &e : em.edges)
        if (e.left == i && e.right == j)
            return d_C_extra + (size_t)e.slot * max_b * max_b;
    return nullptr;
}

/* Pre-bake per-round device pointer arrays for the SOLVE_ONLY hot path.
 * Call after all gpu_pcr_create allocations are done. */
static void bake_solve_pointers(gpu_pcr_t *P)
{
    int b = P->max_b, b2 = b * b;
    EdgeMap em = compute_edge_map(P->rounds);
    auto Bp = [&](int k) { return P->d_B + (size_t)k * b2; };
    auto rp = [&](int k) { return P->d_r_perm + (size_t)k * b; };
    auto Cep = [&](int i, int j) { return edge_ptr_from_map(em, P->d_C, P->d_C_extra, b, i, j); };
    std::vector<double *> h_factor_B;
    std::vector<int> h_factor_round, h_factor_batch;
    h_factor_B.reserve((size_t)P->K);
    h_factor_round.reserve((size_t)P->K);
    h_factor_batch.reserve((size_t)P->K);

    for (size_t round_idx = 0; round_idx < P->rounds.size(); round_idx++)
    {
        auto &round = P->rounds[round_idx];
        int n_elim = (int)round.elim.size();
        round.n_elim = n_elim;
        std::vector<int> idx_LR, idx_L, idx_R;
        for (int e = 0; e < n_elim; e++)
        {
            bool hl = round.left[e] >= 0, hr = round.right[e] >= 0;
            if (hl && hr)
                idx_LR.push_back(e);
            else if (hl)
                idx_L.push_back(e);
            else if (hr)
                idx_R.push_back(e);
        }
        round.n_LR = (int)idx_LR.size();
        round.n_L = (int)idx_L.size();
        round.n_R = (int)idx_R.size();

        /* ALL elim potrs */
        std::vector<double *> h_B_all(n_elim), h_r_all(n_elim);
        for (int e = 0; e < n_elim; e++)
        {
            h_B_all[e] = Bp(round.elim[e]);
            h_r_all[e] = rp(round.elim[e]);
        }
        round.factor_info_offset = (int)h_factor_B.size();
        for (int e = 0; e < n_elim; e++)
        {
            h_factor_B.push_back(h_B_all[e]);
            h_factor_round.push_back((int)round_idx);
            h_factor_batch.push_back(e);
        }
        round.d_B_all = upload_ptrs(h_B_all);
        round.d_r_i_all = upload_ptrs(h_r_all);

        /* LR sub-batch */
        {
            int n = round.n_LR;
            std::vector<double *> hCli(n), hClr(n);
            for (int e = 0; e < n; e++)
            {
                int idx = idx_LR[e];
                hCli[e] = Cep(round.left[idx], round.elim[idx]);
                hClr[e] = Cep(round.left[idx], round.right[idx]);
            }
            round.d_C_li_LR = upload_ptrs(hCli);
            round.d_C_lr_LR_f = upload_ptrs(hClr);
            /* Persistent Y_li and Y_ir storage (replace scratch usage in factor;
             * reused in solve back-sub). */
            if (n > 0)
            {
                CUDA_CHECK(cudaMalloc(&round.d_Y_li_LR_buf, (size_t)n * b2 * sizeof(double)));
                CUDA_CHECK(cudaMalloc(&round.d_Y_ir_LR_buf, (size_t)n * b2 * sizeof(double)));
                std::vector<double *> hYir(n);
                for (int e = 0; e < n; e++)
                {
                    hYir[e] = round.d_Y_ir_LR_buf + (size_t)e * b2;
                }
                round.d_Y_ir_LR_p = upload_ptrs(hYir);
            }
        }
        /* L-only */
        {
            int n = round.n_L;
            if (n > 0)
            {
                CUDA_CHECK(cudaMalloc(&round.d_Y_li_L_buf, (size_t)n * b2 * sizeof(double)));
            }
        }
        /* R-only */
        {
            int n = round.n_R;
            if (n > 0)
            {
                CUDA_CHECK(cudaMalloc(&round.d_Y_ir_R_buf, (size_t)n * b2 * sizeof(double)));
            }
        }

        /* Unified stable factor batch.  Ordering is all left solves first
         * (transpose source), then all right solves (copy source), which lets one
         * preparation kernel and one POTRS batch cover every eliminated side. */
        {
            std::vector<double *> hYsrc, hYdst, hYB;
            std::vector<double *> hLeftC, hLeftY, hLeftB;
            std::vector<double *> hRightC, hRightY, hRightB;
            hYsrc.reserve((size_t)2 * n_elim);
            hYdst.reserve((size_t)2 * n_elim);
            hYB.reserve((size_t)2 * n_elim);

            for (int e = 0; e < (int)idx_LR.size(); ++e)
            {
                const int idx = idx_LR[e];
                double *C = Cep(round.left[idx], round.elim[idx]);
                double *Y = round.d_Y_li_LR_buf + (size_t)e * b2;
                hYsrc.push_back(C);
                hYdst.push_back(Y);
                hYB.push_back(Bp(round.elim[idx]));
                hLeftC.push_back(C);
                hLeftY.push_back(Y);
                hLeftB.push_back(Bp(round.left[idx]));
            }
            for (int e = 0; e < (int)idx_L.size(); ++e)
            {
                const int idx = idx_L[e];
                double *C = Cep(round.left[idx], round.elim[idx]);
                double *Y = round.d_Y_li_L_buf + (size_t)e * b2;
                hYsrc.push_back(C);
                hYdst.push_back(Y);
                hYB.push_back(Bp(round.elim[idx]));
                hLeftC.push_back(C);
                hLeftY.push_back(Y);
                hLeftB.push_back(Bp(round.left[idx]));
            }
            round.n_factor_left = (int)hLeftC.size();

            for (int e = 0; e < (int)idx_LR.size(); ++e)
            {
                const int idx = idx_LR[e];
                double *C = Cep(round.elim[idx], round.right[idx]);
                double *Y = round.d_Y_ir_LR_buf + (size_t)e * b2;
                hYsrc.push_back(C);
                hYdst.push_back(Y);
                hYB.push_back(Bp(round.elim[idx]));
                hRightC.push_back(C);
                hRightY.push_back(Y);
                hRightB.push_back(Bp(round.right[idx]));
            }
            for (int e = 0; e < (int)idx_R.size(); ++e)
            {
                const int idx = idx_R[e];
                double *C = Cep(round.elim[idx], round.right[idx]);
                double *Y = round.d_Y_ir_R_buf + (size_t)e * b2;
                hYsrc.push_back(C);
                hYdst.push_back(Y);
                hYB.push_back(Bp(round.elim[idx]));
                hRightC.push_back(C);
                hRightY.push_back(Y);
                hRightB.push_back(Bp(round.right[idx]));
            }
            round.n_factor_right = (int)hRightC.size();
            round.n_factor_Y = (int)hYsrc.size();

            round.d_factor_Y_src = upload_ptrs(hYsrc);
            round.d_factor_Y_dst = upload_ptrs(hYdst);
            round.d_factor_Y_B = upload_ptrs(hYB);
            round.d_factor_left_C = upload_ptrs(hLeftC);
            round.d_factor_left_Y = upload_ptrs(hLeftY);
            round.d_factor_left_B = upload_ptrs(hLeftB);
            round.d_factor_right_C = upload_ptrs(hRightC);
            round.d_factor_right_Y = upload_ptrs(hRightY);
            round.d_factor_right_B = upload_ptrs(hRightB);
        }

        /* UNIFIED per-elim arrays for fused round kernels. */
        {
            std::vector<double *> hCli(n_elim, nullptr), hCir(n_elim, nullptr);
            std::vector<double *> hrl(n_elim, nullptr), hrr(n_elim, nullptr);
            std::vector<double *> hYli(n_elim, nullptr), hYir(n_elim, nullptr);
            /* Fill from LR sub-batch */
            for (int e = 0; e < (int)idx_LR.size(); e++)
            {
                int idx = idx_LR[e];
                hCli[idx] = Cep(round.left[idx], round.elim[idx]);
                hCir[idx] = Cep(round.elim[idx], round.right[idx]);
                hrl[idx] = rp(round.left[idx]);
                hrr[idx] = rp(round.right[idx]);
                hYli[idx] = round.d_Y_li_LR_buf + (size_t)e * b2;
                hYir[idx] = round.d_Y_ir_LR_buf + (size_t)e * b2;
            }
            /* Fill from L-only sub-batch */
            for (int e = 0; e < (int)idx_L.size(); e++)
            {
                int idx = idx_L[e];
                hCli[idx] = Cep(round.left[idx], round.elim[idx]);
                hrl[idx] = rp(round.left[idx]);
                hYli[idx] = round.d_Y_li_L_buf + (size_t)e * b2;
            }
            /* Fill from R-only sub-batch */
            for (int e = 0; e < (int)idx_R.size(); e++)
            {
                int idx = idx_R[e];
                hCir[idx] = Cep(round.elim[idx], round.right[idx]);
                hrr[idx] = rp(round.right[idx]);
                hYir[idx] = round.d_Y_ir_R_buf + (size_t)e * b2;
            }
            round.d_C_li_all = upload_ptrs(hCli);
            round.d_C_ir_all = upload_ptrs(hCir);
            round.d_r_left_all = upload_ptrs(hrl);
            round.d_r_right_all = upload_ptrs(hrr);
            round.d_Y_li_all = upload_ptrs(hYli);
            round.d_Y_ir_all = upload_ptrs(hYir);
        }

        if (P->fused_small_solve && n_elim > 0)
        {
            round.d_fused_elim = upload_ints(round.elim);
            std::vector<int> left_slot((size_t)P->K, -1);
            std::vector<int> right_slot((size_t)P->K, -1);
            for (int e = 0; e < n_elim; ++e)
            {
                if (round.left[e] >= 0)
                    left_slot[round.left[e]] = e;
                if (round.right[e] >= 0)
                    right_slot[round.right[e]] = e;
            }
            std::vector<PcrGatherTarget> targets;
            targets.reserve((size_t)n_elim + 1);
            for (int block = 0; block < P->K; ++block)
            {
                if (left_slot[block] >= 0 || right_slot[block] >= 0)
                {
                    targets.push_back({block, left_slot[block], right_slot[block]});
                }
            }
            round.n_fused_gather = (int)targets.size();
            round.d_fused_gather = upload_gather_targets(targets);
        }

        /* Repeat the cached matrix views across all dense-border RHS columns.
         * This turns each PCR round into one n_elim*n_border batch launch while
         * d_smw_z1 itself remains the only numerical RHS workspace. */
        if (P->n_border > 0 && n_elim > 0)
        {
            const int nrhs = P->n_border;
            const int batch = n_elim * nrhs;
            round.mrhs_batch = batch;
            std::vector<double *> base_Cli(n_elim, nullptr);
            std::vector<double *> base_Cir(n_elim, nullptr);
            std::vector<double *> base_Yli(n_elim, nullptr);
            std::vector<double *> base_Yir(n_elim, nullptr);
            for (int e = 0; e < (int)idx_LR.size(); e++)
            {
                const int idx = idx_LR[e];
                base_Cli[idx] = Cep(round.left[idx], round.elim[idx]);
                base_Cir[idx] = Cep(round.elim[idx], round.right[idx]);
                base_Yli[idx] = round.d_Y_li_LR_buf + (size_t)e * b2;
                base_Yir[idx] = round.d_Y_ir_LR_buf + (size_t)e * b2;
            }
            for (int e = 0; e < (int)idx_L.size(); e++)
            {
                const int idx = idx_L[e];
                base_Cli[idx] = Cep(round.left[idx], round.elim[idx]);
                base_Yli[idx] = round.d_Y_li_L_buf + (size_t)e * b2;
            }
            for (int e = 0; e < (int)idx_R.size(); e++)
            {
                const int idx = idx_R[e];
                base_Cir[idx] = Cep(round.elim[idx], round.right[idx]);
                base_Yir[idx] = round.d_Y_ir_R_buf + (size_t)e * b2;
            }

            std::vector<double *> hB(batch), hCli(batch), hCir(batch);
            std::vector<double *> hYli(batch), hYir(batch);
            std::vector<double *> hri(batch), hrl(batch), hrr(batch);
            for (int col = 0; col < nrhs; col++)
            {
                double *rhs_col = P->d_smw_z1 + (size_t)col * P->padded_nb;
                for (int e = 0; e < n_elim; e++)
                {
                    const int slot = col * n_elim + e;
                    hB[slot] = Bp(round.elim[e]);
                    hCli[slot] = base_Cli[e];
                    hCir[slot] = base_Cir[e];
                    hYli[slot] = base_Yli[e];
                    hYir[slot] = base_Yir[e];
                    hri[slot] = rhs_col + (size_t)round.elim[e] * b;
                    hrl[slot] = round.left[e] >= 0 ? rhs_col + (size_t)round.left[e] * b : nullptr;
                    hrr[slot] = round.right[e] >= 0 ? rhs_col + (size_t)round.right[e] * b : nullptr;
                }
            }
            round.d_mrhs_B = upload_ptrs(hB);
            round.d_mrhs_C_li = upload_ptrs(hCli);
            round.d_mrhs_C_ir = upload_ptrs(hCir);
            round.d_mrhs_Y_li = upload_ptrs(hYli);
            round.d_mrhs_Y_ir = upload_ptrs(hYir);
            round.d_mrhs_r_i = upload_ptrs(hri);
            round.d_mrhs_r_left = upload_ptrs(hrl);
            round.d_mrhs_r_right = upload_ptrs(hrr);
        }

        /* Two Newton RHS use the same flattened view as dense-border
         * preparation, but their columns have rhs_size (rather than padded_nb)
         * leading dimension so each column also carries its own border entries. */
        if (n_elim > 0)
        {
            constexpr int nrhs = 2;
            const int batch = n_elim * nrhs;
            round.pair_batch = batch;
            std::vector<double *> base_Cli(n_elim, nullptr);
            std::vector<double *> base_Cir(n_elim, nullptr);
            std::vector<double *> base_Yli(n_elim, nullptr);
            std::vector<double *> base_Yir(n_elim, nullptr);
            for (int e = 0; e < (int)idx_LR.size(); e++)
            {
                const int idx = idx_LR[e];
                base_Cli[idx] = Cep(round.left[idx], round.elim[idx]);
                base_Cir[idx] = Cep(round.elim[idx], round.right[idx]);
                base_Yli[idx] = round.d_Y_li_LR_buf + (size_t)e * b2;
                base_Yir[idx] = round.d_Y_ir_LR_buf + (size_t)e * b2;
            }
            for (int e = 0; e < (int)idx_L.size(); e++)
            {
                const int idx = idx_L[e];
                base_Cli[idx] = Cep(round.left[idx], round.elim[idx]);
                base_Yli[idx] = round.d_Y_li_L_buf + (size_t)e * b2;
            }
            for (int e = 0; e < (int)idx_R.size(); e++)
            {
                const int idx = idx_R[e];
                base_Cir[idx] = Cep(round.elim[idx], round.right[idx]);
                base_Yir[idx] = round.d_Y_ir_R_buf + (size_t)e * b2;
            }

            std::vector<double *> hB(batch), hCli(batch), hCir(batch);
            std::vector<double *> hYli(batch), hYir(batch);
            std::vector<double *> hri(batch), hrl(batch), hrr(batch);
            for (int col = 0; col < nrhs; ++col)
            {
                double *rhs_col = P->d_r_pair + (size_t)col * P->rhs_size;
                for (int e = 0; e < n_elim; ++e)
                {
                    const int slot = col * n_elim + e;
                    hB[slot] = Bp(round.elim[e]);
                    hCli[slot] = base_Cli[e];
                    hCir[slot] = base_Cir[e];
                    hYli[slot] = base_Yli[e];
                    hYir[slot] = base_Yir[e];
                    hri[slot] = rhs_col + (size_t)round.elim[e] * b;
                    hrl[slot] = round.left[e] >= 0 ? rhs_col + (size_t)round.left[e] * b : nullptr;
                    hrr[slot] = round.right[e] >= 0 ? rhs_col + (size_t)round.right[e] * b : nullptr;
                }
            }
            round.d_pair_B = upload_ptrs(hB);
            round.d_pair_C_li = upload_ptrs(hCli);
            round.d_pair_C_ir = upload_ptrs(hCir);
            round.d_pair_Y_li = upload_ptrs(hYli);
            round.d_pair_Y_ir = upload_ptrs(hYir);
            round.d_pair_r_i = upload_ptrs(hri);
            round.d_pair_r_left = upload_ptrs(hrl);
            round.d_pair_r_right = upload_ptrs(hrr);
        }
    }

    if (P->n_border > 0)
    {
        std::vector<double *> h_root_B((size_t)P->n_border);
        std::vector<double *> h_root_r((size_t)P->n_border);
        for (int col = 0; col < P->n_border; ++col)
        {
            h_root_B[col] = Bp(P->root_idx);
            h_root_r[col] = P->d_smw_z1 + (size_t)col * P->padded_nb + (size_t)P->root_idx * b;
        }
        P->d_mrhs_root_B = upload_ptrs(h_root_B);
        P->d_mrhs_root_r = upload_ptrs(h_root_r);
    }

    {
        std::vector<double *> h_root_B(2, Bp(P->root_idx));
        std::vector<double *> h_root_r(2);
        for (int col = 0; col < 2; ++col)
        {
            h_root_r[col] = P->d_r_pair + (size_t)col * P->rhs_size + (size_t)P->root_idx * b;
        }
        P->d_pair_root_B = upload_ptrs(h_root_B);
        P->d_pair_root_r = upload_ptrs(h_root_r);
    }

    /* Flatten all per-round factors plus the root. Each cuSOLVER call writes a
     * non-overlapping info slice; one end-of-factor kernel then validates every
     * devInfo and diagonal in deterministic plan order. */
    P->root_info_offset = (int)h_factor_B.size();
    h_factor_B.push_back(Bp(P->root_idx));
    h_factor_round.push_back((int)P->rounds.size());
    h_factor_batch.push_back(0);
    P->factor_item_count = (int)h_factor_B.size();
    P->d_factor_B_all = upload_ptrs(h_factor_B);
    CUDA_CHECK(cudaMalloc(&P->d_factor_info, (size_t)P->factor_item_count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&P->d_factor_round_all, (size_t)P->factor_item_count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&P->d_factor_batch_all, (size_t)P->factor_item_count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&P->d_factor_first_failure, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(P->d_factor_round_all,
                          h_factor_round.data(),
                          (size_t)P->factor_item_count * sizeof(int),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(P->d_factor_batch_all,
                          h_factor_batch.data(),
                          (size_t)P->factor_item_count * sizeof(int),
                          cudaMemcpyHostToDevice));
}

/* =========================== API ======================================= */

gpu_pcr_t *
gpu_pcr_create(int n, int Hnnz, int *d_Hp, int *d_Hi, double *d_Hx, int n_cliques, const int *h_constraint_to_clique)
{
    gpu_pcr_t *P = new gpu_pcr_t();
    P->m = n;
    P->K = n_cliques;
    P->n = n;
    P->Hnnz = Hnnz;
    P->d_Hp = d_Hp;
    P->d_Hi = d_Hi;
    P->d_Hx = d_Hx;
    P->active = 0;

    /* Every PCR stage must own at least one Schur variable.  Besides rejecting
     * layouts that would contain a singular zero-sized diagonal block, this is
     * an important host-memory safety gate: metadata is untrusted and no
     * allocation below may scale with an arbitrary n_cliques > m value. */
    if (n <= 0 || Hnnz <= 0 || n_cliques <= 0 || n_cliques > n || n == INT_MAX || n_cliques == INT_MAX || !d_Hp ||
        !d_Hi || !d_Hx || !h_constraint_to_clique)
    {
        P->disable_reason = PCR_DISABLE_INVALID_LAYOUT;
        if (LOG_V(1))
            fprintf(stderr, "[pcr] warning: PCR disabled: invalid inputs (m=%d Hnnz=%d K=%d)\n", n, Hnnz, n_cliques);
        return P;
    }

    const std::vector<int> clique(h_constraint_to_clique, h_constraint_to_clique + n);
    for (int i = 0; i < n; i++)
    {
        if (clique[i] < -1 || clique[i] >= n_cliques)
        {
            P->disable_reason = PCR_DISABLE_INVALID_LAYOUT;
            if (LOG_V(1))
                fprintf(stderr,
                        "[pcr] warning: PCR disabled: constraint_to_clique[%d]=%d is outside [-1,%d)\n",
                        i,
                        clique[i],
                        n_cliques);
            return P;
        }
    }
    for (int i = 0; i < n; i++)
    {
        if (clique[i] < 0)
            P->border_idx.push_back(i);
    }
    P->n_border = (int)P->border_idx.size();
    P->n_nb = n - P->n_border;

    P->block_size.assign(n_cliques, 0);
    for (int i = 0; i < n; i++)
        if (clique[i] >= 0)
            P->block_size[clique[i]]++;
    for (int k = 0; k < n_cliques; k++)
    {
        if (P->block_size[k] == 0)
        {
            P->disable_reason = PCR_DISABLE_INVALID_LAYOUT;
            if (LOG_V(1))
                fprintf(stderr, "[pcr] warning: PCR disabled: clique %d owns no Schur variables\n", k);
            return P;
        }
    }
    P->block_offset.assign(n_cliques + 1, 0);
    for (int k = 0; k < n_cliques; k++)
        P->block_offset[k + 1] = P->block_offset[k] + P->block_size[k];
    P->max_b = 0;
    for (int s : P->block_size)
        if (s > P->max_b)
            P->max_b = s;
    size_t padded_nb_sz = (size_t)n_cliques * (size_t)P->max_b;
    if (P->max_b <= 0 || padded_nb_sz > (size_t)INT_MAX || padded_nb_sz + (size_t)P->n_border > (size_t)INT_MAX)
    {
        P->disable_reason = PCR_DISABLE_INVALID_LAYOUT;
        if (LOG_V(1))
            fprintf(stderr,
                    "[pcr] warning: PCR disabled: invalid padded layout (K=%d max_b=%d border=%d)\n",
                    n_cliques,
                    P->max_b,
                    P->n_border);
        return P;
    }
    P->padded_nb = (int)padded_nb_sz;
    P->rhs_size = P->padded_nb + P->n_border;

    P->perm.assign(n, -1);
    P->iperm.assign(n, -1);
    std::vector<int> fill(n_cliques, 0);
    for (int k = 0; k < n_cliques; k++)
        fill[k] = P->block_offset[k];
    for (int i = 0; i < n; i++)
    {
        if (clique[i] >= 0)
        {
            int slot = fill[clique[i]]++;
            P->perm[i] = slot;
            P->iperm[slot] = i;
        }
    }
    for (int b = 0; b < P->n_border; b++)
    {
        int orig = P->border_idx[b];
        int slot = P->n_nb + b;
        P->perm[orig] = slot;
        P->iperm[slot] = orig;
    }
    P->block_of_host.assign(n, -1);
    for (int k = 0; k < n_cliques; k++)
        for (int i = P->block_offset[k]; i < P->block_offset[k + 1]; i++)
            P->block_of_host[i] = k;

    /* PCR vectors use a genuinely padded layout.  Keep P->perm compact for
     * sparse-H extraction, and maintain a separate original->padded mapping for
     * RHS pack/unpack. */
    P->rhs_perm.assign(n, -1);
    for (int i = 0; i < n; i++)
    {
        int compact = P->perm[i];
        if (clique[i] >= 0)
        {
            int k = clique[i];
            int local = compact - P->block_offset[k];
            P->rhs_perm[i] = k * P->max_b + local;
        }
        else
        {
            int border = compact - P->n_nb;
            P->rhs_perm[i] = P->padded_nb + border;
        }
    }
    P->rhs_perm_is_identity = (P->rhs_size == n) ? 1 : 0;
    if (P->rhs_perm_is_identity)
    {
        for (int i = 0; i < n; i++)
        {
            if (P->rhs_perm[i] != i)
            {
                P->rhs_perm_is_identity = 0;
                break;
            }
        }
    }

    P->rounds = build_pcr_plan(n_cliques);
    P->max_n_elim = 0;
    for (auto &r : P->rounds)
        if ((int)r.elim.size() > P->max_n_elim)
            P->max_n_elim = (int)r.elim.size();
    /* Each LR elimination creates one reduced coupling.  There are at most
     * K-1 eliminations in total, so K slots are an overflow-free upper bound. */
    P->extra_cap = std::max(1, n_cliques);

    /* Build rowidx[Hnnz] on host (CPU copy of Hp first). */
    std::vector<int> h_Hp(n + 1);
    CUDA_CHECK(cudaMemcpy(h_Hp.data(), d_Hp, (size_t)(n + 1) * sizeof(int), cudaMemcpyDeviceToHost));
    bool csr_valid = (h_Hp[0] == 0 && h_Hp[n] == Hnnz);
    for (int r = 0; r < n && csr_valid; r++)
    {
        if (h_Hp[r] < 0 || h_Hp[r] > h_Hp[r + 1] || h_Hp[r + 1] > Hnnz)
            csr_valid = false;
    }
    if (!csr_valid)
    {
        P->disable_reason = PCR_DISABLE_INVALID_LAYOUT;
        if (LOG_V(1))
            fprintf(stderr,
                    "[pcr] warning: PCR disabled: invalid H CSR row pointers (Hp[0]=%d Hp[m]=%d Hnnz=%d)\n",
                    h_Hp[0],
                    h_Hp[n],
                    Hnnz);
        return P;
    }
    P->rowidx_host.resize(Hnnz);
    for (int r = 0; r < n; r++)
        for (int p = h_Hp[r]; p < h_Hp[r + 1]; p++)
            P->rowidx_host[p] = r;

    /* Exact structural safety gate.  k_extract only has storage for diagonal
     * and adjacent block couplings; accepting any farther pattern entry would
     * silently change the linear system. */
    std::vector<int> h_Hi(Hnnz);
    if (Hnnz > 0)
    {
        CUDA_CHECK(cudaMemcpy(h_Hi.data(), d_Hi, (size_t)Hnnz * sizeof(int), cudaMemcpyDeviceToHost));
    }
    int bad_idx = -1, bad_row = -1, bad_col = -1, bad_br = -1, bad_bc = -1;
    for (int p = 0; p < Hnnz; p++)
    {
        int r = P->rowidx_host[p], c = h_Hi[p];
        if (c < 0 || c >= n)
        {
            bad_idx = p;
            bad_row = r;
            bad_col = c;
            break;
        }
        int pr = P->perm[r], pc = P->perm[c];
        if (pr < 0 || pr >= n || pc < 0 || pc >= n)
        {
            bad_idx = p;
            bad_row = r;
            bad_col = c;
            break;
        }
        int br = P->block_of_host[pr], bc = P->block_of_host[pc];
        if (br >= 0 && bc >= 0 && std::abs(br - bc) > 1)
        {
            bad_idx = p;
            bad_row = r;
            bad_col = c;
            bad_br = br;
            bad_bc = bc;
            break;
        }
    }
    if (bad_idx >= 0)
    {
        P->disable_reason = (bad_br >= 0 && bad_bc >= 0) ? PCR_DISABLE_LONG_RANGE : PCR_DISABLE_INVALID_LAYOUT;
        if (LOG_V(1))
            fprintf(
                stderr,
                "[pcr] warning: PCR disabled: H entry %d at (%d,%d) maps to non-adjacent or invalid blocks (%d,%d)\n",
                bad_idx,
                bad_row,
                bad_col,
                bad_br,
                bad_bc);
        return P;
    }

    if (P->n_border > CHAINSDP_GPU_PCR_MAX_DENSE_BORDER)
    {
        P->disable_reason = PCR_DISABLE_TOO_MANY_BORDERS;
        if (LOG_V(1))
            fprintf(stderr,
                    "[pcr] warning: PCR disabled: %d border constraints (limit %d)\n",
                    P->n_border,
                    CHAINSDP_GPU_PCR_MAX_DENSE_BORDER);
        return P;
    }
    if (n_cliques > INT_MAX / 2 || (P->n_border > 0 && n_cliques > INT_MAX / P->n_border))
    {
        P->disable_reason = PCR_DISABLE_MEMORY;
        if (LOG_V(1))
            fprintf(stderr,
                    "[pcr] warning: PCR disabled: the repeated right-hand-side pointer batch overflows int (K=%d "
                    "border=%d)\n",
                    n_cliques,
                    P->n_border);
        return P;
    }
    if (P->max_b > CHAINSDP_GPU_PCR_MAX_BLOCK)
    {
        P->disable_reason = PCR_DISABLE_BLOCK_TOO_LARGE;
        if (LOG_V(1))
            fprintf(stderr,
                    "[pcr] warning: PCR disabled: max_b=%d exceeds the block limit %d\n",
                    P->max_b,
                    CHAINSDP_GPU_PCR_MAX_BLOCK);
        return P;
    }
    P->fused_small_solve = P->max_b <= CHAINSDP_GPU_PCR_FUSED_MAX_BLOCK ? 1 : 0;
    /* Complete upper-bound budget for the dense structured state:
     * B/C/C_extra (4K) and per-round Y (<=2K), all in b-by-b doubles, with a
     * 2K margin for allocator/plan overhead. */
    const size_t sk = (size_t)n_cliques;
    const size_t sb = (size_t)P->max_b;
    const size_t max_sz = std::numeric_limits<size_t>::max();
    bool mem_overflow = (sb != 0 && sb > max_sz / sb);
    size_t b2 = mem_overflow ? 0 : sb * sb;
    if (!mem_overflow && sk != 0 && b2 > max_sz / sk)
        mem_overflow = true;
    size_t kb2 = mem_overflow ? 0 : sk * b2;
    if (!mem_overflow && kb2 > max_sz / (8 * sizeof(double)))
        mem_overflow = true;
    size_t dense_bytes = mem_overflow ? max_sz : 8 * kb2 * sizeof(double);
    const size_t border_dim = (size_t)std::max(1, P->n_border);
    const size_t workspace_dim = (size_t)std::max(P->max_b, std::max(1, P->n_border));
    /* Persistent border state is Q and Z (2*padded_nb*p), D and its Schur
     * factor S (2*p*p), one scalar and two-column padded RHS arenas, plus a
     * conservative dense potrf workspace estimate. p is capped at 128 above,
     * and padded_nb/rhs_size are already bounded by INT_MAX. */
    size_t vector_bytes = ((size_t)3 * (size_t)P->rhs_size + (size_t)2 * (size_t)P->padded_nb * border_dim +
                           (size_t)2 * border_dim * border_dim + workspace_dim * workspace_dim) *
        sizeof(double);
    auto add_vector_bytes = [&](size_t amount)
    {
        if (amount > max_sz - vector_bytes)
        {
            mem_overflow = true;
            vector_bytes = max_sz;
        }
        else
        {
            vector_bytes += amount;
        }
    };
    /* Owned extraction/permutation metadata: one row index per H nonzero,
     * three m-sized maps, and the K+1 block offsets. */
    size_t metadata_int_count = (size_t)Hnnz + (size_t)3 * (size_t)n + sk + 1;
    if (metadata_int_count > max_sz / sizeof(int))
    {
        mem_overflow = true;
        vector_bytes = max_sz;
    }
    else
    {
        add_vector_bytes(metadata_int_count * sizeof(int));
    }
    /* Live and baked factor and scalar-solve views use fewer than 48 pointer
     * slots per chain block; budget 64 for margin. */
    const size_t ordinary_ptr_bytes = (size_t)64 * sk * sizeof(double *);
    add_vector_bytes(ordinary_ptr_bytes);
    /* Repeated root B/RHS views exist even when K=1 (there are then no
     * eliminated-block multi-RHS views to cover them). */
    add_vector_bytes((size_t)2 * (size_t)P->n_border * sizeof(double *));
    /* Eight flattened views for each of the two Newton columns, plus two B and
     * two RHS pointers for the root batch. */
    add_vector_bytes(((size_t)16 * (size_t)std::max(0, n_cliques - 1) + 4) * sizeof(double *));
    /* Eight pointer views per eliminated block and border RHS. Across all PCR
     * rounds exactly K-1 blocks are eliminated. */
    if (P->n_border > 0)
    {
        const size_t mrhs_ptr_bytes =
            (size_t)8 * (size_t)std::max(0, n_cliques - 1) * (size_t)P->n_border * sizeof(double *);
        add_vector_bytes(mrhs_ptr_bytes);
    }
    if (P->fused_small_solve)
    {
        const size_t fused_arr = (size_t)std::max(1, P->max_n_elim);
        /* Two contribution arenas, each holding four RHS columns. */
        if (sb != 0 && fused_arr > max_sz / ((size_t)2 * CHAINSDP_GPU_PCR_FUSED_MAX_RHS * sb * sizeof(double)))
        {
            mem_overflow = true;
            vector_bytes = max_sz;
        }
        else
        {
            add_vector_bytes((size_t)2 * CHAINSDP_GPU_PCR_FUSED_MAX_RHS * fused_arr * sb * sizeof(double));
        }
        /* One elim index per eliminated block and at most two survivor targets
         * per block, each target carrying three ints. */
        if (sk > max_sz / ((size_t)7 * sizeof(int)))
        {
            mem_overflow = true;
            vector_bytes = max_sz;
        }
        else
        {
            add_vector_bytes((size_t)7 * sk * sizeof(int));
        }
    }
    if (dense_bytes != max_sz && vector_bytes <= max_sz - dense_bytes)
        dense_bytes += vector_bytes;
    else
        dense_bytes = max_sz;

    size_t free_bytes = 0, total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const size_t budget_bytes = (size_t)((double)free_bytes * CHAINSDP_GPU_PCR_MEMORY_FRACTION);
    if (mem_overflow || dense_bytes > budget_bytes)
    {
        P->disable_reason = PCR_DISABLE_MEMORY;
        if (LOG_V(1))
            fprintf(stderr,
                    "[pcr] warning: PCR disabled: dense state needs %.2f GiB, budget %.2f GiB (free %.2f GiB)\n",
                    (double)dense_bytes / (1024.0 * 1024.0 * 1024.0),
                    (double)budget_bytes / (1024.0 * 1024.0 * 1024.0),
                    (double)free_bytes / (1024.0 * 1024.0 * 1024.0));
        return P;
    }

    /* Allocate device buffers + upload metadata. */
    CUDA_CHECK(cudaMalloc(&P->d_Hrowidx, (size_t)Hnnz * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(P->d_Hrowidx, P->rowidx_host.data(), (size_t)Hnnz * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&P->d_perm, (size_t)n * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(P->d_perm, P->perm.data(), (size_t)n * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&P->d_rhs_perm, (size_t)n * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(P->d_rhs_perm, P->rhs_perm.data(), (size_t)n * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&P->d_block_of, (size_t)n * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(P->d_block_of, P->block_of_host.data(), (size_t)n * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&P->d_block_offset, (size_t)(n_cliques + 1) * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(
        P->d_block_offset, P->block_offset.data(), (size_t)(n_cliques + 1) * sizeof(int), cudaMemcpyHostToDevice));

    int b = P->max_b;
    CUDA_CHECK(cudaMalloc(&P->d_B, (size_t)n_cliques * b * b * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&P->d_C, (size_t)(n_cliques)*b * b * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&P->d_C_extra, (size_t)P->extra_cap * b * b * sizeof(double)));
    P->factor_cached = 0;
    CUDA_CHECK(cudaMalloc(&P->d_Q, (size_t)P->padded_nb * std::max(1, P->n_border) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&P->d_D, (size_t)std::max(1, P->n_border) * std::max(1, P->n_border) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&P->d_smw_z1, (size_t)P->padded_nb * std::max(1, P->n_border) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&P->d_smw_S, (size_t)std::max(1, P->n_border) * std::max(1, P->n_border) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&P->d_r_perm, (size_t)P->rhs_size * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&P->d_r_pair, (size_t)2 * P->rhs_size * sizeof(double)));
    int arr = std::max(1, P->max_n_elim);
    if (P->fused_small_solve)
    {
        CUDA_CHECK(
            cudaMalloc(&P->d_fused_delta_left, (size_t)CHAINSDP_GPU_PCR_FUSED_MAX_RHS * arr * b * sizeof(double)));
        CUDA_CHECK(
            cudaMalloc(&P->d_fused_delta_right, (size_t)CHAINSDP_GPU_PCR_FUSED_MAX_RHS * arr * b * sizeof(double)));
    }
    CUDA_CHECK(cudaMalloc(&P->d_info_single, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&P->d_factor_status, 3 * sizeof(int)));
    CUBLAS_CHECK(create_handle(&P->blas));
    CUSOLVER_CHECK(create_handle(&P->solver));
    /* PCR runs on the IPM stream, so it is ordered after the driver's writes
     * (assembly, diagonal shift) and before its reads without cross-stream
     * events, and graph capture cannot deadlock on another stream. */
    P->stream = g_gpu.stream;
    CUBLAS_CHECK(cublasSetStream(P->blas, P->stream));
    CUSOLVER_CHECK(cusolverDnSetStream(P->solver, P->stream));
    int block_lwork = 0, border_lwork = 0;
    CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(P->solver, CUBLAS_FILL_MODE_LOWER, b, P->d_B, b, &block_lwork));
    if (P->n_border > 0)
    {
        CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(
            P->solver, CUBLAS_FILL_MODE_LOWER, P->n_border, P->d_smw_S, P->n_border, &border_lwork));
    }
    P->lwork = std::max(block_lwork, border_lwork);
    CUDA_CHECK(cudaMalloc(&P->d_work, P->lwork * sizeof(double)));

    P->active = 1;
    P->solve_graph_state = 0;
    P->pair_graph_state = 0;
    P->factor_graph_state = 0;
    /* Find root: clique not eliminated in any round. */
    {
        std::vector<char> alive_init(n_cliques, 1);
        for (auto &rd : P->rounds)
            for (int idx : rd.elim)
                alive_init[idx] = 0;
        for (int i = 0; i < n_cliques; i++)
            if (alive_init[i])
            {
                P->root_idx = i;
                break;
            }
    }
    if (P->root_idx < 0)
    {
        P->active = 0;
        P->disable_reason = PCR_DISABLE_INVALID_LAYOUT;
        if (LOG_V(1))
            fprintf(stderr, "[pcr] warning: PCR disabled: the reduction plan has no root\n");
        return P;
    }
    /* CUDA 12+ captures the pre-warmed cuBLAS batched triangular solves used
     * by the stable hot path.  The remaining custom kernels have fixed launch
     * shapes and no dynamic allocation. */
    P->graph_disabled = 0;
    bake_solve_pointers(P);
    if (LOG_V(3))
        fprintf(stderr,
                "[pcr] m=%d K=%d borders=%d max_b=%d padded-rhs=%d rounds=%d active=%d vector-solve=%s\n",
                n,
                n_cliques,
                P->n_border,
                P->max_b,
                P->rhs_size,
                (int)P->rounds.size(),
                P->active,
                P->fused_small_solve ? "fused" : "cublas");
    return P;
}

/* Fast FACTOR_ONLY using pre-baked per-round pointer arrays. */
static int pcr_factor_baked(gpu_pcr_t *P)
{
#define PCR_FACTOR_CUBLAS(stmt)                                                                                        \
    do                                                                                                                 \
    {                                                                                                                  \
        cublasStatus_t status_ = (stmt);                                                                               \
        if (status_ != CUBLAS_STATUS_SUCCESS)                                                                          \
        {                                                                                                              \
            if (LOG_V(1))                                                                                              \
                fprintf(stderr, "[pcr] warning: %s failed with cuBLAS status %d\n", #stmt, (int)status_);              \
            return 4100 + (int)status_;                                                                                \
        }                                                                                                              \
    } while (0)
#define PCR_FACTOR_CUSOLVER(stmt)                                                                                      \
    do                                                                                                                 \
    {                                                                                                                  \
        cusolverStatus_t status_ = (stmt);                                                                             \
        if (status_ != CUSOLVER_STATUS_SUCCESS)                                                                        \
        {                                                                                                              \
            if (LOG_V(1))                                                                                              \
                fprintf(stderr, "[pcr] warning: %s failed with cuSOLVER status %d\n", #stmt, (int)status_);            \
            return 4200 + (int)status_;                                                                                \
        }                                                                                                              \
    } while (0)
    int b = P->max_b, b2 = b * b;
    cublasFillMode_t LOWER = CUBLAS_FILL_MODE_LOWER;
    const double one = 1.0, mone = -1.0, zero = 0.0;

    for (size_t round_idx = 0; round_idx < P->rounds.size(); round_idx++)
    {
        auto &round = P->rounds[round_idx];
        if (round.n_elim == 0)
            continue;
        /* potrf on all elim B blocks */
        PCR_FACTOR_CUSOLVER(cusolverDnDpotrfBatched(
            P->solver, LOWER, b, round.d_B_all, b, P->d_factor_info + round.factor_info_offset, round.n_elim));
        /* Write all B^{-1}C matrix solves into persistent Y storage in one batch.
         * Applying the Cholesky factors directly is essential for late-IPM
         * backward accuracy; combining independent sides changes only submission
         * granularity, not the arithmetic dependency order. */
        if (round.n_factor_Y > 0)
        {
            k_batch_prepare_factor_y<<<round.n_factor_Y, std::min(1024, b * b), 0, P->stream>>>(
                (const double *const *)round.d_factor_Y_src, round.d_factor_Y_dst, b, round.n_factor_left);
            int solve_rc = batched_potrs_matrix_recoverable(
                P->blas, b, b, round.d_factor_Y_B, round.d_factor_Y_dst, round.n_factor_Y);
            if (solve_rc != 0)
                return solve_rc;
        }
        if (round.n_factor_left > 0)
        {
            PCR_FACTOR_CUBLAS(cublasDgemmBatched(P->blas,
                                                 CUBLAS_OP_N,
                                                 CUBLAS_OP_N,
                                                 b,
                                                 b,
                                                 b,
                                                 &mone,
                                                 (const double **)round.d_factor_left_C,
                                                 b,
                                                 (const double **)round.d_factor_left_Y,
                                                 b,
                                                 &one,
                                                 round.d_factor_left_B,
                                                 b,
                                                 round.n_factor_left));
        }
        if (round.n_factor_right > 0)
        {
            PCR_FACTOR_CUBLAS(cublasDgemmBatched(P->blas,
                                                 CUBLAS_OP_T,
                                                 CUBLAS_OP_N,
                                                 b,
                                                 b,
                                                 b,
                                                 &mone,
                                                 (const double **)round.d_factor_right_C,
                                                 b,
                                                 (const double **)round.d_factor_right_Y,
                                                 b,
                                                 &one,
                                                 round.d_factor_right_B,
                                                 b,
                                                 round.n_factor_right));
        }
        if (round.n_LR > 0)
        {
            /* Cross-edge update has a distinct destination and remains one batch. */
            PCR_FACTOR_CUBLAS(cublasDgemmBatched(P->blas,
                                                 CUBLAS_OP_N,
                                                 CUBLAS_OP_N,
                                                 b,
                                                 b,
                                                 b,
                                                 &mone,
                                                 (const double **)round.d_C_li_LR,
                                                 b,
                                                 (const double **)round.d_Y_ir_LR_p,
                                                 b,
                                                 &zero,
                                                 round.d_C_lr_LR_f,
                                                 b,
                                                 round.n_LR));
        }
    }

    /* Root potrf */
    const int root = P->root_idx;
    if (root < 0)
        return 1;
    PCR_FACTOR_CUSOLVER(cusolverDnDpotrf(P->solver,
                                         LOWER,
                                         b,
                                         P->d_B + (size_t)root * b2,
                                         b,
                                         P->d_work,
                                         P->lwork,
                                         P->d_factor_info + P->root_info_offset));
    CUDA_CHECK(cudaMemsetAsync(P->d_factor_first_failure, 0x7f, sizeof(int), P->stream));
    k_find_baked_factor_failure<<<ceil_div_positive(P->factor_item_count, 128), 128, 0, P->stream>>>(
        P->d_factor_info, (const double *const *)P->d_factor_B_all, P->factor_item_count, b, P->d_factor_first_failure);
    k_finalize_baked_factor_failure<<<1, 1, 0, P->stream>>>(P->d_factor_info,
                                                            P->d_factor_round_all,
                                                            P->d_factor_batch_all,
                                                            P->factor_item_count,
                                                            P->d_factor_first_failure,
                                                            P->d_factor_status);
#undef PCR_FACTOR_CUSOLVER
#undef PCR_FACTOR_CUBLAS
    return 0;
}

/* Submit the stable two-kernel forward schedule for one to four regularly
 * strided RHS columns, followed by the custom root POTRS.  Numerical scratch
 * is shared by scalar, pair, and dense-border preparation; all use the same
 * stream and therefore never overlap. */
static int pcr_fused_small_forward_root(gpu_pcr_t *P, double *rhs, int rhs_ld, int nrhs)
{
    if (!P->fused_small_solve)
        return 1;
    auto disable_fused = [&]()
    {
        P->fused_small_solve = 0;
        P->graph_disabled = 1;
    };
    if (P->max_b > CHAINSDP_GPU_PCR_FUSED_MAX_BLOCK || nrhs <= 0 || nrhs > CHAINSDP_GPU_PCR_FUSED_MAX_RHS || !rhs ||
        !P->d_fused_delta_left || !P->d_fused_delta_right)
    {
        disable_fused();
        return 1;
    }

    const int b = P->max_b;
    const int threads = 32 * nrhs;
    const size_t shmem = ((size_t)b * (b + 1) + (size_t)nrhs * b) * sizeof(double);
    for (auto &round : P->rounds)
    {
        if (round.n_elim == 0)
            continue;
        if (!round.d_B_all || !round.d_C_li_all || !round.d_C_ir_all || !round.d_fused_elim ||
            round.n_fused_gather <= 0 || !round.d_fused_gather)
        {
            if (LOG_V(1))
                fprintf(stderr, "[pcr] warning: incomplete fused small-block plan; using cuBLAS\n");
            disable_fused();
            return 1;
        }
        k_fused_small_forward_emit<<<round.n_elim, threads, shmem, P->stream>>>((const double *const *)round.d_B_all,
                                                                                (const double *const *)round.d_C_li_all,
                                                                                (const double *const *)round.d_C_ir_all,
                                                                                round.d_fused_elim,
                                                                                round.n_elim,
                                                                                rhs,
                                                                                rhs_ld,
                                                                                nrhs,
                                                                                P->d_fused_delta_left,
                                                                                P->d_fused_delta_right,
                                                                                P->max_n_elim,
                                                                                b);
        cudaError_t launch_err = cudaGetLastError();
        if (launch_err != cudaSuccess)
        {
            if (LOG_V(1))
                fprintf(stderr,
                        "[pcr] warning: fused forward launch failed (%s); using cuBLAS\n",
                        cudaGetErrorString(launch_err));
            disable_fused();
            return 4300 + (int)launch_err;
        }
        k_fused_small_gather<<<round.n_fused_gather, threads, 0, P->stream>>>(round.d_fused_gather,
                                                                              round.n_fused_gather,
                                                                              rhs,
                                                                              rhs_ld,
                                                                              nrhs,
                                                                              P->d_fused_delta_left,
                                                                              P->d_fused_delta_right,
                                                                              P->max_n_elim,
                                                                              b);
        launch_err = cudaGetLastError();
        if (launch_err != cudaSuccess)
        {
            if (LOG_V(1))
                fprintf(stderr,
                        "[pcr] warning: fused gather launch failed (%s); using cuBLAS\n",
                        cudaGetErrorString(launch_err));
            disable_fused();
            return 4300 + (int)launch_err;
        }
    }

    if (P->root_idx < 0)
        return 1;
    k_fused_small_root_solve<<<1, threads, shmem, P->stream>>>(
        P->d_B + (size_t)P->root_idx * b * b, rhs, rhs_ld, P->root_idx, nrhs, b);
    cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess)
    {
        if (LOG_V(1))
            fprintf(
                stderr, "[pcr] warning: fused root launch failed (%s); using cuBLAS\n", cudaGetErrorString(launch_err));
        disable_fused();
        return 4300 + (int)launch_err;
    }
    return 0;
}

/* Fast SOLVE_ONLY using pre-baked pointer arrays.  The Cholesky factors are
 * applied with two batched triangular solves; only the neighbor updates and
 * back-substitution use custom kernels.  This keeps CUDA-graph compatibility
 * without ever materializing B^{-1}. */
static int pcr_solve_baked(gpu_pcr_t *P)
{
    int b = P->max_b, b2 = b * b;
    cublasFillMode_t LOWER = CUBLAS_FILL_MODE_LOWER;

    /* ---- Forward elimination ---- */
    if (P->fused_small_solve)
    {
        int solve_rc = pcr_fused_small_forward_root(P, P->d_r_perm, P->rhs_size, 1);
        if (solve_rc != 0)
            return solve_rc;
    }
    else
    {
        for (auto &round : P->rounds)
        {
            if (round.n_elim == 0)
                continue;
            int solve_rc =
                batched_potrs_matrix_recoverable(P->blas, b, 1, round.d_B_all, round.d_r_i_all, round.n_elim);
            if (solve_rc != 0)
                return solve_rc;
            const int bt = (b <= CHAINSDP_GPU_PCR_SINGLE_WARP_MAX_BLOCK) ? 32 : std::min(256, ((b + 31) / 32) * 32);
            /* Ordered left/right passes have unique destinations within each pass
             * and therefore need no atomic additions. */
            k_round_fwd_left_mw<<<round.n_elim, bt, 0, P->stream>>>(
                (const double *const *)round.d_C_li_all, (const double *const *)round.d_r_i_all, round.d_r_left_all, b);
            k_round_fwd_right_mw<<<round.n_elim, bt, 0, P->stream>>>((const double *const *)round.d_C_ir_all,
                                                                     (const double *const *)round.d_r_i_all,
                                                                     round.d_r_right_all,
                                                                     b);
        }

        const int root = P->root_idx;
        if (root < 0)
            return 1;
        /* Vendor path: blocks wider than CHAINSDP_GPU_PCR_FUSED_MAX_BLOCK, or after a
         * fused-kernel failure. */
        double *root_B = P->d_B + (size_t)root * b2;
        double *root_r = r_perm_block(P, root);
        cublasStatus_t status = cublasDtrsv(P->blas, LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, b, root_B, b, root_r, 1);
        if (status != CUBLAS_STATUS_SUCCESS)
            return 4100 + (int)status;
        status = cublasDtrsv(P->blas, LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, b, root_B, b, root_r, 1);
        if (status != CUBLAS_STATUS_SUCCESS)
            return 4100 + (int)status;
    }

    /* ---- Back substitution ---- */
    for (int r = (int)P->rounds.size() - 1; r >= 0; r--)
    {
        auto &round = P->rounds[r];
        if (round.n_elim == 0)
            continue;
        if (b <= CHAINSDP_GPU_PCR_SINGLE_WARP_MAX_BLOCK)
        {
            k_round_back_fused<<<round.n_elim, 32, 0, P->stream>>>((const double *const *)round.d_Y_li_all,
                                                                   (const double *const *)round.d_r_left_all,
                                                                   (const double *const *)round.d_Y_ir_all,
                                                                   (const double *const *)round.d_r_right_all,
                                                                   round.d_r_i_all,
                                                                   b);
        }
        else
        {
            int bt = std::min(256, ((b + 31) / 32) * 32);
            k_round_back_fused_mw<<<round.n_elim, bt, 0, P->stream>>>((const double *const *)round.d_Y_li_all,
                                                                      (const double *const *)round.d_r_left_all,
                                                                      (const double *const *)round.d_Y_ir_all,
                                                                      (const double *const *)round.d_r_right_all,
                                                                      round.d_r_i_all,
                                                                      b);
        }
    }
    return 0;
}

/* Two-column variant of pcr_solve_baked.  Pointer views are flattened in
 * column-major order, so a single batched TRSM and one launch per neighbor
 * pass cover both independent Newton right-hand sides at each tree level. */
static int pcr_solve_pair_baked(gpu_pcr_t *P)
{
    const int b = P->max_b;

    if (P->fused_small_solve)
    {
        int rc = pcr_fused_small_forward_root(P, P->d_r_pair, P->rhs_size, 2);
        if (rc != 0)
            return rc;
    }
    else
    {
        for (auto &round : P->rounds)
        {
            if (round.n_elim == 0)
                continue;
            const int batch = 2 * round.n_elim;
            if (round.pair_batch != batch || !round.d_pair_B || !round.d_pair_r_i)
            {
                fprintf(stderr,
                        "[pcr] error: missing two-column solve views (batch=%d expected=%d)\n",
                        round.pair_batch,
                        batch);
                return 1;
            }
            int rc = batched_potrs_matrix_recoverable(P->blas, b, 1, round.d_pair_B, round.d_pair_r_i, batch);
            if (rc != 0)
                return rc;
            const int bt = (b <= CHAINSDP_GPU_PCR_SINGLE_WARP_MAX_BLOCK) ? 32 : std::min(256, ((b + 31) / 32) * 32);
            k_round_fwd_left_mw<<<batch, bt, 0, P->stream>>>((const double *const *)round.d_pair_C_li,
                                                             (const double *const *)round.d_pair_r_i,
                                                             round.d_pair_r_left,
                                                             b);
            k_round_fwd_right_mw<<<batch, bt, 0, P->stream>>>((const double *const *)round.d_pair_C_ir,
                                                              (const double *const *)round.d_pair_r_i,
                                                              round.d_pair_r_right,
                                                              b);
        }

        if (P->root_idx < 0 || !P->d_pair_root_B || !P->d_pair_root_r)
            return 1;
        int rc = batched_potrs_matrix_recoverable(P->blas, b, 1, P->d_pair_root_B, P->d_pair_root_r, 2);
        if (rc != 0)
            return rc;
    }

    for (int r = (int)P->rounds.size() - 1; r >= 0; --r)
    {
        auto &round = P->rounds[r];
        if (round.n_elim == 0)
            continue;
        const int batch = 2 * round.n_elim;
        if (b <= CHAINSDP_GPU_PCR_SINGLE_WARP_MAX_BLOCK)
        {
            k_round_back_fused<<<batch, 32, 0, P->stream>>>((const double *const *)round.d_pair_Y_li,
                                                            (const double *const *)round.d_pair_r_left,
                                                            (const double *const *)round.d_pair_Y_ir,
                                                            (const double *const *)round.d_pair_r_right,
                                                            round.d_pair_r_i,
                                                            b);
        }
        else
        {
            const int bt = std::min(256, ((b + 31) / 32) * 32);
            k_round_back_fused_mw<<<batch, bt, 0, P->stream>>>((const double *const *)round.d_pair_Y_li,
                                                               (const double *const *)round.d_pair_r_left,
                                                               (const double *const *)round.d_pair_Y_ir,
                                                               (const double *const *)round.d_pair_r_right,
                                                               round.d_pair_r_i,
                                                               b);
        }
    }
    return 0;
}

/* Solve all dense-border columns Z = H_nb^{-1} Q in one PCR traversal.
 * d_smw_z1 is padded_nb-by-n_border column-major, so every repeated pointer
 * view still addresses a contiguous b-vector and the existing fused kernels
 * can batch across (eliminated block, RHS column) without new arithmetic
 * kernels. */
static int pcr_solve_border_multi_rhs(gpu_pcr_t *P)
{
    const int nrhs = P->n_border;
    if (nrhs <= 0)
        return 0;

    CUDA_CHECK(cudaMemcpyAsync(
        P->d_smw_z1, P->d_Q, (size_t)P->padded_nb * nrhs * sizeof(double), cudaMemcpyDeviceToDevice, P->stream));

    const int b = P->max_b;
    const int bt = (b <= CHAINSDP_GPU_PCR_SINGLE_WARP_MAX_BLOCK) ? 32 : std::min(256, ((b + 31) / 32) * 32);

    const bool use_fused = P->fused_small_solve && nrhs <= CHAINSDP_GPU_PCR_FUSED_MAX_RHS;
    if (use_fused)
    {
        int solve_rc = pcr_fused_small_forward_root(P, P->d_smw_z1, P->padded_nb, nrhs);
        if (solve_rc != 0)
        {
            /* A launch failure can arrive after earlier levels were queued.  Drain
             * them, restore every border RHS from Q, and retry the complete
             * traversal through the vendor path selected by disable_fused(). */
            cudaError_t drain = cudaStreamSynchronize(P->stream);
            (void)cudaGetLastError();
            if (drain != cudaSuccess)
                return solve_rc;
            CUDA_CHECK(cudaMemcpyAsync(P->d_smw_z1,
                                       P->d_Q,
                                       (size_t)P->padded_nb * nrhs * sizeof(double),
                                       cudaMemcpyDeviceToDevice,
                                       P->stream));
            return pcr_solve_border_multi_rhs(P);
        }
    }
    else
    {
        for (auto &round : P->rounds)
        {
            if (round.n_elim == 0)
                continue;
            const int batch = round.n_elim * nrhs;
            if (round.mrhs_batch != batch || !round.d_mrhs_B || !round.d_mrhs_r_i)
            {
                fprintf(stderr,
                        "[pcr] error: missing dense-border multi-column views (batch=%d expected=%d)\n",
                        round.mrhs_batch,
                        batch);
                return 1;
            }
            /* Conservative reference/fallback for wider RHS batches. */
            int solve_rc = batched_potrs_matrix_recoverable(P->blas, b, 1, round.d_mrhs_B, round.d_mrhs_r_i, batch);
            if (solve_rc != 0)
                return solve_rc;
            k_round_fwd_left_mw<<<batch, bt, 0, P->stream>>>((const double *const *)round.d_mrhs_C_li,
                                                             (const double *const *)round.d_mrhs_r_i,
                                                             round.d_mrhs_r_left,
                                                             b);
            k_round_fwd_right_mw<<<batch, bt, 0, P->stream>>>((const double *const *)round.d_mrhs_C_ir,
                                                              (const double *const *)round.d_mrhs_r_i,
                                                              round.d_mrhs_r_right,
                                                              b);
        }

        if (P->root_idx < 0)
            return 1;
        if (!P->d_mrhs_root_B || !P->d_mrhs_root_r)
            return 1;
        int solve_rc = batched_potrs_matrix_recoverable(P->blas, b, 1, P->d_mrhs_root_B, P->d_mrhs_root_r, nrhs);
        if (solve_rc != 0)
            return solve_rc;
    }

    for (int r = (int)P->rounds.size() - 1; r >= 0; r--)
    {
        auto &round = P->rounds[r];
        if (round.n_elim == 0)
            continue;
        const int batch = round.n_elim * nrhs;
        if (b <= CHAINSDP_GPU_PCR_SINGLE_WARP_MAX_BLOCK)
        {
            k_round_back_fused<<<batch, 32, 0, P->stream>>>((const double *const *)round.d_mrhs_Y_li,
                                                            (const double *const *)round.d_mrhs_r_left,
                                                            (const double *const *)round.d_mrhs_Y_ir,
                                                            (const double *const *)round.d_mrhs_r_right,
                                                            round.d_mrhs_r_i,
                                                            b);
        }
        else
        {
            k_round_back_fused_mw<<<batch, bt, 0, P->stream>>>((const double *const *)round.d_mrhs_Y_li,
                                                               (const double *const *)round.d_mrhs_r_left,
                                                               (const double *const *)round.d_mrhs_Y_ir,
                                                               (const double *const *)round.d_mrhs_r_right,
                                                               round.d_mrhs_r_i,
                                                               b);
        }
    }
    return 0;
}

/* Solve hot-path with optional CUDA Graph capture.
 *   state 0 = warmup (just run baked)
 *   state 1 = capture + instantiate + launch (one-time)
 *   state 2 = cudaGraphLaunch (steady state)
 * Falls back to direct baked solve if graph_disabled OR capture errors. */
static int pcr_solve_graph(gpu_pcr_t *P)
{
    auto destroy_graph = [&]()
    {
        if (P->solve_graph_exec)
        {
            (void)cudaGraphExecDestroy(P->solve_graph_exec);
            P->solve_graph_exec = nullptr;
        }
        if (P->solve_graph)
        {
            (void)cudaGraphDestroy(P->solve_graph);
            P->solve_graph = nullptr;
        }
        P->solve_graph_state = 0;
    };
    auto run_live = [&]()
    {
        int rc = pcr_solve_baked(P);
        cudaError_t sync_err = cudaStreamSynchronize(P->stream);
        if (sync_err != cudaSuccess)
        {
            fprintf(stderr, "[pcr] error: live solve synchronization failed (%s)\n", cudaGetErrorString(sync_err));
            return rc != 0 ? rc : 4400 + (int)sync_err;
        }
        return rc;
    };

    if (P->graph_disabled)
    {
        return run_live();
    }
    if (P->solve_graph_state == 0)
    {
        int rc = run_live();
        if (rc == 0)
            P->solve_graph_state = 1;
        return rc;
    }
    if (P->solve_graph_state == 1)
    {
        cudaError_t sync_err = cudaStreamSynchronize(P->stream);
        if (sync_err != cudaSuccess)
        {
            fprintf(stderr,
                    "[pcr] error: synchronization before solve graph capture failed (%s)\n",
                    cudaGetErrorString(sync_err));
            return 4400 + (int)sync_err;
        }
        cudaError_t cap_err = cudaStreamBeginCapture(P->stream, cudaStreamCaptureModeThreadLocal);
        if (cap_err != cudaSuccess)
        {
            if (LOG_V(1))
                fprintf(stderr,
                        "[pcr] warning: solve graph capture failed to begin (%s); solving without graphs\n",
                        cudaGetErrorString(cap_err));
            P->graph_disabled = 1;
            destroy_graph();
            return run_live();
        }
        int rc = pcr_solve_baked(P);
        cudaError_t end_err = cudaStreamEndCapture(P->stream, &P->solve_graph);
        if (end_err != cudaSuccess)
        {
            if (LOG_V(1))
                fprintf(stderr,
                        "[pcr] warning: solve graph capture failed to end (%s); solving without graphs\n",
                        cudaGetErrorString(end_err));
            P->graph_disabled = 1;
            destroy_graph();
            /* Captured operations are discarded when EndCapture fails.  Clear the
             * reported runtime error and submit the complete solve outside capture. */
            (void)cudaGetLastError();
            return run_live();
        }
        if (rc != 0)
        {
            if (LOG_V(1))
                fprintf(
                    stderr, "[pcr] warning: solve failed during graph capture (rc=%d); solving without graphs\n", rc);
            P->graph_disabled = 1;
            destroy_graph();
            return run_live();
        }
        cudaError_t inst_err = cudaGraphInstantiate(&P->solve_graph_exec, P->solve_graph, nullptr, nullptr, 0);
        if (inst_err != cudaSuccess)
        {
            if (LOG_V(1))
                fprintf(stderr,
                        "[pcr] warning: solve graph instantiation failed (%s); solving without graphs\n",
                        cudaGetErrorString(inst_err));
            P->graph_disabled = 1;
            destroy_graph();
            /* Capture mode swallowed the actual ops — need to re-run for real. */
            return run_live();
        }
        /* Launch the just-captured graph (this is the actual work for this call). */
        cudaError_t launch_err = cudaGraphLaunch(P->solve_graph_exec, P->stream);
        if (launch_err != cudaSuccess)
        {
            if (LOG_V(1))
                fprintf(stderr,
                        "[pcr] warning: first solve graph launch failed (%s); solving without graphs\n",
                        cudaGetErrorString(launch_err));
            P->graph_disabled = 1;
            destroy_graph();
            (void)cudaGetLastError();
            return run_live();
        }
        sync_err = cudaStreamSynchronize(P->stream);
        if (sync_err != cudaSuccess)
        {
            fprintf(stderr,
                    "[pcr] error: synchronization after the first solve graph launch failed (%s)\n",
                    cudaGetErrorString(sync_err));
            P->graph_disabled = 1;
            destroy_graph();
            return 4400 + (int)sync_err;
        }
        P->solve_graph_state = 2;
        if (LOG_V(3))
            fprintf(stderr, "[pcr] solve graph captured\n");
        return 0;
    }
    /* Steady state: just launch the cached graph. No sync — caller's subsequent
     * stream ops will wait for completion automatically. */
    cudaError_t launch_err = cudaGraphLaunch(P->solve_graph_exec, P->stream);
    if (launch_err != cudaSuccess)
    {
        if (LOG_V(1))
            fprintf(stderr,
                    "[pcr] warning: solve graph launch failed (%s); solving without graphs\n",
                    cudaGetErrorString(launch_err));
        P->graph_disabled = 1;
        destroy_graph();
        (void)cudaGetLastError();
        return run_live();
    }
    return 0;
}

/* Independent graph cache for the two-column traversal.  A scalar graph
 * cannot be updated safely because every kernel and vendor node has a
 * different batch count; keeping two small executables also avoids graph
 * parameter updates in the IPM hot path. */
static int pcr_solve_pair_graph(gpu_pcr_t *P)
{
    auto destroy_graph = [&]()
    {
        if (P->pair_graph_exec)
        {
            (void)cudaGraphExecDestroy(P->pair_graph_exec);
            P->pair_graph_exec = nullptr;
        }
        if (P->pair_graph)
        {
            (void)cudaGraphDestroy(P->pair_graph);
            P->pair_graph = nullptr;
        }
        P->pair_graph_state = 0;
    };
    auto run_live = [&]()
    {
        int rc = pcr_solve_pair_baked(P);
        cudaError_t sync_err = cudaStreamSynchronize(P->stream);
        if (sync_err != cudaSuccess)
        {
            fprintf(stderr, "[pcr] error: live pair solve synchronization failed (%s)\n", cudaGetErrorString(sync_err));
            return rc != 0 ? rc : 4400 + (int)sync_err;
        }
        return rc;
    };

    if (P->graph_disabled)
        return run_live();
    if (P->pair_graph_state == 0)
    {
        int rc = run_live();
        if (rc == 0)
            P->pair_graph_state = 1;
        return rc;
    }
    if (P->pair_graph_state == 1)
    {
        cudaError_t err = cudaStreamSynchronize(P->stream);
        if (err != cudaSuccess)
            return 4400 + (int)err;
        err = cudaStreamBeginCapture(P->stream, cudaStreamCaptureModeThreadLocal);
        if (err != cudaSuccess)
        {
            if (LOG_V(1))
                fprintf(stderr,
                        "[pcr] warning: pair solve graph capture failed to begin (%s); solving without graphs\n",
                        cudaGetErrorString(err));
            P->graph_disabled = 1;
            destroy_graph();
            return run_live();
        }
        int rc = pcr_solve_pair_baked(P);
        err = cudaStreamEndCapture(P->stream, &P->pair_graph);
        if (err != cudaSuccess)
        {
            if (LOG_V(1))
                fprintf(stderr,
                        "[pcr] warning: pair solve graph capture failed to end (%s); solving without graphs\n",
                        cudaGetErrorString(err));
            P->graph_disabled = 1;
            destroy_graph();
            (void)cudaGetLastError();
            return run_live();
        }
        if (rc != 0)
        {
            P->graph_disabled = 1;
            destroy_graph();
            return run_live();
        }
        err = cudaGraphInstantiate(&P->pair_graph_exec, P->pair_graph, nullptr, nullptr, 0);
        if (err != cudaSuccess)
        {
            if (LOG_V(1))
                fprintf(stderr,
                        "[pcr] warning: pair solve graph instantiation failed (%s); solving without graphs\n",
                        cudaGetErrorString(err));
            P->graph_disabled = 1;
            destroy_graph();
            return run_live();
        }
        err = cudaGraphLaunch(P->pair_graph_exec, P->stream);
        if (err != cudaSuccess)
        {
            if (LOG_V(1))
                fprintf(stderr,
                        "[pcr] warning: first pair solve graph launch failed (%s); solving without graphs\n",
                        cudaGetErrorString(err));
            P->graph_disabled = 1;
            destroy_graph();
            (void)cudaGetLastError();
            return run_live();
        }
        err = cudaStreamSynchronize(P->stream);
        if (err != cudaSuccess)
        {
            P->graph_disabled = 1;
            destroy_graph();
            return 4400 + (int)err;
        }
        P->pair_graph_state = 2;
        if (LOG_V(3))
            fprintf(stderr, "[pcr] pair solve graph captured\n");
        return 0;
    }

    cudaError_t err = cudaGraphLaunch(P->pair_graph_exec, P->stream);
    if (err != cudaSuccess)
    {
        if (LOG_V(1))
            fprintf(stderr,
                    "[pcr] warning: pair solve graph launch failed (%s); solving without graphs\n",
                    cudaGetErrorString(err));
        P->graph_disabled = 1;
        destroy_graph();
        (void)cudaGetLastError();
        return run_live();
    }
    return 0;
}

/* GPU-side factor work with no host synchronization or allocation, so it can
 * be captured into a CUDA graph.  Returns 0 on success. */
static int pcr_factor_gpu_only(gpu_pcr_t *P)
{
    int b = P->max_b;
    CUDA_CHECK(cudaMemsetAsync(P->d_factor_status, 0, 3 * sizeof(int), P->stream));
    k_set_B_identity<<<P->K, std::min(1024, b * b), 0, P->stream>>>(P->d_B, P->K, b);
    CUDA_CHECK(cudaMemsetAsync(P->d_C, 0, (size_t)P->K * b * b * sizeof(double), P->stream));
    CUDA_CHECK(cudaMemsetAsync(P->d_C_extra, 0, (size_t)P->extra_cap * b * b * sizeof(double), P->stream));
    CUDA_CHECK(cudaMemsetAsync(P->d_Q, 0, (size_t)P->padded_nb * std::max(1, P->n_border) * sizeof(double), P->stream));
    CUDA_CHECK(cudaMemsetAsync(
        P->d_D, 0, (size_t)std::max(1, P->n_border) * std::max(1, P->n_border) * sizeof(double), P->stream));

    int tpb = 256;
    int blocks = ceil_div_positive(P->Hnnz, tpb);
    k_extract<<<blocks, tpb, 0, P->stream>>>(P->Hnnz,
                                             P->d_Hp,
                                             P->d_Hi,
                                             P->d_Hx,
                                             P->d_Hrowidx,
                                             P->d_perm,
                                             P->d_block_of,
                                             P->d_block_offset,
                                             b,
                                             P->K,
                                             P->n_nb,
                                             P->padded_nb,
                                             P->n_border,
                                             P->d_B,
                                             P->d_C,
                                             P->d_Q,
                                             P->d_D);

    return pcr_factor_baked(P);
}

/* Try to graph-capture factor for the common chain case (n_border == 0).
 * State machine mirrors pcr_solve_graph:
 *   0 → run once (warmup), set to 1
 *   1 → capture + instantiate, set to 2
 *   2 → cudaGraphLaunch
 * On any capture error, disables the graph and falls back to direct submit.
 * cuSolver/cuBLAS calls are capturable in CUDA 12+ with workspace pre-set. */
static int pcr_factor_graph(gpu_pcr_t *P)
{
    /* Only pcr_factor_gpu_only is captured; the dense-border preparation
     * (n_border >= 1) synchronizes with the host and runs afterwards. */
    if (P->graph_disabled)
    {
        return pcr_factor_gpu_only(P);
    }
    if (P->factor_graph_state == 0)
    {
        int rc = pcr_factor_gpu_only(P);
        cudaError_t sync_err = cudaStreamSynchronize(P->stream);
        if (sync_err != cudaSuccess)
        {
            fprintf(stderr,
                    "[pcr] error: synchronization after the first factorization failed (%s)\n",
                    cudaGetErrorString(sync_err));
            return 4300 + (int)sync_err;
        }
        if (rc == 0)
            P->factor_graph_state = 1;
        return rc;
    }
    if (P->factor_graph_state == 1)
    {
        cudaError_t sync_err = cudaStreamSynchronize(P->stream);
        if (sync_err != cudaSuccess)
        {
            fprintf(stderr,
                    "[pcr] error: synchronization before factor graph capture failed (%s)\n",
                    cudaGetErrorString(sync_err));
            return 4300 + (int)sync_err;
        }
        cudaError_t cap_err = cudaStreamBeginCapture(P->stream, cudaStreamCaptureModeThreadLocal);
        if (cap_err != cudaSuccess)
        {
            if (LOG_V(1))
                fprintf(stderr,
                        "[pcr] warning: factor graph capture failed to begin (%s); factoring without graphs\n",
                        cudaGetErrorString(cap_err));
            P->factor_graph_state = 0;
            P->graph_disabled = 1;
            return pcr_factor_gpu_only(P);
        }
        int rc = pcr_factor_gpu_only(P);
        cudaError_t end_err = cudaStreamEndCapture(P->stream, &P->factor_graph);
        if (end_err != cudaSuccess)
        {
            if (LOG_V(1))
                fprintf(stderr,
                        "[pcr] warning: factor graph capture failed to end (%s); factoring without graphs\n",
                        cudaGetErrorString(end_err));
            /* Capture failed mid-way; the ops were NOT submitted. Run them now. */
            P->factor_graph_state = 0;
            P->factor_graph = nullptr;
            /* Disable future capture attempts. */
            P->graph_disabled = 1;
            rc = pcr_factor_gpu_only(P);
            sync_err = cudaStreamSynchronize(P->stream);
            if (sync_err != cudaSuccess)
                return 4300 + (int)sync_err;
            return rc;
        }
        if (rc != 0)
        {
            /* A vendor API rejected capture without invalidating the stream.  Drop
             * the partial graph and retry live so an optional optimization never
             * turns into process termination or a permanently partial factor. */
            cudaGraphDestroy(P->factor_graph);
            P->factor_graph = nullptr;
            P->factor_graph_state = 0;
            P->graph_disabled = 1;
            rc = pcr_factor_gpu_only(P);
            sync_err = cudaStreamSynchronize(P->stream);
            if (sync_err != cudaSuccess)
                return 4300 + (int)sync_err;
            return rc;
        }
        cudaError_t inst_err = cudaGraphInstantiate(&P->factor_graph_exec, P->factor_graph, nullptr, nullptr, 0);
        if (inst_err != cudaSuccess)
        {
            if (LOG_V(1))
                fprintf(stderr,
                        "[pcr] warning: factor graph instantiation failed (%s); factoring without graphs\n",
                        cudaGetErrorString(inst_err));
            cudaGraphDestroy(P->factor_graph);
            P->factor_graph = nullptr;
            P->graph_disabled = 1;
            rc = pcr_factor_gpu_only(P);
            sync_err = cudaStreamSynchronize(P->stream);
            if (sync_err != cudaSuccess)
                return 4300 + (int)sync_err;
            return rc;
        }
        cudaError_t launch_err = cudaGraphLaunch(P->factor_graph_exec, P->stream);
        if (launch_err != cudaSuccess)
        {
            if (LOG_V(1))
                fprintf(stderr,
                        "[pcr] warning: first factor graph launch failed (%s); factoring without graphs\n",
                        cudaGetErrorString(launch_err));
            cudaGraphExecDestroy(P->factor_graph_exec);
            cudaGraphDestroy(P->factor_graph);
            P->factor_graph_exec = nullptr;
            P->factor_graph = nullptr;
            P->factor_graph_state = 0;
            P->graph_disabled = 1;
            return pcr_factor_gpu_only(P);
        }
        sync_err = cudaStreamSynchronize(P->stream);
        if (sync_err != cudaSuccess)
        {
            cudaGraphExecDestroy(P->factor_graph_exec);
            cudaGraphDestroy(P->factor_graph);
            P->factor_graph_exec = nullptr;
            P->factor_graph = nullptr;
            P->factor_graph_state = 0;
            P->graph_disabled = 1;
            return 4300 + (int)sync_err;
        }
        P->factor_graph_state = 2;
        if (LOG_V(3))
            fprintf(stderr, "[pcr] factor graph captured\n");
        return rc;
    }
    cudaError_t launch_err = cudaGraphLaunch(P->factor_graph_exec, P->stream);
    if (launch_err != cudaSuccess)
    {
        if (LOG_V(1))
            fprintf(stderr,
                    "[pcr] warning: factor graph launch failed (%s); factoring without graphs\n",
                    cudaGetErrorString(launch_err));
        cudaGraphExecDestroy(P->factor_graph_exec);
        cudaGraphDestroy(P->factor_graph);
        P->factor_graph_exec = nullptr;
        P->factor_graph = nullptr;
        P->factor_graph_state = 0;
        P->graph_disabled = 1;
        return pcr_factor_gpu_only(P);
    }
    return 0;
}

static void pcr_form_dense_border_schur(gpu_pcr_t *P)
{
    const int p = P->n_border;
    const double one = 1.0, minus_one = -1.0;
    CUDA_CHECK(
        cudaMemcpyAsync(P->d_smw_S, P->d_D, (size_t)p * p * sizeof(double), cudaMemcpyDeviceToDevice, P->stream));
    CUBLAS_CHECK(cublasDgemm(P->blas,
                             CUBLAS_OP_T,
                             CUBLAS_OP_N,
                             p,
                             p,
                             P->padded_nb,
                             &minus_one,
                             P->d_Q,
                             P->padded_nb,
                             P->d_smw_z1,
                             P->padded_nb,
                             &one,
                             P->d_smw_S,
                             p));
}

int gpu_pcr_factor(gpu_pcr_t *P)
{
    if (!P || !P->active)
        return -1;

    P->factor_cached = 0;
    P->last_error = 0;
    int rc = pcr_factor_graph(P);
    if (rc != 0)
    {
        P->last_error = rc;
        fprintf(stderr, "[pcr] error: factorization failed (rc %d)\n", rc);
        return rc;
    }
    rc = read_factor_status(P, "block factorization");
    if (rc != 0)
        return rc;

    /* Dense-border Schur preparation:
     *   Z = H_nb^{-1} Q      (one multi-RHS cached PCR traversal)
     *   S = D - Q^T Z
     *   S = L_s L_s^T       (stored in d_smw_S, lower triangle)
     * All storage and solver workspace are persistent from create. */
    if (P->n_border > 0)
    {
        rc = pcr_solve_border_multi_rhs(P);
        if (rc != 0)
        {
            P->factor_cached = 0;
            P->last_error = rc;
            fprintf(stderr, "[pcr] error: dense-border preparation solve failed (rc %d)\n", rc);
            return rc;
        }
        const int p = P->n_border;
        /* Form S afresh for every retry because a failed potrf overwrites its
         * input.  The unshifted factor is always attempted first; tiny diagonal
         * shifts only stabilize cancellation in D-Q^T Z near the IPM solution. */
        static constexpr double kBorderRelativeShifts[] = CHAINSDP_GPU_PCR_BORDER_SHIFTS;
        /* Larger perturbations than CHAINSDP_GPU_PCR_BORDER_MAX_SHIFT can hide a
         * genuinely indefinite Schur complement. */
        int border_info = 0;
        double accepted_shift = 0.0;
        double accepted_relative_shift = 0.0;
        double largest_attempted_relative_shift = 0.0;
        auto factor_current_border = [&](double shift)
        {
            if (shift > 0.0)
            {
                k_add_dense_diag<<<ceil_div_positive(p, 128), 128, 0, P->stream>>>(P->d_smw_S, p, shift);
            }
            CUSOLVER_CHECK(cusolverDnDpotrf(
                P->solver, CUBLAS_FILL_MODE_LOWER, p, P->d_smw_S, p, P->d_work, P->lwork, P->d_info_single));
            k_validate_cholesky_diag<<<1, 1, 0, P->stream>>>(P->d_smw_S, p, P->d_info_single);
            CUDA_CHECK(cudaMemcpyAsync(&border_info, P->d_info_single, sizeof(int), cudaMemcpyDeviceToHost, P->stream));
            CUDA_CHECK(cudaStreamSynchronize(P->stream));
        };

        /* First factor S unshifted; the diagonal scale needed by the shift
         * ladder costs a host round trip and is computed only on failure. */
        pcr_form_dense_border_schur(P);
        factor_current_border(0.0);

        double border_scale = 1.0;
        if (border_info != 0)
        {
            /* potrf overwrote S.  Re-form the raw complement only on failure, then
             * obtain the scale needed by the positive-shift retry ladder. */
            pcr_form_dense_border_schur(P);
            int max_diag_index = 0;
            CUBLAS_CHECK(cublasIdamax(P->blas, p, P->d_smw_S, p + 1, &max_diag_index));
            double max_diag_value = 0.0;
            if (max_diag_index > 0)
            {
                CUDA_CHECK(cudaMemcpyAsync(&max_diag_value,
                                           P->d_smw_S + (size_t)(max_diag_index - 1) * (p + 1),
                                           sizeof(double),
                                           cudaMemcpyDeviceToHost,
                                           P->stream));
                CUDA_CHECK(cudaStreamSynchronize(P->stream));
            }
            border_scale = std::max(1.0, std::fabs(max_diag_value));
            for (double relative_shift : kBorderRelativeShifts)
            {
                if (relative_shift > CHAINSDP_GPU_PCR_BORDER_MAX_SHIFT)
                    continue;
                largest_attempted_relative_shift = relative_shift;
                const double shift = relative_shift * border_scale;
                pcr_form_dense_border_schur(P);
                factor_current_border(shift);
                if (border_info == 0)
                {
                    accepted_shift = shift;
                    accepted_relative_shift = relative_shift;
                    break;
                }
            }
        }
        if (border_info != 0)
        {
            P->factor_cached = 0;
            P->last_error = border_info;
            fprintf(stderr,
                    "[pcr] error: dense border Schur complement failed: potrf info %d after stabilization (diagonal "
                    "scale %.3e, largest relative shift tried %.1e)\n",
                    border_info,
                    border_scale,
                    largest_attempted_relative_shift);
            return border_info > 0 ? border_info : 1;
        }
        if (accepted_shift > 0.0)
        {
            if (LOG_V(3))
                fprintf(stderr,
                        "[pcr] dense border Schur complement stabilized with diagonal shift %.3e (%.1e x scale %.3e)\n",
                        accepted_shift,
                        accepted_relative_shift,
                        border_scale);
        }
    }
    /* Publish the factor only after both the block factorization and the dense
     * border Schur Cholesky have succeeded. */
    P->factor_cached = 1;
    return 0;
}

int gpu_pcr_solve_checked(gpu_pcr_t *P, const double *d_b, double *d_x)
{
    if (!P->active)
    {
        fprintf(stderr,
                "[pcr] error: solve called while inactive (disable_reason=%d, last_error=%d)\n",
                P->disable_reason,
                P->last_error);
        /* The solver never calls an inactive PCR; copying b keeps d_x defined
         * for a misusing caller. */
        CUDA_CHECK(cudaMemcpy(d_x, d_b, (size_t)P->m * sizeof(double), cudaMemcpyDeviceToDevice));
        return -1;
    }
    if (!P->factor_cached)
    {
        P->last_error = 1;
        fprintf(stderr, "[pcr] error: solve rejected: no successful factorization\n");
        return 1;
    }
    int tpb = 256;
    int blocks_p = ceil_div_positive(P->m, tpb);
    /* Pack b into K fixed-width max_b slots, with border entries at the end.
     * Padding must be reset on every RHS because PCR kernels operate on all b
     * entries of every block. */
    auto pack_rhs = [&]()
    {
        if (P->rhs_perm_is_identity)
        {
            CUDA_CHECK(
                cudaMemcpyAsync(P->d_r_perm, d_b, (size_t)P->m * sizeof(double), cudaMemcpyDeviceToDevice, P->stream));
        }
        else
        {
            CUDA_CHECK(cudaMemsetAsync(P->d_r_perm, 0, (size_t)P->rhs_size * sizeof(double), P->stream));
            k_permute_vec<<<blocks_p, tpb, 0, P->stream>>>(P->m, P->d_rhs_perm, d_b, P->d_r_perm);
        }
    };
    pack_rhs();

    int solve_rc = 0;
    const bool attempted_fused = P->fused_small_solve != 0;
    auto retry_vendor_after_fused_failure = [&]()
    {
        if (solve_rc == 0 || !attempted_fused || P->fused_small_solve)
            return;
        cudaError_t drain = cudaStreamSynchronize(P->stream);
        (void)cudaGetLastError();
        if (drain != cudaSuccess)
            return;
        pack_rhs();
        solve_rc = pcr_solve_baked(P);
    };
    if (P->n_border > 0)
    {
        /* Dense-border solve:
         *   z  = H_nb^{-1} r_nb
         *   rb = rb - Q^T z
         *   xb = S^{-1} rb through the cached Cholesky factor
         *   z  = z - Z xb. */
        /* SOLVE using cached factor — baked path is read-only on B/C/C_extra,
         * so no snapshot restore needed. */
        solve_rc = pcr_solve_graph(P);
        retry_vendor_after_fused_failure();
        if (solve_rc == 0)
        {
            const int p = P->n_border;
            const double one = 1.0, minus_one = -1.0;
            double *border_rhs = P->d_r_perm + P->padded_nb;
            CUBLAS_CHECK(cublasDgemv(P->blas,
                                     CUBLAS_OP_T,
                                     P->padded_nb,
                                     p,
                                     &minus_one,
                                     P->d_Q,
                                     P->padded_nb,
                                     P->d_r_perm,
                                     1,
                                     &one,
                                     border_rhs,
                                     1));
            CUBLAS_CHECK(cublasDtrsv(
                P->blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, p, P->d_smw_S, p, border_rhs, 1));
            CUBLAS_CHECK(cublasDtrsv(
                P->blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, p, P->d_smw_S, p, border_rhs, 1));
            CUBLAS_CHECK(cublasDgemv(P->blas,
                                     CUBLAS_OP_N,
                                     P->padded_nb,
                                     p,
                                     &minus_one,
                                     P->d_smw_z1,
                                     P->padded_nb,
                                     border_rhs,
                                     1,
                                     &one,
                                     P->d_r_perm,
                                     1));
        }
    }
    else
    {
        /* No border: PCR solve with the cached factor. */
        solve_rc = pcr_solve_graph(P);
        retry_vendor_after_fused_failure();
    }
    if (solve_rc != 0)
    {
        P->last_error = solve_rc;
        fprintf(stderr, "[pcr] error: solve failed (rc %d)\n", solve_rc);
        return solve_rc;
    }

    /* Unpack padded PCR slots back to original constraint order. */
    if (P->rhs_perm_is_identity)
    {
        CUDA_CHECK(
            cudaMemcpyAsync(d_x, P->d_r_perm, (size_t)P->m * sizeof(double), cudaMemcpyDeviceToDevice, P->stream));
    }
    else
    {
        k_unpermute_vec<<<blocks_p, tpb, 0, P->stream>>>(P->m, P->d_rhs_perm, P->d_r_perm, d_x);
    }
    /* Same-stream: caller's subsequent g_gpu.stream ops see d_x in order. */
    P->last_error = 0;
    return 0;
}

int gpu_pcr_solve_pair_checked(gpu_pcr_t *P, const double *d_b0, const double *d_b1, double *d_x0, double *d_x1)
{
    if (!P || !P->active)
    {
        fprintf(stderr, "[pcr] error: pair solve called while inactive\n");
        return -1;
    }
    if (!P->factor_cached)
    {
        P->last_error = 1;
        fprintf(stderr, "[pcr] error: pair solve rejected: no successful factorization\n");
        return 1;
    }
    if (!d_b0 || !d_b1 || !d_x0 || !d_x1)
    {
        P->last_error = 1;
        return 1;
    }

    const int tpb = 256;
    const int blocks = ceil_div_positive(P->m, tpb);
    auto pack_pair_rhs = [&]()
    {
        if (P->rhs_perm_is_identity)
        {
            CUDA_CHECK(
                cudaMemcpyAsync(P->d_r_pair, d_b0, (size_t)P->m * sizeof(double), cudaMemcpyDeviceToDevice, P->stream));
            CUDA_CHECK(cudaMemcpyAsync(
                P->d_r_pair + P->rhs_size, d_b1, (size_t)P->m * sizeof(double), cudaMemcpyDeviceToDevice, P->stream));
        }
        else
        {
            CUDA_CHECK(cudaMemsetAsync(P->d_r_pair, 0, (size_t)2 * P->rhs_size * sizeof(double), P->stream));
            k_permute_vec<<<blocks, tpb, 0, P->stream>>>(P->m, P->d_rhs_perm, d_b0, P->d_r_pair);
            k_permute_vec<<<blocks, tpb, 0, P->stream>>>(P->m, P->d_rhs_perm, d_b1, P->d_r_pair + P->rhs_size);
        }
    };
    pack_pair_rhs();

    const bool attempted_fused = P->fused_small_solve != 0;
    int rc = pcr_solve_pair_graph(P);
    if (rc != 0 && attempted_fused && !P->fused_small_solve)
    {
        cudaError_t drain = cudaStreamSynchronize(P->stream);
        (void)cudaGetLastError();
        if (drain == cudaSuccess)
        {
            pack_pair_rhs();
            rc = pcr_solve_pair_baked(P);
        }
    }
    if (rc != 0)
    {
        P->last_error = rc;
        fprintf(stderr, "[pcr] error: pair solve failed (rc %d)\n", rc);
        return rc;
    }

    if (P->n_border > 0)
    {
        const int p = P->n_border;
        const double one = 1.0, minus_one = -1.0;
        double *border_rhs = P->d_r_pair + P->padded_nb;
        /* rb[:,0:2] -= Q^T z[:,0:2].  The two columns have rhs_size leading
         * dimension because each carries both padded chain and border entries. */
        CUBLAS_CHECK(cublasDgemm(P->blas,
                                 CUBLAS_OP_T,
                                 CUBLAS_OP_N,
                                 p,
                                 2,
                                 P->padded_nb,
                                 &minus_one,
                                 P->d_Q,
                                 P->padded_nb,
                                 P->d_r_pair,
                                 P->rhs_size,
                                 &one,
                                 border_rhs,
                                 P->rhs_size));
        CUBLAS_CHECK(cublasDtrsm(P->blas,
                                 CUBLAS_SIDE_LEFT,
                                 CUBLAS_FILL_MODE_LOWER,
                                 CUBLAS_OP_N,
                                 CUBLAS_DIAG_NON_UNIT,
                                 p,
                                 2,
                                 &one,
                                 P->d_smw_S,
                                 p,
                                 border_rhs,
                                 P->rhs_size));
        CUBLAS_CHECK(cublasDtrsm(P->blas,
                                 CUBLAS_SIDE_LEFT,
                                 CUBLAS_FILL_MODE_LOWER,
                                 CUBLAS_OP_T,
                                 CUBLAS_DIAG_NON_UNIT,
                                 p,
                                 2,
                                 &one,
                                 P->d_smw_S,
                                 p,
                                 border_rhs,
                                 P->rhs_size));
        /* z[:,0:2] -= Z xb[:,0:2]. */
        CUBLAS_CHECK(cublasDgemm(P->blas,
                                 CUBLAS_OP_N,
                                 CUBLAS_OP_N,
                                 P->padded_nb,
                                 2,
                                 p,
                                 &minus_one,
                                 P->d_smw_z1,
                                 P->padded_nb,
                                 border_rhs,
                                 P->rhs_size,
                                 &one,
                                 P->d_r_pair,
                                 P->rhs_size));
    }

    if (P->rhs_perm_is_identity)
    {
        CUDA_CHECK(
            cudaMemcpyAsync(d_x0, P->d_r_pair, (size_t)P->m * sizeof(double), cudaMemcpyDeviceToDevice, P->stream));
        CUDA_CHECK(cudaMemcpyAsync(
            d_x1, P->d_r_pair + P->rhs_size, (size_t)P->m * sizeof(double), cudaMemcpyDeviceToDevice, P->stream));
    }
    else
    {
        k_unpermute_vec<<<blocks, tpb, 0, P->stream>>>(P->m, P->d_rhs_perm, P->d_r_pair, d_x0);
        k_unpermute_vec<<<blocks, tpb, 0, P->stream>>>(P->m, P->d_rhs_perm, P->d_r_pair + P->rhs_size, d_x1);
    }
    P->last_error = 0;
    return 0;
}

int gpu_pcr_is_active(const gpu_pcr_t *P)
{
    return P ? P->active : 0;
}

void gpu_pcr_free(gpu_pcr_t *P)
{
    if (!P)
        return;
    /* Captured graphs retain references to their kernel arguments.  Drain the
     * shared stream and destroy graph objects before releasing those buffers. */
    if (P->stream)
        cudaStreamSynchronize(P->stream);
    if (P->solve_graph_state >= 2)
    {
        cudaGraphExecDestroy(P->solve_graph_exec);
        cudaGraphDestroy(P->solve_graph);
        P->solve_graph_exec = nullptr;
        P->solve_graph = nullptr;
    }
    if (P->pair_graph_state >= 2)
    {
        cudaGraphExecDestroy(P->pair_graph_exec);
        cudaGraphDestroy(P->pair_graph);
        P->pair_graph_exec = nullptr;
        P->pair_graph = nullptr;
    }
    if (P->factor_graph_state >= 2)
    {
        cudaGraphExecDestroy(P->factor_graph_exec);
        cudaGraphDestroy(P->factor_graph);
        P->factor_graph_exec = nullptr;
        P->factor_graph = nullptr;
    }
    cudaFree(P->d_Hrowidx);
    cudaFree(P->d_perm);
    cudaFree(P->d_rhs_perm);
    cudaFree(P->d_block_of);
    cudaFree(P->d_block_offset);
    cudaFree(P->d_B);
    cudaFree(P->d_C);
    cudaFree(P->d_C_extra);
    cudaFree(P->d_mrhs_root_B);
    cudaFree(P->d_mrhs_root_r);
    cudaFree(P->d_pair_root_B);
    cudaFree(P->d_pair_root_r);
    cudaFree(P->d_Q);
    cudaFree(P->d_D);
    cudaFree(P->d_smw_z1);
    cudaFree(P->d_smw_S);
    cudaFree(P->d_r_perm);
    cudaFree(P->d_r_pair);
    cudaFree(P->d_fused_delta_left);
    cudaFree(P->d_fused_delta_right);
    cudaFree(P->d_info_single);
    cudaFree(P->d_factor_status);
    cudaFree(P->d_work);
    cudaFree(P->d_factor_info);
    cudaFree(P->d_factor_B_all);
    cudaFree(P->d_factor_round_all);
    cudaFree(P->d_factor_batch_all);
    cudaFree(P->d_factor_first_failure);
    for (auto &r : P->rounds)
    {
        cudaFree(r.d_B_all);
        cudaFree(r.d_r_i_all);
        cudaFree(r.d_C_li_LR);
        cudaFree(r.d_C_lr_LR_f);
        cudaFree(r.d_Y_li_LR_buf);
        cudaFree(r.d_Y_ir_LR_buf);
        cudaFree(r.d_Y_ir_LR_p);
        cudaFree(r.d_Y_li_L_buf);
        cudaFree(r.d_Y_ir_R_buf);
        cudaFree(r.d_factor_Y_src);
        cudaFree(r.d_factor_Y_dst);
        cudaFree(r.d_factor_Y_B);
        cudaFree(r.d_factor_left_C);
        cudaFree(r.d_factor_left_Y);
        cudaFree(r.d_factor_left_B);
        cudaFree(r.d_factor_right_C);
        cudaFree(r.d_factor_right_Y);
        cudaFree(r.d_factor_right_B);
        cudaFree(r.d_C_li_all);
        cudaFree(r.d_C_ir_all);
        cudaFree(r.d_r_left_all);
        cudaFree(r.d_r_right_all);
        cudaFree(r.d_Y_li_all);
        cudaFree(r.d_Y_ir_all);
        cudaFree(r.d_mrhs_B);
        cudaFree(r.d_mrhs_C_li);
        cudaFree(r.d_mrhs_C_ir);
        cudaFree(r.d_mrhs_Y_li);
        cudaFree(r.d_mrhs_Y_ir);
        cudaFree(r.d_mrhs_r_i);
        cudaFree(r.d_mrhs_r_left);
        cudaFree(r.d_mrhs_r_right);
        cudaFree(r.d_pair_B);
        cudaFree(r.d_pair_C_li);
        cudaFree(r.d_pair_C_ir);
        cudaFree(r.d_pair_Y_li);
        cudaFree(r.d_pair_Y_ir);
        cudaFree(r.d_pair_r_i);
        cudaFree(r.d_pair_r_left);
        cudaFree(r.d_pair_r_right);
        cudaFree(r.d_fused_elim);
        cudaFree(r.d_fused_gather);
    }
    /* P->stream is shared with g_gpu.stream; don't destroy. */
    if (P->blas)
        cublasDestroy(P->blas);
    if (P->solver)
        cusolverDnDestroy(P->solver);
    delete P;
}
