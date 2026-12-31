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

#ifndef CHAINSDP_GPU_TEST_FIXTURE_UTILS_CUH
#define CHAINSDP_GPU_TEST_FIXTURE_UTILS_CUH

/*
 * Small self-contained mixed-cone fixture shared by CUDA contract tests.
 *
 * The four constraints touch PSD blocks of order 1, 2, 2, and 3 plus three
 * free variables (embedded by the IPM front-end in a length-4 SOC).  Repeated
 * constraint pairs across the two order-2 blocks exercise cross-cone Schur
 * accumulation.  Repeated rows across SOC coordinates exercise deterministic
 * grouping for both the diagonal Schur contribution and the SMW vector u.
 */

#include "parser.h"
#include "utils.h"

#include <cmath>
#include <cstdlib>
#include <vector>

namespace chainsdp_gpu_test_fixture
{

struct PsdEntry
{
    int constraint;
    int cone;
    int row;
    int col;
    double value;
};

struct LpEntry
{
    int constraint;
    int variable;
    double value;
};

static inline chainsdp_problem_t *make_mixed_problem()
{
    static const int kBlockDims[] = {1, 2, 2, 3};
    static const double kRhs[] = {1.0, 0.5, -0.25, 0.75};
    static const PsdEntry kPsd[] = {
        {0, 0, 0, 0, 1.00},  {1, 0, 0, 0, -0.40},

        {0, 1, 0, 0, 1.00},  {1, 1, 1, 1, 0.80},  {2, 1, 1, 0, 0.20}, {3, 1, 0, 0, -0.30}, {3, 1, 1, 1, 0.50},

        {0, 2, 1, 1, 0.70},  {1, 2, 1, 0, 0.25},  {2, 2, 0, 0, 1.10}, {3, 2, 1, 1, -0.20},

        {0, 3, 0, 0, 1.00},  {0, 3, 1, 0, 0.10},  {1, 3, 1, 1, 0.90}, {1, 3, 2, 1, 0.15},  {2, 3, 2, 2, 1.20},
        {2, 3, 2, 0, -0.10}, {3, 3, 0, 0, 0.30},  {3, 3, 2, 2, 0.40},
    };
    static const LpEntry kLp[] = {
        {0, 0, 1.00},
        {1, 0, -0.50},
        {0, 1, 0.30},
        {1, 1, 1.10},
        {2, 1, -0.70},
        {1, 2, 0.40},
        {2, 2, 0.80},
        {3, 2, -1.20},
    };

    chainsdp_model_t *basic = static_cast<chainsdp_model_t *>(std::calloc(1, sizeof(chainsdp_model_t)));
    if (!basic)
        return nullptr;
    basic->num_constraints = 4;
    basic->num_psd_blocks = 4;
    basic->num_free = 3;
    basic->psd_constraint_nnz = (int)(sizeof(kPsd) / sizeof(kPsd[0]));
    basic->free_constraint_nnz = (int)(sizeof(kLp) / sizeof(kLp[0]));

    basic->psd_block_orders = static_cast<int *>(std::malloc(sizeof(kBlockDims)));
    basic->right_hand_side = static_cast<double *>(std::malloc(sizeof(kRhs)));
    basic->psd_constraints =
        static_cast<chainsdp_psd_constraint_t *>(std::calloc(1, sizeof(chainsdp_psd_constraint_t)));
    basic->free_constraints =
        static_cast<chainsdp_free_constraint_t *>(std::calloc(1, sizeof(chainsdp_free_constraint_t)));
    if (!basic->psd_block_orders || !basic->right_hand_side || !basic->psd_constraints || !basic->free_constraints)
    {
        chainsdp_model_free(basic);
        return nullptr;
    }

    for (int i = 0; i < basic->num_psd_blocks; ++i)
        basic->psd_block_orders[i] = kBlockDims[i];
    for (int i = 0; i < basic->num_constraints; ++i)
        basic->right_hand_side[i] = kRhs[i];

    chainsdp_psd_constraint_t *psd = basic->psd_constraints;
    const size_t psd_count = sizeof(kPsd) / sizeof(kPsd[0]);
    psd->constraint_ind = static_cast<int *>(std::malloc(psd_count * sizeof(int)));
    psd->block_ind = static_cast<int *>(std::malloc(psd_count * sizeof(int)));
    psd->row_ind = static_cast<int *>(std::malloc(psd_count * sizeof(int)));
    psd->col_ind = static_cast<int *>(std::malloc(psd_count * sizeof(int)));
    psd->val = static_cast<double *>(std::malloc(psd_count * sizeof(double)));

    chainsdp_free_constraint_t *lp = basic->free_constraints;
    const size_t lp_count = sizeof(kLp) / sizeof(kLp[0]);
    lp->row_ind = static_cast<int *>(std::malloc(lp_count * sizeof(int)));
    lp->col_ind = static_cast<int *>(std::malloc(lp_count * sizeof(int)));
    lp->val = static_cast<double *>(std::malloc(lp_count * sizeof(double)));
    if (!psd->constraint_ind || !psd->block_ind || !psd->row_ind || !psd->col_ind || !psd->val || !lp->row_ind ||
        !lp->col_ind || !lp->val)
    {
        chainsdp_model_free(basic);
        return nullptr;
    }

    for (size_t i = 0; i < psd_count; ++i)
    {
        psd->constraint_ind[i] = kPsd[i].constraint;
        psd->block_ind[i] = kPsd[i].cone;
        psd->row_ind[i] = kPsd[i].row;
        psd->col_ind[i] = kPsd[i].col;
        psd->val[i] = kPsd[i].value;
    }
    for (size_t i = 0; i < lp_count; ++i)
    {
        lp->row_ind[i] = kLp[i].constraint;
        lp->col_ind[i] = kLp[i].variable;
        lp->val[i] = kLp[i].value;
    }

    chainsdp_problem_t *compressed = chainsdp_problem_create(basic);
    chainsdp_model_free(basic);
    return compressed;
}

/* Order-5/6 sparse coefficient blocks that exercise the selector-aware
 * Schur path.  Each local constraint row owns at most two matrix coordinates,
 * so the work model selects the direct formula. */
static inline chainsdp_problem_t *make_selector_problem()
{
    static const int kBlockDims[] = {5, 6};
    static const double kRhs[] = {1.0, -0.5, 0.75, 0.25, -0.3, 0.6};
    static const PsdEntry kPsd[] = {
        {0, 0, 0, 0, 1.00},
        {0, 0, 1, 0, 0.12},
        {1, 0, 1, 1, 0.90},
        {2, 0, 2, 0, -0.18},
        {2, 0, 4, 4, 0.55},
        {3, 0, 2, 2, 1.10},
        {4, 0, 4, 3, 0.16},
        {5, 0, 3, 3, 0.80},
        {5, 0, 2, 1, -0.11},

        {0, 1, 0, 0, 0.70},
        {1, 1, 2, 1, 0.14},
        {2, 1, 2, 2, 1.20},
        {2, 1, 5, 0, -0.09},
        {3, 1, 3, 3, 0.65},
        {4, 1, 4, 1, 0.13},
        {4, 1, 5, 5, 0.45},
        {5, 1, 4, 4, 0.95},
    };

    chainsdp_model_t *basic = static_cast<chainsdp_model_t *>(std::calloc(1, sizeof(chainsdp_model_t)));
    if (!basic)
        return nullptr;
    basic->num_constraints = (int)(sizeof(kRhs) / sizeof(kRhs[0]));
    basic->num_psd_blocks = (int)(sizeof(kBlockDims) / sizeof(kBlockDims[0]));
    basic->num_free = 0;
    basic->psd_constraint_nnz = (int)(sizeof(kPsd) / sizeof(kPsd[0]));
    basic->psd_block_orders = static_cast<int *>(std::malloc(sizeof(kBlockDims)));
    basic->right_hand_side = static_cast<double *>(std::malloc(sizeof(kRhs)));
    basic->psd_constraints =
        static_cast<chainsdp_psd_constraint_t *>(std::calloc(1, sizeof(chainsdp_psd_constraint_t)));
    if (!basic->psd_block_orders || !basic->right_hand_side || !basic->psd_constraints)
    {
        chainsdp_model_free(basic);
        return nullptr;
    }
    for (int i = 0; i < basic->num_psd_blocks; ++i)
        basic->psd_block_orders[i] = kBlockDims[i];
    for (int i = 0; i < basic->num_constraints; ++i)
        basic->right_hand_side[i] = kRhs[i];

    const size_t count = sizeof(kPsd) / sizeof(kPsd[0]);
    chainsdp_psd_constraint_t *psd = basic->psd_constraints;
    psd->constraint_ind = static_cast<int *>(std::malloc(count * sizeof(int)));
    psd->block_ind = static_cast<int *>(std::malloc(count * sizeof(int)));
    psd->row_ind = static_cast<int *>(std::malloc(count * sizeof(int)));
    psd->col_ind = static_cast<int *>(std::malloc(count * sizeof(int)));
    psd->val = static_cast<double *>(std::malloc(count * sizeof(double)));
    if (!psd->constraint_ind || !psd->block_ind || !psd->row_ind || !psd->col_ind || !psd->val)
    {
        chainsdp_model_free(basic);
        return nullptr;
    }
    for (size_t i = 0; i < count; ++i)
    {
        psd->constraint_ind[i] = kPsd[i].constraint;
        psd->block_ind[i] = kPsd[i].cone;
        psd->row_ind[i] = kPsd[i].row;
        psd->col_ind[i] = kPsd[i].col;
        psd->val[i] = kPsd[i].value;
    }

    chainsdp_problem_t *compressed = chainsdp_problem_create(basic);
    chainsdp_model_free(basic);
    return compressed;
}

/* A chain of equal blocks, for the assembly of a whole group at once. Constraint i joins the blocks i - 1 and i; the last
 * one touches every block, so that an entry of the Schur matrix sums a term of each. Full coefficient matrices of order
 * 6 go through dense products, those with two or three entries take the selector path. */
static inline chainsdp_problem_t *make_many_blocks_problem(int blocks, bool full, int order)
{
    std::vector<int> constraint, block, row, col;
    std::vector<double> value;
    const auto add = [&](int i, int k)
    {
        for (int c = 0; c < order; ++c)
            for (int r = c; r < order; ++r)
            {
                if (!full && (r + 7 * c + i) % 10 != 0)
                    continue;
                constraint.push_back(i);
                block.push_back(k);
                row.push_back(r);
                col.push_back(c);
                value.push_back(std::sin(1.0 + 3.0 * i + 5.0 * k + 7.0 * r + 11.0 * c));
            }
    };
    for (int i = 0; i <= blocks; ++i)
    {
        if (i > 0)
            add(i, i - 1);
        if (i < blocks)
            add(i, i);
    }
    for (int k = 0; k < blocks; ++k)
        add(blocks + 1, k);

    std::vector<int> orders(blocks, order);
    std::vector<double> rhs(blocks + 2, 1.0);
    chainsdp_psd_constraint_t psd = {constraint.data(), block.data(), row.data(), col.data(), value.data()};
    chainsdp_model_t model = {};
    model.psd_constraints = &psd;
    model.right_hand_side = rhs.data();
    model.psd_block_orders = orders.data();
    model.num_constraints = blocks + 2;
    model.num_psd_blocks = blocks;
    model.psd_constraint_nnz = (int)value.size();
    return chainsdp_problem_create(&model);
}

} // namespace chainsdp_gpu_test_fixture

#endif // CHAINSDP_GPU_TEST_FIXTURE_UTILS_CUH
