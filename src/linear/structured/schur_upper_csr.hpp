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

namespace chainsdp
{

/* Position of the first entry of row `row` that breaks sorted upper CSR (columns
 * strictly increasing within [row, n)), or `end` when the row is valid. The row
 * holds positions [begin, end) of col_ind; when valid, it has its diagonal
 * exactly when begin < end and col_ind[begin] == row. */
inline int upper_csr_row_violation(const int *col_ind, int begin, int end, int row, int n)
{
    int previous = row - 1;
    for (int position = begin; position < end; ++position)
    {
        const int column = col_ind[position];
        if (column < row || column >= n || column <= previous)
            return position;
        previous = column;
    }
    return end;
}

} /* namespace chainsdp */
