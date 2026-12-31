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

#include <cstddef>
#include <vector>

namespace chainsdp
{

template <class Update>
inline bool valid_panel_level_schedule(int count,
                                       const std::vector<int> &node_levels,
                                       const std::vector<int> &offsets,
                                       const std::vector<int> &nodes,
                                       const std::vector<Update> &updates)
{
    if (count <= 0 || node_levels.size() != static_cast<std::size_t>(count) ||
        nodes.size() != static_cast<std::size_t>(count) || offsets.size() < 2 || offsets.front() != 0 ||
        offsets.back() != count)
        return false;
    std::vector<unsigned char> seen(static_cast<std::size_t>(count), 0);
    for (std::size_t level = 0; level + 1 < offsets.size(); ++level)
    {
        if (offsets[level] < 0 || offsets[level] > offsets[level + 1] || offsets[level + 1] > count)
            return false;
        for (int p = offsets[level]; p < offsets[level + 1]; ++p)
        {
            const int node = nodes[p];
            if (node < 0 || node >= count || seen[node]++ || node_levels[node] != static_cast<int>(level))
                return false;
        }
    }
    for (const auto &update : updates)
        if (update.source < 0 || update.target < 0 || update.source >= count || update.target >= count ||
            update.source >= update.target || node_levels[update.source] >= node_levels[update.target])
            return false;
    return true;
}

} /* namespace chainsdp */
