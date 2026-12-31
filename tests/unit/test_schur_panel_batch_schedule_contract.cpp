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

#include "schur_panel_batch_schedule.hpp"
#include <iostream>

int main()
{
    struct Edge
    {
        int source, target;
    };
    const std::vector<Edge> edges{{0, 2}, {1, 2}};
    if (!chainsdp::valid_panel_level_schedule(3, {0, 0, 1}, {0, 2, 3}, {1, 0, 2}, edges))
        return 8;
    if (chainsdp::valid_panel_level_schedule(3, {0, 0, 1}, {0, 2, 3}, {1, 1, 2}, edges))
        return 9;
    if (chainsdp::valid_panel_level_schedule(3, {0, 0, 1}, {0, 2, 3}, {3, 0, 2}, edges))
        return 10;
    if (chainsdp::valid_panel_level_schedule(3, {0, 0, 1}, {0, 4, 3}, {1, 0, 2}, edges))
        return 11;
    if (chainsdp::valid_panel_level_schedule(3, {0, 0, 0}, {0, 3}, {0, 1, 2}, edges))
        return 12;
    if (chainsdp::valid_panel_level_schedule(3, {0, 1, 0}, {0, 2, 3}, {0, 2, 1}, edges))
        return 13;
    if (chainsdp::valid_panel_level_schedule(3, {0, 0, 1}, {0, 2, 3}, {-1, 0, 2}, edges))
        return 14;
    std::cout << "panel level schedules are validated\n";
    return 0;
}
