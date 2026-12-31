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

#include "parameters.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <thread>
#include <vector>

namespace chainsdp
{
namespace setup_parallel_detail
{

/* At most CHAINSDP_STAGE_SETUP_THREADS CPU workers, including the caller. Each item
 * owns its output slot; exceptions are rethrown in item order after every
 * worker has joined.
 * The worker index permits bounded private scratch without cross-item races. */
inline int worker_count(std::size_t count)
{
    return static_cast<int>(std::min<std::size_t>(count, CHAINSDP_STAGE_SETUP_THREADS));
}

template <typename Function> inline void for_each(std::size_t count, Function &&function)
{
    const int workers_count = worker_count(count);
    if (workers_count <= 1)
    {
        for (std::size_t item = 0; item < count; ++item)
            function(0, item);
        return;
    }
    std::atomic<std::size_t> next{0};
    std::vector<std::exception_ptr> failures(count);
    auto run = [&](int worker)
    {
        for (;;)
        {
            const std::size_t item = next.fetch_add(1, std::memory_order_relaxed);
            if (item >= count)
                return;
            try
            {
                function(worker, item);
            }
            catch (...)
            {
                failures[item] = std::current_exception();
            }
        }
    };
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(workers_count - 1));
    try
    {
        for (int worker = 1; worker < workers_count; ++worker)
            workers.emplace_back(run, worker);
    }
    catch (...)
    {
        for (auto &worker : workers)
            worker.join();
        throw;
    }
    run(0);
    for (auto &worker : workers)
        worker.join();
    for (const auto &failure : failures)
    {
        if (failure)
            std::rethrow_exception(failure);
    }
}

} /* namespace setup_parallel_detail */
} /* namespace chainsdp */
