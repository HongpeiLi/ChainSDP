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
#include <math.h>
#if defined(__CUDACC__)
#define CHAINSDP_SOC_STEP_HD __host__ __device__
#else
#define CHAINSDP_SOC_STEP_HD
#endif

/* Boundary of c+b*alpha+a*alpha^2 >= 0 together with x0+alpha*d0>0.
 * x and d must first share one positive normalization. Absolute coefficient
 * thresholds are not invariant under rescaling a conic primal/dual point. */
CHAINSDP_SOC_STEP_HD static inline double
chainsdp_gpu_soc_step_boundary_v1(double a, double b, double c, double x0, double d0)
{
    const double infinity_bound = 1e30;
    if (!(a == a && b == b && c == c && x0 == x0 && d0 == d0) || fabs(a) == INFINITY || fabs(b) == INFINITY ||
        fabs(c) == INFINITY || fabs(x0) == INFINITY || fabs(d0) == INFINITY || !(x0 > 0.0) || !(c > 0.0))
        return 0.0;
    double bound = infinity_bound;
    if (a == 0.0)
    {
        if (b < 0.0)
        {
            const double root = -c / b;
            if (root > 0.0 && root < bound)
                bound = root;
        }
    }
    else
    {
        const double discriminant = fma(-4.0 * a, c, b * b);
        if (discriminant >= 0.0)
        {
            const double q = -0.5 * (b + copysign(sqrt(discriminant), b));
            const double first = q / a;
            if (first > 0.0 && first < bound)
                bound = first;
            if (q != 0.0)
            {
                const double second = c / q;
                if (second > 0.0 && second < bound)
                    bound = second;
            }
        }
    }
    if (d0 < 0.0)
    {
        const double head = -x0 / d0;
        if (head > 0.0 && head < bound)
            bound = head;
    }
    return bound;
}

#undef CHAINSDP_SOC_STEP_HD
