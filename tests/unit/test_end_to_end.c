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

#include <chainsdp/chainsdp.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The archive is stored uncompressed, so its status entry holds the string verbatim. */
/* Whether a file holds a text in Unicode characters of four bytes, those of NumPy. */
static int file_contains(const char *path, const char *text)
{
    FILE *stream = fopen(path, "rb");
    if (!stream)
        return 0;
    const long size = fseek(stream, 0, SEEK_END) == 0 ? ftell(stream) : -1;
    char *bytes = size > 0 ? (char *)malloc((size_t)size) : NULL;
    const int read_ok =
        bytes && fseek(stream, 0, SEEK_SET) == 0 && fread(bytes, 1, (size_t)size, stream) == (size_t)size;
    fclose(stream);
    const long length = 4 * (long)strlen(text);
    int found = 0;
    for (long i = 0; read_ok && !found && i + length <= size; ++i)
    {
        found = 1;
        for (long j = 0; found && j < length; ++j)
            found = bytes[i + j] == (j % 4 ? '\0' : text[j / 4]);
    }
    free(bytes);
    return found;
}

int main(int argc, char **argv)
{
    char *end = NULL;
    const double expected = argc == 4 ? strtod(argv[3], &end) : NAN;
    if (argc != 4 || *end != '\0' || !isfinite(expected))
    {
        fprintf(stderr, "usage: %s FIXTURE OUTPUT OBJECTIVE\n", argv[0]);
        return EXIT_FAILURE;
    }
    const double tolerance = 1e-6 * fmax(1.0, fabs(expected));

    int status = EXIT_FAILURE;
    chainsdp_model_t *input = NULL;
    chainsdp_problem_t *problem = NULL;
    chainsdp_result_t *result = NULL;

    input = chainsdp_model_read(argv[1]);
    if (!input)
    {
        fprintf(stderr, "failed to parse fixture: %s\n", argv[1]);
        goto cleanup;
    }

    problem = chainsdp_problem_create(input);
    if (!problem)
    {
        fprintf(stderr, "failed to compress fixture\n");
        goto cleanup;
    }

    chainsdp_parameters_t parameters;
    if (chainsdp_parameters_init(&parameters, sizeof(parameters)) != 0)
    {
        fprintf(stderr, "failed to initialize solver parameters\n");
        goto cleanup;
    }
    parameters.verbose = 0;
    parameters.termination.eps_feasible_relative = 1e-8;
    parameters.termination.eps_optimal_relative = 1e-8;
    parameters.termination.iteration_limit = 60;

    result = chainsdp_solve(problem, &parameters);
    if (!result)
    {
        fprintf(stderr, "solver returned no result\n");
        goto cleanup;
    }
    if (result->status != CHAINSDP_STATUS_OPTIMAL)
    {
        fprintf(stderr, "unexpected termination: %s\n", chainsdp_status_string(result->status));
        goto cleanup;
    }
    if (fabs(result->primal_objective_value - expected) > tolerance ||
        fabs(result->dual_objective_value - expected) > tolerance)
    {
        fprintf(stderr,
                "unexpected objectives: primal=%.17g dual=%.17g, expected %.17g\n",
                result->primal_objective_value,
                result->dual_objective_value,
                expected);
        goto cleanup;
    }
    if (chainsdp_write_solution(argv[2], result, problem) != 0 ||
        !file_contains(argv[2], chainsdp_status_string(result->status)))
    {
        fprintf(stderr, "failed to write solution archive: %s\n", argv[2]);
        goto cleanup;
    }

    status = EXIT_SUCCESS;

cleanup:
    remove(argv[2]);
    chainsdp_result_free(result);
    chainsdp_problem_free(problem);
    chainsdp_model_free(input);
    return status;
}
