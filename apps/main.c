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

#include "options.h"
#include "parameters.h"
#include "utils.h"
#include <chainsdp/io.h>
#include <chainsdp/problem.h>
#include <chainsdp/solver.h>
#include <errno.h>
#include <getopt.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Exit status when the point does not meet the tolerance. */
enum
{
    EXIT_NOT_MET = 2
};

/* The literal of a parameters.h macro, as text. */
#define CLI_TEXT_(value) #value
#define CLI_TEXT(value) CLI_TEXT_(value)

static void print_usage(const char *prog_name)
{
    printf("========================================================================\n");
    printf("  ChainSDP, an interior-point solver for semidefinite programs\n");
    printf("========================================================================\n");
    printf("Usage: %s -f <path> [OPTIONS]\n\n", prog_name);
    printf("Input:\n");
    printf("  -f, --file <path>       Problem file: .npz (ChainSDP model), .dat-s or .dat-s.gz (SDPA),\n");
    printf("                          .mat (SDPT3 or SeDuMi)\n\n");
    printf("Solver:\n");
    printf("  -e, --eps <float>       Tolerance of the relative errors on the problem. Default %s\n",
           CLI_TEXT(CHAINSDP_DEFAULT_EPS));
    printf("  -i, --iters <int>       Iteration limit. Default %d\n", CHAINSDP_DEFAULT_ITERATION_LIMIT);
    printf("  -t, --time <float>      Time limit in seconds; 0 for none. Default %g\n", CHAINSDP_DEFAULT_TIME_LIMIT);
    printf("  -v, --verbose <int>     0 silent, 1 summary, 2 iterations, 3 debug. Default %d\n",
           CHAINSDP_DEFAULT_VERBOSE);
    printf("  -o, --output <path>     Write the NPZ solution (X, x_lin, y, s) with its status,\n");
    printf("                          iterations, objectives, errors and times\n\n");
    printf("The structure of the problem chooses the rest; these options fix a choice:\n");
    printf("  -g, --gpu               Solve on the GPU\n");
    printf("      --cpu               Solve on the CPU\n");
    printf("      --presolve <mode>   auto, spruce or off. Default auto\n");
    printf("      --schur <solver>    Solver of the Schur complement system: auto; direct;\n");
    printf("                          on the GPU and with the stage labels of the model also\n");
    printf("                          stage (stage interiors first, then the chain of their\n");
    printf("                          interfaces). Default auto\n");
    printf("  -S, --stage-schur       The same as --schur stage\n\n");
    printf("  -h, --help              Print this message and exit\n");
    printf("      --version           Print the version and exit\n\n");
    printf("Exit status: 0 when the point meets the tolerance, 2 when it does not, 1 on an error.\n");
    printf("========================================================================\n");
}

typedef struct
{
    const char *filename;
    const char *output_path; /* -o: NPZ solution file */
    chainsdp_parameters_t params;
} cli_config_t;

static int parse_double_argument(const char *text, double *value)
{
    char *end = NULL;
    errno = 0;
    double parsed = strtod(text, &end);
    if (errno == ERANGE || end == text || *end != '\0' || !isfinite(parsed))
        return 0;
    *value = parsed;
    return 1;
}

static int parse_int_argument(const char *text, int *value)
{
    char *end = NULL;
    errno = 0;
    long parsed = strtol(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0' || parsed < INT_MIN || parsed > INT_MAX)
        return 0;
    *value = (int)parsed;
    return 1;
}

static int parse_schur_argument(const char *text, chainsdp_schur_solver_t *value)
{
    if (strcmp(text, "auto") == 0)
        *value = CHAINSDP_SCHUR_AUTO;
    else if (strcmp(text, "direct") == 0)
        *value = CHAINSDP_SCHUR_DIRECT;
    else if (strcmp(text, "stage") == 0)
        *value = CHAINSDP_SCHUR_STAGE;
    else
        return 0;
    return 1;
}

static int parse_presolve_argument(const char *text, chainsdp_presolve_t *value)
{
    if (strcmp(text, "auto") == 0)
        *value = CHAINSDP_PRESOLVE_AUTO;
    else if (strcmp(text, "spruce") == 0)
        *value = CHAINSDP_PRESOLVE_ON;
    else if (strcmp(text, "off") == 0)
        *value = CHAINSDP_PRESOLVE_OFF;
    else
        return 0;
    return 1;
}

static int parse_arguments(int argc, char *argv[], cli_config_t *cfg)
{
    enum
    {
        OPTION_CPU = 1000, /* past the characters of the short options */
        OPTION_PRESOLVE,
        OPTION_SCHUR,
        OPTION_VERSION
    };
    struct option long_options[] = {{"file", required_argument, 0, 'f'},
                                    {"eps", required_argument, 0, 'e'},
                                    {"iters", required_argument, 0, 'i'},
                                    {"time", required_argument, 0, 't'},
                                    {"verbose", required_argument, 0, 'v'},
                                    {"gpu", no_argument, 0, 'g'},
                                    {"cpu", no_argument, 0, OPTION_CPU},
                                    {"output", required_argument, 0, 'o'},
                                    {"stage-schur", no_argument, 0, 'S'},
                                    {"help", no_argument, 0, 'h'},
                                    {"version", no_argument, 0, OPTION_VERSION},
                                    {"presolve", required_argument, 0, OPTION_PRESOLVE},
                                    {"schur", required_argument, 0, OPTION_SCHUR},
                                    {0, 0, 0, 0}};

    int opt, option_index = 0;
    while ((opt = getopt_long(argc, argv, "f:e:i:t:v:go:Sh", long_options, &option_index)) != -1)
    {
        switch (opt)
        {
            case 'f':
                cfg->filename = optarg;
                break;
            case 'g':
                cfg->params.backend = CHAINSDP_BACKEND_GPU;
                break;
            case OPTION_CPU:
                cfg->params.backend = CHAINSDP_BACKEND_CPU;
                break;
            case 'S':
                cfg->params.schur_solver = CHAINSDP_SCHUR_STAGE;
                break;
            case 'o':
                cfg->output_path = optarg;
                break;
            case 'e':
            {
                double eps = 0.0;
                if (!parse_double_argument(optarg, &eps) || !(eps > 0.0))
                {
                    fprintf(stderr, "[cli] error: --eps must be a finite positive number\n");
                    return 1;
                }
                cfg->params.termination.eps_feasible_relative = eps;
                cfg->params.termination.eps_optimal_relative = eps;
                break;
            }
            case 'i':
            {
                int iters = 0;
                if (!parse_int_argument(optarg, &iters) || iters <= 0)
                {
                    fprintf(stderr, "[cli] error: --iters must be a positive integer\n");
                    return 1;
                }
                cfg->params.termination.iteration_limit = iters;
                break;
            }
            case 't':
            {
                double limit = 0.0;
                if (!parse_double_argument(optarg, &limit) || limit < 0.0)
                {
                    fprintf(stderr, "[cli] error: --time must be a finite non-negative number\n");
                    return 1;
                }
                cfg->params.termination.time_sec_limit = limit;
                break;
            }
            case 'v':
            {
                int verbose = 0;
                if (!parse_int_argument(optarg, &verbose) || verbose < 0 || verbose > 3)
                {
                    fprintf(stderr, "[cli] error: --verbose must be an integer in [0, 3]\n");
                    return 1;
                }
                cfg->params.verbose = verbose;
                g_log_verbose = cfg->params.verbose;
                break;
            }
            case OPTION_PRESOLVE:
                if (!parse_presolve_argument(optarg, &cfg->params.presolve))
                {
                    fprintf(stderr, "[cli] error: --presolve accepts auto, spruce or off\n");
                    return 1;
                }
                break;
            case OPTION_SCHUR:
                if (!parse_schur_argument(optarg, &cfg->params.schur_solver))
                {
                    fprintf(stderr, "[cli] error: --schur accepts auto, direct or stage\n");
                    return 1;
                }
                break;
            case 'h':
                print_usage(argv[0]);
                return 2;
            case OPTION_VERSION:
                printf("ChainSDP %s\n", CHAINSDP_VERSION);
                return 2;
            default:
                print_usage(argv[0]);
                return 1;
        }
    }

    if (!cfg->filename)
    {
        fprintf(stderr, "[cli] error: -f <path> is required\n");
        print_usage(argv[0]);
        return 1;
    }
    return 0;
}

int main(int argc, char *argv[])
{
    cli_config_t cfg = {NULL, NULL, {0}};
    if (chainsdp_parameters_init(&cfg.params, sizeof(cfg.params)) != 0)
    {
        fprintf(stderr, "[cli] error: could not initialize the solver parameters\n");
        return EXIT_FAILURE;
    }
    g_log_verbose = cfg.params.verbose;

    int parse_rc = parse_arguments(argc, argv, &cfg);
    if (parse_rc != 0)
        return parse_rc == 2 ? EXIT_SUCCESS : EXIT_FAILURE;

    if (LOG_V(1))
    {
        (void)chainsdp_options_check_environment(stderr);
        printf("========================================================================\n");
        printf("  ChainSDP — input: %s\n", cfg.filename);
        printf("========================================================================\n");
    }
    print_parameters_section(&cfg.params, 2);

    chainsdp_model_t *input = chainsdp_model_read(cfg.filename);
    if (!input)
    {
        fprintf(stderr, "[cli] error: could not read %s\n", cfg.filename);
        return EXIT_FAILURE;
    }
    chainsdp_problem_t *prob = chainsdp_problem_create(input);
    chainsdp_model_free(input);
    if (!prob)
    {
        fprintf(stderr, "[cli] error: the model in %s is invalid\n", cfg.filename);
        return EXIT_FAILURE;
    }
    print_problem_statistics_section(prob, 2);

    chainsdp_result_t *result = chainsdp_solve(prob, &cfg.params);
    if (!result)
    {
        fprintf(stderr, "[cli] error: the solver returned no result\n");
        chainsdp_problem_free(prob);
        return EXIT_FAILURE;
    }
    print_optimization_footer(result, 1);
    int exit_status = result->status == CHAINSDP_STATUS_OPTIMAL ? EXIT_SUCCESS : EXIT_NOT_MET;
    if (cfg.output_path)
    {
        const int rc = chainsdp_write_solution(cfg.output_path, result, prob);
        if (rc != 0)
        {
            fprintf(stderr, "[cli] error: could not write the solution to %s (rc=%d)\n", cfg.output_path, rc);
            exit_status = EXIT_FAILURE;
        }
        else if (LOG_V(1))
            fprintf(stderr, "[cli] solution written to %s\n", cfg.output_path);
    }
    chainsdp_result_free(result);
    chainsdp_problem_free(prob);
    return exit_status;
}
