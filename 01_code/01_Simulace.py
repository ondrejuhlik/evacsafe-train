"""Generate and batch-run Pathfinder evacuation scenarios.

Draws scenario parameters from the ranges declared in
config/features_train.yaml, writes one .pfd per scenario and runs
N_RUNS_PER_SCENARIO stochastic repetitions of each.

RNG (CONTEXT.md 5.2): MT19937 for parametric variates, PCG64 for
door placement. Both seeds are logged so a batch is reproducible.

Parameter ranges come from standards and public datasheets only --
never from customer CAD (CONTEXT.md 5.1, hard rule).

Status: SKELETON -- CLI, logging and step outline only. Implementation is
deliberately absent until the structure is approved (CONTEXT.md 7.7).
"""

from __future__ import annotations

import logging

from logging_setup import base_parser, log_run_header, resolve_paths, setup_logging

logger = logging.getLogger(__name__)

SCRIPT = "01_Simulace.py"


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument(
        "--n-scenarios",
        type=int,
        default=1000,
        help="Number of scenarios to generate.",
    )
    parser.add_argument(
        "--n-runs",
        type=int,
        default=30,
        help="Stochastic runs per scenario (tunnel precedent: 30).",
    )
    parser.add_argument(
        "--egress-mode",
        default="all",
        help="Restrict generation to one EgressMode level, or 'all'.",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    paths = resolve_paths(args.config)

    # Steps:
    #  1. Load parameter ranges via data_validation.MODEL_VALIDITY_RANGES.
    #  2. Draw scenario parameter sets (MT19937) and door layouts (PCG64).
    #  3. Reject parameter sets that violate geometric consistency
    #  4.    (e.g. CountDoorsAvail > CountDoorsTotal).
    #  5. Emit one .pfd per scenario from the template geometry.
    #  6. Launch Pathfinder per run; collect exit codes and timings.
    #  7. Write a generation log (scenario id -> parameters -> seed) that
    #  8.    02_Dataset.py can join against.

    logger.warning("Not implemented: %s", SCRIPT)

    raise NotImplementedError(
        f"{SCRIPT} is a skeleton; implement the steps outlined above."
    )


if __name__ == "__main__":
    raise SystemExit(main())
