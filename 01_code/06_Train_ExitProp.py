"""Train the per-door occupant distribution (row-per-exit).

Architecture, not a detail: ONE ROW PER DOOR, never a fixed-slot
multi-output head. Fixed slots introduce slot-ordering bias and
padding sparsity; row-per-exit has neither, and it generalises to a
train with a different number of doors than any training scenario.

Feeds the MVP outputs 'distribution across exits' and 'queue
localisation'.

Status: SKELETON -- CLI, logging and step outline only. Implementation is
deliberately absent until the structure is approved (CONTEXT.md 7.7).
"""

from __future__ import annotations

import logging

from logging_setup import base_parser, log_run_header, resolve_paths, setup_logging

logger = logging.getLogger(__name__)

SCRIPT = "06_Train_ExitProp.py"


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument(
        "--normalise",
        action="store_true",
        default=True,
        help="Renormalise per-scenario predictions to sum to 1.",
    )
    parser.add_argument(
        "--autocommit",
        action="store_true",
        help="Promote to release/ on passing gates. Off by default.",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    paths = resolve_paths(args.config)

    # Steps:
    #  1. Explode the per-run frame to one row per (run, door).
    #  2. Attach door-local features (width, position, distance percentiles).
    #  3. Train the share regressor; keep scenario grouping intact.
    #  4. Renormalise per scenario and report the pre-normalisation drift.
    #  5. Evaluate against observed Total_Use shares from summary.txt.

    logger.warning("Not implemented: %s", SCRIPT)

    raise NotImplementedError(
        f"{SCRIPT} is a skeleton; implement the steps outlined above."
    )


if __name__ == "__main__":
    raise SystemExit(main())
