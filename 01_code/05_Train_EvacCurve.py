"""Train the evacuation curve model (persons evacuated over time).

Sequential model over the per-door passage time series from
s_doors.csv. PyTorch throughout -- a curve is not a scalar and the
GBM baseline does not apply.

The curve is one of the MVP deliverables in the customer
requirement catalogue, alongside RSET and the exit distribution.

Status: SKELETON -- CLI, logging and step outline only. Implementation is
deliberately absent until the structure is approved (CONTEXT.md 7.7).
"""

from __future__ import annotations

import logging

from logging_setup import base_parser, log_run_header, resolve_paths, setup_logging

logger = logging.getLogger(__name__)

SCRIPT = "05_Train_EvacCurve.py"


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument(
        "--time-grid",
        type=float,
        default=5.0,
        help="Resampling interval of the target curve [s].",
    )
    parser.add_argument(
        "--architecture",
        default="gru",
        choices=["gru", "lstm", "tcn"],
        help="Sequence model family.",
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
    #  1. Build target curves from s_doors.csv on a common time grid.
    #  2. Enforce monotonicity of the cumulative curve; report violations.
    #  3. Train the sequence model with GroupKFold by Scenario.
    #  4. Evaluate curve-shape error separately from endpoint (RSET) error.
    #  5. Checkpoint; promote only via tools/register_model.py.

    logger.warning("Not implemented: %s", SCRIPT)

    raise NotImplementedError(
        f"{SCRIPT} is a skeleton; implement the steps outlined above."
    )


if __name__ == "__main__":
    raise SystemExit(main())
