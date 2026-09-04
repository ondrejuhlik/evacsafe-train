"""Metrics, density scatter and residual diagnostics.

Produces the figures and tables that decide whether a checkpoint
may be promoted to release/.

Report the known failure mode explicitly rather than letting an
aggregate metric hide it: in the tunnel model, scenarios with a
congestion penalty above 200 s were 0.5 % of the data at MAE 57 s,
dominated by underestimation. Underestimating evacuation time is
the dangerous direction, so residuals are reported signed.

Plotting note (CONTEXT.md 5.3): subscripts in column names do not
survive pandas.read_excel; convert to matplotlib mathtext with the
regex ^(.+?)(max|min|mean|std)$.

Status: SKELETON -- CLI, logging and step outline only. Implementation is
deliberately absent until the structure is approved (CONTEXT.md 7.7).
"""

from __future__ import annotations

import logging

from logging_setup import base_parser, log_run_header, resolve_paths, setup_logging

logger = logging.getLogger(__name__)

SCRIPT = "08_Diagnostics.py"


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument(
        "--model",
        required=True,
        help="Model to diagnose.",
    )
    parser.add_argument(
        "--congestion-threshold",
        type=float,
        default=200.0,
        help="CongestionPenalty [s] above which the stratum is "
             "reported separately.",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    paths = resolve_paths(args.config)

    # Steps:
    #  1. Load predictions and truth for the held-out scenarios.
    #  2. Global metrics: R2, MAE, MAPE, signed bias.
    #  3. Per-stratum metrics by CongestionPenalty bin.
    #  4. Density scatter of predicted vs. true RSET.
    #  5. Signed residual plots against the main drivers.
    #  6. Write a promotion verdict against release_gates.

    logger.warning("Not implemented: %s", SCRIPT)

    raise NotImplementedError(
        f"{SCRIPT} is a skeleton; implement the steps outlined above."
    )


if __name__ == "__main__":
    raise SystemExit(main())
