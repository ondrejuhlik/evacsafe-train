"""Feature engineering, hard filters and leakage-free splitting.

Turns unified_dataset.parquet into model-ready matrices.

Decisions that must not change without a measured reason:
  * Hard filters come from data_validation.TRAINING_HARD_FILTERS;
    thresholds are never restated here.
  * Splitting is GroupKFold by Scenario. A random split leaks
    between the 30 runs of one scenario.
  * Correlation pruning happens HERE, not in the feature design.
    The initial set in features_train.yaml is deliberately broad
    (68 candidates); the tunnel project pruned 32 raw columns to 23.
  * Stratified oversampling of congested scenarios is planned from
    the start, not as a later fix: narrow aisles make congestion the
    dominant regime for a train, and it was the known failure mode
    in the tunnel model (penalty > 200 s: 0.5 % of data, MAE 57 s,
    dominated by underestimation).

Status: SKELETON -- CLI, logging and step outline only. Implementation is
deliberately absent until the structure is approved (CONTEXT.md 7.7).
"""

from __future__ import annotations

import logging

from logging_setup import base_parser, log_run_header, resolve_paths, setup_logging

logger = logging.getLogger(__name__)

SCRIPT = "03_Build_Training_Data.py"


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument(
        "--corr-threshold",
        type=float,
        default=0.95,
        help="Drop one of each feature pair above this |correlation|.",
    )
    parser.add_argument(
        "--no-oversample",
        action="store_true",
        help="Disable stratified oversampling of congested scenarios.",
    )
    parser.add_argument(
        "--holdout-fraction",
        type=float,
        default=0.15,
        help="Scenario fraction held out entirely from CV.",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    paths = resolve_paths(args.config)

    # Steps:
    #  1. Load unified_dataset.parquet and the feature specification.
    #  2. Compute derived features, including the physical anchor
    #  3.    AnalyticalRSET (queueing term included).
    #  4. Apply data_validation.apply_training_hard_filters; keep the report.
    #  5. Set DoorStep to NaN where CountDoorsAvail == 1 (tunnel precedent).
    #  6. Prune correlated features; log every dropped pair and the reason.
    #  7. Hold out whole scenarios, then build GroupKFold folds by Scenario.
    #  8. Optionally oversample congested strata.
    #  9. Persist matrices, feature order and the filter/pruning report.

    logger.warning("Not implemented: %s", SCRIPT)

    raise NotImplementedError(
        f"{SCRIPT} is a skeleton; implement the steps outlined above."
    )


if __name__ == "__main__":
    raise SystemExit(main())
