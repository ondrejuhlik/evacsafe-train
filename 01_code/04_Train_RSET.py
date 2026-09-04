"""Train the scalar RSET model (PyTorch MLP and GBM).

Both frameworks are first-class here. In the tunnel project
gradient boosting beat the MLP on scalar targets measurably, so
XGBoost/LightGBM are not a baseline to be discarded -- whichever
wins is promoted, and both formats are versioned
(.pth, .ubj, .txt) under 02_model/release.

Prediction is per-run with aggregation to scenario (Approach B),
which beat direct per-scenario prediction.

Promotion to release/ happens only if release_gates in
train_rset.yaml are met, and only via tools/register_model.py so
the .pth never lands in git without its manifest.

Status: SKELETON -- CLI, logging and step outline only. Implementation is
deliberately absent until the structure is approved (CONTEXT.md 7.7).
"""

from __future__ import annotations

import logging

from logging_setup import base_parser, log_run_header, resolve_paths, setup_logging

logger = logging.getLogger(__name__)

SCRIPT = "04_Train_RSET.py"


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument(
        "--hyperparams",
        default="config/train_rset.yaml",
        help="Hyperparameter configuration.",
    )
    parser.add_argument(
        "--models",
        default="mlp,xgboost,lightgbm",
        help="Comma-separated subset of models to train.",
    )
    parser.add_argument(
        "--autocommit",
        action="store_true",
        help="On passing release_gates, promote to release/, write the "
             "manifest and git-commit. Off by default.",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    paths = resolve_paths(args.config)

    # Steps:
    #  1. Load matrices and folds from 03_Build_Training_Data.py.
    #  2. Train each enabled model over the GroupKFold folds.
    #  3. Aggregate per-run predictions to scenario level (Approach B).
    #  4. Evaluate on the untouched held-out scenarios.
    #  5. Write checkpoints to 02_model/checkpoints (git-ignored).
    #  6. If --autocommit and release_gates pass: promote via
    #  7.    tools/register_model.py.

    logger.warning("Not implemented: %s", SCRIPT)

    raise NotImplementedError(
        f"{SCRIPT} is a skeleton; implement the steps outlined above."
    )


if __name__ == "__main__":
    raise SystemExit(main())
