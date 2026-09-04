"""SHAP interpretability for a released model, without retraining.

Interpretability is a deliverable here, not a diagnostic luxury:
it is what answers the 'black box' objection to using a surrogate
in a safety application.

Reading caveat carried over from the tunnel project: the analytical
baseline feature looks marginalised in SHAP output because the
model reconstructs it from its constituent features. Do not read
that as the physical anchor being unimportant.

Status: SKELETON -- CLI, logging and step outline only. Implementation is
deliberately absent until the structure is approved (CONTEXT.md 7.7).
"""

from __future__ import annotations

import logging

from logging_setup import base_parser, log_run_header, resolve_paths, setup_logging

logger = logging.getLogger(__name__)

SCRIPT = "09_SHAP_from_pretrained.py"


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument(
        "--model",
        required=True,
        help="Released model to explain.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=2000,
        help="Background sample size for the explainer.",
    )
    parser.add_argument(
        "--group-anchor",
        action="store_true",
        help="Report AnalyticalRSET together with its constituent "
             "features to avoid the marginalisation artefact.",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    paths = resolve_paths(args.config)

    # Steps:
    #  1. Load the released model and its manifest feature order.
    #  2. Build the background sample from training data only.
    #  3. Compute SHAP values (TreeExplainer for GBM, Deep/Kernel for MLP).
    #  4. Emit beeswarm and dependence plots for the main drivers.
    #  5. If --group-anchor: also report the anchor's grouped contribution.

    logger.warning("Not implemented: %s", SCRIPT)

    raise NotImplementedError(
        f"{SCRIPT} is a skeleton; implement the steps outlined above."
    )


if __name__ == "__main__":
    raise SystemExit(main())
