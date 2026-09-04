"""Load a released model and predict for a customer configuration.

The sold artefact is a GENERIC weight set. The geometry of a
concrete object arrives as an input configuration file supplied by
the customer, is validated against MODEL_VALIDITY_RANGES, and is
never used to fine-tune weights (CONTEXT.md 5.1).

Inputs are validated with mode='strict' by default: silently
extrapolating outside the trained domain is the failure mode that
matters in a safety application.

Status: SKELETON -- CLI, logging and step outline only. Implementation is
deliberately absent until the structure is approved (CONTEXT.md 7.7).
"""

from __future__ import annotations

import logging

from logging_setup import base_parser, log_run_header, resolve_paths, setup_logging

logger = logging.getLogger(__name__)

SCRIPT = "07_Inference.py"


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument(
        "--model",
        required=True,
        help="Released model under 02_model/release (with its manifest).",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Customer configuration file (geometry and occupancy).",
    )
    parser.add_argument(
        "--validation-mode",
        default="strict",
        choices=["strict", "warn", "silent"],
        help="Input validation strictness.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Where to write predictions; default is 04_results.",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    paths = resolve_paths(args.config)

    # Steps:
    #  1. Load the model and its manifest; refuse a model without one.
    #  2. Verify the manifest feature order against the payload.
    #  3. validate_inference_inputs(..., mode=args.validation_mode).
    #  4. Predict RSET, evacuation curve and per-door distribution.
    #  5. Export the scenario comparison table and the worst-case scenario.

    logger.warning("Not implemented: %s", SCRIPT)

    raise NotImplementedError(
        f"{SCRIPT} is a skeleton; implement the steps outlined above."
    )


if __name__ == "__main__":
    raise SystemExit(main())
