"""Parse Pathfinder outputs into a unified dataset plus manifest.

Reads the raw per-run artefacts from 03_data/00_raw and produces
unified_dataset.parquet together with dataset_manifest.yaml.

Parsing notes carried over from the tunnel project (CONTEXT.md 5.3):
  * summary.txt Door Flow Rates uses CZECH DECIMAL COMMAS and door
    keys of the form 'Floor 0,0 m->DoorXX'.
  * Door availability is detected by the summary-based 'any run'
    rule (Total_Use > 0 in at least one of the runs); .pfd files do
    not expose availability in a parseable form.
  * s_doors.csv holds the per-door passage time series -- the source
    of the evacuation curve and a forensic tool.
  * Use openpyxl rather than pandas.read_excel where formatting or
    subscripted column names must survive.

Distances must be computed to USABLE doors only. The tunnel
equivalent of this bug contaminated ~67 % of rows before features.py
v5 introduced usable_exits(); see 00_publikace/code/features.py.

Status: SKELETON -- CLI, logging and step outline only. Implementation is
deliberately absent until the structure is approved (CONTEXT.md 7.7).
"""

from __future__ import annotations

import logging

from logging_setup import base_parser, log_run_header, resolve_paths, setup_logging

logger = logging.getLogger(__name__)

SCRIPT = "02_Dataset.py"


def build_parser():
    parser = base_parser(__doc__.strip().splitlines()[0])
    parser.add_argument(
        "--raw-dir",
        default=None,
        help="Override data.raw from paths.yaml.",
    )
    parser.add_argument(
        "--n-runs",
        type=int,
        default=30,
        help="Expected runs per scenario; mismatches are reported.",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    log_run_header(logger, SCRIPT, args)
    paths = resolve_paths(args.config)

    # Steps:
    #  1. Discover {sim}_{run}_dataset.csv / _summary.txt / _s_doors.csv sets.
    #  2. Parse summary.txt door flow rates (Czech decimal commas).
    #  3. Determine per-scenario door availability ('any run' rule).
    #  4. Parse occupant files into realized statistics (WS*, PreEvac*).
    #  5. Compute distances to USABLE doors only.
    #  6. Assemble the per-run frame; report runs missing or malformed.
    #  7. Write unified_dataset.parquet.
    #  8. Write dataset_manifest.yaml: ranges of every feature, run and
    #  9.    scenario counts, seeds, parser version -- also the provenance
    #  10.    table source.

    logger.warning("Not implemented: %s", SCRIPT)

    raise NotImplementedError(
        f"{SCRIPT} is a skeleton; implement the steps outlined above."
    )


if __name__ == "__main__":
    raise SystemExit(main())
