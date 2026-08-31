"""Small command-line entry point for running saved preparation recipes."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from plant_energy_modeler import __version__
from plant_energy_modeler.config import load_recipe
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.project import prepare


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="plant-energy-modeler")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare", help="prepare hourly or daily MWh data")
    prepare_parser.add_argument(
        "--config", required=True, type=Path, help="recipe or prior manifest JSON"
    )
    prepare_parser.add_argument(
        "--output", required=True, type=Path, help="artifact output directory"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        recipe = load_recipe(args.config.resolve())
        run = prepare(recipe, args.output)
    except PlantEnergyModelerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Prepared {len(run.prepared)} {recipe.aggregation.frequency.value} period(s).")
    print(
        f"Energy: {run.prepared['target_energy_mwh'].sum(min_count=1):.6g} MWh; "
        f"incomplete: {run.quality.incomplete_periods_before_drop}; "
        f"warnings: {len(run.quality.warnings)}."
    )
    if run.artifacts is not None:
        print(f"Artifacts: {run.artifacts.output_directory}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
