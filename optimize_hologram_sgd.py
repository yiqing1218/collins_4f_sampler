"""Command-line entry point for phase-only SGD hologram optimization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.optimization import run_hologram_optimization


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Optimize a phase-only hologram with either real-image ASM or "
            "eyepiece-and-fixed-pupil apparent-virtual-image propagation."
        )
    )
    parser.add_argument("--config", required=True, help="UTF-8 JSON optimization configuration")
    parser.add_argument("--out", required=True, help="output directory")
    args = parser.parse_args()

    config_path = Path(args.config)
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    summary = run_hologram_optimization(config, Path(args.out))
    print("\nOptimization finished.")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
