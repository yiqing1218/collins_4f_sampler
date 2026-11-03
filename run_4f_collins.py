from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.pipeline import run_simulation


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Sample an ideal 4F system with Collins/LCT, with optional virtual-image "
            "back propagation, movable circular aperture, and ASM reference comparison."
        )
    )
    parser.add_argument("--config", default="configs/default.json", help="JSON configuration file")
    parser.add_argument("--out", default="outputs/default", help="output directory")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    engine = cfg.get("propagation_engine", "sequential")
    if engine == "sequential":
        from src.sequential import run_sequential
        summary = run_sequential(cfg, Path(args.out))
    elif engine == "legacy_collins":
        summary = run_simulation(cfg, Path(args.out))
    else:
        raise ValueError("propagation_engine must be sequential or legacy_collins")
    print("\nFinished.")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
