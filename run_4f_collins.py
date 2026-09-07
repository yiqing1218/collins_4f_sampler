from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.pipeline import run_simulation


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Sample 21 equally spaced planes through an ideal 4F system using "
            "the Collins/LCT integral with natural physical output sampling."
        )
    )
    parser.add_argument("--config", default="configs/default.json", help="JSON configuration file")
    parser.add_argument("--out", default="outputs/default", help="output directory")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    summary = run_simulation(cfg, Path(args.out))
    print("\nFinished.")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
