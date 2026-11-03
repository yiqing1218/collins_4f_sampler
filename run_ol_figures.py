"""Run only the experiments needed for OL figures 2, 3, and 4."""

import argparse
import json
from pathlib import Path

from src.paper_experiments import run_experiments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/ol_figures_demo.json", help="UTF-8 experiment JSON"
    )
    parser.add_argument(
        "--out", default="outputs/ol_figures_demo", help="fresh output directory"
    )
    parser.add_argument(
        "--figures", nargs="+", type=int, choices=[2, 3, 4], default=None
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="render existing raw results without optimization",
    )
    parser.add_argument(
        "--check-padding",
        type=int,
        help="re-evaluate an existing run on a larger full-ASM padding factor",
    )
    args = parser.parse_args()
    root = Path(args.out)
    if args.check_padding is not None:
        if args.plot_only:
            parser.error("--plot-only and --check-padding cannot be combined")
        from src.paper_validation import check_padding_convergence

        report = check_padding_convergence(root, reference_padding=args.check_padding)
        print(json.dumps(report, indent=2, ensure_ascii=False))
    elif args.plot_only:
        from src.paper_plotting import render_figures

        cfg = json.loads((root / "config_used.json").read_text(encoding="utf-8"))
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        render_figures(root, cfg, args.figures or manifest["figures"])
    else:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        manifest = run_experiments(cfg, root, figures=args.figures or [2, 3, 4])
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"Results: {root.resolve()}")


if __name__ == "__main__":
    main()
