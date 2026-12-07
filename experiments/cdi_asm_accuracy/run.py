"""Reproducible CDI–ASM study entry point."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(HERE / "src"), str(HERE / "tests")]

from propagation_run import run_checks, run_propagation  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=(
            "check",
            "propagation",
            "optimization",
            "evaluate",
            "diagnostics",
            "plot",
            "all",
        ),
        default="all",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--output", type=Path, default=HERE / "outputs")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    raw = args.config.read_bytes()
    cfg = yaml.safe_load(raw)
    config_hash = hashlib.sha256(raw).hexdigest()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (
        args.stage in ("all", "optimization")
        and not args.resume
        and any((out / "checkpoints").glob("*.pt"))
    ):
        parser.error(
            "Existing experiment checkpoints. Use --resume or a new --output directory."
        )
    snapshot = out / "config_used.yaml"
    if snapshot.exists() and snapshot.read_bytes() != raw:
        parser.error("Output has a different config. Use a new --output directory.")
    snapshot.write_bytes(raw)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested and unavailable")
    if device.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    torch.backends.cuda.matmul.allow_tf32 = False
    info = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        device=args.device,
        gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
    )
    from importlib.metadata import version

    info["packages"] = {
        name: version(name) for name in ("numpy", "scipy", "matplotlib", "PyYAML")
    }
    if not (out / "environment.json").exists():
        (out / "environment.json").write_text(
            json.dumps(info, indent=2), encoding="utf-8"
        )
    stages = (
        ("check", "propagation", "optimization", "evaluate", "diagnostics", "plot")
        if args.stage == "all"
        else (args.stage,)
    )
    for stage in stages:
        if stage == "check":
            from geometry import save_geometry

            save_geometry(cfg, out)
            run_checks(cfg, device, out, config_hash)
        elif stage == "propagation":
            require_checks(out, config_hash)
            run_propagation(cfg, device, out)
            from figures import plot_a

            plot_a(cfg, out)
        elif stage == "optimization":
            require_checks(out, config_hash)
            if (
                not (out / "propagation_metrics.csv").is_file()
                or not (out / "Fig_A_propagation.pdf").is_file()
            ):
                raise RuntimeError("Complete experiment A before optimization")
            from training import optimize

            optimize(cfg, device, out, config_hash, args.resume)
        elif stage == "evaluate":
            require_checks(out, config_hash)
            from training import evaluate

            evaluate(cfg, device, out)
        elif stage == "diagnostics":
            require_checks(out, config_hash)
            from diagnostics import run_diagnostics

            run_diagnostics(cfg, device, out)
        else:
            from figures import plot_all

            plot_all(cfg, out)


def require_checks(out, config_hash):
    path = out / "checks.json"
    if (
        not path.is_file()
        or json.loads(path.read_text(encoding="utf-8"))["config_sha256"] != config_hash
    ):
        raise RuntimeError(
            "Run the physical preflight for this config before the main experiment"
        )


if __name__ == "__main__":
    main()
