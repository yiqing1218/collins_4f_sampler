"""Small, explicit experiment files: quantitative arrays, CSV, and strict JSON."""

import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess

import numpy as np
import torch


def write_json(path: Path, value):
    def clean(item):
        if isinstance(item, dict):
            return {key: clean(value) for key, value in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(value) for value in item]
        if isinstance(item, (float, np.floating)) and not math.isfinite(item):
            return None
        if isinstance(item, np.generic):
            return item.item()
        return item

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        raise ValueError("CSV requires at least one record")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_result(path: Path, result, target: torch.Tensor, *, rgb: bool = False):
    path.mkdir(parents=True, exist_ok=True)
    np.save(
        path / ("phase_rgb.npy" if rgb else "phase.npy"), result.phase.cpu().numpy()
    )
    np.save(path / "target_layers.npy", target.cpu().numpy())
    np.save(path / "model_fields.npy", result.model_fields.cpu().numpy())
    np.save(path / "evaluation_fields.npy", result.evaluation_fields.cpu().numpy())
    np.save(
        path / "model_intensity.npy", abs(result.model_fields).square().cpu().numpy()
    )
    np.save(
        path / "evaluation_intensity.npy",
        abs(result.evaluation_fields).square().cpu().numpy(),
    )
    write_csv(path / "history.csv", result.history)
    write_json(
        path / "summary.json",
        {
            **result.history[-1],
            "evaluation_method": "asm_exact",
            "model_vs_common_intensity_relative_l2": float(
                torch.linalg.vector_norm(
                    abs(result.model_fields).square()
                    - abs(result.evaluation_fields).square()
                )
                / torch.linalg.vector_norm(
                    abs(result.evaluation_fields).square()
                ).clamp_min(1e-30)
            ),
            "psnr_is_infinite": math.isinf(result.history[-1]["psnr_db"]),
            "total_evaluation_seconds": sum(
                row["evaluation_seconds"] for row in result.history
            ),
        },
    )


def environment_info(device):
    project = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )
    sources = sorted((project / "src").glob("*.py")) + [project / "run_ol_figures.py"]
    checksum = hashlib.sha256()
    for source in sources:
        checksum.update(source.name.encode("utf-8"))
        checksum.update(source.read_bytes())
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device)
        if torch.device(device).type == "cuda"
        else None,
        "git_commit": completed.stdout.strip() if completed.returncode == 0 else None,
        "source_sha256": checksum.hexdigest(),
    }
