import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def test_cli_renders_all_figures_and_can_render_saved_data_again(tmp_path):
    project = Path(__file__).resolve().parents[1]
    cfg = json.loads(
        (project / "configs/ol_figures_smoke.json").read_text(encoding="utf-8")
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    out = tmp_path / "results"
    result = subprocess.run(
        [
            sys.executable,
            "run_ol_figures.py",
            "--config",
            str(config_path),
            "--out",
            str(out),
        ],
        cwd=project,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    for figure in (2, 3, 4):
        for suffix in ("png", "pdf", "svg"):
            assert (out / f"figure{figure}.{suffix}").stat().st_size > 100
    before = np.load(out / "figure4/collins/phase_rgb.npy").copy()
    result = subprocess.run(
        [sys.executable, "run_ol_figures.py", "--out", str(out), "--plot-only"],
        cwd=project,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert np.array_equal(np.load(out / "figure4/collins/phase_rgb.npy"), before)
