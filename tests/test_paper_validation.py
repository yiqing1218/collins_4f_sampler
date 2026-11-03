import json

import numpy as np

from src.paper_validation import check_padding_convergence
from src.paper_experiments import run_experiments


def test_padding_check_reuses_saved_phases_without_reoptimization(tmp_path):
    from test_paper_experiments import small_config

    cfg = small_config()
    cfg["methods"] = ["asm_exact"]
    cfg["optimization"]["iterations"] = 1
    run_experiments(cfg, tmp_path, figures=[4], make_plots=False)
    before = np.load(tmp_path / "figure4/asm_exact/phase_rgb.npy").copy()
    report = check_padding_convergence(tmp_path, reference_padding=4)
    assert len(report["comparisons"]) == 3
    assert all(
        np.isfinite(row["relative_intensity_l2"]) for row in report["comparisons"]
    )
    assert np.array_equal(np.load(tmp_path / "figure4/asm_exact/phase_rgb.npy"), before)
    saved = json.loads((tmp_path / "padding_check_4.json").read_text())
    assert saved["reference_padding_factor"] == 4


def test_measured_opd_is_not_silently_extrapolated_on_larger_canvas(tmp_path):
    from test_paper_experiments import small_config

    cfg = small_config()
    cfg["methods"] = ["asm_exact"]
    cfg["optimization"]["iterations"] = 1
    opd_path = tmp_path / "measured_opd.npy"
    np.save(opd_path, np.zeros((64, 64), dtype=np.float32))
    cfg["optics"]["eyepiece"]["opd_path"] = str(opd_path)
    run = tmp_path / "run"
    run_experiments(cfg, run, figures=[4], make_plots=False)
    report = check_padding_convergence(run, reference_padding=4)
    assert all(row["status"].startswith("skipped") for row in report["comparisons"])
