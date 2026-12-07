"""Check saved results against the planned factorial design and raw arrays."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import yaml


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_delivery(out):
    cfg = yaml.safe_load((out / "config_used.yaml").read_bytes())
    p, v, o = [cfg[key] for key in ("physical", "via", "optimization")]
    a = read_csv(out / "propagation_metrics.csv")
    metrics = read_csv(out / "optimization_metrics.csv")
    views = read_csv(out / "evaluation_per_view.csv")
    checks = json.loads((out / "checks.json").read_text(encoding="utf-8"))
    assert (
        checks["config_sha256"]
        == hashlib.sha256((out / "config_used.yaml").read_bytes()).hexdigest()
    )
    assert len(a) == 24
    assert {(r["method"], int(r["scale"]), r["plane"]) for r in a} == {
        (method, scale, plane)
        for method in ("ASM-basic", "ASM-BL", "CDI-CZT")
        for scale in p["scales"]
        for plane in ("Focal", "Defocused")
    }
    assert len(metrics) == 8 and len(views) == 96
    assert {(r["method"], int(r["scale"]), r["pupil"], r["depth"]) for r in views} == {
        (method, scale, pupil, depth)
        for method in ("ASM-VIA", "CDI-VIA")
        for scale in p["scales"]
        for pupil in v["pupils"]
        for depth in v["depths_m"]
    }
    target = np.load(out / "target_layers.npy", allow_pickle=False)
    initial = np.load(out / "phase_initial.npy", allow_pickle=False)
    assert len(list((out / "phase").glob("*.npy"))) == 8
    assert len(list((out / "logs").glob("*.csv"))) == 8
    for row in metrics:
        tag = f"{row['method']}_{row['scale']}x"
        log = read_csv(out / "logs" / f"{tag}.csv")
        assert [int(r["step"]) for r in log] == list(range(o["steps"] + 1))
        assert float(log[0]["loss"]) > float(log[-1]["loss"])
        assert np.isfinite([float(r["loss"]) for r in log]).all()
        assert int(row["phase_count"]) == np.prod(p["slm_shape"])
        assert row["initial_sha256"] == hashlib.sha256(initial.tobytes()).hexdigest()
        assert row["target_sha256"] == hashlib.sha256(target.tobytes()).hexdigest()
        phase = np.load(out / "phase" / f"phi_{tag}.npy", allow_pickle=False)
        assert phase.shape == tuple(p["slm_shape"])
        assert (
            np.isfinite(phase).all() and phase.min() >= 0 and phase.max() <= 2 * np.pi
        )
        assert row["final_phase_sha256"] == hashlib.sha256(phase.tobytes()).hexdigest()
        folder = out / "reference_reconstructions"
        raw = np.load(folder / f"{tag}_complex_physical.npy", allow_pickle=False)
        result = np.load(folder / f"{tag}_intensity.npy", allow_pickle=False)
        assert raw.shape == (len(v["pupils"]), len(v["depths_m"]), *p["output_shape"])
        np.testing.assert_allclose(
            (raw.real**2 + raw.imag**2) / v["intensity_unit"], result, rtol=1e-6
        )
        relevant = [
            r
            for r in views
            if r["method"] == row["method"] and r["scale"] == row["scale"]
        ]
        psnr = []
        for r in relevant:
            si = list(v["pupils"]).index(r["pupil"])
            di = list(v["depths_m"]).index(r["depth"])
            mse = np.mean((result[si, di].astype(np.float64) - target[di]) ** 2)
            score = 10 * np.log10(v["target_peak"] ** 2 / mse)
            np.testing.assert_allclose(score, float(r["psnr_db"]), rtol=1e-9)
            psnr.append(score)
        np.testing.assert_allclose(
            [np.mean(psnr), np.min(psnr)],
            [float(row["mean_psnr_db"]), float(row["worst_psnr_db"])],
            rtol=1e-9,
        )
    reference = read_csv(out / "reference_evaluation_convergence.csv")
    assert len(reference) == 96 and all(r["passed"] == "True" for r in reference)
    for name in ("Fig_A_propagation", "Fig_B_optimization"):
        assert (out / f"{name}.pdf").read_bytes().startswith(b"%PDF")
    with Image.open(out / "Fig_C_reconstruction.png") as image:
        assert image.width >= 4000 and image.info.get("dpi", (0, 0))[0] >= 599
        image.verify()
    print(
        "Delivery verified: 24 propagation runs, 8 phases / 4000 Adam updates, 96 reevaluations, three figures"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).resolve().parents[1] / "outputs"
    )
    check_delivery(parser.parse_args().output)
