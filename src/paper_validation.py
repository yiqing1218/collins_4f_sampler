"""Re-evaluate saved phases on larger ASM canvases without optimizing again."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from .paper_io import write_json
from .paper_optics import OpticalSystem
from .paper_optimization import reconstruct_colors
from .pipeline import resolve_device


def _relative_error(reference, observation):
    norm = np.linalg.norm(reference)
    return float(np.linalg.norm(reference - observation) / norm) if norm else None


def check_padding_convergence(run_dir: str | Path, *, reference_padding: int):
    """Compare saved common-ASM observations to a larger common-ASM grid.

    This varies only the computational window, not the SLM, pupil, eyepiece,
    target coordinates, wavelength, or phase. It does not prove pixel-pitch
    convergence or convergence of the Collins optimization model.
    """
    root = Path(run_dir)
    cfg = json.loads((root / "config_used.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("padding checks require a completed run")
    system = OpticalSystem.from_config(cfg)
    if reference_padding <= system.padding_factor:
        raise ValueError("reference padding must be larger than the saved run")
    larger = replace(system, padding_factor=int(reference_padding))
    device = resolve_device(cfg.get("device", "auto"))
    comparisons = []

    def compare(label, path, observation_system, distances, wavelengths, phase_name):
        if observation_system.eyepiece.opd_path:
            comparisons.append(
                {
                    "experiment": label,
                    "status": "skipped_measured_opd_grid_requires_matching_map",
                }
            )
            return
        phase = torch.as_tensor(
            np.load(path / phase_name, allow_pickle=False), device=device
        )
        with torch.no_grad():
            fields = (
                reconstruct_colors(
                    observation_system, phase, distances, wavelengths, "asm_exact"
                )
                .cpu()
                .numpy()
            )
        saved = np.load(path / "evaluation_fields.npy", allow_pickle=False)
        for index, distance in enumerate(distances):
            comparisons.append(
                {
                    "experiment": label,
                    "distance_m": distance,
                    "relative_complex_l2": _relative_error(fields[index], saved[index]),
                    "relative_intensity_l2": _relative_error(
                        abs(fields[index]) ** 2, abs(saved[index]) ** 2
                    ),
                }
            )

    if 2 in manifest["figures"]:
        for index, _ in enumerate(cfg["figure2"]["targets"]):
            for method in cfg["methods"]:
                compare(
                    f"figure2/target_{index:02d}/{method}",
                    root / "figure2" / f"target_{index:02d}" / method,
                    larger,
                    [system.virtual_distance_m],
                    [cfg["wavelengths_m"][1]],
                    "phase.npy",
                )
    if 4 in manifest["figures"]:
        for method in cfg["methods"]:
            compare(
                f"figure4/{method}",
                root / "figure4" / method,
                larger,
                cfg["figure4"]["depths_m"],
                cfg["wavelengths_m"],
                "phase_rgb.npy",
            )
    if 3 in manifest["figures"]:
        phase = torch.as_tensor(
            np.load(root / "figure3/fixed_phase.npy", allow_pickle=False), device=device
        )
        cases = json.loads((root / "figure3/cases.json").read_text(encoding="utf-8"))
        for case in cases:
            from .paper_optics import Eyepiece

            variant = replace(larger, eyepiece=Eyepiece(**case["eyepiece"]))
            # A measured OPD map has an explicit sampling canvas; extrapolating
            # it to a larger grid would invent unmeasured wavefront values.
            if variant.eyepiece.opd_path:
                comparisons.append(
                    {
                        "experiment": f"figure3/{case['path']}",
                        "status": "skipped_measured_opd_grid_requires_matching_map",
                    }
                )
                continue
            with torch.no_grad():
                field = (
                    variant.reconstruct(
                        phase[0],
                        wavelength_m=cfg["wavelengths_m"][1],
                        method="asm_exact",
                    )[0]
                    .cpu()
                    .numpy()
                )
            saved = np.load(
                root / "figure3" / case["path"] / "complex_field.npy",
                allow_pickle=False,
            )
            comparisons.append(
                {
                    "experiment": f"figure3/{case['path']}",
                    "distance_m": case["virtual_distance_m"],
                    "relative_complex_l2": _relative_error(field, saved),
                    "relative_intensity_l2": _relative_error(
                        abs(field) ** 2, abs(saved) ** 2
                    ),
                }
            )
    report = {
        "base_padding_factor": system.padding_factor,
        "reference_padding_factor": reference_padding,
        "phase_policy": "reuse_saved_phases_without_optimization",
        "comparisons": comparisons,
        "scope": "ASM window sensitivity only; no automatic assertion of physical convergence or solver superiority",
    }
    write_json(root / f"padding_check_{reference_padding}.json", report)
    return report
