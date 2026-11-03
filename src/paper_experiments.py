"""Reproducible figure 2/3/4 experiments; plotting is a separate consumer."""

from dataclasses import asdict, replace
from pathlib import Path
import time

import numpy as np
import torch

from .pipeline import resolve_device
from .paper_io import environment_info, save_result, write_csv, write_json
from .paper_metrics import image_metrics
from .paper_optics import METHODS, OpticalSystem, positive, wavefront_opd
from .paper_optimization import optimize_phase, validate_settings
from .paper_scene import depth_layers, grayscale_target, load_rgbd_scene


def field_diagnostics(system, phase, distances, wavelengths, *, method="asm_exact"):
    """Report full-grid edge energy; this is not a convergence certificate."""
    records = []
    with torch.no_grad():
        for channel, (p, wl) in enumerate(zip(phase, wavelengths, strict=True)):
            fields = system.reconstruct(
                p, wavelength_m=wl, method=method, distances_m=distances, full_grid=True
            )
            for distance, u in zip(distances, fields, strict=True):
                intensity = abs(u).square().double()
                total = float(intensity.sum())
                edge = max(1, system.canvas_n // 20)
                inner = float(intensity[edge:-edge, edge:-edge].sum())
                records.append(
                    {
                        "channel": channel,
                        "virtual_distance_m": distance,
                        "full_grid_power_relative_units": total
                        * system.pixel_pitch_m**2,
                        "outer_5_percent_energy_fraction": (total - inner) / total
                        if total
                        else 0,
                    }
                )
    half = system.canvas_n * system.pixel_pitch_m / 2
    pupil_fits = (
        abs(system.pupil_center_x_m) + system.pupil_diameter_m / 2 < half
        and abs(system.pupil_center_y_m) + system.pupil_diameter_m / 2 < half
    )
    return {
        "fields": records,
        "pupil_aperture_fits_grid": pupil_fits,
        "eyepiece_aperture_fits_grid": system.eyepiece.clear_diameter_m < 2 * half,
        "note": "Check larger grids and finer sampling; low edge energy alone does not prove convergence.",
    }


def _figure2(cfg, root, system, device):
    settings = cfg["optimization"]
    wl = float(cfg["wavelengths_m"][1])
    distance = system.virtual_distance_m
    metrics, sources = [], []
    for index, spec in enumerate(cfg["figure2"]["targets"]):
        target = grayscale_target(spec, system.n)[None, None] * float(
            settings["target_gain"]
        )
        sources.append(
            {
                "target": index,
                "synthetic": not bool(spec.get("image_path")),
                "source": spec,
            }
        )
        for method in cfg["methods"]:
            print(f"Figure 2: target {index + 1}, {method}", flush=True)
            result = optimize_phase(
                system, method, target, [distance], [wl], settings, device=device
            )
            folder = root / f"target_{index:02d}" / method
            save_result(folder, result, target)
            write_json(
                folder / "diagnostics.json",
                field_diagnostics(system, result.phase, [distance], [wl]),
            )
            metrics.append({"target": index, "method": method, **result.history[-1]})
    write_csv(root / "metrics.csv", metrics)
    write_json(root / "sources.json", sources)


def _figure3(cfg, root, system, device):
    spec, settings = cfg["figure3"], cfg["optimization"]
    wl = float(cfg["wavelengths_m"][1])
    target = grayscale_target(spec["target"], system.n)[None, None] * float(
        settings["target_gain"]
    )
    result = optimize_phase(
        system,
        spec.get("phase_method", "asm_exact"),
        target,
        [system.virtual_distance_m],
        [wl],
        settings,
        device=device,
    )
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "fixed_phase.npy", result.phase.cpu().numpy())
    np.save(root / "reference_target.npy", target.numpy())
    write_csv(root / "reference_history.csv", result.history)
    cases = []
    for row, focal_length in enumerate(spec["focal_lengths_m"]):
        for column, aberration in enumerate(spec["aberrations"]):
            lens = replace(
                system.eyepiece,
                focal_length_m=float(focal_length),
                aberrations_m=aberration.get("coefficients_m", {}),
                opd_path=aberration.get("opd_path", system.eyepiece.opd_path),
            )
            variant = replace(system, eyepiece=lens)
            print(
                f"Figure 3: f={focal_length * 1000:g} mm, {aberration['label']}",
                flush=True,
            )
            with torch.no_grad():
                fields = variant.reconstruct(
                    result.phase[0], wavelength_m=wl, method="asm_exact"
                )
                opd = wavefront_opd(
                    system.canvas_n, system.pixel_pitch_m, lens, device=device
                )
            case_path = root / f"case_{row:02d}_{column:02d}"
            case_path.mkdir(exist_ok=True)
            np.save(case_path / "complex_field.npy", fields[0].cpu().numpy())
            np.save(case_path / "intensity.npy", abs(fields[0]).square().cpu().numpy())
            np.save(case_path / "opd_m.npy", opd.cpu().numpy())
            metadata = {
                "row": row,
                "column": column,
                "label": aberration["label"],
                "focal_length_m": focal_length,
                "magnification": variant.magnification,
                "virtual_distance_m": variant.virtual_distance_m,
                "eyepiece": asdict(lens),
                "path": case_path.name,
                "phase_policy": "same_reference_hologram_for_all_eyepieces",
                "diagnostics": field_diagnostics(
                    variant, result.phase, [variant.virtual_distance_m], [wl]
                ),
            }
            write_json(case_path / "metadata.json", metadata)
            cases.append(metadata)
    write_json(root / "cases.json", cases)


def _figure4(cfg, root, system, device):
    scene = load_rgbd_scene(cfg["figure4"].get("scene", {}), n=system.n)
    distances = cfg["figure4"]["depths_m"]
    layers, masks = depth_layers(scene.rgb, scene.depth_m, distances)
    target = layers * float(cfg["optimization"]["target_gain"])
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "input_rgb_linear.npy", scene.rgb.numpy())
    np.save(root / "input_depth_m.npy", scene.depth_m.numpy())
    np.save(root / "depth_assignment.npy", masks.numpy())
    np.save(root / "target_layers.npy", target.numpy())
    write_json(
        root / "scene.json",
        {
            "synthetic": scene.synthetic,
            "source": scene.source,
            "depths_m": distances,
            "phase_policy": "one_RGB_phase_set_per_method_shared_across_all_focus_rows",
            "max_depth_quantization_error_m": float(
                (scene.depth_m - torch.tensor(distances)[masks.long().argmax(0)])
                .abs()
                .max()
            ),
        },
    )
    metrics = []
    for method in cfg["methods"]:
        print(f"Figure 4: joint RGBD optimization, {method}", flush=True)
        result = optimize_phase(
            system,
            method,
            target,
            distances,
            cfg["wavelengths_m"],
            cfg["optimization"],
            device=device,
        )
        save_result(root / method, result, target, rgb=True)
        write_json(
            root / method / "diagnostics.json",
            field_diagnostics(system, result.phase, distances, cfg["wavelengths_m"]),
        )
        for index, distance in enumerate(distances):
            intensity = abs(result.evaluation_fields[index]).square().cpu().numpy()
            scores = image_metrics(
                intensity,
                target[index].numpy(),
                data_range=float(cfg["optimization"]["target_gain"]),
            )
            metrics.append(
                {
                    "method": method,
                    "virtual_focus_distance_m": distance,
                    "pupil_focus_distance_m": system.eye_relief_m + distance,
                    "focus_diopters": 1 / (system.eye_relief_m + distance),
                    **scores,
                }
            )
    write_csv(root / "metrics.csv", metrics)
    return scene.synthetic


def _validate_config(cfg, figures):
    if not figures or set(figures) - {2, 3, 4}:
        raise ValueError("figures must be a nonempty subset of 2,3,4")
    methods = cfg["methods"]
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise ValueError(f"methods must be distinct entries from {METHODS}")
    wavelengths = cfg["wavelengths_m"]
    if len(wavelengths) != 3:
        raise ValueError("wavelengths_m must be [red,green,blue]")
    for wl in wavelengths:
        positive(wl, "wavelength")
    validate_settings(cfg["optimization"])
    system = OpticalSystem.from_config(cfg)
    distances = [system.virtual_distance_m]
    if 4 in figures:
        distances += cfg["figure4"]["depths_m"]
        scene = load_rgbd_scene(cfg["figure4"].get("scene", {}), n=system.n)
        depth_layers(scene.rgb, scene.depth_m, cfg["figure4"]["depths_m"])
    if 2 in figures:
        if not cfg["figure2"]["targets"]:
            raise ValueError("figure2 needs targets")
        for spec in cfg["figure2"]["targets"]:
            grayscale_target(spec, system.n)
    if 3 in figures:
        spec = cfg["figure3"]
        grayscale_target(spec["target"], system.n)
        if spec.get("phase_method", "asm_exact") not in METHODS:
            raise ValueError("unknown figure3 phase_method")
        if not spec["focal_lengths_m"] or not spec["aberrations"]:
            raise ValueError(
                "figure3 requires eyepiece focal lengths and aberration cases"
            )
        for focal in spec["focal_lengths_m"]:
            for aberration in spec["aberrations"]:
                lens = replace(
                    system.eyepiece,
                    focal_length_m=float(focal),
                    aberrations_m=aberration.get("coefficients_m", {}),
                    opd_path=aberration.get("opd_path", system.eyepiece.opd_path),
                )
                variant = replace(system, eyepiece=lens)
                variant.validate_sampling(
                    [wavelengths[1]], [variant.virtual_distance_m], ["asm_exact"]
                )
                wavefront_opd(system.canvas_n, system.pixel_pitch_m, lens, device="cpu")
    system.validate_sampling(wavelengths, distances, methods)
    return system


def run_experiments(
    cfg: dict, out_dir: str | Path, *, figures=(2, 3, 4), make_plots=True
):
    """Write a fresh experiment directory; never mix old and new run files."""
    root = Path(out_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(
            f"output directory is not empty; choose a new path: {root}"
        )
    system = _validate_config(cfg, figures)
    device = resolve_device(cfg.get("device", "auto"))
    root.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    write_json(root / "config_used.json", cfg)
    np.save(
        root / "x_m.npy",
        (np.arange(system.n) - system.n // 2) * system.observation_pitch_m,
    )
    manifest = {
        "figures": list(figures),
        "status": "running",
        "environment": environment_info(device),
        "data_kind": "synthetic_demonstration",
        "evaluation_method": "asm_exact",
        "intensity_units": "relative linear intensity; not calibrated W/m^2",
        "metric_scale": "fixed target_gain; no per-image normalization",
        "phase_encoding": "continuous radians [0,2pi); independent RGB phases",
        "physical_output_width_m": system.n * system.observation_pitch_m,
        "output_pixel_pitch_m": system.observation_pitch_m,
        "computation_width_m": system.canvas_n * system.pixel_pitch_m,
        "validation_boundary": "Scalar coherent thin-lens numerical simulation; supplied OPD is not a measured eyepiece unless identified as such. Demonstration is not paper evidence. Check convergence before scientific claims.",
    }
    write_json(root / "manifest.json", manifest)
    try:
        if 2 in figures:
            _figure2(cfg, root / "figure2", system, device)
        if 3 in figures:
            _figure3(cfg, root / "figure3", system, device)
        if 4 in figures:
            _figure4(cfg, root / "figure4", system, device)
        synthetic = []
        if 2 in figures:
            synthetic += [
                not bool(t.get("image_path")) for t in cfg["figure2"]["targets"]
            ]
        if 3 in figures:
            synthetic += [not bool(cfg["figure3"]["target"].get("image_path"))]
        if 4 in figures:
            synthetic += [not bool(cfg["figure4"].get("scene", {}).get("rgb_path"))]
        manifest["data_kind"] = (
            "synthetic_demonstration"
            if all(synthetic)
            else "mixed_inputs"
            if any(synthetic)
            else "user_supplied_inputs"
        )
        if make_plots:
            from .paper_plotting import render_figures

            render_figures(root, cfg, figures, data_kind=manifest["data_kind"])
        manifest.update(status="complete", wall_seconds=time.perf_counter() - start)
    except Exception as error:
        manifest.update(status="failed", error_type=type(error).__name__)
        write_json(root / "manifest.json", manifest)
        raise
    write_json(root / "manifest.json", manifest)
    return manifest
