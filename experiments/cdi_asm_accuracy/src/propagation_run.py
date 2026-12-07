"""Experiment A and preflight validation for both experiments."""

import csv
import json
import math
import time

import numpy as np
import torch

from accuracy_optics import (
    abcd_axes,
    asm_axis,
    axes,
    axis_coords,
    eyepiece_abcd,
    field_errors,
    intensity,
    physical_field,
    separable,
)
from operator_checks import operator_tests
from src.paper_metrics import image_metrics
from accuracy_optics import synchronize
from via_model import ViaSystem, setup_shared, slm_axes


METHODS = ("ASM-basic", "ASM-BL", "CDI-CZT")


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, keys)
        writer.writeheader()
        writer.writerows(rows)


def save_tensor(path, tensor):
    np.save(path, tensor.detach().cpu().numpy(), allow_pickle=False)


def a_setup(cfg, device):
    p, a = cfg["physical"], cfg["propagation"]
    inputs = slm_axes(cfg, device)
    output = axes(p["output_shape"], a["fov_m"], device)
    distances = [p["focal_length_m"], p["focal_length_m"] + a["defocus_m"]]
    matrices = [
        eyepiece_abcd(a["slm_to_lens_m"], z, p["focal_length_m"]) for z in distances
    ]
    y, x = torch.meshgrid(*inputs, indexing="ij")
    # Apodize within the finite SLM so the common unpadded field captures
    # the main diffracted beam and the two weak grating orders.
    amplitude = torch.exp(-0.5 * ((x / 0.00038) ** 2 + (y / 0.00022) ** 2))
    noise = torch.randn(
        y.shape, generator=torch.Generator().manual_seed(a["seed"]), dtype=torch.float64
    ).to(device)
    phase = (
        0.45 * torch.sin(2 * math.pi * (x / 0.00026 + y / 0.00053))
        + a["random_phase_strength_rad"] * noise
    )
    field = physical_field(phase, amplitude)
    lb = p["wavelength_m"] * p["focal_length_m"]
    data_range = (float(amplitude.sum()) * p["pixel_pitch_m"] ** 2 / lb) ** 2
    return inputs, output, distances, matrices, field, data_range


def a_reference(cfg, setup, order):
    inputs, outputs, _, matrices, field, _ = setup
    wl = cfg["physical"]["wavelength_m"]
    return [
        separable(
            field,
            abcd_axes(
                inputs, outputs, 1, wl, matrix, "R", field.dtype, quadrature=order
            ),
        )
        for matrix in matrices
    ]


def a_candidate(cfg, setup, method, scale, window=None):
    inputs, outputs, distances, matrices, field, _ = setup
    p, a = cfg["physical"], cfg["propagation"]
    wl, focal = p["wavelength_m"], p["focal_length_m"]
    if method == "CDI-CZT":
        values = [
            separable(
                field,
                abcd_axes(inputs, outputs, scale, wl, matrix, method, field.dtype),
            )
            for matrix in matrices
        ]
        return values, None
    if method == "ASM-BL" and window is None:
        window = a["asm_window_m"]
    yx = [
        asm_axis(
            x,
            [q for _ in distances],
            scale,
            wl,
            a["slm_to_lens_m"],
            distances,
            focal,
            window,
            field.dtype,
        )
        for x, q in zip(inputs, outputs, strict=True)
    ]
    return [separable(field, pair) for pair in zip(yx[0][0], yx[1][0], strict=True)], [
        ny for _, ny in yx
    ]


def analytical_fourier(cfg, setup):
    inputs, outputs, _, matrices, field, _ = setup
    p = cfg["physical"]
    lb = p["wavelength_m"] * matrices[0][0, 1]
    assert np.allclose(
        matrices[0], [[0, p["focal_length_m"]], [-1 / p["focal_length_m"], 0]]
    )
    dx = p["pixel_pitch_m"]
    operators = [
        torch.exp(-2j * math.pi * q[:, None] * x / lb)
        * (dx * torch.sinc(dx * q / lb))[:, None]
        for x, q in zip(inputs, outputs, strict=True)
    ]
    return separable(field, operators) / (1j * lb)


def direct_fresnel_spots(cfg, setup, plane, factor=64):
    """Direct Fresnel sum after analytical elimination of the ideal infinite lens."""
    inputs, outputs, _, matrices, source, _ = setup
    (a, b), (_, d) = matrices[plane]
    wavelength = cfg["physical"]["wavelength_m"]
    dx = cfg["physical"]["pixel_pitch_m"]
    lb = wavelength * b
    indices = [
        torch.tensor(
            [0, len(q) // 4, len(q) // 2, len(q) * 3 // 4, len(q) - 1], device=q.device
        )
        for q in outputs
    ]
    kernels = []
    for x, q, index in zip(inputs, outputs, indices, strict=True):
        fine = axis_coords(len(x) * factor, dx / factor, source.device).reshape(
            len(x), factor
        )
        positions = q[index]
        exponent = (
            a * fine.square()[None]
            - 2 * positions[:, None, None] * fine
            + d * positions.square()[:, None, None]
        )
        kernels.append(torch.exp(1j * math.pi / lb * exponent).sum(-1) * dx / factor)
    return separable(source, kernels) / (1j * lb), indices


def a_preflight(cfg, setup, out):
    a, p, r = (cfg[key] for key in ("propagation", "physical", "reference"))
    rows, checks = [], []
    data_range = setup[-1]
    orders = r["pixel_quadrature_orders"]
    tiers = [a_reference(cfg, setup, order) for order in orders]
    names = ("Focal", "Defocused")
    for i, (lo, hi) in enumerate(zip(tiers, tiers[1:])):
        for plane, candidate, reference in zip(names, lo, hi, strict=True):
            rows.append(
                dict(
                    experiment="A",
                    plane=plane,
                    comparison="pixel-quadrature",
                    low=orders[i],
                    high=orders[i + 1],
                    **field_errors(candidate, reference, data_range),
                )
            )
    final = tiers[-1]
    for i, rfield in enumerate(final):
        spots, (iy, ix) = direct_fresnel_spots(cfg, setup, i)
        rows.append(
            dict(
                experiment="A",
                plane=names[i],
                comparison="direct-Fresnel-25-spots",
                low=64,
                high=orders[-1],
                **field_errors(spots, rfield[iy[:, None], ix[None]], data_range),
            )
        )
    exact = analytical_fourier(cfg, setup)
    rows.append(
        dict(
            experiment="A",
            plane=names[0],
            comparison="analytic-pixel-sinc-Fourier",
            low=orders[-1],
            high="analytic",
            **field_errors(final[0], exact, data_range),
        )
    )
    write_csv(out / "reference_convergence.csv", rows)
    for row in rows:
        limit = (
            2e-6 if row["comparison"] == "direct-Fresnel-25-spots" else r["max_a_nrmse"]
        )
        assert max(row["complex_NRMSE"], row["intensity_NRMSE"]) < limit, row
    checks.append(
        "A 参考解像素积分加阶、两平面各 25 点直接 Fresnel 积分、焦面 sinc 解析解"
    )
    fourier = []
    for scale in p["scales"]:
        v, _ = a_candidate(cfg, setup, "CDI-CZT", scale)
        fourier.append(dict(scale=scale, **field_errors(v[0], exact, data_range)))
    write_csv(out / "focal_analytic_check.csv", fourier)
    assert all(
        0 < b["complex_NRMSE"] < a["complex_NRMSE"] / 3
        for a, b in zip(fourier, fourier[1:])
    ), fourier
    assert fourier[-1]["complex_NRMSE"] < 1e-4, fourier
    checks.append("CDI 焦面复场逼近解析解并呈二阶收敛")
    source_energy = float(intensity(setup[4]).sum()) * p["pixel_pitch_m"] ** 2
    area = math.prod(a["fov_m"]) / math.prod(p["output_shape"])
    coverage = [
        dict(
            plane=name,
            captured_energy_fraction=float(intensity(value).sum())
            * area
            / source_energy,
        )
        for name, value in zip(names, final, strict=True)
    ]
    write_csv(out / "propagation_coverage.csv", coverage)
    assert (
        min(row["captured_energy_fraction"] for row in coverage)
        >= a["minimum_captured_energy"]
    ), coverage
    checks.append("A 共同视场能量覆盖")
    scale = a["asm_window_test_scale"]
    nominal, pad = a_candidate(cfg, setup, "ASM-BL", scale)
    larger, pad_large = a_candidate(
        cfg, setup, "ASM-BL", scale, a["asm_larger_window_m"]
    )
    window_rows = [
        dict(
            plane=name,
            scale=scale,
            nominal_fft_shape=str(pad),
            larger_fft_shape=str(pad_large),
            **field_errors(lo, hi, data_range),
            nominal_vs_R=field_errors(lo, ref, data_range)["complex_NRMSE"],
            larger_vs_R=field_errors(hi, ref, data_range)["complex_NRMSE"],
        )
        for name, lo, hi, ref in zip(names, nominal, larger, final, strict=True)
    ]
    write_csv(out / "asm_window_check.csv", window_rows)
    for row in window_rows:
        assert row["intensity_NRMSE"] < a["max_window_intensity_nrmse"], row
        assert row["complex_NRMSE"] < a["max_window_complex_nrmse"], row
        assert (
            row["complex_NRMSE"]
            < a["max_window_fraction_of_asm_error"] * row["nominal_vs_R"]
        ), row
    checks.append("ASM-BL 固定倍率扩大 FFT 物理窗口")
    return rows, checks


def probe_phase(cfg, xy, depth, sensor_y, sensor_x):
    v, p = cfg["via"], cfg["physical"]
    (a, b), _ = eyepiece_abcd(v["slm_to_lens_m"], -depth, p["focal_length_m"])
    if abs(b) < 1e-12:
        raise ValueError("coverage probe requires a nonzero virtual-plane ABCD B")
    yy, xx = torch.meshgrid(*xy, indexing="ij")
    return -(math.pi / (p["wavelength_m"] * b)) * (
        a * (xx.square() + yy.square()) - 2 * (xx * sensor_x + yy * sensor_y)
    )


def b_preflight(cfg, device, out, rows):
    p, v, r = (cfg[key] for key in ("physical", "via", "reference"))
    initial, targets = setup_shared(cfg, device)
    save_tensor(out / "phase_initial.npy", initial)
    save_tensor(out / "target_layers.npy", targets)
    save_tensor(
        out / "target_angular_axes.npy",
        torch.cat(
            [
                axis_coords(
                    n, v["reference_angle_width_rad"] / p["output_shape"][1], device
                )
                for n in p["output_shape"]
            ]
        ),
    )
    levels = r["pupil_samples"]
    orders = r["pixel_quadrature_orders"]
    phases = [
        initial,
        probe_phase(cfg, slm_axes(cfg, device), v["depths_m"]["Mid"], 0, 0).float(),
    ]
    tiers = []
    for n, order in zip(levels, orders, strict=True):
        system = ViaSystem(cfg, device, "R", samples=n, order=order)
        tiers.append(
            [system(phase) / math.sqrt(v["intensity_unit"]) for phase in phases]
        )
    for li, (lower, higher) in enumerate(zip(tiers, tiers[1:])):
        for probe, low, high in zip(
            ("initial", "virtual-point"), lower, higher, strict=True
        ):
            for state_i, state in enumerate(v["pupils"]):
                for depth_i, depth in enumerate(v["depths_m"]):
                    a, b = low[state_i, depth_i], high[state_i, depth_i]
                    tar = targets[depth_i].cpu().numpy()
                    al = image_metrics(
                        intensity(a).cpu().numpy(), tar, data_range=v["target_peak"]
                    )
                    bl = image_metrics(
                        intensity(b).cpu().numpy(), tar, data_range=v["target_peak"]
                    )
                    rows.append(
                        dict(
                            experiment="B",
                            plane=depth,
                            pupil=state,
                            comparison=probe,
                            low=levels[li],
                            high=levels[li + 1],
                            metric_psnr_change_db=bl["psnr_db"] - al["psnr_db"],
                            metric_ssim_change=bl["ssim"] - al["ssim"],
                            **field_errors(a, b, v["target_peak"]),
                        )
                    )
    write_csv(out / "reference_convergence.csv", rows)
    for row in rows:
        if row["experiment"] == "B" and row["high"] == levels[-1]:
            assert row["complex_NRMSE"] < r["max_b_complex_nrmse"], row
            assert row["intensity_NRMSE"] < r["max_b_intensity_nrmse"], row
            assert abs(row["metric_psnr_change_db"]) < r["max_b_psnr_change_db"], row
            assert abs(row["metric_ssim_change"]) < r["max_b_ssim_change"], row

    # Observe the exact same probe phase from every pupil. Use target support
    # quantiles instead of testing an arbitrary black corner.
    xy = slm_axes(cfg, device)
    ny, nx = p["output_shape"]
    pitch = p["pixel_pitch_m"]
    angle_step = v["reference_angle_width_rad"] / nx
    initial_pupils = system.pupil(physical_field(initial))
    total_energy = math.prod(p["slm_shape"]) * pitch**2
    energy_init = (
        (
            (intensity(initial_pupils) * system.weights).sum((-2, -1))
            * system.pupil_step**2
            / total_energy
        )
        .cpu()
        .numpy()
    )
    coverage = []
    for di, (name, depth) in enumerate(v["depths_m"].items()):
        support = torch.nonzero(targets[di] > 0.48, as_tuple=False).cpu().numpy()
        major = support[np.argsort(support[:, 1])]
        for quantile in (0.10, 0.50, 0.90):
            iy, ix = major[int(len(major) * quantile)]
            world_y, world_x = [
                (index - (n - 1) / 2) * angle_step * (depth + v["eye_relief_m"])
                for index, n in ((iy, ny), (ix, nx))
            ]
            phase = probe_phase(cfg, xy, depth, world_y, world_x).float()
            pupil = system.pupil(physical_field(phase))
            energy = (
                (
                    (intensity(pupil) * system.weights).sum((-2, -1))
                    * system.pupil_step**2
                    / total_energy
                )
                .cpu()
                .numpy()
            )
            image = intensity(system.camera(pupil)[:, di, iy, ix]).cpu().numpy()
            for si, state in enumerate(v["pupils"]):
                coverage.append(
                    dict(
                        depth=name,
                        pupil=state,
                        target_support_quantile=quantile,
                        target_y_px=iy,
                        target_x_px=ix,
                        initial_energy_fraction=energy_init[si],
                        probe_energy_fraction=energy[si],
                        probe_intensity=image[si],
                        probe_relative_peak=image[si] / max(image),
                    )
                )
    write_csv(out / "pupil_coverage.csv", coverage)
    assert min(energy_init) >= v["min_pupil_energy_fraction"], energy_init
    weakest = min(coverage, key=lambda row: row["probe_relative_peak"])
    assert weakest["probe_relative_peak"] >= v["min_probe_visible_fraction"], weakest

    # Compare the camera's FFT and direct kernels on identical pupil samples.
    train_pupil_n = v["training_pupil_samples"]
    camera_ref = ViaSystem(cfg, device, "R", samples=train_pupil_n, order=orders[-1])
    from via_model import Camera

    local = axis_coords(train_pupil_n, camera_ref.pupil_step, device)
    czt_camera = Camera(cfg, local, camera_ref.weights, torch.complex64, direct=False)
    pupil = camera_ref.pupil(physical_field(initial))
    torch.testing.assert_close(
        czt_camera(pupil), camera_ref.camera(pupil), rtol=2e-4, atol=1e-4
    )
    return [
        "B 独立参考在 12 视图加阶与瞳孔加密",
        "真实圆瞳通光和 36 个景深/视点覆盖探针",
        "调焦相机 FFT 与直接积分一致",
    ]


def run_checks(cfg, device, out, config_hash):
    (out / "checks.json").unlink(missing_ok=True)
    checks = operator_tests(cfg, device)
    print("Basic operator checks passed", flush=True)
    with torch.no_grad():
        setup = a_setup(cfg, device)
        rows, a_checks = a_preflight(cfg, setup, out)
        print("Experiment A preflight passed", flush=True)
        b_checks = b_preflight(cfg, device, out, rows)
    initial, targets = setup_shared(cfg, device)
    p, v = cfg["physical"], cfg["via"]
    for method in ("ASM-BL", "CDI-CZT"):
        # Verify a nonzero gradient of the full, equal-weight 12-view objective.
        model = ViaSystem(cfg, device, method)
        phase = initial.detach().clone().requires_grad_(True)
        image = intensity(model(phase)) / v["intensity_unit"]
        loss = (image - targets[None]).square().mean()
        (gradient,) = torch.autograd.grad(loss, phase)
        assert image.shape == (len(v["pupils"]), len(v["depths_m"]), *p["output_shape"])
        assert (
            gradient.shape == initial.shape
            and torch.isfinite(gradient).all()
            and gradient.norm() > 0
        )
        assert (
            float(image.detach().mean((-2, -1)).min()) >= v["min_mean_reconstruction"]
        )
    checks += a_checks + b_checks + ["两训练算子完整 12 视图可导、非零像及相同自由度"]
    (out / "checks.json").write_text(
        json.dumps(
            dict(config_sha256=config_hash, passed=checks, device=str(device)),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("All preflight gates passed", flush=True)


def run_propagation(cfg, device, out):
    p = cfg["physical"]
    with torch.no_grad():
        setup = a_setup(cfg, device)
        data_range = setup[-1]
        references = a_reference(
            cfg, setup, cfg["reference"]["pixel_quadrature_orders"][-1]
        )
        save_tensor(out / "propagation_input_complex.npy", setup[4])
        names = ("Focal", "Defocused")
        for name, reference in zip(names, references, strict=True):
            save_tensor(out / f"propagation_R_{name}.npy", reference)
        save_tensor(
            out / "propagation_focal_analytic.npy", analytical_fourier(cfg, setup)
        )
        for name, coordinate in zip(("y", "x"), setup[1], strict=True):
            save_tensor(out / f"propagation_{name}_m.npy", coordinate)
        rows = []
        for method in METHODS:
            for s in p["scales"]:
                synchronize(device)
                start = time.perf_counter()
                vals, pad = a_candidate(cfg, setup, method, s)
                synchronize(device)
                elapsed = time.perf_counter() - start
                dx = p["pixel_pitch_m"] / s
                for name, value, reference, z in zip(
                    names, vals, references, setup[2], strict=True
                ):
                    save_tensor(out / f"propagation_{method}_{s}x_{name}.npy", value)
                    rows.append(
                        dict(
                            method=method,
                            scale=s,
                            plane=name,
                            dx_m=dx,
                            dy_m=dx,
                            z1_m=cfg["propagation"]["slm_to_lens_m"],
                            z2_m=z,
                            slm_height_m=p["slm_shape"][0] * p["pixel_pitch_m"],
                            slm_width_m=p["slm_shape"][1] * p["pixel_pitch_m"],
                            observation_height_m=cfg["propagation"]["fov_m"][0],
                            observation_width_m=cfg["propagation"]["fov_m"][1],
                            propagation_fft_shape=pad,
                            fft_window_yx_m=None
                            if pad is None
                            else [n * dx for n in pad],
                            seconds_for_both_planes=elapsed,
                            data_range=data_range,
                            **field_errors(value, reference, data_range),
                        )
                    )
                print(f"A: {method} {s}x, {elapsed:.3f} s", flush=True)
        write_csv(out / "propagation_metrics.csv", rows)
