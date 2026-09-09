"""Shared phase-only SGD workflow for real and apparent virtual images."""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as torch_functional

from .collins import fixed_grid_sampling_risk
from .optimization_io import (
    load_illumination_amplitude,
    load_target_intensity,
    save_checkpoint_atomic,
    save_optimization_outputs,
)
from .optimization_propagation import (
    derive_virtual_image_geometry,
    propagate_real_asm,
    propagate_virtual_custom,
)
from .pipeline import resolve_device


def amplitude_mse_loss(
    reconstruction_intensity: torch.Tensor,
    target_intensity: torch.Tensor,
    *,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """Compare absolute amplitudes without per-image peak normalization."""
    eps = float(epsilon)
    if eps < 0.0 or not math.isfinite(eps):
        raise ValueError("loss epsilon must be finite and nonnegative")
    return torch.mean(
        (
            torch.sqrt(torch.clamp(reconstruction_intensity, min=0.0) + eps)
            - torch.sqrt(torch.clamp(target_intensity, min=0.0) + eps)
        ).square()
    )


def _positive_float(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _nonnegative_float(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


def _parse_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    n = int(config.get("n", 256))
    if n < 32:
        raise ValueError("n must be at least 32")
    padding_factor = int(config.get("padding_factor", 1))
    if padding_factor < 1:
        raise ValueError("padding_factor must be at least 1")
    wavelength = _positive_float(config.get("wavelength_m", 532e-9), "wavelength_m")
    dx_slm = _positive_float(config.get("pixel_pitch_m", 6.4e-6), "pixel_pitch_m")

    optimization = dict(config.get("optimization", {}) or {})
    mode = str(optimization.get("mode", "real_asm")).lower()
    if mode not in {"real_asm", "virtual_custom"}:
        raise ValueError("optimization.mode must be real_asm or virtual_custom")
    iterations = int(optimization.get("iterations", 100))
    if iterations <= 0:
        raise ValueError("optimization.iterations must be positive")
    learning_rate = _positive_float(
        optimization.get("learning_rate", 0.1), "optimization.learning_rate"
    )
    momentum = _nonnegative_float(optimization.get("momentum", 0.0), "optimization.momentum")
    if momentum >= 1.0:
        raise ValueError("optimization.momentum must be less than 1")
    weight_decay = _nonnegative_float(
        optimization.get("weight_decay", 0.0), "optimization.weight_decay"
    )
    power_weight = _nonnegative_float(
        optimization.get("power_weight", 0.0), "optimization.power_weight"
    )
    target_gain = _positive_float(
        optimization.get("target_gain", 1.0), "optimization.target_gain"
    )
    loss_epsilon = _nonnegative_float(
        optimization.get("loss_epsilon", 1e-8), "optimization.loss_epsilon"
    )
    checkpoint_interval = int(optimization.get("checkpoint_interval", 0))
    log_interval = int(optimization.get("log_interval", 10))
    if checkpoint_interval < 0 or log_interval < 0:
        raise ValueError("checkpoint_interval and log_interval must be nonnegative")
    display_percentile = float(optimization.get("display_percentile", 99.5))
    if not math.isfinite(display_percentile) or not 0.0 < display_percentile <= 100.0:
        raise ValueError("optimization.display_percentile must lie in (0, 100]")
    phase_initialization = str(optimization.get("phase_initialization", "random")).lower()
    if phase_initialization not in {"random", "zeros"}:
        raise ValueError("optimization.phase_initialization must be random or zeros")
    seed = int(optimization.get("seed", 0))

    real_image = dict(config.get("real_image", {}) or {})
    real_distance = _positive_float(real_image.get("distance_m", 0.04), "real_image.distance_m")
    propagation_model = str(real_image.get("propagation_model", "paraxial")).lower()
    if propagation_model not in {"paraxial", "exact"}:
        raise ValueError("real_image.propagation_model must be paraxial or exact")

    settings: dict[str, Any] = {
        "n": n,
        "canvas_n": n * padding_factor,
        "padding_factor": padding_factor,
        "wavelength_m": wavelength,
        "dx_slm_m": dx_slm,
        "mode": mode,
        "iterations": iterations,
        "learning_rate": learning_rate,
        "momentum": momentum,
        "weight_decay": weight_decay,
        "power_weight": power_weight,
        "target_gain": target_gain,
        "loss_epsilon": loss_epsilon,
        "checkpoint_interval": checkpoint_interval,
        "log_interval": log_interval,
        "display_percentile": display_percentile,
        "phase_initialization": phase_initialization,
        "seed": seed,
        "real_distance_m": real_distance,
        "propagation_model": propagation_model,
    }

    if mode == "virtual_custom":
        eyepiece = dict(config.get("eyepiece", {}) or {})
        pupil = dict(config.get("pupil", {}) or {})
        virtual_image = dict(config.get("virtual_image", {}) or {})
        eyepiece_z = _positive_float(
            eyepiece.get("distance_from_slm_m"), "eyepiece.distance_from_slm_m"
        )
        focal_length = _positive_float(
            eyepiece.get("focal_length_m"), "eyepiece.focal_length_m"
        )
        eye_relief = _positive_float(pupil.get("eye_relief_m"), "pupil.eye_relief_m")
        pupil_diameter = _positive_float(pupil.get("diameter_m"), "pupil.diameter_m")
        dx_eyepiece = _positive_float(
            eyepiece.get("pixel_pitch_m", dx_slm), "eyepiece.pixel_pitch_m"
        )
        dx_pupil = _positive_float(
            pupil.get("pixel_pitch_m", dx_eyepiece), "pupil.pixel_pitch_m"
        )
        dx_virtual = _positive_float(
            virtual_image.get("pixel_pitch_m", dx_pupil), "virtual_image.pixel_pitch_m"
        )
        pupil_cx = float(pupil.get("center_x_m", 0.0))
        pupil_cy = float(pupil.get("center_y_m", 0.0))
        if not math.isfinite(pupil_cx) or not math.isfinite(pupil_cy):
            raise ValueError("pupil center coordinates must be finite")
        override_value = virtual_image.get("distance_from_eyepiece_m", None)
        override = None if override_value is None else float(override_value)
        geometry = derive_virtual_image_geometry(
            real_image_z_m=real_distance,
            eyepiece_z_m=eyepiece_z,
            focal_length_m=focal_length,
            eye_relief_m=eye_relief,
            distance_from_eyepiece_override_m=override,
        )

        sampling_segments = (
            ("slm_to_eyepiece", dx_slm, dx_eyepiece, eyepiece_z),
            ("eyepiece_to_pupil", dx_eyepiece, dx_pupil, eye_relief),
            ("pupil_to_apparent_virtual_image", dx_pupil, dx_virtual, -geometry.pupil_to_virtual_m),
        )
        for name, dx_in, dx_out, distance in sampling_segments:
            risk = fixed_grid_sampling_risk(
                settings["canvas_n"], dx_in, dx_out, wavelength, distance
            )
            if risk > 1.0 + 1e-12:
                raise ValueError(f"unsafe Collins sampling in {name}: risk={risk:.3f} > 1")

        settings.update(
            eyepiece_z_m=eyepiece_z,
            eyepiece_focal_length_m=focal_length,
            eye_relief_m=eye_relief,
            pupil_diameter_m=pupil_diameter,
            pupil_center_x_m=pupil_cx,
            pupil_center_y_m=pupil_cy,
            dx_eyepiece_m=dx_eyepiece,
            dx_pupil_m=dx_pupil,
            dx_virtual_m=dx_virtual,
            virtual_distance_from_eyepiece_m=override,
            virtual_geometry=geometry,
        )

    return settings


def validate_optimization_config(config: Mapping[str, Any]) -> None:
    """Validate scalar options and virtual geometry without writing output."""
    _parse_settings(config)


def _pad_centered(field: torch.Tensor, factor: int) -> torch.Tensor:
    if int(factor) == 1:
        return field
    n = int(field.shape[-1])
    total = n * int(factor) - n
    before = total // 2
    after = total - before
    return torch_functional.pad(field, (before, after, before, after))


def _crop_centered(field: torch.Tensor, n: int) -> torch.Tensor:
    size = int(n)
    start_y = (int(field.shape[-2]) - size) // 2
    start_x = (int(field.shape[-1]) - size) // 2
    return field[start_y : start_y + size, start_x : start_x + size]


def _forward(
    phase: torch.Tensor,
    illumination: torch.Tensor,
    settings: Mapping[str, Any],
) -> tuple[torch.Tensor, dict[str, Any]]:
    slm_field = illumination.to(torch.complex64) * torch.exp(1j * phase)
    padded = _pad_centered(slm_field, int(settings["padding_factor"]))
    if settings["mode"] == "real_asm":
        full_field, metadata = propagate_real_asm(
            padded,
            wavelength_m=float(settings["wavelength_m"]),
            dx_m=float(settings["dx_slm_m"]),
            distance_m=float(settings["real_distance_m"]),
            propagation_model=str(settings["propagation_model"]),
        )
    else:
        full_field, metadata, _ = propagate_virtual_custom(
            padded,
            wavelength_m=float(settings["wavelength_m"]),
            dx_slm_m=float(settings["dx_slm_m"]),
            dx_eyepiece_m=float(settings["dx_eyepiece_m"]),
            dx_pupil_m=float(settings["dx_pupil_m"]),
            dx_virtual_m=float(settings["dx_virtual_m"]),
            real_image_z_m=float(settings["real_distance_m"]),
            eyepiece_z_m=float(settings["eyepiece_z_m"]),
            eyepiece_focal_length_m=float(settings["eyepiece_focal_length_m"]),
            eye_relief_m=float(settings["eye_relief_m"]),
            pupil_diameter_m=float(settings["pupil_diameter_m"]),
            pupil_center_x_m=float(settings["pupil_center_x_m"]),
            pupil_center_y_m=float(settings["pupil_center_y_m"]),
            virtual_distance_from_eyepiece_m=settings["virtual_distance_from_eyepiece_m"],
        )
    return _crop_centered(full_field, int(settings["n"])), metadata


def _loss_components(
    reconstruction_field: torch.Tensor,
    target_intensity: torch.Tensor,
    settings: Mapping[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    intensity = torch.abs(reconstruction_field).square()
    image_loss = amplitude_mse_loss(
        intensity, target_intensity, epsilon=float(settings["loss_epsilon"])
    )
    power_loss = (torch.mean(intensity) - torch.mean(target_intensity)).square()
    total_loss = image_loss + float(settings["power_weight"]) * power_loss
    return total_loss, image_loss, power_loss, intensity


def _history_record(
    iteration: int,
    total_loss: torch.Tensor,
    image_loss: torch.Tensor,
    power_loss: torch.Tensor,
) -> dict[str, float | int]:
    return {
        "iteration": int(iteration),
        "total_loss": float(total_loss.detach().cpu().item()),
        "image_loss": float(image_loss.detach().cpu().item()),
        "power_loss": float(power_loss.detach().cpu().item()),
    }


def run_hologram_optimization(
    config: Mapping[str, Any],
    out_dir: str | Path,
) -> dict[str, Any]:
    """Optimize one phase-only hologram with the configured differentiable model."""
    settings = _parse_settings(config)
    device = resolve_device(str(config.get("device", "auto")))
    target = load_target_intensity(
        dict(config.get("target", {}) or {}), n=int(settings["n"]), device=device
    ) * float(settings["target_gain"])
    illumination = load_illumination_amplitude(
        dict(config.get("illumination", {}) or {}), n=int(settings["n"]), device=device
    )

    generator = torch.Generator(device=device)
    generator.manual_seed(int(settings["seed"]))
    if settings["phase_initialization"] == "random":
        initial_phase = 2.0 * math.pi * torch.rand(
            (int(settings["n"]), int(settings["n"])),
            dtype=torch.float32,
            device=device,
            generator=generator,
        )
    else:
        initial_phase = torch.zeros(
            (int(settings["n"]), int(settings["n"])), dtype=torch.float32, device=device
        )
    phase_parameter = torch.nn.Parameter(initial_phase)
    sgd = torch.optim.SGD(
        [phase_parameter],
        lr=float(settings["learning_rate"]),
        momentum=float(settings["momentum"]),
        weight_decay=float(settings["weight_decay"]),
    )

    output = Path(out_dir)
    history: list[dict[str, float | int]] = []
    propagation_metadata: dict[str, Any] = {}
    start_time = time.perf_counter()
    for update_index in range(int(settings["iterations"])):
        sgd.zero_grad(set_to_none=True)
        wrapped_phase = torch.remainder(phase_parameter, 2.0 * math.pi)
        reconstruction_field, propagation_metadata = _forward(
            wrapped_phase, illumination, settings
        )
        total_loss, image_loss, power_loss, _ = _loss_components(
            reconstruction_field, target, settings
        )
        if not bool(torch.isfinite(total_loss).item()):
            raise RuntimeError(f"non-finite optimization loss at iteration {update_index}")
        history.append(_history_record(update_index, total_loss, image_loss, power_loss))
        total_loss.backward()
        if phase_parameter.grad is None or not bool(torch.isfinite(phase_parameter.grad).all().item()):
            raise RuntimeError(f"non-finite or missing phase gradient at iteration {update_index}")
        sgd.step()

        completed = update_index + 1
        checkpoint_interval = int(settings["checkpoint_interval"])
        if checkpoint_interval > 0 and completed % checkpoint_interval == 0:
            phase_np = (
                torch.remainder(phase_parameter.detach(), 2.0 * math.pi)
                .cpu()
                .numpy()
                .astype(np.float32, copy=False)
            )
            save_checkpoint_atomic(output / "checkpoints", iteration=completed, phase=phase_np)
        log_interval = int(settings["log_interval"])
        if log_interval > 0 and (completed == 1 or completed % log_interval == 0):
            print(
                f"[{completed:04d}/{settings['iterations']}] "
                f"loss={history[-1]['total_loss']:.7g} "
                f"image={history[-1]['image_loss']:.7g} "
                f"power={history[-1]['power_loss']:.7g}",
                flush=True,
            )

    with torch.no_grad():
        final_phase = torch.remainder(phase_parameter, 2.0 * math.pi)
        final_field, propagation_metadata = _forward(final_phase, illumination, settings)
        final_total, final_image, final_power, final_intensity = _loss_components(
            final_field, target, settings
        )
    history.append(
        _history_record(int(settings["iterations"]), final_total, final_image, final_power)
    )
    duration = time.perf_counter() - start_time

    summary: dict[str, Any] = {
        "mode": settings["mode"],
        "optimizer": "torch.optim.SGD",
        "iterations": int(settings["iterations"]),
        "initial_loss": history[0]["total_loss"],
        "final_loss": history[-1]["total_loss"],
        "initial_image_loss": history[0]["image_loss"],
        "final_image_loss": history[-1]["image_loss"],
        "initial_power_loss": history[0]["power_loss"],
        "final_power_loss": history[-1]["power_loss"],
        "duration_seconds": duration,
        "device": str(device),
        "seed": int(settings["seed"]),
        "n": int(settings["n"]),
        "canvas_n": int(settings["canvas_n"]),
        "padding_factor": int(settings["padding_factor"]),
        "phase_constraint": "phase_only_wrapped_0_to_2pi",
        "loss": "amplitude_mse_plus_weighted_absolute_power_mse",
        "per_iteration_peak_normalization": False,
        "propagation": propagation_metadata,
        "validation_boundary": (
            "Numerical scalar coherent simulation only; CPU smoke tests do not establish "
            "full-resolution GPU convergence, LCOS calibration, retinal perception, RGB, or experiment parity."
        ),
    }

    phase_np = final_phase.detach().cpu().numpy().astype(np.float32, copy=False)
    target_np = target.detach().cpu().numpy().astype(np.float32, copy=False)
    field_np = final_field.detach().cpu().numpy()
    intensity_np = final_intensity.detach().cpu().numpy().astype(np.float32, copy=False)
    save_optimization_outputs(
        output,
        phase=phase_np,
        target_intensity=target_np,
        reconstruction_field=field_np,
        reconstruction_intensity=intensity_np,
        loss_history=history,
        config=config,
        summary=summary,
        display_percentile=float(settings["display_percentile"]),
    )
    return summary
