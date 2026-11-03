"""One SGD objective for monochrome and RGBD, with separately timed evaluation."""

from dataclasses import dataclass
import math
import time

import torch

from .paper_metrics import image_metrics
from .paper_optics import OpticalSystem, positive


@dataclass
class OptimizationResult:
    phase: torch.Tensor  # [color,H,W]
    model_fields: torch.Tensor  # [depth,color,H,W]
    evaluation_fields: torch.Tensor
    history: list[dict]


def synchronize(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reconstruct_colors(
    system: OpticalSystem,
    phase: torch.Tensor,
    distances: list[float],
    wavelengths: list[float],
    method: str,
):
    return torch.stack(
        [
            system.reconstruct(p, wavelength_m=wl, method=method, distances_m=distances)
            for p, wl in zip(phase, wavelengths, strict=True)
        ],
        dim=1,
    )


def reconstruction_loss(
    fields: torch.Tensor, target: torch.Tensor, *, power_weight: float
):
    intensity = abs(fields).square()
    image = (torch.sqrt(intensity + 1e-8) - torch.sqrt(target + 1e-8)).square().mean()
    power = (intensity.mean((-2, -1)) - target.mean((-2, -1))).square().mean()
    return image + power_weight * power


def validate_settings(settings: dict):
    iterations = int(settings.get("iterations", 100))
    record_every = int(settings.get("record_every", 10))
    if iterations < 1 or record_every < 1:
        raise ValueError("iterations and record_every must be positive")
    positive(settings.get("learning_rate", 10), "learning rate")
    positive(settings.get("target_gain", 0.1), "target gain")
    momentum, weight = (
        float(settings.get("momentum", 0.9)),
        float(settings.get("power_weight", 0.05)),
    )
    if not math.isfinite(momentum) or not 0 <= momentum < 1:
        raise ValueError("momentum must be in [0,1)")
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("power weight must be finite and nonnegative")


def optimize_phase(
    system: OpticalSystem,
    method: str,
    target: torch.Tensor,
    distances_m: list[float],
    wavelengths_m: list[float],
    settings: dict,
    *,
    device="cpu",
) -> OptimizationResult:
    """Train one phase per color jointly against every depth layer.

    All methods use the same initialization and SGD. Final metrics always use
    the full ASM eyepiece/pupil system; the model's own prediction is also kept.
    Optimization time includes synchronized forward/backward/update work only;
    metric evaluation and disk I/O are excluded and reported separately.
    """
    validate_settings(settings)
    device = torch.device(device)
    if target.shape != (len(distances_m), len(wavelengths_m), system.n, system.n):
        raise ValueError("target must have shape [depth,color,n,n]")
    if not torch.isfinite(target).all() or (target < 0).any():
        raise ValueError("target intensities must be finite and nonnegative")
    system.validate_sampling(wavelengths_m, distances_m, [method])
    target = target.to(device)
    generator = torch.Generator(device=device).manual_seed(
        int(settings.get("seed", 13))
    )
    phase = torch.nn.Parameter(
        2
        * math.pi
        * torch.rand(
            (len(wavelengths_m), system.n, system.n), generator=generator, device=device
        )
    )
    optimizer = torch.optim.SGD(
        [phase],
        lr=float(settings.get("learning_rate", 10)),
        momentum=float(settings.get("momentum", 0.9)),
    )
    weight = float(settings.get("power_weight", 0.05))
    iterations, interval = (
        int(settings.get("iterations", 100)),
        int(settings.get("record_every", 10)),
    )
    history, optimization_seconds = [], 0.0
    data_range = positive(settings.get("target_gain", 0.1), "target gain")
    target_np = target.detach().cpu().numpy().reshape(-1, system.n, system.n)

    def record(step):
        synchronize(device)
        start = time.perf_counter()
        with torch.no_grad():
            current = torch.remainder(phase, 2 * math.pi)
            model = reconstruct_colors(
                system, current, distances_m, wavelengths_m, method
            )
            common = (
                model
                if method == "asm_exact"
                else reconstruct_colors(
                    system, current, distances_m, wavelengths_m, "asm_exact"
                )
            )
            loss = float(reconstruction_loss(model, target, power_weight=weight))
            intensity = (
                abs(common).square().cpu().numpy().reshape(-1, system.n, system.n)
            )
        metrics = image_metrics(intensity, target_np, data_range=data_range)
        synchronize(device)
        history.append(
            dict(
                iteration=step,
                optimization_seconds=optimization_seconds,
                evaluation_seconds=time.perf_counter() - start,
                loss=loss,
                **metrics,
            )
        )
        return model.detach(), common.detach()

    model_fields, evaluation_fields = record(0)
    for step in range(1, iterations + 1):
        synchronize(device)
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        fields = reconstruct_colors(system, phase, distances_m, wavelengths_m, method)
        loss = reconstruction_loss(fields, target, power_weight=weight)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss in {method} at iteration {step}")
        loss.backward()
        if phase.grad is None or not torch.isfinite(phase.grad).all():
            raise RuntimeError(f"non-finite phase gradient in {method}")
        optimizer.step()
        synchronize(device)
        optimization_seconds += time.perf_counter() - start
        if step % interval == 0 or step == iterations:
            model_fields, evaluation_fields = record(step)
    return OptimizationResult(
        torch.remainder(phase.detach(), 2 * math.pi),
        model_fields,
        evaluation_fields,
        history,
    )
