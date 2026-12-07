"""Eight phase-only runs, atomic checkpoints, and independent reevaluation."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time

import numpy as np
import torch

from accuracy_optics import field_errors, intensity, physical_field
from propagation_run import save_tensor, write_csv
from src.paper_metrics import image_metrics
from accuracy_optics import synchronize
from via_model import ViaSystem, setup_shared


TRAIN_MODELS = {"ASM-VIA": "ASM-BL", "CDI-VIA": "CDI-CZT"}


def cases(cfg):
    for scale in cfg["physical"]["scales"]:
        for label, method in TRAIN_MODELS.items():
            yield label, method, scale, f"{label}_{scale}x"


def array_digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()


def atomic_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def normalized_image(model, phase, unit):
    return intensity(model(phase)) / unit


def gradient_check(model, phase, targets, unit):
    phase = phase.detach().clone().requires_grad_(True)
    prediction = normalized_image(model, phase, unit)
    loss = (prediction - targets).square().mean()
    (gradient,) = torch.autograd.grad(loss, phase)
    if not torch.isfinite(gradient).all() or gradient.norm() <= 0:
        raise RuntimeError("Full 12-view loss has an invalid gradient")
    return (
        gradient.detach(),
        float(loss.detach()),
        float(prediction.detach().mean((-2, -1)).min()),
    )


def optimize(cfg, device, out, config_hash, resume):
    o, v, p = (cfg[key] for key in ("optimization", "via", "physical"))
    initial, target = setup_shared(cfg, device)
    initial_hash, target_hash = array_digest(initial), array_digest(target)
    unit = v["intensity_unit"]
    subdirs = {name: out / name for name in ("phase", "logs", "checkpoints")}
    for directory in subdirs.values():
        directory.mkdir(exist_ok=True)

    for label, method, scale, tag in cases(cfg):
        ckpt = subdirs["checkpoints"] / f"{tag}.pt"
        phase_path = subdirs["phase"] / f"phi_{tag}.npy"
        log_path = subdirs["logs"] / f"{tag}.csv"
        meta_path = subdirs["logs"] / f"{tag}.json"
        signature = dict(
            config_hash=config_hash,
            model=method,
            scale=scale,
            initial_sha256=initial_hash,
            target_sha256=target_hash,
            phase_count=initial.numel(),
            device=str(device),
        )
        history = []
        phase = torch.nn.Parameter(initial.detach().clone())
        adam = torch.optim.Adam(
            [phase], lr=o["learning_rate"], betas=tuple(o["betas"]), eps=o["eps"]
        )
        completed, elapsed = 0, 0.0
        if ckpt.exists():
            if not resume:
                raise RuntimeError(
                    f"{tag} checkpoint exists; use --resume or a new output directory"
                )
            saved = torch.load(ckpt, map_location=device, weights_only=True)
            if saved["signature"] != signature:
                raise RuntimeError(f"Incompatible checkpoint: {ckpt}")
            with torch.no_grad():
                phase.copy_(saved["phase"])
            adam.load_state_dict(saved["adam"])
            completed, elapsed, history = (
                saved["completed"],
                saved["seconds"],
                saved["history"],
            )
            if (
                completed == o["steps"]
                and len(history) == o["steps"] + 1
                and phase_path.exists()
                and meta_path.exists()
            ):
                print(f"{tag}: already finished", flush=True)
                continue
        elif phase_path.exists():
            raise RuntimeError(f"Phase exists without its checkpoint: {phase_path}")

        print(f"B: {tag}, starting at {completed}/{o['steps']}", flush=True)
        synchronize(device)
        build_start = time.perf_counter()
        model = ViaSystem(cfg, device, method, scale)
        synchronize(device)
        build_time = time.perf_counter() - build_start
        grad, initial_loss, min_initial_image = gradient_check(
            model, initial, target[None], unit
        )
        if min_initial_image < v["min_mean_reconstruction"]:
            raise RuntimeError(
                f"{tag}: a training view has effectively no light at initialization"
            )
        del grad
        for step in range(completed, o["steps"]):
            start = time.perf_counter()
            adam.zero_grad(set_to_none=True)
            prediction = normalized_image(model, phase, unit)
            loss = (prediction - target[None]).square().mean()
            loss.backward()
            loss_value = float(loss.detach())
            if not math.isfinite(loss_value) or not torch.isfinite(phase.grad).all():
                raise RuntimeError(f"{tag}: nonfinite loss or gradient at step {step}")
            adam.step()
            synchronize(device)
            elapsed += time.perf_counter() - start
            history.append(dict(step=step, loss=loss_value, training_seconds=elapsed))
            if (step + 1) % o["checkpoint_interval"] == 0 or step + 1 == o["steps"]:
                atomic_checkpoint(
                    ckpt,
                    dict(
                        signature=signature,
                        phase=phase.detach(),
                        adam=adam.state_dict(),
                        completed=step + 1,
                        seconds=elapsed,
                        history=history,
                    ),
                )
                write_csv(log_path, history)
                print(
                    f"B: {tag} {step + 1}/{o['steps']} loss={loss_value:.7f} elapsed={elapsed:.1f}s",
                    flush=True,
                )
        with torch.no_grad():
            final = float(
                (normalized_image(model, phase, unit) - target[None]).square().mean()
            )
            if not math.isfinite(final):
                raise RuntimeError(f"{tag}: nonfinite final loss")
            final_phase = phase.remainder(2 * math.pi)
            if len(history) == o["steps"]:
                history.append(
                    dict(step=o["steps"], loss=final, training_seconds=elapsed)
                )
            atomic_checkpoint(
                ckpt,
                dict(
                    signature=signature,
                    phase=phase.detach(),
                    adam=adam.state_dict(),
                    completed=o["steps"],
                    seconds=elapsed,
                    history=history,
                ),
            )
            write_csv(log_path, history)
            save_tensor(phase_path, final_phase)
            dx = p["pixel_pitch_m"] / scale
            meta = dict(
                signature,
                method=label,
                steps=o["steps"],
                seed=o["seed"],
                optimizer="Adam",
                learning_rate=o["learning_rate"],
                betas=o["betas"],
                eps=o["eps"],
                slm_shape=p["slm_shape"],
                sampled_slm_shape=[n * scale for n in p["slm_shape"]],
                slm_grid_dx_m=dx,
                slm_grid_dy_m=dx,
                pupil_pitch_m=model.pupil_step,
                pupil_samples=v["training_pupil_samples"],
                propagation_fft_shape=model.padded_shape,
                fft_window_yx_m=None
                if model.padded_shape is None
                else [n * dx for n in model.padded_shape],
                initial_loss=initial_loss,
                final_loss=final,
                min_initial_image=min_initial_image,
                training_seconds=elapsed,
                build_seconds_last_session=build_time,
                final_phase_sha256=array_digest(final_phase),
            )
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(
                f"B: {tag} finished, loss {initial_loss:.7f} -> {final:.7f}", flush=True
            )
        del model, prediction, loss
        if device.type == "cuda":
            torch.cuda.empty_cache()


def evaluate(cfg, device, out):
    v, r = cfg["via"], cfg["reference"]
    _, target = setup_shared(cfg, device)
    target_np = target.cpu().numpy()
    result_dir = out / "reference_reconstructions"
    result_dir.mkdir(exist_ok=True)
    levels, orders = r["pupil_samples"], r["pixel_quadrature_orders"]
    previous = ViaSystem(cfg, device, "R", samples=levels[-2], order=orders[-2])
    reference = ViaSystem(cfg, device, "R", samples=levels[-1], order=orders[-1])
    rows, summaries, refinements = [], [], []
    for label, _, scale, tag in cases(cfg):
        phi = torch.from_numpy(
            np.load(out / "phase" / f"phi_{tag}.npy", allow_pickle=False)
        ).to(device)
        meta = json.loads((out / "logs" / f"{tag}.json").read_text(encoding="utf-8"))
        if (
            list(phi.shape) != cfg["physical"]["slm_shape"]
            or array_digest(phi) != meta["final_phase_sha256"]
        ):
            raise RuntimeError(f"Invalid phase file: {tag}")
        with torch.no_grad():
            raw = reference(phi)
            lower = previous(phi)
            output = intensity(raw) / v["intensity_unit"]
            output_np = output.cpu().numpy()
            output_lo_np = (intensity(lower) / v["intensity_unit"]).cpu().numpy()
            save_tensor(result_dir / f"{tag}_complex_physical.npy", raw)
            save_tensor(result_dir / f"{tag}_R_lower_complex_physical.npy", lower)
            save_tensor(result_dir / f"{tag}_intensity.npy", output)
            pupil = reference.pupil(physical_field(phi))
            pupil_energy = (
                (
                    (intensity(pupil) * reference.weights).sum((-2, -1))
                    * reference.pupil_step**2
                )
                .cpu()
                .numpy()
            )
        current = []
        for si, state in enumerate(v["pupils"]):
            for di, depth in enumerate(v["depths_m"]):
                image, truth = output_np[si, di], target_np[di]
                metrics = image_metrics(image, truth, data_range=v["target_peak"])
                coarse = image_metrics(
                    output_lo_np[si, di], truth, data_range=v["target_peak"]
                )
                mean = float(image.mean(dtype=np.float64))
                if mean < v["min_mean_reconstruction"]:
                    raise RuntimeError(
                        f"Effectively dark reconstruction: {tag}, {state}, {depth}"
                    )
                change = field_errors(
                    lower[si, di] / math.sqrt(v["intensity_unit"]),
                    raw[si, di] / math.sqrt(v["intensity_unit"]),
                    v["target_peak"],
                )
                psnr_shift = metrics["psnr_db"] - coarse["psnr_db"]
                ssim_shift = metrics["ssim"] - coarse["ssim"]
                stable = (
                    change["complex_NRMSE"] < r["max_b_complex_nrmse"]
                    and change["intensity_NRMSE"] < r["max_b_intensity_nrmse"]
                    and abs(psnr_shift) < r["max_b_psnr_change_db"]
                    and abs(ssim_shift) < r["max_b_ssim_change"]
                )
                refinements.append(
                    dict(
                        experiment="B-evaluation",
                        method=label,
                        scale=scale,
                        plane=depth,
                        pupil=state,
                        comparison="optimized-phase",
                        low=levels[-2],
                        high=levels[-1],
                        metric_psnr_change_db=psnr_shift,
                        metric_ssim_change=ssim_shift,
                        passed=stable,
                        **change,
                    )
                )
                current.append(
                    dict(
                        method=label,
                        scale=scale,
                        pupil=state,
                        depth=depth,
                        depth_m=v["depths_m"][depth],
                        pupil_xyz_m=v["pupils"][state],
                        reference_samples=levels[-1],
                        data_range=v["target_peak"],
                        mean_intensity=mean,
                        mean_target_intensity=float(truth.mean()),
                        pupil_integrated_irradiance_m2=float(pupil_energy[si]),
                        peak_intensity=float(image.max()),
                        reference_psnr_change_dB=psnr_shift,
                        reference_ssim_change=ssim_shift,
                        **metrics,
                    )
                )
        rows.extend(current)
        summaries.append(
            dict(
                meta,
                mean_psnr_db=float(np.mean([view["psnr_db"] for view in current])),
                worst_psnr_db=min(view["psnr_db"] for view in current),
                mean_ssim=float(np.mean([view["ssim"] for view in current])),
                worst_ssim=min(view["ssim"] for view in current),
                max_reference_psnr_change_db=max(
                    abs(view["reference_psnr_change_dB"]) for view in current
                ),
                mean_reference_psnr_change_db=float(
                    np.mean([view["reference_psnr_change_dB"] for view in current])
                ),
                min_mean_intensity=min(view["mean_intensity"] for view in current),
            )
        )
        print(f"R: {tag} mean PSNR={summaries[-1]['mean_psnr_db']:.5f} dB", flush=True)
    write_csv(out / "evaluation_per_view.csv", rows)
    write_csv(out / "optimization_metrics.csv", summaries)
    write_csv(out / "reference_evaluation_convergence.csv", refinements)
    with (out / "reference_convergence.csv").open(
        encoding="utf-8", newline=""
    ) as source:
        baseline = [
            row for row in csv.DictReader(source) if row["experiment"] != "B-evaluation"
        ]
    write_csv(out / "reference_convergence.csv", baseline + refinements)
    if not all(row["passed"] for row in refinements):
        print(
            "Some optimized-phase reference refinement thresholds failed; see reference_evaluation_convergence.csv",
            flush=True,
        )
