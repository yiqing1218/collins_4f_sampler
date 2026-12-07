"""Supplemental diagnostics for finite-window and optimization sensitivity."""

import copy
import math

import torch

from accuracy_optics import field_errors
from propagation_run import a_candidate, a_reference, a_setup, save_tensor, write_csv
from training import TRAIN_MODELS, gradient_check
from via_model import ViaSystem, setup_shared


def run_diagnostics(cfg, device, out):
    p, v, r, a = (cfg[key] for key in ("physical", "via", "reference", "propagation"))
    initial, targets = setup_shared(cfg, device)
    reference = ViaSystem(
        cfg,
        device,
        "R",
        samples=r["pupil_samples"][-1],
        order=r["pixel_quadrature_orders"][-1],
    )
    unit = v["intensity_unit"]
    truth, ref_loss, _ = gradient_check(reference, initial, targets[None], unit)
    save_tensor(out / "gradient_R_initial.npy", truth)
    rows = []
    for scale in p["scales"]:
        for label, method in TRAIN_MODELS.items():
            model = ViaSystem(cfg, device, method, scale)
            grad, loss, _ = gradient_check(model, initial, targets[None], unit)
            rows.append(
                dict(
                    method=label,
                    scale=scale,
                    reference_loss=ref_loss,
                    training_loss=loss,
                    cosine_to_R=float(
                        torch.nn.functional.cosine_similarity(
                            grad.flatten(), truth.flatten(), dim=0
                        )
                    ),
                    gradient_relative_l2=float((grad - truth).norm() / truth.norm()),
                )
            )
            save_tensor(out / f"gradient_{label}_{scale}x_initial.npy", grad)
    write_csv(out / "gradient_diagnostic.csv", rows)
    print("Initial gradients vs R saved for all eight training settings", flush=True)

    wider = copy.deepcopy(cfg)
    wider["propagation"]["asm_window_m"] = a["asm_larger_window_m"]
    windows = []
    with torch.no_grad():
        setup = a_setup(cfg, device)
        a_truth = a_reference(cfg, setup, r["pixel_quadrature_orders"][-1])
        d_range = setup[-1]
        b_truth = reference(initial) / math.sqrt(unit)
        for scale in p["scales"]:
            a_lo, size_lo = a_candidate(cfg, setup, "ASM-BL", scale)
            a_hi, size_hi = a_candidate(wider, setup, "ASM-BL", scale)
            for plane, lo, hi, ref in zip(
                ("Focal", "Defocused"), a_lo, a_hi, a_truth, strict=True
            ):
                windows.append(
                    dict(
                        experiment="A",
                        scale=scale,
                        plane=plane,
                        nominal_fft_shape=size_lo,
                        wider_fft_shape=size_hi,
                        nominal_vs_R_psnr_db=field_errors(lo, ref, d_range)[
                            "intensity_PSNR_dB"
                        ],
                        wider_vs_R_psnr_db=field_errors(hi, ref, d_range)[
                            "intensity_PSNR_dB"
                        ],
                        nominal_vs_R_complex_nrmse=field_errors(lo, ref, d_range)[
                            "complex_NRMSE"
                        ],
                        wider_vs_R_complex_nrmse=field_errors(hi, ref, d_range)[
                            "complex_NRMSE"
                        ],
                        **field_errors(lo, hi, d_range),
                    )
                )
            b_lo = ViaSystem(cfg, device, "ASM-BL", scale)
            b_hi = ViaSystem(wider, device, "ASM-BL", scale)
            lower = b_lo(initial) / math.sqrt(unit)
            higher = b_hi(initial) / math.sqrt(unit)
            for si, pupil in enumerate(v["pupils"]):
                for di, depth in enumerate(v["depths_m"]):
                    lo, hi, ref = lower[si, di], higher[si, di], b_truth[si, di]
                    windows.append(
                        dict(
                            experiment="B-initial",
                            scale=scale,
                            plane=depth,
                            pupil=pupil,
                            nominal_fft_shape=b_lo.padded_shape,
                            wider_fft_shape=b_hi.padded_shape,
                            nominal_vs_R_psnr_db=field_errors(
                                lo, ref, v["target_peak"]
                            )["intensity_PSNR_dB"],
                            wider_vs_R_psnr_db=field_errors(hi, ref, v["target_peak"])[
                                "intensity_PSNR_dB"
                            ],
                            nominal_vs_R_complex_nrmse=field_errors(
                                lo, ref, v["target_peak"]
                            )["complex_NRMSE"],
                            wider_vs_R_complex_nrmse=field_errors(
                                hi, ref, v["target_peak"]
                            )["complex_NRMSE"],
                            **field_errors(lo, hi, v["target_peak"]),
                        )
                    )
    write_csv(out / "asm_window_sensitivity.csv", windows)
    print("Additional FFT window sensitivity checks saved", flush=True)

    # Resolve how much of the highest-refinement ASM residual responds to its
    # numerical window. This is a sensitivity series outside the main grid.
    extension = []
    scale = max(p["scales"])
    with torch.no_grad():
        for width in a["asm_window_diagnostic_m"]:
            values, size = a_candidate(cfg, setup, "ASM-BL", scale, width)
            for plane, value, ref in zip(
                ("Focal", "Defocused"), values, a_truth, strict=True
            ):
                extension.append(
                    dict(
                        scale=scale,
                        plane=plane,
                        requested_fft_window_m=width,
                        fft_shape=size,
                        **field_errors(value, ref, d_range),
                    )
                )
    write_csv(out / "asm_high_refinement_window.csv", extension)
