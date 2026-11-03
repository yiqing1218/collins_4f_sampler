"""Fixed-grid 4F propagation: F -> lens -> 2F -> lens -> F."""
from pathlib import Path
import csv
import json
import math

import numpy as np
import torch
from PIL import Image

from .asm import angular_spectrum_propagate, thin_lens_phase
from .input_field import make_initial_field
from .optics import circular_aperture_mask
from .io_utils import save_float32_tiff, save_gray_png16, phase_to_uint16, save_overview_uint16


def trajectory(u, positions, *, wavelength, dx, f, aperture=None, model="paraxial"):
    """Observe full-grid fields; only physical elements update the source.

    At a lens plane the sample is after modulation. At a coincident aperture
    the lens acts first. Observation count never changes the propagated state.
    """
    ap = aperture or {}
    events = [(f, "lens"), (3*f, "lens")]
    if ap.get("enabled", False):
        za = float(ap.get("position_z_m", 2*f))
        if not 0 <= za <= 4*f:
            raise ValueError("aperture position must lie in [0, 4f]")
        events.append((za, "aperture"))
    events.sort(key=lambda e: (e[0], e[1] != "lens"))
    source, source_z, event_index = u, 0.0, 0
    lens = thin_lens_phase(u.shape[0], wavelength_m=wavelength, dx_m=dx,
                           focal_length_m=f, device=u.device, dtype=u.dtype)
    def propagate(field, dz):
        return angular_spectrum_propagate(field, wavelength_m=wavelength,
                                         dx_m=dx, distance_m=dz, model=model)
    for z in positions:
        while event_index < len(events) and events[event_index][0] <= z + 1e-12:
            ze, kind = events[event_index]
            source = propagate(source, ze-source_z)
            if kind == "lens":
                source = source * lens
            else:
                mask = circular_aperture_mask(u.shape[0], dx_m=dx,
                    diameter_m=float(ap["diameter_m"]),
                    center_x_m=float(ap.get("center_x_m", 0)),
                    center_y_m=float(ap.get("center_y_m", 0)), device=u.device)
                source = source * mask
            source_z = ze
            event_index += 1
        yield float(z), propagate(source, float(z)-source_z)


def preview(a):
    """Smooth asinh tone curve; no percentile clipping of bright structure."""
    peak = float(np.max(a))
    if peak == 0:
        return np.zeros(a.shape, np.uint16)
    return np.rint(65535*np.arcsinh(100*a/peak)/np.arcsinh(100)).astype(np.uint16)


def run_sequential(cfg, out_dir):
    from .pipeline import resolve_device, plane_label
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = int(cfg.get("n", 1000))
    factor = int(cfg.get("padding_factor", 8))
    if factor < 2:
        raise ValueError("padding_factor must be >= 2; retain a propagation guard band")
    dx = float(cfg.get("pixel_pitch_m", 2e-6))
    wl = float(cfg.get("wavelength_m", 532e-9))
    f = float(cfg.get("focal_length_m", .05))
    power = float(cfg.get("input_total_power_w", .001))
    count = int(cfg.get("sample_count", 21))
    if min(dx, wl, f, power) <= 0 or count < 2:
        raise ValueError("physical parameters must be positive and sample_count >= 2")
    device = resolve_device(cfg.get("device", "auto"))
    _, _, initial = make_initial_field(n, device=device)
    initial *= math.sqrt(power / (float(torch.sum(abs(initial).double()**2))*dx**2))
    m = factor*n
    saved_n = int(cfg.get("output_n", min(m,3*n)))
    if not 1 <= saved_n <= m:
        raise ValueError("output_n must be within the full computation grid")
    saved_start = m//2-saved_n//2
    start = m//2-n//2
    field = torch.zeros((m,m), dtype=initial.dtype, device=device)
    field[start:start+n,start:start+n] = initial
    ap = cfg.get("circular_aperture", cfg.get("fourier_aperture", {}))
    model = cfg.get("propagation_model", "paraxial")
    virtual = cfg.get("virtual_image", {})
    if virtual.get("enabled", False):
        from .pipeline import _save_branch_field
        distance = float(virtual.get("distance_from_lens_m",f))
        if distance <= 0:
            raise ValueError("virtual image distance must be positive")
        lens_field = list(trajectory(field,[f],wavelength=wl,dx=dx,f=f,aperture=ap,model=model))[-1][1]
        back = angular_spectrum_propagate(lens_field,wavelength_m=wl,dx_m=dx,distance_m=-distance,model=model)
        _save_branch_field(out/"virtual_image",back,dx_m=dx)
    positions = np.linspace(0,4*f,count)
    rows, thumbs, labels = [], [], []
    folders = ["intensity_raw", "amplitude_raw", "phase_raw", "intensity_png", "amplitude_png", "phase_png", "complex_field", "intensity_float32_tiff"]
    for folder in folders:
        (out/folder).mkdir(exist_ok=True)
    np.save(out/"x_m.npy", (np.arange(saved_n)-saved_n//2)*dx)
    for idx,(z,u) in enumerate(trajectory(field, positions, wavelength=wl, dx=dx, f=f, aperture=ap, model=model)):
        full_i = abs(u).square()
        total = float(full_i.double().sum())
        edge = max(1,m//20)
        inner = float(full_i[edge:-edge,edge:-edge].double().sum())
        del full_i
        a = u[saved_start:saved_start+saved_n,saved_start:saved_start+saved_n].detach().cpu().numpy()
        amp = abs(a).astype(np.float32)
        intensity = amp**2
        phase = np.angle(a).astype(np.float32)
        stem = f"{idx:02d}_z{z*1000:06.1f}mm"
        if cfg.get("save_raw_fields", True) or cfg.get("asm_comparison",{}).get("enabled",False):
            for folder, data in [("amplitude_raw",amp),("intensity_raw",intensity),("phase_raw",phase)]:
                np.save(out/folder/(stem+".npy"),data)
        if cfg.get("save_raw_complex", True):
            np.save(out/"complex_field"/(stem+".npy"),a)
        if cfg.get("save_raw_fields", True):
            save_float32_tiff(intensity,out/"intensity_float32_tiff"/(stem+".tiff"))
        img = preview(intensity)
        save_gray_png16(img,out/"intensity_png"/(stem+".png"))
        save_gray_png16(preview(amp),out/"amplitude_png"/(stem+".png"))
        save_gray_png16(phase_to_uint16(phase),out/"phase_png"/(stem+".png"))
        thumbs.append(np.asarray(Image.fromarray(img).resize((320,320))))
        labels.append(f"{z*1000:.0f} mm | {plane_label(z,f)}")
        rows.append(dict(z_m=z,dx_m=dx,field_width_m=saved_n*dx,total_power_w=total*dx**2,
                         saved_window_power_w=float(intensity.sum(dtype=np.float64))*dx**2,
                         outer_5_percent_power_fraction=(total-inner)/total if total else 0))
        print(f"[{idx+1}/{count}] z={z*1000:.1f} mm, saved FOV={saved_n*dx*1000:.3f} mm, P(full)={total*dx**2:.6g} W",flush=True)
    with (out/"sampling_positions.csv").open("w",newline="",encoding="utf-8") as h:
        writer=csv.DictWriter(h,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    if cfg.get("save_overview",True):
        save_overview_uint16(thumbs,labels,out/"overview_intensity.png",columns=5)
        save_overview_uint16(thumbs[:int(np.searchsorted(positions,f,side="right"))],labels[:int(np.searchsorted(positions,f,side="right"))],out/"before_lens1.png",columns=3)
    summary=dict(method="F -> lens -> 2F -> lens -> F", propagation_model=model,
                 numerical_method="fixed-grid spectral Fresnel (paraxial) or exact ASM",
                 input_n=n,computed_n=m,output_n=saved_n,dx_m=dx,field_width_m=saved_n*dx,computation_width_m=m*dx,
                 padding_factor=factor,raw_intensity_units="W/m^2",display="per-plane asinh",
                 max_edge_power_fraction=max(r["outer_5_percent_power_fraction"] for r in rows),
                 note="Full padded grid retained between elements. Edge power is a diagnostic, not a convergence proof.")
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (out/"config_used.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    comparison = cfg.get("asm_comparison", {})
    if comparison.get("enabled", False):
        reference = dict(cfg, propagation_model="exact", asm_comparison={"enabled":False},
                         virtual_image={"enabled":False})
        run_sequential(reference,out/"asm_comparison")
        metrics=[]
        for path in sorted((out/"intensity_raw").glob("*.npy")):
            a=np.load(path).astype(np.float64)
            b=np.load(out/"asm_comparison"/"intensity_raw"/path.name).astype(np.float64)
            den=np.linalg.norm(a)
            metrics.append(dict(plane=path.stem,relative_intensity_l2=float(np.linalg.norm(a-b)/den) if den else None))
        (out/"asm_comparison"/"comparison.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    return summary
