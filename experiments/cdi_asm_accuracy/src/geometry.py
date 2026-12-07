"""Save dimensions and camera registration for the shared physical model."""

import json

import torch

from accuracy_optics import eyepiece_abcd
from via_model import angular_axes


def save_geometry(cfg, out):
    p, a, v, r = (cfg[name] for name in ("physical", "propagation", "via", "reference"))
    focal, pitch = p["focal_length_m"], p["pixel_pitch_m"]
    ny, nx = p["output_shape"]
    phi_shape = p["slm_shape"]
    prop = {}
    for name, z2 in (("Focal", focal), ("Defocused", focal + a["defocus_m"])):
        prop[name] = dict(
            z1_m=a["slm_to_lens_m"],
            z2_m=z2,
            abcd=eyepiece_abcd(a["slm_to_lens_m"], z2, focal).tolist(),
            observation_fov_yx_m=a["fov_m"],
            observation_pitch_yx_m=[a["fov_m"][0] / ny, a["fov_m"][1] / nx],
        )
    via = {}
    angles = angular_axes(cfg, torch.device("cpu"))
    for name, (px, py, pz) in v["pupils"].items():
        z2 = v["eye_relief_m"] + pz
        diameter = v["pupil_diameter_m"]
        state = dict(
            center_xyz_relative_to_nominal_m=[px, py, pz],
            z1_m=v["slm_to_lens_m"],
            z2_m=z2,
            slm_to_pupil_abcd=eyepiece_abcd(v["slm_to_lens_m"], z2, focal).tolist(),
            pupil_bounds_yx_m=[[c - diameter / 2, c + diameter / 2] for c in (py, px)],
            training_pupil_pitch_m=diameter / v["training_pupil_samples"],
            reference_pupil_pitches_m=[diameter / n for n in r["pupil_samples"]],
            observations={},
        )
        for depth_name, depth in v["depths_m"].items():
            distance = depth + z2
            sensor = v["sensor_distance_m"]
            nominal = depth + v["eye_relief_m"]
            camera_coords = [
                sensor * (center - angle * nominal) / distance
                for center, angle in zip((py, px), angles)
            ]
            state["observations"][depth_name] = dict(
                depth_from_eyepiece_m=depth,
                distance_from_pupil_m=distance,
                sensor_distance_m=sensor,
                effective_eye_focal_length_m=1 / (1 / sensor + 1 / distance),
                virtual_plane_fov_yx_m=[
                    nominal * v["reference_angle_width_rad"] * ny / nx,
                    nominal * v["reference_angle_width_rad"],
                ],
                camera_sensor_center_ordered_limits_yx_m=[
                    [float(q[0]), float(q[-1])] for q in camera_coords
                ],
                camera_sensor_signed_pitch_yx_m=[
                    float(q[1] - q[0]) for q in camera_coords
                ],
            )
        via[name] = state
    result = dict(
        slm_bounds_yx_m=[[-n * pitch / 2, n * pitch / 2] for n in phi_shape],
        phase_shape_yx=phi_shape,
        sampled_input_grids={
            s: dict(shape_yx=[n * s for n in phi_shape], dx_m=pitch / s, dy_m=pitch / s)
            for s in p["scales"]
        },
        output_shape_yx=p["output_shape"],
        experiment_a=prop,
        experiment_b=via,
        asm_window_strategy=(
            "Centered insertion of the physical ZOH samples; same padded grid through both FFT segments "
            "and the lens. Retain requested ROI or pupil grid via 8-point uniform physical interpolation. "
            "Exact FFT size for each run is in the propagation CSV or training metadata."
        ),
        czt_window_strategy=(
            "No physical padding. Bluestein convolution uses next power of two >= N_in+N_out-1. "
            "Pupil is applied before camera integration and exact disk-square area weights are used."
        ),
    )
    (out / "geometry.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
