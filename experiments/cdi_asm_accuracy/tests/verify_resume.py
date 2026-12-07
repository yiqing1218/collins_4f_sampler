"""Interrupt an isolated short run and check exact equivalence after resuming."""

import copy
import hashlib
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import torch
import yaml

import sys

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE.parents[1]), str(HERE / "src"), str(HERE / "tests")]

import training  # noqa: E402


class SimulatedInterruption(Exception):
    pass


def verify_resume():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = (HERE / "config.yaml").read_bytes()
    cfg = copy.deepcopy(yaml.safe_load(raw))
    cfg["optimization"].update(steps=4, checkpoint_interval=2)
    signature = hashlib.sha256(yaml.safe_dump(cfg).encode()).hexdigest()
    original_checkpoint = training.atomic_checkpoint
    case = next(training.cases(cfg))

    def interrupt_after_save(path, state):
        original_checkpoint(path, state)
        if state["completed"] == 2:
            raise SimulatedInterruption()

    with tempfile.TemporaryDirectory(prefix="cdi_asm_resume_") as root:
        resumed, uninterrupted = Path(root) / "resumed", Path(root) / "uninterrupted"
        resumed.mkdir()
        uninterrupted.mkdir()
        with patch.object(training, "cases", return_value=[case]):
            try:
                with patch.object(
                    training, "atomic_checkpoint", side_effect=interrupt_after_save
                ):
                    training.optimize(cfg, device, resumed, signature, resume=False)
            except SimulatedInterruption:
                pass
            else:
                raise AssertionError("The checkpoint interruption was never triggered")
            training.optimize(cfg, device, resumed, signature, resume=True)
            training.optimize(cfg, device, uninterrupted, signature, resume=False)
        path = Path("phase") / f"phi_{case[-1]}.npy"
        np.testing.assert_array_equal(
            np.load(resumed / path), np.load(uninterrupted / path)
        )
        log = Path("logs") / f"{case[-1]}.csv"
        np.testing.assert_array_equal(
            np.loadtxt(resumed / log, delimiter=",", skiprows=1)[:, :2],
            np.loadtxt(uninterrupted / log, delimiter=",", skiprows=1)[:, :2],
        )
    print("Checkpoint interruption and exact recovery passed")


if __name__ == "__main__":
    verify_resume()
