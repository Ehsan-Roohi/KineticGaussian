from __future__ import annotations

import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch


SRC = Path(__file__).resolve().parents[1] / "dvm" / "src"
sys.path.insert(0, str(SRC))

from dvm_bgk_normal_shock_conservative_hmom_densemicro import (
    atomic_save_restart_checkpoint,
    load_restart_checkpoint,
    new_shakhov_positivity_diagnostics,
)
from dvm_temporal_convergence import TemporalConvergenceTracker


def solver_args() -> Namespace:
    return Namespace(
        M1=3.0,
        gamma=5.0 / 3.0,
        rho1=1.0,
        T1=1.0,
        xhalf_mfp=6.0,
        nx=3,
        nvx=2,
        nvy=1,
        nvz=1,
        vmax=4.0,
        grid_mode="uniform",
        cfl=0.75,
        corr_iters=5,
        collision_model="shakhov",
        prandtl=2.0 / 3.0,
        viscosity_exponent=0.5,
        dtype="float64",
        steps=100,
    )


def profiles(scale: float) -> dict[str, np.ndarray]:
    base = np.array([1.0, 1.5, 2.0]) * scale
    return {
        "rho": base,
        "ux": 2.0 * base,
        "T": 3.0 * base,
        "qx": -base,
        "sig": 0.5 * base,
        "M300": 0.25 * base,
        "M400neq": 0.75 * base,
    }


class DvmRestartCheckpointTest(unittest.TestCase):
    def test_round_trip_restores_solver_state(self) -> None:
        args = solver_args()
        dtype = torch.float64
        device = torch.device("cpu")
        f = torch.tensor(
            [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], dtype=dtype
        )
        last_rho = torch.tensor([1.0, 1.5, 2.0], dtype=dtype)
        temporal = TemporalConvergenceTracker(1.0e-3, 1.0e-3, 3, min_step=0)
        temporal.update(10, profiles(1.0))
        temporal.update(20, profiles(1.0001))
        positivity = new_shakhov_positivity_diagnostics(device, dtype)
        positivity["candidate_entry_count"] = 18
        positivity["collision_cell_count"] = 9
        positivity["negative_entry_count"].fill_(3)
        positivity["floor_repair_entry_count"].fill_(3)
        positivity["repaired_cell_count"].fill_(2)
        positivity["minimum_unrepaired_value"].fill_(-1.0e-8)
        shift = {
            "count": 2,
            "cumulative_signed_shift": 0.25,
            "cumulative_absolute_shift": 0.75,
            "maximum_absolute_shift": 0.5,
        }

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "restart.npz"
            atomic_save_restart_checkpoint(
                checkpoint,
                f,
                20,
                args,
                temporal,
                positivity,
                shift,
                last_rho,
            )
            self.assertTrue(checkpoint.is_file())
            self.assertFalse(
                checkpoint.with_name(checkpoint.name + ".tmp.npz").exists()
            )

            restored_temporal = TemporalConvergenceTracker(
                1.0e-3, 1.0e-3, 3, min_step=0
            )
            restored_positivity = new_shakhov_positivity_diagnostics(
                device, dtype
            )
            restored_shift = {
                "count": 0,
                "cumulative_signed_shift": 0.0,
                "cumulative_absolute_shift": 0.0,
                "maximum_absolute_shift": 0.0,
            }
            restored_f, step, restored_last_rho = load_restart_checkpoint(
                checkpoint,
                args,
                device,
                dtype,
                restored_temporal,
                restored_positivity,
                restored_shift,
            )

        torch.testing.assert_close(restored_f, f)
        torch.testing.assert_close(restored_last_rho, last_rho)
        self.assertEqual(step, 20)
        self.assertEqual(restored_temporal.consecutive_passes, 1)
        self.assertEqual(len(restored_temporal.history), 2)
        self.assertEqual(restored_positivity["candidate_entry_count"], 18)
        self.assertEqual(
            int(restored_positivity["negative_entry_count"]), 3
        )
        self.assertEqual(restored_shift, shift)

    def test_restart_rejects_changed_discretization(self) -> None:
        args = solver_args()
        dtype = torch.float64
        device = torch.device("cpu")
        temporal = TemporalConvergenceTracker(1.0e-3, 1.0e-3, 1, min_step=0)
        positivity = new_shakhov_positivity_diagnostics(device, dtype)
        shift = {
            "count": 0,
            "cumulative_signed_shift": 0.0,
            "cumulative_absolute_shift": 0.0,
            "maximum_absolute_shift": 0.0,
        }
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "restart.npz"
            atomic_save_restart_checkpoint(
                checkpoint,
                torch.ones((3, 2), dtype=dtype),
                0,
                args,
                temporal,
                positivity,
                shift,
                None,
            )
            changed = solver_args()
            changed.vmax = 5.0
            with self.assertRaisesRegex(ValueError, "Restart mismatch for vmax"):
                load_restart_checkpoint(
                    checkpoint,
                    changed,
                    device,
                    dtype,
                    TemporalConvergenceTracker(
                        1.0e-3, 1.0e-3, 1, min_step=0
                    ),
                    new_shakhov_positivity_diagnostics(device, dtype),
                    dict(shift),
                )

    def test_restart_rejects_changed_target_steps(self) -> None:
        args = solver_args()
        dtype = torch.float64
        device = torch.device("cpu")
        temporal = TemporalConvergenceTracker(1.0e-3, 1.0e-3, 1, min_step=0)
        positivity = new_shakhov_positivity_diagnostics(device, dtype)
        shift = {
            "count": 0,
            "cumulative_signed_shift": 0.0,
            "cumulative_absolute_shift": 0.0,
            "maximum_absolute_shift": 0.0,
        }
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "restart.npz"
            atomic_save_restart_checkpoint(
                checkpoint,
                torch.ones((3, 2), dtype=dtype),
                20,
                args,
                temporal,
                positivity,
                shift,
                None,
            )
            changed = solver_args()
            changed.steps = 200
            with self.assertRaisesRegex(ValueError, "target steps"):
                load_restart_checkpoint(
                    checkpoint,
                    changed,
                    device,
                    dtype,
                    TemporalConvergenceTracker(
                        1.0e-3, 1.0e-3, 1, min_step=0
                    ),
                    new_shakhov_positivity_diagnostics(device, dtype),
                    dict(shift),
                )


if __name__ == "__main__":
    unittest.main()
