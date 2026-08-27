from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]


def synthetic_case(path: Path, mach: float) -> None:
    x = np.linspace(-3.0, 3.0, 9, dtype=np.float32)
    vx_axis = np.linspace(-4.0, 6.0, 7, dtype=np.float32)
    transverse = np.linspace(-3.0, 3.0, 3, dtype=np.float32)
    vx, vy, vz = np.meshgrid(vx_axis, transverse, transverse, indexing="ij")
    velocity = np.column_stack([vx.ravel(), vy.ravel(), vz.ravel()]).astype(np.float32)
    weight = float(vx_axis[1] - vx_axis[0]) * float(transverse[1] - transverse[0]) ** 2
    weights = np.full(len(velocity), weight, dtype=np.float32)
    rho = (1.0 + 0.35 * (1.0 + np.tanh(x / 1.1))).astype(np.float32)
    ux = (0.35 * mach - 0.12 * np.tanh(x / 1.2)).astype(np.float32)
    temperature = (0.9 + 0.12 * mach + 0.18 * (1.0 + np.tanh(x / 1.3))).astype(np.float32)
    distribution = np.empty((len(x), len(velocity)), dtype=np.float32)
    for index in range(len(x)):
        centered = velocity - np.array([ux[index], 0.0, 0.0], dtype=np.float32)
        c2 = np.sum(centered * centered, axis=1)
        prefactor = rho[index] / ((2.0 * np.pi * temperature[index]) ** 1.5)
        distribution[index] = prefactor * np.exp(-c2 / (2.0 * temperature[index]))
    zeros = np.zeros_like(x)
    np.savez_compressed(
        path,
        x=x,
        f=distribution,
        v=velocity,
        w=weights,
        rho=rho,
        ux=ux,
        T=temperature,
        qx=zeros,
        sig=zeros,
    )


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="mcwgo-smoke-") as temporary:
        root = Path(temporary)
        cases = []
        for name, mach in (("M2", 2.0), ("M3", 3.0), ("M4", 4.0)):
            path = root / f"{name}.npz"
            synthetic_case(path, mach)
            cases.append({"name": name, "mach": mach, "data_path": str(path), "moment_path": None})
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps({"mach_bounds": [2.0, 4.0], "cases": cases}), encoding="utf-8")
        config = {
            "manifest_path": str(manifest),
            "output_dir": str(root / "runs"),
            "device": "cpu",
            "seed": 11,
            "holdout_cases": ["M3"],
            "single_fit": {
                "reuse_checkpoints": True,
                "model": {
                    "num_kernels": 4,
                    "variant": "diag",
                    "init_samples": 32,
                    "log_scale_min": -5.0,
                    "log_scale_max": 0.5,
                    "init_log_scale": -1.2,
                    "init_log_amp": -3.0,
                },
                "sampling": {
                    "x_batch": 2,
                    "vel_per_x": 12,
                    "probe_x_batch": 2,
                    "probe_vel_per_x": 12,
                    "uniform_vel_frac": 0.25,
                    "mass_alpha": 0.7,
                },
                "train": {
                    "steps": 2,
                    "lr": 0.002,
                    "eval_every": 1,
                    "log_every": 1,
                    "lambda_moment": 0.0,
                },
            },
            "legacy_polynomial": {
                "enabled": True,
                "model": {
                    "num_kernels": 4,
                    "variant": "diag",
                    "mach_degree": 1,
                    "conditioning": "all",
                    "init_samples": 32,
                    "log_scale_min": -5.0,
                    "log_scale_max": 0.5,
                    "init_log_scale": -1.2,
                    "init_log_amp": -3.0,
                },
                "sampling": {
                    "x_batch": 2,
                    "vel_per_x": 12,
                    "probe_x_batch": 2,
                    "probe_vel_per_x": 12,
                    "uniform_vel_frac": 0.25,
                    "mass_alpha": 0.7,
                },
                "train": {
                    "steps": 2,
                    "lr": 0.002,
                    "warmup_steps": 1,
                    "eval_every": 1,
                    "log_every": 1,
                    "save_every": 2,
                    "lambda_moment": 0.0,
                },
            },
            "optimal_transport": {
                "cost_device": "cpu",
                "cost_chunk": 2,
                "epsilon": 0.1,
                "max_components": 4,
            },
            "rbf": {"length_scale": 1.0},
            "moment_projection": {"length_scale": 1.0, "profile_points": 33},
            "evaluation": {
                "moment_keys": ["rho", "ux", "T", "M400", "M400neq"],
                "x_stride": 3,
                "velocity_chunk": 64,
                "kernel_chunk": 4,
            },
        }
        config_path = root / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        subprocess.run(
            [sys.executable, "run_mcwgo_pipeline.py", "--config", str(config_path), "--holdout", "M3"],
            cwd=REPO,
            check=True,
        )
        metrics_path = root / "runs" / "holdout_M3" / "stage5_evaluation" / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        leakage_audit = json.loads(
            (root / "runs" / "holdout_M3" / "stage3_leave_one_out" / "audit.json").read_text(
                encoding="utf-8"
            )
        )
        decoder_metadata = json.loads(
            (root / "runs" / "holdout_M3" / "stage4_decoders" / "metadata.json").read_text(
                encoding="utf-8"
            )
        )
        expected = {"legacy_polynomial", "rbf_euclidean", "gmm_wasserstein", "mcwgo_projected"}
        assert set(metrics["methods"]) == expected
        assert not leakage_audit["heldout_distribution_opened_during_stages_1_to_4"]
        assert not decoder_metadata["heldout_distribution_opened"]
        assert 0.0 < decoder_metadata["transport_sparsification"]["retained_plan_mass_fraction"] <= 1.0
        assert metrics["methods"]["mcwgo_projected"]["projection"]["enabled"]
        assert metrics["projection_target_provenance"].endswith("training cases only")
        for method in expected:
            assert np.isfinite(metrics["methods"][method]["phase_relative_l2"])
        subprocess.run(
            [sys.executable, "scripts/summarize_mcwgo.py", "--root", str(root / "runs")],
            cwd=REPO,
            check=True,
        )
        for name in ("comparison.csv", "comparison.json", "comparison.png"):
            assert (root / "runs" / "summary" / name).is_file()
        print(f"MCWGO_SMOKE_OK {metrics_path}")


if __name__ == "__main__":
    main()
