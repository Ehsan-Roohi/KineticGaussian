#!/usr/bin/env python3
"""Create the six matched-budget local-linear M6 holdout configurations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/unity_full_mach_manifest.json")
    parser.add_argument("--output-dir", default="configs/generalization/local_m6")
    parser.add_argument("--steps", type=int, default=160000)
    args = parser.parse_args()
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = list(manifest["cases"])
    names = [str(c["name"]) for c in cases]
    by_name = {str(c["name"]): c for c in cases}
    if "M6" not in by_name:
        raise KeyError(f"M6 missing from manifest; available={names}")
    bounds = list(manifest.get("mach_bounds", [min(c["mach"] for c in cases), max(c["mach"] for c in cases)]))
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    tasks = []
    # Three and four anchors exactly match the D2 and D3 coefficient budgets:
    # 3*10*512=15360 and 4*10*512=20480.
    experiments = {"K3": [1.5, 5.0, 12.0], "K4": [1.5, 4.0, 8.0, 12.0]}
    for label, anchors in experiments.items():
        for seed in (1234, 2026, 3407):
            run_name = f"localM6_{label}_N512_s{seed}_moment"
            cfg = {
                "run_name": run_name, "manifest_path": str(manifest_path),
                "output_dir": "runs/conditional", "device": "cuda", "seed": seed,
                "mach_bounds": bounds, "mach_bounds_source": "training",
                "train_cases": [n for n in names if n != "M6"],
                "holdout_cases": ["M6"], "eval_cases": ["M6"],
                "data": {"coordinate_normalization": "per_case"},
                "model": {
                    "variant": "xvx", "conditioning": "all", "mach_basis": "local_linear",
                    "mach_anchors": anchors, "num_kernels": 512, "mach_degree": 0,
                    "log_scale_min": -6.0, "log_scale_max": -0.7,
                    "init_log_scale": -2.4, "init_log_amp": -7.0, "init_samples": 102400,
                },
                "sampling": {"x_batch": 24, "vel_per_x": 384, "uniform_vel_frac": 0.15,
                             "mass_alpha": 0.55, "f_floor": 1.0e-35},
                "train": {
                    "steps": args.steps, "lr": 5.0e-4, "warmup_steps": 1000,
                    "min_lr_ratio": 0.05, "center_lr_mult": 0.5, "scale_lr_mult": 0.25,
                    "amp_lr_mult": 1.0, "corr_lr_mult": 0.2, "weight_decay": 0.0,
                    "grad_clip": 1.0, "log_every": 50, "save_every": 2000,
                    "eval_every": 1000, "logf_loss": "huber", "logf_error_clip": 20.0,
                    "lambda_moment": 0.01, "lambda_conditioning_smooth": 1.0e-5,
                    "moment_every": 10, "moment_x_count": 12, "moment_vel_count": 1536,
                    "moment_uniform_vel_frac": 0.10, "moment_mass_alpha": 0.55,
                    "moment_keys": ["rho", "ux", "T", "qx", "sig", "M300"],
                },
                "evaluation": {"moment_keys": ["rho", "ux", "T", "qx", "sig", "M300", "M400", "M400neq"]},
            }
            path = output / f"{run_name}.json"
            path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            tasks.append(str(path))
    (output / "tasks.txt").write_text("\n".join(tasks) + "\n", encoding="utf-8")
    print(f"[kinetic-gaussian] wrote {len(tasks)} tasks to {output / 'tasks.txt'}")


if __name__ == "__main__":
    main()
