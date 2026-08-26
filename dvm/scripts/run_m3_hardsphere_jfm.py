#!/usr/bin/env python
"""Run the fixed M3 variable-tau BGK case and build JFM comparison outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path


PROFILES = {
    "high-vram": {"x_chunk": 256},
    "low-vram": {"x_chunk": 32},
}

CASE = {
    "mach": 3.0,
    "gamma": 5.0 / 3.0,
    "rho1": 1.0,
    "T1": 1.0,
    "viscosity_exponent": 0.5,
    "xhalf": 60.0,
    "nx": 1800,
    "nvx": 121,
    "nvy": 23,
    "nvz": 23,
    "vmax": 16.0,
    "steps": 90000,
    "cfl": 0.75,
    "center_every": 50,
    "save_every": 1500,
    "corr_iters": 5,
    "dtype": "float64",
}


def run(command: list[str], cwd: Path) -> None:
    print("[command]", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=tuple(PROFILES), required=True)
    parser.add_argument("--output-root", type=Path, default=Path("runs/dvm_validation"))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=CASE["steps"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    output_root = args.output_root.expanduser()
    if not output_root.is_absolute():
        output_root = repo_root / output_root
    outdir = output_root.resolve() / "m3_hardsphere_phi0p5" / args.profile
    outdir.mkdir(parents=True, exist_ok=True)

    moments = outdir / "m3_hardsphere_phi0p5_moments.npz"
    basic_figure = outdir / "m3_hardsphere_phi0p5_profiles.png"
    validation_dir = outdir / "jfm_comparison"
    if moments.exists() and not args.overwrite:
        raise SystemExit(
            f"Refusing to overwrite {moments}. Use a new --output-root or pass --overwrite."
        )

    profile = PROFILES[args.profile]
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
    ).strip()
    run_config = {
        **CASE,
        "steps": args.steps,
        "profile": args.profile,
        "x_chunk": profile["x_chunk"],
        "device": args.device,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "git_commit": git_commit,
    }
    run_config_path = outdir / "run_config.json"
    run_config_path.write_text(
        json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
    )

    solver = repo_root / "dvm" / "src" / "dvm_bgk_normal_shock_conservative_hmom_densemicro.py"
    solver_command = [
        args.python,
        str(solver),
        "--out", str(moments),
        "--fig", str(basic_figure),
        "--M1", str(CASE["mach"]),
        "--gamma", str(CASE["gamma"]),
        "--rho1", str(CASE["rho1"]),
        "--T1", str(CASE["T1"]),
        "--viscosity-exponent", str(CASE["viscosity_exponent"]),
        "--xhalf-mfp", str(CASE["xhalf"]),
        "--nx", str(CASE["nx"]),
        "--nvx", str(CASE["nvx"]),
        "--nvy", str(CASE["nvy"]),
        "--nvz", str(CASE["nvz"]),
        "--vmax", str(CASE["vmax"]),
        "--grid-mode", "uniform",
        "--steps", str(args.steps),
        "--cfl", str(CASE["cfl"]),
        "--center-every", str(CASE["center_every"]),
        "--save-every", str(CASE["save_every"]),
        "--temporal-macro-tol", "1e-6",
        "--temporal-noneq-tol", "1e-4",
        "--temporal-required-checks", "3",
        "--temporal-min-step-fraction", "0.5",
        "--corr-iters", str(CASE["corr_iters"]),
        "--x-chunk", str(profile["x_chunk"]),
        "--device", args.device,
        "--dtype", CASE["dtype"],
    ]
    run(solver_command, repo_root)

    comparison = repo_root / "dvm" / "scripts" / "compare_m3_jadhav_jfm2021.py"
    run(
        [
            args.python,
            str(comparison),
            "--dvm", str(moments),
            "--outdir", str(validation_dir),
        ],
        repo_root,
    )

    bundle = outdir / "m3_hardsphere_phi0p5_validation_bundle.zip"
    bundle_members = [run_config_path, moments, basic_figure]
    bundle_members.extend(sorted(validation_dir.glob("*")))
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in bundle_members:
            if path.is_file():
                archive.write(path, arcname=path.relative_to(outdir))
    checksum = outdir / "m3_hardsphere_phi0p5_validation_bundle.sha256.txt"
    checksum.write_text(f"{sha256(bundle)}  {bundle.name}\n", encoding="utf-8")
    print(f"[bundle] {bundle}", flush=True)
    print(f"[bundle-checksum] {checksum}", flush=True)
    print(f"[complete] DVM and JFM comparison: {outdir}", flush=True)


if __name__ == "__main__":
    main()
