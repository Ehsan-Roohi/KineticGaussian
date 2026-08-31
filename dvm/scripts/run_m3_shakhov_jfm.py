#!/usr/bin/env python
"""Run the fixed M3 Shakhov case and build audited JFM validation products."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import zipfile
from pathlib import Path


DEFAULT_PROFILE = {"name": "a100-80gb", "x_chunk": 256}
CASE = {
    "mach": 3.0,
    "gamma": 5.0 / 3.0,
    "rho1": 1.0,
    "T1": 1.0,
    "collision_model": "Shakhov",
    "prandtl": 2.0 / 3.0,
    "viscosity_exponent": 0.5,
    "viscosity_law": "mu/mu1=(T/T1)^0.5",
    "relaxation_law": "tau/tau1=(T/T1)^0.5*(p1/p)",
    "positivity_repair": "floor_then_four_moment_exponential_reprojection",
    "xhalf": 60.0,
    "nx": 1800,
    "nvx": 121,
    "nvy": 23,
    "nvz": 23,
    "vmax": 16.0,
    "max_steps": 135000,
    "cfl": 0.75,
    "center_every": 50,
    "save_every": 1500,
    "corr_iters": 5,
    "dtype": "float64",
    "temporal_macro_tolerance": 1.0e-6,
    "temporal_noneq_tolerance": 5.0e-5,
    "temporal_required_checks": 4,
    "temporal_min_step_fraction": 0.35,
}


def run(command: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    print("[command]", " ".join(command), flush=True)
    return subprocess.run(command, cwd=cwd, check=check)


def run_interruptible_solver(
    command: list[str], cwd: Path
) -> subprocess.CompletedProcess:
    """Forward Slurm checkpoint signals to the active solver process."""

    print("[command]", " ".join(command), flush=True)
    process = subprocess.Popen(command, cwd=cwd)

    def forward_checkpoint_signal(signum, _frame):
        if process.poll() is None:
            print(
                f"[runner] forwarding {signal.Signals(signum).name} as SIGUSR1 "
                f"to solver pid={process.pid}",
                flush=True,
            )
            process.send_signal(signal.SIGUSR1)

    previous_usr1 = signal.signal(signal.SIGUSR1, forward_checkpoint_signal)
    previous_term = signal.signal(signal.SIGTERM, forward_checkpoint_signal)
    try:
        returncode = process.wait()
    finally:
        signal.signal(signal.SIGUSR1, previous_usr1)
        signal.signal(signal.SIGTERM, previous_term)
    return subprocess.CompletedProcess(command, returncode)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=Path("runs/dvm_validation"))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-steps", type=int, default=CASE["max_steps"])
    parser.add_argument("--profile-name", default=DEFAULT_PROFILE["name"])
    parser.add_argument("--x-chunk", type=int, default=DEFAULT_PROFILE["x_chunk"])
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument(
        "--resume-auto",
        action="store_true",
        help="Resume the solver checkpoint or continue post-processing a final state.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.x_chunk <= 0:
        parser.error("--x-chunk must be positive")
    if not args.profile_name or "/" in args.profile_name:
        parser.error("--profile-name must be a nonempty directory name")
    if args.checkpoint_every < 0:
        parser.error("--checkpoint-every must be nonnegative")
    profile = {"name": args.profile_name, "x_chunk": args.x_chunk}

    repo_root = Path(__file__).resolve().parents[2]
    output_root = args.output_root.expanduser()
    if not output_root.is_absolute():
        output_root = repo_root / output_root
    outdir = output_root.resolve() / "m3_shakhov_pr2over3_phi0p5" / profile["name"]
    outdir.mkdir(parents=True, exist_ok=True)

    moments = outdir / "m3_shakhov_pr2over3_phi0p5_moments.npz"
    checkpoint = outdir / "m3_shakhov_pr2over3_phi0p5_restart.npz"
    basic_figure = outdir / "m3_shakhov_pr2over3_phi0p5_profiles.png"
    validation_dir = outdir / "jfm_comparison"
    if moments.exists() and not (args.overwrite or args.resume_auto):
        raise SystemExit(
            f"Refusing to overwrite {moments}. Use a new --output-root or pass --overwrite."
        )

    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
    ).strip()
    run_config = {
        **CASE,
        "max_steps": args.max_steps,
        "profile": profile,
        "checkpoint_every": args.checkpoint_every,
        "checkpoint_path": str(checkpoint),
        "resume_auto": args.resume_auto,
        "slurm_restart_count": os.environ.get("SLURM_RESTART_COUNT", "0"),
        "device": args.device,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_job_name": os.environ.get("SLURM_JOB_NAME"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "git_commit": git_commit,
        "benchmark": "Jadhav, Gavasane & Agrawal, JFM 929 A37 (2021), Fig. 6",
        "benchmark_doi": "10.1017/jfm.2021.858",
    }
    run_config_path = outdir / "run_config.json"
    run_config_path.write_text(
        json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
    )

    # Fast preflight tests run inside the exact Unity Python/PyTorch environment
    # before allocating hours to the production calculation.
    run(
        [
            args.python,
            "-m",
            "unittest",
            "tests.test_dvm_variable_tau",
            "tests.test_dvm_shakhov",
        ],
        repo_root,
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
        "--collision-model", "shakhov",
        "--prandtl", str(CASE["prandtl"]),
        "--viscosity-exponent", str(CASE["viscosity_exponent"]),
        "--xhalf-mfp", str(CASE["xhalf"]),
        "--nx", str(CASE["nx"]),
        "--nvx", str(CASE["nvx"]),
        "--nvy", str(CASE["nvy"]),
        "--nvz", str(CASE["nvz"]),
        "--vmax", str(CASE["vmax"]),
        "--grid-mode", "uniform",
        "--steps", str(args.max_steps),
        "--cfl", str(CASE["cfl"]),
        "--center-every", str(CASE["center_every"]),
        "--save-every", str(CASE["save_every"]),
        "--temporal-macro-tol", str(CASE["temporal_macro_tolerance"]),
        "--temporal-noneq-tol", str(CASE["temporal_noneq_tolerance"]),
        "--temporal-required-checks", str(CASE["temporal_required_checks"]),
        "--temporal-min-step-fraction", str(CASE["temporal_min_step_fraction"]),
        "--stop-when-converged",
        "--corr-iters", str(CASE["corr_iters"]),
        "--x-chunk", str(profile["x_chunk"]),
        "--device", args.device,
        "--dtype", CASE["dtype"],
    ]
    if args.checkpoint_every > 0 or args.resume_auto:
        solver_command.extend(
            [
                "--checkpoint", str(checkpoint),
                "--checkpoint-every", str(args.checkpoint_every),
            ]
        )
    if args.resume_auto and checkpoint.is_file() and not moments.is_file():
        solver_command.extend(["--restart", str(checkpoint)])
        print(f"[resume] continuing solver from {checkpoint}", flush=True)

    if moments.is_file() and args.resume_auto:
        print(
            f"[resume] final moments already exist; continuing post-processing: {moments}",
            flush=True,
        )
    else:
        solver_result = run_interruptible_solver(solver_command, repo_root)
        if solver_result.returncode == 75:
            print("[runner] solver checkpointed for Slurm requeue", flush=True)
            raise SystemExit(75)
        if solver_result.returncode != 0:
            raise subprocess.CalledProcessError(
                solver_result.returncode, solver_command
            )

    comparison = repo_root / "dvm" / "scripts" / "compare_m3_jadhav_jfm2021.py"
    run(
        [
            args.python,
            str(comparison),
            "--dvm", str(moments),
            "--outdir", str(validation_dir),
            "--expected-collision-model", "Shakhov",
            "--expected-prandtl", str(CASE["prandtl"]),
        ],
        repo_root,
    )

    gate_json = validation_dir / "m3_shakhov_validation_gate.json"
    gate_text = validation_dir / "m3_shakhov_validation_gate.txt"
    gate = repo_root / "dvm" / "scripts" / "validate_m3_shakhov_jfm_gate.py"
    gate_result = run(
        [
            args.python,
            str(gate),
            "--moments", str(moments),
            "--metrics", str(validation_dir / "m3_jadhav_jfm2021_metrics.csv"),
            "--out-json", str(gate_json),
            "--out-text", str(gate_text),
        ],
        repo_root,
        check=False,
    )

    status = "PASS" if gate_result.returncode == 0 else "FAIL"
    status_path = outdir / "run_status.json"
    status_path.write_text(
        json.dumps(
            {
                "status": status,
                "validation_gate_exit_code": gate_result.returncode,
                "git_commit": git_commit,
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    bundle = outdir / "m3_shakhov_pr2over3_phi0p5_validation_bundle.zip"
    bundle_members = [run_config_path, status_path, moments, basic_figure]
    bundle_members.extend(sorted(validation_dir.glob("*")))
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in bundle_members:
            if path.is_file():
                archive.write(path, arcname=path.relative_to(outdir))
    checksum = outdir / "m3_shakhov_pr2over3_phi0p5_validation_bundle.sha256.txt"
    checksum.write_text(f"{sha256(bundle)}  {bundle.name}\n", encoding="utf-8")
    print(f"[bundle] {bundle}", flush=True)
    print(f"[bundle-checksum] {checksum}", flush=True)
    print(f"[validation-status] {status}", flush=True)
    print(f"[complete] Shakhov DVM and JFM comparison: {outdir}", flush=True)
    if gate_result.returncode != 0:
        raise SystemExit(gate_result.returncode)


if __name__ == "__main__":
    main()
