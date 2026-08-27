#!/usr/bin/env python
"""Compare an M3 relaxation-model DVM shock with hard-sphere DSMC data.

The benchmark markers are from Fig. 6 of Jadhav, Gavasane & Agrawal,
J. Fluid Mech. 929, A37 (2021), doi:10.1017/jfm.2021.858.  No horizontal
scale is fitted.  The native DVM coordinate is converted with Eq. (3.17) of
that paper and only the prescribed velocity-midpoint translation is applied.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DOI = "10.1017/jfm.2021.858"
DOI_URL = f"https://doi.org/{DOI}"
ALSMEYER_FACTOR = 5.0 / 4.0 * math.sqrt(math.pi / 8.0)
FIELD_ORDER = ("rho", "ux", "T", "sig", "qx")
LABELS = {
    "rho": r"$\rho/\rho_1$",
    "ux": r"$u_x/\sqrt{RT_1}$",
    "T": r"$T/T_1$",
    "sig": r"$\sigma_{xx}/(\rho_1RT_1)$",
    "qx": r"$q_x/[\rho_1(RT_1)^{3/2}]$",
}


def scalar_string(value: np.ndarray) -> str:
    return str(np.asarray(value).reshape(()).item())


def crossing(x: np.ndarray, y: np.ndarray, target: float) -> float:
    delta = y - target
    candidates = np.flatnonzero(delta[:-1] * delta[1:] <= 0.0)
    if not len(candidates):
        raise ValueError(f"No crossing of target {target:g} was found")
    i = candidates[np.argmin(np.abs(x[candidates]))]
    if y[i + 1] == y[i]:
        return float(x[i])
    return float(x[i] + (target - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))


def load_dvm(path: Path) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    with np.load(path, allow_pickle=True) as data:
        missing = [key for key in ("rho", "ux", "T", "qx") if key not in data]
        if missing:
            raise ValueError(f"{path} is missing arrays: {', '.join(missing)}")
        sig_key = "sig" if "sig" in data else "sigma_xx"
        if sig_key not in data:
            raise ValueError(f"{path} is missing sig/sigma_xx")
        x_key = "x_tilde" if "x_tilde" in data else "x_mfp"
        if x_key not in data:
            raise ValueError(f"{path} is missing x_tilde/x_mfp")

        profile = {
            "x_tilde": np.asarray(data[x_key], dtype=float),
            "rho": np.asarray(data["rho"], dtype=float),
            "ux": np.asarray(data["ux"], dtype=float),
            "T": np.asarray(data["T"], dtype=float),
            "qx": np.asarray(data["qx"], dtype=float),
            "sig": np.asarray(data[sig_key], dtype=float),
        }
        states = np.asarray(data["states"], dtype=float).reshape(-1)
        if states.size < 6:
            raise ValueError("states must contain rho1,u1,T1,rho2,u2,T2")
        gamma = 5.0 / 3.0
        mach = states[1] / math.sqrt(gamma * states[2])
        if not math.isclose(mach, 3.0, rel_tol=0.0, abs_tol=5.0e-3):
            raise ValueError(f"Expected an M3 file, recovered M1={mach:.8g}")

        relaxation_model = (
            scalar_string(data["relaxation_model"])
            if "relaxation_model" in data
            else "unrecorded"
        )
        collision_model = (
            scalar_string(data["collision_model"])
            if "collision_model" in data
            else "unrecorded"
        )
        prandtl = (
            float(np.asarray(data["prandtl"]).reshape(()))
            if "prandtl" in data
            else (1.0 if collision_model.casefold() == "bgk" else math.nan)
        )
        phi = float(np.asarray(data["viscosity_exponent"]).reshape(())) if "viscosity_exponent" in data else math.nan
        metadata = {
            "mach": mach,
            "states": states.tolist(),
            "collision_model": collision_model,
            "prandtl": prandtl,
            "relaxation_model": relaxation_model,
            "viscosity_exponent": phi,
            "input_file": str(path.resolve()),
        }

    if relaxation_model != "local_tau_mu_over_p":
        raise ValueError(
            "Validation requires relaxation_model=local_tau_mu_over_p; "
            f"found {relaxation_model!r}"
        )
    if not math.isclose(phi, 0.5, rel_tol=0.0, abs_tol=1.0e-12):
        raise ValueError(f"Validation requires hard-sphere phi=0.5; found {phi}")

    u_mid = 0.5 * (profile["ux"][0] + profile["ux"][-1])
    x_u_mid = crossing(profile["x_tilde"], profile["ux"], u_mid)
    profile["x_plot"] = ALSMEYER_FACTOR * (profile["x_tilde"] - x_u_mid)
    metadata["x_u_mid_native"] = x_u_mid
    metadata["alsmeyer_factor"] = ALSMEYER_FACTOR
    return profile, metadata


def load_benchmark(path: Path) -> np.ndarray:
    benchmark = np.genfromtxt(path, delimiter=",", names=True, dtype=float)
    required = {"x_rho", "rho", "x_ux", "ux", "x_T", "T", "x_qx", "qx", "x_sig", "sig"}
    missing = sorted(required.difference(benchmark.dtype.names or ()))
    if missing:
        raise ValueError(f"Benchmark CSV is missing columns: {', '.join(missing)}")
    return benchmark


def normalized_rmse(reference: np.ndarray, prediction: np.ndarray) -> float:
    scale = float(np.ptp(reference))
    if not scale > 0.0:
        raise ValueError("Benchmark range must be positive")
    return float(np.sqrt(np.mean((prediction - reference) ** 2)) / scale)


def calculate_metrics(profile: dict[str, np.ndarray], benchmark: np.ndarray) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for key in FIELD_ORDER:
        xb = np.asarray(benchmark[f"x_{key}"], dtype=float)
        yb = np.asarray(benchmark[key], dtype=float)
        mask = np.isfinite(xb) & np.isfinite(yb)
        xb = xb[mask]
        yb = yb[mask]
        yp = np.interp(xb, profile["x_plot"], profile[key])
        rows.append(
            {
                "field": key,
                "n_points": int(len(xb)),
                "nrmse_by_benchmark_range": normalized_rmse(yb, yp),
                "max_abs_error": float(np.max(np.abs(yp - yb))),
            }
        )

    u_b = np.asarray(benchmark["ux"], dtype=float)
    t_b = np.asarray(benchmark["T"], dtype=float)
    orbit_mask = np.isfinite(u_b) & np.isfinite(t_b)
    u_b = u_b[orbit_mask]
    t_b = t_b[orbit_mask]
    order = np.argsort(profile["ux"])
    t_pred = np.interp(u_b, profile["ux"][order], profile["T"][order])
    rows.append(
        {
            "field": "T(ux)_orbit",
            "n_points": int(len(u_b)),
            "nrmse_by_benchmark_range": normalized_rmse(t_b, t_pred),
            "max_abs_error": float(np.max(np.abs(t_pred - t_b))),
        }
    )
    return rows


def plot_comparison(
    profile: dict[str, np.ndarray],
    benchmark: np.ndarray,
    metadata: dict[str, object],
    pdf_path: Path,
    png_path: Path,
) -> None:
    collision_model = str(metadata["collision_model"])
    prandtl = float(metadata["prandtl"])
    if collision_model.casefold() == "shakhov":
        present_label = rf"Shakhov-DVM, $Pr={prandtl:.4g}$, $\mu\propto T^{{1/2}}$ (present)"
    else:
        present_label = r"BGK-DVM, $Pr=1$, $\mu\propto T^{1/2}$ (present)"
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 7.45))
    letters = "abcdef"
    for index, key in enumerate(FIELD_ORDER):
        ax = axes.ravel()[index]
        ax.plot(
            profile["x_plot"],
            profile[key],
            color="#1f4e79",
            lw=2.2,
            label=present_label,
        )
        xb = np.asarray(benchmark[f"x_{key}"], dtype=float)
        yb = np.asarray(benchmark[key], dtype=float)
        mask = np.isfinite(xb) & np.isfinite(yb)
        ax.plot(
            xb[mask],
            yb[mask],
            "o",
            ms=4.2,
            mfc="white",
            mec="black",
            mew=1.0,
            ls="none",
            label="Hard-sphere DSMC (Jadhav et al.)",
            zorder=4,
        )
        ax.set_xlim(-4.0, 4.0)
        ax.set_xlabel(r"$x/\lambda_0$ (Alsmeyer)")
        ax.set_ylabel(LABELS[key])
        ax.set_title(f"({letters[index]}) {LABELS[key]}")
        ax.grid(True, alpha=0.24, lw=0.6)
        ax.tick_params(direction="in", top=True, right=True)

    ax = axes.ravel()[5]
    ax.plot(
        profile["ux"],
        profile["T"],
        color="#1f4e79",
        lw=2.2,
        label=present_label,
    )
    orbit_mask = np.isfinite(benchmark["ux"]) & np.isfinite(benchmark["T"])
    ax.plot(
        benchmark["ux"][orbit_mask],
        benchmark["T"][orbit_mask],
        "o",
        ms=4.2,
        mfc="white",
        mec="black",
        mew=1.0,
        ls="none",
        label="Hard-sphere DSMC (Jadhav et al.)",
        zorder=4,
    )
    ax.set_xlabel(LABELS["ux"])
    ax.set_ylabel(LABELS["T"])
    ax.set_title(r"(f) Coordinate-free $T(u_x)$ orbit")
    ax.grid(True, alpha=0.24, lw=0.6)
    ax.tick_params(direction="in", top=True, right=True)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.992), ncol=2, frameon=False)
    fig.suptitle(r"External normal-shock comparison, $M_1=3$", y=0.947, fontsize=13, fontweight="semibold")
    fig.text(
        0.5,
        0.012,
        r"No fitted scale: $x/\lambda_0=(5/4)\sqrt{\pi/8}\,\tilde{x}$; only the $u_x$-midpoint translation is applied.",
        ha="center",
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0.02, 0.045, 0.98, 0.90), w_pad=1.5, h_pad=1.5)
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--dvm", type=Path, required=True, help="Final M3 moment NPZ")
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=repo_root / "dvm" / "validation" / "jadhav_jfm2021_m3_dsmc.csv",
    )
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument(
        "--expected-collision-model",
        choices=("BGK", "Shakhov"),
        help="Fail if the DVM metadata records a different collision model.",
    )
    parser.add_argument(
        "--expected-prandtl",
        type=float,
        help="Fail if the DVM metadata records a different Prandtl number.",
    )
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    profile, metadata = load_dvm(args.dvm)
    if args.expected_collision_model and (
        str(metadata["collision_model"]).casefold()
        != args.expected_collision_model.casefold()
    ):
        raise ValueError(
            "Validation expected collision_model="
            f"{args.expected_collision_model}; found {metadata['collision_model']!r}"
        )
    if args.expected_prandtl is not None and not math.isclose(
        float(metadata["prandtl"]),
        args.expected_prandtl,
        rel_tol=0.0,
        abs_tol=1.0e-12,
    ):
        raise ValueError(
            f"Validation expected Pr={args.expected_prandtl}; "
            f"found {metadata['prandtl']}"
        )
    benchmark = load_benchmark(args.benchmark)
    metrics = calculate_metrics(profile, benchmark)

    pdf_path = args.outdir / "m3_jadhav_jfm2021_comparison.pdf"
    png_path = args.outdir / "m3_jadhav_jfm2021_comparison.png"
    metrics_path = args.outdir / "m3_jadhav_jfm2021_metrics.csv"
    summary_path = args.outdir / "m3_jadhav_jfm2021_summary.json"
    plot_comparison(profile, benchmark, metadata, pdf_path, png_path)

    with metrics_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)

    summary = {
        "benchmark": {
            "citation": "Jadhav, Gavasane & Agrawal, JFM 929, A37 (2021), Fig. 6",
            "doi": DOI,
            "url": DOI_URL,
            "molecular_model": "hard-sphere DSMC (VSS phi=0.5, alpha=1)",
            "digitized_csv": str(args.benchmark.resolve()),
            "digitized_csv_sha256": sha256(args.benchmark),
        },
        "present_model": {
            "collision_operator": (
                f"{metadata['collision_model']} (Pr={float(metadata['prandtl']):.12g})"
            ),
            "viscosity_law": "mu/mu1=(T/T1)^0.5",
            "relaxation_time": "tau/tau1=(T/T1)^0.5*(p1/p)",
            "input_sha256": sha256(args.dvm),
            **metadata,
        },
        "alignment": {
            "origin": "u_x midpoint",
            "horizontal_scale_fitted": False,
            "coordinate_conversion": "x/lambda0=(5/4)*sqrt(pi/8)*x_tilde",
        },
        "metrics": metrics,
        "interpretation_guard": (
            "This is an external cross-operator comparison. Shakhov corrects the "
            "monatomic Prandtl number, but it does not turn a relaxation model into "
            "the Boltzmann hard-sphere collision operator used by DSMC."
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    checksum_path = args.outdir / "SHA256SUMS.txt"
    products = (pdf_path, png_path, metrics_path, summary_path)
    checksum_path.write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in products),
        encoding="utf-8",
    )
    for path in (*products, checksum_path):
        print(f"[validation-output] {path}", flush=True)


if __name__ == "__main__":
    main()
